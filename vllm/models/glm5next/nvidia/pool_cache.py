# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone device-resident cache layer for the GLM-5.3 C4 indexer pool.

HiSparse needs the sparse-MLA source group host-resident, but GLM-5.3-Flash
fuses its compressed indexer pool into the attention group's padded pages, so
moving the source group to host would drag the pool across PCIe every decode
step. Under ``hisparse_config`` each sparse-MLA layer registers one of these
layers instead: an ``INDEXER``-role ``MLAAttentionSpec`` (4 tokens per 132-byte
state, 64-row C4 pages of 8448 B; the manager block holds
``block_size // 256`` of them — 8 at the aligned 2048-token block) that forms
its own device-resident
cache group. The pooled indexer then writes and reads the pool through this
layer's tensor and this group's block table
(docs/HISPARSE_PLAN.md, "GLM fused pool split").
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec, SparseCacheRole

# The pool record is one fp8 C4 entry: 128 quantized bytes + 4 scale bytes.
_POOL_RECORD_BYTES = 132
_POOL_ROWS_PER_PAGE = 64


@dataclass
class Glm5PoolMetadata:
    """The only pool-group data the pooled indexer consumes per step."""

    slot_mapping: torch.Tensor
    """Compressed pool slots: one entry per token, valid only on the token
    that completes its 4-token pool (else -1)."""

    block_table: torch.Tensor
    """The pool group's own block table: one 64-row C4 page per entry."""


class Glm5PoolMetadataBuilder(AttentionMetadataBuilder):
    """Build only the compressed slot mapping the pool writes need.

    The pool group's block table is already carried per group on
    ``CommonAttentionMetadata``; the generic slot mapping is per-token and
    unusable for a 4-in-1 compressed cache, so it is recomputed here.
    """

    _cudagraph_support = AttentionCGSupport.ALWAYS
    supports_update_block_table = False
    reorder_batch_threshold = None

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # get_compressed_slot_mapping addresses table entries in pool rows:
        # one manager block holds num_states of them (512 at 2048 tokens).
        self._pool_rows_per_block = int(kv_cache_spec.num_states)
        self._pool_size = int(kv_cache_spec.tokens_per_state)
        self.slot_mapping_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int64,
            device=device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Glm5PoolMetadata:
        cm = common_attn_metadata
        slot_mapping = cm.slot_mapping
        buffer = self.slot_mapping_buffer[: slot_mapping.numel()].view_as(slot_mapping)
        compressed = get_compressed_slot_mapping(
            cm.num_actual_tokens,
            cm.query_start_loc,
            cm.seq_lens,
            cm.block_table_tensor,
            self._pool_rows_per_block,
            self._pool_size,
            out=buffer,
        )
        return Glm5PoolMetadata(
            slot_mapping=compressed,
            block_table=cm.block_table_tensor,
        )


class Glm5PoolBackend(DeepseekV32IndexerBackend):
    """Storage-only backend for the GLM-5.3-Flash standalone C4 pool."""

    @staticmethod
    def get_name() -> str:
        return "GLM5_POOL_CACHE"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return []

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        # Keep the manager page intact so pool block-table entries stay in
        # manager units (each entry = block_size/256 C4 pages: 8 at the
        # aligned 2048-token block).
        return [MultipleOf(64)]

    @staticmethod
    def get_builder_cls() -> type[Glm5PoolMetadataBuilder]:  # type: ignore[override]
        return Glm5PoolMetadataBuilder


class Glm5NextPoolCache(torch.nn.Module, AttentionLayerBase):
    """Per-layer INDEXER-role cache holding the compressed pool.

    Follows the ``DeepseekV32IndexerCache`` recipe: self-registration in the
    static forward context, an ``INDEXER``-role spec so the HiSparse layout
    forms a device-resident pool group, and the plain ``bind_kv_cache`` path
    for its tensor. Binding notifies the owning pooled indexer, which drops
    its fused-page view and consumes this tensor instead.
    """

    def __init__(self, *, prefix: str, cache_config) -> None:
        super().__init__()
        self.kv_cache = torch.tensor([])
        self.prefix = prefix
        self.cache_config = cache_config
        self._indexer: object | None = None
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def attach_indexer(self, indexer) -> None:
        self._indexer = indexer

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [B, H=1, N, C] -> [B, N, C]: [pool blocks, 64 rows, 132 bytes].
        self.kv_cache = kv_cache.squeeze(1)
        if self._indexer is not None:
            self._indexer.bind_standalone_pool(self.kv_cache)

    def unbind_kv_cache(self) -> None:
        self.kv_cache = torch.tensor([])
        if self._indexer is not None:
            self._indexer.unbind_main_kv_cache()

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return MLAAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=_POOL_RECORD_BYTES,
            dtype=torch.uint8,
            # One opaque fp8 record per 4 tokens.
            state_content_bytes=_POOL_RECORD_BYTES,
            tokens_per_state=4,
            cache_role=SparseCacheRole.INDEXER,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Glm5PoolBackend


__all__ = [
    "Glm5NextPoolCache",
    "Glm5PoolBackend",
    "Glm5PoolMetadata",
    "Glm5PoolMetadataBuilder",
]
