# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Staging block ids only for the endpoints a restored prefix leaves to write.

``full`` (the default) gives every publishable endpoint staging block ids.
``written`` drops the endpoints the hit already covers, because the worker
marks those slots seen at admission and the capture kernels never write them.
"""

import pytest

from tests.v1.core.test_boundary_admission import (
    drain,
    initialize_hash as initialize_hash,
    manager,
    request,
    restore,
    seed,
)
from vllm.v1.core.boundary_checkpoint import (
    INSTRUCTION_CHECKPOINT_SLOT,
    PREFILL_TAIL_CHECKPOINT_SLOT,
    PROMPT_CHECKPOINT_SLOT,
    RESPONSE_CHECKPOINT_SLOT,
    boundary_checkpoint_slots,
    boundary_checkpoint_written_slots,
)

pytestmark = pytest.mark.cpu_test

# manager(): one attention group plus three recurrent groups, plus the
# auxiliary page every slot carries.
WIDTH = 5
# manager() has 128 blocks, one of which is the null block.
FREE = 127


def written(**kwargs):
    return manager(boundary_checkpoint_slot_allocation="written", **kwargs)


def allocate(cache, req, tokens=10):
    blocks, hit, _ = cache.get_computed_blocks(req)
    result = cache.allocate_slots(
        req,
        tokens,
        num_new_computed_tokens=hit,
        new_computed_blocks=blocks,
        num_lookahead_tokens=3,
    )
    if result is not None:
        req.num_computed_tokens = hit
    drain(cache)
    return result


def test_written_slots_keep_only_endpoints_beyond_the_hit():
    """A hit at the prompt end leaves the response endpoint alone."""
    cache = written()
    seed(cache, "a")  # instruction at 10, prompt at 140, response at 144

    exact = request("exact")
    assert restore(cache, exact) is not None
    drain(cache)
    assert exact.boundary_checkpoint is not None
    assert exact.boundary_checkpoint.num_tokens == 140
    assert exact.boundary_checkpoint_slots == (RESPONSE_CHECKPOINT_SLOT,)
    assert len(cache._boundary_allocations[exact.request_id]) == WIDTH
    assert exact.boundary_checkpoint_blocks[PROMPT_CHECKPOINT_SLOT] == (0,) * WIDTH
    assert all(exact.boundary_checkpoint_blocks[RESPONSE_CHECKPOINT_SLOT])

    # A second turn extends the same prompt: the instruction and the tail are
    # at or below the hit, the new prompt end and the response are not.
    turn = request("turn", length=200)
    turn.recurrent_prefill_tail_boundary = 64
    assert restore(cache, turn) is not None
    drain(cache)
    assert turn.boundary_checkpoint.num_tokens == 140
    assert turn.boundary_checkpoint_slots == (
        PROMPT_CHECKPOINT_SLOT,
        RESPONSE_CHECKPOINT_SLOT,
    )
    assert len(cache._boundary_allocations[turn.request_id]) == 2 * WIDTH
    # The table ends at the highest allocated slot, so the worker copies two
    # columns and never sees a slot the request will not write.
    assert len(turn.boundary_checkpoint_blocks) == 2
    for slot in turn.boundary_checkpoint_slots:
        assert all(turn.boundary_checkpoint_blocks[slot])
    # Publishing a slot the request never allocated is refused, not a bundle
    # built from the null block.
    assert cache.publish_boundary_checkpoint(turn, 10, kind="instruction") is None
    assert cache.publish_boundary_checkpoint(turn, 64, kind="prefill_tail") is None

    # The capacity reserve keeps counting every publishable endpoint: it
    # cannot see the hit depth and must stay an upper bound.
    assert boundary_checkpoint_slots(turn) == (
        PROMPT_CHECKPOINT_SLOT,
        RESPONSE_CHECKPOINT_SLOT,
        INSTRUCTION_CHECKPOINT_SLOT,
        PREFILL_TAIL_CHECKPOINT_SLOT,
    )
    assert boundary_checkpoint_written_slots(turn) == turn.boundary_checkpoint_slots

    cache.free(exact)
    cache.free(turn)
    assert cache.block_pool.get_num_free_blocks() == FREE


def test_written_slots_keep_a_tail_beyond_the_hit_across_a_dropped_slot():
    """A dropped slot below a kept one must not shift the kept block ids."""
    cache = written()
    seed(cache, "a")

    deep = request("deep", length=200)
    deep.recurrent_prefill_tail_boundary = 160
    assert restore(cache, deep) is not None
    drain(cache)
    assert deep.boundary_checkpoint.num_tokens == 140
    assert deep.boundary_checkpoint_slots == (
        PROMPT_CHECKPOINT_SLOT,
        RESPONSE_CHECKPOINT_SLOT,
        PREFILL_TAIL_CHECKPOINT_SLOT,
    )
    assert len(cache._boundary_allocations[deep.request_id]) == 3 * WIDTH
    assert deep.boundary_checkpoint_blocks[INSTRUCTION_CHECKPOINT_SLOT] == (0,) * WIDTH
    for slot in deep.boundary_checkpoint_slots:
        assert all(deep.boundary_checkpoint_blocks[slot])
    # The gap is why the publish guard is a slot-id membership test rather
    # than a length test: slot 2 is absent inside a four-entry table.
    assert cache.publish_boundary_checkpoint(deep, 10, kind="instruction") is None

    cache.free(deep)
    assert cache.block_pool.get_num_free_blocks() == FREE


def test_cold_request_still_allocates_every_endpoint():
    cache = written()
    cold = request("cold", "cold")
    cold.recurrent_prefill_tail_boundary = 64
    assert allocate(cache, cold, 10) is not None
    assert cold.boundary_checkpoint is None
    assert cold.boundary_checkpoint_slots == (
        PROMPT_CHECKPOINT_SLOT,
        RESPONSE_CHECKPOINT_SLOT,
        INSTRUCTION_CHECKPOINT_SLOT,
        PREFILL_TAIL_CHECKPOINT_SLOT,
    )
    assert len(cache._boundary_allocations[cold.request_id]) == 4 * WIDTH
    assert cache.publish_boundary_checkpoint(cold, 10, kind="instruction") is not None

    cache.free(cold)
    assert cache.block_pool.get_num_free_blocks() == FREE


def test_written_and_full_agree_on_a_cold_allocation():
    """The flag changes nothing until a hit covers an endpoint."""
    for cache in (manager(), written()):
        cold = request("cold", "cold")
        cold.recurrent_prefill_tail_boundary = 64
        assert allocate(cache, cold, 10) is not None
        assert cold.boundary_checkpoint_slots == boundary_checkpoint_slots(cold)
        assert len(cache._boundary_allocations[cold.request_id]) == 4 * WIDTH
        cache.free(cold)
        assert cache.block_pool.get_num_free_blocks() == FREE
