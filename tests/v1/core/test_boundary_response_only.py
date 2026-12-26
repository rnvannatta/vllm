# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One staging endpoint: the reply end, and nothing else.

A second turn's prompt is the previous prompt plus the reply plus the new
message, so the reply end is the endpoint every turn of every conversation
resumes from. The instruction, the prompt end and the prefill tail each cost
``groups + 1`` staging block ids on every in-flight request; this mode keeps
the one that pays for itself and drops the other three.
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
from tests.v1.core.test_prefix_caching import make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.boundary_checkpoint import (
    INSTRUCTION_CHECKPOINT_SLOT,
    PREFILL_TAIL_CHECKPOINT_SLOT,
    PROMPT_CHECKPOINT_SLOT,
    RESPONSE_CHECKPOINT_SLOT,
    boundary_checkpoint_slots,
)
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

# manager(): one attention group plus three recurrent groups, plus the
# auxiliary page every slot carries.
WIDTH = 5
# manager() has 128 blocks, one of which is the null block.
FREE = 127


def response_only(**kwargs):
    return manager(boundary_checkpoint_slot_allocation="response", **kwargs)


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


def seed_response(cache, salt):
    """Publish only the reply endpoint, the one this mode stages."""
    producer = request("producer-" + salt, salt)
    cache.get_computed_blocks(producer)
    assert cache.allocate_slots(producer, 10, num_lookahead_tokens=3) is not None
    producer.num_computed_tokens = 10
    drain(cache)
    assert cache.allocate_slots(producer, 130, num_lookahead_tokens=3) is not None
    producer.num_computed_tokens = 140
    drain(cache)
    producer.append_output_token_ids([900, 901, 902, 903, 904])
    assert cache.allocate_slots(producer, 4, num_lookahead_tokens=3) is not None
    producer.num_computed_tokens = 144
    producer.status = RequestStatus.FINISHED_STOPPED
    checkpoint = cache.publish_boundary_checkpoint(producer, 144, kind="response")
    assert checkpoint is not None
    cache.free(producer)
    return checkpoint


def test_response_only_stages_one_endpoint_on_a_cold_request():
    cache = response_only()
    cold = request("cold", "cold")
    cold.recurrent_prefill_tail_boundary = 64
    assert allocate(cache, cold, 10) is not None

    assert cold.boundary_checkpoint is None
    assert cold.boundary_checkpoint_slots == (RESPONSE_CHECKPOINT_SLOT,)
    assert len(cache._boundary_allocations[cold.request_id]) == WIDTH
    # The table ends at the highest allocated slot, so the worker copies one
    # column and never sees a slot the request will not write.
    assert len(cold.boundary_checkpoint_blocks) == RESPONSE_CHECKPOINT_SLOT + 1
    assert cold.boundary_checkpoint_blocks[PROMPT_CHECKPOINT_SLOT] == (0,) * WIDTH
    assert all(cold.boundary_checkpoint_blocks[RESPONSE_CHECKPOINT_SLOT])

    # The endpoints the slot set no longer names are refused, not a bundle
    # built from the null block.
    assert cache.publish_boundary_checkpoint(cold, 10, kind="instruction") is None
    assert cache.publish_boundary_checkpoint(cold, 140, kind="prompt") is None
    assert cache.publish_boundary_checkpoint(cold, 64, kind="prefill_tail") is None

    cache.free(cold)
    assert cache.block_pool.get_num_free_blocks() == FREE


def second_turn(name, reply, extra=56, salt="a"):
    """The next turn of the seeded conversation: prompt, reply, new message."""
    tokens = list(range(140)) + list(reply) + list(range(1000, 1000 + extra))
    result = make_request(name, tokens, 16, sha256, cache_salt=salt)
    result.recurrent_instruction_boundary = 10
    result.max_tokens = result.sampling_params.max_tokens = 256
    return result


def test_response_only_still_publishes_and_restores_the_reply_end():
    cache = response_only()
    checkpoint = seed_response(cache, "a")
    assert checkpoint.num_tokens == 144

    turn = second_turn("turn", [900, 901, 902, 903, 904])
    turn.recurrent_prefill_tail_boundary = 64
    assert restore(cache, turn) is not None
    drain(cache)

    # The hit is exact: the reply end, not the prompt end and not a block
    # boundary.
    assert turn.boundary_checkpoint is not None
    assert turn.boundary_checkpoint.num_tokens == 144
    assert turn.boundary_checkpoint_slots == (RESPONSE_CHECKPOINT_SLOT,)
    assert len(cache._boundary_allocations[turn.request_id]) == WIDTH

    cache.free(turn)
    # A published bundle releases its pins and lives in the pool's LRU, where
    # `free_blocks` keeps it behind every ordinary cached block. The endpoint
    # therefore outlives the request that produced it.
    assert len(cache.boundary_checkpoints) == 1

    later = second_turn("later", [900, 901, 902, 903, 904], extra=72)
    assert restore(cache, later) is not None
    drain(cache)
    assert later.boundary_checkpoint is not None
    assert later.boundary_checkpoint.num_tokens == 144
    cache.free(later)


def test_response_only_reserve_is_one_endpoint():
    """The capacity reserve follows the slot set, not the constant."""
    cache = response_only()
    cold = request("cold", "cold")
    cold.recurrent_prefill_tail_boundary = 64
    assert cache._boundary_capture_blocks(cold) == WIDTH
    # A mode that cannot see the hit depth still reserves every endpoint.
    assert manager()._boundary_capture_blocks(cold) == 4 * WIDTH


def test_response_only_drops_three_endpoints_of_staging_per_request():
    """Same request, three modes, one number each."""
    cold_slots = {}
    for mode in ("full", "written", "response"):
        cache = manager(boundary_checkpoint_slot_allocation=mode)
        cold = request("cold-" + mode, "cold")
        cold.recurrent_prefill_tail_boundary = 64
        assert allocate(cache, cold, 10) is not None
        cold_slots[mode] = len(cold.boundary_checkpoint_slots)
        assert len(cache._boundary_allocations[cold.request_id]) == (
            cold_slots[mode] * WIDTH
        )
        cache.free(cold)
        assert cache.block_pool.get_num_free_blocks() == FREE

    assert cold_slots == {"full": 4, "written": 4, "response": 1}
    # `written` and `full` agree until a hit covers an endpoint; `response`
    # is one endpoint in every case.
    warm = request("warm", "a")
    assert boundary_checkpoint_slots(warm, "response") == (
        RESPONSE_CHECKPOINT_SLOT,
    )
    assert INSTRUCTION_CHECKPOINT_SLOT in boundary_checkpoint_slots(warm, "full")
    assert PREFILL_TAIL_CHECKPOINT_SLOT not in boundary_checkpoint_slots(
        warm, "response"
    )
