# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The reply endpoint published from the pages the request already holds.

Under speculative state recovery the accepted tokens are committed into the
request's running recurrent state page during postprocessing, so at the last
step that page *is* the endpoint. Nothing needs to be allocated at admission
and nothing needs to be copied, which is what the four staging snapshots were
standing in for.
"""

import pytest

from tests.v1.core.test_boundary_admission import (
    drain,
    initialize_hash as initialize_hash,
    manager,
    request,
    restore,
)
from tests.v1.core.test_prefix_caching import make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.boundary_checkpoint import RESPONSE_CHECKPOINT_SLOT
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

# manager(): one attention group plus three recurrent groups, plus the
# auxiliary page every slot carries.
WIDTH = 5
FREE = 127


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


def live(**kwargs):
    return manager(
        boundary_checkpoint_slot_allocation="response",
        recurrent_checkpoint_response_source="live",
        kda_state_recovery=True,
        **kwargs,
    )


def drive_to_reply_end(cache, req):
    """Prefill the prompt, then decode five tokens to a stop."""
    cache.get_computed_blocks(req)
    assert cache.allocate_slots(req, 10, num_lookahead_tokens=3) is not None
    req.num_computed_tokens = 10
    drain(cache)
    assert cache.allocate_slots(req, 130, num_lookahead_tokens=3) is not None
    req.num_computed_tokens = 140
    drain(cache)
    req.append_output_token_ids([900, 901, 902, 903, 904])
    assert cache.allocate_slots(req, 4, num_lookahead_tokens=3) is not None
    req.num_computed_tokens = 144
    drain(cache)


def second_turn(name, reply=(900, 901, 902, 903, 904), extra=56, salt="a"):
    tokens = list(range(140)) + list(reply) + list(range(1000, 1000 + extra))
    result = make_request(name, tokens, 16, sha256, cache_salt=salt)
    result.recurrent_instruction_boundary = 10
    result.max_tokens = result.sampling_params.max_tokens = 256
    return result


def test_live_response_stages_nothing_at_admission():
    cache = live()
    cold = request("cold", "cold")
    cold.recurrent_prefill_tail_boundary = 64
    assert allocate(cache, cold) is not None

    assert cold.boundary_checkpoint_slots == ()
    assert cache._boundary_allocations[cold.request_id] == []
    # The worker still needs the capture table, because the endpoint's
    # *position* comes from the sampling kernel; every destination is the null
    # block, so nothing is written.
    assert len(cold.boundary_checkpoint_blocks) == 4
    for row in cold.boundary_checkpoint_blocks:
        assert row == (0,) * WIDTH
    assert cache._boundary_capture_blocks(cold) == 0

    cache.free(cold)
    assert cache.block_pool.get_num_free_blocks() == FREE


def test_live_response_publishes_the_running_state_page():
    cache = live()
    producer = request("producer", "a")
    drive_to_reply_end(cache, producer)
    producer.status = RequestStatus.FINISHED_STOPPED

    assert producer.num_tokens - 1 == 144
    checkpoint = cache.publish_boundary_checkpoint(
        producer, producer.num_tokens - 1, kind="response"
    )
    assert checkpoint is not None
    assert checkpoint.num_tokens == 144
    # No auxiliary page: the state it carried is not reproducible after the
    # step that produced it, and a reader replays one token instead.
    assert checkpoint.auxiliary_block_ids == ()
    # Every group points at the request's own running page, not at a staging
    # copy, and no staging block ids were ever handed out.
    for group_id, manager in enumerate(cache.coordinator.single_type_managers):
        index = -(-144 // manager.block_size) - 1
        own = manager.req_to_blocks[producer.request_id][index]
        assert checkpoint.block_ids[group_id][-1] == own.block_id
    assert cache._boundary_allocations[producer.request_id] == []
    assert len(cache.boundary_checkpoints) == 1
    cache.free(producer)


def test_live_response_is_hit_at_the_exact_reply_end():
    cache = live()
    producer = request("producer", "a")
    drive_to_reply_end(cache, producer)
    producer.status = RequestStatus.FINISHED_STOPPED
    assert (
        cache.publish_boundary_checkpoint(
            producer, producer.num_tokens - 1, kind="response"
        )
        is not None
    )
    cache.free(producer)

    turn = second_turn("turn")
    assert restore(cache, turn) is not None
    drain(cache)
    assert turn.boundary_checkpoint is not None
    assert turn.boundary_checkpoint.num_tokens == 144
    assert turn.boundary_checkpoint_slots == ()
    cache.free(turn)


def test_live_response_requires_speculative_state_recovery():
    """No recovery, no committed page: refuse at construction, not at publish."""
    with pytest.raises(AssertionError, match="state recovery"):
        manager(
            boundary_checkpoint_slot_allocation="response",
            recurrent_checkpoint_response_source="live",
            kda_state_recovery=False,
        )


def test_live_response_refuses_a_state_page_that_was_never_written():
    """A skipped interior position has no page: refuse, do not publish it."""
    cache = live()
    producer = request("producer", "a")
    drive_to_reply_end(cache, producer)
    producer.status = RequestStatus.FINISHED_STOPPED
    recurrent = cache.coordinator.single_type_managers[1]
    blocks = recurrent.req_to_blocks[producer.request_id]
    index = 144 // 16 - 1
    assert not blocks[index].is_null
    blocks[index] = recurrent._null_block
    assert (
        cache.publish_boundary_checkpoint(
            producer, producer.num_tokens - 1, kind="response"
        )
        is None
    )
    assert len(cache.boundary_checkpoints) == 0


def test_live_response_keeps_other_endpoints_staged_when_asked():
    """`live` composes with a slot set that still stages the other endpoints."""
    cache = manager(
        boundary_checkpoint_slot_allocation="full",
        recurrent_checkpoint_response_source="live",
        kda_state_recovery=True,
    )
    cold = request("cold", "cold")
    cold.recurrent_prefill_tail_boundary = 64
    assert allocate(cache, cold) is not None
    # Instruction, prompt and tail keep their staging pages; the response
    # endpoint does not take one.
    assert cold.boundary_checkpoint_slots == (
        0,
        2,
        3,
    )
    assert RESPONSE_CHECKPOINT_SLOT not in cold.boundary_checkpoint_slots
    assert len(cache._boundary_allocations[cold.request_id]) == 3 * WIDTH
    assert cold.boundary_checkpoint_blocks[RESPONSE_CHECKPOINT_SLOT] == (0,) * WIDTH
    cache.free(cold)
