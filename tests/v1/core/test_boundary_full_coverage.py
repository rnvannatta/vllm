# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A checkpoint may not answer a request that has nothing left to compute.

The reply endpoint is the index of the reply's last token, so a one-token
reply publishes an endpoint at exactly the prompt's length. A later request
with that same prompt then hits a checkpoint that already covers every token
it owns: ``num_new_tokens`` is zero, and without an auxiliary page there is no
stored hidden state to produce the last position's logits from. Under
``full``/``staged`` the prompt endpoint is at the same position but carries an
auxiliary page, which is why only the live reply endpoint exposes this.
"""

import pytest

from tests.v1.core.test_boundary_admission import (
    drain,
    initialize_hash as initialize_hash,
    manager,
    request,
)
from tests.v1.core.test_prefix_caching import make_request
from vllm.utils.hashing import sha256
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def live(**kwargs):
    return manager(
        boundary_checkpoint_slot_allocation="response",
        recurrent_checkpoint_response_source="live",
        kda_state_recovery=True,
        **kwargs,
    )


def publish_one_token_reply(cache, name="producer", salt="a"):
    """Prefill a 140-token prompt, decode one token, publish its endpoint."""
    producer = request(name, salt)
    cache.get_computed_blocks(producer)
    assert cache.allocate_slots(producer, 140, num_lookahead_tokens=3) is not None
    producer.num_computed_tokens = 140
    drain(cache)
    producer.append_output_token_ids([900])
    assert cache.allocate_slots(producer, 1, num_lookahead_tokens=3) is not None
    producer.num_computed_tokens = 141
    drain(cache)
    producer.status = RequestStatus.FINISHED_STOPPED
    checkpoint = cache.publish_boundary_checkpoint(
        producer, producer.num_tokens - 1, kind="response"
    )
    assert checkpoint is not None
    # The endpoint is the index of the reply's last token: the prompt's length.
    assert checkpoint.num_tokens == 140
    assert checkpoint.auxiliary_block_ids == ()
    cache.free(producer)
    return checkpoint


def same_prompt(name, salt="a"):
    """The request that re-sends the one-token reply's prompt unchanged."""
    result = make_request(name, list(range(140)), 16, sha256, cache_salt=salt)
    result.max_tokens = result.sampling_params.max_tokens = 256
    return result


def test_a_live_endpoint_at_the_prompt_length_is_not_offered():
    cache = live()
    publish_one_token_reply(cache)

    again = same_prompt("again")
    assert again.num_tokens == 140
    # Nothing is left to compute and there is no auxiliary page to read the
    # last position's logits from, so this checkpoint cannot answer it.
    assert cache.boundary_checkpoints.find(again, again.num_tokens) is None
    _, computed, _ = cache.get_computed_blocks(again)
    assert computed == 0


def test_a_staged_endpoint_at_the_prompt_length_is_still_offered():
    """The auxiliary page is what makes a full-coverage hit schedulable."""
    cache = manager(
        boundary_checkpoint_slot_allocation="full",
        recurrent_checkpoint_response_source="staged",
    )
    cold = request("cold", "a")
    cache.get_computed_blocks(cold)
    assert cache.allocate_slots(cold, 140, num_lookahead_tokens=3) is not None
    cold.num_computed_tokens = 140
    drain(cache)
    cold.status = RequestStatus.FINISHED_STOPPED
    checkpoint = cache.publish_boundary_checkpoint(cold, 140, kind="prompt")
    assert checkpoint is not None
    assert checkpoint.auxiliary_block_ids
    cache.free(cold)

    again = same_prompt("again")
    assert cache.boundary_checkpoints.find(again, again.num_tokens) is checkpoint
    _, computed, _ = cache.get_computed_blocks(again)
    assert computed == again.num_tokens


def test_an_auxiliary_less_import_reserves_no_auxiliary_page():
    cache = live()
    consumer = request("consumer")
    checkpoint = cache.reserve_external_boundary_checkpoint(
        consumer,
        100,
        cache.boundary_checkpoint_page_positions(100),
        draft_prefix_len=99,
        kind="response",
        num_ranks=2,
        auxiliary=False,
    )
    assert checkpoint is not None
    assert checkpoint.auxiliary_block_ids == ()
    cache.discard_external_boundary_checkpoint(checkpoint.checkpoint_id)

    with pytest.raises(ValueError, match="leave a token"):
        cache.reserve_external_boundary_checkpoint(
            consumer,
            consumer.num_tokens,
            cache.boundary_checkpoint_page_positions(consumer.num_tokens),
            draft_prefix_len=consumer.num_tokens - 1,
            kind="response",
            num_ranks=2,
            auxiliary=False,
        )
