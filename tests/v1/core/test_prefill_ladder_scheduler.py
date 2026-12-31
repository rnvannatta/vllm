# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The prefill ladder end to end: which requests one step actually serves."""

import pytest

from vllm.config import SchedulerConfig
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def opt_model_path(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"architectures":["OPTForCausalLM"],"model_type":"opt",'
        '"max_position_embeddings":32768}'
    )
    return str(tmp_path)


def _update(scheduler, output) -> None:
    req_ids = list(output.num_scheduled_tokens)
    sampled_token_ids = [
        [] if scheduler.requests[req_id].is_prefill_chunk else [0]
        for req_id in req_ids
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=sampled_token_ids,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def _ladder_scheduler(opt_model_path, **kwargs):
    config = dict(
        model=opt_model_path,
        skip_tokenizer_init=True,
        device="cpu",
        prefill_ladder=True,
        prefill_ladder_k=32,
        prefill_ladder_allowance=16,
        prefill_ladder_oldest_period=8,
        block_size=16,
    )
    config.update(kwargs)
    return create_scheduler(**config)


def _establish_decode(scheduler, req_id: str = "decode"):
    (request,) = create_requests(
        num_requests=1, num_tokens=4, max_tokens=100, req_ids=[req_id]
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    _update(scheduler, output)
    assert not request.is_prefill_chunk
    return request


def _add(scheduler, req_id: str, num_tokens: int):
    (request,) = create_requests(
        num_requests=1, num_tokens=num_tokens, max_tokens=100, req_ids=[req_id]
    )
    scheduler.add_request(request)
    return request


def test_little_prefill_shares_the_decode_step(opt_model_path):
    scheduler = _ladder_scheduler(opt_model_path, prefill_ladder_pack=True)
    _establish_decode(scheduler)
    _add(scheduler, "tail", 24)

    output = scheduler.schedule()

    assert "decode" in output.num_scheduled_tokens
    assert output.num_scheduled_tokens["tail"] == 16
    assert scheduler.prefill_ladder.last_step.mode == "little"


def test_quiet_slot_defers_a_big_prefill(opt_model_path):
    scheduler = _ladder_scheduler(opt_model_path)
    _establish_decode(scheduler)
    _add(scheduler, "big", 64)

    output = scheduler.schedule()

    assert "decode" in output.num_scheduled_tokens
    assert "big" not in output.num_scheduled_tokens
    assert scheduler.prefill_ladder.last_step.mode == "quiet"
    assert scheduler.waiting


def test_oldest_slot_admits_the_big_prefill(opt_model_path):
    scheduler = _ladder_scheduler(opt_model_path, prefill_ladder_oldest_period=2)
    _establish_decode(scheduler)
    _add(scheduler, "big", 64)

    # current_step is now 1, so the next schedule() is the 1-in-2 slot.
    output = scheduler.schedule()

    assert scheduler.prefill_ladder.last_step.mode == "oldest"
    assert output.num_scheduled_tokens["big"] == 64


def test_oldest_slot_caps_the_bite(opt_model_path):
    scheduler = _ladder_scheduler(
        opt_model_path,
        prefill_ladder_oldest_period=2,
        prefill_ladder_big_tokens=32,
    )
    _establish_decode(scheduler)
    _add(scheduler, "big", 64)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens["big"] == 32


def test_without_a_decode_the_prefill_runs_free(opt_model_path):
    scheduler = _ladder_scheduler(opt_model_path)
    _add(scheduler, "big", 64)

    output = scheduler.schedule()

    assert scheduler.prefill_ladder.last_step.mode == "free"
    assert output.num_scheduled_tokens["big"] == 64


def test_pack_off_alternates_dedicated_steps(opt_model_path):
    scheduler = _ladder_scheduler(opt_model_path, prefill_ladder_pack=False)
    _establish_decode(scheduler)
    _add(scheduler, "tail", 24)

    first = scheduler.schedule()
    assert first.num_scheduled_tokens.keys() == {"tail"}
    _update(scheduler, first)

    second = scheduler.schedule()
    assert second.num_scheduled_tokens.keys() == {"decode"}


def test_allowance_below_the_block_size_is_rejected(opt_model_path):
    with pytest.raises(ValueError, match="prefill_ladder_allowance"):
        _ladder_scheduler(opt_model_path, prefill_ladder_allowance=8)


def test_ladder_clears_the_share_controller():
    # The serving profile ships prefill-compute-share 0.4, so the ladder has to
    # take precedence over it rather than refuse to start.
    config = SchedulerConfig(
        max_model_len=128,
        is_encoder_decoder=False,
        prefill_ladder=True,
        prefill_ladder_k=32,
        prefill_ladder_oldest_period=8,
        prefill_compute_share=0.4,
        max_parallel_prefills=4,
    )
    assert config.prefill_compute_share is None
    assert config.max_parallel_prefills == 1
    assert config.prefill_policy == "round-robin"


def test_ladder_requires_an_oldest_period():
    with pytest.raises(ValueError, match="prefill_ladder_oldest_period"):
        SchedulerConfig(
            max_model_len=128,
            is_encoder_decoder=False,
            prefill_ladder=True,
            prefill_ladder_k=32,
        )


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("ladder", [False, True])
def test_preemption_never_schedules_a_victim(opt_model_path, policy, ladder):
    # A pool too small for everything forces preemption. A request that was
    # preempted earlier in the pass must not be scheduled later in the same
    # pass -- the pass walks a snapshot of the running queue, so the victim is
    # skipped by id rather than by a cursor fixup.
    scheduler = create_scheduler(
        model=opt_model_path,
        skip_tokenizer_init=True,
        device="cpu",
        num_blocks=8,
        block_size=16,
        scheduling_policy=policy,
        prefill_ladder=ladder,
        prefill_ladder_k=32,
        prefill_ladder_allowance=16,
        prefill_ladder_oldest_period=8,
    )
    for index in range(6):
        _add(scheduler, f"req{index}", 100)

    output = scheduler.schedule()

    scheduled = set(output.num_scheduled_tokens)
    preempted = set(output.preempted_req_ids)
    assert not (scheduled & preempted)
    assert len(scheduled) <= scheduler.max_num_running_reqs
