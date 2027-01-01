# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The bandaid scheduler's decision logic, with no engine around it."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.bandaid_scheduler import (
    BandaidStep,
    BandaidScheduler,
    bandaid_class,
    remaining_prefill,
)

pytestmark = pytest.mark.cpu_test


def request(
    request_id: str,
    num_tokens: int,
    *,
    computed: int = 0,
    arrival: float = 0.0,
):
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        num_computed_tokens=computed,
        arrival_time=arrival,
    )


def is_local_prefill(req) -> bool:
    return req.num_computed_tokens < req.num_tokens


def is_runnable_decode(req) -> bool:
    return req.num_computed_tokens >= req.num_tokens


def make_scheduler(**kwargs) -> BandaidScheduler:
    config = dict(
        rip_threshold=1024,
        rip_tokens=256,
        period=4,
        peel_tokens=1024,
        pack_decode=True,
    )
    config.update(kwargs)
    return BandaidScheduler(**config)


def step(controller, running=(), waiting=(), skipped=(), current_step=1, open=True):
    return controller.begin_step(
        running=list(running),
        waiting=list(waiting),
        skipped_waiting=list(skipped),
        current_step=current_step,
        has_runnable_decode=any(is_runnable_decode(r) for r in running),
        admission_open=open,
        is_local_prefill=is_local_prefill,
        is_runnable_decode=is_runnable_decode,
    )


def test_remaining_prefill_never_goes_negative():
    assert remaining_prefill(request("a", 10, computed=4)) == 6
    assert remaining_prefill(request("a", 10, computed=12)) == 0


@pytest.mark.parametrize(
    ("num_tokens", "computed", "expected"),
    [
        (10, 0, "rip"),
        (1024, 0, "rip"),
        (1025, 0, "peel"),
        (10, 10, "decode"),
        (10, 12, "decode"),
    ],
)
def test_classification_is_by_remaining_tokens(num_tokens, computed, expected):
    assert bandaid_class(request("a", num_tokens, computed=computed), 1024) == expected


def test_last_rip_tokens_of_a_peel_prefill_flip_class():
    # The same request is peel, then rip, then a decode stream, without
    # anything but its own progress changing.
    req = request("a", 3000)
    assert bandaid_class(req, 1024) == "peel"
    req.num_computed_tokens = 2500
    assert bandaid_class(req, 1024) == "rip"
    req.num_computed_tokens = 3000
    assert bandaid_class(req, 1024) == "decode"


def test_no_prefill_is_decode_only():
    controller = make_scheduler()
    decided = step(controller, running=[request("d", 8, computed=8)])
    assert decided.mode == "decode_only"
    assert decided.order == ["d"]
    assert controller.defers_prefill(decided)


def test_nothing_decoding_runs_prefill_free():
    controller = make_scheduler()
    decided = step(controller, running=[request("peel", 4000), request("tail", 100)])
    assert decided.mode == "free"
    # Shortest remaining first, and no duty cycle: an idle GPU prefills.
    assert decided.order == ["tail", "peel"]
    assert decided.request_tokens == 1024
    assert decided.step_tokens is None
    assert not controller.defers_prefill(decided)


def test_peel_slot_serves_the_oldest_regardless_of_size():
    controller = make_scheduler(period=4)
    decided = step(
        controller,
        running=[request("decode", 8, computed=8)],
        waiting=[request("young", 100, arrival=2.0), request("old", 40000, arrival=1.0)],
        current_step=4,
    )
    assert decided.mode == "peel"
    assert decided.oldest_id == "old"
    assert decided.order == ["old", "decode"]
    assert decided.step_tokens == 1024
    assert decided.request_tokens == 1024


def test_peel_re_wins_its_own_slot_until_it_finishes():
    controller = make_scheduler(period=4)
    big = request("peel", 40000, arrival=1.0)
    for current_step in (4, 8, 12):
        decided = step(
            controller,
            running=[request("decode", 8, computed=8)],
            waiting=[big, request("young", 100, arrival=2.0)],
            current_step=current_step,
        )
        assert decided.oldest_id == "peel"


def test_rip_slot_packs_decodes_then_shortest_rip_first():
    controller = make_scheduler()
    decided = step(
        controller,
        running=[
            request("decode", 8, computed=8),
            request("tail-long", 900, computed=100),
            request("tail-short", 300, computed=250),
        ],
        waiting=[request("cold", 100, arrival=5.0)],
        current_step=1,
    )
    assert decided.mode == "rip"
    # Decodes first, then rip work smallest-remaining first. A waiting
    # request's remaining work is its whole prompt.
    assert decided.order == ["decode", "tail-short", "cold", "tail-long"]
    assert decided.step_tokens == 256
    assert decided.request_tokens == 256


def test_quiet_slot_schedules_no_prefill():
    controller = make_scheduler(period=4)
    decided = step(
        controller,
        running=[request("decode", 8, computed=8), request("peel", 40000)],
        current_step=2,
    )
    assert decided.mode == "quiet"
    assert decided.order == ["decode"]
    assert controller.defers_prefill(decided)


def test_pack_off_alternates_two_steps_with_the_same_rip_tokens():
    controller = make_scheduler(pack_decode=False)
    running = [request("decode", 8, computed=8), request("tail", 300, computed=200)]

    first = step(controller, running=running, current_step=1)
    assert first.mode == "rip"
    assert first.order == ["tail"]  # the dedicated half: prefill only
    assert first.step_tokens == 256

    second = step(controller, running=running, current_step=2)
    assert second.mode == "rip"
    assert second.order == ["decode"]  # the decode half: no prefill

    third = step(controller, running=running, current_step=3)
    assert third.order == ["tail"]


def test_pack_on_keeps_the_two_classes_in_one_step():
    controller = make_scheduler(pack_decode=True)
    running = [request("decode", 8, computed=8), request("tail", 300, computed=200)]
    decided = step(controller, running=running, current_step=1)
    assert decided.order == ["decode", "tail"]


def test_blocked_requests_are_always_visited():
    # A request parked in the skipped queue must stay reachable, or a finished
    # KV transfer is never promoted. It has no local prefill left, so it is not
    # a prefill candidate -- which is exactly why it needs its own slot in the
    # order.
    controller = make_scheduler(period=4)
    parked = request("parked", 40000, computed=40000)
    decided = step(
        controller,
        running=[request("decode", 8, computed=8)],
        skipped=[parked],
        current_step=2,
    )
    assert decided.mode == "decode_only"
    assert "parked" in decided.order
    assert decided.allows("parked")


def test_rip_tokens_zero_means_no_cap():
    controller = make_scheduler(rip_tokens=0, peel_tokens=0)
    decided = step(controller, running=[request("tail", 300)])
    assert decided.step_tokens is None
    assert decided.request_tokens is None


def test_clamp_applies_the_bite_and_the_step_budget():
    decided = BandaidStep(
        mode="rip", order=["a"], step_tokens=300, request_tokens=256
    )
    assert decided.clamp(1000, budget_left=300) == 256
    assert decided.clamp(1000, budget_left=100) == 100
    assert decided.clamp(10, budget_left=300) == 10


def test_admission_closed_excludes_queued_requests():
    controller = make_scheduler(period=4)
    decided = step(
        controller,
        running=[request("decode", 8, computed=8)],
        waiting=[request("tail", 100, arrival=1.0)],
        current_step=4,
        open=False,
    )
    assert decided.mode == "decode_only"
    assert "tail" not in decided.order


def test_mode_counts_record_every_step():
    controller = make_scheduler(period=2)
    running = [request("decode", 8, computed=8)]
    step(controller, running=running, current_step=1)
    step(controller, running=running, current_step=2)
    step(controller, running=running, current_step=3)
    assert controller.mode_counts["decode_only"] == 3
