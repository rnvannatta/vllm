# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill ladder: classify prefill by cost per step, not by kind.

The deployed scheduler splits a step by kind -- `is_prefill_chunk` means "has
prompt tokens left" -- so a 50-token tail and a 33.9k chunk pay the same
admission: a dedicated, serialized prefill step each. On this hardware that
step is a hole in every decode stream, and at 6.5k prefill tokens/sec a 4096
token hole is ~630 ms against a ~48 ms decode step.

This controller replaces that cut with two classes measured in the only
currency that matters, the tokens still to compute:

  little  0 < remaining <= little_tokens   rides the decode step
  big     remaining > little_tokens        gets a dedicated slot, 1 in N steps
  decode  remaining == 0                   the ordinary decode batch

Every step is one of five modes, chosen by step-counter arithmetic alone; no
clock is read, because the hardware is fixed and the rates are constants.

  decode_only  nothing is prefilling
  free         nothing is decoding, so prefill gets the whole budget
  oldest       the 1-in-N guarantee: the oldest pending prefill, then decodes
  little       decodes, then little prefills, shortest remaining first
  quiet        decodes only; big prefill deliberately waits for its slot

`quiet` is the design: the N-1 non-oldest slots serve little work only, so big
prefill cannot take decode time away, and when no little work is queued those
slots do no prefill at all. `free` is the bypass -- with nothing decoding there
is nothing to protect.

Two knobs bound a step's prefill work. `step_tokens` caps the prefill tokens
the whole step may schedule; `request_tokens` caps one request's bite. Both are
None for "no cap beyond the scheduler's own token budget".

`pack` decides whether little prefill shares a step with the decodes or gets
its own, alternating step. The order and the allowance are identical either
way, which is what makes the comparison a measurement of mixing rather than of
policy. See docs/PREFILL_NAKBA.md in the patuxent tree.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import chain
from typing import Literal

from vllm.v1.request import Request

LadderMode = Literal["decode_only", "free", "oldest", "little", "quiet"]
PrefillClass = Literal["decode", "little", "big"]

LocalPrefillPredicate = Callable[[Request], bool]
RunnableDecodePredicate = Callable[[Request], bool]


def remaining_prefill(request: Request) -> int:
    """Tokens this request still needs computed before it can decode."""
    return max(request.num_tokens - request.num_computed_tokens, 0)


def prefill_class(request: Request, little_tokens: int) -> PrefillClass:
    """Classify one request by the work it has left, not by how it started."""
    remaining = remaining_prefill(request)
    if remaining <= 0:
        return "decode"
    if remaining <= little_tokens:
        return "little"
    return "big"


@dataclass
class LadderStep:
    """One step's ladder decision."""

    mode: LadderMode
    order: list[str] = field(default_factory=list)
    step_tokens: int | None = None
    request_tokens: int | None = None
    oldest_id: str | None = None
    _allowed: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self._allowed = set(self.order)

    def allows(self, request_id: str) -> bool:
        """Whether this step's mode may schedule the request at all."""
        return request_id in self._allowed

    def clamp(self, num_tokens: int, budget_left: int) -> int:
        """Clip one prefill request's bite to this step's allowance."""
        if self.request_tokens is not None:
            num_tokens = min(num_tokens, self.request_tokens)
        return min(num_tokens, budget_left)


@dataclass
class PrefillLadder:
    """Step-local two-class prefill scheduling."""

    little_tokens: int
    allowance: int
    oldest_period: int
    big_tokens: int
    pack: bool
    little_latch: bool = False
    last_step: LadderStep | None = None
    mode_counts: dict[str, int] = field(default_factory=dict)

    def _step_tokens(self, configured: int) -> int | None:
        return configured or None

    def begin_step(
        self,
        *,
        running: Iterable[Request],
        waiting: Iterable[Request],
        skipped_waiting: Iterable[Request],
        current_step: int,
        has_runnable_decode: bool,
        admission_open: bool,
        is_local_prefill: LocalPrefillPredicate,
        is_runnable_decode: RunnableDecodePredicate,
    ) -> LadderStep:
        """Choose the step's mode and the order its requests are served in."""
        decodes: list[Request] = []
        prefill: list[Request] = []
        for request in running:
            if is_runnable_decode(request):
                decodes.append(request)
            elif is_local_prefill(request):
                prefill.append(request)
        # A request parked in the skipped queue still has to be visited, or a
        # finished KV transfer is never promoted and the request never runs.
        # They are not prefill work, so they cost the prefill budget nothing.
        housekeeping: list[str] = []
        if admission_open:
            seen = {request.request_id for request in decodes}
            seen.update(request.request_id for request in prefill)
            for request in chain(skipped_waiting, waiting):
                if request.request_id in seen:
                    continue
                seen.add(request.request_id)
                if is_local_prefill(request):
                    prefill.append(request)
                else:
                    housekeeping.append(request.request_id)

        little = [r for r in prefill if remaining_prefill(r) <= self.little_tokens]
        period = max(self.oldest_period, 1)
        if not prefill:
            mode: LadderMode = "decode_only"
        elif not has_runnable_decode:
            # Nothing to protect: an idle GPU must not crawl at the duty cycle.
            mode = "free"
        elif current_step % period == 0:
            mode = "oldest"
        elif little:
            mode = "little"
        else:
            # The guarantee: the N-1 non-oldest slots do no big prefill at all.
            mode = "quiet"

        if mode != "little":
            self.little_latch = False

        order: list[str]
        step_tokens: int | None
        request_tokens: int | None
        oldest_id: str | None = None
        if mode == "decode_only":
            order = [r.request_id for r in _fcfs(decodes)]
            step_tokens, request_tokens = 0, 0
        elif mode == "free":
            order = [r.request_id for r in _sjf(prefill)]
            step_tokens = None
            request_tokens = self._step_tokens(self.big_tokens)
        elif mode == "oldest":
            oldest = min(prefill, key=lambda r: (r.arrival_time, r.request_id))
            oldest_id = oldest.request_id
            order = [oldest_id]
            order.extend(r.request_id for r in _fcfs(decodes))
            step_tokens = self._step_tokens(self.big_tokens)
            request_tokens = step_tokens
        elif mode == "little":
            if self.pack:
                order = [r.request_id for r in _fcfs(decodes)]
                order.extend(r.request_id for r in _sjf(little))
            elif self.little_latch:
                # Second half of the pair: the decodes alone.
                order = [r.request_id for r in _fcfs(decodes)]
                self.little_latch = False
            else:
                # First half of the pair: little prefill alone.
                order = [r.request_id for r in _sjf(little)]
                self.little_latch = True
            step_tokens = self._step_tokens(self.allowance)
            request_tokens = step_tokens
        else:
            order = [r.request_id for r in _fcfs(decodes)]
            step_tokens, request_tokens = 0, 0

        step = LadderStep(
            mode=mode,
            order=[*housekeeping, *order],
            step_tokens=step_tokens,
            request_tokens=request_tokens,
            oldest_id=oldest_id,
        )
        self.last_step = step
        self.mode_counts[mode] = self.mode_counts.get(mode, 0) + 1
        return step

    def defers_prefill(self, step: LadderStep) -> bool:
        """Whether this step schedules no prefill work at all."""
        return step.mode in ("decode_only", "quiet")


def _sjf(requests: Iterable[Request]) -> list[Request]:
    """Shortest remaining first: optimal for mean flow time, and preemption
    is free because a paused chunk just continues next step."""
    return sorted(
        requests,
        key=lambda r: (remaining_prefill(r), r.arrival_time, r.request_id),
    )


def _fcfs(requests: Iterable[Request]) -> list[Request]:
    return sorted(requests, key=lambda r: (r.arrival_time, r.request_id))
