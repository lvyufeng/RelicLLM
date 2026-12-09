"""Plan token iterations for one shared engine without owning tokens or tensors.

One driver owns this planner. Workers execute the ordered spans of its tick, not their
own schedules. The driver supplies input token IDs, retains sampled tokens and model
state, and reports completion only after all workers have stopped using the tick's
slots. A returned retired handle releases the logical reservation; the driver must
finish physical cleanup before dispatching work for a new epoch of that slot.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .core import AdmissionRefused


__all__ = ["AdmissionRefused", "IterationPlanner", "SlotHandle", "TickPlan", "TokenSpan"]


@dataclass(frozen=True, slots=True)
class SlotHandle:
    """Identify one lifetime of a slot; request IDs can be reused after retirement."""

    request_id: str
    slot: int
    epoch: int


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """Consume ``length`` input tokens from absolute position ``start``.

    ``emit`` asks the driver to sample one token from the last position's output.
    A final prefill span can emit before any decode span: the next decode span
    consumes that sampled token, not the last token of the prompt again.
    """

    request_id: str
    slot: int
    epoch: int
    start: int
    length: int
    emit: bool

    @property
    def handle(self) -> SlotHandle:
        return SlotHandle(self.request_id, self.slot, self.epoch)


@dataclass(frozen=True, slots=True)
class TickPlan:
    """An immutable, ordered batch of spans that workers execute together."""

    tick_id: int
    kind: Literal["decode", "prefill"]
    spans: tuple[TokenSpan, ...]


@dataclass(slots=True)
class _LiveRequest:
    handle: SlotHandle
    prompt_tokens: int
    max_new_tokens: int
    computed: int = 0
    emitted: int = 0
    cancelled: bool = False

    @property
    def reservation(self) -> int:
        return self.prompt_tokens + self.max_new_tokens

    def span(self, length: int, *, emit: bool) -> TokenSpan:
        handle = self.handle
        return TokenSpan(handle.request_id, handle.slot, handle.epoch, self.computed, length, emit)


def _require_int(name: str, value: int, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _parse_span_fixture(text: str | None) -> dict[tuple[int, int], int] | None:
    """Parse an explicit prefill span table, keyed by (chunk, computed) -> span length.

    The pinned vLLM scheduler splits a 4096-token prompt at a block-aligned boundary
    rather than at the chunk size, so a paired measurement has to reproduce that split
    exactly. This table is how a benchmark states the split it measured; ``None`` keeps
    the plain chunking this planner uses in production.
    """
    if not text:
        return None
    import json

    table = json.loads(text)
    if not isinstance(table, dict):
        raise ValueError("the prefill span fixture must be a JSON object")
    parsed: dict[tuple[int, int], int] = {}
    for key, length in table.items():
        chunk, _, computed = str(key).partition(":")
        if not chunk.isdigit() or not computed.isdigit() or not isinstance(length, int) or length < 1:
            raise ValueError(f"span fixture entry {key!r} must be 'chunk:computed' -> positive length")
        parsed[(int(chunk), int(computed))] = length
    return parsed


class IterationPlanner:
    """Reserve logical context at admission and issue one in-flight tick at a time.

    Decode batches all ready rows in ascending slot order, with one input token
    per row. Prefill processes one bounded chunk in round-robin slot order. When
    both are ready, at most ``max_decode_ticks_before_prefill`` decode ticks are
    issued before another prefill chunk. No waiting queue is owned here: the
    driver may queue or reject requests refused for lack of slots or positions.
    """

    def __init__(
        self,
        *,
        max_live_requests: int = 4,
        max_context_positions: int = 1_048_576,
        total_kv_positions: int = 4_194_304,
        prefill_chunk_tokens: int = 128,
        max_decode_ticks_before_prefill: int = 1,
        prefill_span_fixture: str | None = None,
    ) -> None:
        _require_int("max_live_requests", max_live_requests, 1)
        _require_int("max_context_positions", max_context_positions, 1)
        _require_int("total_kv_positions", total_kv_positions, 1)
        _require_int("prefill_chunk_tokens", prefill_chunk_tokens, 1)
        _require_int("max_decode_ticks_before_prefill", max_decode_ticks_before_prefill, 1)
        self._span_fixture = _parse_span_fixture(prefill_span_fixture)
        self._slots: list[_LiveRequest | None] = [None] * max_live_requests
        self._epochs = [0] * max_live_requests
        self._max_context_positions = max_context_positions
        self._total_kv_positions = total_kv_positions
        self._prefill_chunk_tokens = prefill_chunk_tokens
        self._decode_limit = max_decode_ticks_before_prefill
        self._reserved_positions = 0
        self._prefill_cursor = 0
        self._decode_ticks = 0
        self._next_tick_id = 1
        self._in_flight: TickPlan | None = None

    @property
    def reserved_positions(self) -> int:
        """Sum of full prompt and output budgets still reserved by live requests."""
        return self._reserved_positions

    @property
    def live_count(self) -> int:
        """Active or cancelling slots that have not yet been released."""
        return sum(row is not None for row in self._slots)

    def admit(self, request_id: str, prompt_tokens: int, max_new_tokens: int) -> SlotHandle:
        """Reserve ``prompt_tokens + max_new_tokens`` or refuse without changing state.

        A prompt includes any driver-inserted special tokens and must be nonempty.
        An output budget of zero schedules prefill only, without sampling.
        """
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        _require_int("prompt_tokens", prompt_tokens, 1)
        _require_int("max_new_tokens", max_new_tokens, 0)
        positions = prompt_tokens + max_new_tokens
        if positions > self._max_context_positions:
            raise AdmissionRefused(
                f"request {request_id!r} needs {positions} positions; "
                f"per-request limit is {self._max_context_positions}"
            )
        if any(row is not None and row.handle.request_id == request_id for row in self._slots):
            raise AdmissionRefused(f"request {request_id!r} is already live")
        slot = next((i for i, row in enumerate(self._slots) if row is None), None)
        if slot is None:
            raise AdmissionRefused(f"all {len(self._slots)} live request slots are occupied")
        available = self._total_kv_positions - self._reserved_positions
        if positions > available:
            raise AdmissionRefused(
                f"request {request_id!r} needs {positions} positions; "
                f"only {available} of {self._total_kv_positions} total KV positions are available"
            )
        self._epochs[slot] += 1
        handle = SlotHandle(request_id, slot, self._epochs[slot])
        self._slots[slot] = _LiveRequest(handle, prompt_tokens, max_new_tokens)
        self._reserved_positions += positions
        return handle

    def _next_prefill(self) -> _LiveRequest | None:
        slots = len(self._slots)
        for offset in range(slots):
            row = self._slots[(self._prefill_cursor + offset) % slots]
            if row is not None and row.computed < row.prompt_tokens:
                return row
        return None

    def plan_next(self) -> TickPlan | None:
        """Issue the next tick, or return ``None`` if no requests are live.

        Planning never advances token accounting. The caller must complete or
        abort this exact plan before asking for another one.
        """
        if self._in_flight is not None:
            raise RuntimeError(f"tick {self._in_flight.tick_id} is still in flight")
        decode = tuple(
            row.span(1, emit=True)
            for row in self._slots
            if row is not None and row.computed >= row.prompt_tokens
        )
        prefill = self._next_prefill()
        if decode and (prefill is None or self._decode_ticks < self._decode_limit):
            tick = TickPlan(self._next_tick_id, "decode", decode)
            self._decode_ticks = min(self._decode_ticks + 1, self._decode_limit)
        elif prefill is not None:
            remaining = prefill.prompt_tokens - prefill.computed
            length = min(self._prefill_chunk_tokens, remaining)
            if self._span_fixture is not None:
                # An explicit table states the split a paired measurement used. A span it
                # does not name falls back to plain chunking rather than being invented.
                length = self._span_fixture.get(
                    (self._prefill_chunk_tokens, prefill.computed), length)
                length = min(length, remaining)
            emit = length == remaining and prefill.max_new_tokens > 0
            tick = TickPlan(self._next_tick_id, "prefill", (prefill.span(length, emit=emit),))
            self._prefill_cursor = (prefill.handle.slot + 1) % len(self._slots)
            self._decode_ticks = 0
        else:
            return None
        self._next_tick_id += 1
        self._in_flight = tick
        return tick

    def complete(
        self,
        tick: TickPlan,
        *,
        finished: Iterable[SlotHandle] = (),
        failed: Iterable[SlotHandle] = (),
    ) -> tuple[SlotHandle, ...]:
        """Commit successful spans and return retired handles in tick order.

        Each successful span accounts for all its input positions and, if it
        emits, one generated token (including one that signalled EOS). The final
        sampled token counts toward the reservation but is never fed back just
        to fill the last KV position. The driver lists early successful stops
        in ``finished`` and unsuccessful rows in ``failed``. Failures and
        deferred cancels retire without advancing their logical counters.
        Output whose row failed or was cancelled is not publishable. Workers
        must be drained even for a failed tick.
        """
        if self._in_flight is None or tick is not self._in_flight:
            raise RuntimeError("not the current in-flight tick")
        handles = {span.handle for span in tick.spans}
        finished_handles, failed_handles = set(finished), set(failed)
        if (finished_handles | failed_handles) - handles:
            raise ValueError("completion contains a handle not scheduled in this tick")
        if finished_handles & failed_handles:
            raise ValueError("a span cannot be both finished and failed")

        retired = []
        for span in tick.spans:
            row = self._slots[span.slot]
            # Cancellation of an in-flight row never clears or reuses its slot.
            assert row is not None and row.handle == span.handle
            handle = row.handle
            if handle in failed_handles or row.cancelled:
                retired.append(self._retire(row))
                continue
            row.computed += span.length
            row.emitted += int(span.emit)
            if handle in finished_handles or (
                row.computed >= row.prompt_tokens and row.emitted == row.max_new_tokens
            ):
                retired.append(self._retire(row))
        self._in_flight = None
        return tuple(retired)

    def abort(self, tick: TickPlan) -> tuple[SlotHandle, ...]:
        """Fail all spans of a drained tick; requests not scheduled stay live."""
        return self.complete(tick, failed=(span.handle for span in tick.spans))

    def cancel(self, handle: SlotHandle) -> bool:
        """Release a live slot now, or defer its release if a tick still uses it.

        ``True`` means the slot was retired immediately. ``False`` means a stale
        handle or an in-flight cancellation, which is returned by ``complete``
        or ``abort``. Call from the driver thread, not an HTTP callback thread.
        """
        if not 0 <= handle.slot < len(self._slots):
            return False
        row = self._slots[handle.slot]
        if row is None or row.handle != handle:
            return False
        if self._in_flight is not None and any(
            span.slot == handle.slot for span in self._in_flight.spans
        ):
            row.cancelled = True
            return False
        self._retire(row)
        return True

    def _retire(self, row: _LiveRequest) -> SlotHandle:
        self._slots[row.handle.slot] = None
        self._reserved_positions -= row.reservation
        return row.handle
