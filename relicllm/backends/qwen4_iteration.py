"""One rank-0 Qwen4 token driver and its ordered, rank-local execution protocol."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from relicllm.api import BackendUnavailableError, ConfigurationError, RequestCancelledError
from relicllm.scheduler.iteration import AdmissionRefused, IterationPlanner, SlotHandle, TickPlan


@dataclass(slots=True)
class IterationRequest:
    request_id: str
    prompt: list[int]
    budget: int
    streamer: Any = None
    events: queue.Queue | None = None
    # Retire the active request ID and report whether a concurrent DELETE won.
    on_retire: Callable[[str], bool] | None = None
    submitted: float = field(default_factory=time.perf_counter)
    result: Future = field(default_factory=Future)
    cancelled: threading.Event = field(default_factory=threading.Event)
    tokens: list[int] = field(default_factory=list)
    prefill_seconds: float = 0.0
    first_at: float = 0.0
    last_at: float = 0.0
    reason: str = "length"


class IterationInbox(queue.Queue):
    """Non-blocking producer; one extra slot is reserved for the terminal sentinel."""

    def __init__(self, depth: int = 64):
        super().__init__(maxsize=depth + 1)
        self.depth = depth

    def put(self, item, block=True, timeout=None):
        if item is not None and self.qsize() >= self.depth:
            raise RequestCancelledError("the Qwen4 stream reader is not keeping up")
        super().put(item, block=False)


class Qwen4IterationRank:
    """Rank-local slot epochs and state, advanced only by rank 0's messages."""

    def __init__(self, model, ctx, *, lanes: int, context: int, control_group=None, bell=None):
        self.control_group = control_group
        self.bell = bell
        self.model = model
        self.ctx = ctx
        self.context = context
        self.slots: list[tuple[int, Any] | None] = [None] * lanes
        self.last_epochs = [0] * lanes
        self.last_tick = 0
        self._limits = [0] * lanes
        self.peer_metrics: dict[str, float] = {}
        self._retired_stats = {key: 0 for key in self._COUNTERS}
        self._peaks = {key: 0 for key in self._GAUGES}
        layers = getattr(model, "local_layers", ())
        bank = getattr(layers[0], "moe", None) if layers else None
        self.expert_bank = bank if hasattr(bank, "resident_bytes") else None

    _GAUGES = ("host_kv_bytes", "host_kv_mapped_bytes", "index_bytes")
    _COUNTERS = (
        "h2d_kv_bytes", "h2d_index_bytes", "d2h_kv_bytes", "d2h_index_bytes", "staged_unique_rows",
        "stage_calls", "scored_group_pairs", "prefill_prefix_calls", "prefill_prefix_h2d_bytes",
        "prefill_prefix_ooms",
    )

    @staticmethod
    def _stats(cache):
        for layer in getattr(cache, "layers", ()):
            stats = getattr(layer, "stats", None)
            if callable(stats):
                yield stats()

    def metrics(self) -> dict[str, float]:
        values = {**dict.fromkeys(self._GAUGES, 0), **self._retired_stats}
        for owner in self.slots:
            if owner is not None:
                for stats in self._stats(owner[1]):
                    for key in values:
                        values[key] += stats.get(key, 0)
        for key, peak in self._peaks.items():
            self._peaks[key] = max(peak, values[key])
        metrics = {
            **{f"qwen4_rank_{self.ctx.rank}_{key}": float(values[key]) for key in self._GAUGES},
            **{f"qwen4_rank_{self.ctx.rank}_{key}_total": float(values[key]) for key in self._COUNTERS},
            **{f"qwen4_rank_{self.ctx.rank}_peak_{key}": float(value) for key, value in self._peaks.items()},
        }
        bank = self.expert_bank
        if bank is not None:
            prefix = f"qwen4_rank_{self.ctx.rank}_expert_"
            metrics[prefix + "resident_bytes"] = float(bank.resident_bytes)
            metrics[prefix + "stage_bytes_total"] = float(bank.stage_bytes)
            metrics[prefix + "stage_calls_total"] = float(bank.stage_calls)
            metrics[prefix + "calls_total"] = float(bank.calls)
            metrics[prefix + "grouped_calls_total"] = float(bank.grouped_calls)
        return metrics

    def memory_summary(self) -> dict[str, float]:
        current = self.metrics()
        if self.ctx.device.type == "cuda":
            current[f"qwen4_rank_{self.ctx.rank}_device_peak_allocated_bytes"] = float(
                torch.cuda.max_memory_allocated(self.ctx.device)
            )
            current[f"qwen4_rank_{self.ctx.rank}_device_peak_reserved_bytes"] = float(
                torch.cuda.max_memory_reserved(self.ctx.device)
            )
            # VmPin does not account for every CUDA host allocation. On PyTorch releases
            # that expose the host allocator, report its high-water marks separately.
            host_memory_stats = getattr(torch.cuda, "host_memory_stats", None)
            if host_memory_stats is not None:
                pinned = host_memory_stats()
                for kind in ("allocated", "reserved"):
                    peak = pinned.get(f"{kind}_bytes.peak")
                    if peak is not None:
                        current[f"qwen4_rank_{self.ctx.rank}_pinned_peak_{kind}_bytes"] = float(peak)
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("VmRSS", "VmHWM", "VmPin", "VmSize", "VmPeak"):
                    current[f"qwen4_rank_{self.ctx.rank}_{key.lower()}_bytes"] = float(int(value.split()[0]) * 1024)
        except OSError:
            pass
        return current

    def exchange(self, payload=None):
        """Send CPU control messages over Gloo, leaving NCCL for tensor collectives."""
        import torch.distributed as dist

        # Park idle workers before entering a collective with a bounded active timeout.
        if self.bell is not None:
            if self.ctx.rank == 0:
                self.bell.ring()
            else:
                self.bell.wait()
        box = [payload]
        device = torch.device("cpu") if self.control_group is not None else self.ctx.device
        dist.broadcast_object_list(box, src=0, device=device, group=self.control_group)
        return box[0]

    def close_control(self) -> None:
        if self.bell is not None:
            self.bell.close()

    def sample_metrics(self) -> None:
        if self.control_group is None:
            return
        import torch.distributed as dist

        summary = self.memory_summary()
        all_ranks = [{} for _ in range(self.ctx.world_size)] if self.ctx.rank == 0 else None
        # Object gather allocates temporary tensors that Gloo writes on a background thread.
        with torch.inference_mode(False):
            dist.gather_object(summary, all_ranks, dst=0, group=self.control_group)
        if all_ranks is not None:
            self.peer_metrics = {key: value for rank in all_ranks[1:] for key, value in rank.items()}

    @torch.inference_mode()
    def execute(self, message: Mapping[str, Any]) -> list[int]:
        out = self._execute(message)
        if message.get("sample_metrics"):
            self.sample_metrics()
        return out

    def _execute(self, message: Mapping[str, Any]) -> list[int]:
        from relicllm.models.qwen4_exp.runtime import next_token_from_logits

        retired = message.get("release", ())
        if retired:
            if any(not 0 <= slot < len(self.slots) or self.slots[slot] is None
                   or self.slots[slot][0] != epoch for slot, epoch in retired):
                raise RuntimeError("Qwen4 iteration released a stale slot")
            self.metrics()  # Observe filled pages before their ownership ends.
        for slot, _ in retired:
            for stats in self._stats(self.slots[slot][1]):
                for key in self._retired_stats:
                    self._retired_stats[key] += stats.get(key, 0)
            for layer in getattr(self.slots[slot][1], "layers", ()):
                release = getattr(layer, "release", None)
                if callable(release):
                    release()
            self.slots[slot] = None
            self._limits[slot] = 0
        if "tick" not in message:
            return []

        tick = message["tick"]
        spans = message["spans"]
        slots = [span[0] for span in spans]
        if tick != self.last_tick + 1 or not spans or slots != sorted(set(slots)):
            raise RuntimeError("Qwen4 iteration received an out-of-order tick")
        batches, caches, emitting = [], [], []
        for slot, epoch, start, limit, emit, ids in spans:
            if not 0 <= slot < len(self.slots) or not 0 <= start < start + len(ids) <= limit <= self.context:
                raise RuntimeError("Qwen4 iteration span exceeds its reserved lane")
            owner = self.slots[slot]
            unopened = owner is None and start == 0 and epoch > self.last_epochs[slot]
            if not unopened and (owner is None or owner[0] != epoch or owner[1].length != start
                                 or self._limits[slot] != limit):
                raise RuntimeError("Qwen4 iteration cache position or slot epoch disagrees with rank 0")
        for slot, epoch, _, limit, emit, ids in spans:
            owner = self.slots[slot]
            if owner is None:
                owner = (epoch, self.model.make_cache(1, limit, tiered=True))
                self.slots[slot] = owner
                self.last_epochs[slot] = epoch
                self._limits[slot] = limit
            batches.append(torch.tensor([ids], dtype=torch.long))
            caches.append(owner[1])
            emitting.append(emit)

        logits = self.model.forward_iteration(batches, caches, emitting)
        self.last_tick = tick
        rows = sum(emitting)
        if not rows:
            if self.ctx.device.type == "cuda":
                torch.cuda.current_stream(self.ctx.device).synchronize()
            return []
        ids = next_token_from_logits(logits, self.ctx, batch_size=rows)
        return [int(token) for token in ids[:, 0].tolist()]


class Qwen4IterationDriver:
    """Serialize TP ticks, not requests; only this thread may dispatch to the group."""

    def __init__(self, rank, *, lanes: int, context: int, chunk: int, eos: set[int], is_cancelled,
                 shutdown=None, prefill_span_fixture: str | None = None):
        self.rank = rank
        self.lanes = lanes
        self.eos = frozenset(eos)
        self.is_cancelled = is_cancelled
        self._shutdown_ranks = shutdown
        self.planner = IterationPlanner(
            max_live_requests=lanes,
            max_context_positions=context,
            total_kv_positions=lanes * context,
            prefill_chunk_tokens=chunk,
            prefill_span_fixture=prefill_span_fixture,
        )
        self._condition = threading.Condition()
        self._pending: deque[IterationRequest] = deque()
        self._live: dict[SlotHandle, IterationRequest] = {}
        self._opened: set[SlotHandle] = set()
        self._closing = False
        self.failure: str | None = None
        self._decode_width_steps = [0] * (lanes + 1)
        self._prefill_tokens = 0
        self._peak_positions = 0
        self._peak_computed_positions = 0
        self._peak_four_row_min = 0
        self._last_four_row_min = 0
        self._snapshot: dict[str, float] = {}
        self._memory_summary: dict[str, float] = self.rank.memory_summary()
        self._publish_metrics()
        self._thread = threading.Thread(target=self._run, name="qwen4-token-iteration", daemon=True)
        self._thread.start()

    def submit(self, request: IterationRequest) -> None:
        with self._condition:
            if self._closing or self.failure is not None:
                raise BackendUnavailableError("the Qwen4 token driver is not running")
            if len(self._pending) >= self.lanes:
                raise BackendUnavailableError("the Qwen4 request queue is full; retry later")
            self._pending.append(request)
            self._condition.notify()

    def wake(self) -> None:
        with self._condition:
            self._condition.notify()

    def close(self, timeout: float = 30.0) -> bool:
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._thread.join(timeout)
        if self._thread.is_alive():
            self.failure = self.failure or "timed out waiting for the Qwen4 token driver to stop"
            return False
        return True

    def metrics(self) -> dict[str, float]:
        return self._snapshot

    def _publish_metrics(self) -> None:
        self._peak_positions = max(self._peak_positions, self.planner.reserved_positions)
        computed = sum(owner[1].length for owner in self.rank.slots if owner is not None)
        self._peak_computed_positions = max(self._peak_computed_positions, computed)
        rank_metrics = {**self._memory_summary, **self.rank.peer_metrics, **self.rank.metrics()}
        for ending in ("stage_bytes_total", "stage_calls_total"):
            keys = [f"qwen4_rank_{i}_expert_{ending}" for i in range(self.rank.ctx.world_size)]
            if all(key in rank_metrics for key in keys):
                rank_metrics[f"qwen4_expert_{ending}"] = sum(rank_metrics[key] for key in keys)
        self._snapshot = {
            **rank_metrics,
            "qwen4_peak_computed_positions": float(self._peak_computed_positions),
            "qwen4_last_decode_min_position_width_4": float(self._last_four_row_min),
            "qwen4_peak_decode_min_position_width_4": float(self._peak_four_row_min),
            "qwen4_live_lanes": float(self.planner.live_count),
            "qwen4_reserved_positions": float(self.planner.reserved_positions),
            "qwen4_peak_reserved_positions": float(self._peak_positions),
            "qwen4_prefill_tokens_total": float(self._prefill_tokens),
            **{f"qwen4_decode_steps_width_{n}_total": float(self._decode_width_steps[n])
               for n in range(1, len(self._decode_width_steps))},
        }

    def _cancelled(self, request: IterationRequest) -> bool:
        return request.cancelled.is_set() or self.is_cancelled(request.request_id)

    def _admit(self) -> None:
        refused = []
        with self._condition:
            deferred = deque()
            for request in self._pending:
                if self._cancelled(request):
                    refused.append((request, RequestCancelledError(f"request {request.request_id} was cancelled")))
                elif self.planner.live_count == self.lanes:
                    deferred.append(request)
                else:
                    try:
                        handle = self.planner.admit(request.request_id, len(request.prompt), request.budget)
                    except (ValueError, AdmissionRefused) as exc:
                        refused.append((request, ConfigurationError(str(exc))))
                    else:
                        self._live[handle] = request
            self._pending = deferred
        for request, error in refused:
            self._finish(request, error)

    def _send_iteration(self, **message) -> list[int]:
        payload = {"op": "generate", "iteration": message}
        if self.rank.ctx.world_size > 1:
            self.rank.exchange(payload)
        tokens = self.rank.execute(message)
        if message.get("sample_metrics"):
            self._memory_summary = self.rank.memory_summary()
        return tokens

    def _release(self, handles) -> None:
        opened = [handle for handle in handles if handle in self._opened]
        if opened:
            self._send_iteration(release=[(handle.slot, handle.epoch) for handle in opened], sample_metrics=True)
            self._opened.difference_update(opened)

    def _finish(self, request: IterationRequest, error: BaseException | None = None) -> None:
        if error is None and request.streamer is not None:
            try:
                request.streamer.flush(request.tokens)
            except Exception as exc:
                error = exc
        cancelled_by_client = request.on_retire is not None and request.on_retire(request.request_id)
        if error is None and (cancelled_by_client or request.cancelled.is_set()):
            error = RequestCancelledError(f"request {request.request_id} was cancelled")
        if error is None:
            request.result.set_result(request)
        else:
            request.result.set_exception(error)
        if request.events is not None:
            request.events.put(None)

    def _cancel_live(self) -> None:
        cancelled = []
        for handle, request in self._live.items():
            if self._cancelled(request) and self.planner.cancel(handle):
                cancelled.append(handle)
        self._release(cancelled)
        if cancelled:
            self._publish_metrics()
        for handle in cancelled:
            self._finish(self._live.pop(handle), RequestCancelledError(f"request {handle.request_id} was cancelled"))

    def _step(self, tick: TickPlan) -> None:
        spans = []
        for span in tick.spans:
            request = self._live[span.handle]
            ids = (request.prompt[span.start:span.start + span.length] if tick.kind == "prefill"
                   else [request.tokens[-1]])
            spans.append((span.slot, span.epoch, span.start, len(request.prompt) + request.budget, span.emit, ids))
        start = time.perf_counter()
        tokens = iter(self._send_iteration(tick=tick.tick_id, spans=spans, sample_metrics=tick.tick_id % 64 == 1))
        completed = time.perf_counter()
        self._opened.update(span.handle for span in tick.spans)
        if tick.kind == "decode":
            self._decode_width_steps[len(spans)] += 1
            if len(spans) == 4:
                self._last_four_row_min = min(span.start + span.length for span in tick.spans)
                self._peak_four_row_min = max(self._peak_four_row_min, self._last_four_row_min)
        else:
            self._prefill_tokens += sum(span.length for span in tick.spans)
        finished: list[SlotHandle] = []
        errors: dict[SlotHandle, BaseException] = {}
        for span in tick.spans:
            handle = span.handle
            request = self._live[handle]
            token = next(tokens) if span.emit else None
            if self._cancelled(request):
                errors[handle] = RequestCancelledError(f"request {request.request_id} was cancelled")
                continue
            if tick.kind == "prefill":
                request.prefill_seconds += completed - start
            if token is None:
                continue
            request.tokens.append(token)
            request.first_at = request.first_at or completed
            request.last_at = completed
            try:
                if request.streamer is not None:
                    request.streamer.accept(token)
            except Exception as exc:
                errors[handle] = exc
                continue
            if token in self.eos or (request.streamer is not None and request.streamer.reached()):
                request.reason = "stop"
                finished.append(handle)
        if next(tokens, None) is not None:
            raise RuntimeError("Qwen4 iteration returned an unexpected number of sampled rows")
        retired = self.planner.complete(tick, finished=finished, failed=errors)
        if retired:
            self._publish_metrics()  # Capture this batch's last written positions before release.
            self._release(retired)
        self._publish_metrics()
        for handle in retired:
            self._finish(self._live.pop(handle), errors.get(handle))

    def _run(self) -> None:
        try:
            if self.rank.ctx.device.type == "cuda":
                torch.cuda.set_device(self.rank.ctx.device)
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closing or self._pending or self._live)
                    if self._closing:
                        break
                self._cancel_live()
                self._admit()
                self._publish_metrics()
                tick = self.planner.plan_next()
                if tick is not None:
                    self._step(tick)
        except BaseException as exc:
            # A rank may have failed inside a collective. Never start another tick on this group.
            self.failure = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).exception("Qwen4 token-iteration group failed")
        finally:
            with self._condition:
                self._closing = True
                waiting = tuple(self._pending)
                self._pending.clear()
            if self.failure is None:
                try:
                    self._release(tuple(self._live))
                    for handle in self._live:
                        self.planner.cancel(handle)
                    self._publish_metrics()
                    if self._shutdown_ranks is not None:
                        self._shutdown_ranks()
                except BaseException as exc:
                    self.failure = f"{type(exc).__name__}: {exc}"
                    logging.getLogger(__name__).exception("Qwen4 token-iteration shutdown failed")
            error = (BackendUnavailableError(f"the Qwen4 rank group failed: {self.failure}")
                     if self.failure else BackendUnavailableError("the Qwen4 token driver was stopped"))
            for request in (*self._live.values(), *waiting):
                if not request.result.done():
                    self._finish(request, error)
            self._live.clear()
            # An EOF releases peers parked idle after a failed send/forward; do not enter another
            # collective after a failure. Cache buffers are released only when teardown quiesces.
            self.rank.close_control()
