"""Exercise the Qwen4 iteration serving protocol with CPU logits and private fake caches."""

from __future__ import annotations

import multiprocessing
from pathlib import Path
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import timedelta
from queue import Empty
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from relicllm.api import EngineArgs, GenerationRequest, RequestCancelledError, SamplingParams
from relicllm.backends import qwen4_exp_backend
from relicllm.backends.qwen4_iteration import IterationInbox, Qwen4IterationRank
from relicllm.models.qwen4_exp import runtime
from relicllm.work_bell import bell_path


_CONTEXT = 64
_CHUNK = 3
_VOCAB = 256
_EOS = 255
_TIMEOUT = 10
_STOP_PARTS = {245: "<ST", 246: "OP>"}


@dataclass(frozen=True)
class _Script:
    prompt: tuple[int, ...]
    reply: tuple[int, ...]
    budget: int
    stop: tuple[str, ...] = ()

    def request(self, request_id: str) -> GenerationRequest:
        return GenerationRequest(
            request_id=request_id, prompt_tokens=list(self.prompt),
            sampling_params=SamplingParams(max_tokens=self.budget, stop=self.stop),
        )


def _script(marker, length, reply, *, budget=None, stop=()):
    reply = tuple(reply)
    return _Script((marker,) + (marker + 1,) * (length - 1), reply,
                   len(reply) if budget is None else budget, stop)


class _Tokenizer:
    eos_token_id = _EOS

    def decode(self, tokens, *, skip_special_tokens=True):
        return "".join(_STOP_PARTS.get(token, f"[{token}]") for token in tokens
                       if not skip_special_tokens or token != _EOS)


@dataclass(frozen=True)
class _CallRow:
    marker: int
    start: int
    ids: tuple[int, ...]
    emit: bool
    cache_id: int


class _ScriptedModel:
    """Log actual forward batches; reject any replay, swapped row, or wrong input token."""

    def __init__(self, scripts, *, rank=0, world=1, before_forward=None):
        self.scripts = {script.prompt[0]: script for script in scripts}
        self.rank, self.world = rank, world
        self.before_forward = before_forward
        self.calls: list[tuple[_CallRow, ...]] = []
        self.rope_capacities: list[int] = []
        self.cache_limits: list[int] = []

    def make_cache(self, batch_size, max_seq_len, *, tiered=False):
        assert batch_size == 1 and tiered
        cache = SimpleNamespace(length=0, limit=max_seq_len, ids=[], serial=len(self.cache_limits))
        self.cache_limits.append(max_seq_len)
        return cache

    def prepare_iteration_rope(self, capacity):
        self.rope_capacities.append(capacity)

    def forward_iteration(self, token_rows, caches, emit):
        assert len(token_rows) == len(caches) == len(emit)
        assert len({id(cache) for cache in caches}) == len(caches)
        rows = []
        for tensor, cache, emits in zip(token_rows, caches, emit, strict=True):
            assert tensor.device.type == "cpu" and tensor.dtype == torch.long
            assert tensor.ndim == 2 and tensor.shape[0] == 1 and tensor.numel() > 0
            ids = tuple(tensor[0].tolist())
            marker = cache.ids[0] if cache.ids else ids[0]
            rows.append(_CallRow(marker, cache.length, ids, emits, cache.serial))
        self.calls.append(tuple(rows))
        if self.before_forward is not None:
            self.before_forward(rows)

        width = _VOCAB // self.world
        logits = torch.full((sum(emit), 1, width), -1.0)
        written = 0
        for row, cache in zip(rows, caches, strict=True):
            script = self.scripts[row.marker]
            end = row.start + len(row.ids)
            assert cache.limit == len(script.prompt) + script.budget
            assert end <= cache.limit
            assert row.ids == (script.prompt + script.reply)[row.start:end]
            assert row.emit == (end >= len(script.prompt))
            cache.ids.extend(row.ids)
            cache.length = end
            if row.emit:
                token = script.reply[end - len(script.prompt)] - self.rank * width
                if 0 <= token < width:
                    logits[written, 0, token] = 1.0
                written += 1
        return logits if written else None


def _backend(model, ctx):
    args = EngineArgs(
        model="/unused/scripted-qwen4", backend="qwen4_exp", device="cpu",
        tensor_parallel_size=ctx.world_size, tensor_parallel_rank=ctx.rank,
        max_model_len=_CONTEXT, max_batch_size=4, enable_batching=True, prefill_chunk_tokens=_CHUNK,
        backend_options={"expert_nvfp4": True},
    )
    config = SimpleNamespace(
        is_qwen4_moe=True, generation_eos_token_ids=(_EOS,),
        text_config=SimpleNamespace(max_position_embeddings=_CONTEXT, vocab_size=_VOCAB,
                                    eos_token_id=_EOS),
    )
    loads = []

    def load(_args, _options):
        loads.append(model)
        return model, config

    backend = qwen4_exp_backend.Qwen4ExpBackend(args, loader=load, tokenizer=_Tokenizer())
    with patch.object(runtime, "init_distributed", return_value=ctx):
        backend.prepare()
    return backend, loads


def _on_cpu_thread(call, *args):
    """Bound assertions even when a regression parks a producer or consumer forever."""
    future = Future()

    def run():
        try:
            future.set_result(call(*args))
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=run, daemon=True).start()
    return future


def _single_rank():
    return runtime.TPContext(0, 1, torch.device("cpu"), False)


def _scripts_for_four_lanes():
    return (
        _script(11, 2, range(20, 50)),
        _script(13, 11, (*range(60, 74), _EOS), budget=30),
        _script(15, 18, (*range(135, 145), 245, 246), budget=30, stop=("<STOP>",)),
        _script(17, 28, range(176, 196)),
    )


def _batch_and_reuse(backend, model, scripts, replacement):
    assert backend.capabilities.supports_batch
    # Hold the first forward until all initial jobs have been submitted; a fast fake
    # model should not make batching depend on the host thread's scheduling luck.
    all_submitted = threading.Event()
    model.before_forward = lambda _rows: _wait(all_submitted)
    request_ids = [f"lane-{i}" for i in range(len(scripts))]
    requests = [script.request(request_id) for script, request_id in zip(scripts, request_ids, strict=True)]
    driver = backend._iteration_driver
    submit = driver.submit
    submissions = []

    def observe_submit(job):
        submit(job)
        submissions.append(job.request_id)
        if len(submissions) >= len(scripts):
            all_submitted.set()

    with patch.object(driver, "submit", side_effect=observe_submit):
        results = _on_cpu_thread(backend.generate, requests).result(timeout=_TIMEOUT)
    for result, script, request_id in zip(results, scripts, request_ids, strict=True):
        assert result.request_id == request_id
        assert result.token_ids == list(script.reply)
        assert result.finish_reason == ("stop" if script.stop or script.reply[-1] == _EOS else "length")
        assert result.text == _Tokenizer().decode(script.reply).partition("<STOP>")[0]
        assert result.usage.prompt_tokens == len(script.prompt)
        assert result.usage.completion_tokens == len(script.reply)
        assert result.usage.cached_tokens == 0

    packed = [call for call in model.calls if len(call) == 4]
    assert any(len({row.start for row in call}) == 4 for call in packed)
    for call in packed:
        assert all(len(row.ids) == 1 and row.emit for row in call)
        assert [row.marker for row in call] == [script.prompt[0] for script in scripts]
    assert any(not row.emit for call in model.calls for row in call)
    counters = backend.metrics()
    assert counters["qwen4_decode_steps_width_4_total"] == len(packed)
    last_min = min(row.start + 1 for row in packed[-1])
    assert counters["qwen4_last_decode_min_position_width_4"] == last_min
    assert counters["qwen4_peak_decode_min_position_width_4"] == last_min
    assert counters["qwen4_peak_computed_positions"] >= sum(row.start + 1 for row in packed[-1])
    assert counters["qwen4_live_lanes"] == counters["qwen4_reserved_positions"] == 0
    assert counters["qwen4_peak_reserved_positions"] == sum(len(s.prompt) + s.budget for s in scripts)
    assert counters["qwen4_prefill_tokens_total"] == sum(len(s.prompt) for s in scripts)

    rank = backend._iteration_rank
    assert all(owner is None for owner in rank.slots)
    assert rank.last_epochs == [1] * len(scripts)
    # Reuse the same request ID and slot but give it an unrelated prompt.
    (result,) = _on_cpu_thread(backend.generate, [replacement.request(request_ids[0])]).result(timeout=_TIMEOUT)
    assert result.token_ids == list(replacement.reply)
    assert rank.last_epochs == [2, 1, 1, 1]
    new_rows = [r for call in model.calls for r in call if r.marker == replacement.prompt[0]]
    assert new_rows[0].start == 0 and new_rows[0].cache_id == 4
    assert all(owner is None for owner in rank.slots)
    assert backend.metrics()["qwen4_reserved_positions"] == 0


def _wait(event):
    assert event.wait(_TIMEOUT), "test did not reach its synchronized serving boundary"


def test_generation_packs_four_ragged_lanes_and_reuses_a_retired_slot():
    scripts = _scripts_for_four_lanes()
    replacement = _script(19, 3, [80, 81, 82])
    model = _ScriptedModel((*scripts, replacement))
    backend, loads = _backend(model, _single_rank())
    try:
        _batch_and_reuse(backend, model, scripts, replacement)
        assert loads == [model]
        assert model.rope_capacities == [_CONTEXT]
        assert sorted(model.cache_limits) == sorted(len(s.prompt) + s.budget for s in (*scripts, replacement))
    finally:
        _on_cpu_thread(backend.close).result(timeout=_TIMEOUT)


def test_slow_stream_is_cancelled_without_blocking_another_decode_row(monkeypatch):
    monkeypatch.setattr(qwen4_exp_backend, "IterationInbox", lambda: IterationInbox(depth=1))
    slow = _script(21, 1, range(80, 96))
    fast = _script(23, 1, range(100, 104))
    held_decode, fast_submitted = threading.Event(), threading.Event()

    def before_forward(rows):
        if any(row.marker == slow.prompt[0] and row.start == 1 for row in rows):
            held_decode.set()
            _wait(fast_submitted)

    model = _ScriptedModel((slow, fast), before_forward=before_forward)
    backend, _ = _backend(model, _single_rank())
    stream = backend.stream(slow.request("slow"))
    try:
        first = _on_cpu_thread(next, stream).result(timeout=_TIMEOUT)
        assert (first.request_id, first.token_id, first.finish_reason) == ("slow", slow.reply[0], None)
        _wait(held_decode)
        submit = backend._iteration_driver.submit

        def observe_submit(job):
            submit(job)
            if job.request_id == "fast":
                fast_submitted.set()

        with patch.object(backend._iteration_driver, "submit", side_effect=observe_submit):
            (result,) = _on_cpu_thread(backend.generate, [fast.request("fast")]).result(timeout=_TIMEOUT)
        assert result.token_ids == list(fast.reply)
        assert any({r.marker for r in call} == {slow.prompt[0], fast.prompt[0]} for call in model.calls)
        slow_rows = [r for call in model.calls for r in call if r.marker == slow.prompt[0]]
        assert slow_rows[-1].start < len(slow.prompt) + slow.budget - 2
        terminal = _on_cpu_thread(list, stream).result(timeout=_TIMEOUT)
        assert terminal and all(event.request_id == "slow" for event in terminal)
        assert [event.finish_reason for event in terminal if event.finish_reason] == ["cancelled"]
        assert all(slot is None for slot in backend._iteration_rank.slots)
        assert backend.metrics()["qwen4_reserved_positions"] == 0
        assert backend.health().ready
        assert not backend.cancel("slow")
    finally:
        fast_submitted.set()
        _on_cpu_thread(backend.close).result(timeout=_TIMEOUT)


def test_rank_reports_allocator_pinned_peaks_when_available(monkeypatch):
    device = torch.device("cuda", 1)
    ctx = runtime.TPContext(1, 2, device, True)
    rank = Qwen4IterationRank(_ScriptedModel(()), ctx, lanes=4, context=_CONTEXT)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev: 24)
    monkeypatch.setattr(torch.cuda, "host_memory_stats", lambda: {
        "allocated_bytes.current": 1, "allocated_bytes.peak": 2, "reserved_bytes.peak": 4,
    }, raising=False)
    summary = rank.memory_summary()
    assert summary["qwen4_rank_1_device_peak_allocated_bytes"] == 20
    assert summary["qwen4_rank_1_pinned_peak_allocated_bytes"] == 2
    assert summary["qwen4_rank_1_pinned_peak_reserved_bytes"] == 4

    monkeypatch.delattr(torch.cuda, "host_memory_stats")
    assert not any("pinned_peak" in key for key in rank.memory_summary())


def test_rank_rejects_out_of_order_ticks_and_stale_epoch_messages():
    a, b = _script(25, 1, (110, 111)), _script(27, 1, (112, 113))
    model = _ScriptedModel((a, b))
    rank = Qwen4IterationRank(model, _single_rank(), lanes=4, context=_CONTEXT)
    assert rank.execute({"tick": 1, "spans": [(0, 1, 0, 3, True, a.prompt)]}) == [110]
    with pytest.raises(RuntimeError, match="out-of-order"):
        rank.execute({"tick": 3, "spans": [(0, 1, 1, 3, True, (110,))]})
    with pytest.raises(RuntimeError, match="position or slot epoch"):
        rank.execute({"tick": 2, "spans": [(0, 1, 2, 3, True, (110,))]})
    assert len(model.calls) == 1
    assert rank.execute({"release": [(0, 1)]}) == []
    # Epoch 2 was cancelled before its first forward and never opened on this rank.
    assert rank.execute({"tick": 2, "spans": [(0, 3, 0, 3, True, b.prompt)]}) == [112]
    with pytest.raises(RuntimeError, match="stale slot"):
        rank.execute({"release": [(0, 1)]})
    with pytest.raises(RuntimeError, match="position or slot epoch"):
        rank.execute({"tick": 3, "spans": [(0, 1, 1, 3, True, (110,))]})
    assert rank.execute({"tick": 3, "spans": [(0, 3, 1, 3, True, (112,))]}) == [113]
    assert rank.execute({"release": [(0, 3)]}) == []
    assert rank.slots == [None] * 4
    assert [row.cache_id for call in model.calls for row in call] == [0, 1, 1]


def _gloo_rank(index, rendezvous, output):
    """Use real broadcasts, sharded argmax, and the adapter's worker loop."""
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=index, world_size=2, timeout=timedelta(seconds=15),
    )
    ctx = runtime.TPContext(index, 2, torch.device("cpu"), True)
    scripts = _scripts_for_four_lanes()
    replacement = _script(19, 3, [80, 180, 82])
    model = _ScriptedModel((*scripts, replacement), rank=index, world=2)
    backend, loads = _backend(model, ctx)
    try:
        if index == 0:
            _batch_and_reuse(backend, model, scripts, replacement)
        else:
            assert backend._iteration_driver is None
            backend.run_worker()
        assert backend._iteration_rank.last_epochs == [2, 1, 1, 1]
        assert all(slot is None for slot in backend._iteration_rank.slots)
        assert loads == [model]
        output.put((index, model.calls))
    finally:
        backend.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_cpu_ranks_execute_the_same_ordered_ticks(monkeypatch, tmp_path):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("needs CPU Gloo support")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("POCKETLLM_QWEN4_ARGMAX_EXCHANGE", "0")
    # A unique bell name beside the actual file-rendezvous control path.
    bell_tag = tmp_path.name[-18:] + "-" + str(time.monotonic_ns())
    monkeypatch.setenv("MASTER_PORT", bell_tag)
    ctx = multiprocessing.get_context("spawn")
    output = ctx.Queue()
    rendezvous = (tmp_path / "iteration-rendezvous").as_uri()
    ranks = [ctx.Process(target=_gloo_rank, args=(rank, rendezvous, output)) for rank in range(2)]
    started = []
    try:
        for worker in ranks:
            worker.start()
            started.append(worker)
        deadline = time.monotonic() + 45
        traces = {}
        for _ in ranks:
            try:
                rank, trace = output.get(timeout=max(0, deadline - time.monotonic()))
            except Empty:
                pytest.fail(f"Gloo ranks did not report traces; exit codes: {[p.exitcode for p in ranks]}")
            traces[rank] = trace
        for rank, worker in enumerate(ranks):
            worker.join(timeout=max(0, deadline - time.monotonic()))
            assert worker.exitcode == 0, f"rank {rank} did not finish the worker shutdown handshake"
        assert traces[0] == traces[1]
        assert any(len(call) == 4 for call in traces[0])
        assert not Path(bell_path(bell_tag, 1, runtime="qwen4")).exists()
    finally:
        for worker in started:
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=5)
        output.close()


@pytest.mark.parametrize("where", ["prefill", "release"])
def test_cancel_accepted_during_iteration_cannot_end_with_success(where):
    script = _script(31, 10, [70, 72])
    reached, resume = threading.Event(), threading.Event()

    def hold():
        reached.set()
        _wait(resume)

    def before_forward(rows):
        if where == "prefill" and rows[0].start == 0:
            hold()

    model = _ScriptedModel((script,), before_forward=before_forward)
    backend, _ = _backend(model, _single_rank())
    driver = backend._iteration_driver
    release = driver._release

    def before_release(handles):
        if handles and where == "release":
            hold()
        return release(handles)

    try:
        with patch.object(driver, "_release", side_effect=before_release):
            result = _on_cpu_thread(backend.generate, [script.request("interrupted")])
            _wait(reached)
            assert backend.cancel("interrupted")
            resume.set()
            with pytest.raises(RequestCancelledError, match="interrupted"):
                result.result(timeout=_TIMEOUT)
        assert not backend.cancel("interrupted")
        assert backend._iteration_rank.slots == [None] * 4
        assert backend.metrics()["qwen4_reserved_positions"] == 0
        (retry,) = backend.generate([script.request("interrupted")])
        assert retry.token_ids == list(script.reply)
    finally:
        resume.set()
        _on_cpu_thread(backend.close).result(timeout=_TIMEOUT)
