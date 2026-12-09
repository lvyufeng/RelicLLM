"""CPU coverage of PLE prefetch ownership, scheduling, and byte reductions."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import sys
from types import ModuleType

import pytest
import torch

from relicllm.models.qwen4_exp import ple_prefetch
from relicllm.models.qwen4_exp.layers import NGramHasher
from relicllm.models.qwen4_exp.ple_prefetch import PendingPLEPrefill, PinnedPLEPrefill
from relicllm.models.qwen4_exp.weights import HostNGramTable


EOS = 248044
SHARDS, ROWS_PER_SHARD, HEAD_DIM = 128, 2, 8
VOCAB_ROWS = SHARDS * ROWS_PER_SHARD
HEADS = 4


class _Config:
    ngram_size = 3
    heads_per_ngram = 2
    primary_eos_token_id = EOS
    seed = 7
    vocab_size = 248320

    @staticmethod
    def ngram_head_vocab_sizes(_idx):
        return [59, 67, 71, 53], [0, 59, 126, 197], VOCAB_ROWS


def _table(*, dtype=torch.float16, scale=0.00513):
    data = torch.arange(VOCAB_ROWS * HEAD_DIM).reshape(VOCAB_ROWS, HEAD_DIM)
    # Exercise all 256 byte codes, including negative zero and both NaNs.
    codes = ((data * 37 + data // 256) % 256).to(torch.uint8)
    shards = list(codes.view(torch.float8_e4m3fn).split(ROWS_PER_SHARD))
    return HostNGramTable(shards, device=torch.device("cpu"), dtype=dtype, scale=torch.tensor(scale)), codes


def _hasher():
    return NGramHasher(_Config(), 0, torch.device("cpu"))


def _make(table, hasher, rank=0, **kwargs):
    return PinnedPLEPrefill(table, hasher, **(
        dict(rank=rank, world_size=2, device="cuda:0", all_reduce=lambda x: x) | kwargs
    ))


class _Stream:
    def __init__(self, cuda, name):
        self.cuda = cuda
        self.name = name

    def wait_stream(self, other):
        self.cuda.log.append(("wait_stream", self.name, other.name))

    def wait_event(self, event):
        assert event.stream is not None
        self.cuda.log.append(("wait_event", self.name, event))


class _Event:
    def __init__(self, cuda):
        self.cuda = cuda
        self.stream = None

    def record(self, stream):
        assert self.cuda.current is stream
        self.stream = stream
        self.cuda.log.append(("event", stream.name, self))


class _CPUCUDA:
    """Use real CPU tensors, replacing only allocation placement and CUDA scheduling."""

    def __init__(self, monkeypatch):
        self.log = []
        self.current = _Stream(self, "producer")
        self.capture = False
        self.oom = False
        self.bad_map = False
        self.next_stream = 0
        self.allocate = torch.empty
        self.transfer = torch.Tensor.to
        monkeypatch.setattr(torch, "empty", self.empty)
        monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *a, **kw: self.to(tensor, *a, **kw))
        monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: self.record_stream(tensor, stream))
        monkeypatch.setattr(ple_prefetch, "_sm75_device", lambda _device: torch.device("cpu"))
        monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _: self.current)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: self.capture)
        monkeypatch.setattr(torch.cuda, "stream", self.stream)
        monkeypatch.setattr(torch.cuda, "Stream", self.new_stream)
        monkeypatch.setattr(torch.cuda, "Event", lambda: _Event(self))
        module = ModuleType("relic_core.kernels.qwen4_ple_sm75")
        module.cuda_pinned_u8_view = self.map
        module.ple_ngram_ids = self.hash
        module.ple_lookup_pinned = self.lookup
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def empty(self, *shape, **kw):
        if kw.pop("pin_memory", False):
            self.log.append(("pin", shape, kw.copy()))
            if self.oom:
                raise torch.OutOfMemoryError("synthetic pinned allocation failure")
        return self.allocate(*shape, **kw)

    def to(self, tensor, *args, **kw):
        # Monkeypatch a Tensor method with a bound mock through a static wrapper
        # in the fixture below, so this receives the original Tensor explicitly.
        if kw.get("non_blocking"):
            self.log.append(("upload", self.current.name, tensor.shape))
        return self.transfer(tensor, *args, **kw)

    def record_stream(self, tensor, stream):
        self.log.append(("record_stream", stream.name, tensor.data_ptr()))

    def new_stream(self, *, device):
        assert device.type == "cpu"
        stream = _Stream(self, f"side{self.next_stream}")
        self.next_stream += 1
        return stream

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def map(self, pinned, device):
        self.log.append(("map", pinned.shape))
        assert pinned.device.type == device.type == "cpu" and pinned.dtype is torch.uint8
        if self.bad_map:
            raise RuntimeError("synthetic mapping failure")
        return pinned.view_as(pinned)

    def hash(self, current, boundaries, context, multipliers, sizes, offsets, eos, heads_per_ngram):
        assert current.ndim == 1 and current.dtype is torch.int64 and current.is_contiguous()
        assert context.ndim == 2 and context.shape[0] == 1 and context.is_contiguous()
        assert boundaries.tolist() == [0, current.numel()] and boundaries.dtype is torch.int32
        self.log.append(("hash", self.current.name, context.clone(), eos))
        # Independent CPU version of the predecessor walk. Retain torch.int64
        # overflow so the test covers wraparound and not just small products.
        hist = torch.cat((context.flatten(), current))
        n = context.shape[-1]
        crossed = torch.zeros_like(current, dtype=torch.bool)
        mixed = current * multipliers[0]
        blocks = []
        for shift in range(1, n + 1):
            before = hist[n - shift:n - shift + current.numel()]
            before = torch.where(crossed, eos, before)
            crossed |= before == eos
            mixed ^= before * multipliers[shift]
            sl = slice((shift - 1) * heads_per_ngram, shift * heads_per_ngram)
            blocks.append(mixed[:, None].remainder(sizes[sl]) + offsets[sl])
        return torch.cat(blocks, dim=-1)

    def lookup(self, mapped, ids, low, high):
        self.log.append(("lookup", self.current.name, ids.data_ptr(), low, high))
        owned = (ids >= low) & (ids < high)
        values = mapped[(ids - low).clamp(0, mapped.shape[0] - 1)]
        return values.masked_fill(~owned[..., None], 0)


@pytest.fixture
def cuda(monkeypatch):
    return _CPUCUDA(monkeypatch)


@pytest.mark.parametrize("rank", [0, 1])
def test_startup_pins_one_rank_interval_only(rank, cuda):
    table, codes = _table()
    hasher = _hasher()
    shard_ids = tuple(map(id, table.shards))
    prefetch = _make(table, hasher, rank)
    block = VOCAB_ROWS // 2
    assert prefetch.pinned_bytes == block * HEAD_DIM
    assert [entry for entry in cuda.log if entry[0] == "pin"] == [
        ("pin", ((block, HEAD_DIM),), {"dtype": torch.uint8, "device": "cpu"})
    ]
    assert [entry for entry in cuda.log if entry[0] == "map"] == [("map", torch.Size((block, HEAD_DIM)))]
    assert prefetch._mapped.data_ptr() == prefetch._pinned.data_ptr()
    assert prefetch._mapped.data_ptr() != codes.data_ptr()
    assert torch.equal(prefetch._pinned, codes[rank * block:(rank + 1) * block])
    assert tuple(map(id, table.shards)) == shard_ids and table._rows_buffer is None
    assert torch.equal(torch.cat([s.view(torch.uint8) for s in table.shards]), codes)
    assert all(p.device.type == "cpu" for p in (hasher.layer_multipliers, hasher.head_vocab_sizes, hasher.head_offsets))


@pytest.mark.parametrize("mode", ["oom", "mapping"])
def test_startup_never_falls_back_on_pin_or_map_failure(mode, cuda):
    table, codes = _table()
    cuda.oom = mode == "oom"
    cuda.bad_map = mode == "mapping"
    with pytest.raises(RuntimeError, match=r"cannot allocate/map 1,024 pinned PLE bytes for TP rank 1"):
        _make(table, _hasher(), 1)
    assert len([entry for entry in cuda.log if entry[0] == "pin"]) == 1
    assert cuda.next_stream == 0
    assert table._rows_buffer is None
    assert torch.equal(torch.cat([s.view(torch.uint8) for s in table.shards]), codes)


def test_startup_rejects_other_hardware_and_metadata(cuda, monkeypatch):
    table, _ = _table()
    hasher = _hasher()
    with pytest.raises(ValueError, match="requires TP2"):
        _make(table, hasher, world_size=4)
    with pytest.raises(ValueError, match="requires TP2"):
        _make(table, hasher, rank=2)
    with pytest.raises(ValueError, match="requires a TP2 SUM collective"):
        _make(table, hasher, all_reduce=None)
    bf16_table, _ = _table(dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires FP16"):
        _make(bf16_table, hasher)
    with monkeypatch.context() as mp:
        mp.setattr(hasher, "padded_vocab_size", VOCAB_ROWS - 1)
        with pytest.raises(ValueError, match="does not match the sharded table"):
            _make(table, hasher)
    with monkeypatch.context() as mp:
        mp.setattr(table, "shards", table.shards[:-1])
        with pytest.raises(ValueError, match="requires 128"):
            _make(table, hasher)
    assert cuda.log == []


def test_sm75_device_gate_checks_cuda_and_exact_capability(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(ValueError, match="requires NVIDIA CUDA SM75"):
        ple_prefetch._sm75_device("cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 9))
    with pytest.raises(ValueError, match="requires NVIDIA CUDA SM75"):
        ple_prefetch._sm75_device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (7, 5))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert ple_prefetch._sm75_device("cuda") == torch.device("cuda:1")


def _history(rows, prefix):
    current = (torch.arange(rows, dtype=torch.int64) * 45539 + 174421) % _Config.vocab_size
    current[8] = EOS
    current[9] = EOS
    current[-3] = EOS
    # Noncontiguous input exercises contiguous bounded token staging.
    hist = torch.cat((torch.tensor(prefix, dtype=torch.int64), current))
    return torch.stack((hist, hist.flip(0)), dim=1)[:, 0].unsqueeze(0)


@pytest.mark.parametrize("rows,prefix", [(64, ()), (128, (224122,)), (64, (4, 9, EOS, 18)), (4096, (EOS, 5))])
def test_hash_context_and_signed_byte_tp_reduction(rows, prefix, cuda):
    table, all_codes = _table()
    hasher = _hasher()
    history = _history(rows, prefix)
    expected_ids = hasher.row_ids(history, rows).squeeze(0)
    p0 = _make(table, hasher, 0)
    p1 = _make(table, hasher, 1)
    cuda.log.clear()
    first = p0.start((history,), (rows,))
    second = p1.start((history.int(),), (rows,))
    assert isinstance(first, PendingPLEPrefill)
    assert torch.equal(first._ids, expected_ids) and torch.equal(second._ids, expected_ids)
    expected_context = ([EOS] * max(0, 2 - len(prefix)) + list(prefix[-2:]))
    assert all(e[2].tolist() == [expected_context] and e[3] == EOS for e in cuda.log if e[0] == "hash")
    assert [e[:2] for e in cuda.log if e[0] == "upload"] == [("upload", "producer")] * 2
    # Each byte has one owner, including any negative signed values. The
    # other rank contributes zeros without loading any part of its table.
    owned = expected_ids < VOCAB_ROWS // 2
    raw = all_codes[expected_ids]
    assert owned.any() and (~owned).any()
    assert torch.equal(first._codes, raw.masked_fill(~owned[..., None], 0))
    assert torch.equal(second._codes, raw.masked_fill(owned[..., None], 0))

    def reduce_signed(local):
        assert local.dtype is torch.int8 and local.is_contiguous()
        local.add_(second._codes.view(torch.int8))
        return local

    p0._all_reduce = reduce_signed
    actual = p0.finish(first)
    expected = (raw.view(torch.float8_e4m3fn).half() * table.scale.half()).reshape(1, rows, HEADS * HEAD_DIM)
    assert actual.shape == expected.shape and actual.dtype is torch.float16
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    fp32_scaled = (raw.view(torch.float8_e4m3fn).float() * table.scale).half().view_as(actual)
    assert ((fp32_scaled != actual) & actual.isfinite()).any()  # Deliberately non-half-exact scale.
    assert torch.equal(first._codes, raw)  # In-place collective uses the original raw storage.
    assert table._rows_buffer is None


def test_pending_calls_own_buffers_and_wait_only_for_their_lookup_event(cuda, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected host read or CUDA synchronization")

    table, _ = _table()
    hasher = _hasher()
    p0 = _make(table, hasher)
    other = _make(table, hasher)
    one, two = _history(64, ()), _history(65, (11, EOS))
    cuda.log.clear()
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "synchronize", unexpected)
        mp.setattr(torch.Tensor, "cpu", unexpected)
        mp.setattr(torch.Tensor, "item", unexpected)
        first = p0.start([one], [64])
        second = p0.start([two], [65])
        assert first._ids.data_ptr() != second._ids.data_ptr()
        assert first._codes.data_ptr() != second._codes.data_ptr()
        with pytest.raises(ValueError, match="belongs to another owner"):
            other.finish(first)
        cuda.current = _Stream(cuda, "consumer")
        assert p0.finish(second).shape == (1, 65, HEADS * HEAD_DIM)
        assert p0.finish(first).shape == (1, 64, HEADS * HEAD_DIM)
        with pytest.raises(RuntimeError, match="already consumed"):
            p0.finish(first)
    relevant = [e for e in cuda.log if e[0] in {"hash", "wait_stream", "lookup", "event", "wait_event"}]
    assert [(e[0], e[1]) for e in relevant] == [
        ("hash", "producer"), ("wait_stream", "side0"), ("lookup", "side0"), ("event", "side0"),
        ("hash", "producer"), ("wait_stream", "side0"), ("lookup", "side0"), ("event", "side0"),
        ("wait_event", "consumer"), ("wait_event", "consumer"),
    ]
    assert relevant[-2][2] is second._ready and relevant[-1][2] is first._ready
    assert ("record_stream", "side0", first._ids.data_ptr()) in cuda.log
    assert ("record_stream", "consumer", second._codes.data_ptr()) in cuda.log
    # The original caller may release or reuse its CPU history immediately.
    snapshot = first._inputs[0].clone()
    one.zero_()
    assert torch.equal(first._inputs[0], snapshot)


def test_runtime_refuses_invalid_lanes_captures_and_fork(cuda, monkeypatch):
    prefetch = _make(_table()[0], _hasher())
    hist = _history(64, ())
    for histories, spans, pattern in [
        ((hist, hist), (64, 64), "exactly one lane"),
        ((hist,), (63,), "64–4096"), ((hist,), (4097,), "64–4096"),
        ((hist,), (65,), "covering the span"), ((hist.float(),), (64,), "covering the span"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            prefetch.start(histories, spans)
    cuda.capture = True
    with pytest.raises(RuntimeError, match="eager-only"):
        prefetch.start((hist,), (64,))
    cuda.capture = False
    pending = prefetch.start((hist,), (64,))
    cuda.capture = True
    with pytest.raises(RuntimeError, match="eager-only"):
        prefetch.finish(pending)
    assert not pending._consumed
    cuda.capture = False
    monkeypatch.setattr(prefetch, "_pid", -1)
    with pytest.raises(RuntimeError, match="after fork"):
        prefetch.start((hist,), (64,))
    with pytest.raises(RuntimeError, match="after fork"):
        prefetch.finish(pending)
