"""Checkpoint-free selection-order decode staging parity for independent QSA caches.

To also check actual pinned copies and their payloads on one dedicated GPU:
  POCKETLLM_TEST_QWEN4_QSA_DECODE_CUDA=1 python -m pytest -q tests/test_qwen4_tiered_qsa_decode.py
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from relicllm.models.qwen4_exp.tiered_qsa import TieredQSACache
from relicllm.models.qwen4_exp.tiered_qsa_decode import TieredQSADecodeStager


BUDGET = 8
HEADS = 2
DIM = 8
CONFIG = Qwen4ExpTextConfig(
    hidden_size=16, num_attention_heads=4, num_key_value_heads=HEADS,
    head_dim=DIM, partial_rotary_factor=0.5, indexer_n_heads=2,
    indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=BUDGET, indexer_compress_ratio=4,
)


def _stager(device="cpu", *, max_lanes=4):
    return TieredQSADecodeStager(device, num_kv_heads=HEADS, head_dim=DIM, budget=BUDGET, max_lanes=max_lanes)


def _lane(lane, length, leaders=(), *, device="cpu", dtype=torch.bfloat16, kv_heads=HEADS):
    # Capacities exceed written lengths to detect accidental staging from unwritten rows.
    cache = TieredQSACache(CONFIG, length + 7, device, dtype, num_kv_heads=kv_heads, index_tile_groups=2,
                           page_size=5, prefill_stage_limit_bytes=0, reuse_index_pages=False)
    if length == 0:
        return cache, None
    key = (torch.arange(kv_heads * length * DIM).reshape(1, kv_heads, length, DIM) % 61 + 64 * lane + 1).to(dtype)
    # Preserve special BF16 bit patterns (including a NaN payload and negative zero).
    if dtype is torch.bfloat16:
        key.view(torch.int16)[..., 0] = -32768
        key.view(torch.int16)[..., 1] = 32705
    value = -key
    raw = torch.zeros(1, length, CONFIG.indexer_head_dim, dtype=dtype)
    for group, score in leaders:
        raw[:, group * 4:group * 4 + 4].fill_(score)
    cache.append(key.to(device), value.to(device), raw.to(device), past_len=0,
                 pool_keys=lambda groups, starts: groups.float().mean(dim=2).to(groups.dtype))
    query = torch.ones(1, 2, CONFIG.indexer_head_dim, dtype=dtype, device=device)
    selected = cache.select(query, past_len=length - 1, budget=BUDGET)
    cache._host_kv[length:].fill_(float("nan"))
    return cache, selected


def _bits_and_strides(actual, expected, selected, strides=None):
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got.dtype == want.dtype == torch.bfloat16 and got.device == want.device
        assert got.shape == want.shape == (1, selected.shape[1], HEADS, DIM)
        # The stager returns stride-2 slices of a `[S, 2, H, D]` block, so `got` is non-contiguous
        # and `want` -- its clone -- is not. Compare against the layout captured at the call.
        if strides is not None:
            assert got.stride() == strides[index]
        # Compare storage bits, including the NaN payload and sign bit of zero.
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        assert not torch.count_nonzero(got.view(torch.int16)[selected < 0])


class _StageTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.transfers = []
        self.gathers = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        op = func._schema.name
        assert "unique" not in op and "sort" not in op
        if op == "aten::copy_" and args[0].device != args[1].device:
            dst, src = args[:2]
            self.transfers.append((src.device.type, dst.device.type, src.numel(), src.dtype, dst.is_pinned()))
        if op == "aten::_to_copy" and "device" in kwargs and kwargs["device"] != args[0].device:
            src = args[0]
            self.transfers.append((src.device.type, kwargs["device"].type, src.numel(), src.dtype, src.is_pinned()))
        if op == "aten::index_select":
            self.gathers.append((args[0].device.type, args[0].data_ptr(), args[2].numel()))
        return func(*args, **kwargs)


@pytest.mark.parametrize("lanes", (1, 2, 3, 4))
def test_selection_order_matches_reference_for_mixed_widths_c4_ties_and_distinct_histories(lanes):
    sources = [
        # Tied groups on different index pages: group 2 wins the tie against group 4.
        _lane(0, 33, ((6, 11), (4, 9), (2, 9))),
        _lane(1, 5),  # Within budget: short chronological selection, without padding.
        _lane(2, 20, ((3, 9), (0, 7))),
        _lane(3, 30, ((5, 9), (4, 7))),
    ][:lanes]
    caches, selections = zip(*sources)
    assert selections[0].tolist() == [[24, 25, 26, 27, 8, 9, 10, 11, 32, -1, -1]]
    if lanes > 1:
        assert selections[1].tolist() == [list(range(5))]
    if lanes > 2:
        assert not (set(selections[0][0].tolist()) & set(selections[2][0].tolist()) - {-1})
    expected = [c.stage_union(ids, budget=BUDGET).rows(0, 1) for c, ids in sources]
    before = [cache.stats() for cache in caches]
    trace = _StageTrace()
    with trace:
        actual = _stager().stage(caches, selections)
    assert trace.transfers == []
    assert trace.gathers == [("cpu", c._host_kv.data_ptr(), int(ids.ge(0).sum())) for c, ids in sources]
    for i, ((cache, ids), result, reference) in enumerate(zip(sources, actual, expected, strict=True)):
        _bits_and_strides(result, reference, ids)
        delta = {k: v - before[i][k] for k, v in cache.stats().items()}
        changed = {k: v for k, v in delta.items() if v}
        assert changed == {"stage_calls": 1, "staged_unique_rows": int(ids.ge(0).sum())}


def test_invalid_slots_never_read_history_including_an_unallocated_lane():
    live, _ = _lane(0, 13, dtype=torch.float16)
    empty, _ = _lane(1, 0)
    # Arbitrary negative values match the reference's mask contract. Mix ID dtypes
    # and use a non-contiguous row to exercise packing into final selection order.
    mixed = torch.tensor([5, 999, -1, 999, 1, 999, -12, 999, 12, 999], dtype=torch.int32)[None, ::2]
    all_invalid = torch.full((1, 7), -42, dtype=torch.int64)
    assert not mixed.is_contiguous()
    refs = [c.stage_union(ids, budget=BUDGET).rows(0, 1) for c, ids in ((empty, all_invalid), (live, mixed))]
    trace = _StageTrace()
    with trace:
        actual = _stager().stage([empty, live], [all_invalid, mixed])
    assert trace.gathers == [("cpu", live._host_kv.data_ptr(), 1)] * 3
    assert empty._host_kv is None and empty.stats()["staged_unique_rows"] == 0
    for got, want, ids in zip(actual, refs, (all_invalid, mixed), strict=True):
        _bits_and_strides(got, want, ids)


def test_invalid_metadata_is_rejected_for_the_entire_batch_before_packing():
    a, left = _lane(0, 17)
    b, right = _lane(1, 18)
    wrong_heads, _ = _lane(1, 18, kv_heads=1)
    dead, _ = _lane(1, 21)
    dead.release()
    stager = _stager(max_lanes=2)
    bad = (
        ((a, b), (left,), ValueError), ((a, a), (left, left), ValueError),
        ((a, b, wrong_heads), (left, right, right), ValueError),
        ((a, wrong_heads), (left, right), ValueError), ((a, dead), (left, right), RuntimeError),
        ((a, b), (left, right.float()), ValueError), ((a, b), (left, right.expand(2, -1)), ValueError),
        ((a, b), (left, right[:, :0]), ValueError),
        ((a, b), (left, torch.empty((1, BUDGET + 4), dtype=torch.int32)), ValueError),
        ((a, b), (left, torch.empty((1, 5), device="meta", dtype=torch.int32)), ValueError),
    )
    before = [cache.stats() for cache in (a, b, wrong_heads, dead)]
    with patch.object(stager, "_download_ids", side_effect=AssertionError("metadata was not prevalidated")):
        for caches, selections, error in bad:
            with pytest.raises(error):
                stager.stage(caches, selections)
    assert [cache.stats() for cache in (a, b, wrong_heads, dead)] == before


def test_bad_id_in_later_lane_does_not_gather_or_commit_any_lane():
    a, left = _lane(0, 17)
    b, _ = _lane(1, 18)
    stager = _stager()
    before = a.stats(), b.stats()
    with patch.object(stager, "_gather", side_effect=AssertionError("bounds were not prevalidated")):
        with pytest.raises(IndexError, match="unwritten"):
            stager.stage([a, b], [left, torch.tensor([[0, b.length]])])
    assert (a.stats(), b.stats()) == before


def test_held_output_is_not_overwritten_by_another_call():
    a, left = _lane(0, 17)
    b, right = _lane(3, 5)
    stager = _stager()
    with torch.inference_mode():
        first, = stager.stage([a], [left])
        # Capture the layout before cloning: `clone()` on a non-contiguous view normalises the
        # strides, so a clone is not a reference for what the stager returned.
        strides = tuple(t.stride() for t in first)
        saved = tuple(t.clone() for t in first)
    second, = stager.stage([b], [right])
    assert first[0].untyped_storage().data_ptr() != second[0].untyped_storage().data_ptr()
    _bits_and_strides(first, saved, left, strides)


@pytest.mark.skipif(os.environ.get("POCKETLLM_TEST_QWEN4_QSA_DECODE_CUDA") != "1", reason="opt-in CUDA parity")
def test_cuda_parity_exact_payloads_and_pinned_storage_reuse():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    sources = [_lane(0, 33, ((6, 11), (2, 9)), device=device), _lane(1, 5, device=device),
               _lane(2, 24, ((5, 7), (3, 9)), device=device), _lane(3, 0, device=device)]
    sources[-1] = (sources[-1][0], torch.full((1, 9), -1, dtype=torch.int32, device=device))
    caches, selections = zip(*sources)
    expected = [c.stage_union(ids, budget=BUDGET).rows(0, 1) for c, ids in sources]
    before = [cache.stats() for cache in caches]
    stager = _stager(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    trace = _StageTrace()
    with torch.cuda.stream(stream), torch.inference_mode(), trace:
        # Selection and staging use a non-default caller-owned stream.
        selections = tuple(ids.clone() for ids in selections)
        actual = stager.stage(caches, selections)
    torch.cuda.current_stream(device).wait_stream(stream)
    width = sum(ids.shape[1] for ids in selections)
    assert trace.transfers == [("cuda", "cpu", width, torch.int32, True),
                               ("cpu", "cuda", width * 2 * HEADS * DIM, torch.bfloat16, True)]
    for i, ((cache, ids), got, want) in enumerate(zip(sources, actual, expected, strict=True)):
        _bits_and_strides(got, want, ids)
        delta = {k: v - before[i][k] for k, v in cache.stats().items()}
        assert delta["stage_calls"] == 1 and delta["staged_unique_rows"] == int(ids.ge(0).sum())
        assert delta["d2h_index_bytes"] == ids.numel() * ids.element_size()
        assert delta["h2d_kv_bytes"] == ids.numel() * 4 * HEADS * DIM
        assert delta["h2d_index_bytes"] == delta["d2h_kv_bytes"] == 0
    pointers = stager._host_ids.data_ptr(), stager._host_kv.data_ptr()
    assert stager._host_ids.is_pinned() and stager._host_kv.is_pinned()
    stager.stage(caches[1:2], selections[1:2])
    assert pointers == (stager._host_ids.data_ptr(), stager._host_kv.data_ptr())
    _bits_and_strides(actual[0], expected[0], selections[0])
