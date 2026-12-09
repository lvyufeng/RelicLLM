"""CPU and CUDA oracles for the opt-in four-lane QSA cache and attention seam."""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from relicllm.models.qwen4_exp.attention import QSAAttention, QSAAttentionCache
from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from relicllm.models.qwen4_exp.tiered_qsa import TieredQSACache, _pack_fp8_kv, _unpack_fp8_kv


@pytest.fixture(autouse=True)
def _legacy_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for setting in ("HOST_KV", "INDEXER_BUDGET", "QSA_FIXED_WIDTH", "ATTN_PHASE_PROFILE",
                    "PREFILL_KV_STAGE_MIB", "QSA_REUSE_INDEX_PAGES", "KV_FP8", "DEVICE_KV_MIB",
                    "KV_GPU_ONLY", "QSA_PACKED_PROJ", "QSA_ROPE_PREFILL"):
        monkeypatch.delenv(f"POCKETLLM_QWEN4_{setting}", raising=False)
    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_CUDA", "0")
    monkeypatch.setenv("POCKETLLM_QWEN4_INCREMENTAL_INDEXER", "0")


def _config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        partial_rotary_factor=0.5, indexer_n_heads=2, indexer_kv_heads=1,
        indexer_head_dim=8, indexer_budget=8, indexer_compress_ratio=4,
    )


def _cache(capacity: int, dtype=torch.bfloat16, **kwargs) -> TieredQSACache:
    return TieredQSACache(_config(), capacity, "cpu", dtype, **kwargs)


def _data(rows: int, *, dtype=torch.bfloat16, seed: int = 261204):
    rng = torch.Generator().manual_seed(seed)
    return (
        torch.randn(1, 2, rows, 8, generator=rng).to(dtype),
        torch.randn(1, 2, rows, 8, generator=rng).to(dtype),
        torch.randn(1, rows, 8, generator=rng).to(dtype),
    )


def _mean_keys(groups: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    return groups.float().mean(dim=2).to(groups.dtype)


def _fill(cache: TieredQSACache, data, boundaries, *, pool=_mean_keys) -> None:
    k, v, raw = data
    for begin, end in zip(boundaries, boundaries[1:]):
        cache.append(k[:, :, begin:end], v[:, :, begin:end], raw[:, begin:end], past_len=begin, pool_keys=pool)


def _live(selection: torch.Tensor) -> list[list[int]]:
    return [row[row >= 0].tolist() for row in selection]


def test_lazy_pages_capacity_and_release() -> None:
    capacity = 1_048_576
    cache = _cache(capacity, page_size=5, index_tile_groups=2, query_tile_rows=2)
    data = _data(15)
    calls = []

    def pool(groups, starts):
        calls.append(starts.tolist())
        return _mean_keys(groups, starts)

    assert cache.length == cache.host_kv_bytes == cache.host_kv_mapped_bytes == cache.index_bytes == 0
    _fill(cache, data, [0, 3], pool=pool)
    assert cache.length == cache.raw_tail_rows == 3
    assert cache.host_kv_bytes == 3 * 2 * 2 * 8 * 2
    assert cache.host_kv_mapped_bytes == capacity * 2 * 2 * 8 * 2
    assert cache.stats()["kv_pages"] == 1
    assert cache.index_bytes == 3 * 8 * 2
    assert calls == []

    _fill(cache, data, [3, 8, 9, 15], pool=pool)
    assert cache.length == 15 and cache.complete_groups == 3 and cache.raw_tail_rows == 3
    assert cache.host_kv_bytes == 15 * 2 * 2 * 8 * 2
    assert cache.index_bytes == (2 * 2 + 3) * 8 * 2
    assert calls == [[0], [4], [8]]
    assert cache._host_kv.device.type == "cpu" and cache._host_kv.dtype is torch.bfloat16
    assert cache.stats()["kv_pages"] == 3
    assert all(page.dtype is torch.bfloat16 for page in cache._index_pages)
    assert cache._raw_tail.untyped_storage().nbytes() == 3 * 8 * 2

    before = (cache.length, cache.host_kv_bytes, cache.index_bytes)
    with pytest.raises(ValueError, match="must start at"):
        _fill(cache, data, [14, 15])
    assert (cache.length, cache.host_kv_bytes, cache.index_bytes) == before
    cache.release()
    cache.release()
    assert cache.released and cache.length == cache.host_kv_bytes == cache.host_kv_mapped_bytes == cache.index_bytes == 0
    with pytest.raises(RuntimeError, match="released"):
        _fill(cache, data, [0, 2])

    short = _cache(7, page_size=5, index_tile_groups=2)
    _fill(short, data, [0, 7])
    assert short.host_kv_bytes == 7 * 2 * 2 * 8 * 2  # Last page is truncated to capacity.
    with pytest.raises(ValueError, match="exceeds capacity"):
        _fill(short, data, [7, 8])
    assert short.length == 7 and short.raw_tail_rows == 3


def test_failed_pool_rolls_back_uncommitted_pages() -> None:
    cache = _cache(32, page_size=5, index_tile_groups=1)
    data = _data(15)
    _fill(cache, data, [0, 5])
    before = (cache.length, cache.host_kv_bytes, cache.index_bytes, cache.raw_tail_rows)

    def invalid_pool(groups, starts):
        return _mean_keys(groups, starts).float() if int(starts[0]) == 8 else _mean_keys(groups, starts)

    with pytest.raises(ValueError, match="model-precision keys"):
        _fill(cache, data, [5, 15], pool=invalid_pool)
    assert (cache.length, cache.host_kv_bytes, cache.index_bytes, cache.raw_tail_rows) == before
    _fill(cache, data, [5, 15])
    assert cache.complete_groups == 3 and cache.raw_tail_rows == 3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_staging_gathers_exact_rows_and_keeps_invalid_slots_zero(dtype: torch.dtype) -> None:
    cache = _cache(15, dtype, page_size=5, query_tile_rows=2)
    k, v, raw = _data(15, dtype=dtype)
    _fill(cache, (k, v, raw), [0, 6, 9])
    # Poison every unwritten row to catch accidental padding reads from the arena's mmap.
    cache._host_kv[9:].fill_(torch.nan)
    ids = torch.tensor([[5, -1, 8, 5, 0, -12], [4, -1, 8, 0, -1, 5]], dtype=torch.int32)
    got_k, got_v = cache.stage(ids, budget=8)
    for actual, source in ((got_k, k), (got_v, v)):
        expected = source[0].transpose(0, 1).to(torch.bfloat16)[ids.clamp_min(0).long()]
        expected[ids < 0] = 0
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    got_k, got_v = cache.stage(torch.full((1, 11), -1, dtype=torch.int32), budget=8)
    assert not got_k.any() and not got_v.any()
    stats = cache.stats()
    assert stats["stage_calls"] == 2 and stats["staged_unique_rows"] == 4
    assert all(stats[name] == 0 for name in ("h2d_kv_bytes", "h2d_index_bytes", "d2h_kv_bytes", "d2h_index_bytes"))
    with pytest.raises(IndexError, match="unwritten"):
        cache.stage(torch.tensor([[9]], dtype=torch.int32), budget=8)
    with pytest.raises(ValueError, match="bounded"):
        cache.stage(torch.zeros(1, 12, dtype=torch.int32), budget=8)


def test_staging_deduplicates_score_tile_but_materializes_smaller_query_tiles() -> None:
    cache = _cache(12, page_size=3, score_tile_rows=4, query_tile_rows=1)
    k, v, raw = _data(12)
    _fill(cache, (k, v, raw), [0, 12])
    ids = torch.tensor([[2, 3, -1], [3, 2, 7], [2, -1, 11], [11, 7, 3]], dtype=torch.int32)
    staged = cache.stage_union(ids, budget=8)
    with pytest.raises(ValueError, match="query_tile_rows"):
        staged.rows(0, 2)
    got = [staged.rows(i, i + 1) for i in range(4)]
    selected = ids.clamp_min(0).long()
    for source, actual in zip((k, v), zip(*got)):
        expected = source[0].transpose(0, 1)[selected]
        expected[ids < 0] = 0
        torch.testing.assert_close(torch.cat(actual), expected, rtol=0, atol=0)
    assert cache.stats()["stage_calls"] == 1
    assert cache.stats()["staged_unique_rows"] == 4


def _dense_select(raw: torch.Tensor, query: torch.Tensor, *, begin: int, budget: int) -> list[list[int]]:
    result = []
    for i, q in enumerate(query):
        end = begin + i + 1
        if end <= budget:
            result.append(list(range(end)))
            continue
        complete_end = end - end % 4
        keys = raw[0, :complete_end].reshape(-1, 4, raw.shape[-1]).float().mean(1).to(raw.dtype)
        scores = (keys.float() @ q.float().t()).relu().sum(-1) / math.sqrt(raw.shape[-1])
        ids = sorted(range(scores.numel()), key=lambda j: (-float(scores[j]), j))[:budget // 4]
        positions = [group * 4 + offset for group in ids for offset in range(4)]
        result.append(positions + list(range(complete_end, end)))
    return result


@pytest.mark.parametrize("tile", [1, 3, 7, 19])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tiled_exact_selection_matches_dense_at_different_positions(tile: int, dtype: torch.dtype) -> None:
    cache = _cache(71, dtype, page_size=9, index_tile_groups=tile, query_tile_rows=4)
    data = _data(67, dtype=dtype)
    _fill(cache, data, [0, 3, 5, 9, 25, 67])
    q = torch.randn(67, 2, 8, generator=torch.Generator().manual_seed(15)).to(dtype)
    for begin, end in ((0, 4), (5, 9), (8, 12), (26, 30), (41, 45), (63, 67)):
        got = cache.select(q[begin:end], past_len=begin, budget=8)
        assert got.dtype is torch.int32 and got.shape[1] <= 11
        assert _live(got) == _dense_select(data[2], q[begin:end], begin=begin, budget=8)


def test_ties_merge_by_lowest_group_id_and_tail_is_complete() -> None:
    cache = _cache(39, index_tile_groups=2, query_tile_rows=4)
    k, v, raw = _data(39)
    scores = torch.tensor([2, 4, 4, 1, 9, 9, 9, 3, 7, 99], dtype=raw.dtype)
    raw.copy_(scores.repeat_interleave(4)[:39].view(1, -1, 1))
    _fill(cache, (k, v, raw), [0, 3, 8, 39])
    queries = torch.ones(4, 2, 8, dtype=raw.dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        selection = cache.select(queries, past_len=35, budget=8)
    assert _live(selection) == [list(range(16, 24)) + list(range(36, end)) for end in range(36, 40)]
    # Eval knows about all keys through 39, but earlier prefill rows cannot see the future
    # and keep the full causal tail across the budget threshold (7 and 9 visible rows).
    tail = cache.select(queries, past_len=5, budget=8)
    assert _live(tail) == [list(range(end)) for end in (6, 7, 8)] + [[4, 5, 6, 7, 0, 1, 2, 3, 8]]


class _TraceScores(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_shapes = []
        self.topk_shapes = []
        self.sort_shapes = []
        self.index_page_casts = 0
        self.page_pointers = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op = func._schema.name
        if (op == "aten::_to_copy" and args[0].dtype is torch.bfloat16
                and (kwargs or {}).get("dtype") is torch.float32
                and args[0].data_ptr() in self.page_pointers):
            self.index_page_casts += 1
        if op == "aten::mm":
            left, right = args
            assert left.dtype is torch.float32 and right.dtype is torch.float32
            self.matmul_shapes.append((tuple(left.shape), tuple(right.shape)))
        if op == "aten::topk":
            assert args[0].dtype is torch.int64
            self.topk_shapes.append(tuple(args[0].shape))
        if op == "aten::sort":
            self.sort_shapes.append(tuple(args[0].shape))
        return func(*args, **(kwargs or {}))


def test_score_workspaces_do_not_follow_context_length() -> None:
    cache = _cache(1_048_576, index_tile_groups=3, query_tile_rows=1, score_tile_rows=2)
    _fill(cache, _data(131), [0, 131])
    queries = torch.ones(2, 2, 8, dtype=torch.bfloat16)
    trace = _TraceScores()
    with trace:
        selected = cache.select(queries, past_len=129, budget=8)
    assert len(trace.matmul_shapes) == 11   # 32 groups, three at a time.
    assert all(a[0] <= 3 and b[1] == 4 for a, b in trace.matmul_shapes)
    assert len(trace.topk_shapes) == 11
    assert all(shape[0] == 2 and shape[1] <= 3 + 2 for shape in trace.topk_shapes)
    assert trace.sort_shapes == [(2, 2)]  # Only final winners, not the complete tiles.
    assert cache.stats()["scored_group_pairs"] == 64
    assert selected.shape == (2, 11)
    with pytest.raises(ValueError, match="bounded"):
        cache.stage(selected, budget=8)
    with pytest.raises(ValueError, match="score_tile_rows"):
        cache.select(queries[:1].expand(3, -1, -1), past_len=128, budget=8)


def test_native_window_final_tile_can_read_the_first_and_last_index_pages() -> None:
    # Use the production page width and absolute position range with small K/V rows on CPU.
    capacity, page_groups, budget = 1_048_576, 16_384, 2048
    cache = _cache(capacity, num_kv_heads=1, index_tile_groups=page_groups)
    last_group = capacity // 4 - 1
    # After the 510 leaders and the previous complete group, one group wins the tie.
    leaders = range(1, 510 + 1)
    marked = {0: 9, page_groups: 9, last_group - 1: 10, last_group: 11}
    shifts = torch.tensor([0, 7, 14, 0, 7, 14, 0, 7])

    def key(positions):
        # All absolute IDs are represented exactly in BF16, without low-bit aliasing.
        return ((positions[..., None] >> shifts) & 127).to(torch.bfloat16)

    def append(begin, end):
        k = key(torch.arange(begin, end))[None, None]
        raw = torch.zeros(1, end - begin, 8, dtype=torch.bfloat16)
        lo, hi = max(begin, leaders.start * 4), min(end, leaders.stop * 4)
        if lo < hi:
            raw[:, lo - begin:hi - begin] = 12
        for group, score in marked.items():
            lo, hi = max(begin, group * 4), min(end, (group + 1) * 4)
            if lo < hi:
                raw[:, lo - begin:hi - begin] = score
        cache.append(k, -k, raw, past_len=begin, pool_keys=_mean_keys)

    # Split both the four-token groups and the final index page across appends.
    past = capacity - 5
    for begin in range(0, past, 65_535):
        append(begin, min(begin + 65_535, past))
    assert cache.length == past and cache.raw_tail_rows == 3
    append(past, capacity)
    assert cache.stats()["index_pages"] == 16
    assert cache.raw_tail_rows == 0 and cache.complete_groups == capacity // 4

    queries = torch.ones(5, 2, 8, dtype=torch.bfloat16)
    selected = cache.select(queries, past_len=past, budget=budget)
    previous = list(range(capacity - 8, capacity - 4))
    newest = list(range(capacity - 4, capacity))
    leader_rows = list(range(leaders.start * 4, leaders.stop * 4))
    # Before the new group is complete, its raw tail is causal but its pooled
    # score must be masked. The tie with the second page goes to group zero.
    assert _live(selected) == (
        [leader_rows + previous + list(range(4)) + newest[:i] for i in range(4)]
        + [leader_rows + newest + previous]
    )
    assert cache.stats()["scored_group_pairs"] == 5 * (capacity // 4)

    staged = cache.stage_union(selected, budget=budget)
    for begin, end in ((0, 4), (4, 5)):
        got_k, got_v = staged.rows(begin, end)
        ids = selected[begin:end]
        expected = key(ids.clamp_min(0)).unsqueeze(-2).masked_fill((ids < 0)[..., None, None], 0)
        torch.testing.assert_close(got_k, expected, rtol=0, atol=0)
        torch.testing.assert_close(got_v, -expected, rtol=0, atol=0)

    cache.release()
    assert cache.host_kv_bytes == cache.host_kv_mapped_bytes == cache.index_bytes == 0


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_reused_index_pages_keep_exact_tiles_and_cast_each_page_once(device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA for the device score parity check")
    device = (torch.device("cuda", torch.cuda.current_device()) if device_name == "cuda"
              else torch.device("cpu"))
    rows, past, budget = 23, 2, 8
    data = tuple(t.to(device) for t in _data(32))
    queries = torch.randn(rows, 2, 8, generator=torch.Generator().manual_seed(21)).to(device, torch.bfloat16)
    trace = _TraceScores()
    comparisons = []
    for reuse in (False, True):
        cache = TieredQSACache(_config(), 32, device, torch.bfloat16, index_tile_groups=2,
                               score_tile_rows=5, reuse_index_pages=reuse)
        _fill(cache, data, [0, 3, 9, 32])
        trace = _TraceScores()
        trace.page_pointers = {page.data_ptr() for page in cache._index_pages}
        with trace:
            tiles = list(cache.select_span(queries, past_len=past, budget=budget))
        comparisons.append((tiles, sorted(trace.matmul_shapes), trace.index_page_casts,
                            cache.stats()["scored_group_pairs"]))
        cache.release()
    (reference, ref_shapes, ref_casts, ref_pairs), (actual, shapes, casts, pairs) = comparisons
    assert ref_shapes == shapes and ref_pairs == pairs > 0
    assert ref_casts == len(ref_shapes) and casts == 3 < ref_casts
    for (a, b, select), (ref_a, ref_b, expected) in zip(actual, reference, strict=True):
        assert (a, b) == (ref_a, ref_b)
        torch.testing.assert_close(select, expected, rtol=0, atol=0)


@pytest.mark.parametrize("reuse", [False, True])
def test_select_span_keeps_score_tile_boundaries_above_reuse_limit(reuse):
    # 7 doesn't divide the reuse block limit: a split must not change the score GEMM sizes.
    cache = _cache(1061, score_tile_rows=7, reuse_index_pages=reuse)
    data = _data(1061)
    _fill(cache, data, [0, 9, 1061])
    queries = data[2][0, 11:].unsqueeze(1)
    for begin, end, actual in cache.select_span(queries, past_len=11, budget=8):
        assert begin % 7 == 0 and end == min(begin + 7, queries.shape[0])
        expected = cache.select(queries[begin:end], past_len=11 + begin, budget=8)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    cache.release()


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("past,rows", [(0, 7), (5, 3), (5, 11), (11, 12)])
def test_pack_resident_prefill_keeps_selection_order_and_causal_counts(reuse, past, rows):
    budget = 8
    cache = _cache(29, index_tile_groups=2, score_tile_rows=3, reuse_index_pages=reuse)
    data = _data(29)
    _fill(cache, data, [0, 4, 17, 29])
    queries = data[2][0, past:past + rows].unsqueeze(1)
    ids, counts = cache.select_prefill(queries, past_len=past, budget=budget)
    assert ids.dtype is counts.dtype is torch.int32
    assert ids.shape == (rows, past + rows if past + rows <= budget else budget + 3)
    for begin, end, tile in cache.select_span(queries, past_len=past, budget=budget):
        actual = ids[begin:end]
        torch.testing.assert_close(actual[:, :tile.shape[1]], tile, rtol=0, atol=0)
        assert (actual[:, tile.shape[1]:] == -1).all()
    assert torch.equal(counts, (ids >= 0).sum(dim=1).int())
    assert torch.equal(ids >= 0, torch.arange(ids.shape[1])[None] < counts[:, None])
    assert (ids < torch.arange(past + 1, past + rows + 1)[:, None]).all()
    assert cache.resident_prefill_kv() is None
    with pytest.raises(ValueError, match="must not be empty"):
        cache.select_prefill(queries[:0], past_len=past, budget=budget)


def _fp8_test_device(device_name: str) -> torch.device:
    if device_name == "cuda":
        if not torch.cuda.is_available() or torch.version.hip is not None:
            pytest.skip("requires NVIDIA CUDA for the resident FP8 cache")
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_kv_packing_matches_byte_oracle(device_name: str, dtype: torch.dtype) -> None:
    device = _fp8_test_device(device_name)
    values = torch.tensor([
        -float("inf"), -600.0, -448.0, -0.0, 0.0, 2**-10, 2**-9, 3 * 2**-10,
        1.0, 1.0625, 1.1875, 416.0, 432.0, 448.0, 600.0, float("inf"), float("nan"),
    ], dtype=dtype)
    # Literal E4M3FN codes exercise signed zero, subnormals, ties, and saturation.
    expected = torch.tensor([
        0xFE, 0xFE, 0xFE, 0x80, 0, 0, 1, 2, 0x38, 0x38, 0x3A,
        0x7D, 0x7E, 0x7E, 0x7E, 0x7E,
    ], dtype=torch.uint8)
    codes = _pack_fp8_kv(values.to(device))
    assert codes.dtype == torch.uint8 and codes.device == device
    torch.testing.assert_close(codes[:-1].cpu(), expected, rtol=0, atol=0)
    assert codes[-1].item() & 0x7F == 0x7F
    decoded = _unpack_fp8_kv(codes).cpu()
    oracle = torch.cat((expected.view(torch.float8_e4m3fn).to(torch.bfloat16), values[-1:].bfloat16()))
    torch.testing.assert_close(decoded, oracle, rtol=0, atol=0, equal_nan=True)
    assert decoded.dtype == torch.bfloat16 and torch.signbit(decoded[3])


def test_fp8_kv_opt_in_does_not_quantize_cpu_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POCKETLLM_QWEN4_KV_FP8", "1")
    cache = _cache(5)
    data = _data(5)
    data[0].fill_(1.03125)
    data[1].fill_(512.0)
    _fill(cache, data, [0, 5])
    assert cache.resident_prefill_kv() is None and cache.resident_index_prefix() is None
    assert cache.stats()["device_kv_bytes"] == cache.stats()["d2h_kv_bytes"] == 0
    key, value = cache.stage(torch.tensor([[0, 4, -1]], dtype=torch.int32), budget=8)
    for actual, source in ((key, data[0]), (value, data[1])):
        torch.testing.assert_close(actual[0, :2], source[0, :, [0, 4]].transpose(0, 1), rtol=0, atol=0)
        assert not actual[0, 2].any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_resident_kv_matches_host_after_growth_and_eviction(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    device = _fp8_test_device("cuda")
    byte_row = 2 * 2 * 8
    monkeypatch.setenv("POCKETLLM_QWEN4_DEVICE_KV_MIB", "0.0625")  # 1024 BF16 / 2048 FP8 rows.
    cfg, rows = _config(), 2050
    kwargs = dict(page_size=127, index_tile_groups=64, prefill_stage_limit_bytes=rows * byte_row * 2)
    baseline = TieredQSACache(cfg, rows, device, dtype, **kwargs)
    monkeypatch.setenv("POCKETLLM_QWEN4_KV_FP8", "1")
    cache = TieredQSACache(cfg, rows, device, dtype, **kwargs)
    monkeypatch.setenv("POCKETLLM_QWEN4_DEVICE_KV_MIB", "0")
    host_only = TieredQSACache(cfg, rows, device, dtype, **kwargs)
    assert cache.resident_prefill_kv() is None and cache.stats()["device_kv_bytes"] == 0

    key, value, raw = _data(rows, dtype=dtype)
    # This FP16 input is just above the FP8 midpoint and would be rounded down
    # incorrectly if K/V were converted to BF16 before encoding.
    key[0, 0, 0, 0] = 1.0634765625
    key[0, 1, 1, 1] = -600
    value[0, 1, 1024, 2] = 600
    value[0, 1, 2049, 2] = float("inf")
    packed = torch.stack((key[0].transpose(0, 1), value[0].transpose(0, 1)), dim=1)
    oracle = packed.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    expected_codes, expected_values = oracle.view(torch.uint8), oracle.to(torch.bfloat16)
    data = tuple(t.to(device) for t in (key, value, raw))

    def check_staged(actual_cache, selected, *, resident):
        before = actual_cache.stats()
        ids = torch.tensor(selected, dtype=torch.int32)
        staged = actual_cache.stage_union(ids.to(device), budget=8)
        got_key, got_value = staged.rows(0, len(selected))
        expected = expected_values[ids.clamp_min(0).long()]
        expected[ids < 0] = 0
        assert got_key.dtype == got_value.dtype == staged.bank().dtype == torch.bfloat16
        torch.testing.assert_close(got_key.cpu(), expected[:, :, 0], rtol=0, atol=0)
        torch.testing.assert_close(got_value.cpu(), expected[:, :, 1], rtol=0, atol=0)
        unique = ids[ids >= 0].unique().numel()
        assert staged.unique_rows() == unique
        after = actual_cache.stats()
        assert after["stage_calls"] - before["stage_calls"] == 1
        assert after["d2h_index_bytes"] - before["d2h_index_bytes"] == (0 if resident else ids.nbytes)
        assert after["h2d_index_bytes"] - before["h2d_index_bytes"] == (0 if resident else ids.nbytes)
        assert after["h2d_kv_bytes"] - before["h2d_kv_bytes"] == (0 if resident else (unique + 1) * byte_row * 2)

    for c in (baseline, cache, host_only):
        _fill(c, data, [0, 3, 1000])
    fp8_prefix = cache.resident_prefill_kv()
    bf16_prefix = baseline.resident_prefill_kv()
    assert fp8_prefix.shape == bf16_prefix.shape == (1000, 2, 2, 8)
    assert fp8_prefix.dtype == torch.uint8 and bf16_prefix.dtype == torch.bfloat16
    assert fp8_prefix.is_contiguous() and fp8_prefix.data_ptr() == cache._device_kv.data_ptr()
    assert baseline.stats()["device_kv_bytes"] == 65536
    assert cache.stats()["device_kv_bytes"] == 32768
    assert baseline.stats()["d2h_kv_bytes"] == 1000 * byte_row * 2
    assert cache.stats()["d2h_kv_bytes"] == 1000 * byte_row
    torch.testing.assert_close(fp8_prefix.cpu(), expected_codes[:1000], rtol=0, atol=0)
    torch.testing.assert_close(bf16_prefix.cpu(), packed[:1000].bfloat16(), rtol=0, atol=0)
    assert cache.raw_tail_rows == baseline.raw_tail_rows and cache.index_bytes == baseline.index_bytes
    query = raw[0, 990:998, None].to(device)
    torch.testing.assert_close(cache.select(query, past_len=990, budget=8),
                               baseline.select(query, past_len=990, budget=8), rtol=0, atol=0)
    del fp8_prefix, bf16_prefix

    for c in (baseline, cache, host_only):
        _fill(c, data, [1000, 1030, 2048])
    assert baseline.resident_prefill_kv() is host_only.resident_prefill_kv() is None
    assert baseline.stats()["device_kv_bytes"] == host_only.stats()["device_kv_bytes"] == 0
    assert cache.stats()["device_kv_bytes"] == 65536
    assert cache.stats()["host_kv_bytes"] == host_only.stats()["host_kv_bytes"] == 2048 * byte_row * 2
    assert cache.stats()["d2h_kv_bytes"] == host_only.stats()["d2h_kv_bytes"] == 2048 * byte_row
    torch.testing.assert_close(cache.resident_prefill_kv().cpu(), expected_codes[:2048], rtol=0, atol=0)
    for c in (cache, host_only):
        torch.testing.assert_close(c._host_kv[:2048], expected_values[:2048], rtol=0, atol=0)
    chosen = [[1024, -1, 2047, 0, 1024], [3, 1000, -99, 1, 2047]]
    check_staged(cache, chosen, resident=True)
    check_staged(host_only, chosen, resident=False)
    check_staged(cache, [[-1, -2]], resident=True)

    _fill(cache, data, [2048, 2049, 2050])
    assert cache.resident_prefill_kv() is None and cache.stats()["device_kv_bytes"] == 0
    assert cache.stats()["host_kv_bytes"] == cache.stats()["host_kv_mapped_bytes"] == rows * byte_row * 2
    assert cache.stats()["d2h_kv_bytes"] == rows * byte_row
    check_staged(cache, chosen, resident=False)
    check_staged(cache, [[2048, 2049, 0, -1]], resident=False)
    torch.testing.assert_close(cache.stage_prefill_prefix().cpu(), expected_values, rtol=0, atol=0)
    assert cache.stats()["prefill_prefix_h2d_bytes"] == rows * byte_row * 2
    with pytest.raises(IndexError, match="unwritten"):
        cache.stage_union(torch.tensor([[rows]], dtype=torch.int32, device=device), budget=8)
    cache.release()
    assert cache.stats()["device_kv_bytes"] == cache.host_kv_bytes == cache.host_kv_mapped_bytes == 0
    assert cache.stats()["d2h_kv_bytes"] == rows * byte_row
    with pytest.raises(RuntimeError, match="released"):
        cache.resident_prefill_kv()


def test_fp8_nan_is_preserved_but_prefix_cannot_use_finite_paged_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    device = _fp8_test_device("cuda")
    monkeypatch.setenv("POCKETLLM_QWEN4_KV_FP8", "1")
    cache = TieredQSACache(_config(), 6, device, torch.bfloat16, page_size=3)
    data = _data(6)
    data[1][0, 1, 2, 6] = float("nan")
    _fill(cache, tuple(t.to(device) for t in data), [0, 2])
    assert cache.resident_prefill_kv() is not None
    _fill(cache, tuple(t.to(device) for t in data), [2, 3, 6])
    assert cache.resident_prefill_kv() is None
    assert cache._device_kv[2, 1, 1, 6].item() & 0x7F == 0x7F
    assert cache._host_kv[2, 1, 1, 6].isnan()
    _, value = cache.stage(torch.tensor([[2, -1]], dtype=torch.int32, device=device), budget=8)
    assert value[0, 0, 1, 6].isnan() and not value[0, 1].any()
    assert cache.stats()["h2d_kv_bytes"] == 0  # The eager gather still uses the shadow.


def test_resident_index_prefix_is_a_live_one_page_gpu_view() -> None:
    device = _fp8_test_device("cuda")
    cache = TieredQSACache(_config(), 16, device, torch.bfloat16, index_tile_groups=2)
    data = tuple(t.to(device) for t in _data(16))
    assert cache.resident_index_prefix() is None
    _fill(cache, data, [0, 3])
    assert cache.resident_index_prefix() is None
    _fill(cache, data, [3, 7])
    first = cache.resident_index_prefix()
    assert first.shape == (1, 8) and first.data_ptr() == cache._index_pages[0].data_ptr()
    _fill(cache, data, [7, 11])
    full = cache.resident_index_prefix()
    assert full.shape == (2, 8) and full.data_ptr() == first.data_ptr()
    expected = _mean_keys(data[2][:, :8].reshape(1, 2, 4, 8), None)[0]
    torch.testing.assert_close(full, expected, rtol=0, atol=0)
    _fill(cache, data, [11, 12])
    assert cache.resident_index_prefix() is None
    cache.release()
    with pytest.raises(RuntimeError, match="released"):
        cache.resident_index_prefix()


def _attention(dtype=torch.bfloat16) -> QSAAttention:
    cfg = _config()
    rng = torch.Generator().manual_seed(2001)

    def weight(*shape):
        return (torch.randn(*shape, generator=rng) * 0.15).to(dtype)

    dim, hidden = cfg.head_dim, cfg.hidden_size
    return QSAAttention(cfg, {
        "index_qk_proj": weight((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, hidden),
        "q_layernorm": weight(dim), "k_layernorm": weight(dim),
        "q_proj": weight(2 * cfg.num_attention_heads * dim, hidden),
        "k_proj": weight(cfg.num_key_value_heads * dim, hidden),
        "v_proj": weight(cfg.num_key_value_heads * dim, hidden),
        "o_proj": weight(hidden, cfg.num_attention_heads * dim),
        "q_norm": weight(dim), "k_norm": weight(dim),
    })


def _rope(positions: int, lanes: int = 1):
    f = torch.tensor([0.71, 0.19])
    lane = torch.arange(lanes).view(lanes, 1, 1)
    phase = torch.arange(positions).view(1, -1, 1) * f * (1 + 0.07 * lane) + 0.17 * lane
    phase = torch.cat((phase, phase), dim=-1)
    return phase.cos().to(torch.bfloat16), phase.sin().to(torch.bfloat16)


@pytest.mark.parametrize("rows,past_len,expect_packed", [(1, 0, False), (64, 0, True), (64, 4033, False)])
def test_packed_projection_keeps_decode_views_and_prefill_order(monkeypatch, rows, past_len, expect_packed):
    """Capture the real projection boundaries without requiring large model weights or a GPU."""
    from relicllm.models.qwen4_exp import attention as attention_module

    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_PACKED_PROJ", "1")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    layer = _attention(torch.float16)
    weights = (layer.q_proj, layer.k_proj, layer.v_proj, layer.indexer.qk_proj)
    packed = layer._prefill_qkvi
    assert layer._qkvi_widths == tuple(w.shape[0] for w in weights)
    assert all(w.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr() for w in weights)
    torch.testing.assert_close(packed, torch.cat(weights), rtol=0, atol=0)
    h = torch.randn(1, rows, 16, generator=torch.Generator().manual_seed(811)).half()
    cos, sin = (t.half() for t in _rope(past_len + rows))
    calls = []
    linear = torch.nn.functional.linear

    def capture(x, w, *args):
        calls.append(w)
        return linear(x, w, *args)

    class ReachedAppend(Exception):
        pass

    class Cache:
        def append(self, k, v, raw_index, **kwargs):
            assert kwargs['past_len'] == past_len
            if expect_packed:
                _, _, exp_v, exp_index = linear(h, packed).split(layer._qkvi_widths, -1)
            else:
                exp_v, exp_index = linear(h, weights[2]), linear(h, weights[3])
            torch.testing.assert_close(v.transpose(1, 2).reshape_as(exp_v), exp_v, rtol=0, atol=0)
            torch.testing.assert_close(raw_index, exp_index[..., -layer.indexer.head_dim:], rtol=0, atol=0)
            assert k.shape == v.shape
            raise ReachedAppend

    monkeypatch.setattr(attention_module.F, "linear", capture)
    monkeypatch.setattr(attention_module, "prefill_linear", capture)
    with pytest.raises(ReachedAppend):
        layer._forward_tiered_lane(h, cos, sin, Cache(), past_len)
    want = [packed] if expect_packed else [weights[3], weights[0], weights[1], weights[2]]
    assert len(calls) == len(want) and all(a is b for a, b in zip(calls, want))


@pytest.mark.parametrize("case", ["eligible", "decode", "foreign-table", "beyond-4k"])
def test_qsa_fused_rope_reads_merged_slices_and_only_its_text_table(monkeypatch, case):
    import sys
    from types import ModuleType

    module = ModuleType("relic_core.kernels.qwen4_qsa_rope_sm75")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_PACKED_PROJ", "1")
    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_ROPE_PREFILL", "1")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    layer = _attention(torch.float16)
    rows = 1 if case == "decode" else 64
    past = 4033 if case == "beyond-4k" else 41
    cos, sin = (t.half() for t in _rope(rows + past))
    half = layer.config.rotary_dim // 2
    packed_rope = torch.cat((cos[0, :4096, :half], sin[0, :4096, :half]), dim=-1)
    layer._iteration_text_rope = (cos, sin, packed_rope)
    if case == "foreign-table":
        cos, sin = cos.clone(), sin.clone()
    hidden = torch.randn(1, rows, 16, generator=torch.Generator().manual_seed(820)).half()
    projection = torch.nn.functional.linear(hidden, layer._prefill_qkvi).split(layer._qkvi_widths, dim=-1)
    calls = []

    def run(qg, k, wq, wk, cache, pos, eps, nq, nkv, dim, rotary_dim, *, norm_beta, contiguous_text_positions):
        calls.append(True)
        assert contiguous_text_positions == (past, rows) and pos is None and cache is packed_rope
        assert wq is layer.q_norm.weight and wk is layer.k_norm.weight
        assert (nq, nkv, dim, rotary_dim, norm_beta, eps) == (4, 2, 8, 4, 1.0, layer.q_norm.eps)
        torch.testing.assert_close(qg, projection[0][0], rtol=0, atol=0)
        torch.testing.assert_close(k, projection[1][0], rtol=0, atol=0)
        assert qg.stride(0) == k.stride(0) == sum(layer._qkvi_widths)
        return torch.full_like(qg[:, :nq*dim], 2), torch.full_like(k, 3), torch.full_like(qg[:, :nq*dim], -4)

    module.fused_qk_rmsnorm_rope_gate = run
    class StopAfterPaged(Exception):
        pass

    class Cache:
        def append(self, k, v, raw_index, **kw):
            assert kw['past_len'] == past
            if case == 'eligible':
                assert (k == 3).all()
                torch.testing.assert_close(v.transpose(1, 2).reshape_as(projection[2]), projection[2], atol=0, rtol=0)

    def paged(q, gate, *unused):
        if case == 'eligible':
            assert q.shape == gate.shape == (rows, 4, 8) and (q == 2).all() and (gate == -4).all()
        raise StopAfterPaged

    monkeypatch.setattr(layer, "_forward_paged_prefill", paged)
    with pytest.raises(StopAfterPaged):
        layer._forward_tiered_lane(hidden, cos, sin, Cache(), past)
    assert bool(calls) == (case == 'eligible')


def test_opt_in_bf16_attention_matches_legacy_with_full_absolute_rope() -> None:
    attention = _attention()
    tiered = _cache(29, page_size=5, index_tile_groups=2, query_tile_rows=2)
    legacy = QSAAttentionCache(_config(), 1, 29, torch.device("cpu"), torch.bfloat16)
    cos, sin = _rope(37)
    hs = torch.randn(1, 29, 16, generator=torch.Generator().manual_seed(194)).to(torch.bfloat16)
    # The tile ending at 13 crosses the sparse-op threshold and a host page boundary. The
    # absolute RoPE table has unused suffix rows, which must never rotate the current query.
    for begin, end in ((0, 6), (6, 13), (13, 14), (14, 18), (18, 29)):
        actual = attention(hs[:, begin:end], cos, sin, tiered, past_len=begin)
        expected = attention(hs[:, begin:end], cos[:, :end], sin[:, :end], legacy, past_len=begin)
        torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.003)
        assert tiered.length == end


def test_prefill_prefix_stage_respects_cap_and_matches_sparse(monkeypatch: pytest.MonkeyPatch) -> None:
    attention = _attention()
    history, rows = 9, 1024
    total = history + rows
    row_bytes = 2 * 2 * 8 * 2
    kwargs = dict(page_size=53, index_tile_groups=29, score_tile_rows=8, query_tile_rows=4)
    sparse = _cache(total + 1, **kwargs)
    capped = _cache(total + 1, prefill_stage_limit_bytes=total * row_bytes - 1, **kwargs)
    monkeypatch.setenv("POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB", "1")
    staged = _cache(total + 1, **kwargs)
    assert sparse.prefill_stage_limit_bytes == 0 and staged.prefill_stage_limit_bytes == 1 << 20
    cos, sin = _rope(total + 4)
    hs = torch.randn(1, total + 1, 16, generator=torch.Generator().manual_seed(633)).to(torch.bfloat16)
    for cache in (sparse, capped, staged):
        attention(hs[:, :history], cos, sin, cache, past_len=0)
        assert cache.stats()["prefill_prefix_calls"] == 0
    expected = attention(hs[:, history:total], cos, sin, sparse, past_len=history)
    actual_capped = attention(hs[:, history:total], cos, sin, capped, past_len=history)
    actual_staged = attention(hs[:, history:total], cos, sin, staged, past_len=history)
    torch.testing.assert_close(actual_capped, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_staged, expected, rtol=0, atol=0)
    assert sparse.stats()["prefill_prefix_calls"] == capped.stats()["prefill_prefix_calls"] == 0
    assert staged.stats()["prefill_prefix_calls"] == 1
    assert staged.stats()["prefill_prefix_h2d_bytes"] == 0  # No cross-device transfers in CPU tests.
    assert staged.stats()["stage_calls"] + rows // 8 - 2 == sparse.stats()["stage_calls"]
    # The staged prefix was temporary and does not take over as the append destination.
    next_sparse = attention(hs[:, total:], cos, sin, sparse, past_len=total)
    next_staged = attention(hs[:, total:], cos, sin, staged, past_len=total)
    torch.testing.assert_close(next_staged, next_sparse, rtol=0, atol=0)
    assert staged.length == total + 1 and staged.stats()["prefill_prefix_calls"] == 1


@pytest.mark.parametrize("per_lane_rope", [False, True])
def test_four_lanes_match_independent_runs_and_release_in_isolation(per_lane_rope: bool) -> None:
    attention = _attention()
    caches = [_cache(32, page_size=3, index_tile_groups=2, query_tile_rows=1) for _ in range(4)]
    references = [_cache(32, page_size=5, index_tile_groups=4, query_tile_rows=4) for _ in range(4)]
    cos, sin = _rope(38, lanes=4 if per_lane_rope else 1)
    starts = (0, 5, 14, 17)
    rng = torch.Generator().manual_seed(20261204)
    hs = torch.randn(4, 32, 16, generator=rng).to(torch.bfloat16)

    def tables(lane):
        idx = lane if per_lane_rope else 0
        return cos[idx : idx + 1], sin[idx : idx + 1]

    rows = []
    for i, start in enumerate(starts):
        if start:
            for cache in (caches[i], references[i]):
                attention(hs[i : i + 1, :start], *tables(i), cache, past_len=0)
        rows.append(hs[i : i + 1, start : start + 2])
    packed = torch.cat(rows, dim=0)
    with pytest.raises(ValueError, match="must start at"):
        attention.forward_tiered(packed, cos, sin, caches, past_lens=(0, 5, 13, 17))
    with pytest.raises(ValueError, match="distinct cache"):
        attention.forward_tiered(packed, cos, sin, [caches[0]] * 4, past_lens=starts)
    assert tuple(c.length for c in caches) == starts

    actual = attention.forward_tiered(packed, cos, sin, caches, past_lens=starts)
    expected = torch.cat([
        attention(row, *tables(i), cache, past_len=starts[i])
        for i, (row, cache) in enumerate(zip(rows, references))
    ], dim=0)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.003)
    assert tuple(c.length for c in caches) == (2, 7, 16, 19)
    with pytest.raises(ValueError, match="absolute RoPE"):
        attention(hs[3:4, 19:20], cos[:1, :2], sin[:1, :2], caches[3], past_len=19)
    assert caches[3].length == 19
    caches[1].release()
    assert caches[1].released
    next_row = attention(hs[3:4, 19:20], *tables(3), caches[3], past_len=19)
    oracle = attention(hs[3:4, 19:20], *tables(3), references[3], past_len=19)
    torch.testing.assert_close(next_row, oracle, rtol=0.02, atol=0.003)
    assert caches[3].length == 20
