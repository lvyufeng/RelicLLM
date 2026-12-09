"""Checkpoint-free, one-layer Qwen4-35B-A3B tiered-QSA canary for one TP2 rank.

From the repo root (with Torch and relic-core importable):

    python tests/bench_qwen4_tiered_sm75.py --device cpu
    python tests/bench_qwen4_tiered_sm75.py --device cuda:0 --histories all --split
    python tests/bench_qwen4_tiered_sm75.py --device cuda:0 --histories 8K 64K \
        --prefill-rows 1024 --prefix-mib 128

Each JSON line is a result or a setup record. The default is an 8K smoke: four
lanes, decode plus a 16-row late prefill. The 1M case reserves space for all
sample appends within the native limit and prints the actual lane offsets.
The fill uses normal append/pooling,
but projects no historical tokens and evaluates no historical attention. Only
the compressed BF16 index and shared absolute RoPE tables span the history on
CUDA. A temporary K/V prefix is allowed only in the explicit capped arm, and
only when the production prefill heuristic chooses it. Arms replay identical
inputs in fresh caches, sequentially, so parity does not double resident RAM.

These are synchronized *per-lane*, one-layer times (including projections,
append and staging), not full TP2 wall times. CUDA events bracket the stream
and can include gaps while the host gathers or submits work. The phase replay
splits select (including top-k) from sparse gather/copy/materialization for
one real score tile, not a decomposition of the entire forward.

At 1M, four lanes need about 4 GiB of host KV, 256 MiB of device index and
256 MiB of shared RoPE for this single layer/rank, plus weights, scratch and
allocator/context overhead. An opt-in prefix adds at most its cap, one lane at
a time. For a QSA-only four-lane decode tick, sum the lane walls then multiply
by 10 QSA layers; use the slower TP rank, not the sum (and measure contention
in a real two-rank run). For payload/memory the ranks *do* add, but RoPE and
transient scratch are shared across layers on each rank. For prefill, weight
score time by scored group pairs over successive spans and transfer time by
observed unions/prefix bytes, not late-span tokens/sec times context length.
MoE, GDN, TP collectives and serving are excluded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relicllm.models.qwen4_exp.attention import QSAAttention
from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from relicllm.models.qwen4_exp.layers import MRoPE, apply_rotary_pos_emb, prefill_linear
from relicllm.models.qwen4_exp.tiered_qsa import TieredQSACache, _PREFILL_STAGE_MIN_ROWS


HIDDEN, Q_HEADS, KV_HEADS, HEAD_DIM = 2048, 8, 1, 256
INDEX_HEADS, INDEX_DIM, C, BUDGET = 4, 128, 4, 2048
MIB = 1 << 20
NATIVE_CONTEXT = 1 << 20
HISTORIES = (8 << 10, 64 << 10, 256 << 10, 512 << 10, NATIVE_CONTEXT)
KV_ROW_BYTES = 2 * KV_HEADS * HEAD_DIM * 2  # K and V in BF16.
DTYPE = torch.bfloat16
COUNTERS = (
    "scored_group_pairs", "stage_calls", "staged_unique_rows", "h2d_kv_bytes",
    "h2d_index_bytes", "d2h_kv_bytes", "d2h_index_bytes", "prefill_prefix_calls",
    "prefill_prefix_h2d_bytes", "prefill_prefix_ooms",
)


def _emit(kind: str, **fields) -> None:
    print(json.dumps({"kind": kind, **fields}), flush=True)


def _rss_bytes() -> int | None:
    try:
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _memory(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"rss_bytes": _rss_bytes()}
    return {
        "rss_bytes": _rss_bytes(),
        "cuda_allocated_bytes": torch.cuda.memory_allocated(device),
        "cuda_reserved_bytes": torch.cuda.memory_reserved(device),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


class _Timer:
    def __init__(self, device: torch.device):
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if self.stream is not None:
            self.start = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)
            # Materialize timing events outside the first measurement.
            self.start.record(self.stream)
            self.end.record(self.stream)
            self.end.synchronize()

    def sync(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()

    def measure(self, fn):
        self.sync()
        started = time.perf_counter()
        if self.stream is not None:
            self.start.record(self.stream)
        result = fn()
        if self.stream is not None:
            self.end.record(self.stream)
            self.end.synchronize()
        wall_ms = 1000 * (time.perf_counter() - started)
        cuda_ms = self.start.elapsed_time(self.end) if self.stream is not None else None
        return result, (wall_ms, cuda_ms)


def _timings(samples: list[tuple[float, float | None]]) -> dict:
    wall, cuda = zip(*samples)
    out = {"samples": len(samples), "host_wall_ms_p50": statistics.median(wall),
           "host_wall_ms_min": min(wall), "host_wall_ms_max": max(wall)}
    if cuda[0] is not None:
        out.update(cuda_event_ms_p50=statistics.median(cuda), cuda_event_ms_min=min(cuda),
                   cuda_event_ms_max=max(cuda))
    return out


def _normal(shape: tuple[int, ...], rng: torch.Generator, *, scale: float = 1.0) -> torch.Tensor:
    x = torch.randn(shape, generator=rng, device=rng.device, dtype=torch.float32)
    if scale != 1.0:
        x.mul_(scale)
    return x.to(DTYPE)


def _layer(device: torch.device, seed: int) -> QSAAttention:
    cfg = Qwen4ExpTextConfig(
        hidden_size=HIDDEN, num_hidden_layers=40, num_attention_heads=2 * Q_HEADS,
        num_key_value_heads=2 * KV_HEADS, head_dim=HEAD_DIM, max_position_embeddings=NATIVE_CONTEXT,
        indexer_n_heads=INDEX_HEADS, indexer_kv_heads=1, indexer_head_dim=INDEX_DIM,
        indexer_budget=BUDGET, indexer_compress_ratio=C,
    )
    rng = torch.Generator(device=device).manual_seed(seed)

    def weight(out_dim, in_dim=HIDDEN):
        return _normal((out_dim, in_dim), rng, scale=in_dim ** -0.5)

    attn = QSAAttention(cfg, {
        "q_proj": weight(2 * Q_HEADS * HEAD_DIM),
        "k_proj": weight(KV_HEADS * HEAD_DIM), "v_proj": weight(KV_HEADS * HEAD_DIM),
        "o_proj": weight(HIDDEN, Q_HEADS * HEAD_DIM),
        "index_qk_proj": weight((INDEX_HEADS + 1) * INDEX_DIM),
        **{name: torch.zeros(dim, dtype=DTYPE, device=device) for name, dim in (
            ("q_norm", HEAD_DIM), ("k_norm", HEAD_DIM),
            ("q_layernorm", INDEX_DIM), ("k_layernorm", INDEX_DIM),
        )},
    }, num_heads=Q_HEADS, num_kv_heads=KV_HEADS, indexer_heads=INDEX_HEADS)
    if attn.indexer.budget != BUDGET:
        raise ValueError("unset POCKETLLM_QWEN4_INDEXER_BUDGET to use the native 2048-position budget")
    return attn


def _rope(attn: QSAAttention, capacity: int, tile: int, device: torch.device):
    rope = MRoPE(attn.config, device)
    cos = torch.empty((1, capacity, attn.config.rotary_dim), dtype=DTYPE, device=device)
    sin = torch.empty_like(cos)
    for start in range(0, capacity, tile):
        end = min(start + tile, capacity)
        c, s = rope(torch.arange(start, end, device=device)[None], DTYPE)
        cos[:, start:end].copy_(c)
        sin[:, start:end].copy_(s)
    return cos, sin


def _fill(cache, history, tile, rng, attn, cos, sin) -> None:
    def pool(groups, starts):
        return attn.indexer._rotated_groups(groups, starts, cos, sin)

    for start in range(0, history, tile):
        rows = min(tile, history - start)
        shape = (1, KV_HEADS, rows, HEAD_DIM)
        cache.append(_normal(shape, rng), _normal(shape, rng), _normal((1, rows, INDEX_DIM), rng),
                     past_len=start, pool_keys=pool)
    assert (cache.length, cache.complete_groups, cache.raw_tail_rows) == (history, *divmod(history, C))


def _check_selection(cache, selected, queries, past) -> str:
    ids = selected.cpu()
    ends = torch.arange(past + 1, past + 1 + ids.shape[0])
    group_keep = torch.minimum(ends // C, torch.full_like(ends, BUDGET // C))
    want = group_keep * C + ends % C
    valid = ids >= 0
    assert not (ids >= ends[:, None]).any(), "selection included a future position"
    torch.testing.assert_close(valid.sum(dim=1), want)
    # Independent dense FP32 scoring and sort for a small CPU case; check winners
    # as a set and allow a near tie at the cutoff because GEMM tiling may round
    # differently. Never copy a full device index or allocate a dense GPU reference.
    if cache.device.type != "cpu" or cache.length > 16 * 1024:
        return "causal"
    groups = int(ends[-1]) // C
    keys = torch.cat([
        page[:min(groups - offset, cache.index_tile_groups)]
        for offset, page in zip(range(0, groups, cache.index_tile_groups), cache._index_pages)
    ]) if groups else None
    for row in {0, ids.shape[0] - 1}:
        end = int(ends[row])
        chosen = ids[row, valid[row]]
        if end <= BUDGET:
            torch.testing.assert_close(chosen, torch.arange(end, dtype=torch.int32))
            continue
        complete, tail = divmod(end, C)
        chosen_groups = chosen[:BUDGET].reshape(-1, C)
        chosen_group_ids = chosen_groups[:, 0].long() // C
        torch.testing.assert_close(chosen_groups, (chosen_group_ids[:, None] * C + torch.arange(C)).int())
        torch.testing.assert_close(chosen[BUDGET:], torch.arange(end - tail, end, dtype=torch.int32))
        assert chosen_group_ids.unique().numel() == BUDGET // C, "duplicate selected group"
        scores = (keys[:complete].float() @ queries[row].float().t()).relu().sum(-1) / math.sqrt(INDEX_DIM)
        reference_scores = scores.sort(descending=True).values[: BUDGET // C]
        actual_scores = scores[chosen_group_ids].sort(descending=True).values
        torch.testing.assert_close(actual_scores, reference_scores, rtol=2e-5, atol=1e-5)
    return "causal_and_dense_cpu_topk_scores"


def _probe(cache, attn, hidden, past, cos, sin, timer, args) -> dict:
    rows = min(hidden.shape[1], cache.score_tile_rows)
    # Use the same projection row count and strides as the forward, then one score tile.
    q = prefill_linear(hidden, attn.indexer.qk_proj)[..., :INDEX_HEADS * INDEX_DIM]
    q = attn.indexer.q_layernorm(q.unflatten(-1, (INDEX_HEADS, INDEX_DIM)))
    q = apply_rotary_pos_emb(q[:, :rows], cos[:, past:past + rows], sin[:, past:past + rows],
                             unsqueeze_dim=2)[0]

    def select():
        return cache.select(q, past_len=past, budget=BUDGET)

    selected = select()
    result = {"selection_check": _check_selection(cache, selected, q, past), "probe_rows": rows}
    if not args.split:
        return result

    def stage():
        staged = cache.stage_union(selected, budget=BUDGET)
        for begin in range(0, rows, cache.query_tile_rows):
            staged.rows(begin, min(begin + cache.query_tile_rows, rows))
        return staged.unique_rows()

    stage()  # Warm the standalone replay; include host work in its wall time.
    score = [timer.measure(select)[1] for _ in range(args.repeats)]
    staging = [timer.measure(stage) for _ in range(args.repeats)]
    return {**result, "select": _timings(score), "sparse_staging": _timings([t for _, t in staging]),
            "probe_unique_rows": staging[-1][0]}


def _span(attn, caches, rngs, cos, sin, rows, timer, args, history, cap, references, compare) -> None:
    lane_samples = [[] for _ in caches]
    lane_payloads = [[] for _ in caches]
    lane_starts = [[] for _ in caches]
    lane_memory = [{} for _ in caches]
    for step in range(args.warmup + args.repeats):
        for lane, (cache, rng) in enumerate(zip(caches, rngs, strict=True)):
            past = cache.length
            hidden = _normal((1, rows, HIDDEN), rng)

            def forward():
                end = past + rows
                return attn(hidden, cos[:, :end], sin[:, :end], cache, past_len=past)

            if step < args.warmup:
                forward()
                continue
            before = cache.stats()
            if cache.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(cache.device)
            output, timing = timer.measure(forward)
            after = cache.stats()
            memory = lane_memory[lane]
            for key, value in _memory(cache.device).items():
                if value is not None:
                    memory[key] = max(memory.get(key, 0), value)
            lane_samples[lane].append(timing)
            lane_starts[lane].append(past)
            delta = {key: after[key] - before[key] for key in COUNTERS}
            lane_payloads[lane].append(delta)
            # Select computes a tile's pairs before masking its early rows. For a short
            # tile below budget the implementation takes the chronological shortcut.
            pairs = 0
            for begin in range(0, rows, cache.score_tile_rows):
                end = min(begin + cache.score_tile_rows, rows)
                if past + end > BUDGET:
                    pairs += (end - begin) * ((past + end) // C)
            assert delta["scored_group_pairs"] == pairs and cache.length == past + rows
            if delta["prefill_prefix_calls"]:
                assert rows >= _PREFILL_STAGE_MIN_ROWS and cache.host_kv_bytes <= cap
            if step + 1 == args.warmup + args.repeats:
                # One whole output per lane/span, outside timed regions, no second live GPU cache.
                check = {}
                out = output.cpu()
                assert torch.isfinite(out).all(), "nonfinite QSA output"
                if compare:
                    key = rows, lane
                    if cap:
                        torch.testing.assert_close(out.view(torch.int16), references.pop(key).view(torch.int16))
                        check["strict_output_parity"] = "bit_exact"
                    else:
                        references[key] = out
                if not cap and (lane == 0 or args.split):
                    check.update(_probe(cache, attn, hidden, past, cos, sin, timer, args))
                _emit("forward", history=history, arm="capped" if cap else "strict", lane=lane,
                      rows=rows, past_lens=lane_starts[lane], **_timings(lane_samples[lane]),
                      payload_per_sample=lane_payloads[lane], memory_max_after_samples=memory, **check)
            del output


def _run_arm(attn, history, starts, extra, cos, sin, cap, compare, references, spans, timer, args, device):
    caches = [TieredQSACache(attn.config, start + extra, device, DTYPE, num_kv_heads=KV_HEADS,
                            prefill_stage_limit_bytes=cap) for start in starts]
    try:
        rngs = [torch.Generator(device=device).manual_seed(args.seed + lane + 1) for lane in range(args.lanes)]
        before = _memory(device)
        started = time.perf_counter()
        for cache, start, rng in zip(caches, starts, rngs):
            _fill(cache, start, args.fill_rows, rng, attn, cos, sin)
        timer.sync()
        stats = [cache.stats() for cache in caches]
        _emit("filled", history=history, arm="capped" if cap else "strict", prefix_cap_bytes=cap,
              initial_lengths=starts, fill_seconds=time.perf_counter() - started,
              logical_host_kv_bytes=sum(c.host_kv_bytes for c in caches),
              mapped_host_kv_bytes=sum(c.host_kv_mapped_bytes for c in caches),
              index_bytes=sum(c.index_bytes for c in caches),
              fill_d2h_kv_bytes=sum(s["d2h_kv_bytes"] for s in stats),
              memory_before=before, memory_after=_memory(device))
        for rows in spans:
            _span(attn, caches, rngs, cos, sin, rows, timer, args, history, cap, references, compare)
    finally:
        for cache in caches:
            cache.release()


def _history(value: str) -> int:
    unit = {"K": 1 << 10, "M": NATIVE_CONTEXT}.get(value[-1:].upper())
    try:
        length = int(value[:-1] if unit else value) * (unit or 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid token count: {value}") from exc
    if not 1 <= length <= NATIVE_CONTEXT:
        raise argparse.ArgumentTypeError("history must be between 1 and 1M")
    return length


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda:0", help="cuda[:ordinal] or cpu")
    p.add_argument("--histories", nargs="+", default=["8K"], metavar="SIZE",
                   help="initial history labels, e.g. 8K 64K 256K 512K 1M, or 'all' (default: 8K)")
    p.add_argument("--lanes", type=int, choices=range(1, 5), default=4, help="independent request caches (default: 4)")
    p.add_argument("--prefill-rows", type=int, nargs="+", default=[16], metavar="ROWS",
                   help="late prefill span(s), 0 alone tests decode only (default: 16)")
    p.add_argument("--prefix-mib", type=int, default=0, help="add a capped-prefix arm when eligible (default: 0)")
    p.add_argument("--fill-rows", type=int, default=8192, help="bounded synthesis tile, at most 32768 (default: 8192)")
    p.add_argument("--warmup", type=int, default=1, help="untimed append/forwards per lane per span (default: 1)")
    p.add_argument("--repeats", type=int, default=2, help="timed append/forwards per lane per span (default: 2)")
    p.add_argument("--split", action="store_true", help="replay one score tile for phase attribution in the strict arm")
    p.add_argument("--cpu-threads", type=int, default=2, help="Torch host thread count, also on CUDA (default: 2)")
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args()
    if not (1 <= args.warmup and 1 <= args.repeats and 1 <= args.cpu_threads and 0 <= args.seed < (1 << 63)):
        p.error("warmup, repeats and cpu-threads must be positive, and seed must be a nonnegative int64")
    if not 1 <= args.fill_rows <= 32768 or args.prefix_mib < 0:
        p.error("fill-rows must be in 1..32768 and prefix-mib nonnegative")
    if args.prefill_rows != [0] and any(not 2 <= n <= 8192 for n in args.prefill_rows):
        p.error("prefill-rows must be in 2..8192, or 0 alone to skip prefill")
    try:
        args.histories = (HISTORIES if args.histories == ["all"]
                          else tuple(dict.fromkeys(map(_history, args.histories))))
        args.device = torch.device(args.device)
    except (argparse.ArgumentTypeError, ValueError, RuntimeError) as exc:
        p.error(str(exc))
    if args.device.type not in {"cpu", "cuda"}:
        p.error("device must be CPU or CUDA")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable; use --device cpu for the reference smoke")
    return args


@torch.inference_mode()
def main() -> None:
    args = _parse_args()
    device = args.device
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")  # Tiered exact selection requires IEEE FP32.
    gpu = {}
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.set_device(device)
        gpu = {"gpu": torch.cuda.get_device_name(device), "sm": torch.cuda.get_device_capability(device),
               "cuda_version": torch.version.cuda, "cuda_free_bytes": torch.cuda.mem_get_info(device)[0]}
    timer = _Timer(device)
    attn = _layer(device, args.seed)
    # Decode near the target length before appending each late prefill span.
    spans = (1, *(n for n in dict.fromkeys(args.prefill_rows) if n))
    extra = (args.repeats + args.warmup) * sum(spans)
    if extra + args.lanes > NATIVE_CONTEXT:
        raise SystemExit("warmup + repeats require too many append positions for the native 1M context")
    _emit("config", torch_version=torch.__version__, device=str(device), dtype="bf16", lanes=args.lanes,
          q_heads=Q_HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, index_heads=INDEX_HEADS,
          index_head_dim=INDEX_DIM, compression=C, budget=BUDGET, seed=args.seed,
          fill_rows=args.fill_rows, spans=spans, repeats=args.repeats, warmup=args.warmup,
          cpu_threads=args.cpu_threads, **gpu)
    for history in args.histories:
        # At 1M reserve an in-context suffix for all append-only samples, never score beyond native.
        first = min(history, NATIVE_CONTEXT - extra - args.lanes + 1)
        starts = [first + lane for lane in range(args.lanes)]
        capacity = starts[-1] + extra
        timer.sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        (cos, sin), rope_time = timer.measure(lambda: _rope(attn, capacity, args.fill_rows, device))
        _emit("position_tables", history=history, capacity=capacity, bytes=2 * cos.numel() * cos.element_size(),
              **_timings([rope_time]), **_memory(device))
        cap = args.prefix_mib * MIB
        # Ask the live cache about eligibility in the forward. This cheap capacity bound only
        # skips an entirely redundant second fill when no append here could reach the prefix gate.
        compare = cap > 0 and any(
            rows >= _PREFILL_STAGE_MIN_ROWS and (first + rows) * KV_ROW_BYTES <= cap for rows in spans
        )
        references = {}
        _run_arm(attn, history, starts, extra, cos, sin, 0, compare, references, spans, timer, args, device)
        if compare:
            _run_arm(attn, history, starts, extra, cos, sin, cap, compare, references, spans, timer, args, device)
            assert not references
        elif cap:
            _emit("capped_skipped", history=history, prefix_cap_bytes=cap,
                  reason="no >=1024-row prefill could fit this cap")
        del cos, sin


if __name__ == "__main__":
    main()
