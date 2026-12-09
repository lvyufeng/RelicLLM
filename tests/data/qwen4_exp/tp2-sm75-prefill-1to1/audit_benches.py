"""Recompute the paired TTFT statistics and full output-ID comparisons offline."""

from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parent
LONG_RUNS = tuple(f"4k128-{name}" for name in (
    "base", "paged", "ar", "dflash", "marlin", "full-bf16", "full-fp16", "matched",
    "hc-only", "route-only", "hc-route", "ar-split", "ar-split-hc-route", "flashqla-isolated",
    "prep-4096", "integrated-4096", "integrated-ar",
    "reference-index-ar", "resident-ar", "resident-reference-ar", "resident-single",
    "ple-gate-ar", "ple-lookup-ar", "ple-all-ar", "ple-gpu-ar", "ple-all-single",
    "ple-all-dflash-widths",
    "ref-conv-ar", "ref-rope-ar", "ref-both-ar", "ref-both-dflash-widths", "ref-both-single",
    "nanmut-mirror-ar", "resident-nanoff-ar", "resident-nanoff-single", "resident-conv-ar",
    "resident-rope-ar", "resident-both-ar", "resident-both-dflash-widths", "resident-both-single",
    "target3500-base", "target3500-flat", "target3500-padded", "target3500-decoded", "target3500-dense",
    "target3500-dense-repeat", "target3500-dense-original-selector", "target3500-dense-bulk-selector",
    "order-check-a", "order-check-b", "order-check-conv-off", "order-check-ple-compute-off",
    "order-check-ple-lookup-off", "order-check-bf16-kv", "order-check-marlin-off",
    "order-check-hc-off", "order-check-route-off",
))
TRACE_RUNS = (
    "ours-4096", "ours-2048", "ours-paged-4096", "reference-2048",
    "ours-full-4096", "ours-matched-2048", "ref-ar", "ours-integrated-ar",
    "ours-resident-ar", "ours-ple-ar", "ours-norm-conv-ar", "ours-resident-nanoff-ar", "ours-resident-both-ar",
    "ours-target3500-dense-ar",
)


def sha_ids(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()


def prompt_hashes(seed: int, warmups: int, timed: int) -> list[str]:
    rng = random.Random(seed)
    hashes = [sha_ids([rng.randrange(1000, 200000) for _ in range(4096)])
              for _ in range(warmups + timed)]
    return hashes[warmups:]


def verify_rows(rows: list[dict], expected: list[str], outputs: int, name: str) -> None:
    if [row["prompt_sha256"] for row in rows] != expected:
        raise ValueError(f"Unexpected prompt hashes for {name}")
    for row in rows:
        if (row["prompt_tokens"] != 4096 or row["cached_tokens"] != 0
                or len(row["output_ids"]) != outputs
                or any(type(i) is not int or i < 0 for i in row["output_ids"])
                or (outputs and not 0 < row["decode_tokens"] < outputs)
                or (not outputs and row["decode_tokens"] != 0)):
            raise ValueError(f"Unexpected request or token-ID record for {name}: {row['prompt_sha256']}")


def ttft_stats(rows: list[dict]) -> dict:
    seconds = [row["ttft_s"] for row in rows]
    return {
        "sample_s": seconds,
        "median_s": statistics.median(seconds),
        "input_tokens_per_median_s": 4096 / statistics.median(seconds),
    }


def offline_audit() -> dict:
    long_prompts = prompt_hashes(327166, 1, 3)
    short_prompts = prompt_hashes(4242, 2, 5)
    trace_prompts = prompt_hashes(83721, 0, 1)
    if len(set(long_prompts + short_prompts + trace_prompts)) != 9:
        raise ValueError("Unexpected duplicate prompt between cohorts")

    long_rows = {name: json.loads((ROOT / "benches" / f"{name}.json").read_text(encoding="utf-8"))
                 for name in LONG_RUNS}
    long_stats = {}
    for name, rows in long_rows.items():
        verify_rows(rows, long_prompts, 128, name)
        long_stats[name] = {
            **ttft_stats(rows),
            "median_decode_tokens_per_s": statistics.median(row["decode_tokens"] / row["decode_s"] for row in rows),
            "median_wall_s": statistics.median(row["wall_s"] for row in rows),
            "output_id_counts": [len(row["output_ids"]) for row in rows],
            "first_event_id_counts": [len(row["output_ids"]) - row["decode_tokens"] for row in rows],
            "output_id_sha256": [sha_ids(row["output_ids"]) for row in rows],
        }

    pairs = {}
    for a, b in combinations(LONG_RUNS, 2):
        comparisons = []
        for ra, rb in zip(long_rows[a], long_rows[b], strict=True):
            ids_a, ids_b = ra["output_ids"], rb["output_ids"]
            different = [i for i, (x, y) in enumerate(zip(ids_a, ids_b, strict=True), 1) if x != y]
            first = different[0] if different else None
            comparisons.append({
                "first_mismatch_1_based": first,
                "mismatched_positions": len(different),
                "first_mismatch_ids_a_b": [ids_a[first - 1], ids_b[first - 1]] if first is not None else None,
            })
        pairs[f"{a} vs {b}"] = comparisons

    short_stats = {}
    for name in TRACE_RUNS:
        trace = json.loads((ROOT / "traces" / f"{name}.json").read_text(encoding="utf-8"))
        verify_rows(trace["untraced"], short_prompts, 0, name)
        verify_rows([trace["traced"]], trace_prompts, 0, name)
        short_stats[name] = {
            **ttft_stats(trace["untraced"]),
            "traced_s": trace["traced"]["ttft_s"],
            "output_ids_recorded": False,
        }
    return {
        "schema": "qwen4-tp2-sm75-prefill-id-audit-v1",
        "prompt_sha256": {"4k128": long_prompts, "4k1_untraced": short_prompts, "4k1_traced": trace_prompts},
        "4k128": long_stats,
        "4k128_output_id_pairs": pairs,
        "4k1_latency": short_stats,
    }


if __name__ == "__main__":
    print(json.dumps(offline_audit(), indent=2))
