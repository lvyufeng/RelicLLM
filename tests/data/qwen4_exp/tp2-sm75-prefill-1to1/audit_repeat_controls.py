"""Recheck independent uninstrumented repetitions against the saved 4K/128 benchmarks."""

import itertools
import json
from pathlib import Path

from audit_benches import prompt_hashes, ttft_stats, verify_rows

ROOT = Path(__file__).resolve().parent


def diff(left, right):
    mismatches = [i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y]
    first = mismatches[0] if mismatches else None
    return {"first_mismatch_1based": None if first is None else first + 1,
            "ids_at_first_mismatch": None if first is None else [left[first], right[first]],
            "n_different_positions": len(mismatches)}


def audit():
    shas = prompt_hashes(327166, 1, 3)
    result = {"schema": "qwen4-full-output-repeat-controls-v1", "prompt_sha256": shas, "arms": {}}
    for name, base in (("baseline", "base"), ("ref-ar", "ar")):
        files = [ROOT / "benches" / f"4k128-{base}.json"] + [
            ROOT / "controls" / f"{name}-{n}.json" for n in (1, 2)]
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        for path, cohort in zip(files, rows, strict=True):
            verify_rows(cohort, shas, 128, str(path.name))
        result["arms"][name] = {
            "files": [str(p.relative_to(ROOT)) for p in files],
            "median_ttft_s": [ttft_stats(rs)["median_s"] for rs in rows],
            "paired": {f"{i}-{j}": [diff(a["output_ids"], b["output_ids"])
                                   for a, b in zip(rows[i], rows[j], strict=True)]
                       for i, j in itertools.combinations(range(3), 2)},
        }
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
