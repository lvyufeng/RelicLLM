"""The length-sweep and stability bundle: digests, and agreement with the report.

The 4,300 tok/s figure is one length of one configuration. This pins the records behind the
claim that the configuration's real range is 2,140.81 to 5,699.62 tok/s, and that its generated
IDs differ in every fresh process at prompt 3.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path


BUNDLE = Path(__file__).resolve().parent / "data/qwen4_exp/tp2-sm75-length-sweep"
REPORT = Path(__file__).resolve().parent.parent / "docs/performance/qwen4_tp2_prefill_1to1.md"


def _load(name: str) -> dict:
    return json.loads((BUNDLE / name).read_text())


def test_every_payload_matches_its_manifest_digest():
    manifest = _load("manifest.json")
    covered = manifest["files_sha256"]
    assert covered, "the manifest covers nothing"
    for name, sha in covered.items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == sha, name


def test_no_payload_carries_a_host_path():
    for path in sorted(BUNDLE.rglob("*")):
        if path.is_file():
            text = path.read_text()
            assert "/mnt/data2" not in text, path.name
            assert "/home/lvyufeng" not in text, path.name


def test_the_bundle_states_that_no_arm_is_passed():
    manifest = _load("manifest.json")
    assert "No candidate is promoted" in manifest["gate"]
    assert "stays unpassed and unrelaxed" in manifest["gate"]
    assert any("different client path" in line for line in manifest["limits"])


def test_the_sweep_covers_both_sides_of_the_4096_guard():
    results = _load("runs/length-sweep.json")["results"]
    lengths = [r["input_tokens"] for r in results]
    # Below the guard the opt-in path is reachable; above it the call returns None.
    assert min(lengths) < 2048 and max(lengths) > 4096
    for r in results:
        assert r["uncached_probe"]["cached_tokens"] == 0, r["input_tokens"]
        assert r["uncached_probe"]["prompt_tokens"] == r["input_tokens"]
        assert r["requests"] == 3
        # tok/s is the input length over the median streamed first-token time.
        assert abs(r["tok_per_s"] - r["input_tokens"] / r["median_ttft_s"]) < 1e-6


def test_the_fastest_length_is_not_the_one_that_was_archived():
    results = _load("runs/length-sweep.json")["results"]
    fastest = max(results, key=lambda r: r["tok_per_s"])
    assert fastest["input_tokens"] == 2048
    at_4096 = next(r for r in results if r["input_tokens"] == 4096)
    assert fastest["tok_per_s"] > at_4096["tok_per_s"]
    # The longest length never reaches the opt-in path and is the slowest.
    longest = max(results, key=lambda r: r["input_tokens"])
    assert longest["tok_per_s"] == min(r["tok_per_s"] for r in results)


def test_the_six_processes_agree_with_their_own_summary():
    runs = [r for r in _load("runs/stability-4096-six-processes.json")["runs"] if not r["failed"]]
    assert len(runs) == 6
    summary = _load("runs/stability-4096-six-processes.json")["summary"]
    rates = sorted(r["tok_per_s"] for r in runs)
    assert abs(summary["median_tok_per_s"] - statistics.median(rates)) < 1e-6
    assert abs(summary["mean_tok_per_s"] - statistics.mean(rates)) < 1e-6
    assert abs(summary["min_tok_per_s"] - rates[0]) < 1e-6
    assert abs(summary["max_tok_per_s"] - rates[-1]) < 1e-6
    assert abs(summary["spread_pct"]
               - 100.0 * (rates[-1] - rates[0]) / statistics.median(rates)) < 1e-6
    for r in runs:
        assert r["cached_tokens"] == [0, 0, 0]
        assert r["start_c"] <= 40
        assert len(r["ttft_s"]) == 3
        # Each run's own rate is the input length over its median first-token time.
        assert abs(r["tok_per_s"] - 4096 / r["median_ttft_s"]) < 1e-6


def test_prompt_3_differs_in_every_process_and_the_report_says_so():
    runs = [r for r in _load("runs/stability-4096-six-processes.json")["runs"] if not r["failed"]]
    distinct = [len({tuple(r["output_ids"][i]) for r in runs}) for i in range(3)]
    assert distinct == [2, 2, 6], distinct
    report = REPORT.read_text()
    assert "**6 — a different sequence every\ntime**" in report
    assert "no reproducible output there at all" in report


def test_the_report_quotes_the_measured_sweep_and_stability_numbers():
    sweep = {r["input_tokens"]: r["tok_per_s"] for r in _load("runs/length-sweep.json")["results"]}
    stability = _load("runs/stability-4096-six-processes.json")["summary"]
    report = REPORT.read_text()
    for length, rate in sweep.items():
        assert f"{rate:,.2f}" in report, (length, rate)
    assert f"{stability['median_tok_per_s']:,.2f}" in report
    assert f"{stability['spread_pct']:.2f}%" in report
    # The report must not present a single figure as the configuration's speed.
    assert "not a single 4,300 number" in report


def test_the_report_does_not_claim_a_cause_for_the_flipped_tokens():
    report = REPORT.read_text()
    assert "Neither has been\nisolated by an experiment**" in report
    assert "no cause is claimed for any particular flipped token" in report
    assert "No cause is established." in _load("manifest.json")["limits"][2]
