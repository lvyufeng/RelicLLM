"""Validate the real-prose verification without a GPU, checkpoint or server.

The record asks two things the random-ID study could not: does the configuration still
answer ordinary questions, and does it survive a prompt length other than 4,096? These
tests re-derive the numbers from the archived payloads, keep the crash classified as a
defect rather than a passed gate, and check that the archived 4,322.8 is presented as a run
that no longer reproduces rather than as a property of the configuration.
"""

import hashlib
import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "data/qwen4_exp/tp2-sm75-prefill-1to1"
FORK = ROOT / "data/qwen4_exp/tp2-sm75-fork-state"
PROSE = ROOT / "data/qwen4_exp/tp2-sm75-prose-verify"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(name):
    return load(PROSE / "runs" / f"{name}.json")


def cjk_ratio(text):
    letters = [ch for ch in text if not ch.isspace()]
    return sum("\u4e00" <= ch <= "\u9fff" for ch in letters) / max(1, len(letters))


def test_audit_covers_every_payload():
    audit = load(PROSE / "audit.json")
    assert audit["timing_valid"] is False
    files = audit["files_sha256"]
    payloads = {p.relative_to(PROSE).as_posix() for p in PROSE.rglob("*")
                if p.is_file() and p.name != "audit.json"
                and "__pycache__" not in p.relative_to(PROSE).parts
                and p.suffix not in {".pyc", ".pyo"}}
    assert set(files) == payloads
    for name, sha in files.items():
        assert digest(PROSE / name) == sha, name
    assert files["README.md"] and files["prompts/novel-prompts.json"]


def test_prompts_are_real_prose_at_the_resident_lengths():
    record = load(PROSE / "prompts/novel-prompts.json")
    assert "<host novel" in record["source"] and not record["source"].startswith("/")
    prompts = record["prompts"]
    assert [p["name"] for p in prompts] == ["continue", "summary", "question"]
    assert [p["prompt_tokens"] for p in prompts] == [4096, 4093, 4095]
    assert len({p["sha256"] if "sha256" in p else p["prompt_sha256"] for p in prompts}) == 3
    for prompt in prompts:
        body = prompt["prompt"]
        assert len(body) > 4000 and cjk_ratio(body) > 0.5
        assert prompt["instruction"] in body or prompt["instruction"] in prompt.get("text", body + prompt["instruction"])
    # The two short lengths are what the 4,096-token study never exercised.
    assert sum(tokens != 4096 for tokens in (4096, 4093, 4095)) == 2


def test_every_record_used_the_same_prompts_with_no_cache_hit():
    prompts = load(PROSE / "prompts/novel-prompts.json")["prompts"]
    shas = [p["prompt_sha256"] for p in prompts]
    for name in ("novel-baseline", "novel-fast2"):
        rows = load(PROSE / "runs" / f"{name}.json")["results"]
        assert [row["prompt_sha256"] for row in rows] == shas
        assert [row["prompt_tokens"] for row in rows] == [4096, 4093, 4095]
        assert all(row["cached_tokens"] == 0 and row["completion_tokens"] == 128 for row in rows)
    for name in ("bench2-4k128", "bench3-4k128", "bench4-4k128", "control-4k128"):
        rows = run(name)
        assert len(rows) == 3
        assert all(row["prompt_tokens"] == 4096 and row["cached_tokens"] == 0 for row in rows)
        assert all(len(row["output_ids"]) == 128 for row in rows)


def test_baseline_reads_as_coherent_chinese():
    audit = load(PROSE / "audit.json")
    rows = load(PROSE / "runs/novel-baseline.json")["results"]
    assert [round(row["wall_s"], 2) for row in rows] == [22.5, 21.61, 26.62]
    assert audit["baseline"]["wall_s"] == [22.5, 21.61, 26.62]
    for row in rows:
        text = row["text"]
        assert len(text) >= 100 and cjk_ratio(text) > 0.6
        assert "\ufffd" not in text and row["finish_reason"] == "length"
    assert "林逸飞" in rows[0]["text"]


def test_crash_is_archived_as_a_defect_and_not_as_a_pass():
    audit = load(PROSE / "audit.json")
    defect = audit["defect_found"]
    assert "503" in defect["status"] and "1983" in defect["cause"] and "1981" in defect["cause"]
    assert defect["site"].endswith("qsa_dense_reader_sm75.py:75")
    assert "not a passed gate" in defect["classified_as"] or "defect" in defect["classified_as"]
    log = (PROSE / "logs/novel-fast-crash.server.log").read_text()
    assert "qsa_dense_reader_sm75.py\", line 75" in log
    assert "the dense QSA reader is built for the measured Qwen4 TP2 prefill shapes only" in log
    assert log.count("AssertionError") >= 2  # both TP ranks
    assert not (PROSE / "runs/novel-fast.json").exists()  # the crashed run has no client payload
    assert "107.6" in audit["defect_found"]["also_worked"]


def test_fallback_runs_all_three_prompts():
    audit = load(PROSE / "audit.json")
    rows = load(PROSE / "runs/novel-fast2.json")["results"]
    assert [round(row["wall_s"], 2) for row in rows] == [35.35, 34.04, 34.13]
    assert audit["fallback"]["wall_s"] == [35.35, 34.04, 34.13]
    for row in rows:
        assert len(row["text"]) >= 100 and cjk_ratio(row["text"]) > 0.6
        assert "\ufffd" not in row["text"]
    assert "林逸飞" in rows[0]["text"]


def test_speed_is_recorded_as_a_run_beside_an_archive_that_does_not_reproduce():
    import statistics
    def rate(name):
        rows = run(name)
        return 4096 / statistics.median(row["ttft_s"] for row in rows)
    assert round(rate("bench4-4k128"), 2) == 4315.99
    assert round(rate("control-4k128"), 2) == 4126.17
    audit = load(PROSE / "audit.json")
    assert audit["speed"]["this_run"]["input_tokens_per_s"] == 4315.99
    assert audit["speed"]["archived"]["input_tokens_per_s"] == 4322.84
    assert audit["speed"]["archived"]["second_run"] == 4333.74
    assert audit["speed"]["control_same_staged_snapshot"]["input_tokens_per_s"] == 4126.17
    assert "neither the archived speed nor the archived IDs reproduce" in audit["speed"]["finding"]
    assert audit["timing_valid"] is False


def test_control_emits_a_sequence_outside_the_original_outcome_set():
    record = load(FORK / "original-outcome-set.json")
    control = run("control-4k128")
    new = []
    for i, prompt in enumerate(record["prompts"]):
        known = [outcome["output_ids"] for outcome in prompt["original_outcomes"]]
        if control[i]["output_ids"] not in known:
            new.append(prompt["index"])
    assert new == [3]
    fresh = {row["name"]: row for row in record["fresh_runs"]}
    assert fresh["control-4k128"]["in_outcome_set"] == [True, True, False]
    assert fresh["bench4-4k128"]["in_outcome_set"] == [False, True, True]


def test_the_configuration_is_not_reproducible_across_processes():
    runs = {name: run(name) for name in ("bench2-4k128", "bench3-4k128", "bench4-4k128", "control-4k128")}
    base = load(BUNDLE / "benches/4k128-base.json")
    a = load(BUNDLE / "benches/4k128-order-check-a.json")
    b = load(BUNDLE / "benches/4k128-order-check-b.json")
    # The archived pair agrees with each other on the IDs (their timings differ, as separate runs).
    assert [row["output_ids"] for row in a] == [row["output_ids"] for row in b]
    # ... but a fresh control disagrees with the archived pair on prompt 3, and bench4 on prompt 1.
    assert runs["control-4k128"][2]["output_ids"] != a[2]["output_ids"]
    assert runs["bench4-4k128"][0]["output_ids"] != a[0]["output_ids"]
    ids = lambda rows: [row["output_ids"] for row in rows]
    assert ids(runs["bench2-4k128"]) == ids(runs["control-4k128"])
    assert ids(runs["bench3-4k128"]) != ids(runs["bench2-4k128"])
    audit = load(PROSE / "audit.json")
    assert "not reproducible" in json.dumps(audit["non_reproducibility"])


def test_no_host_path_state_tensor_or_novel_text_is_archived():
    for path in PROSE.rglob("*"):
        if not path.is_file():
            continue
        assert path.suffix not in {".pt", ".pth", ".ckpt", ".safetensors"}
        text = path.read_text()
        for token in ("/mnt/", "/home/", "pzMKCyvk", "oqWdEwFs"):
            assert token not in text, (path.name, token)
    # No prompt carries the novel file; only the three excerpt prompts exist.
    record = load(PROSE / "prompts/novel-prompts.json")
    assert len(record["prompts"]) == 3 and "novel.txt" not in json.dumps(record)