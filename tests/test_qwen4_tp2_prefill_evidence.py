"""Validate the saved 4K/128 TP2 experiment without a model, GPU, or network."""

import hashlib
import json
from math import comb
from pathlib import Path
import subprocess
import sys

import pytest


BUNDLE = Path(__file__).resolve().parent / "data/qwen4_exp/tp2-sm75-prefill-1to1"


def load(name):
    return json.loads((BUNDLE / name).read_bytes())


def test_complete_manifest_excludes_generated_bytecode():
    manifest = load("manifest.json")
    files = manifest["files_sha256"]
    payloads = {p.relative_to(BUNDLE).as_posix() for p in BUNDLE.rglob("*")
                if p.is_file() and p != BUNDLE / "manifest.json"
                and "__pycache__" not in p.relative_to(BUNDLE).parts and p.suffix not in {".pyc", ".pyo"}}
    assert set(files) == payloads
    for name, sha in files.items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == sha, name
    benches = {p.stem for p in (BUNDLE / "benches").glob("*.json")}
    traces = {p.stem for p in (BUNDLE / "traces").glob("*.json")}
    audit = load("id-audit.json")
    assert benches == set(manifest["4k128_runs"]) == set(audit["4k128"])
    assert traces == set(manifest["4k1_trace_runs"]) == set(audit["4k1_latency"])
    assert len(audit["4k128_output_id_pairs"]) == comb(len(benches), 2)
    for name in traces:
        capture = load(f"traces/{name}.json")
        entry = manifest["4k1_trace_runs"][name]
        assert entry["run_id"] == capture["run_id"]
        for card in capture["devices"]:
            assert [s["tokens"] for s in card["detail"]["worker_steps"]] == entry["observed_worker_span_tokens"]


@pytest.mark.parametrize("script,report", [
    ("audit_benches.py", "id-audit.json"), ("audit_repeat_controls.py", "controls/repeats-audit.json"),
])
def test_offline_audit_reproduces_bytes(script, report):
    assert subprocess.check_output([sys.executable, "-B", str(BUNDLE / script)]) == (BUNDLE / report).read_bytes()


def test_resident_fixture_identity_and_control_coverage():
    manifest = load("manifest.json")
    runs = {key: row for key, row in manifest["4k128_runs"].items() if row["dataset"] == "follow-up-resident"}
    assert {r["run_id"] for r in runs.values()} == {
        "ours-2048.uyyBt7cD", "ours-2048.GTi5amkm", "ours-4096.A7GfYJMN", "ours-2048.EwNbYipw",
        "ours-2048.bRCb0Nxh", "ours-2048.cTHjiN1B", "ours-2048.2JzCgim3", "ours-4096.5zs0lzNQ",
    }
    fixtures = manifest["relicllm"]["resident_round"]["fixtures"]
    assert set(fixtures) == {"ar-width", "dflash-width", "single"}
    for mode, middle in (("ar-width", 64), ("dflash-width", 256)):
        assert fixtures[mode]["positive_span_tokens"] == [2048, middle, 2048 - middle]
        assert fixtures[mode]["schedule_source_sha256"] == manifest["relicllm"]["ple_round"]["fixtures"][mode]["schedule_source_sha256"]
    for key, row in runs.items():
        fixture = fixtures[row["prefill_width_mode"]]
        assert row["source_snapshot"] == fixture["source_snapshot"]
        if row["prefill_cap"] == 2048:
            assert row["replay_positive_span_tokens"] == fixture["positive_span_tokens"]
        assert "POCKETLLM_QWEN4_KV_FP8_NAN_PRESERVE" in row["environment_unset"]
        assert row["environment_overrides"]["POCKETLLM_QWEN4_KV_GPU_ONLY"] == str(int(key != "4k128-nanmut-mirror-ar"))
    corrected = runs["4k128-resident-both-dflash-widths"]
    assert corrected["run_id"] == "ours-2048.2JzCgim3" and corrected["prefill_width_mode"] == "dflash-width"


@pytest.mark.parametrize("trace,fused,run_id", [
    ("ours-resident-nanoff-ar", False, "ours-2048.fEvqNwr3"),
    ("ours-resident-both-ar", True, "ours-2048.dgprkzYM"),
])
def test_resident_attribution_and_metrics_match_the_same_capture(trace, fused, run_id):
    m = load("manifest.json")["4k1_trace_runs"][trace]
    assert m["run_id"] == run_id and m["metrics"] == f"traces/{trace}-metrics.txt"
    assert m["dataset"] == "follow-up-resident" and m["environment_overrides"]["POCKETLLM_QWEN4_KV_GPU_ONLY"] == "1"
    metrics = dict(line.split() for line in (BUNDLE / m["metrics"]).read_text().splitlines() if line.startswith("relicllm_"))
    kernel_rows = load(m["norm_conv_kernel_audit"])["traces"][trace]
    assert kernel_rows["run_id"] == run_id
    for gpu in load(f"traces/{trace}.json")["devices"]:
        rank, detail = gpu["device_id"], gpu["detail"]
        assert int(metrics[f"relicllm_qwen4_rank_{rank}_peak_host_kv_bytes"]) == 0
        assert int(metrics[f"relicllm_qwen4_rank_{rank}_d2h_kv_bytes_total"]) == 0
        assert "2" not in detail["qsa_gpu_memcpy_by_cupti_kind"]
        total = gpu["memcpy"]["by_direction"]["D2H"]
        assert (total["count"], total["bytes"]) == (1, 8)
        for symbol, flag, count in [("_causal_conv1d_fwd_kernel", "POCKETLLM_QWEN4_GDN_CONV_PREFILL", 90),
                                    ("_fused_qk_rmsnorm_rope_gate_kernel", "POCKETLLM_QWEN4_QSA_ROPE_PREFILL", 30)]:
            assert (m["environment_overrides"].get(flag) == "1") == fused
            recorded = sum(r["count"] for r in kernel_rows["by_device_and_scope"] if r["device_id"] == rank and r["symbol"] == symbol)
            assert recorded == (count if fused else 0)


def test_resident_first_difference_is_not_the_number_of_differences():
    pairs = load("id-audit.json")["4k128_output_id_pairs"]
    for ref, counts, first in [("base", [0, 84, 0], [None, 5, None]),
                               ("ar", [0, 84, 126], [None, 5, 1]),
                               ("dflash", [0, 0, 122], [None, None, 1])]:
        rows = pairs[f"4k128-{ref} vs 4k128-resident-both-ar"]
        assert [r["mismatched_positions"] for r in rows] == counts
        assert [r["first_mismatch_1_based"] for r in rows] == first
    assert pairs["4k128-base vs 4k128-resident-both-ar"][1]["first_mismatch_ids_a_b"] == [4, 15]


def test_target3500_run_identity_threshold_and_dense_repeat():
    manifest = load("manifest.json")
    arms = {r["reader_variant"]: (name, r) for name, r in manifest["4k128_runs"].items()
            if r["dataset"] == "follow-up-target3500"}
    assert {k: r["run_id"] for k, (_, r) in arms.items()} == {
        "base": "ours-2048.UbnRkG20", "flat": "ours-2048.MSqVj7zI", "padded": "ours-2048.jTnLcjnl",
        "decoded": "ours-2048.j1G4vLCv", "dense": "ours-2048.fZuLhCmB", "dense-repeat": "ours-2048.Z4KvsrAz",
        "dense-original-selector": "ours-2048.MzQYZnwO", "dense-bulk-selector": "ours-2048.cGwvcg69",
    }
    audit = load("id-audit.json")
    pairs = audit["4k128_output_id_pairs"]
    for k, (name, row) in arms.items():
        assert not row["trace"] and row["replay_positive_span_tokens"] == [2048, 64, 1984]
        assert row["environment_overrides"]["POCKETLLM_QWEN4_KV_GPU_ONLY"] == "1"
        assert row["environment_overrides"]["POCKETLLM_QWEN4_PROFILE"] == "0"
        stats = audit["4k128"][name]
        assert stats["output_id_counts"] == [128] * 3 and stats["first_event_id_counts"] == [1] * 3
        assert (stats["input_tokens_per_median_s"] >= 3500) == (k in ("dense", "dense-repeat", "dense-bulk-selector"))
        assert any(r["mismatched_positions"] for r in pairs[f"4k128-base vs {name}"])
    first, repeat = (arms[k][0] for k in ("dense", "dense-repeat"))
    assert [r["mismatched_positions"] for r in pairs[f"4k128-base vs {first}"]] == [0, 0, 125]
    assert [r["mismatched_positions"] for r in pairs[f"4k128-base vs {repeat}"]] == [0, 0, 127]
    between = pairs[f"{first} vs {repeat}"]
    assert [r["mismatched_positions"] for r in between] == [0, 0, 128]
    assert between[2]["first_mismatch_1_based"] == 1 and between[2]["first_mismatch_ids_a_b"] == [271, 220]


def test_target3500_replay_exactness_is_limited_to_the_captured_tensors():
    setting = load("manifest.json")["relicllm"]["target3500_round"]
    paths = setting["replay_evidence"]["files"]
    replay, sparse, dense = (load(paths[f]) for f in ("replay.json", "cmp-report.json", "dense-replay.json"))
    assert not setting["speculation"]
    for rows in (2048, 64, 1984):
        k = str(rows)
        flat_plan = setting["plans"]["flat"][k]
        assert flat_plan == [int(x) for x in replay[k]["best_exact"].split("/")]
        padded_warps, stages = setting["plans"]["padded"][k]
        assert flat_plan == [2, 1] and stages == 1
        for option in ("orig", "flat", "decoded", f"pad{padded_warps}"):
            r = sparse[k][option]
            assert r["elements"] == rows * 8 * 256 and r["unequal_fp16"] == 0 and r["max_abs"] == 0
        assert dense[k]["elements"] == rows * 8 * 256 and dense[k]["unequal_fp16"] > 0
    assert sum(r["unequal_fp16"] for r in dense.values()) == 956_636


def test_target3500_dense_worker_replaces_only_the_two_wide_spans():
    trace = "ours-target3500-dense-ar"
    row = load("manifest.json")["4k1_trace_runs"][trace]
    dispatch = load(row["dense_dispatch_audit"])
    assert row["run_id"] == dispatch["run_id"] == "ours-2048.ZX4Zkekh"
    assert row["trial_driver_mode"] == "dense-trace" and row["reader_variant"] == "dense"
    assert row["source_snapshot"] == load("manifest.json")["4k128_runs"]["4k128-target3500-dense"]["source_snapshot"]
    for g in load(f"traces/{trace}.json")["devices"]:
        assert g["kernels"]["count"] == 7894 and g["phases"]["attention_qsa"]["kernel"]["count"] == 3040
        assert "2" not in g["detail"]["qsa_gpu_memcpy_by_cupti_kind"]
        for step in g["detail"]["worker_steps"]:
            counts = {r["symbol"]: r["count"] for r in dispatch["by_step"]
                      if r["device_id"] == g["device_id"] and r["label"] == step["label"]}
            assert counts["persistent_topk_kernel"] == counts["_qsa_mqa_paged_prefill_kernel"] == 10
            wide = step["tokens"] in (2048, 1984)
            assert counts.get("_qsa_predecode_kv_sm75", 0) == (10 if wide else 0)
            assert counts.get("_gather_softmax_scatter", 0) == (160 if wide else 0)
            assert counts.get("_qsa_sparse_paged_gqa_splitk_kernel", 0) == (0 if wide else 10)


def test_untimed_same_operands_control_preserves_fixture_and_rank_counts():
    manifest = load("manifest.json")
    diag = manifest["controls"]["target3500_same_operands"]
    assert diag["run_id"] == "ours-2048.Y2O9Gmk9" and not diag["timing_valid"]
    assert diag["run_id"] not in {r["run_id"] for a in ("4k128_runs", "4k1_trace_runs") for r in manifest[a].values()}
    assert diag["prefill_fixture"] == manifest["relicllm"]["target3500_round"]["reference_fixture"]
    assert diag["request"]["request_1_based_including_warmup"] == 4 and diag["request"]["warmups"] == 1
    assert diag["request"]["prompt_sha256"] == load("id-audit.json")["prompt_sha256"]["4k128"][2]
    fields = diag["jsonl_fields"]
    assert fields == ["past", "rows", "different_order_rows", "different_sorted_membership_rows",
                      "different_fp16_output_rows", "different_output_same_membership_rows", "different_count_rows"]
    expected = {
        "0": [[0, 0, 0, 0, 0], [601, 0, 601, 601, 0], [19768, 1, 4740, 4739, 0]],
        "1": [[0, 0, 0, 0, 0], [598, 0, 598, 598, 0], [19776, 0, 4366, 4366, 0]],
    }
    assert set(diag["rank_files"]) == set(expected)
    for rank, path in diag["rank_files"].items():
        rows = [json.loads(line) for line in (BUNDLE / path).read_text().splitlines()]
        spans = [(0, 2048), (2048, 64), (2112, 1984)]
        assert [tuple(row[:2]) for row in rows] == [span for span in spans for _ in range(10)]
        for i, (past, width) in enumerate(spans):
            ten = rows[10*i:10*(i+1)]
            assert all(len(row) == 7 and all(type(v) is int and 0 <= v <= width for v in row[2:]) for row in ten)
            assert all(row[3] <= row[2] and row[4] - row[3] <= row[5] <= row[4] for row in ten)
            totals = [sum(col) for col in zip(*(row[2:] for row in ten), strict=True)]
            assert totals == expected[rank][i]
            assert diag["aggregate_by_rank_and_width"][rank][str(width)] == {
                "past": past, "layer_calls": 10, "query_rows": 10 * width, **dict(zip(fields[2:], totals, strict=True)),
            }


def test_order_check_separate_repeat_and_ablations():
    manifest = load("manifest.json")
    round_spec = manifest["relicllm"]["order_check_round"]
    assert not round_spec["speculation"]
    assert round_spec["reference_fixture"] == manifest["relicllm"]["target3500_round"]["reference_fixture"]
    assert round_spec["source_files_sha256"]["qsa_indexer_prefill.py"] == manifest["files_sha256"][round_spec["selector_artifact"]] == (
        "598c8253001c02e69aea489e1c1981297d9906e35f60efc1d1e55cb0b8696c17")
    arms = {key: row for key, row in manifest["4k128_runs"].items() if row["dataset"] == "follow-up-order-check"}
    p = "4k128-order-check-"
    flags = {"conv-off": "POCKETLLM_QWEN4_GDN_CONV_PREFILL", "ple-compute-off": "POCKETLLM_QWEN4_PLE_COMPUTE_PREFILL",
             "ple-lookup-off": "POCKETLLM_QWEN4_PLE_UVA_PREFILL", "hc-off": "POCKETLLM_QWEN4_HC_PREFILL",
             "route-off": "POCKETLLM_QWEN4_ROUTE_PREFILL", "bf16-kv": "POCKETLLM_QWEN4_KV_GPU_ONLY",
             "marlin-off": "POCKETLLM_QWEN4_NVFP4_MARLIN"}
    assert set(arms) == {p + name for name in ["a", "b", *flags]}
    assert arms[p + "a"]["run_id"] == "ours-2048.2Cdj4hoZ" and arms[p + "b"]["run_id"] == "ours-2048.WLSDRiXI"
    assert arms[p + "hc-off"]["run_id"] == "ours-2048.6f7ucBGQ"
    assert arms[p + "route-off"]["run_id"] == "ours-2048.00Cd1F12"
    assert len({a["run_id"] for a in arms.values()}) == len(arms)
    audit = load("id-audit.json")
    pairs = audit["4k128_output_id_pairs"]
    assert [r["mismatched_positions"] for r in pairs[f"{p}a vs {p}b"]] == [0, 0, 0]
    # Prompt 3 either keeps or loses the original agreement; the other two prompts are fixed.
    # These are observations of one run each, not a claim that a switch is necessary.
    prompt_three = {"a": (None, 0), "b": (None, 0), "conv-off": (2, 127), "ple-compute-off": (2, 127),
                    "ple-lookup-off": (2, 127), "hc-off": (3, 126), "route-off": (None, 0),
                    "bf16-kv": (2, 127), "marlin-off": (2, 127)}
    for name, data in arms.items():
        variant = name.removeprefix(p)
        assert data["replay_positive_span_tokens"] == [2048, 64, 1984] and not data["trace"]
        expected_env = dict(arms[p + "a"]["environment_overrides"])
        if variant in flags:
            expected_env[flags[variant]] = "0"
        assert data["environment_overrides"] == expected_env
        assert data["kv_cache_dtype_flag"] == ("bfloat16" if variant == "bf16-kv" else "fp8")
        vs_base = pairs[f"4k128-base vs {name}"]
        assert vs_base[0]["mismatched_positions"] == 0
        assert vs_base[1] == {"first_mismatch_1_based": 5, "mismatched_positions": 84, "first_mismatch_ids_a_b": [4, 15]}
        assert (vs_base[2]["first_mismatch_1_based"], vs_base[2]["mismatched_positions"]) == prompt_three[variant]
        assert vs_base[2]["mismatched_positions"] > 0 or audit["4k128"][name]["input_tokens_per_median_s"] > 3500
    # Prompt-3 agreement in this cohort belongs to exactly these runs; the 300/384 count is
    # 128 + (128 - 84) + 128 and is asserted per run below.


def test_order_check_matched_count_and_refusal_record():
    manifest = load("manifest.json")
    audit = load("id-audit.json")
    pairs = audit["4k128_output_id_pairs"]
    p = "4k128-order-check-"
    for variant in ("a", "b", "route-off"):
        vs_base = pairs[f"4k128-base vs {p}{variant}"]
        matched = sum(128 - row["mismatched_positions"] for row in vs_base)
        assert matched == 300, (variant, matched)
        assert [row["mismatched_positions"] for row in vs_base] == [0, 84, 0]
    refusal = manifest["relicllm"]["order_check_round"]["rejected_configuration"]
    assert refusal["timing_valid"] is False
    assert refusal["settings"] == {"POCKETLLM_QWEN4_QSA_PACKED_PROJ": "0",
                                   "POCKETLLM_QWEN4_QSA_ROPE_PREFILL": "1"}
    text = (BUNDLE / refusal["record"]).read_text()
    assert "not a timing measurement" in text and refusal["guard"] in text
    assert not list((BUNDLE / "benches").glob("*packed*"))
    assert manifest["files_sha256"][refusal["record"]]


def test_refusal_and_fork_state_records_carry_no_host_paths():
    forbidden = ("/mnt/", "/home/", "/tmp/", "pzMKCyvk", "oqWdEwFs")
    for name in ("controls/order-check-packed-proj-refusal.txt",):
        text = (BUNDLE / name).read_text()
        assert not [token for token in forbidden if token in text], name
