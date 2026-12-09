"""Recheck the immutable two-card serving evidence without a checkpoint or GPU."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import check_qwen4_four_lanes as check


BUNDLE = Path(__file__).parent / "data/qwen4_exp/tp2-sm75-20261204"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
RESIDENT_BYTES_PER_RANK = 9_059_737_600
# Software counter targets, not bandwidth measurements. The last sampled token has no KV row.
WINDOWS = [
    ("8K", 8_192, 335_503_360, 315_463_040),
    ("64K", 65_536, 2_684_313_600, 21_463_356_800),
    ("256K", 262_144, 10_737_377_280, 343_615_395_200),
]


def _load(name):
    return json.loads((BUNDLE / name).read_bytes())


def test_bundle_hashes_cover_all_captured_artifacts():
    manifest = _load("manifest.json")
    digests = manifest["reports_sha256"]
    assert set(digests) == {p.name for p in BUNDLE.iterdir() if p.name != "manifest.json"}
    assert set(manifest["sequence"]) | set(manifest["fresh_server_runs"]) == {
        "short-smoke.json", *(f"four-{label}.json" for label, *_ in WINDOWS),
    }
    for name, digest in digests.items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == digest, name


def test_short_checkpoint_parity_and_fresh_packed_decode():
    report = _load("short-smoke.json")
    assert report["ok"] and not report["errors"]
    isolated = report["results"]["isolated"]
    packed = report["results"]["concurrent"]
    assert len(isolated) == len(packed) == 4
    for one, four, prompt_length in zip(isolated, packed, report["prompt_lengths"], strict=True):
        assert one["done"] and four["done"] and not one["deadline_exceeded"] and not four["deadline_exceeded"]
        assert one["text"] == four["text"] and one["sse_token_ids"] == four["sse_token_ids"]
        assert one["finish_reason"] == four["finish_reason"]
        assert one["usage"] == four["usage"] and four["usage"]["prompt_tokens"] == prompt_length
    before, after = (report["metrics"][name] for name in ("before", "after"))
    width4 = check.WIDTH_COUNTERS[4]
    assert after[width4] - before[width4] == report["width4_decode_steps"] == 9
    assert after["requests_total"] - before["requests_total"] == 8
    assert all(after[name] == before[name] for name in (*check.EXPERT_BYTES, *check.EXPERT_CALLS))


@pytest.mark.parametrize("label, context, d2h_bytes, score_pairs", WINDOWS, ids=[row[0] for row in WINDOWS])
def test_captured_exact_window_rechecks_against_current_proof(label, context, d2h_bytes, score_pairs):
    report = _load(f"four-{label}.json")
    assert report["schema"] == "qwen4-four-lanes-v1"
    assert report["ok"] and report["functional_ok"] and report["full_context_proven"]
    assert not report["errors"] and not report["full_context_errors"]
    assert report["model_label"] == "Qwen/Qwen4-35B-A3B"
    assert report["tokenizer_sha256"] == TOKENIZER_SHA256
    assert report["per_lane_context_budget"] == context and report["per_lane_max_new_tokens"] == 64
    assert 0 <= report["max_pairwise_shared_prefix_tokens"] < 16
    assert report["completion_tokens"] == 256 and report["all_four_client_output_overlap_seconds"] > 0

    lanes = report["lanes"]
    assert [lane["lane"] for lane in lanes] == list(range(4))
    assert len({lane["request_id"] for lane in lanes}) == len({lane["prompt_ids_sha256_uint32le"] for lane in lanes}) == 4
    all_codes = {fact["code"] for lane in lanes for fact in lane["facts"]}
    assert len(all_codes) == 12
    prompt = context - 64
    for lane in lanes:
        assert lane["prompt_tokens_sent"] == prompt and lane["client_first_event_seconds"] > 0
        assert not lane["deadline_exceeded"] and not lane["errors"]
        early, mid, late = [fact["token_offset"] for fact in lane["facts"]]
        assert early == prompt * 2 // 100 and mid == prompt // 2 and prompt * 95 // 100 <= late <= prompt * 98 // 100
        # The on-disk report holds relative times, not the stream's raw perf_counter timestamps.
        replay = {**lane, "first_at": lane["client_first_event_seconds"]}
        assert not check._validate_lane(replay, lane, all_codes, context, 64)
        assert replay["context_status"] == lane["context_status"] == "exact"
        assert replay["retrieval"] == lane["retrieval"]

    before, after, deltas = (report["engine_metrics"][name] for name in ("before", "after", "deltas"))
    assert before["qwen4_exp_context_positions"] == 1_048_576
    assert all(before[k] == 0 for k in ("requests_active", "qwen4_live_lanes", "qwen4_reserved_positions"))
    assert all(after[k] == RESIDENT_BYTES_PER_RANK for k in check.EXPERT_RESIDENT)
    # Historical reports predate the explicit QSA flag. Recheck the raw counters at the actual chunk size.
    args = SimpleNamespace(context=context, max_new_tokens=64, prefill_chunk_tokens=1024, min_width4_steps=32)
    errors = []
    assert check._decode_proof(lanes, before, after, args, prompt, errors) == deltas
    assert errors == []
    assert deltas[check.WIDTH_COUNTERS[4]] == 60
    assert after[check.LAST_WIDTH4_POSITION] == report["minimum_written_positions_at_last_width4_tick"] == context - 4
    for rank in (0, 1):
        assert deltas[f"qwen4_rank_{rank}_d2h_kv_bytes_total"] == d2h_bytes
        assert deltas[f"qwen4_rank_{rank}_scored_group_pairs_total"] == score_pairs
        assert deltas[f"qwen4_rank_{rank}_expert_grouped_calls_total"] == 0


@pytest.mark.parametrize("context, d2h_bytes, score_pairs", [
    (524_288, 21_474_795_520, 1_374_446_867_840),
    (1_048_576, 42_949_632_000, 5_497_694_115_200),
])
def test_long_window_qsa_counter_targets(context, d2h_bytes, score_pairs):
    idle = dict.fromkeys(check.QSA_METRICS, 0)
    measured = {f"qwen4_rank_{rank}_{name}": count for rank in (0, 1)
                for name, count in zip(check.QSA_WORK, (d2h_bytes, score_pairs), strict=True)}
    assert check._qsa_proof(context - 64, [64] * 4, 1024, idle, idle, measured) == []
