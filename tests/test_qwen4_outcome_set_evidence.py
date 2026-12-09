"""Check the outcome-set acceptance record without a GPU, checkpoint or rerun.

The record answers one question: does a candidate emit any 128-ID sequence the pinned
original RelicLLM never emitted on the same prompt? These tests re-derive every claim
from the archived payloads rather than trusting the record's own summary, and they keep
the two criteria apart — the 384-ID gate against the single archived cohort stays
unpassed, and the outcome-set criterion is the separate basis for judging tokens sound.
"""

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "data/qwen4_exp/tp2-sm75-prefill-1to1"
FORK = ROOT / "data/qwen4_exp/tp2-sm75-fork-state"
RECORD = FORK / "original-outcome-set.json"
CANDIDATES = ("order-check-a", "order-check-b")


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    data = load(path)
    assert isinstance(data, list) and len(data) == 3
    return data


def test_record_is_timing_free_and_names_its_sources():
    record = load(RECORD)
    assert record["timing_valid"] is False
    assert record["question"].startswith("Does a candidate emit")
    names = {c["name"] for c in record["original_cohorts"]}
    assert names == {"archived", "served-base-1-repeat-1", "served-base-1-repeat-2",
                     "served-base-2-repeat-1", "served-base-2-repeat-2"}
    # Five original cohorts: the archived one plus two cohorts from each fresh process.
    assert len(record["original_cohorts"]) == 5
    assert {c["arm"] for c in record["candidates"]} == set(CANDIDATES)


def test_every_cohort_is_the_same_three_prompts_with_no_cache_hit():
    record = load(RECORD)
    prompts = [p["prompt_sha256"] for p in record["prompts"]]
    assert len(set(prompts)) == 3
    for cohort in record["original_cohorts"]:
        path = (BUNDLE if cohort["root"] == BUNDLE.name else FORK) / cohort["path"]
        data = rows(path)
        assert [r["prompt_sha256"] for r in data] == prompts
        assert all(r["cached_tokens"] == 0 and r["prompt_tokens"] == 4096 for r in data)
        assert all(len(r["output_ids"]) == 128 for r in data)


def test_original_outcome_sets_are_recomputed_from_the_cohorts():
    record = load(RECORD)
    for i, prompt in enumerate(record["prompts"]):
        seen = {}
        for cohort in record["original_cohorts"]:
            path = (BUNDLE if cohort["root"] == BUNDLE.name else FORK) / cohort["path"]
            ids = rows(path)[i]["output_ids"]
            seen.setdefault(json.dumps(ids), []).append(cohort["name"])
        assert len(prompt["original_outcomes"]) == len(seen)
        for outcome in prompt["original_outcomes"]:
            key = json.dumps(outcome["output_ids"])
            assert sorted(outcome["seen_in"]) == sorted(seen[key])
            differing = [k + 1 for k, (a, b) in enumerate(
                zip(outcome["output_ids"], prompt["archived_output_ids"])) if a != b]
            assert outcome["differs_from_archived_at"] == len(differing)
            assert outcome["first_difference_from_archived_1based"] == (differing[0] if differing else None)
        # The archived outcome is always present and always the first, zero-difference entry.
        assert prompt["original_outcomes"][0]["differs_from_archived_at"] == 0
        assert prompt["original_outcomes"][0]["output_ids"] == prompt["archived_output_ids"]


def test_measured_outcome_counts_match_the_report():
    record = load(RECORD)
    counts = {p["index"]: sorted(len(o["seen_in"]) for o in p["original_outcomes"])
              for p in record["prompts"]}
    # Prompt 1 was unanimous; prompts 2 and 3 split two ways across the five original runs.
    assert counts == {1: [5], 2: [2, 3], 3: [1, 4]}


def test_archived_candidate_pair_matches_outcomes_but_fresh_runs_do_not():
    """The two archived runs matched; fresh runs of the same configuration do not."""
    record = load(RECORD)
    assert record["status"] == "withdrawn-for-the-configuration"
    for prompt in record["prompts"]:
        for match in prompt["candidate_matches"]:
            assert match["arm"] in CANDIDATES
            assert match["emits_nothing_new"] is True
            assert match["identical_to_original_outcome"] is not None
            outcome = prompt["original_outcomes"][match["identical_to_original_outcome"] - 1]
            assert outcome["output_ids"] == match["output_ids"]
    # The withdrawn claim: fresh runs of the configuration do emit sequences the original never did.
    fresh = {row["name"]: row for row in record["fresh_runs"]}
    assert fresh["control-4k128"]["in_outcome_set"] == [True, True, False]
    assert fresh["bench4-4k128"]["in_outcome_set"] == [False, True, True]
    assert any(not all(row["in_outcome_set"]) for row in fresh.values())
    assert "not reproducible" in record["result"]


def test_the_two_candidate_processes_agreed_but_the_configuration_does_not():
    """Their agreement describes those two runs, not a reproducible configuration."""
    record = load(RECORD)
    for prompt in record["prompts"]:
        a, b = (m["output_ids"] for m in prompt["candidate_matches"])
        assert a == b
    fresh = {row["name"]: row for row in record["fresh_runs"]}
    # A fresh control of the same staged snapshot disagrees on prompt 3; bench4 disagrees on prompt 1.
    assert fresh["control-4k128"]["matching_outcome"][2] is None
    assert fresh["control-4k128"]["differs_from_archived_at"][2] == 127
    assert fresh["bench4-4k128"]["matching_outcome"][0] is None
    assert fresh["bench4-4k128"]["differs_from_archived_at"][0] == 2


def test_candidate_arms_are_the_archived_4300_tok_s_payloads():
    record = load(RECORD)
    manifest = load(BUNDLE / "manifest.json")
    for match_arm in CANDIDATES:
        payload = BUNDLE / f"benches/4k128-{match_arm}.json"
        assert hashlib.sha256(payload.read_bytes()).hexdigest() == \
            manifest["files_sha256"][f"benches/4k128-{match_arm}.json"]
        run = manifest["4k128_runs"][f"4k128-{match_arm}"]
        assert run["reader_variant"] == "stable-order-dense"
        assert run["prefill_width_mode"] == "ar-width"
        assert run["replay_positive_span_tokens"] == [2048, 64, 1984]
        assert run["trace"] is False
    for prompt in record["prompts"]:
        for match in prompt["candidate_matches"]:
            assert match["output_ids"] == rows(BUNDLE / f"benches/4k128-{match['arm']}.json")[prompt["index"] - 1]["output_ids"]


def test_prompt_two_choice_is_the_minority_original_outcome():
    """The arm's 84 differing positions are the span where the original's own runs split."""
    record = load(RECORD)
    prompt = next(p for p in record["prompts"] if p["index"] == 2)
    chosen = {m["identical_to_original_outcome"] for m in prompt["candidate_matches"]}
    assert chosen == {2}
    outcome = prompt["original_outcomes"][1]
    assert outcome["differs_from_archived_at"] == 84
    assert outcome["first_difference_from_archived_1based"] == 5
    # The archived outcome still has the larger share of original runs; the arm chose the other.
    assert len(prompt["original_outcomes"][0]["seen_in"]) > len(outcome["seen_in"])


def test_the_384_id_gate_is_not_relaxed_by_this_record():
    record = load(RECORD)
    audit = load(FORK / "audit.json")
    assert "cannot be passed" in audit["gates"]["acceptance_consequence"]
    assert "does not restate or relax the gate" in audit["gates"]["acceptance_consequence"]
    # The record states a weaker criterion; it must not claim the stronger one passed.
    text = json.dumps(record)
    assert "gate" not in text.lower()
    report = (ROOT.parent / "docs/performance/qwen4_tp2_prefill_1to1.md").read_text()
    assert "The 384-ID gate stays unpassed and unrelaxed" in report
    assert "no row is added to any timing table" in report
    # The report must also carry the withdrawal and the measured replacement, not just the policy.
    assert "That claim is **withdrawn**" in report
    assert "4,126.17" in report and "4,315.99" in report
    assert "not reproducible" in report.lower()


def test_record_carries_no_host_path_or_state_tensor():
    text = RECORD.read_text()
    for token in ("/mnt/", "/home/", "pzMKCyvk", "oqWdEwFs", "H4Rk78LS"):
        assert token not in text
    assert not [p for p in FORK.rglob("*") if p.is_file() and p.suffix in {".pt", ".pth", ".ckpt"}]


@pytest.mark.parametrize("index", [1, 2, 3])
def test_candidate_matches_are_indexed_one_based_and_complete(index):
    record = load(RECORD)
    prompt = next(p for p in record["prompts"] if p["index"] == index)
    assert len(prompt["candidate_matches"]) == 2
    for match in prompt["candidate_matches"]:
        assert 1 <= match["identical_to_original_outcome"] <= len(prompt["original_outcomes"])


def test_fresh_runs_are_recomputed_from_their_payloads():
    record = load(RECORD)
    for row in record["fresh_runs"]:
        data = load(FORK / row["file"])
        assert len(data) == 3
        for i, prompt in enumerate(record["prompts"]):
            ids = data[i]["output_ids"]
            known = [outcome["output_ids"] for outcome in prompt["original_outcomes"]]
            hit = next((k + 1 for k, candidate in enumerate(known) if candidate == ids), None)
            differing = [k + 1 for k, (a, b) in enumerate(
                zip(ids, prompt["archived_output_ids"])) if a != b]
            assert row["in_outcome_set"][i] is (hit is not None)
            assert row["matching_outcome"][i] == hit
            assert row["differs_from_archived_at"][i] == len(differing)
            assert row["first_difference_1based"][i] == (differing[0] if differing else None)
