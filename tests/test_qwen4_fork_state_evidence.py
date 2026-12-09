"""Validate the fork-state crossover archive without a GPU, checkpoint or rerun.

The diagnostic is complete and its crossover is inconclusive, so these tests check what
is archived: that the plan is derived from the pinned benchmark payloads rather than typed
in, that the six records say what the audit says they say, that the stability probe's flip
rate is stated rather than smoothed over, that the probe branch takes its per-cut step,
and that no state tensor or host path slipped in.
"""

import ast
import hashlib
import json
import random
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "data/qwen4_exp/tp2-sm75-prefill-1to1"
FORK = ROOT / "data/qwen4_exp/tp2-sm75-fork-state"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(name):
    return load(FORK / "records" / name)


def test_audit_covers_every_payload_and_matches_it():
    audit = load(FORK / "audit.json")
    files = audit["files_sha256"]
    payloads = {p.relative_to(FORK).as_posix() for p in FORK.rglob("*")
                if p.is_file() and p != FORK / "audit.json"
                and "__pycache__" not in p.relative_to(FORK).parts
                and p.suffix not in {".pyc", ".pyo"}}
    assert set(files) == payloads
    for name, sha in files.items():
        assert digest(FORK / name) == sha, name
    assert audit["tool"]["locus.py"] == files["tool/locus.py"]
    assert audit["harness"]["fork.sh"] == files["harness/fork.sh"]
    assert audit["plan"]["sha256"] == files["plan.json"]
    assert audit["archived_results"]["stability"]["sha256"] == files["stability.json"]
    for name, sha in audit["archived_results"]["crossover"]["records"].items():
        assert files[f"records/{name}"] == sha
    # The acceptance block pins the outcome record separately; the two must not drift apart.
    assert audit["outcome_set_acceptance"]["sha256"] == files["original-outcome-set.json"]


def test_plan_is_derived_from_the_pinned_payloads():
    plan = load(FORK / "plan.json")
    rows = {arm: load(BUNDLE / f"benches/4k128-{arm}.json")[plan["sample"] - 1]
            for arm in plan["arms"]}
    for arm, row in rows.items():
        assert row["cached_tokens"] == 0 and row["prompt_tokens"] == 4096
        assert len(row["output_ids"]) == 128
        assert row["prompt_sha256"] == plan["prompt_sha256"]
    base, candidate = (rows[arm]["output_ids"] for arm in plan["arms"])
    fork_at = next(i for i, (a, b) in enumerate(zip(base, candidate)) if a != b)
    assert fork_at + 1 == plan["first_differing_id_1based"] == 5
    assert base[:fork_at] == candidate[:fork_at] == plan["common"]
    assert plan["expected_at_fork"] == {plan["arms"][0]: base[fork_at], plan["arms"][1]: candidate[fork_at]}
    assert plan["expected_at_fork"] == {"base": 4, "order-check-a": 15}
    # Both cuts follow from the common prefix: the prompt boundary, and the state just
    # before the deciding one-token decode.
    assert [cut["number_of_decode_inputs_already_consumed"] for cut in plan["cuts"]] == [0, fork_at - 1]
    assert [cut["cache_length"] for cut in plan["cuts"]] == [4096, 4096 + fork_at - 1]
    for cut in plan["cuts"]:
        assert cut["feed"] == plan["common"][cut["number_of_decode_inputs_already_consumed"]:]


def test_prompt_digest_is_reproducible_from_the_workload_seed():
    plan = load(FORK / "plan.json")
    seed = load(BUNDLE / "manifest.json")["workload"]["4k128"]["seed"]
    rng = random.Random(seed)
    prompts = [[rng.randrange(1000, 200000) for _ in range(4096)] for _ in range(4)]
    assert plan["prompt_sha256"] == hashlib.sha256(
        json.dumps(prompts[plan["sample"]]).encode()).hexdigest()
    assert plan["prompt_len"] == 4096 and plan["rank_world"] == 2


def test_captures_reproduce_both_arms_and_the_ranks_agree():
    plan = load(FORK / "plan.json")
    for arm in plan["arms"]:
        ranks = [record(f"s2.capture.{arm}.rank{n}.json") for n in (0, 1)]
        assert [r["mode"] for r in ranks] == ["capture", "capture"]
        assert all(r["decoder"] == arm and r["plan"] == plan for r in ranks)
        assert ranks[0]["native"] == ranks[1]["native"] == plan["common"] + [plan["expected_at_fork"][arm]]
        assert all(r["state_readback"] == "bitwise canonical" and not r["rows"] for r in ranks)
        margins = {r["observed_global_fork_scores"]["native"]["base_minus_candidate"] for r in ranks}
        assert margins == ({0.125} if arm == "base" else {-0.125})
        top = ranks[0]["observed_global_fork_scores"]["native"]["top_ids"][:2]
        assert top == ([4, 15] if arm == "base" else [15, 4])


def test_replay_failed_its_own_arm_and_no_matrix_is_reported():
    plan = load(FORK / "plan.json")
    audit = load(FORK / "audit.json")
    for n in (0, 1):
        r = record(f"s2.replay.base.rank{n}.json")
        assert r["mode"] == "replay" and r["decoder"] == "base"
        assert r["native"] == plan["common"] + [15]
        assert r["expected_native"] == plan["common"] + [plan["expected_at_fork"]["base"]] == plan["common"] + [4]
        assert r["failed_at_cut"] == plan["first_differing_id_1based"] - 1 == 4
        assert r["observed_instead_of_expected"] == 15
        assert "rows" not in r and r["state_readback"] == "not reached"
    cross = audit["archived_results"]["crossover"]
    assert cross["status"] == "inconclusive"
    assert "no matrix" in cross["reason"].lower() or "no 2x2 matrix" in cross["reason"].lower()
    # A matrix would need rows_are_state_origin_columns_decoder; nothing may claim one.
    assert "results" not in audit
    assert "rows_are_state_origin_columns_decoder" not in json.dumps(audit)


def test_stability_probe_states_the_flip_rate():
    stability = load(FORK / "stability.json")
    audit = load(FORK / "audit.json")
    base, candidate = stability["base"], stability["order-check-a"]
    assert base["fork_id_counts"] == {"4": 1, "15": 5}
    assert candidate["fork_id_counts"] == {"15": 6}
    assert len(base["runs"]) == len(candidate["runs"]) == 6
    assert all(run["rank1_agrees"] for run in base["runs"] + candidate["runs"])
    assert sorted(run["margin_base_minus_candidate"] for run in base["runs"]) == \
        [-0.375, -0.375, -0.375, -0.375, -0.375, 0.125]
    assert sorted(run["margin_base_minus_candidate"] for run in candidate["runs"]) == \
        [-2.109375, -1.3125, -1.28125, -0.4921875, -0.3515625, -0.09375]
    assert [run["fork_id"] for run in base["runs"]].count(4) == 1
    findings = " ".join(audit["findings"]).lower()
    assert "five" in findings and "six" in findings
    assert "served path" in findings and "does not reproduce" in findings


def test_fresh_process_control_states_the_measured_result():
    control = load(FORK / "original-fresh-process.json")
    audit = load(FORK / "audit.json")
    assert control["timing_valid"] is False
    cohorts = control["cohorts"]
    assert len(cohorts) == 4
    assert [(c["process"], c["cohort"]) for c in cohorts] == [("1", "1"), ("1", "2"), ("2", "1"), ("2", "2")]
    assert all(c["cached_tokens"] == [0, 0, 0] for c in cohorts)
    counts = [[p["differing_positions"] for p in c["prompts"]] for c in cohorts]
    assert counts == [[0, 84, 0], [0, 0, 0], [0, 0, 127], [0, 84, 0]]
    # Prompt 1 reproduced every time; prompt 2 twice; prompt 3 three times out of four.
    assert [row[0] for row in counts] == [0, 0, 0, 0]
    assert sum(row[1] == 0 for row in counts) == 2
    assert sum(row[2] == 0 for row in counts) == 3
    assert cohorts[2]["prompts"][2]["ids_at_first_difference"] == [220, 271]
    assert cohorts[0]["prompts"][1]["ids_at_first_difference"] == [4, 15]
    # Every served payload is archived, hashed and consistent with the control's digests.
    for cohort in cohorts:
        rows = load(FORK / "served" / cohort["file"])
        assert len(rows) == 3 and all(row["cached_tokens"] == 0 for row in rows)
        assert [row["prompt_sha256"] for row in rows] == cohort["prompt_sha256"]
        assert audit["served_path_control"]["cohorts"][cohort["file"]]["sha256"] == \
            digest(FORK / "served" / cohort["file"])
    assert "order of magnitude" in audit["served_path_control"]["ttft_note"].lower()
    assert audit["served_path_control"]["timing_valid"] is False


def test_archived_repeatability_control_was_one_server_process():
    repeats = load(BUNDLE / "controls/repeats-audit.json")
    baseline = repeats["arms"]["baseline"]
    assert len(baseline["files"]) == 3
    pairs = [cell for cells in baseline["paired"].values() for cell in cells]
    assert len(pairs) == 9 and all(cell["n_different_positions"] == 0 for cell in pairs)
    manifest = load(BUNDLE / "manifest.json")
    repeats_spec = manifest["controls"]["full_output_repeats"]
    assert repeats_spec["cohorts_per_server_process"] == 2
    assert repeats_spec["relicllm_original"]["files"] == ["controls/baseline-1.json", "controls/baseline-2.json"]
    # Two repeat cohorts of one process: the zero-difference result cannot describe fresh processes.
    audit = load(FORK / "audit.json")
    consequence = audit["gates"]["acceptance_consequence"]
    assert "two cohorts of one server process" in consequence
    assert "not reproducible across fresh processes" in consequence


def test_acceptance_gate_stays_unrelaxed():
    audit = load(FORK / "audit.json")
    gates = audit["gates"]
    assert gates["outcome"]["per_diagonal"].startswith("Failed")
    assert gates["outcome"]["conclusion"].startswith("Inconclusive")
    assert audit["timing"]["valid"] is False
    consequence = gates["acceptance_consequence"]
    assert "cannot be passed" in consequence and "does not restate or relax" in consequence
    assert not consequence.startswith("None.")
    assert "unchanged" not in consequence
    readme = " ".join((FORK / "README.md").read_text().split())
    assert "inconclusive" in readme
    assert "does **not** restate the gate" in readme and "does **not** relax" in readme
    assert "remains recorded as **not passed**" in readme
    report = (ROOT.parent / "docs/performance/qwen4_tp2_prefill_1to1.md").read_text()
    assert "cannot be passed at these positions" in report
    assert "3.696/3.723" in report


def test_probe_branch_takes_the_per_cut_step():
    """The discarded defect appended the first token at every cut; the fix must step first."""
    tree = ast.parse((FORK / "tool/locus-probe.py").read_text())
    branches = [node for node in ast.walk(tree)
                if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and any(isinstance(side, ast.Constant) and side.value == "probe" for side in
                        [node.test.left, *node.test.comparators])
                and any(isinstance(inner, ast.Continue) for inner in node.body)]
    assert len(branches) == 1
    body = branches[0].body
    steps = [node for node in ast.walk(branches[0]) if isinstance(node, ast.Call)
             and getattr(node.func, "id", None) == "step"]
    continues = [node for node in ast.walk(branches[0]) if isinstance(node, ast.Continue)]
    assert steps and continues
    assert max(step.lineno for step in steps) < min(node.lineno for node in continues)
    assert any(isinstance(node, ast.Continue) for node in body)
    source = (FORK / "tool/locus-probe.py").read_text()
    assert "never advances and every cut repeats the first" in source


def test_both_tool_versions_are_archived_and_labelled():
    audit = load(FORK / "audit.json")
    pre = (FORK / "tool/locus.py").read_text()
    probe = (FORK / "tool/locus-probe.py").read_text()
    assert "'probe'" not in pre and "Q4_CACHE_CAPACITY" not in pre
    assert "'probe'" in probe and "Q4_CACHE_CAPACITY" in probe
    versions = audit["tool_versions"]
    assert versions["tool/locus.py"]["produced"].startswith("Nothing in records/.")
    produced = versions["tool/locus-probe.py"]["produced"].lower()
    assert "archived records" in produced and "stability.json" in produced
    assert "4224" in versions["tool/locus.py"]["produced"]
    assert versions["tool/locus-probe.py"]["sha256"] == digest(FORK / "tool/locus-probe.py")
    assert audit["files_sha256"]["tool/locus-probe.py"] == versions["tool/locus-probe.py"]["sha256"]
    readme = (FORK / "README.md").read_text()
    assert "pre-probe" in readme and "locus-probe.py" in readme


def test_capacity_pin_is_recorded():
    audit = load(FORK / "audit.json")
    capacity = audit["cache_capacity"]
    assert capacity["value"] == 1048576
    assert "4224" in capacity["why_pinned"]
    assert "no state" in audit["archived_results"]["stability"]["design"].lower()


def test_no_state_tensor_or_host_path_is_archived():
    forbidden_suffix = {".pt", ".pth", ".ckpt", ".safetensors", ".sqlite", ".nsys-rep", ".npy"}
    assert not [p for p in FORK.rglob("*") if p.is_file() and p.suffix in forbidden_suffix]
    forbidden_text = ("/mnt/", "/home/", "pzMKCyvk", "oqWdEwFs", "H4Rk78LS")
    for path in FORK.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text()
        leaked = [token for token in forbidden_text if token in text]
        assert not leaked, (path.name, leaked)


def test_harnesses_take_paths_as_inputs_and_are_shell_clean():
    for name in ("fork.sh", "probe.sh"):
        script = FORK / "harness" / name
        text = script.read_text()
        assert "/mnt/" not in text and "/home/" not in text
        completed = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
    fork = (FORK / "harness/fork.sh").read_text()
    for required in ("PY", "CKPT", "BASE", "SOURCE_BASE", "CORE_BASE", "SOURCE_ORDER",
                     "CORE_ORDER", "EXT_DIR", "SNAPSHOT_ROOT"):
        assert f'"${{{required}:?' in fork, required
    probe = (FORK / "harness/probe.sh").read_text()
    for required in ("ARM", "SRC", "CORE", "OUT", "BUNDLE"):
        assert f'"${{{required}:?' in probe, required
    assert "locus.py" in probe and "probe" in probe


def test_tool_refuses_to_invent_a_state_file():
    text = (FORK / "tool/locus.py").read_text()
    assert "invalid or stale state artifact" in text
    assert "common_history_reproduced" in text
    assert "never compare predictions after an early fork" in text
    bridge = (FORK / "tool/cross_state.py").read_text()
    assert "readback disagrees with common state" in bridge
    assert "not a lossless relabeling" in bridge


@pytest.mark.parametrize("name", ["locus.py", "locus-probe.py", "cross_state.py", "test_locus.py"])
def test_tool_sources_carry_no_host_path(name):
    text = (FORK / "tool" / name).read_text()
    assert "/mnt/" not in text and "/home/" not in text