#!/usr/bin/env python3
r"""Measure Qwen4 TP2 serving on a dedicated, already-running SM75 server.

Run from the repository root, after any other qualifiers have finished:
    PYTHONPATH=. python tests/bench_qwen4_tp2_serving.py --url http://127.0.0.1:8000 \
        --tokenizer "$TOKENIZER" --context 8K --max-new-tokens 64 --repeats 3 \
        --label sm75-reference --output /tmp/qwen4-reference.json

Use the actual Qwen4-35B-A3B checkpoint, local tokenizer, TP2 token iteration,
resident NVFP4 experts and no prefix cache. Do not share the server or the GPUs
with another workload. The client verifies engine counters, not hardware or
checkpoint provenance; record the serving build/configuration under --label.

The default workload is 8,128 prompt + 64 generated tokens per request. A solo
warmup is excluded from target evaluation. Every measured solo trial must exceed
1,000 prefill tok/s and reach at least 100 decode tok/s. --four-lane also times
four requests together, first collecting an isolated greedy reference for each.
--baseline checks full output parity with a prior report of the same workload;
a valid reference need not have met the speed targets. Exact length, retrieval
and one visible SSE ID per sampled token are required (no hidden-ID parity claim).

Active engine prefill time is not HTTP TTFT. Engine decode is measured from the
first sample to the last, excluding the first sample from the numerator. In
packed mode this includes other requests' interleaved prefill when present.
Client gaps include transport/buffering. The archive workload is deterministic,
not a representative throughput claim for other prompts or context sizes.
Exit 1 for an invalid measurement or a target miss; the JSON distinguishes them.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import http.client
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from threading import Barrier
from urllib.parse import urlsplit
import uuid

from scripts import check_qwen4_four_lanes as check


SCHEMA = "qwen4-tp2-serving-bench-v1"
SOLO_DECODE_MIN = 100.0
SOLO_PREFILL_GT = 1000.0
HTTP_ERRORS = (OSError, ValueError, http.client.HTTPException)


def _idle(metrics: dict[str, int]) -> bool:
    keys = ("requests_active", "qwen4_live_lanes", "qwen4_reserved_positions")
    return not any(metrics[key] for key in keys) and not any(
        metrics.get(f"qwen4_rank_{rank}_{name}", 0) for rank in check.RANKS for name in check.QSA_LIVE
    )


def _resident_without_staging(before: dict, after: dict, deltas: dict) -> bool:
    for snapshot in (before, after):
        total = sum(snapshot[k] for k in check.EXPERT_BYTES)
        if snapshot.get(check.EXPERT_BYTES_TOTAL, total) != total:
            return False
    return all(before[k] == after[k] > 0 for k in check.EXPERT_RESIDENT) and all(
        deltas[k] == 0 for k in (*check.EXPERT_BYTES, *check.EXPERT_CALLS)
    )


def _solo_proof(before: dict, after: dict, args, length: int, errors: list[str]) -> dict[str, int]:
    deltas = {k: after[k] - before[k] for k in sorted(before.keys() & after.keys()) if k.endswith("_total")}
    if any(v < 0 for v in deltas.values()):
        errors.append("engine counters reset during the trial")
    if deltas["requests_total"] != 1:
        errors.append("exclusive single-lane trial did not account for exactly one HTTP request")
    if deltas["qwen4_prefill_tokens_total"] != length:
        errors.append("engine prefill counter does not match the submitted prompt")
    expected = [args.max_new_tokens - 1, 0, 0, 0]
    if [deltas[k] for k in check.WIDTH_COUNTERS.values()] != expected:
        errors.append("decode widths do not prove an exclusive width-one trial")
    return deltas


def _lane_timings(result: dict, info: dict, codes: set[str], args) -> None:
    errors = check._validate_lane(result, info, codes, args.context, args.max_new_tokens)
    if result["context_status"] != "exact" or result.get("finish_reason") != "length":
        errors.append("exact prompt + output usage with a length finish is required")
    if result["token_id_event_count"] != args.max_new_tokens:
        errors.append("cannot verify full greedy IDs: expected one visible SSE ID per sampled token")
    timings = result.get("timings", {})
    prefill = timings.get("prefill_seconds")
    decode = timings.get("decode_seconds")
    if type(decode) not in (int, float) or not 0 < decode < math.inf:
        errors.append("missing positive engine first-to-last sample time (decode_seconds)")
    prompt_rate = decode_rate = None
    if not errors:
        prompt_rate = result["usage"]["prompt_tokens"] / prefill
        decode_rate = (result["usage"]["completion_tokens"] - 1) / decode
        if not math.isfinite(prompt_rate) or not math.isfinite(decode_rate):
            errors.append("invalid engine throughput")
            prompt_rate = decode_rate = None
    sent, ended, first, last = (result.pop(k, None) for k in ("sent_at", "ended_at", "first_at", "last_at"))
    result.update({
        "errors": errors,
        "engine_prefill_tokens_per_second": prompt_rate,
        "engine_decode_tokens_per_second": decode_rate,
        "client_ttft_seconds": first - sent if first is not None else None,
        "client_output_window_seconds": last - first if first is not None else None,
        "client_wall_seconds": ended - sent if sent is not None else None,
    })


def _trial(args, base, prompts, infos, codes, run_id, mode, lanes) -> dict:
    errors: list[str] = []
    trial = {"mode": mode, "request_count": len(lanes), "errors": errors, "ok": False, "lanes": [],
             "zero_expert_staging": None, "packed_width_four_steps": None, "engine_metrics": {}}
    snapshots = trial["engine_metrics"]
    try:
        before = snapshots["before"] = check._metrics(base, args.timeout, args.metric_prefix)
        if not _idle(before):
            raise ValueError("dedicated server is not idle; no benchmark requests submitted")
        if before["qwen4_exp_world"] != 2 or before["qwen4_exp_context_positions"] < args.context:
            raise ValueError("benchmark requires a TP2 iteration server with sufficient context")
        if not all(before[k] > 0 for k in check.EXPERT_RESIDENT):
            raise ValueError("benchmark requires resident packed experts on both ranks")
    except HTTP_ERRORS as exc:
        errors.append(f"before trial: {exc}")
        return trial

    barrier = Barrier(len(lanes))

    def request(lane: int) -> dict:
        rid = f"qwen4-bench-{run_id}-{mode}-{lane}"
        body = json.dumps({"model": args.model, "request_id": rid, "prompt": prompts[lane],
                           "max_tokens": args.max_new_tokens, "temperature": 0, "stream": True},
                          separators=(",", ":")).encode("ascii")
        return check._stream_lane(base, barrier, body, rid, args.model, args.timeout, capture_token_ids=True)

    if len(lanes) == 1:
        results = [request(lanes[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            results = list(pool.map(request, lanes))
    trial["lanes"] = results
    starts = [r["sent_at"] for r in results if "sent_at" in r]
    wall = max(r["ended_at"] for r in results) - min(starts) if starts else None
    trial["client_batch_wall_seconds"] = wall
    for result, lane in zip(results, lanes, strict=True):
        _lane_timings(result, infos[lane], codes, args)
        errors.extend(f"lane {lane}: {error}" for error in result["errors"])
    try:
        after = snapshots["after"] = check._settled_metrics(base, args.timeout, args.metric_prefix)
        length = args.context - args.max_new_tokens
        if len(lanes) == 1:
            deltas = _solo_proof(before, after, args, length, errors)
        else:
            deltas = check._decode_proof(results, before, after, args, length, errors)
        snapshots["deltas"] = deltas
        trial["packed_width_four_steps"] = deltas[check.WIDTH_COUNTERS[4]]
        if not _idle(after):
            errors.append("dedicated server still has live requests or caches after the trial")
        if any(before[k] != after[k] for k in ("qwen4_exp_world", "qwen4_exp_context_positions")):
            errors.append("TP2 server configuration changed during the trial")
        trial["zero_expert_staging"] = _resident_without_staging(before, after, deltas)
        if not trial["zero_expert_staging"]:
            errors.append("resident expert bank changed or expert staging was not zero on both ranks")
    except HTTP_ERRORS as exc:
        errors.append(f"after trial: {exc}")
    if not errors:
        trial["aggregate_output_tokens_per_batch_wall_second"] = len(lanes) * args.max_new_tokens / wall
    trial["ok"] = not errors
    return trial


def _signature(lane: dict) -> dict:
    return {k: lane[k] for k in ("lane", "usage", "finish_reason", "sse_token_ids", "text")}


def _targets(trials: list[dict], repeats: int, prefill_gt: float | None, decode_min: float | None) -> dict:
    result = {"prefill_target_gt_tokens_per_second": prefill_gt,
              "decode_target_min_tokens_per_second": decode_min,
              "worst_engine_prefill_tokens_per_second": None, "worst_engine_decode_tokens_per_second": None,
              "prefill_met": None, "decode_met": None}
    if len(trials) == repeats and all(t["ok"] for t in trials):
        lanes = [r for t in trials for r in t["lanes"]]
        prefill = min(r["engine_prefill_tokens_per_second"] for r in lanes)
        decode = min(r["engine_decode_tokens_per_second"] for r in lanes)
        result.update(worst_engine_prefill_tokens_per_second=prefill, worst_engine_decode_tokens_per_second=decode,
                      prefill_met=prefill > prefill_gt if prefill_gt is not None else None,
                      decode_met=decode >= decode_min if decode_min is not None else None)
    return result


def _baseline(path: Path | None, report: dict) -> dict | None:
    if path is None:
        return None
    raw = path.read_bytes()
    source = json.loads(raw)
    if (not isinstance(source, dict) or source.get("schema") != SCHEMA
            or source.get("measurement_ok") is not True or source.get("errors") != []
            or not isinstance(source.get("greedy_reference"), list)):
        raise ValueError("baseline must be a valid measurement report from this benchmark (it may miss targets)")
    for field in ("model_label", "tokenizer_sha256", "workload", "warmup_runs"):
        if source.get(field) != report[field]:
            raise ValueError(f"baseline {field} differs; compare the same model, tokenizer, workload and warmup")
    return {"path": str(path), "sha256": sha256(raw).hexdigest(), "label": source.get("label"),
            "exact_parity": None, "greedy_reference": source["greedy_reference"],
            "single_lane_targets": source.get("single_lane_targets"),
            "four_lane_per_lane_targets": source.get("four_lane_per_lane_targets")}


def run(args, encode: check.Encoder, tokenizer_sha256: str) -> dict:
    base = urlsplit(args.url)
    if (base.scheme != "http" or base.hostname not in {"127.0.0.1", "::1", "localhost"}
            or base.path not in {"", "/"} or base.query or base.fragment or base.username is not None):
        raise ValueError("use an HTTP loopback origin (or an existing SSH forward), without a path or credentials")
    lanes = tuple(range(check.LANES if args.four_lane else 1))
    length = args.context - args.max_new_tokens
    prompts, infos = [], []
    for lane in lanes:
        ids, facts = check.build_prompt(encode, lane, length, args.seed)
        if len(ids) != length:
            raise ValueError("constructed prompt length differs from the requested benchmark length")
        prompts.append(ids)
        infos.append({"lane": lane, "prompt_tokens_sent": length, "facts": facts,
                      "prompt_ids_sha256_uint32le": check._id_hash(ids)})
    codes = {f["code"] for info in infos for f in info["facts"]}
    prefix = max((check._prefix_length(a, b) for a, b in combinations(prompts, 2)), default=None)
    if len(codes) != len(lanes) * len(check.LABELS) or (prefix is not None and prefix >= 16):
        raise ValueError("benchmark prompts share retrieval codes or a complete prefix block; choose another seed")
    errors: list[str] = []
    trials: list[dict] = []
    report = {"schema": SCHEMA, "label": args.label, "url": args.url, "model_label": args.model,
              "tokenizer_sha256": tokenizer_sha256, "started_utc": datetime.now(timezone.utc).isoformat(),
              "metric_prefix": args.metric_prefix, "trials": trials, "errors": errors,
              "workload": {"profile": "qwen4-four-lanes-v1 archive retrieval", "temperature": 0,
                           "per_lane_context_tokens": args.context, "per_lane_prompt_tokens": length,
                           "per_lane_max_new_tokens": args.max_new_tokens, "four_lane": args.four_lane,
                           "seed": args.seed, "prompts": infos, "maximum_pairwise_shared_prefix_tokens": prefix},
              "warmup_runs": args.warmups, "measured_repeats_per_mode": args.repeats,
              "per_request_timeout_seconds": args.timeout}
    baseline = report["baseline"] = _baseline(args.baseline, report)
    baseline_reference = baseline.pop("greedy_reference") if baseline is not None else None

    # Keep four-lane warmup/reference work out of the single-lane speed samples.
    plan = ([("solo_warmup", (0,))] * args.warmups + [("single_lane", (0,))] * args.repeats
            + [("isolated_reference", (lane,)) for lane in lanes[1:]]
            + ([("four_lane", lanes)] * args.repeats if args.four_lane else []))
    reference: dict[int, dict] = {}
    tag = uuid.uuid4().hex
    for number, (mode, batch) in enumerate(plan, start=1):
        trial = _trial(args, base, prompts, infos, codes, f"{tag}-{number}", mode, batch)
        trials.append(trial)
        if trial["ok"]:
            for lane in trial["lanes"]:
                sign = _signature(lane)
                if reference.setdefault(lane["lane"], sign) != sign:
                    trial["errors"].append(f"lane {lane['lane']}: full greedy IDs, usage, finish reason or text differ from isolated reference")
            trial["ok"] = not trial["errors"]
        if not trial["ok"]:
            errors.extend(f"{mode} trial {number}: {error}" for error in trial["errors"])
            break
    report["greedy_reference"] = list(reference.values())
    if baseline is not None and not errors:
        parity = baseline_reference == report["greedy_reference"]
        baseline["exact_parity"] = parity
        if not parity:
            errors.append("full greedy IDs, usage, finish reason or text differ from the saved baseline")
    report["measurement_ok"] = not errors
    report["single_lane_targets"] = _targets([t for t in trials if t["mode"] == "single_lane"], args.repeats,
                                             SOLO_PREFILL_GT, SOLO_DECODE_MIN)
    report["four_lane_per_lane_targets"] = (_targets([t for t in trials if t["mode"] == "four_lane"], args.repeats,
                                                    args.four_prefill_gt, args.four_decode_min)
                                            if args.four_lane else None)
    missed = [f"{mode} {metric} target not met" for mode in ("single_lane_targets", "four_lane_per_lane_targets")
              for metric in ("prefill", "decode") if (report[mode] or {}).get(f"{metric}_met") is False]
    report["target_misses"] = missed
    report["ok"] = not errors and not missed
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokenizer", type=Path, required=True, help="local Qwen4 tokenizer.json or directory")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="expected served model label")
    parser.add_argument("--context", type=check.context_size, default=8192, help="per-request prompt + output budget")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0, help="deterministic archive seed")
    parser.add_argument("--timeout", type=float, default=600, help="hard POST deadline per request, in seconds")
    parser.add_argument("--warmups", type=int, default=1, help="solo warmup runs (excluded from speed targets)")
    parser.add_argument("--repeats", type=int, default=1, help="measured trials per mode; every trial must meet targets")
    parser.add_argument("--four-lane", action="store_true", help="also measure four-way packed serving and check parity")
    parser.add_argument("--four-prefill-gt", type=float, help="optional strict per-lane prefill tok/s target in packed mode")
    parser.add_argument("--four-decode-min", type=float, help="optional inclusive per-lane decode tok/s target in packed mode")
    parser.add_argument("--metric-prefix", default="relicllm")
    parser.add_argument("--label", default="", help="operator-supplied server build/flags and GPU label")
    parser.add_argument("--baseline", type=Path, help="prior report of the same workload for exact output parity")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    args = parser.parse_args(argv)
    minimum = check.LANES + 1 if args.four_lane else 2
    if not minimum <= args.max_new_tokens <= args.context - 1024:
        parser.error(f"need at least {minimum} output tokens and at least 1024 prompt tokens")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.repeats < 1 or args.warmups < 0:
        parser.error("need a positive timeout and repeat count and a nonnegative warmup count")
    for limit in (args.four_prefill_gt, args.four_decode_min):
        if limit is not None and (not args.four_lane or not math.isfinite(limit) or limit <= 0):
            parser.error("packed targets must be positive and finite and require --four-lane")
    # The shared four-lane proof uses these knobs; scoring work is not a speed gate.
    args.prefill_chunk_tokens = None
    args.min_width4_steps = 1
    try:
        with args.output.open("x", encoding="utf-8") as out:
            try:
                encode, digest = check.load_encoder(args.tokenizer)
                report = run(args, encode, digest)
            except HTTP_ERRORS + (RuntimeError,) as exc:
                report = {"schema": SCHEMA, "ok": False, "measurement_ok": False,
                          "errors": [f"{type(exc).__name__}: {exc}"]}
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    except OSError as exc:
        parser.exit(2, f"cannot write report: {exc}\n")
    status = "PASS" if report["ok"] else "INVALID" if report["errors"] else "TARGET MISS"
    for mode in ("single_lane_targets", "four_lane_per_lane_targets"):
        target = report.get(mode) or {}
        if (prefill := target.get("worst_engine_prefill_tokens_per_second")) is not None:
            print(f"{mode}: engine prefill {prefill:.2f}, decode "
                  f"{target['worst_engine_decode_tokens_per_second']:.2f} tok/s per lane (worst trial)")
    print(f"{status}: {args.output}", file=sys.stderr)
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
