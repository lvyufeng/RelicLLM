"""Project a retained 4K/1 capture and client records into a small evidence JSON."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import NamedTuple

from summarize_nsys import Span, summarize


class Scope(NamedTuple):
    start: int
    end: int
    name: str


PHASES = ("attention_qsa", "attention_gdn", "hc", "moe", "router", "reduce", "ple")


def name_at(scopes, prefix):
    return next((s.name for s in scopes if s.name.startswith(prefix)), None)


def interval_union_ns(intervals):
    span = Span()
    for start, end in sorted(intervals):
        span.add(start, end)
    return span.active


def add(stats, key, elapsed, size=None):
    item = stats.setdefault(key, {"count": 0, "sum_ns": 0})
    item["count"] += 1
    item["sum_ns"] += elapsed
    if size is not None:
        item["bytes"] = item.get("bytes", 0) + size


def project(db, run_id, untraced, traced):
    report = summarize(db, top=8)
    devices = {gpu["device_id"]: gpu for gpu in report["devices"]}
    if len(devices) != 2 or any(len(gpu["processes"]) != 1 for gpu in devices.values()):
        raise ValueError("The projection expects one rank process on each of two devices")
    rank_by_pid = {int(gpu["processes"][0]["global_pid"], 16) >> 24: device for device, gpu in devices.items()}
    detail = {device: {
        "worker_steps": [], "model_spans": [], "qsa_nvtx": {}, "qsa_cuda_cpu_api": {},
        "qsa_gpu_memcpy_by_cupti_kind": {}, "qsa_d2h_by_transfer_size": {},
        "qsa_paged_gqa_kernel": {}, "gdn_recurrent_kernel": {}, "moe_kernels_by_scope": {},
        "moe_marlin_kernels": {}, "collective_kernels": {}, "phase_cpu": {},
    } for device in devices}
    nvtx = defaultdict(list)
    step_for_scope = {}
    phase_intervals = defaultdict(list)
    for tid, start, end, name in db.execute('''
        SELECT n.globalTid, n.start, n.end, coalesce(n.text, s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
        WHERE n.eventType IN (59, 60) AND n.end > n.start
          AND (n.endGlobalTid IS NULL OR n.endGlobalTid = 0 OR n.endGlobalTid = n.globalTid)
          AND coalesce(n.text, s.value) LIKE 'q4:%'
        ORDER BY n.globalTid, n.start, n.end DESC
    '''):
        device = rank_by_pid.get(tid >> 24)
        if device is None:
            continue
        scope = Scope(start, end, name)
        nvtx[tid].append(scope)
        gpu = detail[device]
        if name.startswith("q4:step:"):
            row = {"tokens": int(name.split(":")[2]), "label": name, "start_ns": start, "end_ns": end,
                   "phase_cpu": {}, "gpu_kernels": {}, "gpu_phase_kernels": {}, "kernel_symbols": {}}
            gpu["worker_steps"].append(row)
            step_for_scope[tid, scope] = row
        elif name.startswith("q4:model:"):
            gpu["model_spans"].append({"tokens": int(name.split(":")[2]), "start_ns": start, "end_ns": end})
        elif name == "q4:attention_qsa":
            add(gpu["qsa_nvtx"], "inclusive_host_ranges", end - start)
        elif name == "q4:ple":
            gpu.setdefault("ple_host_ranges", []).append({"start_ns": start, "end_ns": end})
    # Host phase ranges are inclusive and some scopes nest within their own
    # phase. Union those intervals per device/phase instead of summing them.
    step_phase_intervals = defaultdict(list)
    for tid, scopes in nvtx.items():
        device = rank_by_pid[tid >> 24]
        steps = [scope for scope in scopes if (tid, scope) in step_for_scope]
        for scope in scopes:
            phase = scope.name.split(":", 2)[1]
            if phase not in PHASES:
                continue
            phase_intervals[device, phase].append((scope.start, scope.end))
            step = next((s for s in steps if s.start <= scope.start and scope.end <= s.end), None)
            if step is not None:
                step_phase_intervals[tid, step, phase].append((scope.start, scope.end))
    for (device, phase), intervals in phase_intervals.items():
        detail[device]["phase_cpu"][phase] = {"range_count": len(intervals), "union_ns": interval_union_ns(intervals)}
    for (tid, step, phase), intervals in step_phase_intervals.items():
        step_for_scope[tid, step]["phase_cpu"][phase] = {"range_count": len(intervals),
                                                        "union_ns": interval_union_ns(intervals)}

    # CUDA correlation IDs repeat across processes. NVTX scopes use the exact
    # launch thread, with the full CPU API interval contained in the range.
    apis, next_api = {}, {}
    qsa_api_intervals = defaultdict(list)
    previous_tid = previous_key = None
    for tid, corr, start, end, api in db.execute('''
        SELECT r.globalTid, r.correlationId, r.start, r.end, s.value
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
        WHERE r.eventClass IN (0, 1, 13) AND r.correlationId > 0 AND r.globalTid IS NOT NULL
        ORDER BY r.globalTid, r.start
    '''):
        pid = tid >> 24
        if pid not in rank_by_pid:
            continue
        if tid != previous_tid:
            active, pos, ranges = [], 0, nvtx[tid]
            previous_tid, previous_key = tid, None
        while pos < len(ranges) and ranges[pos][0] <= start:
            active.append(ranges[pos])
            pos += 1
        active = [r for r in active if r[1] > start]
        labels = tuple(sorted((r for r in active if r.end >= end),
                              key=lambda r: (r.end - r.start, -r.start, r.name)))
        key = (pid, corr)
        if key in apis:
            raise ValueError(f"Unexpected duplicate CUDA API in process {pid}: {corr}")
        step = next((step_for_scope[tid, scope] for scope in labels if (tid, scope) in step_for_scope), None)
        apis[key] = (start, end, api, labels, step)
        if previous_key is not None:
            next_api[previous_key] = key
        previous_key = key
        if labels and labels[0].name == "q4:attention_qsa":
            device = rank_by_pid[pid]
            add(detail[device]["qsa_cuda_cpu_api"], api, end - start)
            qsa_api_intervals[device].append((start, end))
    for device, gpu in detail.items():
        gpu["qsa_cuda_cpu_api_union_ns"] = interval_union_ns(qsa_api_intervals[device])

    for device, pid, corr, start, end, kind, size in db.execute('''
        SELECT deviceId, globalPid >> 24, correlationId, start, end, copyKind, bytes
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
    '''):
        matched = apis.get((pid, corr))
        if matched is None:
            continue
        host_start, host_end, api, labels, _ = matched
        if not labels:
            continue
        if labels[0].name == "q4:ple" and kind == 1:
            detail[device].setdefault("ple_h2d", []).append({"api_start_ns": host_start, "api_end_ns": host_end,
                                                            "start_ns": start, "end_ns": end, "bytes": size})
        if labels[0].name != "q4:attention_qsa":
            continue
        gpu = detail[device]
        add(gpu["qsa_gpu_memcpy_by_cupti_kind"], str(kind), end - start, size)
        if kind != 2:
            continue
        size_stats = gpu["qsa_d2h_by_transfer_size"].setdefault(str(size), {})
        add(size_stats, "gpu_copy", end - start, size)
        add(size_stats, api, host_end - host_start)
        following = next_api.get((pid, corr))
        if following:
            s, e, f, next_labels, _ = apis[following]
            if f.startswith("cudaStreamSynchronize") and next_labels and next_labels[0] == labels[0]:
                add(size_stats, "following_same_thread_stream_synchronize", e - s)

    # Each matched collective key includes the q4 scope, raw short symbol and
    # the same-symbol launch ordinal within that scope. Compare grid sizes too.
    collectives = defaultdict(dict)
    ordinal = Counter()
    for device, pid, corr, start, end, name, grid_x, grid_y, grid_z in db.execute('''
        SELECT k.deviceId, k.globalPid >> 24, k.correlationId, k.start, k.end,
               s.value, k.gridX, k.gridY, k.gridZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
        ORDER BY k.start
    '''):
        gpu = detail[device]
        matched = apis.get((pid, corr))
        if name == "_qsa_sparse_paged_gqa_splitk_kernel":
            add(gpu["qsa_paged_gqa_kernel"], name, end - start)
        if matched is None:
            continue
        host_start, host_end, _, labels, step = matched
        scope = labels[0].name if labels else ""
        if step is not None:
            phase = scope.split(":", 2)[1]
            add(step["gpu_kernels"], "total", end - start)
            add(step["gpu_phase_kernels"], phase, end - start)
            if name in {"_qsa_sparse_paged_gqa_splitk_kernel", "_qsa_mqa_paged_prefill_kernel", "Marlin"}:
                add(step["kernel_symbols"], name, end - start)
        if scope == "q4:attention_gdn" and name in {"gdn_forward_kernel", "gated_delta_bf16_kernel"}:
            add(gpu["gdn_recurrent_kernel"], name, end - start)
            if step is not None:
                add(step["kernel_symbols"], name, end - start)
        if scope == "q4:moe" or scope.startswith("q4:moe:"):
            add(gpu["moe_kernels_by_scope"], scope, end - start)
            if name == "Marlin":
                add(gpu["moe_marlin_kernels"], name, end - start)
        if not (name.startswith("ncclDevKernel_AllReduce") or name == "cross_device_reduce_1stage"):
            continue
        key = (name, name_at(labels, "q4:step"), name_at(labels, "q4:layer"), name_at(labels, "q4:reduce"))
        ordinal[device, key] += 1
        collectives[key, ordinal[device, key]][device] = {
            "start_ns": start, "end_ns": end, "api_start_ns": host_start, "api_end_ns": host_end,
            "grid": [grid_x, grid_y, grid_z],
        }
        add(gpu["collective_kernels"], name, end - start)

    paired = {}
    for (key, position), by_device in collectives.items():
        name, step, layer, phase = key
        stats = paired.setdefault(name, {"matched_pairs": 0, "unmatched_pairs": 0, "overlap_ns": 0,
                                         "before_peer_gpu_start_ns_by_device": [0, 0], "largest": None})
        if set(by_device) != {0, 1}:
            stats["unmatched_pairs"] += 1
            continue
        a, b = by_device[0], by_device[1]
        if a["grid"] != b["grid"]:
            raise ValueError(f"Unexpected collective grid mismatch: {key}")
        overlap = max(0, min(a["end_ns"], b["end_ns"]) - max(a["start_ns"], b["start_ns"]))
        stats["matched_pairs"] += 1
        stats["overlap_ns"] += overlap
        for device, x, y in ((0, a, b), (1, b, a)):
            stats["before_peer_gpu_start_ns_by_device"][device] += max(0, min(x["end_ns"], y["start_ns"]) - x["start_ns"])
        duration = max(a["end_ns"] - a["start_ns"], b["end_ns"] - b["start_ns"])
        if stats["largest"] is None or duration > stats["largest"]["max_duration_ns"]:
            stats["largest"] = {"step": step, "layer": layer, "phase": phase, "ordinal": position,
                                "max_duration_ns": duration, "per_device": [a, b]}

    metadata = dict(db.execute("SELECT name, value FROM META_DATA_EXPORT"))
    for device, gpu in detail.items():
        for key in ("worker_steps", "model_spans"):
            gpu[key].sort(key=lambda row: row["start_ns"])
        gpu["positive_step_cpu_union_ns"] = interval_union_ns(
            (row["start_ns"], row["end_ns"]) for row in gpu["worker_steps"] if row["tokens"] > 0
        )
        gpu["prefill_model_cpu_union_ns"] = interval_union_ns(
            (row["start_ns"], row["end_ns"]) for row in gpu["model_spans"] if row["tokens"] > 0
        )
        devices[device]["detail"] = gpu
    return {"schema": "qwen4-tp2-sm75-prefill-trace-v1", "run_id": run_id,
            "nsight_version": metadata["EXPORT_PRODUCT_VERSION"],
            "export_utc": metadata["EXPORT_TIME_UTC"] + "Z", "untraced": untraced, "traced": traced,
            "paired_collectives": paired, **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    path = args.sqlite.resolve(strict=True)
    untraced = json.loads(path.with_name("bench.json").read_text(encoding="utf-8"))
    traced, = json.loads(path.with_name("traced.json").read_text(encoding="utf-8"))
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA temp_store = MEMORY")
        print(json.dumps(project(db, args.run_id, untraced, traced), indent=2))


if __name__ == "__main__":
    main()
