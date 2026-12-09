#!/usr/bin/env python3
"""Read-only, PLE-specific comparison of three completed Nsight SQLite exports.

Usage: python3 -B compare_ple.py DATA_DIR > comparison.json
DATA_DIR contains ours-integrated-ar, ours-ple-ar and ref-ar, each with
trace.sqlite and traced.json. No model imports, tool invocations or reruns.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3


ARMS = ("ours-integrated-ar", "ours-ple-ar", "ref-ar")
WIDTHS = (2048, 64, 1984)
PAST = (0, 2048, 2112)
HASH = "_ple_ngram_ids_kernel"
LOOKUP = "_lookup_ple_embedding_from_pinned_kernel"
GATE = "_ple_gate_kernel"
CONV = "_ple_conv_kernel"
WRITE = "_ple_conv_writeback_kernel"
PLE_SYMBOLS = (HASH, LOOKUP, GATE, CONV, WRITE)
QSA_SYMBOLS = ("_qsa_mqa_paged_prefill_kernel", "persistent_topk_kernel", "_qsa_sparse_paged_gqa_splitk_kernel")
BYTE_REDUCE = re.compile(r"^ncclDevKernel_AllReduce(?:_Sum)?_u8_RING(?:_LL)?$")
STEP_LABEL = re.compile(r"^q4:step:(\d+)(?::past=(\d+))?$")
COPY_KINDS = {1: "H2D", 2: "D2H", 8: "D2D"}
MEM_KINDS = {0: "pageable", 1: "pinned", 2: "device"}

# Nsight serialized globalTid = [VM/host prefix][24-bit PID][24-bit TID].
# Attribute device work to the *CPU launch time*, never its GPU start time.
APIS = """
SELECT r.rowid, r.start, r.end, r.globalTid, r.correlationId, s.value
FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
WHERE r.globalTid >> 24 = ? ORDER BY r.start, r.rowid
"""
NVTX = """
SELECT n.rowid, n.start, n.end, n.globalTid, COALESCE(NULLIF(n.text,''), s.value)
FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
WHERE n.eventType = 59 AND n.end > n.start AND n.globalTid >> 24 = ?
ORDER BY n.start, n.rowid
"""
KERNELS = """
SELECT k.rowid, k.start, k.end, k.streamId, k.correlationId, s.value,
       k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
WHERE k.globalPid = ? AND k.deviceId = ? AND k.contextId = ?
ORDER BY k.start, k.rowid
"""
MEMCPY = """
SELECT rowid, start, end, streamId, correlationId, bytes, copyKind, srcKind, dstKind, copyCount
FROM CUPTI_ACTIVITY_KIND_MEMCPY
WHERE globalPid = ? AND deviceId = ? AND contextId = ? ORDER BY start, rowid
"""
MEMSET = """
SELECT rowid, start, end, streamId, correlationId
FROM CUPTI_ACTIVITY_KIND_MEMSET
WHERE globalPid = ? AND deviceId = ? AND contextId = ? ORDER BY start, rowid
"""


@dataclass(frozen=True)
class Range:
    row: int
    start: int
    end: int
    tid: int
    name: str

    def contains(self, event):
        return event is not None and self.tid == event.tid and self.start <= event.start < self.end

    def contains_range(self, other):
        return self.contains(other) and other.end <= self.end

    @property
    def duration(self):
        return self.end - self.start


@dataclass(frozen=True)
class Event:
    row: int
    start: int
    end: int
    stream: int
    api: Range | None
    data: tuple

    @property
    def duration(self):
        return self.end - self.start

    @property
    def symbol(self):
        return self.data[0]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def one(values, label):
    values = list(values)
    require(len(values) == 1, f"expected one {label}, found {len(values)}")
    return values[0]


def gpu_events(db, query, identity, apis):
    return [Event(row, start, end, stream, apis.get(corr), data)
            for row, start, end, stream, corr, *data in db.execute(query, identity)]


def filter_scope(events, scope):
    return [event for event in events if scope.contains(event.api)]


def timed_api(api, step):
    return {"api_row": api.row, "api": api.name, "at_ns": api.start - step.start, "ns": api.duration}


def timed_gpu(event, step):
    return {"row": event.row, "at_ns": event.start - step.start, "ns": event.duration, "stream": event.stream,
            "launch": timed_api(event.api, step)}


def copy_kind(event):
    _, kind, src, dst, _ = event.data
    return f"{COPY_KINDS.get(kind, kind)}:{MEM_KINDS.get(src, src)}->{MEM_KINDS.get(dst, dst)}"


def copy_summary(events):
    result = defaultdict(lambda: [0, 0, 0])
    for event in events:
        nbytes, _, _, _, count = event.data
        require(count == 1, "unexpected aggregated memcpy row; update byte accounting")
        tally = result[copy_kind(event)]
        tally[0] += 1
        tally[1] += nbytes
        tally[2] += event.duration
    return {kind: dict(zip(("records", "bytes", "ns"), values)) for kind, values in sorted(result.items())}


def copy_record(event, step, role):
    nbytes, kind, src, dst, _ = event.data
    return dict(timed_gpu(event, step), role=role, bytes=nbytes, kind=copy_kind(event),
                copyKind=kind, srcKind=src, dstKind=dst)


def kernel_summary(events):
    return {"records": len(events), "ns": sum(event.duration for event in events)}


def by_stream(events):
    return dict(sorted(Counter(event.stream for event in events).items()))


def overlap_with_union(event, other):
    intervals = sorted((max(event.start, e.start), min(event.end, e.end)) for e in other
                       if e.start < event.end and e.end > event.start)
    ns, stop = 0, event.start
    for a, b in intervals:
        ns += max(0, b - max(a, stop))
        stop = max(stop, b)
    return ns


def physical_ranks(db):
    active = list(db.execute("SELECT DISTINCT globalPid, deviceId, contextId FROM CUPTI_ACTIVITY_KIND_KERNEL"))
    require(len(active) == 2, "expected exactly two kernel-emitting CUDA contexts")
    seen = {}
    for global_pid, device, context in active:
        pid = (global_pid >> 24) & ((1 << 24) - 1)
        context_row = one(db.execute("""
          SELECT nullStreamId FROM TARGET_INFO_CUDA_CONTEXT_INFO
          WHERE processId = ? AND deviceId = ? AND contextId = ?
        """, (pid, device, context)), "matching CUPTI CUDA context row")
        require(context_row[0] is not None, "missing main CUDA context metadata")
        # CUPTI activity's deviceId is this process's logical CUDA ordinal;
        # TARGET_INFO_GPU ids can be host-physical or container-remapped.
        gpu, uuid, bus, major, minor = one(db.execute("""
          SELECT DISTINCT g.id, g.uuid, g.busLocation, g.computeMajor, g.computeMinor
          FROM TARGET_INFO_CUDA_DEVICE d JOIN TARGET_INFO_GPU g ON g.id = d.gpuId
          WHERE d.pid = ? AND d.cudaId = ?
        """, (pid, device)), "per-process CUDA ordinal to physical GPU mapping")
        require(uuid is not None and bus and (major, minor) == (7, 5), "missing SM75 physical identity")
        require(device not in seen, "two compute contexts claim one logical rank device")
        # Launch and TP configuration bind CUDA ordinal = TP rank for these runs.
        # Keep identities in memory only. Never emit OS PIDs, UUIDs or bus addresses.
        seen[device] = ((uuid, bus), gpu, (global_pid, device, context))
    require(set(seen) == {0, 1} and seen[0][0] != seen[1][0], "not a unique SM75 TP2 pair")
    return seen


def span_report(arm, step, width, past, ranges, apis, kernels, copies, sets, main):
    named = [r for r in ranges if r.name.startswith("q4:")]
    model = one((r for r in named if r.name == f"q4:model:{width}"), "matching model scope")
    first_layer = one((r for r in named if r.name == "q4:layer:0"), "layer 0 scope")
    ple = one((r for r in named if r.name == ("q4:ple:forward" if arm == "ref-ar" else "q4:ple")), "PLE forward scope")
    sk, sm, ss = [filter_scope(events, step) for events in (kernels, copies, sets)]
    pk, pm, ps = [filter_scope(events, ple) for events in (sk, sm, ss)]
    gpu_api = min((e.api for e in pk + pm + ps), key=lambda api: api.start)
    kernel_api = min((e.api for e in pk), key=lambda api: api.start)
    first_api = next(api for api in apis.values() if ple.contains(api))
    require(not ps, "unexpected PLE memset")
    expected_bytes = width * 16 * 128  # E4M3FN source: 16 heads, one byte x 128/head.
    report = {"rows": width, "past": past, "step_nvtx_row": step.row, "step_label": step.name,
              "forward_scope": {"nvtx_row": ple.row, "name": ple.name, "at_ns": ple.start - step.start,
                                "duration_ns": ple.duration, "first_cuda_api_from_entry_ns": first_api.start - ple.start,
                                "first_cuda_api": timed_api(first_api, step),
                                "first_gpu_activity_api_from_entry_ns": gpu_api.start - ple.start,
                                "first_gpu_activity_api": timed_api(gpu_api, step),
                                "first_kernel_api_from_entry_ns": kernel_api.start - ple.start,
                                "first_kernel_api": timed_api(kernel_api, step),
                                "kernels": kernel_summary(pk), "copies": copy_summary(pm)},
              "qsa_index_and_attention_launches": {s: sum(k.symbol == s for k in sk) for s in QSA_SYMBOLS},
              "qsa_scope_memcpy": copy_summary([e for e in sm if any(
                    r.name == "q4:attention_qsa" and r.contains(e.api) for r in named)]),
              "whole_step_explicit_h2d": copy_summary([e for e in sm if e.data[1] == 1])}
    if arm != "ref-ar":
        # This is the separate, common token-embedding input, not PLE n-gram IDs.
        input_copy = one((e for e in sm if e.data[:4] == [width * 8, 1, 0, 2]
                          and model.contains(e.api) and e.api.start < first_layer.start), "pageable token-embedding IDs H2D")
        report["separate_token_embedding_ids_h2d"] = copy_record(input_copy, step, "token_embedding_ids")
    if arm == "ours-integrated-ar":
        emb = one(pm, "old PLE embedding H2D")
        require(emb.data[:4] == [expected_bytes, 1, 1, 2] and emb.api == gpu_api,
                "old PLE copy is not the expected first pinned-to-device embedding transfer")
        require(not any(k.symbol in PLE_SYMBOLS or BYTE_REDUCE.fullmatch(k.symbol) for k in sk), "old trace unexpectedly uses new PLE kernels")
        report["ple_memcpy"] = [copy_record(emb, step, "host_gathered_fp8_embeddings")]
        return report

    # Exact kernel identifiers plus CPU launch attribution. New .start() has
    # no dedicated PLE NVTX: it is *not* the q4:ple forward/finish scope.
    by_symbol = {s: one((k for k in sk if k.symbol == s), s) for s in PLE_SYMBOLS}
    hashed, lookup = by_symbol[HASH], by_symbol[LOOKUP]
    require(hashed.stream == main and lookup.stream != main and hashed.end <= lookup.start,
            "unexpected PLE hash/lookup stream ordering")
    byte = one((k for k in pk if BYTE_REDUCE.fullmatch(k.symbol)), "PLE NCCL byte all-reduce")
    nccl = one((r for r in ranges if r.name == "ncclAllReduce" and r.contains(byte.api)
                and ple.contains_range(r)), "nested NCCL call")
    require(byte.stream == main and lookup.end <= byte.start and gpu_api == byte.api, "unexpected PLE byte reduction launch/order")
    report["nccl_all_reduce"] = {"nvtx_row": nccl.row, "host_api_scope_ns": nccl.duration,
                                 "inferred_elements": expected_bytes, "inferred_payload_bytes": expected_bytes}
    for symbol, grid in ((HASH, [(width + 7) // 8, 1, 1]), (LOOKUP, [width * 16, 1, 1]),
                         (GATE, [width, 4, 1]), (CONV, [width, 16, 1]), (WRITE, [1, 16, 1])):
        k = by_symbol[symbol]
        require(k.data[1:4] == grid and k.data[4:7] == [128, 1, 1], "unexpected PLE kernel launch shape")
        if symbol not in (HASH, LOOKUP):
            require(ple.contains(k.api) and k.stream == main, "PLE compute kernel outside main forward")
    require(not ple.contains(hashed.api) and not ple.contains(lookup.api), "PLE prefetch is not outside forward")
    gemm = one((k for k in pk if k.symbol.startswith("turing_fp16_")), "combined PLE projection GEMM")
    emitted = [*by_symbol.values(), byte, gemm]
    report["named_kernels"] = {k.symbol: dict(timed_gpu(k, step), grid=k.data[1:4], block=k.data[4:7],
                                in_forward=ple.contains(k.api)) for k in emitted}
    report["lookup_overlap_ns"] = {"with_main_stream_kernels": overlap_with_union(lookup, (k for k in kernels if k.stream == main)),
                                   "with_layer0_main_kernels": overlap_with_union(lookup, (k for k in sk if k.stream == main and first_layer.contains(k.api)))}
    report["lookup_end_to_reduce_start_ns"] = byte.start - lookup.end
    if arm == "ours-ple-ar":
        require(not pm and model.contains(hashed.api) and model.contains(lookup.api)
                and lookup.api.start < first_layer.start, "new PLE transfer/scope changed")
        token_copy = one((e for e in sm if e.data[:4] == [(width + 2) * 8, 1, 1, 2] and e.stream == main
                          and e.end <= hashed.start and model.contains(e.api) and e.api.start < hashed.api.start),
                         "new pinned token-history H2D before hash")
        report["prefetch"] = {"nvtx_row": None,
                              "upload_launch_to_lookup_launch_end_ns": lookup.api.end - token_copy.api.start,
                              "same_model_before_layer0": True}
        report["ple_memcpy"] = [copy_record(token_copy, step, "input_int64_tokens_and_two_predecessors")]
    else:
        copy = one(pm, "reference final PLE D2D copy")
        require(copy.data[:4] == [expected_bytes, 8, 2, 2] and byte.end <= copy.start,
                "reference PLE final output-copy evidence changed")
        pre = one((r for r in named if r.name == "q4:ple:prefetch" and r.contains(hashed.api) and r.contains(lookup.api)),
                  "reference active PLE prefetch scope")
        require(not filter_scope(sm, pre), "reference prefetch scope contains memcpy")
        report["prefetch"] = {"nvtx_row": pre.row, "at_ns": pre.start - step.start, "duration_ns": pre.duration,
                              "same_label_ranges_in_step": sum(r.name == pre.name for r in named)}
        report["ple_memcpy"] = [copy_record(copy, step, "finalize_prefetch_output_copy")]
    return report


def audit_rank(db, arm, rank, mapped_gpu, gpu_identity):
    global_pid, _, _ = gpu_identity
    apis = {}
    for row, start, end, tid, corr, name in db.execute(APIS, (global_pid >> 24,)):
        if corr and corr != (1 << 32) - 1:
            require(corr not in apis, "ambiguous process-local CUDA API correlation")
            apis[corr] = Range(row, start, end, tid, name)
    ranges = [Range(*row) for row in db.execute(NVTX, (global_pid >> 24,))]
    steps = [(r, m) for r in ranges if (m := STEP_LABEL.fullmatch(r.name)) and int(m[1]) > 0]
    require(tuple(int(m[1]) for _, m in steps) == WIDTHS, "AR width sequence changed on a rank")
    for (_, m), past in zip(steps, PAST, strict=True):
        require(m[2] == (str(past) if arm != "ref-ar" else None), "AR past position label changed")
    kernels, copies, sets = [gpu_events(db, query, gpu_identity, apis) for query in (KERNELS, MEMCPY, MEMSET)]
    main = max(by_stream(kernels).items(), key=lambda pair: pair[1])[0]
    spans = [span_report(arm, step, width, past, [r for r in ranges if step.contains_range(r)],
                         apis, kernels, copies, sets, main) for (step, _), width, past in zip(steps, WIDTHS, PAST, strict=True)]
    # Annotated measurements are totals of per-span intervals, not an overlap-free critical path.
    scope_keys = ("duration_ns", "first_cuda_api_from_entry_ns", "first_gpu_activity_api_from_entry_ns", "first_kernel_api_from_entry_ns")
    sums = {key: sum(s["forward_scope"][key] for s in spans) for key in scope_keys}
    sums["kernels"] = {key: sum(s["forward_scope"]["kernels"][key] for s in spans) for key in ("records", "ns")}
    sum_named = defaultdict(lambda: {"records": 0, "ns": 0, "streams": []})
    sum_ple_copy = defaultdict(lambda: {"records": 0, "bytes": 0, "ns": 0})
    for s in spans:
        for sym, k in s.get("named_kernels", {}).items():
            row = sum_named[sym]
            row["records"] += 1
            row["ns"] += k["ns"]
            if k["stream"] not in row["streams"]:
                row["streams"].append(k["stream"])
        for copy in s["ple_memcpy"]:
            row = sum_ple_copy[copy["kind"]]
            row["records"] += 1
            row["bytes"] += copy["bytes"]
            row["ns"] += copy["ns"]
    lookups = [s["named_kernels"][LOOKUP]["stream"] for s in spans if "named_kernels" in s]
    require(not lookups or len(set(lookups)) == 1, "inconsistent PLE lookup stream")
    ple_kernels = []
    for step, _ in steps:
        ple = one((r for r in ranges if r.name in ("q4:ple", "q4:ple:forward") and step.contains_range(r)), "timed PLE forward")
        ple_kernels += filter_scope(kernels, ple)
    return {"rank": rank, "cuda_ordinal": rank, "trace_gpu_metadata_id": mapped_gpu,
            "main_kernel_stream": main, "ple_lookup_stream": lookups[0] if lookups else None,
            "all_trace_kernel_stream_counts": by_stream(kernels),
            "all_trace_explicit_memcpy": copy_summary(copies),
            "forward_total_ns_and_counts": sums, "forward_kernel_symbols": dict(sorted(Counter(k.symbol for k in ple_kernels).items())),
            "named_kernel_total_ns_and_counts": dict(sum_named), "named_ple_memcpy_total": dict(sum_ple_copy), "spans": spans}


def run(data_dir):
    inputs, reports, identities, requests = {}, {}, {}, {}
    for arm in ARMS:
        root = (data_dir / arm).resolve()
        trace = root / "trace.sqlite"
        with trace.open("rb") as f:
            inputs[arm] = {"sqlite_bytes": trace.stat().st_size, "sqlite_sha256": hashlib.file_digest(f, "sha256").hexdigest()}
        prompt = one(json.loads((root / "traced.json").read_text()), "traced request")
        requests[arm] = {k: prompt[k] for k in ("prompt_tokens", "cached_tokens", "decode_tokens", "prompt_sha256")}
        require(prompt["prompt_tokens"] == 4096 and prompt["cached_tokens"] == prompt["decode_tokens"] == 0,
                "not the fresh prefill-only prompt")
        with closing(sqlite3.connect(trace.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            ranks = physical_ranks(db)
            identities[arm] = tuple(ranks[rank][0] for rank in (0, 1))
            reports[arm] = [audit_rank(db, arm, rank, *ranks[rank][1:]) for rank in (0, 1)]
    shared = requests[ARMS[0]]
    require(all(v == shared for v in requests.values()), "request fingerprints do not match")
    require(all(v == identities[ARMS[0]] for v in identities.values()), "pairing is not the same physical GPU by TP rank")
    return {"method": {
                "units": "nanoseconds and bytes; at_ns offsets use that rank's CPU step start, not UTC",
                "rank_mapping": "CUPTI context process+logical device -> TARGET_INFO_CUDA_DEVICE(pid,cudaId) -> TARGET_INFO_GPU; launches bind CUDA ordinal to TP rank; UUID and PCI bus agree across arms at each rank (redacted)",
                "launch_attribution": "Same serialized process key (globalPid>>24 and runtime globalTid>>24) plus correlationId; CPU API entry on that NVTX thread must be in [start,end). GPU execution can run outside the host range.",
                "named_prefetch_attribution": "Match exact hash and pinned-read symbols per step. Relic .start is before the first layer scope; its H2D role is supported by byte count, kind, launch order and source, not by a dedicated NVTX label. upload_launch_to_lookup_launch_end_ns is only an observed bracket, not total .start CPU time.",
                "bytes": "CUPTI explicit memcpy payload only. UVA PCIe loads and NCCL interconnect bytes are not measured. Byte all-reduce payload is inferred from [T,16,128] and one-byte element size, not extracted from NCCL metadata.",
                "source": {"old": "HostNGramTable.__call__/_to_device: CPU hash/gather, nonblocking raw embedding-byte H2D", "new": "PinnedPLEPrefill.start/finish: pinned int64 tokens plus two predecessors, CUDA hash/UVA; .view(torch.int8) before SUM; FP16 dequant", "ref": "Qwen4ExpPLEPinnedHostEmbedding._reduce_etp_embeddings/_finalize_prefetch: .view(torch.int8) before SUM; output.copy_ after reduce"},
                "limitations": ["NVTX host scopes and kernel-duration sums are not additive latency; same GPU/rank and prompt does not make a one-variable experiment.",
                                "Old host entry-to-first-work includes CPU hash, gather, staging and other unprofiled host time; it does not isolate any of those components.",
                                "Trace exposes NCCL u8 kernel labels and a nested ncclAllReduce; signed int8 is established by the tensor view in source, not trace payload fields.",
                                "Reference parent-step H2Ds are not individually attributable to PLE. Neither kernels nor memcopies measure total UVA or NCCL traffic.",
                                "New arm also enables compute PLE and reference QSA dispatch (including first 2048-row index score/top-k launches missing in old); the reference uses different collectives and server orchestration. No isolated speed claim."]},
            "same_rank_pair": True, "request": shared, "widths": WIDTHS, "after_past": PAST,
            "inputs": inputs, "arms": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="parent of the three arm directories")
    args = parser.parse_args()
    print(json.dumps(run(args.data_dir), separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
