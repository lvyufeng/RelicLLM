#!/usr/bin/env python3
"""Summarize a single Nsight Systems 2025.3 CUDA/NVTX SQLite export.

GPU wall/active/idle describe observed kernel, memcpy and memset intervals on
one device, not hardware utilization. Per-category and per-phase durations
sum event durations, so concurrently running events can overlap in those sums.

Schema reference: https://archive.docs.nvidia.com/nsight-systems/2025.3/UserGuide/index.html#sqlite-schema-reference
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path
import re
import sqlite3
import sys


PHASES = (
    "step", "model", "layer", "attention_gdn", "attention_qsa", "hc", "ple",
    "shared_expert", "router", "moe", "reduce", "head", "other", "unattributed",
)
MEMCPY_KINDS = {
    0: "unknown", 1: "H2D", 2: "D2H", 3: "H2D", 4: "D2H",
    5: "D2D", 6: "D2D", 7: "D2D", 8: "D2D", 9: "H2H", 10: "P2P",
}
MEMCPY_NAMES = {
    "H2D": ("h2d", "htod", "htoa", "hosttodevice", "hosttoarray"),
    "D2H": ("d2h", "dtoh", "atoh", "devicetohost", "arraytohost"),
    "D2D": ("d2d", "dtod", "dtoa", "atod", "atoa", "devicetodevice",
            "devicetoarray", "arraytodevice", "arraytoarray"),
    "P2P": ("p2p", "ptop", "peertopeer"),
    "H2H": ("h2h", "htoh", "hosttohost"),
    "unknown": ("unknown",),
}
ACTIVITY_TABLES = {
    "kernel": "CUPTI_ACTIVITY_KIND_KERNEL",
    "memcpy": "CUPTI_ACTIVITY_KIND_MEMCPY",
    "memset": "CUPTI_ACTIVITY_KIND_MEMSET",
}
API_TABLE = "CUPTI_ACTIVITY_KIND_RUNTIME"  # Holds both runtime and driver API rows.
NVTX_TABLE = "NVTX_EVENTS"
GRAPH_TABLE = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
TID_BITS = 24
TID_MASK = (1 << TID_BITS) - 1
U32_MAX = (1 << 32) - 1


def process_key(global_id: int | None) -> int | None:
    # Keep the entire serialized process prefix, not just the 24-bit OS PID.
    # globalTid = [prefix][PID][TID]; globalPid leaves the TID bits clear.
    if global_id in (None, 0, -1):
        return None
    return global_id >> TID_BITS or None


def known_correlation(corr: int | None) -> bool:
    return corr is not None and 0 < corr < U32_MAX


class Schema:
    def __init__(self, conn: sqlite3.Connection):
        self.tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )}
        self.conn = conn
        self.columns: dict[str, set[str]] = {}

    def has(self, table: str, *columns: str) -> bool:
        if table not in self.tables:
            return False
        if table not in self.columns:
            self.columns[table] = {row[1].lower() for row in self.conn.execute(
                f'PRAGMA table_info("{table}")'
            )}
        return all(col.lower() in self.columns[table] for col in columns)

    def rows(self, table: str, required: tuple[str, ...], optional: tuple[str, ...] = (),
             *, where: str = "1", order_by: str = ""):
        missing = [col for col in required if not self.has(table, col)]
        if missing:
            raise ValueError(f"Unsupported SQLite schema: {table} lacks {', '.join(missing)}")
        columns = [f'"{col}"' for col in required] + [
            f'"{col}"' if self.has(table, col) else "NULL" for col in optional
        ]
        return self.conn.execute(f'SELECT {", ".join(columns)} FROM "{table}" '
                                 f'WHERE {where} {order_by}')


def nonempty_text(value) -> str | None:
    return value if isinstance(value, str) and value else None


def resolve_text(value, strings: dict[int, str]) -> str | None:
    # A normal export uses IDs for kernel symbols/registered NVTX strings.
    return nonempty_text(value) or nonempty_text(strings.get(value))


def copy_directions(schema: Schema) -> dict[int, str]:
    directions = MEMCPY_KINDS.copy()
    table = "ENUM_CUDA_MEMCPY_OPER"
    if schema.has(table, "id"):
        for kind, name, label in schema.rows(table, ("id",), ("name", "label")):
            labels = [re.sub(r"[^a-z0-9]", "", s.lower()) for s in (name, label) if s]
            for direction, suffixes in MEMCPY_NAMES.items():
                if any(s.endswith(suffixes) for s in labels):
                    directions[kind] = direction
                    break
    return directions


# Heap order is shortest range, latest opening time, then name for an exact tie.
@dataclass(order=True, frozen=True, slots=True)
class PhaseRange:
    duration: int
    neg_start: int
    name: str
    end: int = field(compare=False)
    phase: str = field(compare=False)


def nvtx_ranges(schema: Schema, strings: dict[int, str]):
    ranges: dict[int, list[PhaseRange]] = defaultdict(list)
    counts = Counter()
    unknown = Counter()
    ignored = Counter()
    if schema.has(NVTX_TABLE):
        rows = schema.rows(NVTX_TABLE, ("start", "end", "eventType", "globalTid"),
                           ("text", "textId", "endGlobalTid"),
                           where='"eventType" IN (59, 60)', order_by='ORDER BY "start"')
        for start, end, _, tid, text, text_id, end_tid in rows:
            name = nonempty_text(text) or resolve_text(text_id, strings)
            if not name or not name.startswith("q4:"):
                continue
            phase = name.split(":", 2)[1]
            if not phase:
                ignored["missing_phase"] += 1
                continue
            if start is None or end is None or end <= start or not process_key(tid):
                ignored["incomplete_or_invalid"] += 1
                continue
            if end_tid not in (None, 0, tid):
                # Cross-thread start/end ranges cannot be projected to one launch TID.
                ignored["cross_thread"] += 1
                continue
            if phase not in PHASES[:-1]:
                unknown[phase] += 1
                phase = "other"
            ranges[tid].append(PhaseRange(end - start, -start, name, end, phase))
            counts[phase] += 1
    return ranges, {
        "usable_range_count": sum(counts.values()),
        "ranges_by_phase": dict(counts),
        "ignored_q4_ranges": dict(ignored),
        "unknown_phase_names": dict(unknown),
    }


class RangeSweep:
    """Find the tightest interval covering each API call, in API-start order."""

    def __init__(self, ranges: list[PhaseRange]):
        self.ranges = iter(ranges)
        self.next_range = next(self.ranges, None)
        self.active: list[PhaseRange] = []

    def phase_at(self, start: int, end: int) -> str | None:
        while self.next_range is not None and -self.next_range.neg_start <= start:
            heapq.heappush(self.active, self.next_range)
            self.next_range = next(self.ranges, None)
        too_short = []
        phase = None
        while self.active:
            best = self.active[0]
            if best.end > start and best.end >= end:
                phase = best.phase
                break
            heapq.heappop(self.active)
            # It may enclose a later API call, e.g. if API intervals overlap.
            if best.end > start:
                too_short.append(best)
        for interval in too_short:
            heapq.heappush(self.active, interval)
        return phase


@dataclass(frozen=True, slots=True)
class Launch:
    tid: int
    start: int
    end: int
    phase: str | None


def cuda_launches(schema: Schema, ranges: dict[int, list[PhaseRange]]):
    launches: dict[tuple[int, int], list[Launch]] = defaultdict(list)
    if not ranges or not schema.has(API_TABLE):
        return launches
    where = '"correlationId" > 0 AND "globalTid" IS NOT NULL'
    if schema.has(API_TABLE, "eventClass"):
        where += ' AND "eventClass" IN (0, 1, 13)'  # CUDA runtime, driver, EGL driver.
    rows = schema.rows(API_TABLE, ("globalTid", "correlationId", "start", "end"),
                       where=where, order_by='ORDER BY "globalTid", "start"')
    last_tid, sweep = None, None
    for tid, correlation, start, end in rows:
        pid = process_key(tid)
        if pid is None or not known_correlation(correlation) or start is None or end is None or end < start:
            continue
        if tid != last_tid:
            sweep = RangeSweep(ranges[tid]) if tid in ranges else None
            last_tid = tid
        phase = sweep.phase_at(start, end) if sweep else None
        launches[pid, correlation].append(Launch(tid, start, end, phase))
    return launches


def attribute(launches: dict, pid, correlation, gpu_start, have_ranges):
    if not have_ranges:
        return "unattributed", "no_q4_ranges"
    if pid is None:
        return "unattributed", "missing_gpu_process"
    if not known_correlation(correlation):
        return "unattributed", "missing_correlation_id"
    candidates = launches.get((pid, correlation), ())
    if len(candidates) > 1:
        # A synchronous API can return after the GPU operation begins. Only use
        # GPU start to disambiguate when the process-scoped correlation repeats.
        candidates = [call for call in candidates if call.start <= gpu_start]
    if not candidates:
        return "unattributed", "no_matching_cuda_api"
    if any(call.tid != candidates[0].tid for call in candidates):
        return "unattributed", "ambiguous_cuda_api_thread"
    # Runtime/driver views of a submission must not multiply the GPU activity.
    # For one thread, prefer the latest start, then the shorter API call.
    call = max(candidates, key=lambda call: (call.start, -call.end))
    return (call.phase, "attributed") if call.phase else ("unattributed", "outside_q4_on_launch_thread")


@dataclass(slots=True)
class Work:
    count: int = 0
    sum_ns: int = 0
    bytes: int = 0

    def add(self, duration: int, size: int = 0):
        self.count += 1
        self.sum_ns += duration
        self.bytes += size

    def report(self, include_bytes: bool = False):
        result = {"count": self.count, "sum_ns": self.sum_ns}
        if include_bytes:
            result["bytes"] = self.bytes
        return result


@dataclass(slots=True)
class Span:
    first: int | None = None
    last: int | None = None
    active: int = 0

    def add(self, start: int, end: int):
        # Input is ordered by start across every stream and rank of the device.
        if self.last is None:
            self.first = start
            self.active = end - start
            self.last = end
        elif end > self.last:
            self.active += end - max(start, self.last)
            self.last = end

    def report(self):
        wall = self.last - self.first if self.last is not None and self.first is not None else 0
        return {"start_ns": self.first, "end_ns": self.last, "wall_span_ns": wall,
                "union_active_ns": self.active, "idle_gap_ns": wall - self.active}


@dataclass(slots=True)
class Device:
    span: Span = field(default_factory=Span)
    processes: set[int] = field(default_factory=set)
    kinds: dict[str, Work] = field(default_factory=lambda: defaultdict(Work))
    directions: dict[str, Work] = field(default_factory=lambda: defaultdict(Work))
    phases: dict[str, dict[str, Work]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(Work)))
    kernels: dict[tuple[str, str], Work] = field(default_factory=lambda: defaultdict(Work))
    attribution: Counter = field(default_factory=Counter)

    def report(self, device_id: int, top: int):
        by_direction = {direction: self.directions[direction].report(True)
                        for direction in ("H2D", "D2H", *sorted(self.directions.keys() - {"H2D", "D2H"}))}
        by_phase = {}
        for phase in PHASES:
            breakdown = {kind: self.phases[phase][kind].report(kind != "kernel") for kind in ACTIVITY_TABLES}
            by_phase[phase] = {"count": sum(item["count"] for item in breakdown.values()),
                               "sum_ns": sum(item["sum_ns"] for item in breakdown.values()), **breakdown}
        symbols = sorted(self.kernels.items(), key=lambda kv: (-kv[1].sum_ns, -kv[1].count, kv[0]))[:top]
        return {
            "device_id": device_id,
            "processes": [{"pid": pid & TID_MASK, "global_pid": hex(pid << TID_BITS)}
                          for pid in sorted(self.processes)],
            **self.span.report(),
            "kernels": self.kinds["kernel"].report(),
            "memcpy": {**self.kinds["memcpy"].report(True), "by_direction": by_direction},
            "memset": self.kinds["memset"].report(True),
            "phases": by_phase,
            "attribution": dict(self.attribution),
            "top_kernels": [{"symbol": symbol, "symbol_source": source, **work.report()}
                            for (symbol, source), work in symbols],
        }


def activity_rows(schema: Schema, kind: str, table: str):
    optional = ("globalPid", "correlationId") + {
        "kernel": ("mangledName", "demangledName", "shortName"),
        "memcpy": ("bytes", "copyKind"), "memset": ("bytes",),
    }[kind]
    for start, end, device_id, global_pid, correlation, *extra in schema.rows(
        table, ("start", "end", "deviceId"), optional, order_by='ORDER BY "start"'
    ):
        yield (start is not None, start), end, device_id, global_pid, correlation, kind, extra


def summarize(conn: sqlite3.Connection, top: int = 12):
    schema = Schema(conn)
    strings = dict(schema.rows("StringIds", ("id", "value"))) if schema.has("StringIds") else {}
    ranges, nvtx = nvtx_ranges(schema, strings)
    launches = cuda_launches(schema, ranges)
    directions = copy_directions(schema)
    streams = [activity_rows(schema, kind, table)
               for kind, table in ACTIVITY_TABLES.items() if schema.has(table)]
    devices = defaultdict(Device)
    invalid = Counter()
    for (_, start), end, device_id, global_pid, correlation, kind, extra in heapq.merge(
        *streams, key=lambda row: row[0]
    ):
        if start is None or end is None or end < start or device_id is None or not 0 <= device_id < U32_MAX:
            invalid[kind] += 1
            continue
        gpu = devices[device_id]
        pid = process_key(global_pid)
        if pid is not None:
            gpu.processes.add(pid)
        phase, status = attribute(launches, pid, correlation, start, bool(ranges))
        gpu.attribution[status] += 1
        duration = end - start
        size = 0
        direction = None
        if kind == "kernel":
            for source, value in zip(("mangled", "demangled", "short"), extra):
                symbol = resolve_text(value, strings)
                if symbol:
                    break
            else:
                source, symbol = "missing", "<unnamed kernel>"
            gpu.kernels[symbol, source].add(duration)
        else:
            size = extra[0] or 0
            if kind == "memcpy":
                copy_kind = extra[1]
                direction = directions.get(copy_kind, f"kind:{copy_kind}" if copy_kind is not None else "unknown")
                gpu.directions[direction].add(duration, size)
        if duration > 0 and direction != "H2H":  # Only timed GPU engine intervals.
            gpu.span.add(start, end)
        gpu.kinds[kind].add(duration, size)
        gpu.phases[phase][kind].add(duration, size)

    meta = "META_DATA_EXPORT"
    version = None
    if schema.has(meta, "name", "value"):
        version_row = conn.execute(f"SELECT value FROM {meta} WHERE name = 'EXPORT_SCHEMA_VERSION'").fetchone()
        version = version_row[0] if version_row else None
    has_graph_records = schema.has(GRAPH_TABLE) and conn.execute(
        f'SELECT 1 FROM "{GRAPH_TABLE}" LIMIT 1'
    ).fetchone() is not None
    return {
        "report_version": 1,
        "export_schema_version": version,
        "nvtx": nvtx,
        "devices": [device.report(device_id, top) for device_id, device in sorted(devices.items())],
        "diagnostics": {"observed_activity_tables": [table for table in ACTIVITY_TABLES.values() if schema.has(table)],
                        "skipped_activity_rows": dict(invalid), "graph_records_excluded": has_graph_records},
    }


def print_report(report):
    def ms(ns):
        return f"{ns / 1_000_000:.6f}"

    print(f"SQLite: {report['sqlite_file']}")
    nvtx = report["nvtx"]
    print(f"Usable q4 NVTX ranges: {nvtx['usable_range_count']}")
    if not nvtx["usable_range_count"]:
        print("No usable q4 phase annotations; work is shown as unattributed.")
    if nvtx["ignored_q4_ranges"]:
        print(f"Ignored q4 ranges: {nvtx['ignored_q4_ranges']}")
    if nvtx["unknown_phase_names"]:
        print(f"Unrecognized q4 phases grouped as other: {nvtx['unknown_phase_names']}")
    diagnostics = report["diagnostics"]
    if diagnostics["graph_records_excluded"]:
        print("Warning: whole-graph trace records were excluded; untraced CUDA Graph nodes are not measured.")
    if diagnostics["skipped_activity_rows"]:
        print(f"Skipped CUDA activity rows with invalid times/device: {diagnostics['skipped_activity_rows']}")
    if not report["devices"]:
        print("No usable CUDA kernel, memcpy or memset activities found.")
        return
    print("Wall = first to last observed GPU activity; active = interval union; idle = wall minus active.")
    print("Activity and phase sums count each record once, but can overlap across streams/phases.")
    for gpu in report["devices"]:
        pids = ", ".join(str(p["pid"]) for p in gpu["processes"]) or "unknown"
        print(f"\nGPU {gpu['device_id']} (OS PIDs: {pids}): wall {ms(gpu['wall_span_ns'])} ms, "
              f"active {ms(gpu['union_active_ns'])} ms, idle gap {ms(gpu['idle_gap_ns'])} ms")
        rows = [("kernel launches", gpu["kernels"]), ("memcpy", gpu["memcpy"])]
        rows += [(f"  {name}", work) for name, work in gpu["memcpy"]["by_direction"].items()]
        rows.append(("memset", gpu["memset"]))
        print(f"  {'Activity':<20} {'Records':>10} {'Sum ms':>13} {'Bytes':>15}")
        for label, work in rows:
            print(f"  {label:<20} {work['count']:>10} {ms(work['sum_ns']):>13} {work.get('bytes', '-'):>15}")
        print(f"  {'Exclusive phase':<20} {'Records':>10} {'Sum ms':>13} {'Kernel ms':>13} {'Memcpy ms':>13} {'Memset ms':>13}")
        for label, work in gpu["phases"].items():
            if work["count"] or label == "unattributed":
                print(f"  {label:<20} {work['count']:>10} {ms(work['sum_ns']):>13} "
                      f"{ms(work['kernel']['sum_ns']):>13} {ms(work['memcpy']['sum_ns']):>13} "
                      f"{ms(work['memset']['sum_ns']):>13}")
        if gpu["attribution"]:
            print("  Launch attribution: " + ", ".join(f"{k}={v}" for k, v in sorted(gpu["attribution"].items())))
        if gpu["top_kernels"]:
            print("  Top kernel symbols by summed duration (mangled when available):")
            for row in gpu["top_kernels"]:
                print(f"    {ms(row['sum_ns']):>13} ms  {row['count']:>8}  {row['symbol']} [{row['symbol_source']}]")


def self_test():
    """Exercise a toy export without writing a DB or a report to disk."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("""
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, eventType INTEGER,
                globalTid INTEGER, endGlobalTid INTEGER, text TEXT, textId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER, end INTEGER,
                eventClass INTEGER, globalTid INTEGER, correlationId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER,
                deviceId INTEGER, globalPid INTEGER, correlationId INTEGER, mangledName INTEGER,
                demangledName INTEGER, shortName INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER, end INTEGER,
                deviceId INTEGER, globalPid INTEGER, correlationId INTEGER, bytes INTEGER, copyKind INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start INTEGER, end INTEGER,
                deviceId INTEGER, globalPid INTEGER, correlationId INTEGER, bytes INTEGER);
            INSERT INTO StringIds VALUES (1,'_Z3op0v'), (2,'q4:attention_gdn:layer0'), (3,'copy_fallback()');
        """)
        # Reuse a local TID and correlation ID on two ranks; preserve session bits.
        p0, p1 = (1 << 56) | (10 << TID_BITS), (1 << 56) | (20 << TID_BITS)
        a, b, other = p0 | 3, p1 | 3, p0 | 4
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,?,?)", [
            (0, 70, 59, a, None, "q4:step", None),
            (10, 55, 59, a, None, "q4:layer:0", None),
            (12, 20, 59, a, None, None, 2),
            (16, 18, 34, a, None, "q4:hc", None),  # Not a range, even with an end.
            (19, 33, 60, a, a, "q4:reduce", None),
            (15, 18, 60, a, other, "q4:moe", None),  # Not a same-thread range.
            (35, None, 59, a, None, "q4:head", None),
            (0, 80, 59, b, None, "q4:attention_qsa", None),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)", [
            (16, 17, 0, a, 9), (16, 17, 1, a, 9), (16, 17, 0, b, 9),
            (18, 21, 0, a, 10),  # Crosses the end of the inner GDN range.
            (24, 28, 1, a, 11), (25, 26, 0, other, 12),
            (26, 27, 0, a, 13), (27, 28, 0, other, 13),  # Ambiguous same-process TID.
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?)", [
            (100, 150, 0, p0, 9, 1, None, None), (125, 160, 0, p1, 9, 1, None, None),
            (180, 200, 0, p0, 12, 1, None, None), (190, 205, 0, p0, 13, 1, None, None),
            (110, 140, 1, p1, 9, None, 3, None), (200, 215, 1, None, 9, 1, None, None),
        ])
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?,?)", [
            (145, 170, 0, p0, 10, 1024, 1), (170, 177, 0, p0, 11, 512, 2),
        ])
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (177,180,0,?,12,256)", (p0,))
        report = summarize(conn)
        gpu0, gpu1 = report["devices"]
        assert (gpu0["wall_span_ns"], gpu0["union_active_ns"], gpu0["idle_gap_ns"]) == (105, 105, 0)
        assert (gpu1["wall_span_ns"], gpu1["union_active_ns"], gpu1["idle_gap_ns"]) == (105, 45, 60)
        assert gpu0["kernels"] == {"count": 4, "sum_ns": 120}
        assert gpu0["top_kernels"][0] == {"symbol": "_Z3op0v", "symbol_source": "mangled", "count": 4, "sum_ns": 120}
        assert gpu1["top_kernels"][0]["symbol_source"] == "demangled"
        assert gpu0["memcpy"]["by_direction"]["H2D"] == {"count": 1, "sum_ns": 25, "bytes": 1024}
        assert gpu0["memcpy"]["by_direction"]["D2H"] == {"count": 1, "sum_ns": 7, "bytes": 512}
        assert {p: v["sum_ns"] for p, v in gpu0["phases"].items() if v["count"]} == {
            "attention_gdn": 50, "attention_qsa": 35, "layer": 25, "reduce": 7, "unattributed": 38,
        }
        assert gpu0["attribution"] == {"attributed": 4, "outside_q4_on_launch_thread": 2, "ambiguous_cuda_api_thread": 1}
        assert gpu1["attribution"] == {"attributed": 1, "missing_gpu_process": 1}
        assert report["nvtx"]["ignored_q4_ranges"] == {"cross_thread": 1, "incomplete_or_invalid": 1}
        assert len(gpu0["processes"]) == 2
        assert json.loads(json.dumps(report)) == report
        conn.executescript("DROP TABLE NVTX_EVENTS; DROP TABLE CUPTI_ACTIVITY_KIND_RUNTIME;")
        gpu0_plain = summarize(conn)["devices"][0]
        assert gpu0_plain["top_kernels"] == gpu0["top_kernels"]
        assert gpu0_plain["phases"]["unattributed"]["count"] == 7
        assert gpu0_plain["attribution"] == {"no_q4_ranges": 7}
    print("Toy SQLite tests passed (two ranks, overlaps/gaps, NVTX, memcpy, and no annotations).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sqlite_file", nargs="?", type=Path, help="one completed SQLite export (read-only)")
    parser.add_argument("--top", type=int, default=12, metavar="N", help="top kernel symbols per device (default: 12)")
    parser.add_argument("--json", metavar="PATH", help="also write JSON to a new file; '-' prints only JSON to stdout")
    parser.add_argument("--self-test", action="store_true", help="run the in-memory toy SQLite tests instead")
    args = parser.parse_args(argv)
    if args.self_test:
        if args.sqlite_file is not None or args.json is not None:
            parser.error("--self-test does not take a SQLite input or JSON destination")
        self_test()
        return 0
    if args.sqlite_file is None:
        parser.error("one SQLite export is required (or use --self-test)")
    if args.top < 0:
        parser.error("--top must be nonnegative")
    try:
        path = args.sqlite_file.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Not a regular SQLite file: {path}")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            conn.execute("PRAGMA query_only = ON")
            report = {"sqlite_file": str(path), **summarize(conn, args.top)}
        if args.json == "-":
            json.dump(report, sys.stdout, indent=2)
            print()
        else:
            if args.json is not None:
                with open(args.json, "x", encoding="utf-8") as out:
                    json.dump(report, out, indent=2)
                    out.write("\n")
            print_report(report)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
