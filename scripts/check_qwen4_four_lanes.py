#!/usr/bin/env python3
r"""Validate four independent Qwen4-35B-A3B completions on an otherwise idle RelicLLM.

Use the official local tokenizer.json (including tokenizer-compat/tokenizer.json) with the
existing tokenizers package. For a remote loopback listener, forward the port yourself:
    ssh -N -L 127.0.0.1:18000:127.0.0.1:8000 2080ti
    python3 scripts/check_qwen4_four_lanes.py --url http://127.0.0.1:18000 \
        --tokenizer /path/to/Qwen4-35B-A3B --context 8K --output four-lanes.json
No code or model is downloaded.

--context is per lane and includes the output budget. A natural early stop can pass
retrieval and the packed-decode check; --require-full-context additionally requires
exact terminal input-plus-output usage. The last sampled token does not write KV.
The latest width-four tick proves simultaneous progress beyond all four prompts.
The checks trust RelicLLM's engine counters and require exclusive use of its HTTP server.
Pass --prefill-chunk-tokens matching the server to additionally reconcile every rank's
QSA write, full-history selection, and release counters against the formal TP2 geometry.
The workload tests synthetic retrieval, not model quality or representative throughput.
Client event gaps include transport, buffering, and interleaved work; they are not kernel timings.
On timeout the probe closes its POST and makes a best-effort DELETE for that request.
"""

from __future__ import annotations

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
import http.client
import itertools
import json
import math
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Callable
from urllib.parse import quote, urlsplit
import uuid


LANES = 4
CONTEXTS = {"8k": 8192, "64k": 65536, "256k": 262144, "512k": 524288, "1m": 1048576}
ARCHIVES = ("Aurora", "Basalt", "Cypress", "Delta")
LABELS = ("lantern", "compass", "harbor")
WORDS = ("alder", "birch", "cedar", "elm", "fir", "hazel", "juniper", "larch",
         "maple", "oak", "pine", "spruce", "willow", "aspen", "ash", "beech")
MAX_EVENT_BYTES = 1 << 20
WIDTH_COUNTERS = {n: f"qwen4_decode_steps_width_{n}_total" for n in range(1, LANES + 1)}
LAST_WIDTH4_POSITION = "qwen4_last_decode_min_position_width_4"
PEAK_WIDTH4_POSITION = "qwen4_peak_decode_min_position_width_4"
RANKS = (0, 1)
# Formal Qwen4-35B-A3B TP2 geometry; kept independent of the runtime under test.
QSA_LAYERS = 10
QSA_KV_ROW_BYTES = 2 * 1 * 256 * 2  # K and V, one head per rank, BF16.
QSA_GROUP_TOKENS = 4
QSA_BUDGET = 2048
QSA_SCORE_TILE_ROWS = 32
QSA_LIVE = ("host_kv_bytes", "host_kv_mapped_bytes", "index_bytes")
QSA_WORK = ("d2h_kv_bytes_total", "scored_group_pairs_total")
QSA_METRICS = {f"qwen4_rank_{rank}_{name}" for rank in RANKS for name in (*QSA_LIVE, *QSA_WORK)}
EXPERT_RESIDENT = tuple(f"qwen4_rank_{rank}_expert_resident_bytes" for rank in RANKS)
EXPERT_BYTES = tuple(f"qwen4_rank_{rank}_expert_stage_bytes_total" for rank in RANKS)
EXPERT_CALLS = tuple(f"qwen4_rank_{rank}_expert_stage_calls_total" for rank in RANKS)
EXPERT_BYTES_TOTAL = "qwen4_expert_stage_bytes_total"
HTTP_METRICS = {"requests_total", "requests_active"}
REQUIRED_METRICS = HTTP_METRICS | {
    "qwen4_exp_world", "qwen4_exp_context_positions", "qwen4_prefill_tokens_total",
    "qwen4_live_lanes", "qwen4_reserved_positions", "qwen4_peak_reserved_positions",
    "qwen4_peak_computed_positions", LAST_WIDTH4_POSITION, PEAK_WIDTH4_POSITION,
    *WIDTH_COUNTERS.values(), *EXPERT_RESIDENT, *EXPERT_BYTES, *EXPERT_CALLS,
}
# Capture sampled memory peaks and copy payloads when available. Only the QSA
# write/score/release subset becomes required with --prefill-chunk-tokens.
OPTIONAL_METRICS = {EXPERT_BYTES_TOTAL} | QSA_METRICS | {
    f"qwen4_rank_{rank}_{name}"
    for rank in RANKS
    for name in (
        "peak_host_kv_bytes", "peak_host_kv_mapped_bytes", "peak_index_bytes",
        "vmrss_bytes", "vmhwm_bytes", "vmpin_bytes", "vmsize_bytes", "vmpeak_bytes",
        "device_peak_allocated_bytes", "device_peak_reserved_bytes",
        "pinned_peak_allocated_bytes", "pinned_peak_reserved_bytes",
        "h2d_kv_bytes_total", "h2d_index_bytes_total", "d2h_index_bytes_total",
        "staged_unique_rows_total", "stage_calls_total", "prefill_prefix_calls_total",
        "prefill_prefix_h2d_bytes_total", "prefill_prefix_ooms_total", "expert_calls_total",
        "expert_grouped_calls_total",
    )
}
Encoder = Callable[[str], list[int]]


def context_size(value: str) -> int:
    if value.casefold() in CONTEXTS:
        return CONTEXTS[value.casefold()]
    try:
        size = int(value)
    except ValueError:
        size = 0
    if not 1024 <= size <= CONTEXTS["1m"]:
        raise argparse.ArgumentTypeError("use 8K/64K/256K/512K/1M or a token count from 1024 to 1048576")
    return size


def load_encoder(path: Path) -> tuple[Encoder, str]:
    if path.is_dir():
        options = (path / "tokenizer-compat" / "tokenizer.json", path / "tokenizer.json")
        path = next((candidate for candidate in options if candidate.is_file()), options[0])
    if not path.is_file():
        raise ValueError(f"no local Qwen4 tokenizer.json at {path}")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("the existing environment must provide the tokenizers package") from exc
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as exc:
        raise ValueError(f"cannot load local tokenizer {path}: {exc}") from exc
    tokenizer.no_truncation()
    tokenizer.no_padding()
    controls = {"<|im_start|>": 248045, "<|im_end|>": 248046}
    for text, token_id in controls.items():
        if tokenizer.encode(text, add_special_tokens=False).ids != [token_id]:
            raise ValueError(f"{path} does not use the official Qwen4 ID for {text}")
    for text in ("<think>", "</think>"):
        token_id = tokenizer.token_to_id(text)
        if token_id is None or tokenizer.encode(text, add_special_tokens=False).ids != [token_id]:
            raise ValueError(f"{path} does not provide a Qwen4 control token for {text}")
    return (lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
            hashlib.sha256(path.read_bytes()).hexdigest())


def _fill(ids: list[int], target: int, encode: Encoder, key: bytes, row: int) -> int:
    """Fill only distractors, never cut a fact or the question at a token boundary."""
    if target < len(ids):
        raise ValueError("output budget leaves too little room for the retrieval prompts")
    while len(ids) < target:
        lines = []
        for index in range(row, row + 128):
            picks = hashlib.sha256(key + index.to_bytes(8, "little")).digest()
            a, b, c, d = (WORDS[pick & 15] for pick in picks[:4])
            lines.append(f"The {a} crew moved a {b} crate across the {c} yard before the {d} inspection.\n")
        block = encode("".join(lines))
        if not block:
            raise ValueError("tokenizer returned no IDs for archive text")
        ids.extend(block[:target - len(ids)])
        row += len(lines)
    return row


def build_prompt(encode: Encoder, lane: int, length: int, seed: int) -> tuple[list[int], list[dict]]:
    archive = ARCHIVES[lane]
    key = f"qwen4-four-lanes-v1:{seed}:{length}:{archive}".encode("ascii")
    ids = encode(f"<|im_start|>user\n{archive} field archive. Read the records below.\n")
    question = encode(
        f"\nEnd of the {archive} archive. What were the ten-digit verification codes for "
        "lantern, compass, and harbor, in that order? Begin your answer with the three codes, "
        "separated by spaces. Then explain how you located each record, in three paragraphs, "
        "without adding any more numbers.\n<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    facts = []
    row = 0
    for label, percent in zip(LABELS, (2, 50, 98)):
        code = str(10**9 + int.from_bytes(hashlib.sha256(key + label.encode()).digest()[:8], "little") % (9 * 10**9))
        fact = encode(f"\nOfficial {archive} record: the ten-digit verification code for {label} is {code}.\n")
        at = min(length * percent // 100, length - len(question) - len(fact))
        row = _fill(ids, at, encode, key, row)
        facts.append({"label": label, "code": code, "token_offset": at})
        ids.extend(fact)
    _fill(ids, length - len(question), encode, key, row)
    ids.extend(question)
    return ids, facts


def _id_hash(ids: list[int]) -> str:
    little_endian = array("I", ids)
    if little_endian.itemsize != 4:
        raise ValueError("prompt ID auditing requires 32-bit unsigned ints")
    if sys.byteorder != "little":
        little_endian.byteswap()
    return hashlib.sha256(little_endian.tobytes()).hexdigest()


def _prefix_length(left: list[int], right: list[int]) -> int:
    return next((index for index, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def _connection(base, timeout: float):
    kind = http.client.HTTPSConnection if base.scheme == "https" else http.client.HTTPConnection
    return kind(base.hostname, base.port, timeout=timeout)


def _metrics(base, timeout: float, prefix: str, *, require_qsa: bool = False) -> dict[str, int]:
    required = REQUIRED_METRICS | QSA_METRICS if require_qsa else REQUIRED_METRICS
    wanted = required | OPTIONAL_METRICS
    with closing(_connection(base, min(timeout, 10))) as conn:
        conn.request("GET", "/metrics")
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"/metrics returned HTTP {response.status}")
            data = response.read(MAX_EVENT_BYTES + 1)
    if len(data) > MAX_EVENT_BYTES:
        raise ValueError("/metrics exceeds the 1 MiB scrape limit")
    result = {}
    for line in data.decode().splitlines():
        fields = line.split()
        if not fields or not fields[0].startswith(prefix + "_"):
            continue
        name = fields[0][len(prefix) + 1:]
        if name in wanted:
            value = float(fields[1]) if len(fields) == 2 else math.nan
            if name in result or not value.is_integer() or not 0 <= value < 2**53:
                raise ValueError(f"invalid or ambiguous metric {fields[0]!r}")
            result[name] = int(value)
    missing = required - result.keys()
    if missing:
        raise ValueError("missing qualifier metrics: " + ", ".join(sorted(missing)))
    return result


def _deadline_cancel(base, request_id: str, timeout: float = 1.5) -> bool | None:
    """Bound a best-effort DELETE separately from the completion deadline.

    True means the server accepted it, False means it had no matching active
    request, and None means the probe could not determine acceptance. The worker
    is a daemon: even a DNS stall or trickle in the DELETE response cannot hold
    up the report after the cleanup wait expires.
    """
    result: list[bool | None] = [None]
    finished = threading.Event()

    def send() -> None:
        try:
            with closing(_connection(base, timeout)) as conn:
                conn.request("DELETE", "/v1/requests/" + quote(request_id, safe=""))
                with conn.getresponse() as response:
                    result[0] = {200: True, 404: False}.get(response.status)
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            finished.set()

    threading.Thread(target=send, name="qwen4-deadline-cancel", daemon=True).start()
    return result[0] if finished.wait(timeout) else None


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("SSE contains a non-finite JSON number")
    return number


def _stream_lane(base, barrier: threading.Barrier, payload: bytes, request_id: str,
                 model: str, timeout: float, *, capture_token_ids: bool = False) -> dict:
    result: dict = {"request_id": request_id, "done": False, "text": "", "deadline_exceeded": False,
                    "deadline_cancel_accepted": None}
    if capture_token_ids:
        # Only tokens with a wire event are recorded. EOS and other tokens that do
        # not settle text can be sampled without a corresponding event.
        result["sse_token_ids"] = []
    token_at, text_at, chunks = [], [], []
    deadline = None
    expired = threading.Event()
    try:
        with ExitStack() as stack:
            conn = stack.enter_context(closing(_connection(base, min(timeout, 15))))
            conn.connect()
            sock = conn.sock
            assert sock is not None
            barrier.wait(timeout=min(timeout, 15))
            result["sent_at"] = time.perf_counter()
            deadline = result["sent_at"] + timeout

            def interrupt() -> None:
                # Socket timeouts are per blocking read, so a trickle of bytes can keep
                # readline() alive past its deadline. Wake the blocked socket as well.
                expired.set()
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            timer = threading.Timer(max(0.0, deadline - time.perf_counter()), interrupt)
            timer.daemon = True
            timer.start()
            stack.callback(timer.cancel)

            def update_timeout() -> None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError("completion deadline exceeded")
                sock.settimeout(remaining)

            update_timeout()
            conn.request("POST", "/v1/completions", body=payload, headers={"Content-Type": "application/json"})
            update_timeout()
            with conn.getresponse() as response:
                if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                    body = response.read(4096).decode("utf-8", errors="replace")
                    raise ValueError(f"expected HTTP 200 SSE, got {response.status}: {body}")
                while True:
                    update_timeout()
                    raw = response.readline(MAX_EVENT_BYTES + 1)
                    now = time.perf_counter()
                    if now > deadline:
                        raise TimeoutError("completion deadline exceeded")
                    if not raw:
                        break
                    if len(raw) > MAX_EVENT_BYTES:
                        raise ValueError("SSE line exceeds the 1 MiB limit")
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        result["done"] = True
                        break
                    event = json.loads(data, parse_float=_finite_float, parse_constant=_finite_float)
                    if not isinstance(event, dict):
                        raise ValueError("expected a JSON SSE object")
                    if "error" in event:
                        raise ValueError(f"completion error: {event['error']}")
                    if event.get("id") != request_id or event.get("model") != model:
                        raise ValueError("SSE request ID or served model label mismatch")
                    for key in ("usage", "timings"):
                        if event.get(key) is not None:
                            if not isinstance(event[key], dict) or (key in result and result[key] != event[key]):
                                raise ValueError(f"invalid or conflicting SSE {key} records")
                            result[key] = event[key]
                    choices = event.get("choices")
                    if not isinstance(choices, list) or len(choices) > 1:
                        raise ValueError("expected a single-choice completion stream")
                    if not choices:
                        continue
                    choice = choices[0]
                    if (not isinstance(choice, dict) or type(choice.get("index")) is not int
                            or choice["index"] != 0 or not isinstance(choice.get("text"), str)):
                        raise ValueError("expected choices[0].text in completion stream")
                    if choice["text"]:
                        chunks.append(choice["text"])
                        text_at.append(now)
                    token_id = choice.get("token_id", event.get("token_id"))
                    if type(token_id) is int and token_id >= 0:
                        token_at.append(now)
                        if capture_token_ids:
                            result["sse_token_ids"].append(token_id)
                    if choice.get("finish_reason") is not None:
                        result["finish_reason"] = choice["finish_reason"]
                if not result["done"]:
                    raise ValueError("completion stream closed without [DONE]")
    except Exception as exc:
        if "sent_at" not in result:
            barrier.abort()
        if expired.is_set() or (deadline is not None and time.perf_counter() >= deadline):
            result["deadline_exceeded"] = True
            result["error"] = f"TimeoutError: completion deadline exceeded ({timeout:g} seconds after POST start)"
        else:
            result["error"] = f"{type(exc).__name__}: {exc}"
    result["ended_at"] = time.perf_counter()
    if result["deadline_exceeded"]:
        result["deadline_cancel_accepted"] = _deadline_cancel(base, request_id)
    result["text"] = "".join(chunks)
    result["text_event_count"] = len(text_at)
    result["token_id_event_count"] = len(token_at)
    result["arrival_kind"] = "token_id_events" if token_at else "nonempty_text_chunks"
    arrivals = token_at or text_at
    result["first_at"] = arrivals[0] if arrivals else None
    result["last_at"] = arrivals[-1] if arrivals else None
    gaps = sorted(b - a for a, b in zip(arrivals, arrivals[1:]))
    result["client_event_gap_seconds"] = {
        f"p{p}": gaps[math.ceil(len(gaps) * p / 100) - 1] if gaps else None for p in (50, 95, 99)
    }
    return result


def _validate_lane(result: dict, info: dict, all_codes: set[str], context: int,
                   max_new: int) -> list[str]:
    result.update(info)
    result["context_status"] = "unproven"
    errors = []
    reason = result.get("finish_reason")
    if "error" in result or not result["done"] or reason not in ("length", "stop"):
        errors.append(result.get("error", "missing successful terminal event"))
    usage = result.get("usage") or {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    prompt_ok = type(prompt) is int and prompt == context - max_new
    if not prompt_ok:
        errors.append("prompt usage does not equal the submitted token ID count")
    details = usage.get("prompt_tokens_details", {})
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else None
    if type(cached) is not int or cached != 0:
        errors.append("server reported invalid or nonzero cached prompt tokens")
    if type(completion) is not int or not 2 <= completion <= max_new:
        errors.append("completion usage must include at least two tokens and stay within its budget")
    elif type(prompt) is int:
        actual = prompt + completion
        result["actual_context_tokens"] = actual
        if type(usage.get("total_tokens")) is not int or usage["total_tokens"] != actual or actual > context:
            errors.append("inconsistent total usage or over-budget context")
        elif reason == "length" and actual != context:
            errors.append("length finish did not use its complete output budget")
        if result["token_id_event_count"] > completion:
            errors.append("more SSE token ID events than reported output tokens")
        if not errors:
            result["context_status"] = "exact" if actual == context else "early_stop"
    for name in ("prefill_seconds", "ttft_seconds"):
        duration = (result.get("timings") or {}).get(name)
        if type(duration) not in (int, float) or duration <= 0:
            errors.append(f"missing positive server-side {name}")
    expected = [fact["code"] for fact in info["facts"]]
    found = re.findall(r"(?<![0-9])[0-9]{10}(?![0-9])", result["text"])
    matched = list(dict.fromkeys(code for code in found if code in expected))
    foreign = sorted(set(found) & (all_codes - set(expected)))
    result["retrieval"] = {"matched_codes": matched, "cross_lane_codes": foreign}
    if matched != expected or foreign:
        errors.append("retrieval codes missing, out of order, or from a different lane")
    if result["first_at"] is None:
        errors.append("no streamed output arrival")
    return errors


def _settled_metrics(base, timeout: float, prefix: str, *, require_qsa: bool = False) -> dict[str, int]:
    # [DONE] can reach the socket just before the handler clears requests_active.
    deadline = time.monotonic() + min(2, timeout)
    idle_keys = {"requests_active", "qwen4_live_lanes", "qwen4_reserved_positions"}
    if require_qsa:
        idle_keys.update(f"qwen4_rank_{rank}_{name}" for rank in RANKS for name in QSA_LIVE)
    readings = _metrics(base, timeout, prefix, require_qsa=require_qsa)
    while any(readings[key] for key in idle_keys):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.025, remaining))
        readings = _metrics(base, min(remaining, timeout), prefix, require_qsa=require_qsa)
    return readings


def _qsa_score_pairs(prompt_size: int, counts: list[int], chunk: int) -> int:
    """Expected per-rank work, including the scored tile suffix masked as future."""
    per_prompt = 0
    for start in range(0, prompt_size, chunk):
        stop = min(start + chunk, prompt_size)
        for tile in range(start, stop, QSA_SCORE_TILE_ROWS):
            end = min(tile + QSA_SCORE_TILE_ROWS, stop)
            if end > QSA_BUDGET:
                per_prompt += (end - tile) * (end // QSA_GROUP_TOKENS)
    # The last output is sampled but not fed back. Decode scores one query at a time.
    decode = sum(end // QSA_GROUP_TOKENS for count in counts
                 for end in range(max(prompt_size + 1, QSA_BUDGET + 1), prompt_size + count))
    return QSA_LAYERS * (LANES * per_prompt + decode)


def _qsa_proof(prompt_size: int, counts: list[int], chunk: int,
               before: dict[str, int], after: dict[str, int], deltas: dict[str, int]) -> list[str]:
    expected = (QSA_LAYERS * QSA_KV_ROW_BYTES * sum(prompt_size + count - 1 for count in counts),
                _qsa_score_pairs(prompt_size, counts, chunk))
    errors = []
    for rank in RANKS:
        prefix = f"qwen4_rank_{rank}_"
        for name in QSA_LIVE:
            if before.get(prefix + name) != 0 or after.get(prefix + name) != 0:
                errors.append(f"rank {rank} QSA allocation {name} was missing or not reclaimed")
        for name, want in zip(QSA_WORK, expected):
            got = deltas.get(prefix + name)
            if got != want:
                errors.append(f"rank {rank} QSA {name} advanced by {got}, expected {want}")
    return errors


def _decode_proof(results: list[dict], before: dict[str, int], after: dict[str, int],
                  args, prompt_size: int, errors: list[str]) -> dict[str, int]:
    counters = {"requests_total", "qwen4_prefill_tokens_total", *WIDTH_COUNTERS.values(),
                *EXPERT_BYTES, *EXPERT_CALLS}
    counters.update(key for key in OPTIONAL_METRICS if key.endswith("_total") and key in before and key in after)
    deltas = {key: after[key] - before[key] for key in sorted(counters)}
    if any(deltas[key] < 0 for key in ("requests_total", "qwen4_prefill_tokens_total", *WIDTH_COUNTERS.values(),
                                       *EXPERT_BYTES, *EXPERT_CALLS)):
        errors.append("server counters reset during the run")
    if deltas["requests_total"] != LANES:
        errors.append(f"exclusive-run HTTP request counter advanced by {deltas['requests_total']}, expected {LANES}")
    if deltas["qwen4_prefill_tokens_total"] != LANES * prompt_size:
        errors.append("engine prefill counter did not account for every submitted prompt token")
    width4 = deltas[WIDTH_COUNTERS[LANES]]
    if width4 < args.min_width4_steps:
        errors.append("engine did not record the required number of exact four-row decode ticks")
    last_position = after[LAST_WIDTH4_POSITION]
    if width4 > 0 and not (last_position == prompt_size + width4 < args.context):
        # All lanes have equal prompt lengths. The last lane to finish prefill starts its
        # first decode on the first packed tick, and remains live throughout the width-four run.
        errors.append("latest width-four tick did not show all four caches beyond their prompts within budget")
    if after[PEAK_WIDTH4_POSITION] < max(before[PEAK_WIDTH4_POSITION], last_position):
        errors.append("inconsistent engine peak width-four cache position")
    if after["qwen4_peak_reserved_positions"] < max(before["qwen4_peak_reserved_positions"], LANES * args.context):
        errors.append("engine peak reservations never covered all four context budgets or reset")
    if after["qwen4_peak_computed_positions"] < max(before["qwen4_peak_computed_positions"], LANES * last_position):
        errors.append("engine peak computed positions are inconsistent with the width-four tick")
    if after["requests_active"] or after["qwen4_live_lanes"] or after["qwen4_reserved_positions"]:
        errors.append("dedicated server was not idle after the run")
    if after["qwen4_exp_world"] != 2 or after["qwen4_exp_context_positions"] != before["qwen4_exp_context_positions"]:
        errors.append("engine no longer reports the original TP2 configuration")
    for rank, resident, stage_bytes, stage_calls in zip(RANKS, EXPERT_RESIDENT, EXPERT_BYTES, EXPERT_CALLS):
        if after[resident] != before[resident] or after[resident] <= 0:
            errors.append(f"rank {rank} did not retain its packed resident experts")
        if deltas[stage_bytes] != 0 or deltas[stage_calls] != 0:
            errors.append(f"rank {rank} expert staging counters changed during the run")
    for snapshot in (before, after):
        if EXPERT_BYTES_TOTAL in snapshot and snapshot[EXPERT_BYTES_TOTAL] != sum(snapshot[k] for k in EXPERT_BYTES):
            errors.append("aggregate expert staging bytes disagree with the rank counters")
            break
    counts = [(result.get("usage") or {}).get("completion_tokens") for result in results]
    if all(type(count) is int and 1 <= count <= args.max_new_tokens for count in counts):
        decoded = sum(n * deltas[key] for n, key in WIDTH_COUNTERS.items())
        if decoded != sum(counts) - LANES:
            errors.append("decode step widths do not reconcile with output usage minus the four prefill samples")
        if width4 > 0 and last_position > prompt_size + min(counts) - 1:
            errors.append("latest width-four cache position exceeds a lane's reported terminal progress")
        if args.prefill_chunk_tokens is not None:
            errors.extend(_qsa_proof(prompt_size, counts, args.prefill_chunk_tokens, before, after, deltas))
    return deltas


def _validate_workload(args) -> None:
    if args.prefill_chunk_tokens is not None and not 1 <= args.prefill_chunk_tokens <= 65535:
        raise ValueError("--prefill-chunk-tokens must be between 1 and 65535")
    if not 2 <= args.max_new_tokens <= args.context - 1024:
        raise ValueError("--max-new-tokens must leave at least 1024 prompt tokens and be at least 2")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.min_width4_steps < 1:
        raise ValueError("--timeout and --min-width4-steps must be positive")
    # With equal prompt lengths, the first finisher samples once in prefill and
    # takes at least three decode ticks before the last lane completes prefill.
    # This is only a necessary budget, even without EOS; admission skew can add ticks.
    minimum = LANES + args.min_width4_steps
    if args.max_new_tokens < minimum:
        raise ValueError(f"--max-new-tokens must be at least {minimum} for --min-width4-steps "
                         f"{args.min_width4_steps} with interleaved prefill/decode")


def run(args, encode: Encoder, tokenizer_sha256: str) -> dict:
    _validate_workload(args)
    base = urlsplit(args.url)
    if (base.scheme not in {"http", "https"} or not base.hostname or base.path not in {"", "/"}
            or base.query or base.fragment or base.username is not None):
        raise ValueError("--url must be the HTTP(S) server origin, without a path or credentials")
    length = args.context - args.max_new_tokens
    prompts = [build_prompt(encode, lane, length, args.seed) for lane in range(LANES)]
    max_prefix = max(_prefix_length(a[0], b[0]) for a, b in itertools.combinations(prompts, 2))
    if max_prefix >= 16:
        raise ValueError(f"prompt construction shares a complete 16-token block ({max_prefix} common IDs)")
    codes = {fact["code"] for _, facts in prompts for fact in facts}
    if len(codes) != LANES * len(LABELS):
        raise ValueError("retrieval code collision; choose another seed")
    run_id = f"qwen4-four-{uuid.uuid4().hex}"
    work, info = [], []
    for lane, (ids, facts) in enumerate(prompts):
        if len(ids) != length:
            raise ValueError("internal prompt length mismatch")
        request_id = f"{run_id}-{lane}"
        work.append((request_id, json.dumps({
            "model": args.model, "request_id": request_id, "prompt": ids, "max_tokens": args.max_new_tokens,
            "temperature": 0, "stream": True,
        }, separators=(",", ":")).encode("ascii")))
        info.append({"lane": lane, "archive": ARCHIVES[lane], "prompt_tokens_sent": length,
                     "prompt_ids_sha256_uint32le": _id_hash(ids), "facts": facts})
    del prompts

    require_qsa = args.prefill_chunk_tokens is not None
    before = _metrics(base, args.timeout, args.metric_prefix, require_qsa=require_qsa)
    if before["requests_active"] or before["qwen4_live_lanes"] or before["qwen4_reserved_positions"]:
        raise ValueError("dedicated server is not idle before the run")
    if require_qsa and any(before[f"qwen4_rank_{rank}_{name}"] for rank in RANKS for name in QSA_LIVE):
        raise ValueError("dedicated server already holds live QSA allocations")
    if before["qwen4_exp_world"] != 2 or before["qwen4_exp_context_positions"] < args.context:
        raise ValueError("qualifier requires TP2 and a server context limit at least --context")
    if any(before[key] <= 0 for key in EXPERT_RESIDENT):
        raise ValueError("qualifier requires a resident packed expert bank on each of the two ranks")
    barrier = threading.Barrier(LANES)
    with ThreadPoolExecutor(max_workers=LANES) as pool:
        jobs = [pool.submit(_stream_lane, base, barrier, body, rid, args.model, args.timeout) for rid, body in work]
        results = [job.result() for job in jobs]
    errors, boundary_errors = [], []
    for result, details in zip(results, info):
        result["errors"] = _validate_lane(result, details, codes, args.context, args.max_new_tokens)
        errors.extend(f"lane {details['lane']}: {error}" for error in result["errors"])
        if result["context_status"] != "exact":
            message = ("natural stop before the exact context budget"
                       if result["context_status"] == "early_stop" else "exact context budget not proved")
            boundary_errors.append(f"lane {details['lane']}: {message}")
    after: dict[str, int] = {}
    deltas: dict[str, int] = {}
    engine_errors: list[str] = []
    try:
        after = _settled_metrics(base, args.timeout, args.metric_prefix, require_qsa=require_qsa)
        deltas = _decode_proof(results, before, after, args, length, engine_errors)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        engine_errors.append(f"final metrics: {exc}")
    errors.extend(engine_errors)
    functional_ok = not errors
    full_context_errors = errors + boundary_errors
    full_context_proven = not full_context_errors
    if args.require_full_context:
        errors.extend(boundary_errors)

    started = min((r["sent_at"] for r in results if "sent_at" in r), default=None)
    finished = max(r["ended_at"] for r in results)
    firsts, lasts = [r["first_at"] for r in results], [r["last_at"] for r in results]
    overlap = max(0.0, min(lasts) - max(firsts)) if all(t is not None for t in firsts + lasts) else None
    output_tokens = sum(c for r in results if type(c := (r.get("usage") or {}).get("completion_tokens")) is int)
    for result in results:
        sent, end = result.pop("sent_at", None), result.pop("ended_at")
        first, last = result.pop("first_at"), result.pop("last_at")
        result["send_offset_seconds"] = sent - started if sent is not None else None
        result["client_wall_seconds"] = end - sent if sent is not None else None
        result["client_first_event_seconds"] = first - sent if first is not None else None
        result["client_output_window_seconds"] = last - first if first is not None else None
    wall = finished - started if started is not None else None
    return {
        "schema": "qwen4-four-lanes-v1", "ok": not errors, "errors": errors, "url": args.url,
        "functional_ok": functional_ok, "full_context_proven": full_context_proven,
        "full_context_errors": full_context_errors,
        "model_label": args.model, "tokenizer_sha256": tokenizer_sha256, "seed": args.seed,
        "per_lane_context_budget": args.context, "per_lane_max_new_tokens": args.max_new_tokens,
        "per_lane_completion_deadline_seconds": args.timeout,
        "prefill_chunk_tokens_for_qsa_check": args.prefill_chunk_tokens,
        "require_full_context": args.require_full_context, "max_pairwise_shared_prefix_tokens": max_prefix,
        "minimum_written_positions_at_last_width4_tick": (
            after[LAST_WIDTH4_POSITION] if deltas.get(WIDTH_COUNTERS[LANES], 0) > 0 else None
        ),
        "client_batch_wall_seconds": wall, "all_four_client_output_overlap_seconds": overlap,
        "completion_tokens": output_tokens,
        "aggregate_output_tokens_per_wall_second": output_tokens / wall if wall else None,
        "engine_metrics": {"prefix": args.metric_prefix, "before": before, "after": after, "deltas": deltas},
        "lanes": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokenizer", type=Path, required=True, help="local Qwen4 tokenizer.json or checkpoint directory")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="expected served model label")
    parser.add_argument("--context", type=context_size, default=CONTEXTS["8k"], metavar="8K|64K|256K|512K|1M")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--prefill-chunk-tokens", type=int,
                        help="server chunk size; require formal TP2 QSA write, score and release accounting")
    parser.add_argument("--timeout", type=float, default=1800, help="per-lane completion deadline in seconds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metric-prefix", default="relicllm")
    parser.add_argument("--min-width4-steps", type=int, default=1)
    parser.add_argument("--require-full-context", action="store_true",
                        help="also require exact terminal input plus output on all four lanes")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    args = parser.parse_args(argv)
    try:
        _validate_workload(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        with args.output.open("x", encoding="utf-8") as out:
            try:
                encode, digest = load_encoder(args.tokenizer)
                report = run(args, encode, digest)
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                report = {"schema": "qwen4-four-lanes-v1", "ok": False,
                          "errors": [f"{type(exc).__name__}: {exc}"]}
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    except OSError as exc:
        parser.exit(2, f"cannot write report: {exc}\n")
    print(f"{'PASS' if report['ok'] else 'FAIL'}: {args.output}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
