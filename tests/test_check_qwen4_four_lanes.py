"""Loopback-only tests for the four-lane HTTP qualifier; no model or tokenizer package."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, Thread
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
import unittest
from unittest.mock import patch

from scripts import check_qwen4_four_lanes as check


_CONTROLS = {"<|im_start|>": 248045, "<|im_end|>": 248046, "<think>": 248068, "</think>": 248069}
_SPLIT = re.compile("(" + "|".join(map(re.escape, _CONTROLS)) + ")")
_MODEL = "qwen4-test"


def fake_encode(text):
    ids = []
    for part in _SPLIT.split(text):
        control = _CONTROLS.get(part)
        if control is None:
            ids.extend(part.encode("ascii"))
        else:
            ids.append(control)
    return ids


@contextmanager
def mock_server(*, serial_metrics=False, truncated=False, foreign_fact=False, output=8,
                metrics_overrides=None, missing_metric=None, optional_metrics=False, qsa_metrics=False):
    both = Barrier(4)
    lock = Lock()
    seen = []
    metrics = dict.fromkeys(check.REQUIRED_METRICS, 0)
    metrics.update({"qwen4_exp_world": 2, "qwen4_exp_context_positions": 8192,
                    **dict.fromkeys(check.EXPERT_RESIDENT, 100)})
    if optional_metrics:
        metrics.update({"qwen4_rank_1_device_peak_reserved_bytes": 1_000,
                        "qwen4_rank_1_h2d_kv_bytes_total": 200,
                        check.EXPERT_BYTES_TOTAL: 0})
    if qsa_metrics:
        metrics.update(dict.fromkeys(check.QSA_METRICS, 0))

    class ServerHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/metrics"
            with lock:
                snapshot = dict(metrics)
                if seen and metrics_overrides:
                    snapshot.update(metrics_overrides)
                if missing_metric:
                    snapshot.pop(missing_metric, None)
                body = "".join(f"relicllm_{name} {value}\n" for name, value in snapshot.items()).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            assert self.path == "/v1/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids = request["prompt"]
            assert all(type(item) is int for item in ids)
            assert request["stream"] is True and request["temperature"] == 0
            assert "stream_options" not in request  # RelicLLM emits terminal usage without the option.
            request_id = request["request_id"]
            lane = int(request_id.rsplit("-", 1)[-1])
            count = len(ids) - truncated
            text = "".join(chr(token) if token < 128 else " " for token in ids)
            codes = re.findall(r"verification code for \w+ is ([0-9]{10})\.", text)
            assert len(codes) == 3
            if foreign_fact and lane == 2:
                _, source = check.build_prompt(fake_encode, 1, len(ids), seed=42)
                codes[0] = source[0]["code"]
            with lock:
                seen.append((lane, request_id, ids))
                metrics["requests_total"] += 1
                metrics["requests_active"] += 1
                metrics["qwen4_live_lanes"] += 1
                metrics["qwen4_prefill_tokens_total"] += count
                metrics["qwen4_reserved_positions"] += len(ids) + request["max_tokens"]
                if len(seen) == 4:
                    metrics["qwen4_peak_reserved_positions"] = 4 * (len(ids) + request["max_tokens"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def event(content="", **other):
                data = {"id": request_id, "model": request["model"],
                        "choices": [{"text": content, "index": 0, "finish_reason": None}]}
                if "usage" in other:
                    data["choices"][0]["finish_reason"] = (
                        "length" if output == request["max_tokens"] else "stop"
                    )
                data.update(other)
                self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
                self.wfile.flush()

            both.wait(3)
            for idx in range(output):
                event((codes[idx] + " ") if idx < 3 else "x", token_id=100 + idx)
            with lock:
                if serial_metrics:
                    metrics[check.WIDTH_COUNTERS[1]] += output - 1
                elif lane == 0:
                    # One decode between final-prefill samples, then all four
                    # lanes decode together until the first reaches its budget.
                    width4 = output - 4
                    for width in (1, 2, 3):
                        metrics[check.WIDTH_COUNTERS[width]] += 2
                    metrics[check.WIDTH_COUNTERS[4]] += width4
                    last_position = len(ids) + width4
                    metrics[check.LAST_WIDTH4_POSITION] = last_position
                    metrics[check.PEAK_WIDTH4_POSITION] = last_position
                    metrics["qwen4_peak_computed_positions"] = 4 * last_position + 6
                if optional_metrics:
                    metrics["qwen4_rank_1_h2d_kv_bytes_total"] += 10
                if qsa_metrics and lane == 0:
                    assert len(ids) == 8184 and output == 8
                    for rank in (0, 1):
                        metrics[f"qwen4_rank_{rank}_d2h_kv_bytes_total"] += 335_503_360
                        metrics[f"qwen4_rank_{rank}_scored_group_pairs_total"] += 315_471_600
                metrics["requests_active"] -= 1
                metrics["qwen4_live_lanes"] -= 1
                metrics["qwen4_reserved_positions"] -= len(ids) + request["max_tokens"]
            event(usage={"prompt_tokens": count, "completion_tokens": output,
                         "total_tokens": count + output},
                  timings={"prefill_seconds": 0.01, "ttft_seconds": 0.2, "tpot_seconds": 0.001})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    with ThreadingHTTPServer(("127.0.0.1", 0), ServerHandler) as server:
        serving = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        serving.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", seen
        finally:
            server.shutdown()
            serving.join(timeout=3)


def args(url, *, require_full=False, qsa=False):
    return SimpleNamespace(url=url, context=8192, max_new_tokens=8, seed=42, model=_MODEL,
                           timeout=5, metric_prefix="relicllm", min_width4_steps=1,
                           require_full_context=require_full, prefill_chunk_tokens=1024 if qsa else None)


class FourLaneProbeTests(unittest.TestCase):
    def test_prompts_are_deterministic_at_all_presets(self):
        for name, context in check.CONTEXTS.items():
            self.assertEqual(check.context_size(name.upper()), context)
            length = context - 128
            ids, facts = check.build_prompt(fake_encode, 2, length, seed=17)
            self.assertEqual(len(ids), length)
            for fact, pct in zip(facts, (2, 50, 98)):
                at = fact["token_offset"]
                if pct == 98:
                    self.assertGreaterEqual(at, length * 95 // 100)
                    self.assertLessEqual(at, length * pct // 100)
                else:
                    self.assertEqual(at, length * pct // 100)
                self.assertIn(fact["code"].encode(), bytes(ids[at:at + 100]))
            self.assertEqual(ids[-2:], [_CONTROLS["<think>"], _CONTROLS["</think>"]])
        first = check.build_prompt(fake_encode, 2, 8064, seed=17)
        self.assertEqual(first, check.build_prompt(fake_encode, 2, 8064, seed=17))
        other = check.build_prompt(fake_encode, 3, 8064, seed=17)
        self.assertLess(check._prefix_length(first[0], other[0]), 16)
        self.assertNotEqual(check._id_hash(first[0]), check._id_hash(other[0]))

    def test_concurrent_sse_and_json(self):
        with mock_server(optional_metrics=True) as (url, seen), TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            with patch.object(check, "load_encoder", return_value=(fake_encode, "test-digest")):
                status = check.main(["--tokenizer", "unused", "--output", str(out), "--url", url,
                                     "--model", _MODEL, "--seed", "42", "--max-new-tokens", "8",
                                     "--timeout", "5", "--require-full-context"])
            report = json.loads(out.read_text())
        self.assertEqual(status, 0, report["errors"])
        self.assertTrue(report["ok"])
        self.assertTrue(report["functional_ok"])
        self.assertTrue(report["full_context_proven"])
        self.assertEqual(sorted(lane for lane, _, _ in seen), [0, 1, 2, 3])
        self.assertEqual(len({rid for _, rid, _ in seen}), 4)
        engine = report["engine_metrics"]
        self.assertEqual(engine["deltas"][check.WIDTH_COUNTERS[4]], 4)
        self.assertEqual(engine["deltas"]["qwen4_rank_1_h2d_kv_bytes_total"], 40)
        self.assertEqual(engine["after"]["qwen4_rank_1_device_peak_reserved_bytes"], 1_000)
        self.assertEqual(engine["deltas"][check.EXPERT_BYTES[1]], 0)
        self.assertEqual(report["minimum_written_positions_at_last_width4_tick"], 8188)
        self.assertEqual(report["per_lane_completion_deadline_seconds"], 5)
        self.assertEqual(report["completion_tokens"], 32)
        self.assertGreater(report["aggregate_output_tokens_per_wall_second"], 0)
        for result in report["lanes"]:
            self.assertFalse(result["deadline_exceeded"])
            self.assertIsNone(result["deadline_cancel_accepted"])
            self.assertEqual(result["actual_context_tokens"], 8192)
            self.assertEqual(result["token_id_event_count"], 8)
            self.assertEqual(result["timings"]["prefill_seconds"], 0.01)
            self.assertTrue(result["retrieval"]["matched_codes"])
            self.assertIsNotNone(result["client_event_gap_seconds"]["p95"])

    def test_open_connections_and_correct_outputs_cannot_fake_a_width_four_step(self):
        with mock_server(serial_metrics=True) as (url, _):
            report = check.run(args(url), fake_encode, "test-digest")
        self.assertFalse(report["ok"])
        self.assertFalse(report["functional_ok"])
        self.assertFalse(report["full_context_proven"])
        self.assertIsNone(report["minimum_written_positions_at_last_width4_tick"])
        self.assertTrue(any("four-row decode" in error for error in report["errors"]))
        self.assertTrue(all(not lane["errors"] for lane in report["lanes"]))

    def test_rejects_truncated_usage_and_cross_lane_content(self):
        with mock_server(truncated=True, foreign_fact=True) as (url, _):
            report = check.run(args(url), fake_encode, "test-digest")
        self.assertFalse(report["ok"])
        self.assertTrue(any("prefill counter" in error for error in report["errors"]))
        self.assertTrue(all(any("prompt usage" in error for error in lane["errors"]) for lane in report["lanes"]))
        self.assertTrue(report["lanes"][2]["retrieval"]["cross_lane_codes"])

    def test_exact_usage_does_not_qualify_incorrect_retrieval(self):
        with mock_server(foreign_fact=True) as (url, _):
            report = check.run(args(url, require_full=True), fake_encode, "test-digest")
        self.assertTrue(all(lane["context_status"] == "exact" for lane in report["lanes"]))
        self.assertFalse(report["ok"])
        self.assertFalse(report["functional_ok"])
        self.assertFalse(report["full_context_proven"])
        self.assertTrue(any("retrieval" in error for error in report["full_context_errors"]))

    def test_eos_is_not_reported_as_hitting_the_context_boundary(self):
        # A larger reservation and early EOS are compatible unless full actual use is required.
        with mock_server(output=6) as (url, _):
            report = check.run(args(url), fake_encode, "test-digest")
        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(report["functional_ok"])
        self.assertFalse(report["full_context_proven"])
        self.assertEqual(report["lanes"][0]["actual_context_tokens"], 8190)
        self.assertTrue(all(lane["context_status"] == "early_stop" for lane in report["lanes"]))
        with mock_server(output=6) as (url, _):
            strict = check.run(args(url, require_full=True), fake_encode, "test-digest")
        self.assertFalse(strict["ok"])
        self.assertTrue(strict["functional_ok"])
        self.assertFalse(strict["full_context_proven"])
        self.assertTrue(all(not lane["errors"] for lane in strict["lanes"]))
        self.assertEqual(len(strict["full_context_errors"]), 4)
        self.assertTrue(all("natural stop" in error for error in strict["full_context_errors"]))

    def test_workload_rejects_impossible_width_four_budgets_before_io(self):
        for budget, width4, minimum in [(4, 1, 5), (8, 5, 9)]:
            with self.subTest(budget=budget, width4=width4):
                workload = args("unused")
                workload.max_new_tokens = budget
                workload.min_width4_steps = width4
                with self.assertRaisesRegex(ValueError, f"--max-new-tokens must be at least {minimum}"):
                    check.run(workload, fake_encode, "test-digest")
                workload.max_new_tokens = minimum
                check._validate_workload(workload)

    def test_width_four_position_must_correspond_to_fresh_progress(self):
        with mock_server(metrics_overrides={check.LAST_WIDTH4_POSITION: 8192 - 8}) as (url, _):
            report = check.run(args(url), fake_encode, "test-digest")
        self.assertFalse(report["ok"])
        self.assertTrue(any("did not show all four caches" in error for error in report["errors"]))

    def test_no_expert_staging_on_either_rank_is_required(self):
        for counter in (*check.EXPERT_BYTES, *check.EXPERT_CALLS):
            with self.subTest(counter=counter), mock_server(metrics_overrides={counter: 1}) as (url, _):
                report = check.run(args(url), fake_encode, "test-digest")
                self.assertFalse(report["ok"])
                self.assertTrue(any("expert staging counters changed" in error for error in report["errors"]))
        for name in (check.EXPERT_BYTES[1], "requests_total", "requests_active"):
            with self.subTest(missing=name), mock_server(missing_metric=name) as (url, seen):
                with self.assertRaisesRegex(ValueError, name):
                    check.run(args(url), fake_encode, "test-digest")
                self.assertFalse(seen)

    def test_formal_qsa_counters_prove_full_writes_scans_and_release(self):
        with mock_server(qsa_metrics=True) as (url, _):
            report = check.run(args(url, require_full=True, qsa=True), fake_encode, "test-digest")
        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(report["full_context_proven"])
        self.assertEqual(report["prefill_chunk_tokens_for_qsa_check"], 1024)
        self.assertEqual(check._qsa_score_pairs(1_048_512, [64] * 4, 1024), 5_497_694_115_200)
        # When prefill ends at the budget, only later decode rows do index work.
        self.assertEqual(check._qsa_score_pairs(2048, [2, 3, 4, 5], 513), 51_210)

    def test_formal_qsa_gate_rejects_a_short_write_scan_or_live_cache(self):
        for field, value in (("d2h_kv_bytes_total", 335_493_120),
                             ("scored_group_pairs_total", 315_471_599), ("index_bytes", 256)):
            with self.subTest(field=field), mock_server(
                qsa_metrics=True, metrics_overrides={f"qwen4_rank_1_{field}": value},
            ) as (url, _), patch.object(check, "_settled_metrics", side_effect=check._metrics):
                report = check.run(args(url, qsa=True), fake_encode, "test-digest")
            self.assertFalse(report["ok"])
            self.assertFalse(report["full_context_proven"])
            self.assertTrue(any(f"rank 1 QSA" in error and field in error for error in report["errors"]))
        missing = "qwen4_rank_0_host_kv_mapped_bytes"
        with mock_server(qsa_metrics=True, missing_metric=missing) as (url, seen):
            with self.assertRaisesRegex(ValueError, missing):
                check.run(args(url, qsa=True), fake_encode, "test-digest")
            self.assertFalse(seen)

    def test_deadline_interrupts_a_socket_that_never_completes_an_sse_line(self):
        deleted = []

        class SlowSSE(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_DELETE(self):
                deleted.append(self.path)
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    self.wfile.write(b"data: ")
                    for _ in range(300):
                        self.wfile.write(b"x")
                        time.sleep(0.01)
                except OSError:
                    pass

        with ThreadingHTTPServer(("127.0.0.1", 0), SlowSSE) as server:
            serving = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            serving.start()
            try:
                url = urlsplit(f"http://127.0.0.1:{server.server_port}")
                result = check._stream_lane(url, Barrier(1), b'{"request_id":"lane"}', "lane", _MODEL, 0.2,
                                            capture_token_ids=True)
            finally:
                server.shutdown()
                serving.join(timeout=3)
        self.assertFalse(result["done"])
        self.assertTrue(result["deadline_exceeded"])
        self.assertIs(result["deadline_cancel_accepted"], True)
        self.assertEqual(deleted, ["/v1/requests/lane"])
        self.assertIn("completion deadline exceeded (0.2 seconds", result["error"])
        self.assertLess(result["ended_at"] - result["sent_at"], 2)
        self.assertEqual(result["sse_token_ids"], [])


if __name__ == "__main__":
    unittest.main()
