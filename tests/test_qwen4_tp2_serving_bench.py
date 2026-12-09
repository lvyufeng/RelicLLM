"""Exercise the served benchmark against a loopback fixture, not a GPU speed test."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import bench_qwen4_tp2_serving as bench
from tests.test_check_qwen4_four_lanes import fake_encode


MODEL = "fixture-not-a-speed-result"
OUTPUT_TOKENS = 8
PROMPT_TOKENS = 8192 - OUTPUT_TOKENS


@contextmanager
def served_fixture(*, busy=False, extra_request=False, staged=False, hidden_id=False,
                   early_stop=False, serial=False, packed_changes_id=False, id_offset=0,
                   prefill=4.0, decode=0.05, warmup_prefill=None):
    """A deterministic protocol/counter fixture; engine durations are injected, not measured."""
    check = bench.check
    metrics = dict.fromkeys(check.REQUIRED_METRICS | check.QSA_METRICS | {check.EXPERT_BYTES_TOTAL}, 0)
    metrics.update({"qwen4_exp_world": 2, "qwen4_exp_context_positions": 8192,
                    "requests_active": int(busy), **dict.fromkeys(check.EXPERT_RESIDENT, 100)})
    seen = []
    lock = Lock()
    packed_barrier = Barrier(4)
    generated = OUTPUT_TOKENS - int(early_stop)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/metrics"
            with lock:
                body = "".join(f"relicllm_{name} {value}\n" for name, value in metrics.items()).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            assert self.path == "/v1/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert request["model"] == MODEL and request["stream"] is True and request["temperature"] == 0
            assert "stream_options" not in request and request["max_tokens"] == OUTPUT_TOKENS
            rid = request["request_id"]
            mode, lane_str = rid.rsplit("-", 2)[-2:]
            lane = int(lane_str)
            ids = request["prompt"]
            assert len(ids) == PROMPT_TOKENS and all(type(x) is int for x in ids)
            prompt = "".join(chr(x) if x < 128 else " " for x in ids)
            codes = re.findall(r"verification code for \w+ is ([0-9]{10})\.", prompt)
            assert len(codes) == 3
            with lock:
                seen.append((mode, lane, rid, check._id_hash(ids)))
                metrics["requests_total"] += 1 + int(extra_request)
                metrics["requests_active"] += 1
                metrics["qwen4_live_lanes"] += 1
                metrics["qwen4_reserved_positions"] += 8192
                metrics["qwen4_peak_reserved_positions"] = max(
                    metrics["qwen4_peak_reserved_positions"], metrics["qwen4_reserved_positions"]
                )
                metrics["qwen4_prefill_tokens_total"] += len(ids)
                if staged:
                    metrics[check.EXPERT_CALLS[1]] += 1
                if mode != "four_lane" or serial:
                    metrics[check.WIDTH_COUNTERS[1]] += generated - 1
                elif lane == 0:
                    for width in (1, 2, 3):
                        metrics[check.WIDTH_COUNTERS[width]] += 2
                    steps = generated - 4
                    metrics[check.WIDTH_COUNTERS[4]] += steps
                    pos = PROMPT_TOKENS + steps
                    metrics[check.LAST_WIDTH4_POSITION] = pos
                    metrics[check.PEAK_WIDTH4_POSITION] = pos
                    metrics["qwen4_peak_computed_positions"] = pos * 4
            try:
                if mode == "four_lane":
                    packed_barrier.wait(timeout=2)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def event(text="", reason=None, **extra):
                    payload = {"id": rid, "model": MODEL, **extra,
                               "choices": [{"index": 0, "text": text, "finish_reason": reason}]}
                    self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                    self.wfile.flush()

                for i in range(generated):
                    # Text remains the same when we mutate an ID: text parity alone cannot pass.
                    extra = {} if hidden_id and i == 1 else {
                        "token_id": 100 + lane * 10 + i + id_offset
                        + int(packed_changes_id and mode == "four_lane" and lane == 2 and i == 1)
                    }
                    event(" ".join(codes) if i == 0 else ".", **extra)
                prefill_s = warmup_prefill if mode == "solo_warmup" and warmup_prefill is not None else prefill
                event(reason="stop" if early_stop else "length",
                      usage={"prompt_tokens": len(ids), "completion_tokens": generated,
                             "total_tokens": len(ids) + generated},
                      timings={"prefill_seconds": prefill_s, "decode_seconds": decode, "ttft_seconds": 123.0})
                self.wfile.write(b"data: [DONE]\n\n")
            finally:
                with lock:
                    metrics["requests_active"] -= 1
                    metrics["qwen4_live_lanes"] -= 1
                    metrics["qwen4_reserved_positions"] -= 8192

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", seen
        finally:
            server.shutdown()
            thread.join(timeout=3)


def run(url, **options):
    args = {"url": url, "model": MODEL, "context": 8192, "max_new_tokens": OUTPUT_TOKENS,
            "seed": 42, "timeout": 3.0, "metric_prefix": "relicllm", "four_lane": False,
            "warmups": 0, "repeats": 1, "label": "loopback fixture", "baseline": None,
            "min_width4_steps": 1, "prefill_chunk_tokens": None, "four_prefill_gt": None,
            "four_decode_min": None, **options}
    return bench.run(SimpleNamespace(**args), fake_encode, "fixture-tokenizer")


class ServingBenchmarkTests(unittest.TestCase):
    def test_solo_uses_engine_times_not_client_gaps_and_excludes_warmup(self):
        with served_fixture(warmup_prefill=100.0) as (url, seen):
            report = run(url, warmups=1, repeats=2)
        self.assertTrue(report["ok"], report["errors"])
        self.assertIsNone(report["four_lane_per_lane_targets"])
        self.assertEqual([mode for mode, _, _, _ in seen], ["solo_warmup", "single_lane", "single_lane"])
        self.assertEqual(len({rid for _, _, rid, _ in seen}), 3)
        self.assertEqual(report["workload"]["per_lane_context_tokens"], 8192)
        self.assertEqual(report["workload"]["per_lane_prompt_tokens"], PROMPT_TOKENS)
        self.assertEqual(report["workload"]["per_lane_max_new_tokens"], OUTPUT_TOKENS)
        lane = report["trials"][1]["lanes"][0]
        self.assertEqual(lane["timings"]["ttft_seconds"], 123.0)
        self.assertGreater(lane["client_ttft_seconds"], 0)
        self.assertNotEqual(lane["client_ttft_seconds"], lane["timings"]["ttft_seconds"])
        self.assertEqual(lane["arrival_kind"], "token_id_events")
        self.assertGreaterEqual(lane["client_event_gap_seconds"]["p50"], 0.0)
        self.assertEqual(lane["engine_prefill_tokens_per_second"], PROMPT_TOKENS / 4)
        self.assertEqual(lane["engine_decode_tokens_per_second"], 7 / 0.05)
        self.assertEqual(lane["usage"], {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": OUTPUT_TOKENS,
                                         "total_tokens": 8192})
        for trial in report["trials"]:
            deltas = trial["engine_metrics"]["deltas"]
            self.assertEqual(deltas["requests_total"], 1)
            self.assertEqual(deltas[bench.check.WIDTH_COUNTERS[1]], 7)
            self.assertTrue(trial["zero_expert_staging"])
        self.assertTrue(report["single_lane_targets"]["prefill_met"])
        self.assertTrue(report["single_lane_targets"]["decode_met"])

    def test_target_boundaries_distinguish_a_valid_slow_run_from_invalid_data(self):
        with served_fixture(prefill=12.0, decode=0.0625) as (url, _):
            report = run(url)
        self.assertTrue(report["measurement_ok"], report["errors"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], [])
        self.assertFalse(report["single_lane_targets"]["prefill_met"])
        self.assertTrue(report["single_lane_targets"]["decode_met"])

        # Exact rate boundaries, without double-rounding float durations at 7/100 s.
        lane = {"engine_prefill_tokens_per_second": 1000.0, "engine_decode_tokens_per_second": 100.0}
        target = bench._targets([{"ok": True, "lanes": [lane]}], 1, 1000.0, 100.0)
        self.assertFalse(target["prefill_met"])
        self.assertTrue(target["decode_met"])

    def test_packed_mode_proves_width_and_full_parity(self):
        with served_fixture() as (url, seen):
            report = run(url, four_lane=True, four_prefill_gt=1000, four_decode_min=100)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual([mode for mode, _, _, _ in seen[:4]], ["single_lane"] + ["isolated_reference"] * 3)
        trial = report["trials"][-1]
        self.assertEqual(trial["mode"], "four_lane")
        self.assertEqual(trial["packed_width_four_steps"], 4)
        self.assertEqual(trial["engine_metrics"]["deltas"]["requests_total"], 4)
        self.assertEqual(len({digest for _, _, _, digest in seen[-4:]}), 4)
        for lane, reference in zip(trial["lanes"], report["greedy_reference"], strict=True):
            self.assertEqual(lane["sse_token_ids"], reference["sse_token_ids"])
            self.assertEqual(lane["usage"], reference["usage"])
            self.assertEqual(lane["text"], reference["text"])
        self.assertTrue(report["four_lane_per_lane_targets"]["decode_met"])

    def test_four_requests_or_matching_text_alone_do_not_prove_packed_parity(self):
        for overrides, error in (({"serial": True}, "four-row decode"),
                                 ({"packed_changes_id": True}, "full greedy IDs")):
            with self.subTest(overrides=overrides), served_fixture(**overrides) as (url, _):
                report = run(url, four_lane=True)
            self.assertFalse(report["measurement_ok"])
            self.assertTrue(any(error in e for e in report["errors"]), report["errors"])
            self.assertIsNone(report["four_lane_per_lane_targets"]["worst_engine_decode_tokens_per_second"])

    def test_refuses_a_busy_server_before_posting(self):
        with served_fixture(busy=True) as (url, seen):
            report = run(url)
        self.assertFalse(report["measurement_ok"])
        self.assertEqual(seen, [])
        self.assertIn("not idle", report["errors"][0])

    def test_refuses_contamination_staging_incomplete_ids_usage_and_timing(self):
        for overrides, error in (({"extra_request": True}, "exactly one HTTP request"),
                                 ({"staged": True}, "expert staging"),
                                 ({"hidden_id": True}, "full greedy IDs"),
                                 ({"early_stop": True}, "exact prompt + output usage"),
                                 ({"decode": 0}, "first-to-last sample time")):
            with self.subTest(overrides=overrides), served_fixture(**overrides) as (url, _):
                report = run(url)
            self.assertFalse(report["ok"])
            self.assertFalse(report["measurement_ok"])
            self.assertTrue(any(error in e for e in report["errors"]), report["errors"])
            self.assertIsNone(report["single_lane_targets"]["decode_met"])

    def test_saved_baseline_can_be_slower_but_must_match_workload_and_full_ids(self):
        with TemporaryDirectory() as tmp:
            baseline_path = Path(tmp) / "reference.json"
            with served_fixture(decode=7.0) as (url, _):
                slow = run(url)
            self.assertTrue(slow["measurement_ok"], slow["errors"])
            self.assertFalse(slow["ok"])
            baseline_path.write_text(json.dumps(slow))
            with served_fixture() as (url, seen):
                with self.assertRaisesRegex(ValueError, "baseline workload differs"):
                    run(url, seed=43, baseline=baseline_path)
                self.assertEqual(seen, [])
                candidate = run(url, baseline=baseline_path)
            self.assertTrue(candidate["ok"], candidate["errors"])
            self.assertTrue(candidate["baseline"]["exact_parity"])
            self.assertEqual(candidate["baseline"]["single_lane_targets"]["worst_engine_decode_tokens_per_second"], 1.0)
            with served_fixture(id_offset=9) as (url, _):
                changed = run(url, baseline=baseline_path)
            self.assertFalse(changed["ok"])
            self.assertFalse(changed["measurement_ok"])
            self.assertFalse(changed["baseline"]["exact_parity"])

    def test_cli_writes_target_miss_report_without_overwriting(self):
        with TemporaryDirectory() as tmp, served_fixture(decode=7.0) as (url, seen):
            output = Path(tmp) / "bench.json"
            argv = ["--url", url, "--tokenizer", "fixture", "--model", MODEL, "--context", "8K",
                    "--max-new-tokens", str(OUTPUT_TOKENS), "--warmups", "0", "--output", str(output)]
            with (patch.object(bench.check, "load_encoder", return_value=(fake_encode, "fixture-tokenizer")),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr):
                self.assertEqual(bench.main(argv), 1)
                self.assertIn("TARGET MISS", stderr.getvalue())
                raw = output.read_text()
                self.assertTrue(json.loads(raw)["measurement_ok"])
                with self.assertRaises(SystemExit) as exc:
                    bench.main(argv)
                self.assertEqual(exc.exception.code, 2)
            self.assertEqual(output.read_text(), raw)
            self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
