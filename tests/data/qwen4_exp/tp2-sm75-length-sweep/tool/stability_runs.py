"""Repeated fresh-process measurements of one prefill configuration.

Stability is the question, so this driver runs the same configuration in N separate server
processes, waits for GPU 2 to come back to 40 C before each one, and records the start and
end temperature with every request. A spread read from two runs means nothing on this box:
the archived measurement floor for the same configuration is 10.5%.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(os.environ.get("SWEEP_ROOT", "."))
BASE = Path(os.environ.get("RELICLLM_BASE", str(ROOT / "base")))
CKPT = os.environ["QWEN4_NVFP4_CKPT"]
TOKENIZER = os.environ["QWEN4_TOKENIZER"]
PY = os.environ.get("SWEEP_PYTHON", "python3")
EXT = ROOT / "hc-route.dX454mgC" / "ext"
RUNNER = ROOT / "pr-verify" / "runner_trial.sh"
PORT = 34131
GATE_C = 40


def gpu_temp() -> int:
    out = subprocess.run(["nvidia-smi", "-i", "2", "--query-gpu=temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def wait_for_gate(limit_s: int = 900) -> int:
    """Hold until the card is back at the gate, so a run does not inherit the last one's heat."""
    started = time.time()
    while time.time() - started < limit_s:
        t = gpu_temp()
        if t <= GATE_C:
            return t
        time.sleep(5)
    return gpu_temp()


def env_for(arm: str) -> dict:
    env = dict(os.environ)
    env.update({
        "CUDA_HOME": "/usr/local/cuda-12.4", "TORCH_CUDA_ARCH_LIST": "7.5", "MAX_JOBS": "2",
        "TORCH_EXTENSIONS_DIR": str(EXT), "OURS_DTYPE": "half",
        "TRACE_RUN": "0", "BENCH_SHORT": "0", "BENCH_LONG": "1", "PAGED_PREFILL": "1",
    })
    env["PATH"] = "/usr/local/cuda-12.4/bin:" + env.get("PATH", "")
    if arm == "fast":
        env["OURS_SOURCE"] = str(ROOT / "pr-verify" / "source")
        env["OURS_CORE"] = str(ROOT / "pr-verify" / "core")
        env.update({
            "POCKETLLM_QWEN4_QSA_PAGED_INDEXER": "1", "POCKETLLM_QWEN4_NVFP4_MARLIN": "1",
            "POCKETLLM_QWEN4_FLASHQLA_PREFILL": "1", "POCKETLLM_QWEN4_GDN_PREP_PREFILL": "1",
            "POCKETLLM_QWEN4_HC_PREFILL": "1", "POCKETLLM_QWEN4_ROUTE_PREFILL": "1",
            "POCKETLLM_QWEN4_QSA_PACKED_PROJ": "1", "POCKETLLM_QWEN4_QSA_REFERENCE_DISPATCH": "1",
            "POCKETLLM_QWEN4_PLE_UVA_PREFILL": "1", "POCKETLLM_QWEN4_PLE_COMPUTE_PREFILL": "1",
            "POCKETLLM_QWEN4_KV_GPU_ONLY": "1", "POCKETLLM_QWEN4_GDN_CONV_PREFILL": "1",
            "POCKETLLM_QWEN4_QSA_ROPE_PREFILL": "1",
            "POCKETLLM_QWEN4_QSA_READER_PLAN": '{"2048": [2, 1], "64": [2, 1], "1984": [2, 1]}',
            "POCKETLLM_QWEN4_PREFILL_SPAN_FIXTURE":
                '{"2048:0": 2048, "2048:2048": 64, "2048:2112": 1984}',
            "POCKETLLM_QWEN4_KV_FP8_NAN_PRESERVE": "0",
        })
        env.pop("POCKETLLM_QWEN4_KV_FP8", None)
    else:
        raise SystemExit(f"unknown arm {arm!r}")
    return env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", default="fast")
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    runs = []
    for index in range(1, a.runs + 1):
        start_c = wait_for_gate()
        log = a.out.with_name(f"{a.out.stem}-run{index}.log")
        with log.open("w") as handle:
            proc = subprocess.run(["bash", str(RUNNER), "ours", "2048"], env=env_for(a.arm),
                                  stdout=handle, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"run {index} FAILED (exit {proc.returncode}); see {log}", flush=True)
            runs.append({"run": index, "failed": True, "start_c": start_c, "log": log.name})
            continue
        # The runner writes its payload into a fresh run directory named in its own log.
        text = log.read_text()
        run_dir = None
        for token in text.split():
            if token.startswith(str(ROOT / "ours-2048.")):
                run_dir = Path(token)
                break
        if run_dir is None or not (run_dir / "bench-4k128.json").is_file():
            print(f"run {index}: no benchmark payload; see {log}", flush=True)
            runs.append({"run": index, "failed": True, "start_c": start_c, "log": log.name})
            continue
        rows = json.loads((run_dir / "bench-4k128.json").read_text())
        end_c = gpu_temp()
        ttfts = [r["ttft_s"] for r in rows]
        median = statistics.median(ttfts)
        runs.append({
            "run": index, "failed": False, "run_dir": run_dir.name,
            "start_c": start_c, "end_c": end_c,
            "ttft_s": ttfts, "median_ttft_s": median, "tok_per_s": 4096 / median,
            "cached_tokens": [r["cached_tokens"] for r in rows],
            "prompt_sha256": [r["prompt_sha256"] for r in rows],
            "output_ids": [r["output_ids"] for r in rows],
        })
        print(f"run {index}: {4096 / median:8.2f} tok/s  median {median:.6f} s  "
              f"per-request {[round(t, 4) for t in ttfts]}  {start_c}C -> {end_c}C", flush=True)

    ok = [r for r in runs if not r["failed"]]
    summary = {}
    if ok:
        rates = [r["tok_per_s"] for r in ok]
        summary = {
            "runs_ok": len(ok), "runs_failed": len(runs) - len(ok),
            "median_tok_per_s": statistics.median(rates),
            "mean_tok_per_s": statistics.mean(rates),
            "min_tok_per_s": min(rates), "max_tok_per_s": max(rates),
            "spread_pct": 100.0 * (max(rates) - min(rates)) / statistics.median(rates),
            "stdev_tok_per_s": statistics.stdev(rates) if len(rates) > 1 else 0.0,
        }
        print("\n" + json.dumps(summary, indent=2), flush=True)
    a.out.write_text(json.dumps({"arm": a.arm, "gate_c": GATE_C, "runs": runs,
                                 "summary": summary}, indent=2) + "\n")
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
