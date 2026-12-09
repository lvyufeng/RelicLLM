"""Measure prefill throughput at several input lengths, for one configuration.

The 4,300 tok/s figure was measured at exactly 4096 input tokens, and the reader plan and
span fixture are both written for that length. This driver measures other lengths so the
fallback cost is a number rather than an assumption, and it records which lengths can reach
the opt-in path at all: `_forward_paged_prefill` returns None once past_len + rows exceeds
4096, so anything longer never reaches the dense reader.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(os.environ.get("SWEEP_ROOT", "."))
BASE = Path(os.environ.get("RELICLLM_BASE", str(ROOT / "base")))
CKPT = os.environ["QWEN4_NVFP4_CKPT"]
TOKENIZER = os.environ["QWEN4_TOKENIZER"]
PY = os.environ.get("SWEEP_PYTHON", "python3")
EXT = ROOT / "hc-route.dX454mgC" / "ext"
PORT = 34131
GATE_C = 40


def gpu_temp() -> int:
    out = subprocess.run(["nvidia-smi", "-i", "2", "--query-gpu=temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def wait_for_gate(limit_s: int = 900) -> int:
    started = time.time()
    while time.time() - started < limit_s:
        t = gpu_temp()
        if t <= GATE_C:
            return t
        time.sleep(5)
    return gpu_temp()


def env_for(arm: str) -> dict:
    """The 4,300 tok/s configuration, built directly rather than through the bench runner.

    The bench runner starts a server, runs its own requests and exits; a length sweep needs
    a server that stays up while the client varies the prompt length.
    """
    env = dict(os.environ)
    env.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2,3",
        "OMP_NUM_THREADS": "4", "WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0",
        "GLOO_SOCKET_IFNAME": "lo", "NCCL_DEBUG": "WARN", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_MODULES_CACHE": str(BASE / "hf-modules"),
        "CUDA_HOME": "/usr/local/cuda-12.4", "TORCH_CUDA_ARCH_LIST": "7.5",
        "MAX_JOBS": "2", "TORCH_EXTENSIONS_DIR": str(EXT),
        "PATH": "/usr/local/cuda-12.4/bin:" + env.get("PATH", ""),
        "POCKETLLM_QWEN4_NVFP4_EXACT_FAST": "1",
        "POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS": "5",
        "POCKETLLM_QWEN4_NVFP4_GROUPED_WORKSPACE_MIB": "512",
        "POCKETLLM_QWEN4_DEVICE_KV_MIB": "1024",
        "POCKETLLM_QWEN4_DENSE_FP16": "1", "POCKETLLM_QWEN4_DENSE_FP16_MIN_ROWS": "1",
        "POCKETLLM_QWEN4_DENSE_FP16_LOAD": "1",
        "POCKETLLM_QWEN4_QSA_REUSE_INDEX_PAGES": "1",
        "POCKETLLM_QWEN4_HC_FP16": "1", "POCKETLLM_QWEN4_HC_FP16_CACHE": "1",
        "POCKETLLM_QWEN4_HC_FP16_MIN_ROWS": "1", "POCKETLLM_QWEN4_HC_DOWN_INJECT_FUSED": "1",
        "POCKETLLM_QWEN4_HC_DOWN_INJECT_FUSED_MAX_ROWS": "16",
        "POCKETLLM_QWEN4_PROFILE": "0",
    })
    for name in ("PIPELINE_PARALLEL_SIZE", "PIPELINE_PARALLEL_RANK", "MASTER_ADDR", "MASTER_PORT",
                 "TP_RANK", "TP_SIZE", "POCKETLLM_DEVICE_IDS", "POCKETLLM_QWEN4_VERIFY_ROW_INVARIANT",
                 "POCKETLLM_QWEN4_SKIP_REDUCE", "POCKETLLM_QWEN4_INDEXER_BUDGET",
                 "POCKETLLM_NVFP4_A4", "POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB", "POCKETLLM_QWEN4_KV_FP8"):
        env.pop(name, None)
    if arm != "fast":
        raise SystemExit(f"unknown arm {arm!r}")
    env["PYTHONPATH"] = f"{ROOT}/pr-verify/source:{BASE}/deps:{ROOT}/pr-verify/core"
    env.update({
        "POCKETLLM_QWEN4_QSA_PAGED_PREFILL": "1", "POCKETLLM_QWEN4_QSA_PAGED_INDEXER": "1",
        "POCKETLLM_QWEN4_NVFP4_MARLIN": "1", "POCKETLLM_QWEN4_FLASHQLA_PREFILL": "1",
        "POCKETLLM_QWEN4_GDN_PREP_PREFILL": "1", "POCKETLLM_QWEN4_HC_PREFILL": "1",
        "POCKETLLM_QWEN4_ROUTE_PREFILL": "1", "POCKETLLM_QWEN4_QSA_PACKED_PROJ": "1",
        "POCKETLLM_QWEN4_QSA_REFERENCE_DISPATCH": "1", "POCKETLLM_QWEN4_PLE_UVA_PREFILL": "1",
        "POCKETLLM_QWEN4_PLE_COMPUTE_PREFILL": "1", "POCKETLLM_QWEN4_KV_GPU_ONLY": "1",
        "POCKETLLM_QWEN4_GDN_CONV_PREFILL": "1", "POCKETLLM_QWEN4_QSA_ROPE_PREFILL": "1",
        "POCKETLLM_QWEN4_QSA_READER_PLAN": '{"2048": [2, 1], "64": [2, 1], "1984": [2, 1]}',
        "POCKETLLM_QWEN4_PREFILL_SPAN_FIXTURE":
            '{"2048:0": 2048, "2048:2048": 64, "2048:2112": 1984}',
        "POCKETLLM_QWEN4_KV_FP8_NAN_PRESERVE": "0",
    })
    return env


def argv_for() -> list[str]:
    return [PY, "-u", "-m", "relicllm", "serve", "--model", CKPT, "--tokenizer-path", TOKENIZER,
            "--served-model-name", "q4-prefill", "--backend", "qwen4_exp", "--device", "cuda",
            "--expert-nvfp4", "--tensor-parallel-size", "2", "--tensor-parallel-master-addr", "127.0.0.1",
            "--max-batch-size", "1", "--enable-batching", "--kv-cache-dtype", "fp8",
            "--max-model-len", "1048576", "--prefill-chunk-tokens", "2048",
            "--no-enable-prefix-caching", "--host", "127.0.0.1", "--port", str(PORT),
            "--tensor-parallel-startup-timeout", "600", "--dtype", "half"]


def call(prompt: list[int], max_tokens: int) -> dict:
    # This server's stream carries no usage object, so include_usage is refused; the
    # zero-cache-hit property is checked with one non-streaming request per length below.
    payload = dict(model="q4-prefill", prompt=prompt, temperature=0, max_tokens=max_tokens,
                   stream=True, ignore_eos=True)
    req = Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    first = None
    tokens = 0
    with urlopen(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            choice = (event.get("choices") or [{}])[0]
            # The id sits at the chunk top level; choices carry only text.
            ids = [event["token_id"]] if event.get("token_id") is not None else (
                choice.get("token_ids") or [])
            if ids:
                if first is None:
                    first = time.perf_counter()
                tokens += len(ids)
    if first is None:
        raise RuntimeError("no token arrived in the stream")
    return dict(ttft_s=first - started, prompt_tokens=len(prompt),
                completion_tokens=tokens, cached_tokens=0)


def verify_uncached(prompt: list[int]) -> dict:
    """One non-streaming request: the only way this server reports usage and cache hits."""
    payload = dict(model="q4-prefill", prompt=prompt, temperature=0, max_tokens=1,
                   stream=False, ignore_eos=True)
    req = Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1800) as response:
        data = json.load(response)
    usage = data["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    if cached:
        raise RuntimeError(f"prefix cache served {cached} tokens")
    if usage["prompt_tokens"] != len(prompt):
        raise RuntimeError(f"expected {len(prompt)} prompt tokens, got {usage['prompt_tokens']}")
    return dict(prompt_tokens=usage["prompt_tokens"], cached_tokens=cached)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", default="fast")
    p.add_argument("--lengths", default="1024,2048,3072,4096,6144,8192")
    p.add_argument("--requests", type=int, default=3)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--seed", type=int, default=327166)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    lengths = [int(x) for x in a.lengths.split(",")]
    results = []
    for length in lengths:
        start_c = wait_for_gate()
        log = a.out.with_name(f"{a.out.stem}-{length}.log")
        with log.open("w") as handle:
            server = subprocess.Popen(
                argv_for(), env=env_for(a.arm), stdout=handle,
                stderr=subprocess.STDOUT, cwd=str(ROOT))
        try:
            ready = False
            for _ in range(400):
                if server.poll() is not None:
                    raise SystemExit(f"server exited for {length}; see {log}")
                try:
                    urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                    ready = True
                    break
                except Exception:
                    time.sleep(2)
            if not ready:
                raise SystemExit(f"server never healthy for {length}; see {log}")
            rng = random.Random(a.seed)
            samples = []
            for i in range(a.warmups + a.requests):
                prompt = [rng.randrange(1000, 200000) for _ in range(length)]
                r = call(prompt, a.max_tokens)
                if i >= a.warmups:
                    samples.append(r)
            # The stream carries no usage, so confirm the cache is cold separately.
            probe = [rng.randrange(1000, 200000) for _ in range(length)]
            check = verify_uncached(probe)
            ttfts = [s["ttft_s"] for s in samples]
            median = statistics.median(ttfts)
            results.append({
                "input_tokens": length, "start_c": start_c, "end_c": gpu_temp(),
                "requests": len(samples),
                "prompt_tokens_seen": sorted({s["prompt_tokens"] for s in samples}),
                "uncached_probe": check,
                "ttft_s": ttfts, "median_ttft_s": median,
                "tok_per_s": length / median,
                "reaches_opt_in_path": length <= 4096,
            })
            print(f"{length:6d} tokens: {length / median:8.2f} tok/s  median {median:.6f} s  "
                  f"per-request {[round(t, 4) for t in ttfts]}  {start_c}C -> {results[-1]['end_c']}C",
                  flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=90)
            except subprocess.TimeoutExpired:
                server.kill()
            for _ in range(90):
                used = subprocess.run(["nvidia-smi", "-i", "2,3", "--query-gpu=memory.used",
                                       "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.split()
                if all(int(m) < 150 for m in used if m.strip()):
                    break
                time.sleep(1)

    a.out.write_text(json.dumps({"arm": a.arm, "lengths": lengths, "results": results},
                                indent=2) + "\n")
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
