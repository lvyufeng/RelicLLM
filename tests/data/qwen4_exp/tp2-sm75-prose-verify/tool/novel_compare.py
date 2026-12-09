"""Start one server configuration and send it the novel prompts.

Two configurations are compared on the same real prose at the 4,096-token length where the
resident prefill path is engaged. Each run is a separate process, and the generated text
is what gets compared — not token IDs against a random-token baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(os.environ.get("PR_VERIFY_ROOT", "."))
BASE = Path(os.environ.get("RELICLLM_BASE", str(ROOT / "base")))
CKPT = os.environ.get("QWEN4_CKPT", "checkpoints/qwen4-nvfp4")
TOKENIZER = os.environ.get("QWEN4_TOKENIZER", "checkpoints/qwen4-tokenizer")
PY = os.environ.get("PY", "python")
EXT = Path(os.environ.get("EXT_DIR", str(ROOT / "ext")))
PORT = 34131


def env_for(arm: str) -> dict:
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
                 "POCKETLLM_NVFP4_A4", "POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB"):
        env.pop(name, None)
    if arm == "baseline":
        env["PYTHONPATH"] = f"{ROOT}/long-run.cdmyphn5/source:{BASE}/deps:{ROOT}/paged-variant.hn02DBlP/core"
        env["POCKETLLM_QWEN4_QSA_PAGED_PREFILL"] = "0"
        return env
    if arm == "fast":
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
            # The measured arm ran with NaN preservation off; state it rather than inherit it.
            "POCKETLLM_QWEN4_KV_FP8_NAN_PRESERVE": "0",
        })
        for name in ("POCKETLLM_QWEN4_KV_FP8",):
            env.pop(name, None)
        return env
    raise SystemExit(f"unknown arm {arm!r}")


def argv_for(arm: str) -> list[str]:
    args = [PY, "-u", "-m", "relicllm", "serve", "--model", CKPT, "--tokenizer-path", TOKENIZER,
            "--served-model-name", "q4-prefill", "--backend", "qwen4_exp", "--device", "cuda",
            "--expert-nvfp4", "--tensor-parallel-size", "2", "--tensor-parallel-master-addr", "127.0.0.1",
            "--max-batch-size", "1", "--enable-batching", "--max-model-len", "1048576",
            "--no-enable-prefix-caching", "--host", "127.0.0.1", "--port", str(PORT),
            "--tensor-parallel-startup-timeout", "600"]
    if arm == "baseline":
        args += ["--prefill-chunk-tokens", "4096"]
    else:
        args += ["--dtype", "half", "--kv-cache-dtype", "fp8", "--prefill-chunk-tokens", "2048"]
    return args


def send(prompt: str, max_tokens: int) -> dict:
    payload = dict(model="q4-prefill", prompt=prompt, temperature=0, max_tokens=max_tokens,
                   stream=False, ignore_eos=False)
    req = Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urlopen(req, timeout=900) as response:
        data = json.load(response)
    elapsed = time.perf_counter() - started
    usage, choice = data["usage"], data["choices"][0]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return dict(wall_s=elapsed, prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"], cached_tokens=cached,
                text=choice["text"], finish_reason=choice.get("finish_reason"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["baseline", "fast"], required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=128)
    a = p.parse_args()

    spec = json.loads(a.prompts.read_text())
    log = a.out.with_suffix(".server.log")
    with log.open("w") as handle:
        server = subprocess.Popen(argv_for(a.arm), env=env_for(a.arm), stdout=handle,
                                  stderr=subprocess.STDOUT, cwd=str(ROOT))
    try:
        ready = False
        for _ in range(400):
            if server.poll() is not None:
                raise SystemExit(f"server exited with {server.returncode}; see {log}")
            try:
                urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                ready = True
                break
            except Exception:
                time.sleep(2)
        if not ready:
            raise SystemExit(f"server never became healthy; see {log}")
        results = []
        for entry in spec["prompts"]:
            r = send(entry["prompt"], a.max_tokens)
            r.update(name=entry["name"], instruction=entry["instruction"],
                     prompt_tokens_expected=entry["prompt_tokens"],
                     prompt_sha256=entry["prompt_sha256"])
            results.append(r)
            print(f"--- {entry['name']}  {r['prompt_tokens']} -> {r['completion_tokens']} tokens, "
                  f"cached {r['cached_tokens']}, {r['wall_s']:.2f} s, finish {r['finish_reason']}",
                  flush=True)
            print(r["text"], flush=True)
        a.out.write_text(json.dumps({"arm": a.arm, "results": results}, indent=2, ensure_ascii=False) + "\n")
        print(f"\nwrote {a.out}", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        # The TP children may outlive the parent briefly; wait for the cards to clear.
        for _ in range(60):
            used = subprocess.run(["nvidia-smi", "-i", "2,3", "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
            if all(int(m) < 150 for m in used if m.strip()):
                break
            time.sleep(1)


if __name__ == "__main__":
    main()
