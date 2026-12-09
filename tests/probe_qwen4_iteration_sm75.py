"""Generate a small ModelOpt fixture and check the real TP2 HTTP execution path.

From the repository root, create a new fixture directory:
  PYTHONPATH=. python tests/probe_qwen4_iteration_sm75.py --write-synthetic /tmp/qwen4-test-model
Serve it with an official local tokenizer, TP2, --expert-nvfp4, --max-batch-size 4,
and --max-model-len 1048576. Then compare four streams against isolated runs on that server:
  PYTHONPATH=. python tests/probe_qwen4_iteration_sm75.py --url http://127.0.0.1:8000 \
      --model qwen4-synthetic --output /tmp/qwen4-test.json
For the real checkpoint use --tokenizer to encode four different short chat prompts.
This checks request isolation and the serving path, not model quality or a full window.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlsplit

from scripts import check_qwen4_four_lanes as check


def write_synthetic(path: Path) -> None:
    import torch
    from safetensors.torch import save_file
    from test_qwen4_iteration_model import _config, _weights

    from relicllm.models.qwen4_exp.builder import LM

    cfg = replace(
        _config(), hidden_size=2048, hc_lowrank=256, head_dim=256, vocab_size=512,
        max_position_embeddings=1_048_576, num_attention_heads=16, num_key_value_heads=2,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16,
        linear_num_value_heads=32, moe_intermediate_size=512, shared_expert_intermediate_size=512,
        num_experts=16, num_experts_per_tok=8, indexer_n_heads=4, indexer_head_dim=128,
        indexer_budget=2048, ple_embed_dim=2048, heads_per_ngram=8, mrope_section=[11, 11, 10],
        eos_token_id=[511], bos_token_id=511,
    )
    weights = _weights(cfg, packed_moe=False)
    for key, tensor in weights.items():
        if (tensor.ndim == 2 and "ngram_embedding" not in key and "embed_tokens" not in key):
            tensor.mul_(1 / math.sqrt(tensor.shape[-1] / 32))
        weights[key] = tensor.to(torch.bfloat16)
    table = f"{LM}.layers.0.ple.ple_embedding.ngram_embedding"
    weights[f"{table}.shard_0.weight"] = weights.pop(f"{table}.weight").to(torch.float8_e4m3fn)
    weights[f"{table}.weight_scale"] = torch.tensor([1.003], dtype=torch.float32)
    gen = torch.Generator().manual_seed(711)
    for layer in range(cfg.num_hidden_layers):
        for expert in range(cfg.num_experts):
            base = f"{LM}.layers.{layer}.mlp.experts.{expert}"
            h, m = cfg.hidden_size, cfg.moe_intermediate_size
            for i, (name, out_dim, in_dim) in enumerate((("gate", m, h), ("up", m, h), ("down", h, m))):
                key = f"{base}.{name}_proj"
                weights[f"{key}.weight"] = torch.randint(0, 256, (out_dim, in_dim // 2),
                                                         generator=gen, dtype=torch.uint8)
                groups = torch.randint(2, 8, (out_dim, in_dim // 16), generator=gen, dtype=torch.uint8)
                weights[f"{key}.weight_scale"] = (groups.float() / 8).to(torch.float8_e4m3fn)
                weights[f"{key}.weight_scale_2"] = torch.tensor([(i + 1) * .004 / math.sqrt(in_dim / 512)])
                weights[f"{key}.input_scale"] = torch.tensor([.11])
    path.mkdir(parents=False, exist_ok=False)
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {**asdict(cfg), "model_type": "qwen4_moe_text"},
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
    }
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (path / "generation_config.json").write_text('{"eos_token_id":[511]}\n')
    save_file(weights, path / "model.safetensors")


def _prompts(args):
    if args.tokenizer is None:
        # Keep all input IDs in the synthetic embedding's vocabulary.
        return [[30 + lane] + [50 + (i + lane * 47) % 127 for i in range(31 + lane * 12)]
                for lane in range(4)]
    from transformers import AutoTokenizer

    from relicllm.protocol.prompt import encode_qwen4_chat_prompt

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True,
                                              trust_remote_code=True, use_fast=False)
    messages = (
        "List the integers from one to ten, written in words, separated by commas.",
        "Write a one-line caption for a snowy mountain hut at sunrise.",
        "Use one sentence to explain why the Moon has phases.",
        "Translate to English: 这是一条用于校验并发推理的测试消息。",
    )
    return [encode_qwen4_chat_prompt(tokenizer, [{"role": "user", "content": text}]) for text in messages]


def run(args) -> dict:
    base = urlsplit(args.url)
    if base.scheme != "http" or base.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("the smoke probe accepts only a local or SSH-forwarded loopback URL")
    ids = _prompts(args)
    errors, results = [], {"isolated": [], "concurrent": []}
    tag = uuid.uuid4().hex

    def request(stage, lane, barrier):
        key = f"tp2-smoke-{tag}-{stage}-{lane}"
        body = json.dumps({"model": args.model, "request_id": key, "prompt": ids[lane],
                           "max_tokens": args.max_tokens, "temperature": 0, "stream": True}).encode()
        return check._stream_lane(base, barrier, body, key, args.model, args.timeout, capture_token_ids=True)

    before = check._settled_metrics(base, args.timeout, "relicllm")
    if before["requests_active"] or before["qwen4_live_lanes"]:
        raise ValueError("run on an otherwise idle server")
    for lane in range(4):
        results["isolated"].append(request("isolated", lane, threading.Barrier(1)))
    mid = check._settled_metrics(base, args.timeout, "relicllm")
    barrier = threading.Barrier(4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        work = [pool.submit(request, "concurrent", lane, barrier) for lane in range(4)]
        results["concurrent"] = [job.result() for job in work]
    after = check._settled_metrics(base, args.timeout, "relicllm")
    for lane, (alone, together) in enumerate(zip(*results.values(), strict=True)):
        if not alone["done"] or not together["done"] or alone.get("error") or together.get("error"):
            errors.append(f"lane {lane}: incomplete stream")
            continue
        if (alone["text"], alone["usage"], alone["sse_token_ids"]) != (
            together["text"], together["usage"], together["sse_token_ids"],
        ):
            errors.append(f"lane {lane}: packed and isolated text, usage, or visible SSE IDs differ")
        if together["usage"]["prompt_tokens"] != len(ids[lane]):
            errors.append(f"lane {lane}: prompt usage mismatch")
        if min(alone["token_id_event_count"], together["token_id_event_count"]) == 0:
            errors.append(f"lane {lane}: no token-ID event")
    width4 = check.WIDTH_COUNTERS[4]
    if after[width4] <= mid[width4]:
        errors.append("no packed width-four decode steps in the concurrent sweep")
    if after["qwen4_prefill_tokens_total"] - mid["qwen4_prefill_tokens_total"] != sum(map(len, ids)):
        errors.append("concurrent sweep did not process every prompt token")
    for rank in (0, 1):
        prefix = f"qwen4_rank_{rank}_expert_"
        if before[prefix + "resident_bytes"] <= 0 or after[prefix + "resident_bytes"] != before[prefix + "resident_bytes"]:
            errors.append(f"rank {rank}: missing or changed resident expert bank")
        if any(after[prefix + counter] != before[prefix + counter] for counter in ("stage_bytes_total", "stage_calls_total")):
            errors.append(f"rank {rank}: expert transfers during inference")
    if after["qwen4_reserved_positions"] or after["requests_active"]:
        errors.append("slots or requests not retired")
    return {"ok": not errors, "errors": errors, "prompt_lengths": list(map(len, ids)), "results": results,
            "metrics": {"before": before, "before_concurrent": mid, "after": after},
            "width4_decode_steps": after[width4] - mid[width4]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-synthetic", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.write_synthetic is not None:
        write_synthetic(args.write_synthetic)
        return 0
    if args.output is None or args.max_tokens < 5 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("need --output, --max-tokens >= 5 and --timeout > 0 for HTTP probing")
    started = time.monotonic()
    with args.output.open("x", encoding="utf-8") as output:
        try:
            record = run(args)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            record = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
        record["wall_seconds"] = time.monotonic() - started
        json.dump(record, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"{'PASS' if record['ok'] else 'FAIL'}: {args.output}; {record['errors']}", flush=True)
    return int(not record["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
