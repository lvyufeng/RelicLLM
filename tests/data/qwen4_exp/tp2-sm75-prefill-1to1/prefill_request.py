"""Send identical prefill/greedy streaming requests to either runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen


def call(port: int, prompt: list[int], max_tokens: int, reference: bool,
         *, fresh_reference_cache_salt: bool = False) -> dict:
    # A one-token request is a common completed-prefill latency proxy. Do not
    # time SSE text for this case: RelicLLM may suppress the only token event if
    # its byte sequence does not decode to visible text.
    if max_tokens == 1:
        payload = dict(model="q4-prefill", prompt=prompt, temperature=0, max_tokens=1,
                       stream=False, ignore_eos=True)
        req = Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urlopen(req, timeout=140) as response:
            data = json.load(response)
        elapsed = time.perf_counter() - started
        usage = data["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != 1 or cached:
            raise RuntimeError(f"expected an uncached 4K/1 response, got {usage!r}")
        return dict(ttft_s=elapsed, wall_s=elapsed, decode_s=0, decode_tokens=0,
                    prompt_tokens=len(prompt), cached_tokens=cached, output_ids=[],
                    output_text=data["choices"][0]["text"],
                    prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest())

    payload = dict(model="q4-prefill", prompt=prompt, temperature=0, max_tokens=max_tokens,
                   stream=True, ignore_eos=True)
    if reference:
        payload.update(return_token_ids=True, stream_options={"include_usage": True})
        if fresh_reference_cache_salt:
            payload["cache_salt"] = uuid.uuid4().hex
    body = json.dumps(payload).encode()
    req = Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                  headers={"Content-Type": "application/json"})
    tokens, first, last, first_count, usage, finish = [], None, None, 0, None, None
    started = time.perf_counter()
    with urlopen(req, timeout=140) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            choice = (event.get("choices") or [{}])[0]
            ids = [event["token_id"]] if event.get("token_id") is not None else (choice.get("token_ids") or [])
            if ids:
                last = time.perf_counter()
                if first is None:
                    first, first_count = last, len(ids)
                tokens.extend(ids)
            usage = event.get("usage") or usage
            finish = choice.get("finish_reason") or finish
    elapsed = time.perf_counter() - started
    if first is None or len(tokens) != max_tokens:
        raise RuntimeError(f"expected {max_tokens} output IDs, got {len(tokens)}; finish={finish!r} usage={usage!r}")
    if not usage or usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != len(tokens):
        raise RuntimeError(f"unexpected / missing usage: {usage!r}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if cached:
        raise RuntimeError(f"prefix cache served {cached} tokens")
    return dict(ttft_s=first - started, wall_s=elapsed, decode_s=last - first,
                decode_tokens=len(tokens) - first_count, prompt_tokens=len(prompt), cached_tokens=cached,
                output_ids=tokens, prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--fresh-reference-cache-salt", action="store_true",
                   help="use a unique vLLM cache salt on every streaming request, including warmups")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.fresh_reference_cache_salt and (not a.reference or a.max_tokens <= 1):
        p.error("--fresh-reference-cache-salt requires --reference and streaming (--max-tokens > 1)")
    rng = random.Random(a.seed)
    out = []
    for i in range(a.warmup + a.runs):
        prompt = [rng.randrange(1000, 200000) for _ in range(4096)]
        result = call(a.port, prompt, a.max_tokens, a.reference,
                      fresh_reference_cache_salt=a.fresh_reference_cache_salt)
        print(f"{'warmup' if i < a.warmup else 'sample'} {i} {result['prompt_sha256'][:12]} "
              f"TTFT {result['ttft_s']:.4f} s; wall {result['wall_s']:.4f} s; ids {result['output_ids'][:3]}",
              flush=True)
        if i >= a.warmup:
            out.append(result)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    t = statistics.median(r["ttft_s"] for r in out)
    print(f"Median: {t:.4f} s TTFT, {4096/t:.1f} prefill tok/s ({len(out)} samples)", flush=True)


if __name__ == "__main__":
    main()
