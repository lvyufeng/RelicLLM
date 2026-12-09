"""Send natural-language prompts to a running server and return generated text.

The paired prefill study used random token IDs, which say nothing about whether a
configuration still answers ordinary questions. This client sends real text and
records both the generated IDs and the decoded text, so the answer can be read.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


PROMPTS = [
    ("zh-geography", "请用三句话介绍中国的地理位置。"),
    ("en-arithmetic", "What is 17 multiplied by 24? Answer with the number and one short sentence."),
    ("zh-reasoning", "小明有 12 个苹果，给了小红 5 个，又买了 8 个。现在小明有几个苹果？请一步步说明。"),
    ("en-code", "Write a Python function that returns the n-th Fibonacci number. Only the code."),
    ("zh-summary", "用一句话概括这段话：人工智能的发展依赖于算力、数据和算法三者的共同进步，缺一不可。"),
    ("en-explain", "Explain in two sentences why the sky appears blue."),
    ("zh-translate", "把这句话翻译成英文：今天天气很好，我们去公园散步吧。"),
    ("en-list", "List three prime numbers greater than 100."),
]


def call(port: int, prompt: str, max_tokens: int) -> dict:
    payload = dict(model="q4-prefill", prompt=prompt, temperature=0, max_tokens=max_tokens,
                   stream=False, ignore_eos=False)
    req = Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urlopen(req, timeout=600) as response:
        data = json.load(response)
    elapsed = time.perf_counter() - started
    usage = data["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return dict(wall_s=elapsed, prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"], cached_tokens=cached,
                text=data["choices"][0]["text"], finish_reason=data["choices"][0].get("finish_reason"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    results = []
    for name, prompt in PROMPTS:
        r = call(a.port, prompt, a.max_tokens)
        r.update(name=name, prompt=prompt)
        results.append(r)
        print(f"--- {name}  ({r['prompt_tokens']} -> {r['completion_tokens']} tokens, "
              f"cached {r['cached_tokens']}, {r['wall_s']:.2f} s, finish {r['finish_reason']})", flush=True)
        print(r["text"], flush=True)
    a.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
