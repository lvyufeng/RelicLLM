"""Build a real natural-language long prompt from a novel on this host.

The paired prefill study used random token IDs. This builds prompts from actual prose so
the question "does the configuration still generate ordinary text" can be asked at the
4,096-token length where the 4,300 tok/s configuration is actually engaged: shorter
prompts never reach the resident prefill path at all.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


NOVEL = Path(os.environ.get("NOVEL_TXT", "novel.txt"))

TASKS = [
    ("continue", "请接着上面的内容继续往下写，大约一百五十字。"),
    ("summary", "请用三句话概括上面这段文字讲了什么。"),
    ("question", "根据上面的内容回答：主人公是谁？他经历了什么？"),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--target-tokens", type=int, default=4096)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    text = NOVEL.read_text(encoding="utf-8", errors="replace")
    # Skip the site's download banner and the synopsis; start in the body text.
    start = text.find("正文")
    if start > 0:
        text = text[start:]
    body = text.replace("　", "").strip()

    # Grow the excerpt until the instruction plus context reaches the target length.
    instruction = TASKS[0][1]
    lo, hi = 2000, len(body)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        excerpt = body[:mid]
        prompt = f"{excerpt}\n\n{instruction}"
        n = len(tok(prompt, add_special_tokens=False)["input_ids"])
        if n <= a.target_tokens:
            best = (mid, n, prompt)
            lo = mid + 1
        else:
            hi = mid - 1
    assert best is not None, "could not build a prompt within the target length"
    chars, n_tokens, prompt = best

    prompts = []
    for name, instruction in TASKS:
        text_prompt = f"{body[:chars]}\n\n{instruction}"
        ids = tok(text_prompt, add_special_tokens=False)["input_ids"]
        prompts.append({
            "name": name, "instruction": instruction,
            "prompt_tokens": len(ids),
            "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "prompt": text_prompt,
        })
    a.out.write_text(json.dumps({
        "source": str(NOVEL), "excerpt_chars": chars,
        "note": "Real prose, not random token IDs. Prompt length is the tokenized length "
                "the server will see, so the 4,096-token resident prefill path is engaged.",
        "prompts": prompts,
    }, indent=2, ensure_ascii=False) + "\n")
    for entry in prompts:
        print(f"{entry['name']:10s} {entry['prompt_tokens']:5d} tokens  sha {entry['prompt_sha256'][:12]}")
    print(f"excerpt: {chars} chars -> wrote {a.out}")


if __name__ == "__main__":
    main()
