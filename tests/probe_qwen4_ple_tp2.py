"""Untimed real-checkpoint TP2 PLE byte check, not a generation benchmark.

Launch with torchrun --standalone --nproc-per-node=2 on an isolated SM75 pair.
Each process pins its half of the PLE table. The diagnostic intentionally reads
results back after each slice; these synchronizations are not in the serving path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist

from relicllm.models.qwen4_exp.config import Qwen4ExpConfig
from relicllm.models.qwen4_exp.layers import NGramHasher
from relicllm.models.qwen4_exp.ple_prefetch import PinnedPLEPrefill
from relicllm.models.qwen4_exp.weights import HostNGramTable, Qwen4ExpCheckpoint


def _digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _prompts(eos):
    gen = random.Random(327166)
    for i in range(4):
        ids = [gen.randrange(1000, 200000) for _ in range(4096)]
        if i:
            yield ids, [2048, 64, 1984], "4k128-prompt-" + str(i)
    ids = list(range(128))
    ids[63:65] = [eos, eos]
    yield ids, [64, 64], "boundary-eos"


@torch.inference_mode()
def verify(root: str, rank: int, device: torch.device):
    config = Qwen4ExpConfig.from_pretrained(root).text_config
    assert config.num_hidden_layers == 40 and config.hidden_size == 2048
    assert len(config.ple_layer_ids) == 1 and config.split_ngram_parts == 128
    checkpoint = Qwen4ExpCheckpoint(root)
    layer_idx = config.ple_layer_ids[0] - 1
    keys = checkpoint.ngram_shard_keys(layer_idx)
    table = HostNGramTable([checkpoint.store.view(k) for k in keys], device=device,
                           dtype=torch.float16, scale=checkpoint.ngram_scale(layer_idx))
    hasher = NGramHasher(config, 0, device)
    reduced_bytes = []

    def reduce_codes(t):
        assert t.dtype is torch.int8 and t.is_contiguous()
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        reduced_bytes.append(t.view(torch.uint8))
        return t

    owner = PinnedPLEPrefill(table, hasher, rank=rank, world_size=2, device=device, all_reduce=reduce_codes)
    assert owner.pinned_bytes == 10_240_229_376
    spans_checked = []
    tail = hasher.context_len
    zero_counts = dict(hash_id_mismatches=0, local_raw_byte_mismatches=0,
                       reduced_raw_byte_mismatches=0, embedding_half_bit_mismatches=0)
    for prompt, spans, label in _prompts(hasher.eos_token_id):
        tokens = torch.tensor([prompt], dtype=torch.long)
        prompt_sha = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        pos = 0
        for n in spans:
            history = tokens[:, max(0, pos - tail):pos + n]
            pending = owner.start([history], [n])
            # Inspect local output *before* the in-place collective, not after a
            # clone on an unordered stream. These reads are diagnostics only.
            current = torch.cuda.current_stream(device)
            current.wait_event(pending._ready)
            raw_local = pending._codes.cpu()
            row_ids = hasher.row_ids(history, n)
            expected_ids = row_ids[0]
            host_codes = torch.empty(expected_ids.numel(), table.head_dim, dtype=torch.uint8)
            table._gather_into(expected_ids.flatten(), host_codes)
            host_codes = host_codes.view(n, config.ngram_heads, table.head_dim)
            owned = (owner._vocab_start <= expected_ids) & (expected_ids < owner._vocab_end)
            expected_local = torch.where(owned.unsqueeze(-1), host_codes, 0)
            got_embeddings = owner.finish(pending)
            got_raw = reduced_bytes.pop().cpu()
            reference_embeddings = table(row_ids).flatten(-2)
            counts = {
                "hash_id_mismatches": int((pending._ids.cpu() != expected_ids).sum()),
                "local_raw_byte_mismatches": int((raw_local != expected_local).sum()),
                "reduced_raw_byte_mismatches": int((got_raw != host_codes).sum()),
                "embedding_half_bit_mismatches": int((got_embeddings.view(torch.int16)
                                                      != reference_embeddings.view(torch.int16)).sum()),
            }
            spans_checked.append({"label": label, "prompt_sha256": prompt_sha, "pos": pos, "rows": n,
                                  "owner_rows": int(owned.sum()), "checked_ids": expected_ids.numel(),
                                  "checked_raw_bytes": host_codes.numel(), "checked_fp16_values": got_embeddings.numel(),
                                  **counts, "codes_sha256": _digest(got_raw),
                                  "embedding_sha256": _digest(got_embeddings)})
            for key, value in counts.items():
                zero_counts[key] += value
            pos += n
        assert pos == len(prompt)
    return {"rank": rank, "logical_pinned_table_bytes": owner.pinned_bytes,
            "totals": zero_counts, "spans": spans_checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        parser.error("requires torchrun with two local ranks on an isolated SM75 pair")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (7, 5):
        raise RuntimeError("real-checkpoint probe requires SM75")
    dist.init_process_group("nccl")
    try:
        report = verify(args.model, rank, device)
        # NCCL object collectives use an implementation-private in-place update.
        # Keep this outside inference_mode and the numerical checks above.
        reports = [None, None]
        dist.all_gather_object(reports, report)
        ok = (all(not any(r["totals"].values()) for r in reports)
              and all(a["codes_sha256"] == b["codes_sha256"]
                      and a["embedding_sha256"] == b["embedding_sha256"]
                      and a["checked_ids"] == a["owner_rows"] + b["owner_rows"]
                      for a, b in zip(reports[0]["spans"], reports[1]["spans"], strict=True)))
        if rank == 0:
            result = {"schema": "qwen4-sm75-tp2-ple-checkpoint-bytecheck-v1", "ok": ok,
                      "workload": "untimed lookup validation; no logits or generation", "ranks": reports}
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"Exact PLE row / byte / FP16 checks: {ok}; slices per rank: {len(report['spans'])}", flush=True)
        if not ok:
            raise RuntimeError("real-checkpoint PLE mismatch; inspect the saved counts")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
