#!/usr/bin/env python3
"""Read-only Qwen4-35B-A3B-NVFP4 checkpoint audit; Python standard library only.

Usage: python3 audit_qwen4_nvfp4_checkpoint.py CHECKPOINT_DIR [--expect-pinned]
       [--sample-group-scales]

Reads the index, headers of its referenced Safetensors shards, FP32 expert
weight_scale_2 bytes, and (only if requested) 60 small FP8 group-scale tensors.
Prints JSON to stdout; exits 1 for malformed metadata or bad expert globals.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

REV = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
PINNED = {
    "config.json": "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7",
    "hf_quant_config.json": "dacf3dea8f63a9bc102a4b87368266b19af6a5d1a15284921ce8e1f2902fe228",
    "model.safetensors.index.json": "d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c",
}
EXPERT = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(weight|weight_scale|weight_scale_2|input_scale)")
PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
WIDTH = {"BOOL": 1, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2,
         "I16": 2, "U16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8}
KV_SCALE = re.compile(
    r"(?:\.(?:_*[qkv]_scale(?:_inv)?|kv_scale(?:_inv)?|[qkv]_zero_point|kv_zero_point|prob_scale|kv_cache_scale)$"
    r"|\.(?:q|[kv]_cache|kv_cache)\.scale$|\.(?:[qkv]|qkv)_proj\.output_scale$)"
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique_json(blob):
    def object_hook(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), "duplicate JSON object key")
        return result
    return json.loads(blob, object_pairs_hook=object_hook)


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def scope(key, expert):
    if expert:
        return "routed_experts"
    if key.startswith(("model.visual.", "visual.")):
        return "vision"
    if key.startswith("mtp."):
        return "mtp"
    if key.startswith("model.language_model.layers."):
        return "text_layer_nonexpert"
    return "text_other"


def tensor_class(key):
    return re.sub(r"\.\d+(?=\.)", ".*", re.sub(r"\.shard_\d+", ".shard_*", key))


def tally_scales(blob):
    hist = Counter(blob)
    return dict(tensors=1, bytes=len(blob), zeros=hist[0], subnormals=sum(hist[i] for i in range(1, 8)),
                invalid=sum(hist[i] for i in range(0x7F, 256)))


def audit(metadata, open_shard, *, expect_pinned=False, sample_group_scales=False):
    digests = {name: sha256(blob) for name, blob in metadata.items()}
    if expect_pinned:
        check(digests == PINNED, f"metadata hash mismatch for pinned revision {REV}: {digests}")
    config = unique_json(metadata["config.json"])
    text = config.get("text_config", config)
    h, inter, num_layers, num_experts = (text[key] for key in (
        "hidden_size", "moe_intermediate_size", "num_hidden_layers", "num_experts",
    ))
    check(h > 0 and inter > 0 and h % 16 == inter % 16 == 0, "group-16 expert dimensions are invalid")
    index = unique_json(metadata["model.safetensors.index.json"])["weight_map"]
    check(isinstance(index, dict) and index, "expected a nonempty Safetensors index")
    quant = config.get("quantization_config", {}).get("quantized_layers", {})
    sidecar = unique_json(metadata["hf_quant_config.json"])["quantization"] if "hf_quant_config.json" in metadata else {}
    if "quantized_layers" in sidecar:
        check(quant == sidecar["quantized_layers"], "config.json and hf_quant_config.json disagree on quantized layers")
    for layer in range(num_layers):
        recipe = quant.get(f"model.language_model.layers.{layer}.mlp.experts", {})
        check((recipe.get("quant_algo"), recipe.get("group_size")) == ("NVFP4", 16), f"layer {layer} is not group-16 NVFP4")

    seen, types, categories, classes = set(), Counter(), {}, Counter()
    globals_, shards, kv_scales, other_low_precision, offsets = {}, {}, [], [], Counter()
    group_samples = Counter()
    for shard in sorted(set(index.values())):
        relative = Path(shard)
        check(relative.parts and not relative.is_absolute() and ".." not in relative.parts, f"invalid index shard {shard!r}")
        with open_shard(shard) as (size, read_at):
            (n,) = struct.unpack("<Q", read_at(0, 8))
            check(0 < n <= 100_000_000 and n + 8 <= size, f"invalid header size in {shard}")
            raw = read_at(8, n)
            check(len(raw) == n, f"short Safetensors header in {shard}")
            header = unique_json(raw)
            header.pop("__metadata__", None)
            shards[shard] = dict(tensors=len(header), header_sha256=sha256(raw))
            scalar_reads, sample_reads, ranges = [], [], []
            for key, entry in header.items():
                check(index.get(key) == shard and key not in seen, f"not indexed exactly once in {shard}: {key}")
                seen.add(key)
                dtype, shape = entry["dtype"], tuple(entry["shape"])
                a, b = entry["data_offsets"]
                check(all(type(dim) is int and dim >= 0 for dim in shape), f"invalid tensor shape for {key}")
                check(0 <= a <= b <= size - 8 - n and b - a == math.prod(shape) * WIDTH[dtype],
                      f"inconsistent dtype/shape/byte offsets for {key}")
                ranges.append((a, b))
                match = EXPERT.fullmatch(key)
                types[dtype] += 1
                categories.setdefault(scope(key, match), Counter())[dtype] += 1
                classes[tensor_class(key), dtype, shape] += 1
                if KV_SCALE.search(key):
                    kv_scales.append(key)
                if not match:
                    if key.endswith(".weight") and WIDTH[dtype] == 1 and not key.startswith(PLE + ".shard_"):
                        other_low_precision.append(key)
                    continue
                layer, expert, projection, suffix = match.groups()
                layer, expert = int(layer), int(expert)
                check(0 <= layer < num_layers and 0 <= expert < num_experts, f"expert outside config: {key}")
                out_dim, in_dim = (h, inter) if projection == "down" else (inter, h)
                expected = ("U8", (out_dim, in_dim // 2)) if suffix == "weight" else (
                    ("F8_E4M3", (out_dim, in_dim // 16)) if suffix == "weight_scale" else ("F32", shape)
                )
                check((dtype, shape) == expected and (dtype != "F32" or shape in ((), (1,))),
                      f"unexpected Qwen4 ModelOpt projection layout for {key}: {dtype} {shape}")
                offsets[layer, expert, projection, suffix] += 1
                if suffix == "weight_scale_2":
                    scalar_reads.append((a, (layer, expert, projection)))
                elif (sample_group_scales and suffix == "weight_scale" and layer in (0, 9, 12, 20, 39)
                      and expert in (0, 1, 17, 255)):
                    sample_reads.append((a, b))
            cursor = 0
            for a, b in sorted(ranges):
                check(a == cursor, f"tensor data has a gap or overlap in {shard}: {a} vs {cursor}")
                cursor = b
            check(cursor == size - 8 - n, f"unexpected data section size in {shard}")
            # On the pinned checkpoint the globals of each shard are clustered.
            # Limit co-reads to one MiB, otherwise use each exact four-byte range.
            if scalar_reads:
                lo = min(a for a, _ in scalar_reads)
                hi = max(a for a, _ in scalar_reads) + 4
                window = read_at(8 + n + lo, hi - lo) if hi - lo <= 1 << 20 else None
                for a, key in scalar_reads:
                    code = struct.unpack_from("<I", window, a - lo)[0] if window is not None else struct.unpack("<I", read_at(8 + n + a, 4))[0]
                    globals_[key] = code
            for a, b in sample_reads:
                group_samples.update(tally_scales(read_at(8 + n + a, b - a)))

    check(seen == index.keys(), f"{len(index.keys() - seen)} indexed tensors missing from their shards")
    check(len(offsets) == num_layers * num_experts * 3 * 4 and set(offsets.values()) == {1},
          "incomplete or duplicate routed expert projection entries")
    check(len(globals_) == num_layers * num_experts * 3, "incomplete routed expert globals")
    unequal = [(layer, expert) for layer in range(num_layers) for expert in range(num_experts)
               if globals_[layer, expert, "gate"] != globals_[layer, expert, "up"]]
    invalid = []
    for key, bits in globals_.items():
        value, = struct.unpack("<f", struct.pack("<I", bits))
        if not math.isfinite(value) or not 0 < value <= 3.4028234663852886e38 / 128:
            invalid.append(key)
    if expect_pinned:
        check(len(shards) == 11 and len(index) == 124267, "pinned checkpoint header totals differ")
        check(not kv_scales and not other_low_precision, "unexpected nonexpert low-precision weights or serialized KV scales")
        check(classes[tensor_class(PLE + ".shard_0.weight"), "F8_E4M3", (1250028, 128)] == 128
              and classes[tensor_class(PLE + ".weight_scale"), "F32", (1,)] == 1, "pinned PLE layout differs")
    return dict(
        metadata_sha256=digests, index_tensors=len(index), header_tensors=len(seen), shards=shards,
        geometry=dict(hidden=h, intermediate=inter, layers=num_layers, experts=num_experts),
        dtypes=types, dtypes_by_scope=categories,
        quantized_layers=Counter(re.sub(r"\.\d+(?=\.)", ".*", key) + ":" + recipe["quant_algo"]
                                 for key, recipe in quant.items()),
        serialized_kv_scale_keys=sorted(kv_scales), other_low_precision_weight_keys=sorted(other_low_precision),
        kv_cache_quant_algo=sidecar.get("kv_cache_quant_algo"),
        expert_globals=dict(count=len(globals_), gate_up_pairs=num_layers * num_experts,
                            unequal_gate_up_pairs=len(unequal), invalid_or_nonpositive=len(invalid),
                            unequal_examples=unequal[:10], invalid_examples=invalid[:10]),
        sampled_e4m3_scales=dict(group_samples) if sample_group_scales else None,
        tensor_classes=[dict(key=key, dtype=dtype, shape=shape, n=count)
                        for (key, dtype, shape), count in sorted(classes.items())],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--expect-pinned", action="store_true", help=f"verify expected hashes, counts and layout for {REV}")
    parser.add_argument("--sample-group-scales", action="store_true", help="sample layers 0/9/12/20/39, experts 0/1/17/255, three projections")
    args = parser.parse_args()

    @contextmanager
    def open_shard(name):
        with (args.checkpoint_dir / name).open("rb") as stream:
            fd = stream.fileno()
            yield os.fstat(fd).st_size, lambda start, length: os.pread(fd, length, start)

    try:
        metadata = {key: (args.checkpoint_dir / key).read_bytes() for key in PINNED
                    if key != "hf_quant_config.json" or (args.checkpoint_dir / key).is_file()}
        report = audit(metadata, open_shard, expect_pinned=args.expect_pinned,
                       sample_group_scales=args.sample_group_scales)
    except (OSError, KeyError, ValueError, TypeError, struct.error) as exc:
        print(f"Checkpoint audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    globals_ = report["expert_globals"]
    return int(bool(globals_["unequal_gate_up_pairs"] or globals_["invalid_or_nonpositive"]))


if __name__ == "__main__":
    sys.exit(main())
