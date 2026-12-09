"""Text configuration for Qwen3.8-Flash-Next and Qwen4-35B-A3B.

Parse Hugging Face checkpoint metadata without requiring a Transformers version
that knows the architecture. The vision tower and MTP of the formal release are
not part of the supported text runtime.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


_QWEN4_MOE_TYPES = {"qwen4_moe", "qwen4_moe_text"}
_QWEN4_MOE_ARCHITECTURES = {"qwen4moeforconditionalgeneration", "qwen4moeforcausallm"}
# <|im_end|> stops chat generation, but is NOT the model's n-gram reset token.
_QWEN4_MOE_CHAT_EOS = 248046


def is_qwen4_moe_config(raw: Mapping[str, Any]) -> bool:
    """Recognize the formal release's wrapper and language-tower spellings."""
    if str(raw.get("model_type") or "").lower() in _QWEN4_MOE_TYPES:
        return True
    architectures = raw.get("architectures")
    if isinstance(architectures, (list, tuple)) and any(
        str(name).lower() in _QWEN4_MOE_ARCHITECTURES for name in architectures
    ):
        return True
    text = raw.get("text_config")
    return isinstance(text, Mapping) and is_qwen4_moe_config(text)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    """`count`-th prime strictly greater than `start` (matches upstream)."""
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


@dataclass
class Qwen4ExpTextConfig:
    # Core transformer geometry
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention_bias: bool = False
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False

    # Per-layer attention flavour: "linear_attention" or "qwen_sparse_attention".
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4

    # GatedDeltaNet (linear attention) layers
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    output_gate_type: str | None = "sigmoid"

    # Hyper-connections (4 parallel residual streams)
    hc_count: int = 4
    hc_lowrank: int = 320

    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True

    # QSA indexer on full-attention layers
    indexer_n_heads: int | None = 4
    indexer_kv_heads: int | None = 1
    indexer_head_dim: int | None = 128
    indexer_budget: int | None = 2048
    indexer_compress_ratio: int | None = 4

    # PLE hashed n-gram embeddings
    ple_layer_ids: list[int] = field(default_factory=list)
    ple_embed_dim: int = 2560
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    seed: int = 1234

    # RoPE
    rope_theta: float = 1e7
    partial_rotary_factor: float = 0.25
    mrope_section: list[int] = field(default_factory=lambda: [11, 11, 10])
    mrope_interleaved: bool = True

    # Tokens
    bos_token_id: int = 248044
    eos_token_id: list[int] = field(default_factory=lambda: [248044])
    pad_token_id: int | None = None

    # MTP draft head (one extra layer). Parsed from the `mtp` block of the checkpoint's text config;
    # nothing is built from it unless the runtime is asked for the head.
    mtp_num_hidden_layers: int = 1
    mtp_rope_theta: float = 1e7
    #: The draft layer's attention flavour, in the checkpoint's own vocabulary ("full_attention"
    #: means the QSA path). Independent of `layer_types`, which belongs to the main stack -- on this
    #: checkpoint layer 0 of the main stack is a GatedDeltaNet layer and the MTP layer is not.
    mtp_layer_types: list[str] = field(default_factory=lambda: ["qwen_sparse_attention"])
    #: "hybrid" in the checkpoint: the head is one decoder layer, not a dense stack.
    mtp_hybrid: bool = True
    #: Which backbone layer's hidden state the head reads, or None for the last one. Kept because
    #: the checkpoint states it explicitly and a different value would quietly change what the head
    #: conditions on.
    mtp_use_hidden_state_from_layer: int | None = None

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = [
                "linear_attention" if (i + 1) % self.full_attention_interval else "qwen_sparse_attention"
                for i in range(self.num_hidden_layers)
            ]
        # The shipped checkpoint labels indexer layers "full_attention"; upstream
        # renames them so the QSA path is explicit.
        self.layer_types = [
            "qwen_sparse_attention" if t == "full_attention" else t for t in self.layer_types
        ]
        self.ple_layer_ids = sorted(set(self.ple_layer_ids))
        if isinstance(self.eos_token_id, int):
            self.eos_token_id = [self.eos_token_id]

    # -- derived geometry -------------------------------------------------

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def key_dim(self) -> int:
        return self.linear_key_head_dim * self.linear_num_key_heads

    @property
    def value_dim(self) -> int:
        return self.linear_value_head_dim * self.linear_num_value_heads

    @property
    def conv_dim(self) -> int:
        return self.key_dim * 2 + self.value_dim

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def primary_eos_token_id(self) -> int:
        return self.eos_token_id[0]

    def is_linear_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "linear_attention"

    def ple_layer_index(self, layer_idx: int) -> int | None:
        """Position of `layer_idx` in the PLE layer list, or None.

        `ple_layer_ids` is one-indexed in the checkpoint config.
        """
        one_indexed = layer_idx + 1
        if one_indexed in self.ple_layer_ids:
            return self.ple_layer_ids.index(one_indexed)
        return None

    def ngram_head_vocab_sizes(self, ple_layer_index: int) -> tuple[list[int], list[int], int]:
        """Per-head hashed vocab sizes/offsets for one PLE layer.

        Each head gets a distinct prime above `ngram_vocab_size_base`, indexed
        globally across PLE layers so tables never collide.  Returns
        (sizes, offsets, padded_total).
        """
        sizes: list[int] = []
        offsets: list[int] = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        divisor = self.make_ngram_vocab_size_divisible_by
        padded = math.ceil(total / divisor) * divisor
        return sizes, offsets, padded

    @classmethod
    def from_dict(cls, raw: dict, *, formal: bool = False) -> "Qwen4ExpTextConfig":
        formal = formal or is_qwen4_moe_config(raw)
        rope = raw.get("rope_parameters") or {}
        mtp = raw.get("mtp") or {}
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in raw.items() if k in known}
        if formal:
            # The original HF serialization calls QSA `full_attention`; current
            # Transformers config serialization can call the very same layers
            # `indexed_attention`. Only the formal release needs the latter alias.
            if kwargs.get("layer_types"):
                kwargs["layer_types"] = [
                    "qwen_sparse_attention" if t == "indexed_attention" else t
                    for t in kwargs["layer_types"]
                ]
            # Upstream falls back to the model's activation for an absent/null gate.
            # Keep the historical checkpoint's default sigmoid unchanged.
            kwargs.setdefault("output_gate_type", None)
            if kwargs.get("ple_embed_dim") is None and "hidden_size" in kwargs:
                kwargs["ple_embed_dim"] = kwargs["hidden_size"]
        kwargs["rope_theta"] = float(rope.get("rope_theta", raw.get("rope_theta", 1e7)))
        kwargs["partial_rotary_factor"] = float(
            rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.25))
        )
        if "mrope_section" in rope:
            kwargs["mrope_section"] = list(rope["mrope_section"])
        kwargs["mrope_interleaved"] = bool(rope.get("mrope_interleaved", True))
        if "rope_theta" in mtp:
            kwargs["mtp_rope_theta"] = float(mtp["rope_theta"])
        if mtp.get("layer_types"):
            # Same rename as the main stack: the checkpoint calls the QSA layers "full_attention".
            kwargs["mtp_layer_types"] = [
                "qwen_sparse_attention" if t == "full_attention" else t for t in mtp["layer_types"]
            ]
        if "num_hidden_layers" in mtp:
            kwargs["mtp_num_hidden_layers"] = int(mtp["num_hidden_layers"])
        if "hybrid" in mtp:
            kwargs["mtp_hybrid"] = bool(mtp["hybrid"])
        if "mtp_use_hidden_state_from_layer" in mtp:
            kwargs["mtp_use_hidden_state_from_layer"] = mtp["mtp_use_hidden_state_from_layer"]
        config = cls(**kwargs)
        if formal:
            config._validate_qwen4_moe(rope)
        return config

    def _validate_qwen4_moe(self, rope: dict) -> None:
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Qwen4-35B-A3B text runtime requires default RoPE")
        if self.attention_bias or self.hidden_act != "silu":
            raise ValueError("Qwen4-35B-A3B text runtime requires bias-free attention and SiLU")
        if self.output_gate_type not in (None, "sigmoid", "silu"):
            raise ValueError(f"unsupported Qwen4 output gate: {self.output_gate_type!r}")
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {
            "linear_attention", "qwen_sparse_attention"
        }:
            raise ValueError("Qwen4 layer_types must name one supported attention type per layer")
        if "qwen_sparse_attention" in self.layer_types and (
            self.indexer_kv_heads != 1
            or not all(
                value is not None and value > 0
                for value in (
                    self.indexer_n_heads, self.indexer_head_dim,
                    self.indexer_budget, self.indexer_compress_ratio,
                )
            )
            or self.indexer_budget % self.indexer_compress_ratio
            or not 0 < self.rotary_dim <= self.indexer_head_dim
        ):
            raise ValueError("unsupported Qwen4 QSA indexer geometry")
        if self.ple_layer_ids:
            if any(not 0 < i <= self.num_hidden_layers or not self.is_linear_layer(i - 1)
                   for i in self.ple_layer_ids):
                raise ValueError("Qwen4 ple_layer_ids must name one-indexed GatedDeltaNet layers")
            if (not self.eos_token_id or self.ngram_heads <= 0 or self.ple_embed_dim <= 0
                    or self.ple_embed_dim % self.ngram_heads
                    or self.make_ngram_vocab_size_divisible_by <= 0 or self.split_ngram_parts <= 0):
                raise ValueError("unsupported Qwen4 PLE geometry or missing PLE EOS token")


@dataclass(frozen=True)
class FP8QuantSpec:
    """Block-scaled FP8 weight layout declared by `quantization_config`.

    Both FP8 releases quantize the routed experts and the PLE n-gram table;
    dense projections, norms, the router, lm_head and text embeddings stay BF16.
    Two scale granularities appear:

    * routed experts — one `weight_scale_inv` per `block_size` tile, shaped
      `[ceil(out/128), ceil(in/128)]` (FP32 in the formal Qwen4-35B-A3B release).
    * PLE n-gram table — a single scalar `weight_scale` shared by all 128 shards.

    Both are *multipliers*: `value = code.to(f32) * scale`.
    """

    method: str = "fp8"
    activation_scheme: str = "dynamic"
    block_size: tuple[int, int] = (128, 128)
    weight_per_tensor: bool = False
    skip_modules: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict | None) -> "FP8QuantSpec | None":
        if not raw or str(raw.get("quant_method", "")).lower() != "fp8":
            return None
        block = raw.get("weight_block_size") or [128, 128]
        return cls(
            method="fp8",
            activation_scheme=str(raw.get("activation_scheme", "dynamic")),
            block_size=(int(block[0]), int(block[1])),
            weight_per_tensor=bool(raw.get("weight_per_tensor", False)),
            skip_modules=tuple(raw.get("modules_to_not_convert") or ()),
        )

    def skips(self, name: str) -> bool:
        """True when `name` is excluded from quantization by the config."""
        stripped = name[: -len(".weight")] if name.endswith(".weight") else name
        return stripped in self.skip_modules


@dataclass
class Qwen4ExpConfig:
    text_config: Qwen4ExpTextConfig
    architecture: str = "qwen4_exp"
    # Quantization metadata lives at the root of the multimodal config, not in
    # `text_config`.  Keep it optional so the original BF16 checkpoint follows
    # the unchanged path.
    quantization: dict | None = None
    image_token_id: int | None = None
    video_token_id: int | None = None
    vision_start_token_id: int | None = None
    vision_end_token_id: int | None = None
    tie_word_embeddings: bool = False
    raw: dict = field(default_factory=dict)
    _generation_eos_token_ids: tuple[int, ...] | None = field(default=None, repr=False)

    @property
    def is_qwen4_moe(self) -> bool:
        """The formal release, distinct from the historical `qwen4_exp` checkpoints."""
        return is_qwen4_moe_config(self.raw) or self.architecture.lower() in (
            _QWEN4_MOE_TYPES | _QWEN4_MOE_ARCHITECTURES
        )

    @property
    def generation_eos_token_ids(self) -> tuple[int, ...]:
        """Stopping IDs; the text config's primary EOS still defines PLE boundaries."""
        if self._generation_eos_token_ids is not None:
            return self._generation_eos_token_ids
        model_eos = tuple(self.text_config.eos_token_id or ())
        if self.is_qwen4_moe:
            return tuple(dict.fromkeys((_QWEN4_MOE_CHAT_EOS, *model_eos)))
        return model_eos

    @classmethod
    def from_dict(cls, raw: dict) -> "Qwen4ExpConfig":
        text_raw = raw.get("text_config", raw)
        formal = is_qwen4_moe_config(raw)
        default_architecture = "qwen4_moe" if formal else "qwen4_exp"
        return cls(
            text_config=Qwen4ExpTextConfig.from_dict(text_raw, formal=formal),
            architecture=(raw.get("architectures") or [default_architecture])[0],
            quantization=raw.get("quantization_config"),
            image_token_id=raw.get("image_token_id"),
            video_token_id=raw.get("video_token_id"),
            vision_start_token_id=raw.get("vision_start_token_id"),
            vision_end_token_id=raw.get("vision_end_token_id"),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            raw=raw,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "Qwen4ExpConfig":
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            config = cls.from_dict(json.load(f))
        if config.is_qwen4_moe:
            path = os.path.join(model_dir, "generation_config.json")
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    ids = json.load(f).get("eos_token_id")
                if ids is not None:
                    if type(ids) is int:
                        ids = [ids]
                    if not isinstance(ids, list) or not ids or not all(
                        type(token) is int and 0 <= token < config.text_config.vocab_size for token in ids
                    ):
                        raise ValueError("invalid Qwen4 eos_token_id in generation_config.json")
                    config._generation_eos_token_ids = tuple(dict.fromkeys(ids))
        return config

    @property
    def fp8(self) -> FP8QuantSpec | None:
        """FP8 layout spec, or None for an unquantized checkpoint."""
        return FP8QuantSpec.from_dict(self.quantization)

    @property
    def is_fp8(self) -> bool:
        """Whether the root config declares block-scaled FP8 weights."""
        return self.fp8 is not None

    @property
    def weight_block_size(self) -> tuple[int, int]:
        """Block geometry used by FP8 weights (128x128 by default)."""
        spec = self.fp8
        return spec.block_size if spec is not None else (128, 128)
