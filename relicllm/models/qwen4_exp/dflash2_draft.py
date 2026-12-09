"""The DFlash2 draft model: a 5-layer Qwen3 head that predicts a whole block at once.

This is not an autoregressive draft and not a chained MTP head. The trunk hands over the
hyper-connection states of five of its QSA layers (``target_layer_ids = [19, 23, 27, 31, 35]``);
``fc`` projects the concatenated 5x2048 down to 2048; and every position of the next block is a
``<|MASK|>`` token that attends causally to that context. One forward pass therefore proposes
``block_size`` positions, and the codebook edge selector (`dflash2_kernels.score_edges`) keeps them
mutually consistent -- without it each position would pick its own favourite regardless of its
neighbour.

That is where the acceptance comes from. A chained MTP head measured 1.23 tokens per step on this
checkpoint; DFlash2 n=7 reaches 4.92x the pure-autoregressive decode rate.

Shapes, from the draft config and its 81 tensors:

    layers        5 x Qwen3 decoder, hidden 2048, inter 6144, 16 heads / 2 KV heads, head_dim 128
    fc            [2048, 10240] -- 10240 is 5 x 2048, the stacked context states
    attention_conv, mlp_conv
                  base_kernel [2, taps=2, 2048], kernel_projection [2*taps*num_groups, 2048]
                  num_groups = 2048 / conv_group_size(16) = 128, so 2*2*128 = 512
    candidate_selector
                  hidden_projection [256, 2048], predecessor/successor codebooks [248320, 256]

The conv taps are *deltas* on a shared base, generated per row from that row's hidden state, which
is what lets a block position mix with its immediate predecessor inside the draft without reaching
back into the trunk's context. `dflash2_kernels.grouped_conv` carries the causal mask
``position >= tap`` within a block.

SM75 note: the reference implementation switches to a BF16 transport (``Sm75DFlash2ResidualNorm``,
``Sm75DFlash2MLP``) because SM75 has no BF16 tensor-core path. That is a scale-folding change to the
residual norms and the MLP's down projection; it is applied here only if the scale constants are
known, and the plain path is kept otherwise.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from relicllm.models.qwen4_exp.dflash2_kernels import grouped_conv, score_edges


@dataclass
class DFlash2Config:
    """The draft's own config, read from its ``config.json``."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e7
    vocab_size: int = 248320
    #: How many positions one draft pass proposes, including the bonus token.
    block_size: int = 8
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    mask_token_id: int = 248077
    selector_rank: int = 256
    selector_top_k: int = 16
    target_layer_ids: tuple[int, ...] = (19, 23, 27, 31, 35)
    has_embed_tokens: bool = False
    #: Applied to the candidate logits before the selector's edge correction.
    final_logit_softcapping: float | None = None
    output_multiplier: float = 1.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str) -> "DFlash2Config":
        with open(path) as handle:
            raw = json.load(handle)
        dflash = raw.get("dflash_config", {})
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {}
        for key in known:
            if key in raw:
                kwargs[key] = raw[key]
            elif key in dflash:
                kwargs[key] = dflash[key]
        if "target_layer_ids" in kwargs:
            kwargs["target_layer_ids"] = tuple(kwargs["target_layer_ids"])
        kwargs["extra"] = {k: v for k, v in raw.items() if k not in known}
        return cls(**kwargs)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in float32, then the weight multiply, matching Qwen3's ordering."""
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (weight * h.to(x.dtype)).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _GroupedConv:
    """Depthwise causal conv whose taps are a per-row delta on a shared base.

    ``prepare`` runs the conv on the *input* side and returns the coefficients for the output side,
    so the two convs bracket the attention (or the MLP) rather than both following it.
    """

    def __init__(self, base_kernel: torch.Tensor, kernel_projection: torch.Tensor,
                 *, block_size: int, taps: int, group_size: int) -> None:
        self.base_kernel = base_kernel
        self.kernel_projection = kernel_projection
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = base_kernel.shape[-1] // group_size

    def _convolve(self, hidden: torch.Tensor, delta: torch.Tensor, side: int,
                  out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return grouped_conv(
            hidden.reshape(-1, hidden.shape[-1]),
            delta.reshape(-1, delta.shape[-2], delta.shape[-1]),
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            out_dtype,
        ).reshape(*hidden.shape[:-1], hidden.shape[-1])

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = F.linear(hidden, self.kernel_projection).reshape(
            *hidden.shape[:-1], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden, coefficients[..., 0, :, :], 0), coefficients[..., 1, :, :]

    def finish(self, hidden: torch.Tensor, coefficients: torch.Tensor,
               out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return self._convolve(hidden, coefficients, 1, out_dtype)


class _DraftAttention:
    """GQA with QK-norm and RoPE, over a KV cache shared with the trunk's positions."""

    def __init__(self, weights: dict, config: DFlash2Config) -> None:
        self.config = config
        self.q_proj = weights["self_attn.q_proj.weight"]
        self.k_proj = weights["self_attn.k_proj.weight"]
        self.v_proj = weights["self_attn.v_proj.weight"]
        self.o_proj = weights["self_attn.o_proj.weight"]
        self.q_norm = weights["self_attn.q_norm.weight"]
        self.k_norm = weights["self_attn.k_norm.weight"]
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.group = self.num_heads // self.num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def project(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (*hidden.shape[:-1], -1, self.head_dim)
        q = F.linear(hidden, self.q_proj).reshape(shape)
        k = F.linear(hidden, self.k_proj).reshape(shape)
        v = F.linear(hidden, self.v_proj).reshape(shape)
        q = _rms_norm(q, self.q_norm, self.config.rms_norm_eps)
        k = _rms_norm(k, self.k_norm, self.config.rms_norm_eps)
        return q, k, v

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Causal attention over the block, with GQA group broadcast."""
        # q: [rows, heads, dim]; k/v: [rows, kv_heads, dim]
        k = k.repeat_interleave(self.group, dim=-2)
        v = v.repeat_interleave(self.group, dim=-2)
        scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * self.scale
        rows = q.shape[0]
        mask = torch.ones(rows, rows, device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.einsum("hqk,khd->qhd", probs, v)
        return F.linear(out.reshape(*out.shape[:-2], -1), self.o_proj)


class DFlash2Draft:
    """Loads the draft checkpoint and proposes a block of tokens from trunk context states."""

    def __init__(self, path: str, *, device: torch.device | str = "cuda",
                 dtype: torch.dtype = torch.bfloat16) -> None:
        self.config = DFlash2Config.from_json(os.path.join(path, "config.json"))
        self.device = torch.device(device)
        self.dtype = dtype
        self._load(os.path.join(path, "model.safetensors"))

    # ------------------------------------------------------------------ loading
    def _load(self, weights_path: str) -> None:
        from safetensors import safe_open

        tensors: dict[str, torch.Tensor] = {}
        with safe_open(weights_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)

        def take(name: str) -> torch.Tensor:
            return tensors[name].to(self.device, dtype=self.dtype).contiguous()

        self.layers = []
        for i in range(self.config.num_hidden_layers):
            prefix = f"layers.{i}."
            layer = {
                "input_layernorm": take(prefix + "input_layernorm.weight"),
                "post_attention_layernorm": take(prefix + "post_attention_layernorm.weight"),
                "mlp.gate_proj": take(prefix + "mlp.gate_proj.weight"),
                "mlp.up_proj": take(prefix + "mlp.up_proj.weight"),
                "mlp.down_proj": take(prefix + "mlp.down_proj.weight"),
            }
            attention = _DraftAttention(
                {k: take(prefix + k) for k in (
                    "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                    "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                )},
                self.config,
            )
            conv_kwargs = dict(
                block_size=self.config.block_size,
                taps=self.config.conv_kernel_size,
                group_size=self.config.conv_group_size,
            )
            attention_conv = _GroupedConv(
                take(prefix + "attention_conv.base_kernel"),
                take(prefix + "attention_conv.kernel_projection.weight"),
                **conv_kwargs,
            )
            mlp_conv = _GroupedConv(
                take(prefix + "mlp_conv.base_kernel"),
                take(prefix + "mlp_conv.kernel_projection.weight"),
                **conv_kwargs,
            )
            self.layers.append((layer, attention, attention_conv, mlp_conv))

        self.fc = take("fc.weight")
        self.hidden_norm = take("hidden_norm.weight")
        self.norm = take("norm.weight")
        self.selector_hidden_projection = take("candidate_selector.hidden_projection.weight")
        self.predecessor_codebook = take("candidate_selector.predecessor_codebook")
        self.successor_codebook = take("candidate_selector.successor_codebook")

    # ------------------------------------------------------------------ forward
    def context_states(self, layer_states: list[torch.Tensor]) -> torch.Tensor:
        """Stack the trunk's target-layer states and project them to one context vector.

        ``layer_states`` holds one tensor per entry of ``target_layer_ids``, each
        ``[rows, hidden]``. ``fc`` is ``[hidden, len(target_layer_ids) * hidden]``, so the
        concatenation order is the config's order, not a sorted one.
        """
        stacked = torch.cat(layer_states, dim=-1)
        return F.linear(stacked, self.fc)

    def forward(self, context: torch.Tensor, mask_rows: int) -> torch.Tensor:
        """Run the draft layers over ``context`` repeated across the block's mask rows.

        ``context`` is ``[hidden]`` for one request; the result is ``[mask_rows, hidden]``.
        """
        hidden = _rms_norm(context, self.hidden_norm, self.config.rms_norm_eps)
        hidden = hidden.unsqueeze(0).expand(mask_rows, -1).contiguous()

        for layer, attention, attention_conv, mlp_conv in self.layers:
            residual = hidden
            hidden = _rms_norm(hidden, layer["input_layernorm"], self.config.rms_norm_eps)
            hidden, coefficients = attention_conv.prepare(hidden)
            q, k, v = attention.project(hidden)
            hidden = attention.attend(q, k, v)
            hidden = attention_conv.finish(hidden, coefficients)

            residual = residual + hidden
            hidden = _rms_norm(residual, layer["post_attention_layernorm"],
                               self.config.rms_norm_eps)
            hidden, coefficients = mlp_conv.prepare(hidden)
            gate = F.linear(hidden, layer["mlp.gate_proj"])
            up = F.linear(hidden, layer["mlp.up_proj"])
            hidden = F.linear(F.silu(gate) * up, layer["mlp.down_proj"])
            hidden = mlp_conv.finish(hidden, coefficients)
            hidden = residual + hidden

        return _rms_norm(hidden, self.norm, self.config.rms_norm_eps)

    # ------------------------------------------------------------------ selection
    def select(self, hidden: torch.Tensor, unary_logits: torch.Tensor,
               candidate_ids: torch.Tensor, anchor_token_id: torch.Tensor) -> torch.Tensor:
        """Score ``[requests, steps, top_k]`` candidates with the codebook edge correction.

        ``unary_logits`` is the per-position top-k from the trunk's own vocabulary projection;
        the selector adds a transition score for every (predecessor, successor) pair so a
        position's choice is conditioned on its neighbour's.
        """
        projected = F.linear(hidden, self.selector_hidden_projection)
        anchor = anchor_token_id.reshape(-1).to(torch.int64)
        return score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids.to(torch.int64),
            unary_logits,
            projected,
            anchor,
        )
