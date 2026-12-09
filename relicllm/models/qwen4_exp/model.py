"""Qwen4-Exp decoder stack.

Weights arrive as plain tensors from a provider (see `weights.py`), so the same
module code serves the single-GPU reference path and the TP4 heterogeneous path
— the latter simply hands over sharded tensors and a host-resident MoE backend.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from relicllm.models.qwen4_exp.attention import (
    GatedDeltaNet,
    GatedDeltaNetCache,
    QSAAttention,
    QSAAttentionCache,
    _state_at,
    _update_state,
)
from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from relicllm.models.qwen4_exp.layers import (
    DenseMLP,
    GatedResidual,
    MRoPE,
    NGramHasher,
    RMSNorm,
    TopKRouter,
    inject_into_streams,
    prefill_linear,
    row_invariant_linear,
    row_invariant_conv1d,
    row_invariant_sequence_sum,
)
from relicllm.models.qwen4_exp.moe import MoEBackend


@contextmanager
def _noop_context():
    """No-op context manager when profiler is disabled."""
    yield


#: How far a sequence's rotary table grows past the last position it was asked for, so a decode
#: step over a few hundred tokens extends it a handful of times rather than every step.
_ROPE_GROW = 256


def _pad_token_rows(hidden: torch.Tensor, width: int) -> torch.Tensor:
    """Pad only stateless math, never a recurrence, KV write, expert route or token count."""
    padding = width - hidden.shape[-2]
    return F.pad(hidden, (0, 0, 0, padding)) if padding > 0 else hidden


# `by_layer` is the reference schedule. `by_outer` defers only a layer's final injection
# until the next layer consumes it. Both preserve the full layer-to-layer dependency chain.
# The cross-layer `by_phase` schedule does not and is explicitly rejected.
_SCHEDULE = os.environ.get("POCKETLLM_QWEN4_SCHEDULE", "by_layer")


@dataclass
class PLEState:
    """The PLE short-convolution window owned by one sequence, not the model."""

    conv_state: torch.Tensor | None = None


@dataclass
class Qwen4ExpCache:
    """Per-layer cache state plus the PLE token-history window.

    `ple_token_history` holds the last `ngram_size - 1` token ids so decode steps
    can hash n-grams that reach back before the current token.
    """

    layers: list[object] = field(default_factory=list)
    ple_token_history: torch.Tensor | None = None
    length: int = 0
    #: The rotary table grown so far -- absolute positions `[0, width)`, so every step reuses it.
    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None
    ple_states: dict[int, PLEState] = field(default_factory=dict)
    #: Set only on append-only, request-owned caches used by the iteration driver.
    iteration_limit: int = 0

    def share_rope_table(self) -> None:
        """Publish the table to the layers that index it by absolute position.

        A sparse-attention layer rotates each pooled block by the block's *absolute* position, so
        what it needs is the whole table -- while what the forward hands it is the rows this step
        computes, a slice at best and the current rows at worst.  The two agree only while the
        context still fits the indexer's budget, which is why past it the selection read past the
        end of a one-row table instead of picking blocks.  A reference, not a copy: the table is
        rebuilt on the cache when it grows, and the layers follow it.
        """
        for layer in self.layers:
            if layer is not None and getattr(layer, "index_k", None) is not None:
                layer.cos = self.cos
                layer.sin = self.sin


def snapshot_cache(*caches: Qwen4ExpCache | None) -> tuple:
    """Freeze the mutable state of one or more decode caches so `restore_cache` can put it back.

    Speculative decoding runs a token the model may have to *un-run*: a rejected draft has already
    written its own KV row and, on the 36 GatedDeltaNet layers, advanced a recurrence.  The QSA
    half restores by moving a length back, because its rows are addressed by position and the
    rejected ones are simply written over.  The linear half cannot: `conv_state` and
    `recurrent_state` are the *result* of the step, so a rollback needs the value from before it.

    That keeps the snapshot small rather than a copy of the KV arena -- it is the linear layers'
    two state tensors (13.8 MiB a rank at TP8), the QSA lengths, the PLE convolution/token
    windows and the cache length, and nothing addressed by position. The values are owned copies, so a later
    step writing the live buffers cannot reach through it.

    Takes several caches because a speculation round moves the backbone's cache *and* the MTP
    head's: the head keeps its own keys, and a draft that ran has advanced them.

    A `state_slots` cache (the form a captured decode uses) is refused: its entries are laid out one
    position per slot, and the caller that laid them out is the one that can rewind them.
    """
    return tuple(_snapshot_cache(cache) for cache in caches)


def _snapshot_cache(cache: Qwen4ExpCache | None):
    if cache is None:
        return None
    return (
        tuple(_snapshot_entry(layer_cache) for layer_cache in cache.layers),
        cache.length,
        None if cache.ple_token_history is None else cache.ple_token_history.clone(),
        {idx: _snapshot_entry(state) for idx, state in cache.ple_states.items()},
    )


def _snapshot_entry(layer_cache) -> dict:
    if layer_cache is None:
        return {}
    if getattr(layer_cache, "state_slots", None) is not None:
        raise RuntimeError("snapshot_cache cannot rewind a state_slots cache")
    out: dict[str, object] = {}
    for name in ("conv_state", "recurrent_state"):
        if hasattr(layer_cache, name):
            value = getattr(layer_cache, name)
            out[name] = None if value is None else value.clone()
    if hasattr(layer_cache, "initialized"):
        out["initialized"] = bool(layer_cache.initialized)
    if hasattr(layer_cache, "length"):
        out["length"] = int(layer_cache.length)
    return out


def _restore_entry(cache_entry, frozen_entry: dict) -> None:
    """Restore one recurrent or PLE owner, retaining buffers whenever shapes fit."""
    if cache_entry is None or not frozen_entry:
        return
    for name in ("conv_state", "recurrent_state"):
        if name not in frozen_entry:
            continue
        frozen = frozen_entry[name]
        live = getattr(cache_entry, name, None)
        if frozen is None:
            setattr(cache_entry, name, None)
        elif live is not None and live.shape == frozen.shape:
            with torch.inference_mode():
                live.copy_(frozen)
        else:
            with torch.inference_mode(False):
                setattr(cache_entry, name, frozen.clone())
    for name in ("initialized", "length"):
        if name in frozen_entry:
            setattr(cache_entry, name, frozen_entry[name])


def restore_cache(snapshot, *caches: Qwen4ExpCache | None) -> None:
    """Restore layer state, PLE windows and history, keeping compatible buffer addresses.

    The first three tuple fields retain the legacy layout. A fourth field adds
    request-owned PLE state; legacy three-field snapshots leave that state alone.
    """
    if snapshot is None:
        return
    for cache, entry in zip(caches, snapshot):
        if cache is None or entry is None:
            continue
        layers, length, ple_history = entry[:3]
        for layer_cache, layer_entry in zip(cache.layers, layers):
            _restore_entry(layer_cache, layer_entry)
        ple_entries = entry[3] if len(entry) > 3 else {}
        for idx, ple_entry in ple_entries.items():
            if idx not in cache.ple_states:
                cache.ple_states[idx] = PLEState()
            _restore_entry(cache.ple_states[idx], ple_entry)
        cache.length = length
        if ple_history is None:
            cache.ple_token_history = None
        elif cache.ple_token_history is not None and cache.ple_token_history.shape == ple_history.shape:
            with torch.inference_mode():
                cache.ple_token_history.copy_(ple_history)
        else:
            with torch.inference_mode(False):
                cache.ple_token_history = ple_history.clone()


class PLELayer:
    """Injects hashed n-gram features into every hyper-connection stream.

    The n-gram embedding is projected to one value and `hc_count` keys; the
    normalized stream activations gate the value per stream, then a dilated
    depthwise conv adds local lexical context.  The dilation is `ngram_size`, so
    the conv state spans `(kernel - 1) * ngram_size` positions.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        weights: dict[str, torch.Tensor],
        ple_layer_index: int,
        device: torch.device,
        *,
        ngram_table: object,
    ) -> None:
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.hasher = NGramHasher(config, ple_layer_index, device)
        self.ngram_table = ngram_table
        self._prefill_lookup = None  # Only the opt-in TP2 loader allocates pinned UVA weights.
        self.key_proj = weights["key_proj"]
        self.value_proj = weights["value_proj"]
        self._ref_kv_proj = None
        if (os.environ.get("POCKETLLM_QWEN4_PLE_COMPUTE_PREFILL") == "1" and self.key_proj.is_cuda
                and self.key_proj.dtype == torch.float16 and torch.cuda.get_device_capability(device) == (7, 5)):
            self._ref_kv_proj = torch.cat((self.key_proj, self.value_proj))
            self.key_proj, self.value_proj = self._ref_kv_proj.split((self.key_proj.shape[0], self.value_proj.shape[0]))
        self.norm_key = RMSNorm(weights["norm_key"], config.rms_norm_eps, group_size=config.hidden_size)
        self.norm_query = RMSNorm(weights["norm_query"], config.rms_norm_eps, group_size=config.hidden_size)
        self.norm_conv = RMSNorm(weights["norm_conv"], config.rms_norm_eps, group_size=config.hidden_size)
        self.conv1d_weight = weights["conv1d"]  # (hc_hidden, 1, kernel)
        self.conv_dilation = config.ngram_size
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
        self.conv_state: torch.Tensor | None = None

    def reset_cache(self) -> None:
        self.conv_state = None

    def _short_conv(
        self,
        hidden_states: torch.Tensor,
        *,
        use_cache: bool,
        state_cache: PLEState | None = None,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        x = hidden_states.transpose(1, 2)  # (b, hc_hidden, seq)
        if use_cache:
            previous = (
                _state_at(state_cache, "conv_state")
                if state_cache is not None else self.conv_state
            )
            if previous is not None:
                x = torch.cat([previous.to(x.dtype), x], dim=-1)
        # Pad before saving the carry so even a short first chunk keeps the full window.
        x = F.pad(x, (self.short_conv_state_len, 0))
        x = x[..., -(self.short_conv_state_len + seq_len) :]
        if use_cache and state_cache is not None:
            # A speculative verify consumes several positions and may keep only a prefix of them.
            # The window `[carry, x_0 .. x_{seq-1}]` is what the rewind needs: the carry after
            # keeping `k` positions is `window[..., k : k + state_len]`, so logging it here makes
            # the rollback a slice instead of a replay. Off (None) outside a verify round.
            log = getattr(state_cache, "state_log", None)
            if log is not None:
                log.append(x)
        if use_cache:
            state = x[..., -self.short_conv_state_len :] if self.short_conv_state_len else x[..., :0]
            if state_cache is not None:
                # The shared slot protocol reads this position and writes the next, without
                # rebinding the visible attribute or advancing it during graph warmup.
                with torch.inference_mode():
                    _update_state(state_cache, "conv_state", state)
            else:
                live = self.conv_state
                if live is not None and live.shape == state.shape:
                    with torch.inference_mode():
                        live.copy_(state)
                else:
                    with torch.inference_mode(False):
                        self.conv_state = state.clone()
        channels = self.conv1d_weight.shape[0]
        x = row_invariant_conv1d(
            x,
            self.conv1d_weight,
            None,
            padding=0,
            dilation=self.conv_dilation,
            groups=channels,
        )
        return F.silu(x).transpose(1, 2)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        token_history: torch.Tensor,
        out_len: int,
        *,
        use_cache: bool,
        state_cache: PLEState | None = None,
    ) -> torch.Tensor:
        row_ids = self.hasher.row_ids(token_history, out_len)
        value, normalized = self._gated_values(hidden_states, row_ids)
        return value + self._short_conv(normalized, use_cache=use_cache, state_cache=state_cache)

    def _gated_values(self, hidden_states, row_ids) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.ngram_table(row_ids).flatten(-2).to(hidden_states.dtype)
        return self._gate_embeddings(hidden_states, embeddings)

    def _gate_embeddings(self, hidden_states, embeddings) -> tuple[torch.Tensor, torch.Tensor]:
        key_normed = self.norm_key(prefill_linear(embeddings, self.key_proj)).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        value = prefill_linear(embeddings, self.value_proj)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = row_invariant_sequence_sum(key_normed * query_normed) / math.sqrt(self.hidden_size)
        # Signed sqrt keeps the gate's sign while compressing its magnitude.
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        return value, self.norm_conv(value)

    def _iteration_embeddings(self, hidden, spans, histories, prefetched):
        if prefetched is None:
            # Reuse the pinned gather buffer only once per tick, after hashing each lane.
            row_ids = torch.cat([self.hasher.row_ids(ids, n) for ids, n in zip(histories, spans, strict=True)], dim=1)
            return self.ngram_table(_pad_token_rows(row_ids, hidden.shape[1])).flatten(-2).to(hidden.dtype)
        embeddings = self._prefill_lookup.finish(prefetched)
        if embeddings.shape != (1, sum(spans), self.key_proj.shape[1]) or embeddings.shape[1] != hidden.shape[1]:
            raise RuntimeError("PLE lookup returned different prefill geometry than the consuming layer")
        return embeddings

    def reference_iteration(self, hidden, spans, histories, state, prefetched):
        """The FP16 gate and dilated short-conv write the final residual, not a delta."""
        from relic_core.kernels.qwen4_ple_compute_sm75 import ple_gate, ple_conv_prefill

        embeddings = self._iteration_embeddings(hidden, spans, histories, prefetched)
        kv = F.linear(embeddings[0], self._ref_kv_proj)
        key, value = kv.split((self.key_proj.shape[0], self.value_proj.shape[0]), dim=-1)
        streams = hidden[0].contiguous()
        gated, normalized = ple_gate(key, value, streams, self.norm_key.weight, self.norm_query.weight,
                                     self.norm_conv.weight, self.norm_key.eps)
        # The initialized lane-private window is shared with the ordinary decode convolution.
        return ple_conv_prefill(normalized, gated, streams, state.conv_state, self.conv1d_weight,
                                self.conv_dilation).unsqueeze(0)

    def forward_iteration(self, hidden, spans, histories, states, *, prefetched=None) -> torch.Tensor:
        actual = sum(spans)
        embeddings = self._iteration_embeddings(hidden, spans, histories, prefetched)
        values, normalized = self._gate_embeddings(hidden, embeddings)
        conv = torch.cat([
            self._short_conv(rows, use_cache=True, state_cache=state)
            for rows, state in zip(normalized[:, :actual].split(spans, dim=1), states, strict=True)
        ], dim=1)
        return values + _pad_token_rows(conv, hidden.shape[1])


class Qwen4ExpDecoderLayer:
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_idx: int,
        weights: dict[str, torch.Tensor],
        moe: MoEBackend,
        *,
        device: torch.device,
        ple: PLELayer | None = None,
        tp_shard: "TPShard | None" = None,
        all_reduce=None,
    ) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.is_linear = config.is_linear_layer(layer_idx)
        self.ple = ple
        self.moe = moe
        # Row-parallel outputs (attention o_proj/out_proj and the MLP sum) are
        # partial sums on each rank; the hyper-connection streams themselves are
        # replicated, so the reduce must land on the block output *before* it is
        # injected back into the streams.
        self.all_reduce = all_reduce
        shard = tp_shard or TPShard.single(config)

        if self.is_linear:
            self.attn = GatedDeltaNet(
                config,
                {k[len("linear_attn.") :]: v for k, v in weights.items() if k.startswith("linear_attn.")},
                num_v_heads=shard.linear_v_heads,
                num_k_heads=shard.linear_k_heads,
            )
        else:
            self.attn = QSAAttention(
                config,
                {k[len("self_attn.") :]: v for k, v in weights.items() if k.startswith("self_attn.")},
                num_heads=shard.attn_heads,
                num_kv_heads=shard.attn_kv_heads,
                indexer_heads=shard.indexer_heads,
            )

        self.attn_hc = GatedResidual(
            config,
            weights["attn_hyper_connection.hc_norm"],
            weights["attn_hyper_connection.input_mix_weight_down"],
            weights["attn_hyper_connection.input_mix_weight_up"],
            weights["attn_hyper_connection.block_inject_weight"],
        )
        self.mlp_hc = GatedResidual(
            config,
            weights["mlp_hyper_connection.hc_norm"],
            weights["mlp_hyper_connection.input_mix_weight_down"],
            weights["mlp_hyper_connection.input_mix_weight_up"],
            weights["mlp_hyper_connection.block_inject_weight"],
        )

        self.router = TopKRouter(weights["mlp.gate"], config.num_experts_per_tok, norm_topk_prob=config.norm_topk_prob)
        self.shared_expert = DenseMLP(
            weights["mlp.shared_expert.gate_proj"],
            weights["mlp.shared_expert.up_proj"],
            weights["mlp.shared_expert.down_proj"],
        )
        self.shared_expert_gate = weights["mlp.shared_expert_gate"]

    def make_cache(
        self, batch_size: int, max_seq_len: int, device: torch.device, dtype: torch.dtype,
        *, tiered: bool = False, tiered_qsa_launch=None,
    ):
        if tiered_qsa_launch is not None and not tiered:
            raise ValueError("tiered QSA launch options require a tiered request cache")
        if self.is_linear:
            return GatedDeltaNetCache(
                self.config,
                batch_size,
                device,
                dtype,
                num_v_heads=self.attn.num_v_heads,
                num_k_heads=self.attn.num_k_heads,
            )
        if tiered:
            from relicllm.models.qwen4_exp.tiered_qsa import TieredQSACache

            if batch_size != 1:
                raise ValueError("a tiered QSA cache belongs to exactly one request")
            return TieredQSACache(
                self.config, max_seq_len, device, dtype, num_kv_heads=self.attn.num_kv_heads,
                launch=tiered_qsa_launch,
            )
        return QSAAttentionCache(
            self.config,
            batch_size,
            max_seq_len,
            device,
            dtype,
            num_kv_heads=self.attn.num_kv_heads,
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache,
        past_len: int,
        token_history: torch.Tensor | None,
        use_cache: bool,
        profiler=None,
        defer_final_mix: bool = False,
        ple_cache: PLEState | None = None,
    ) -> torch.Tensor:
        prof_scope = profiler.scope if profiler else lambda x: _noop_context()

        with prof_scope(f"layer_{self.layer_idx}"):
            if defer_final_mix and isinstance(hidden_states, tuple):
                block_output, hyper_input, inject = hidden_states
                if hyper_input is None:
                    hidden_states = block_output
                else:
                    with prof_scope("deferred_inject"):
                        hidden_states = inject_into_streams(block_output, hyper_input, inject)
            if self.ple is not None:
                assert token_history is not None, "PLE layers need the token id history"
                with prof_scope("ple"):
                    ple_out = self.ple(
                        hidden_states, token_history, hidden_states.shape[1],
                        use_cache=use_cache, state_cache=ple_cache,
                    )
                hidden_states = hidden_states + ple_out

            with prof_scope("attn_hc"):
                mixed, hyper_input, inject = self.attn_hc(hidden_states)

            with prof_scope("attention_gdn" if self.is_linear else "attention_qsa"):
                if self.is_linear:
                    attn_out = self.attn(mixed, cache)
                else:
                    attn_out = self.attn(mixed, cos, sin, cache, past_len=past_len)

            if profiler is not None and hasattr(self.attn, "last_profile"):
                for name, elapsed in self.attn.last_profile.items():
                    profiler.add_external(f"attention_{name}", elapsed)
                self.attn.last_profile.clear()

            if self.all_reduce is not None:
                with prof_scope("attn_reduce"):
                    attn_out = self.all_reduce(attn_out)
            with prof_scope("attn_inject"):
                hidden_states = inject_into_streams(attn_out, hyper_input, inject)

            return self._run_mlp(hidden_states, prof_scope, defer_final_mix=defer_final_mix)

    def _run_mlp(self, hidden_states, prof_scope, *, defer_final_mix: bool = False,
                 actual_rows: int | None = None):
        with prof_scope("mlp_hc"):
            mixed, hyper_input, inject = self.mlp_hc(hidden_states)

        mlp_out = self._mlp_block(mixed, prof_scope, actual_rows=actual_rows)
        if defer_final_mix:
            return mlp_out, hyper_input, inject
        with prof_scope("mlp_inject"):
            return inject_into_streams(mlp_out, hyper_input, inject)

    def _mlp_block(self, mixed, prof_scope, *, actual_rows: int | None):
        flat = mixed.reshape(-1, mixed.shape[-1])
        with prof_scope("router"):
            weights, indices = self.router(flat)
        with prof_scope("moe"):
            routed = self.moe(self.layer_idx, flat[:actual_rows], indices[:actual_rows], weights[:actual_rows])
        with prof_scope("shared_expert"):
            shared = self.shared_expert(flat)
            shared = torch.sigmoid(prefill_linear(flat, self.shared_expert_gate)) * shared

        mlp_out = (routed + shared[:actual_rows]).reshape(*mixed.shape[:-2], -1, mixed.shape[-1])
        if self.all_reduce is not None:
            with prof_scope("mlp_reduce"):
                mlp_out = self.all_reduce(mlp_out)
        if actual_rows is not None:
            mlp_out = _pad_token_rows(mlp_out, mixed.shape[1])
        return mlp_out

    def forward_iteration(
        self,
        hidden: torch.Tensor,
        spans: Sequence[int],
        caches: Sequence[Qwen4ExpCache],
        histories: Sequence[torch.Tensor | None],
        cos: torch.Tensor,
        sin: torch.Tensor,
        profiler,
        *, reference_hc: bool = False, prefetched_ple=None,
    ):
        """Advance packed token rows; an FP16 prefill may carry pending HC and PLE work."""
        prof_scope = profiler.scope if profiler else lambda _name: _noop_context()
        actual_rows = sum(spans)
        pending = None
        if reference_hc and isinstance(hidden, tuple):
            hidden, block, logits = hidden
            pending = (block, logits)
        with prof_scope(f"layer_{self.layer_idx}"):
            if self.ple is not None:
                if pending is not None:
                    with prof_scope("attn_hc"):
                        hidden = self.attn_hc.reference_combine(hidden, *pending)
                    pending = None
                with prof_scope("ple"):
                    states = [cache.ple_states[self.layer_idx] for cache in caches]
                    if (getattr(self.ple, "_ref_kv_proj", None) is not None and len(spans) == 1
                            and 64 <= spans[0] <= 4096 and states[0].conv_state is not None):
                        # The reference epilogue writes the combined streams; do not add hidden twice.
                        hidden = self.ple.reference_iteration(hidden, spans, histories, states[0], prefetched_ple)
                    elif prefetched_ple is None:
                        hidden = hidden + self.ple.forward_iteration(hidden, spans, histories, states)
                    else:
                        hidden = hidden + self.ple.forward_iteration(hidden, spans, histories, states,
                                                                    prefetched=prefetched_ple)
            with prof_scope("attn_hc"):
                if reference_hc:
                    hyper_input, mixed, inject = self.attn_hc.reference_mix(hidden, pending)
                else:
                    mixed, hyper_input, inject = self.attn_hc(hidden)
            with prof_scope("attention_gdn" if self.is_linear else "attention_qsa"):
                partials = []
                for rows, request in zip(mixed[:, :actual_rows].split(spans, dim=1), caches, strict=True):
                    cache = request.layers[self.layer_idx]
                    if self.is_linear:
                        partial = self.attn(rows, cache)
                    else:
                        end = request.length + rows.shape[1]
                        partial = self.attn(
                            rows, cos[:, :end], sin[:, :end], cache, past_len=request.length,
                        )
                    partials.append(partial)
                    if profiler is not None:
                        for phase, seconds in self.attn.last_profile.items():
                            profiler.add_external(f"attention_{phase}", seconds)
                        self.attn.last_profile.clear()
                attn_out = torch.cat(partials, dim=1)
            if self.all_reduce is not None:
                with prof_scope("attn_reduce"):
                    attn_out = self.all_reduce(attn_out)
            if reference_hc:
                with prof_scope("mlp_hc"):
                    residual, mixed, injection = self.mlp_hc.reference_mix(hyper_input, (attn_out, inject))
                return residual, self._mlp_block(mixed, prof_scope, actual_rows=actual_rows), injection
            with prof_scope("attn_inject"):
                hidden = inject_into_streams(_pad_token_rows(attn_out, hidden.shape[1]), hyper_input, inject)
            return self._run_mlp(hidden, prof_scope, actual_rows=actual_rows)


@dataclass
class TPShard:
    """Head counts owned by this rank after tensor-parallel splitting."""

    attn_heads: int
    attn_kv_heads: int
    indexer_heads: int
    linear_v_heads: int
    linear_k_heads: int

    @classmethod
    def single(cls, config: Qwen4ExpTextConfig) -> "TPShard":
        return cls(
            attn_heads=config.num_attention_heads,
            attn_kv_heads=config.num_key_value_heads,
            indexer_heads=config.indexer_n_heads or 0,
            linear_v_heads=config.linear_num_value_heads,
            linear_k_heads=config.linear_num_key_heads,
        )


class Qwen4ExpModel:
    """The configured Qwen4 decoder stack with hyperconnection residual streams."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layers: list[Qwen4ExpDecoderLayer | None],
        *,
        embed_tokens,
        lm_head: torch.Tensor | None,
        final_mixer: GatedResidual | None,
        device: torch.device,
        dtype: torch.dtype,
        pp_size: int = 1,
        pp_rank: int = 0,
        profiler=None,
    ) -> None:
        self.config = config
        self.layers = layers
        self._ple_prefillers = {layer.layer_idx: lookup for layer in layers if layer is not None
                                and (lookup := getattr(getattr(layer, "ple", None), "_prefill_lookup", None)) is not None}
        self._needs_qsa_prefill_rope = any(getattr(getattr(layer, "attn", None), "_fused_rope_prefill", False)
                                          for layer in layers)
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.final_mixer = final_mixer
        self.device = device
        self.dtype = dtype
        # Set once by the formal serving backend before it publishes readiness.
        # Direct runtime callers keep the tiered cache's legacy environment defaults.
        self._tiered_qsa_launch = None
        self.profiler = profiler
        #: ``layers`` is full length with ``None`` at the slots this stage does not own, so an entry
        #: index is always the absolute layer id. Under ``pp_size == 1`` nothing is ``None``.
        self.pp_size = pp_size
        self.pp_rank = pp_rank
        self.owns_embedding = embed_tokens is not None
        self.owns_head = lm_head is not None
        self.rope = MRoPE(config, device)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        #: The MTP draft head, when `build_heterogeneous(mtp=True)` loaded one. It stays here rather
        #: than in `layers` because it is not a layer of the backbone: nothing in the forward pass
        #: reads it, and a caller has to ask for a draft explicitly.
        self.mtp: object | None = None

    @property
    def local_layers(self) -> list[Qwen4ExpDecoderLayer]:
        """The layers this rank actually holds, in order, with the placeholders dropped."""
        return [layer for layer in self.layers if layer is not None]

    def make_cache(
        self, batch_size: int, max_seq_len: int, *, tiered: bool = False,
    ) -> Qwen4ExpCache:
        if tiered and (batch_size != 1 or not 0 < max_seq_len <= self.config.max_position_embeddings):
            raise ValueError("a tiered request needs one lane within the native context")
        tiered_qsa_launch = self._tiered_qsa_launch if tiered else None
        # One slot per absolute layer id, `None` where this stage owns no layer -- the same
        # convention as `self.layers`, so `cache.layers[idx]` stays valid for the id it is asked for.
        cache = Qwen4ExpCache(
            layers=[
                layer.make_cache(batch_size, max_seq_len, self.device, self.dtype, tiered=True,
                                 tiered_qsa_launch=tiered_qsa_launch)
                if tiered_qsa_launch is not None and layer is not None else
                layer.make_cache(batch_size, max_seq_len, self.device, self.dtype, tiered=True)
                if tiered and layer is not None else
                layer.make_cache(batch_size, max_seq_len, self.device, self.dtype)
                if layer is not None else None
                for layer in self.layers
            ],
            ple_states={
                idx: PLEState(torch.zeros(
                    batch_size, self.config.hc_hidden_size, layer.ple.short_conv_state_len,
                    device=self.device, dtype=self.dtype,
                ))
                for idx, layer in enumerate(self.layers)
                if layer is not None and layer.ple is not None
            },
            iteration_limit=max_seq_len if tiered else 0,
        )
        cache.ple_token_history = torch.full(
            (batch_size, self.config.ngram_size - 1),
            self.config.primary_eos_token_id,
            dtype=torch.long, device="cpu",
        )
        return cache

    def prepare_iteration_rope(self, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Build one absolute-position RoPE table per rank, shared by all text lanes."""
        if not 0 < capacity <= self.config.max_position_embeddings:
            raise ValueError("iteration RoPE capacity exceeds the native context")
        tables = getattr(self, "_iteration_rope", None)
        old_width = tables[0].shape[1] if tables is not None else 0
        if old_width >= capacity:
            return tables
        # Chunk construction so FP32 trigonometric intermediates do not scale with full context.
        dim = self.config.rotary_dim
        cos = torch.empty((1, capacity, dim), device=self.device, dtype=self.dtype)
        sin = torch.empty_like(cos)
        if tables is not None:
            cos[:, :old_width].copy_(tables[0])
            sin[:, :old_width].copy_(tables[1])
        for start in range(old_width, capacity, 16384):
            end = min(start + 16384, capacity)
            rows = torch.arange(start, end, device=self.device).view(1, -1)
            c, s = self.rope(rows, self.dtype)
            cos[:, start:end].copy_(c)
            sin[:, start:end].copy_(s)
        self._iteration_rope = (cos, sin)
        if self._needs_qsa_prefill_rope:
            # Pack once per rank, not once per layer/span. The text prefill op is
            # bounded to 4K even when the normal RoPE tables cover 1M positions.
            limit, half = min(capacity, 4096), dim // 2
            packed = torch.cat((cos[0, :limit, :half], sin[0, :limit, :half]), dim=-1)
            for layer in self.local_layers:
                if getattr(layer.attn, "_fused_rope_prefill", False):
                    layer.attn._iteration_text_rope = (cos, sin, packed)
        return self._iteration_rope

    def forward_iteration(
        self,
        token_rows: Sequence[torch.Tensor],
        caches: Sequence[Qwen4ExpCache],
        emit: Sequence[bool],
    ) -> torch.Tensor | None:
        """Forward a ragged tick with one shared weight read path and append-only lane caches.

        Token rows remain on CPU until embedding so PLE never has to copy the prompt back.
        Attention and convolution advance each individual history; the common projections,
        expert route matrix, collectives and vocabulary head operate on packed token rows.
        The logits are for the last input token of each emitting lane, in input lane order.
        """
        if self.pp_size != 1 or self.mtp is not None:
            raise ValueError("Qwen4 iteration requires an unpipelined trunk without MTP")
        if not 1 <= len(caches) <= 4 or len(token_rows) != len(caches) or len(emit) != len(caches):
            raise ValueError("iteration needs one to four matched token rows, caches and emit flags")
        if len({id(cache) for cache in caches}) != len(caches):
            raise ValueError("iteration cannot share a mutable cache between requests")
        spans = []
        for row, cache in zip(token_rows, caches, strict=True):
            if (row.device.type != "cpu" or row.dtype != torch.long or row.ndim != 2
                    or row.shape[0] != 1 or not row.numel()):
                raise ValueError("each lane needs one nonempty CPU int64 token row")
            if not 0 <= cache.length < cache.length + row.shape[1] <= cache.iteration_limit:
                raise ValueError("iteration would write past the request's reserved context")
            spans.append(row.shape[1])
        histories: list[torch.Tensor | None] = [None] * len(caches)
        ngram_tail = self.config.ngram_size - 1
        if any(layer.ple is not None for layer in self.local_layers):
            histories = [torch.cat((cache.ple_token_history, row), dim=1)
                         for cache, row in zip(caches, token_rows, strict=True)]
        width = max(cache.iteration_limit for cache in caches)
        cos, sin = self.prepare_iteration_rope(width)
        ids = torch.cat(tuple(token_rows), dim=1)
        hidden = self.embed_tokens(ids).to(self.dtype).repeat(1, 1, self.config.hc_count)
        # Keep a single GEMM/SIMT reduction geometry for widths one through four. On SM75,
        # selecting a different BF16 kernel when a lane joins can change a near-tied greedy token.
        # Padded rows are never evaluated by GDN/QSA, routed experts, or sampling.
        if all(span == 1 for span in spans):
            hidden = _pad_token_rows(hidden, 4)
        reference_hc = bool(getattr(self.final_mixer, "_reference_hc", False)) and min(spans) >= 64
        layers = self.local_layers
        # Only one-lane, wide prefill can start a TP2 lookup. Its result belongs
        # to this call, not the layer, so an exception cannot leave a stale ticket
        # for a later request. Start it one layer ahead, as in the reference.
        lookup = self._ple_prefillers if (len(spans) == 1 and 64 <= spans[0] <= 4096) else None
        upcoming = None
        if lookup and layers and layers[0].layer_idx in lookup:
            upcoming = lookup[layers[0].layer_idx].start(histories, spans)
        for i, layer in enumerate(layers):
            prefetched, upcoming = upcoming, None
            if lookup and i + 1 < len(layers) and layers[i + 1].layer_idx in lookup:
                upcoming = lookup[layers[i + 1].layer_idx].start(histories, spans)
            if prefetched is not None:
                hidden = layer.forward_iteration(hidden, spans, caches, histories, cos, sin, self.profiler,
                                                 reference_hc=reference_hc, prefetched_ple=prefetched)
            elif reference_hc:
                hidden = layer.forward_iteration(hidden, spans, caches, histories, cos, sin, self.profiler,
                                                 reference_hc=True)
            else:
                hidden = layer.forward_iteration(hidden, spans, caches, histories, cos, sin, self.profiler)

        sample_hidden = None
        if reference_hc:
            # The pinned model completes the final mixer on all rows, including a
            # non-emitting chunk. Keep those GEMM shapes when comparing arithmetic.
            residual, block, inject = hidden
            _, sample_hidden, _ = self.final_mixer.reference_mix(residual, (block, inject))
        emit_rows = []
        end = 0
        for cache, span, history, emits in zip(caches, spans, histories, emit, strict=True):
            end += span
            cache.length += span
            if history is not None:
                cache.ple_token_history = history[:, history.shape[1] - ngram_tail:].clone()
            if emits:
                emit_rows.append(end - 1)
        if not emit_rows:
            return None
        if sample_hidden is not None:
            selected = sample_hidden.index_select(1, torch.tensor(emit_rows, device=sample_hidden.device))
            return row_invariant_linear(selected, self.lm_head)[0].contiguous()
        selected = hidden.index_select(1, torch.tensor(emit_rows, device=hidden.device))
        logits = row_invariant_linear(self.final_mixer(_pad_token_rows(selected, 4)), self.lm_head)
        return logits[0, :len(emit_rows)].contiguous()

    def _rope_cache(
        self,
        total_len: int,
        batch_size: int,
        cache: Qwen4ExpCache | None = None,
        seq_len: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin for absolute positions [0, total_len). The QSA indexer needs
        every past position, not just the current ones, so we keep the full span
        and grow it in place."""
        if cache is None:
            # A one-shot forward: the table is this call's alone, so it is not kept.
            position_ids = torch.arange(total_len, device=self.device).view(1, 1, -1).expand(3, batch_size, -1)
            cos, sin = self.rope(position_ids, self.dtype)
            return cos[:, :total_len], sin[:, :total_len]
        # The table belongs to the sequence, so it lives on the cache and spans what was grown
        # for it: kept on the model, the next call sees the previous call's *slice* and rebuilds
        # the whole span every step, which at a few hundred tokens is most of a decode step.
        # A caller that laid the whole generation out -- a capture has to, because a table that
        # grows on demand reallocates inside the recording -- says how wide the table is, and the
        # slice is then taken at a position that may be a device tensor.
        fixed = getattr(cache, "rope_width", 0)
        if isinstance(total_len, torch.Tensor):
            # `cos` is `(3, positions, head_dim/2)`: the span is dim 1, and reading the last dim
            # here compared the half-head width against the span and refused every capture, which
            # is what this cost a round to find.
            if not fixed or cache.cos is None or cache.cos.shape[1] < fixed:
                raise RuntimeError(
                    "a tensor past_len needs cache.rope_width set and the table built for it"
                )
            # A slice boundary has to be a host integer, and reading one off the device is what a
            # capture refuses -- so the rows are taken by index on the device instead.
            #
            # Which rows matters, and getting it wrong here is quiet. The integer path returns the
            # span `[0, total_len)`, and every caller slices `[-seq_len:]` off the end of it --
            # rows `[total_len - seq_len, total_len)`, the positions this call is computing.
            # Returning row `total_len`, as this did, is the row one *past* the current position,
            # so every decode step rotated its query by the next position's phase. Greedy decoding
            # survives the first few tokens on that and then picks a different one.
            start = total_len.reshape(()) - seq_len
            rows = start + torch.arange(seq_len, device=cache.cos.device)
            # The indexer indexes the table by absolute position, so it needs the whole thing
            # whatever slice this step computes.
            cache.share_rope_table()
            return (
                cache.cos.index_select(1, rows),
                cache.sin.index_select(1, rows),
            )
        # A reusable recording pins an arena-wide table. Do not round eager prefill up past that
        # table when its exact request width is not a growth-boundary multiple: that would move
        # addresses the retained CUDA graph reads on the next decode.
        width = int(fixed) if fixed and total_len <= fixed else -(-total_len // _ROPE_GROW) * _ROPE_GROW
        if cache.cos is None or cache.cos.shape[0] != batch_size or cache.cos.shape[1] < width:
            width = max(width, fixed, total_len)
            position_ids = torch.arange(width, device=self.device).view(1, 1, -1).expand(3, batch_size, -1)
            cache.cos, cache.sin = self.rope(position_ids, self.dtype)
        cache.share_rope_table()
        return cache.cos[:, :total_len], cache.sin[:, :total_len]

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Qwen4ExpCache | None = None,
        past_len: int = 0,
        last_token_only: bool = False,
        return_streams: bool = False,
    ) -> torch.Tensor | None | tuple[torch.Tensor, torch.Tensor]:
        """Run this rank's layers.

        Under pipeline parallelism this is one stage of a chain: the first stage embeds, each stage
        runs its own layers and hands the hidden state to the next, and only the last stage returns
        logits -- every other stage returns ``None``. That ``None`` is the contract the caller reads
        to know it should not gather or argmax. ``pp_size == 1`` keeps the old single-stage path.

        The token ids travel with the hidden state, not just once at the front: every stage's PLE
        layers need the running token history, and on the decode path each step's ids are produced by
        the *last* stage's argmax, so a stage that did not receive them would build a history that
        silently diverges from the one that produced the token.

        `return_streams` also hands back the hyper-connection state *before* `final_mixer`, which is
        the only point at which the backbone's state is still the `hc_count` streams the MTP head
        reads.  Asking for it is what keeps the draft path from changing the default one: the mixer
        is applied to the same tensor either way, and the slice returned is a view of it.
        """
        prof_scope = self.profiler.scope if self.profiler else lambda x: _noop_context()

        if self.pp_size > 1:
            return self._forward_stage(
                input_ids,
                cache=cache,
                past_len=past_len,
                last_token_only=last_token_only,
                return_streams=return_streams,
            )
        return self._forward_all(
            input_ids,
            cache=cache,
            past_len=past_len,
            last_token_only=last_token_only,
            return_streams=return_streams,
        )

    # -- pipeline stage helpers -------------------------------------------------

    def forward_stage_from(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        *,
        cache: Qwen4ExpCache | None,
        past_len,
    ) -> torch.Tensor:
        """A stage's compute with the pipeline's plumbing left to the caller.

        `_forward_stage` brackets this with a receive and a send, and both are host calls into
        NCCL: a capture cannot contain them, and a stage that wanted a graph had no way to ask for
        just the part that can be one.  Splitting it here is what lets each stage record its own
        step -- the recording then starts at the tensor the previous stage sent and ends at the
        tensor this stage sends, and the transfers stay outside it on either side.

        The tensors are the stage's activation layout, `[batch, seq, hc_count * hidden]`, which is
        what the layers unpack; `ids` is the token block the senders pass along with it, because a
        stage's PLE lookup needs the ids rather than the hidden state.
        """
        prof_scope = self.profiler.scope if self.profiler else lambda x: _noop_context()
        return self._forward_layers(
            hidden, ids, cache=cache, past_len=past_len, prof_scope=prof_scope
        )

    def stage_output(
        self, hidden: torch.Tensor, *, last_token_only: bool, return_streams: bool = False
    ):
        """The last stage's head, split the same way: capture this, send nothing."""
        if last_token_only:
            hidden = hidden[:, -1:]
        with torch.inference_mode(False):
            logits = row_invariant_linear(self.final_mixer(hidden), self.lm_head)
        return (logits, hidden) if return_streams else logits

    def _activation_shape(self, batch_size: int, seq_len: int) -> tuple[int, int, int]:
        # `[batch, seq, hc_count * hidden]`, the layout the layers themselves take: each unpacks it
        # with `unflatten(-1, (hc_count, hidden))` rather than being handed the two axes separately.
        return (batch_size, seq_len, self.config.hc_hidden_size)

    def _send_activation(self, hidden: torch.Tensor, input_ids: torch.Tensor, dst: int) -> None:
        import torch.distributed as dist

        dist.send(hidden.contiguous(), dst=dst)
        # The ids ride the same hop so every stage's token history is the sequence that actually
        # ran, not one it reconstructed. Moved to this rank's device first: the prompt ids arrive on
        # the host, and NCCL cannot send a CPU tensor.
        dist.send(input_ids.to(device=self.device, dtype=torch.long).contiguous(), dst=dst)

    def _recv_activation(
        self, input_ids: torch.Tensor, src: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torch.distributed as dist

        # `input_ids` is the same tensor the sender's `forward` was called with, so its leading two
        # axes are the activation's batch and sequence. Read them with `shape[:2]` rather than an
        # unpack so a caller that hands in something with a trailing axis cannot confuse this.
        batch_size, seq_len = input_ids.shape[:2]
        hidden = torch.empty(
            self._activation_shape(batch_size, seq_len), device=self.device, dtype=self.dtype
        )
        ids = torch.empty((batch_size, seq_len), device=self.device, dtype=torch.long)
        dist.recv(hidden, src=src)
        dist.recv(ids, src=src)
        return hidden, ids

    def _forward_stage(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Qwen4ExpCache | None,
        past_len: int,
        last_token_only: bool,
        return_streams: bool = False,
    ) -> torch.Tensor | None:
        prof_scope = self.profiler.scope if self.profiler else lambda x: _noop_context()

        if self.pp_rank == 0:
            hidden = self.embed_tokens(input_ids).to(self.dtype)
            hidden = hidden.repeat(1, 1, self.config.hc_count)
            ids = input_ids
        else:
            hidden, ids = self._recv_activation(input_ids, self.pp_rank - 1)

        # The compute and the head come from the same two methods a stage-local capture records,
        # so a recorded step and an eager one cannot drift apart.
        hidden = self.forward_stage_from(hidden, ids, cache=cache, past_len=past_len)

        if self.pp_rank + 1 < self.pp_size:
            self._send_activation(hidden, ids, self.pp_rank + 1)
            return None

        with prof_scope("final_mixer"):
            return self.stage_output(
                hidden, last_token_only=last_token_only, return_streams=return_streams
            )

    def _forward_all(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Qwen4ExpCache | None,
        past_len: int,
        last_token_only: bool,
        return_streams: bool = False,
    ) -> torch.Tensor:
        prof_scope = self.profiler.scope if self.profiler else lambda x: _noop_context()

        with prof_scope("embed"):
            hidden = self.embed_tokens(input_ids).to(self.dtype)
            hidden = hidden.repeat(1, 1, self.config.hc_count)

        hidden = self._forward_layers(
            hidden, input_ids, cache=cache, past_len=past_len, prof_scope=prof_scope
        )

        if last_token_only:
            hidden = hidden[:, -1:]
        with prof_scope("final_mixer"):
            logits = row_invariant_linear(self.final_mixer(hidden), self.lm_head)
        return (logits, hidden) if return_streams else logits

    def _forward_outer_phased(
        self,
        hidden: torch.Tensor,
        layers: list,
        cache: Qwen4ExpCache | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_len: int,
        token_history: torch.Tensor | None,
        prof_scope,
    ) -> torch.Tensor:
        """`by_outer`: the stream is never mixed inside a layer, only once, at the end.

        A layer's body is bound to the stream at its first use, so this is the per-layer loop up to
        that first site: the stream is carried from one layer to the next *as its three partial
        pieces*, and every mix the loop does at the end of a layer is done once afterwards, in
        order.  That is arithmetic on the same pieces, so the only thing it can change is where
        the wait is paid, which is the point: it says whether the loop's cost is its dependency
        chain or its energy.
        """
        block_output, hyper_input, inject = hidden, None, None
        deferred = []
        for idx, layer in layers:
            block_output, hyper_input, inject = layer(
                (block_output, hyper_input, inject),
                cos=cos,
                sin=sin,
                cache=None if cache is None else cache.layers[idx],
                ple_cache=None if cache is None else cache.ple_states.get(idx),
                past_len=past_len,
                token_history=token_history,
                use_cache=cache is not None,
                profiler=self.profiler,
                defer_final_mix=True,
            )
            deferred.append((block_output, hyper_input, inject))
        streams = hidden
        for deferred_block, hyper_input, inject in deferred:
            streams = inject_into_streams(deferred_block, hyper_input, inject)
        return streams

    def _forward_phased(
        self,
        hidden: torch.Tensor,
        layers: list,
        cache: Qwen4ExpCache,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_len: int,
        token_history: torch.Tensor | None,
        prof_scope,
    ) -> torch.Tensor:
        """Reject the cross-layer phase schedule: decoder layers are not independent."""
        raise RuntimeError(
            "by_phase is unsupported because it violates layer dependencies; "
            "use by_layer or by_outer"
        )

    def _pinned_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """`input_ids` in host memory, through a buffer whose address a graph can keep.

        One row a step, so the buffer is sized per call and kept: a token id is 8 bytes and this
        runs once a forward, which is not worth a growing pool to avoid allocating.
        """
        if input_ids.device.type == "cpu":
            # Host ids need no transfer buffer or accelerator-specific pinned allocator.
            return input_ids
        rows, width = int(input_ids.shape[0]), int(input_ids.shape[1])
        buffer = self.__dict__.get("_ids_pinned")
        if buffer is None or buffer.shape[0] < rows or buffer.shape[1] < width:
            # Allocated outside inference mode: a buffer made inside it is an inference tensor,
            # and an inference tensor refuses the in-place update the next call makes.
            with torch.inference_mode(False):
                buffer = torch.empty(rows, width, device="cpu", dtype=torch.long, pin_memory=True)
            self.__dict__["_ids_pinned"] = buffer
        # The rows a batch asks for, not a fixed single row: a decode at batch two used to write
        # a two-row tensor into a one-row buffer and fail on the broadcast.
        pinned = buffer[:rows, :width]
        # CPU concatenation/hashing consumes the bytes immediately. A nonblocking
        # D2H copy can leave the previous token in this pinned buffer even though
        # the preceding decode step has completed. Graphs use ple_history_at and
        # bypass this helper, so this eager-only readiness wait is not captured.
        pinned.copy_(input_ids, non_blocking=False)
        return pinned

    def _forward_by_layer(
        self,
        hidden: torch.Tensor,
        layers: list,
        cache: Qwen4ExpCache | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_len: int,
        token_history: torch.Tensor | None,
    ) -> torch.Tensor:
        """The per-token loop every call has always run: one layer end to end, then the next."""
        for idx, layer in layers:
            hidden = layer(
                hidden,
                cos=cos,
                sin=sin,
                cache=None if cache is None else cache.layers[idx],
                ple_cache=None if cache is None else cache.ple_states.get(idx),
                past_len=past_len,
                token_history=token_history,
                use_cache=cache is not None,
                profiler=self.profiler,
            )
        return hidden

    # -- MTP draft ---------------------------------------------------------

    @property
    def has_mtp(self) -> bool:
        return self.mtp is not None

    def draft_logits(
        self,
        streams: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        mtp_cache: "Qwen4ExpCache | None" = None,
        past_len: int = 0,
    ) -> torch.Tensor:
        """The MTP head's logits for the token after `token_ids`.

        `streams` is the backbone's pre-mixer state at those positions (`forward(...,
        return_streams=True)`), `[b, seq, hc_count * hidden]`.  The head's own KV cache is passed
        separately because its keys are the draft stream's, not the backbone's.
        """
        if self.mtp is None:
            raise RuntimeError("draft_logits called on a model built without --mtp")
        return row_invariant_linear(self.mtp.forward(streams, token_ids, mtp_cache, past_len), self.lm_head)

    def _forward_layers(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        cache: Qwen4ExpCache | None,
        past_len: int,
        prof_scope,
    ) -> torch.Tensor:
        """The shared middle: rope, PLE history, this rank's layers, cache bookkeeping.

        ``idx`` is the absolute layer id in both branches, which is the whole reason ``self.layers``
        keeps its ``None`` placeholders: it is what indexes each layer's KV slot and its entry in the
        host expert cache, so a compacted list would silently renumber them.
        """
        if _SCHEDULE == "by_phase":
            raise RuntimeError(
                "by_phase is unsupported because it violates layer dependencies; "
                "use by_layer or by_outer"
            )
        batch_size, seq_len = input_ids.shape
        total_len = past_len + seq_len

        with prof_scope("rope_cache"):
            cos, sin = self._rope_cache(total_len, batch_size, cache, seq_len)

        token_history = None
        if any(layer is not None and layer.ple is not None for layer in self.layers):
            with prof_scope("token_history"):
                # Token ids and the n-gram hash live on the CPU (the PLE table is
                # host-resident), so keep the history there too.  The crossing goes into a pinned
                # buffer: a pageable one is a copy the driver stages through the CPU, and a
                # captured step refuses it outright rather than slow down for it.
                # A caller that keeps the window itself -- a capture has to, because the ids it
                # is about to embed do not exist when the recording is made -- hands over the
                # whole row, and no device-to-host copy happens here at all.
                staged = (
                    getattr(cache, "ple_history_at", None) if cache is not None else None
                )
                if staged is not None:
                    token_history = staged(input_ids)
                else:
                    ids_cpu = self._pinned_ids(input_ids)
                    if cache is not None and cache.ple_token_history is not None:
                        token_history = torch.cat([cache.ple_token_history, ids_cpu], dim=1)
                    else:
                        pad = torch.full(
                            (batch_size, self.config.ngram_size - 1),
                            self.config.primary_eos_token_id,
                            dtype=torch.long, device="cpu",
                        )
                        token_history = torch.cat([pad, ids_cpu], dim=1)

        # Both supported schedules complete each layer before the next reads its stream.
        # Prefill keeps the ordinary per-layer loop; decode may defer only the final injection.
        layers = [(idx, layer) for idx, layer in enumerate(self.layers) if layer is not None]
        if cache is not None and seq_len == 1 and len(layers) > 1 and _SCHEDULE == "by_outer":
            hidden = self._forward_outer_phased(
                hidden, layers, cache, cos, sin, past_len, token_history, prof_scope
            )
        else:
            hidden = self._forward_by_layer(hidden, layers, cache, cos, sin, past_len, token_history)

        if cache is not None:
            # `length` stays a Python int. A tensor position would make this an assignment of a
            # device scalar, which a capture cannot recompute and which turns every later
            # `int(cache.length)` into a read of whatever the recording saw. A caller driving the
            # position itself -- a capture has to -- advances `length` beside it.
            if not isinstance(total_len, torch.Tensor):
                cache.length = total_len
            if token_history is not None and getattr(cache, "ple_history_at", None) is None:
                cache.ple_token_history = token_history[:, -(self.config.ngram_size - 1) :].clone()
        return hidden
