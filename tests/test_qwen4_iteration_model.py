"""Independent eager oracles for packed Qwen4 trunk execution and request state."""

from __future__ import annotations

import pytest
import torch

from relicllm.models.qwen4_exp.builder import LM, build_from_state_dict
from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig


def _config():
    return Qwen4ExpTextConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, vocab_size=64, max_position_embeddings=128, hc_count=4, hc_lowrank=8,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=16, shared_expert_intermediate_size=16,
        indexer_n_heads=2, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
        ple_layer_ids=[1], ple_embed_dim=32, ngram_vocab_size_base=103, heads_per_ngram=2,
        make_ngram_vocab_size_divisible_by=8, split_ngram_parts=1,
        eos_token_id=[63], bos_token_id=63, mrope_section=[1, 1, 0],
    )


def _weights(cfg, *, packed_moe: bool = True):
    generator = torch.Generator().manual_seed(117)

    def normal(*shape):
        return torch.randn(*shape, generator=generator) * 0.15

    h, hc, inter, k = cfg.hidden_size, cfg.hc_hidden_size, cfg.moe_intermediate_size, cfg.hc_lowrank
    tensors = {
        f"{LM}.embed_tokens.weight": normal(cfg.vocab_size, h),
        "lm_head.weight": normal(cfg.vocab_size, h),
    }

    def mixer(base, inject):
        tensors[f"{base}.hc_norm.weight"] = torch.zeros(hc)
        tensors[f"{base}.input_mix_weight_down.weight"] = normal(k, hc)
        tensors[f"{base}.input_mix_weight_up.weight"] = normal(hc, k)
        if inject:
            tensors[f"{base}.block_inject_weight.weight"] = normal(cfg.hc_count, hc)

    mixer(f"{LM}.hyper_connection_mixer", False)
    for layer in range(cfg.num_hidden_layers):
        base = f"{LM}.layers.{layer}"
        for tag in ("attn", "mlp"):
            mixer(f"{base}.{tag}_hyper_connection", True)
        local = {
            "mlp.gate.weight": normal(cfg.num_experts, h),
            "mlp.shared_expert_gate.weight": normal(1, h),
            "mlp.shared_expert.gate_proj.weight": normal(inter, h),
            "mlp.shared_expert.up_proj.weight": normal(inter, h),
            "mlp.shared_expert.down_proj.weight": normal(h, inter),
        }
        if packed_moe:
            local["mlp.experts.gate_up_proj"] = normal(cfg.num_experts, 2 * inter, h)
            local["mlp.experts.down_proj"] = normal(cfg.num_experts, h, inter)
        if cfg.is_linear_layer(layer):
            local.update({
                "linear_attn.in_proj_qkv.weight": normal(cfg.conv_dim, h),
                "linear_attn.in_proj_z.weight": normal(cfg.value_dim, h),
                "linear_attn.in_proj_a.weight": normal(cfg.linear_num_value_heads, h),
                "linear_attn.in_proj_b.weight": normal(cfg.linear_num_value_heads, h),
                "linear_attn.conv1d.weight": normal(cfg.conv_dim, 1, cfg.linear_conv_kernel_dim),
                "linear_attn.dt_bias": torch.zeros(cfg.linear_num_value_heads),
                "linear_attn.A_log": torch.zeros(cfg.linear_num_value_heads),
                "linear_attn.out_proj.weight": normal(h, cfg.value_dim),
                "linear_attn.norm.weight": torch.ones(cfg.linear_value_head_dim),
            })
        else:
            d, q, n = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
            index_dim = cfg.indexer_head_dim
            local.update({
                "self_attn.q_proj.weight": normal(q * d * 2, h),
                "self_attn.k_proj.weight": normal(n * d, h),
                "self_attn.v_proj.weight": normal(n * d, h),
                "self_attn.o_proj.weight": normal(h, q * d),
                "self_attn.q_norm.weight": torch.zeros(d),
                "self_attn.k_norm.weight": torch.zeros(d),
                "self_attn.indexer.index_qk_proj.weight": normal((cfg.indexer_n_heads + 1) * index_dim, h),
                "self_attn.indexer.q_layernorm.weight": torch.zeros(index_dim),
                "self_attn.indexer.k_layernorm.weight": torch.zeros(index_dim),
            })
        ple_idx = cfg.ple_layer_index(layer)
        if ple_idx is not None:
            vocab = cfg.ngram_head_vocab_sizes(ple_idx)[2]
            local.update({
                "ple.ple_embedding.ngram_embedding.weight": normal(vocab, cfg.ple_embed_dim // cfg.ngram_heads),
                "ple.key_proj.weight": normal(hc, cfg.ple_embed_dim),
                "ple.value_proj.weight": normal(h, cfg.ple_embed_dim),
                "ple.norm_key.weight": torch.zeros(hc),
                "ple.norm_query.weight": torch.zeros(hc),
                "ple.norm_conv.weight": torch.zeros(hc),
                "ple.conv1d.weight": normal(hc, 1, cfg.ple_conv_kernel_size),
            })
        tensors.update({f"{base}.{key}": value for key, value in local.items()})
    return tensors


@torch.inference_mode()
def test_packed_trunk_matches_independent_eager_requests(monkeypatch):
    monkeypatch.setenv("POCKETLLM_QWEN4_INDEXER_ROW_INVARIANT", "0")
    monkeypatch.setenv("POCKETLLM_QWEN4_GDN_CUDA", "0")
    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_CUDA", "0")
    cfg = _config()
    model = build_from_state_dict(cfg, _weights(cfg), dtype=torch.bfloat16)
    packed, eager = ([model.make_cache(1, 64, tiered=tiered) for _ in range(4)] for tiered in (True, False))
    sequence = torch.randint(0, 63, (4, 29), generator=torch.Generator().manual_seed(9919))
    sequence[1, 2] = sequence[3, 7] = cfg.primary_eos_token_id
    moe_rows = []
    for layer in model.local_layers:
        original = layer.moe

        def traced(index, hidden, routes, weights, *, call=original):
            moe_rows.append((index, hidden.shape[0]))
            return call(index, hidden, routes, weights)

        layer.moe = traced

    for counts, emit in [([3, 5, 7, 9], [True] * 4), ([4, 1, 2, 4], [False, True, False, True]),
                         ([1] * 4, [True] * 4), ([2, 5, 5, 7], [True, False, True, True])]:
        rows, expected = [], []
        for index, (cache, count, emits) in enumerate(zip(eager, counts, emit, strict=True)):
            start = cache.length
            ids = sequence[index:index + 1, start:start + count]
            rows.append(ids)
            logits = model.forward(ids, cache=cache, past_len=start, last_token_only=True)
            if emits:
                expected.append(logits[0, -1])
        moe_rows.clear()
        actual = model.forward_iteration(rows, packed, emit)
        assert moe_rows == [(i, sum(counts)) for i in range(cfg.num_hidden_layers)]
        assert actual.shape == (sum(emit), cfg.vocab_size)
        torch.testing.assert_close(actual, torch.stack(expected), atol=3e-2, rtol=5e-2)
        for current, reference in zip(packed, eager, strict=True):
            assert current.length == reference.length
            torch.testing.assert_close(current.ple_token_history, reference.ple_token_history)
            torch.testing.assert_close(current.ple_states[0].conv_state, reference.ple_states[0].conv_state,
                                       atol=3e-2, rtol=5e-2)
            torch.testing.assert_close(current.layers[0].recurrent_state, reference.layers[0].recurrent_state,
                                       atol=3e-2, rtol=5e-2)
            assert current.layers[1].length == reference.length
    assert len({c.layers[0].recurrent_state.data_ptr() for c in packed}) == 4
    assert len({c.ple_states[0].conv_state.data_ptr() for c in packed}) == 4


@torch.inference_mode()
def test_iteration_prefetches_next_layer_and_leaves_decode_unchanged(monkeypatch):
    """The one-lane slot consumes only its own ticket; PLE math and conv state stay identical."""
    cfg = _config()
    cfg.ple_layer_ids = [2]
    model = build_from_state_dict(cfg, _weights(cfg), dtype=torch.bfloat16)
    caches = [model.make_cache(1, 72, tiered=True) for _ in range(2)]
    rng = torch.Generator().manual_seed(804)
    rows = torch.randint(0, 63, (1, 64), generator=rng)
    rows[0, 27] = cfg.primary_eos_token_id
    token = torch.tensor([[9]])
    expected = model.forward_iteration([rows], [caches[0]], [True])
    expected_next = model.forward_iteration([token], [caches[0]], [True])
    ple = model.local_layers[1].ple
    sequence = []

    class Lookup:
        def start(self, histories, spans):
            assert spans == [64]
            sequence.append("start")
            return ple.ngram_table(ple.hasher.row_ids(histories[0], spans[0])).flatten(-2)

        def finish(self, ticket):
            sequence.append("finish")
            return ticket

    for i, layer in enumerate(model.local_layers):
        forward = layer.forward_iteration

        def wrapped(*args, tag=i, inner=forward, **kwargs):
            sequence.append(tag)
            return inner(*args, **kwargs)

        monkeypatch.setattr(layer, "forward_iteration", wrapped)
    lookup = Lookup()
    monkeypatch.setattr(ple, "_prefill_lookup", lookup)
    monkeypatch.setattr(model, "_ple_prefillers", {1: lookup})
    actual = model.forward_iteration([rows], [caches[1]], [True])
    assert sequence == ["start", 0, 1, "finish"]
    actual_next = model.forward_iteration([token], [caches[1]], [True])
    assert sequence[-2:] == [0, 1] and len(sequence) == 6
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_next, expected_next, rtol=0, atol=0)
    torch.testing.assert_close(caches[1].ple_states[1].conv_state, caches[0].ple_states[1].conv_state, rtol=0, atol=0)


@torch.inference_mode()
def test_packed_qsa_rope_reuses_and_bounds_one_absolute_table_per_rank():
    from types import SimpleNamespace
    from relicllm.models.qwen4_exp.model import Qwen4ExpModel

    cfg = _config()
    cfg.max_position_embeddings = 8192
    attns = [SimpleNamespace(_fused_rope_prefill=True) for _ in range(2)]
    layers = [SimpleNamespace(layer_idx=i, ple=None, attn=a) for i, a in enumerate(attns)]
    model = Qwen4ExpModel(cfg, layers, embed_tokens=None, lm_head=None, final_mixer=None,
                         device=torch.device("cpu"), dtype=torch.float16)
    old_cos, old_sin = model.prepare_iteration_rope(32)
    old_packed = attns[0]._iteration_text_rope[2]
    cos, sin = model.prepare_iteration_rope(5000)
    repacked = attns[0]._iteration_text_rope[2]
    half = cfg.rotary_dim // 2
    assert attns[0]._iteration_text_rope[0] is cos and attns[0]._iteration_text_rope[1] is sin
    assert attns[1]._iteration_text_rope[2] is repacked and repacked.shape == (4096, cfg.rotary_dim)
    torch.testing.assert_close(repacked[:32], old_packed, rtol=0, atol=0)
    torch.testing.assert_close(cos[:, :32], old_cos, rtol=0, atol=0)
    torch.testing.assert_close(sin[:, :32], old_sin, rtol=0, atol=0)
    torch.testing.assert_close(repacked, torch.cat((cos[0, :4096, :half], sin[0, :4096, :half]), dim=-1),
                               rtol=0, atol=0)
    assert model.prepare_iteration_rope(128)[0] is cos and attns[0]._iteration_text_rope[2] is repacked


@torch.inference_mode()
def test_iteration_refuses_aliasing_and_capacity_before_mutating_a_lane():
    cfg = _config()
    model = build_from_state_dict(cfg, _weights(cfg), dtype=torch.bfloat16)
    cache = model.make_cache(1, 4, tiered=True)
    row = torch.ones((1, 3), dtype=torch.long)
    with pytest.raises(ValueError, match="share a mutable cache"):
        model.forward_iteration([row, row], [cache, cache], [True, True])
    assert cache.length == 0
    assert model.forward_iteration([row], [cache], [False]) is None
    with pytest.raises(ValueError, match="reserved context"):
        model.forward_iteration([row], [cache], [True])
    assert cache.length == 3
