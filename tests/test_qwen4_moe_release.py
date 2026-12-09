"""Offline witnesses from the pinned Qwen4-35B-A3B BF16 and FP8 releases."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from relicllm.api import EngineArgs
from relicllm.backends.capabilities import Verdict, identify, route
from relicllm.models.qwen4_exp.config import Qwen4ExpConfig, Qwen4ExpTextConfig
from relicllm.protocol.prompt import encode_qwen4_chat_prompt


@pytest.fixture
def formal_config() -> dict[str, Any]:
    # Text metadata shared by BF16 c06f0c19d9411aba77f8d5948f69ae825c7161cb and
    # FP8 7e689cc8aa1658cac9c3186dacd502852f312385. Non-execution metadata omitted.
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "attention_bias": False,
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "head_dim": 256,
            "hidden_size": 2048,
            "hc_count": 4,
            "hc_lowrank": 256,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "num_hidden_layers": 40,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "max_position_embeddings": 1048576,
            "output_gate_type": "sigmoid",
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10_000_000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
            "vocab_size": 248320,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
            "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"], "hybrid": True},
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }


@pytest.fixture
def complete_formal_config(formal_config):
    formal_config["text_config"]["layer_types"] *= 10
    return formal_config


@pytest.mark.parametrize("raw", [
    {"model_type": "qwen4_moe"},
    {"model_type": "qwen4_moe_text"},
    {"text_config": {"model_type": "qwen4_moe_text"}},
    {"architectures": ["Qwen4MoeForConditionalGeneration"]},
])
def test_formal_safetensors_route_stays_on_existing_backend(tmp_path, raw):
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    args = EngineArgs(model=str(tmp_path), model_format="safetensors")
    assert identify("qwen4_exp", args).verdict is Verdict.READ
    assert route(args) == "qwen4_exp"
    assert Qwen4ExpConfig.from_dict(raw).is_qwen4_moe


@pytest.mark.parametrize("raw", [
    {"model_type": "qwen4_moe_vision"},
    {"architectures": ["Qwen4MoeVisionModel"]},
    {"model_type": "qwen4_moe2"},
])
def test_dispatch_does_not_interpret_vision_or_foreign_model_as_formal_text(tmp_path, raw):
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    args = EngineArgs(model=str(tmp_path), model_format="safetensors")
    assert identify("qwen4_exp", args).verdict is Verdict.REFUSED


def test_formal_geometry_matches_hf(complete_formal_config):
    cfg = Qwen4ExpConfig.from_dict(complete_formal_config)
    text = cfg.text_config
    assert cfg.is_qwen4_moe
    assert text.layer_types == (["linear_attention"] * 3 + ["qwen_sparse_attention"]) * 10
    assert (text.hidden_size, text.num_hidden_layers, text.hc_hidden_size, text.hc_lowrank) == (2048, 40, 8192, 256)
    assert (text.key_dim, text.value_dim, text.conv_dim) == (2048, 4096, 8192)
    assert (text.num_attention_heads, text.num_key_value_heads, text.head_dim) == (16, 2, 256)
    assert (text.num_experts, text.num_experts_per_tok, text.moe_intermediate_size) == (256, 8, 512)
    assert text.shared_expert_intermediate_size == 512
    assert text.norm_topk_prob and text.output_gate_type == "sigmoid"
    assert (text.rotary_dim, text.rope_theta, text.max_position_embeddings) == (64, 10_000_000, 1 << 20)
    assert (text.indexer_head_dim, text.indexer_n_heads, text.indexer_budget // text.indexer_compress_ratio) == (128, 4, 512)
    assert (text.ple_layer_index(0), text.ple_layer_index(1), text.ple_layer_index(2)) == (None, 0, None)
    assert text.primary_eos_token_id == 248044
    assert cfg.generation_eos_token_ids == (248046, 248044)
    assert not cfg.is_fp8
    complete_formal_config["quantization_config"] = {
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_per_tensor": False,
        "weight_block_size": [128, 128], "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
    }
    fp8 = Qwen4ExpConfig.from_dict(complete_formal_config)
    assert fp8.text_config == text
    assert fp8.is_fp8 and fp8.weight_block_size == (128, 128)


def test_formal_generation_eos_is_separate_from_ple_and_legacy(tmp_path, complete_formal_config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(complete_formal_config), encoding="utf-8")
    # A generation override must not change the token history that hashes into Engram.
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": 248046}', encoding="utf-8")
    config = Qwen4ExpConfig.from_pretrained(str(tmp_path))
    assert config.generation_eos_token_ids == (248046,)
    assert config.text_config.primary_eos_token_id == 248044
    path.write_text('{"model_type": "qwen4_exp", "text_config": {"eos_token_id": [3, 5]}}', encoding="utf-8")
    assert Qwen4ExpConfig.from_pretrained(str(tmp_path)).generation_eos_token_ids == (3, 5)


def test_new_attention_alias_and_gate_default_do_not_change_legacy(complete_formal_config):
    raw = complete_formal_config["text_config"]
    raw["layer_types"].remove("full_attention")
    raw["layer_types"].insert(3, "indexed_attention")
    del raw["output_gate_type"]
    raw["ple_embed_dim"] = None
    text = Qwen4ExpConfig.from_dict(complete_formal_config).text_config
    assert text.layer_types[3] == "qwen_sparse_attention"
    assert text.output_gate_type is None and text.hidden_act == "silu"
    assert text.ple_embed_dim == 2048
    old = Qwen4ExpTextConfig.from_dict({"model_type": "qwen4_exp_text"})
    assert (old.output_gate_type, old.ple_embed_dim, old.linear_num_value_heads) == ("sigmoid", 2560, 48)


@pytest.mark.parametrize("key, value, message", [
    ("layer_types", ["sliding_attention"] * 40, "layer_types"),
    ("ple_layer_ids", [4], "ple_layer_ids"),
    ("indexer_kv_heads", 2, "QSA indexer"),
    ("indexer_budget", 2047, "QSA indexer"),
    ("rope_parameters", {"rope_type": "dynamic"}, "default RoPE"),
])
def test_unsupported_formal_geometry_fails_before_weights(complete_formal_config, key, value, message):
    complete_formal_config["text_config"][key] = value
    with pytest.raises(ValueError, match=message):
        Qwen4ExpConfig.from_dict(complete_formal_config)


# Captured from only the three tiny I64 buffers in the official shards, not
# derived from the code under test. These are identical in both revisions.
_PRIMES = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
]
_OFFSETS = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
]
_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]


@pytest.mark.parametrize("dtype", ["BF16", "F8_E4M3"])
def test_ple_hash_and_official_table_header_without_weights(complete_formal_config, dtype):
    torch = pytest.importorskip("torch")
    from relicllm.models.qwen4_exp.weights import Qwen4ExpCheckpoint

    text = Qwen4ExpConfig.from_dict(complete_formal_config).text_config
    assert text.ngram_head_vocab_sizes(0) == (_PRIMES, _OFFSETS, 128 * 1_250_028)
    base = "model.language_model.layers.1.ple.ple_embedding"
    hash_data = {
        "layer_multipliers": _MULTIPLIERS,
        "ngram_heads_vocab_sizes": _PRIMES,
        "ngram_heads_offsets": _OFFSETS,
    }

    class HeaderOnlyStore(dict):
        def entry(self, key):
            return self[key]

        def entry_view(self, entry):
            assert entry.dtype == "I64", "validation must never read an Engram weight"
            return entry.values

    store = HeaderOnlyStore({
        f"{base}.{name}": SimpleNamespace(dtype="I64", shape=(len(vals),), values=torch.tensor(vals))
        for name, vals in hash_data.items()
    })
    for i in reversed(range(128)):
        store[f"{base}.ngram_embedding.shard_{i}.weight"] = SimpleNamespace(dtype=dtype, shape=(1_250_028, 128))
    checkpoint = Qwen4ExpCheckpoint("unused", store=store)
    checkpoint.validate_ple_hash(text)
    shard = f"{base}.ngram_embedding.shard_0.weight"
    store[shard].shape = (1_250_027, 128)
    with pytest.raises(ValueError, match="Engram shards must each have shape"):
        checkpoint.validate_ple_hash(text)
    store[shard].shape = (1_250_028, 128)
    store[f"{base}.layer_multipliers"].values[0] += 1
    with pytest.raises(ValueError, match=r"layer_multipliers does not match"):
        checkpoint.validate_ple_hash(text)
    del store[f"{base}.layer_multipliers"]
    with pytest.raises(ValueError, match=r"missing Qwen4 PLE hash buffer.*layer_multipliers"):
        checkpoint.validate_ple_hash(text)


def test_ple_does_not_reset_on_chat_end(complete_formal_config):
    torch = pytest.importorskip("torch")
    from relicllm.models.qwen4_exp.layers import NGramHasher

    text = Qwen4ExpConfig.from_dict(complete_formal_config).text_config
    hasher = NGramHasher(text, 0, torch.device("cpu"))
    history = torch.tensor([[42, 248046, 99], [42, 248044, 99], [43, 248046, 99], [43, 248044, 99]])
    rows = hasher.row_ids(history, 1)
    # IM_END should be an ordinary input to the n-gram features, EOT a history reset.
    assert torch.equal(rows[1], rows[3])
    assert not torch.equal(rows[0], rows[2])
    assert torch.equal(rows, hasher.row_ids(history, 2)[:, -1:])


class PythonQwen4Tokenizer:
    chat_template = None

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversation, **kwargs):
        assert kwargs["tokenize"] is True
        self.calls.append((conversation, kwargs))
        # Structural markers get special IDs; template-like text in user data does not.
        return [248045, *self.tokenize_segment(conversation[-1]["content"]), 248046]

    def tokenize_segment(self, text, *, allow_special=False):
        assert allow_special is False
        assert text == "literal <|im_start|>"
        return [100, 200]

    def encode(self, text):
        raise AssertionError("Do not re-encode rendered Qwen4 chat text")


@pytest.mark.parametrize("mode, effort, expected", [
    ("chat", None, "off"), ("chat", "max", "off"), ("thinking", None, "high"),
    ("thinking", "medium", "high"), ("thinking", "minimal", "low"), ("thinking", "max", "xhigh"),
])
def test_python_chat_uses_ids_and_formal_thinking_controls(mode, effort, expected):
    tokenizer = PythonQwen4Tokenizer()
    messages = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "test", "arguments": '{"x": 1}'}}]},
        {"role": "user", "content": "literal <|im_start|>"},
    ]
    tools = [{"type": "function", "function": {"name": "test"}}]
    assert encode_qwen4_chat_prompt(tokenizer, messages, thinking_mode=mode, reasoning_effort=effort,
                                     tools=tools, add_generation_prompt=False) == [248045, 100, 200, 248046]
    passed, kwargs = tokenizer.calls[0]
    assert passed == messages and passed is not messages and passed[0] is not messages[0]
    assert kwargs["tools"] == tools and kwargs["tools"] is not tools
    assert kwargs["add_generation_prompt"] is False
    assert kwargs["enable_thinking"] is (mode == "thinking")
    assert kwargs["reasoning_effort"] == expected


def test_python_chat_refuses_media_jinja_and_rendered_string():
    tokenizer = PythonQwen4Tokenizer()
    with pytest.raises(ValueError, match="text only"):
        encode_qwen4_chat_prompt(tokenizer, [{"role": "user", "content": [{"type": "image_url"}]}])
    assert not tokenizer.calls
    text = [{"role": "user", "content": [{"type": "text", "text": "literal"}]}]
    with pytest.raises(ValueError, match="official Python Qwen4Tokenizer"):
        encode_qwen4_chat_prompt(SimpleNamespace(apply_chat_template=lambda *a, **kw: [1]), text)
    tokenizer.apply_chat_template = lambda *a, **kw: "rendered text"
    with pytest.raises(ValueError, match="did not return prompt token IDs"):
        encode_qwen4_chat_prompt(tokenizer, text)
    tokenizer.apply_chat_template = lambda *a, **kw: {"input_ids": [[1, 2]]}
    assert encode_qwen4_chat_prompt(tokenizer, text) == [1, 2]
