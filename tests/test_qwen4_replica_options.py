"""Qwen4 FP8 KV launch, placement, and scale checks without a GPU."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from relicllm.api import ConfigurationError, EngineArgs, UnsupportedFeatureError
from relicllm.backends import qwen4_exp_backend as qwen4
from relicllm.models.qwen4_exp import tiered_qsa
from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from relicllm.models.qwen4_exp.model import Qwen4ExpDecoderLayer, Qwen4ExpModel


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "POCKETLLM_QWEN4_KV_FP8", "POCKETLLM_QWEN4_DEVICE_KV_MIB",
        "POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB", "POCKETLLM_QWEN4_QSA_REUSE_INDEX_PAGES",
        "POCKETLLM_QWEN4_SKIP_REDUCE", "POCKETLLM_QWEN4_VERIFY_ROW_INVARIANT",
        "POCKETLLM_QWEN4_INDEXER_BUDGET", *qwen4._ITERATION_FLAGS,
    ):
        monkeypatch.delenv(key, raising=False)


def _args(**overrides):
    return EngineArgs(**(dict(model="/unused/qwen4", backend="qwen4_exp", device="cuda",
                             enable_batching=True, backend_options={"expert_nvfp4": True}) | overrides))


def _backend(**overrides):
    return qwen4.Qwen4ExpBackend(_args(**overrides))


def _formal_config(native=1_048_576):
    return SimpleNamespace(is_qwen4_moe=True, text_config=SimpleNamespace(
        max_position_embeddings=native, vocab_size=248320, indexer_budget=2048,
        indexer_compress_ratio=4, indexer_kv_heads=1,
    ))


@pytest.mark.parametrize("requested,env,expected", [
    ("auto", None, "bfloat16"), ("auto", "0", "bfloat16"), ("bf16", None, "bfloat16"),
    ("auto", "1", "fp8_e4m3"), ("fp8", None, "fp8_e4m3"), ("fp8_e4m3", "1", "fp8_e4m3"),
])
def test_resolve_kv_at_construction(monkeypatch, requested, env, expected):
    if env is not None:
        monkeypatch.setenv(tiered_qsa.KV_FP8_ENV, env)
    backend = _backend(kv_cache_dtype=requested)
    assert backend._model_dtype is torch.bfloat16
    assert backend._kv_cache_dtype == expected
    assert backend._tiered_qsa_launch.fp8_kv == (expected == "fp8_e4m3")


@pytest.mark.parametrize("requested,env", [("bf16", "1"), ("bfloat16", "1"), ("fp8", "0"), ("fp8_e4m3", "0")])
def test_refuse_cli_env_conflicts(monkeypatch, requested, env):
    monkeypatch.setenv(tiered_qsa.KV_FP8_ENV, env)
    with pytest.raises(ConfigurationError, match="conflicts with POCKETLLM_QWEN4_KV_FP8"):
        _backend(kv_cache_dtype=requested)


@pytest.mark.parametrize("requested", ["fp8_e5m2", "fp8_inc", "fp8_ds_mla", "float8_e4m3fn", "int8", "nvfp4", "half"])
def test_no_other_vllm_kv_spellings(requested):
    with pytest.raises(UnsupportedFeatureError, match="kv_cache_dtype=.* is unsupported"):
        _backend(kv_cache_dtype=requested)


@pytest.mark.parametrize("overrides,match", [
    ({"enable_batching": False}, "token iteration"),
    ({"device": "cpu"}, "CUDA SM75"),
    ({"attention_window": 64}, "windows and sinks"),
    ({"attention_window": 64, "attention_sink_tokens": 4}, "windows and sinks"),
    ({"speculative_method": "mtp", "speculative_tokens": 3}, "does not support MTP"),
])
def test_fp8_refuses_incompatible_launches(overrides, match):
    with pytest.raises(UnsupportedFeatureError, match=match):
        _backend(kv_cache_dtype="fp8", **overrides)


def test_injected_default_loader_keeps_its_interface():
    kwargs = dict(loader=lambda *_: None)
    backend = qwen4.Qwen4ExpBackend(_args(device="cpu", backend_options={}), **kwargs)
    assert backend._model_dtype is torch.bfloat16 and backend._kv_cache_dtype == "bfloat16"
    with pytest.raises(UnsupportedFeatureError, match="native loader"):
        qwen4.Qwen4ExpBackend(_args(kv_cache_dtype="fp8"), **kwargs)


def test_launch_validation_checks_sm75_and_native_context(monkeypatch):
    backend = _backend(dtype="half", kv_cache_dtype="fp8", max_model_len=1_048_576)
    backend._ctx = SimpleNamespace(pp_size=1)
    backend._world = 2
    backend._device = torch.device("cuda:1")
    backend._config = _formal_config()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    backend._check_iteration_model()  # The four-K optimized reader is not the context limit.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    with pytest.raises(UnsupportedFeatureError, match="SM75"):
        backend._check_iteration_model()
    backend._max_seq_len += 1
    with pytest.raises(ConfigurationError, match="exceeds the .* Qwen4 context"):
        backend._check_iteration_model()
    backend._max_seq_len = torch.iinfo(torch.int32).max
    backend._config = _formal_config(backend._max_seq_len)
    with pytest.raises(ConfigurationError, match="int32 position"):
        backend._check_iteration_model()


def test_tp_contract_and_details_use_frozen_dtypes_and_flags(monkeypatch):
    monkeypatch.setenv(tiered_qsa.KV_FP8_ENV, "1")
    monkeypatch.setenv("POCKETLLM_QWEN4_DEVICE_KV_MIB", "3.5")
    monkeypatch.setenv("POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB", "2")
    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_REUSE_INDEX_PAGES", "1")
    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_PAGED_PREFILL", "1")
    backend = _backend(dtype="half")
    backend._config = _formal_config()
    original = backend._iteration_contract()
    monkeypatch.setenv(tiered_qsa.KV_FP8_ENV, "0")
    monkeypatch.setenv("POCKETLLM_QWEN4_DEVICE_KV_MIB", "8")
    monkeypatch.setenv("POCKETLLM_QWEN4_QSA_PAGED_PREFILL", "0")
    assert backend._iteration_contract() == original
    baseline = _backend()
    baseline._config = backend._config
    assert baseline._iteration_contract() != original
    backend._build_details()
    details = backend.capabilities.details
    assert details["model_dtype"] == details["qsa_index_dtype"] == "float16"
    assert details["kv_cache_dtype"] == details["qsa_device_kv_shadow_dtype"] == "fp8_e4m3"
    assert details["qsa_host_kv_dtype"] == "bfloat16" and details["qsa_kv_scale"] == 1.0
    assert details["qsa_device_kv_limit_bytes"] == int(3.5 * (1 << 20))
    assert details["iteration_flags"]["POCKETLLM_QWEN4_QSA_PAGED_PREFILL"] is True


def test_options_are_forwarded_through_model_and_layer_to_private_caches(monkeypatch):
    cfg = Qwen4ExpTextConfig()
    layer = Qwen4ExpDecoderLayer.__new__(Qwen4ExpDecoderLayer)
    layer.config, layer.is_linear, layer.ple = cfg, False, None
    layer.attn = SimpleNamespace(num_kv_heads=1)
    model = Qwen4ExpModel(cfg, [layer], embed_tokens=None, lm_head=None, final_mixer=None,
                         device=torch.device("cpu"), dtype=torch.float16)
    launch = tiered_qsa.TieredQSALaunch(False, 1 << 20, 2 << 20, True)
    model._tiered_qsa_launch = launch
    # Even a conflicting later environment does not affect a lane allocated by the service thread.
    monkeypatch.setenv("POCKETLLM_QWEN4_DEVICE_KV_MIB", "invalid")
    monkeypatch.setenv("POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB", "invalid")
    monkeypatch.setenv(tiered_qsa.KV_FP8_ENV, "1")
    a = model.make_cache(1, 8192, tiered=True).layers[0]
    b = model.make_cache(1, 8192, tiered=True).layers[0]
    assert a is not b and a.capacity == 8192 and a.dtype is torch.float16
    assert a._device_budget == 1 << 20 and a.prefill_stage_limit_bytes == 2 << 20 and a.reuse_index_pages
    assert a._device_kv_dtype is torch.bfloat16 and not a._fp8_kv
    model._tiered_qsa_launch = tiered_qsa.TieredQSALaunch(True, 0, 0, False)
    with pytest.raises(ValueError, match="FP8 KV requires a CUDA cache"):
        model.make_cache(1, 8192, tiered=True)
    with pytest.raises(ValueError, match="within the native context"):
        model.make_cache(1, cfg.max_position_embeddings + 1, tiered=True)


def test_pinned_layout_has_implicit_scales_and_ignores_expert_and_ple_scales(tmp_path):
    tensors = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": torch.tensor(0.1),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": torch.tensor([0.25]),
        "model.language_model.layers.3.self_attn.k_proj.weight": torch.ones((2, 2), dtype=torch.bfloat16),
    }
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: shard for key in tensors}}))
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quantization": {"kv_cache_quant_algo": None}}))
    qwen4._check_unit_fp8_kv_checkpoint(str(tmp_path), {"quantization_config": {"quant_algo": "MIXED_PRECISION"}})


@pytest.mark.parametrize("leaf", ["_k_scale", "v_scale", "kv_scale", "k_proj.output_scale", "v_cache.scale", "v_zero_point"])
def test_serialized_scale_names_are_refused_even_if_index_omits_them(tmp_path, leaf):
    base = "model.language_model.layers.3.self_attn."
    shard = "model-00001-of-00001.safetensors"
    save_file({base + leaf: torch.tensor([0.25]), base + "k_proj.weight": torch.ones(1)}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {base + "k_proj.weight": shard}}))
    with pytest.raises(UnsupportedFeatureError, match="requires implicit unit scales; serialized scale"):
        qwen4._check_unit_fp8_kv_checkpoint(str(tmp_path), {})


def test_kv_format_declarations_are_refused_even_without_scale_tensors(tmp_path):
    with pytest.raises(UnsupportedFeatureError, match="config.json declares kv_cache_scheme"):
        qwen4._check_unit_fp8_kv_checkpoint(str(tmp_path), {"text_config": {"quantization_config": {
            "kv_cache_scheme": {"type": "float", "num_bits": 8},
        }}})
    path = tmp_path / "hf_quant_config.json"
    path.write_text(json.dumps({"quantization": {"kv_cache_quant_algo": "FP8"}}))
    with pytest.raises(UnsupportedFeatureError, match="hf_quant_config.json declares kv_cache_quant_algo"):
        qwen4._check_unit_fp8_kv_checkpoint(str(tmp_path), {})
    path.write_text("not valid JSON")
    with pytest.raises(ConfigurationError, match="could not verify checkpoint scale metadata"):
        qwen4._check_unit_fp8_kv_checkpoint(str(tmp_path), {})
