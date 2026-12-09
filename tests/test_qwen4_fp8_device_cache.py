"""CPU tests for opt-in device-owned FP8 storage; optional hardware transfer check."""

from __future__ import annotations

import os

import pytest
import torch

from relicllm.api import ConfigurationError, EngineArgs, UnsupportedFeatureError
from relicllm.backends.qwen4_exp_backend import Qwen4ExpBackend
from relicllm.models.qwen4_exp import tiered_qsa as qsa
from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from relicllm.models.qwen4_exp.tiered_qsa_decode import TieredQSADecodeStager


HEADS, DIM, BUDGET = 2, 8, 8
FP8_ROW_BYTES = 2 * HEADS * DIM
CFG = Qwen4ExpTextConfig(
    hidden_size=16, head_dim=DIM, num_key_value_heads=HEADS, num_attention_heads=4,
    indexer_head_dim=8, indexer_n_heads=2, indexer_kv_heads=1,
    indexer_compress_ratio=4, indexer_budget=BUDGET,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (qsa.KV_FP8_ENV, qsa.KV_GPU_ONLY_ENV, "POCKETLLM_QWEN4_DEVICE_KV_MIB",
                 "POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB", "POCKETLLM_QWEN4_QSA_REUSE_INDEX_PAGES",
                 "POCKETLLM_QWEN4_SKIP_REDUCE", "POCKETLLM_QWEN4_VERIFY_ROW_INVARIANT"):
        monkeypatch.delenv(name, raising=False)


def _cache(capacity=13, *, device="cuda:0", fp8=True, gpu_only=True, budget=None):
    size = capacity * FP8_ROW_BYTES if budget is None else budget
    return qsa.TieredQSACache(
        CFG, capacity, device, torch.float16, page_size=3, index_tile_groups=1,
        launch=qsa.TieredQSALaunch(fp8, size, 0, False, gpu_only=gpu_only),
    )


def _simulate_device_storage(monkeypatch, capacity=13, *, budget=None):
    # The constructor sees a mocked SM75 capability. Only the tensor placements
    # are CPU in numerical tests; the same cache/index/append methods run.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    monkeypatch.setattr(qsa.TieredQSACache, "_check_score_precision", lambda self: None)
    cache = _cache(capacity, budget=budget)
    cache.device = torch.device("cpu")
    return cache


def _data(rows, device="cpu", *, specials=True):
    x = torch.arange(HEADS * rows * DIM, dtype=torch.float32, device=device).view(1, HEADS, rows, DIM)
    key = ((x % 17 - 8) * .225).half()
    value = (x % 13 * .3125).half()
    if specials:
        key[0, 0, 0, :4] = torch.tensor([float('nan'), -0.0, 1.0634765625, -500.0], device=device)
        value[0, 1, -1, :2] = torch.tensor([float('nan'), float('inf')], device=device)
    raw = torch.arange(rows * CFG.indexer_head_dim, device=device, dtype=torch.float16)
    return key, value, raw.view(1, rows, CFG.indexer_head_dim)


def _pool(groups, _starts):
    return groups.float().mean(dim=2).to(groups.dtype)


def _append(cache, data, lo, hi):
    key, value, raw = data
    cache.append(key[:, :, lo:hi], value[:, :, lo:hi], raw[:, lo:hi], past_len=lo, pool_keys=_pool)


def _expected(data):
    key, value, _ = data
    rows = torch.stack((key[0].transpose(0, 1), value[0].transpose(0, 1)), dim=1)
    return rows.float().clamp(-448., 448.).to(torch.float8_e4m3fn)


def _stager(device="cpu"):
    return TieredQSADecodeStager(device, num_kv_heads=HEADS, head_dim=DIM, budget=BUDGET)


def test_launch_opt_in_and_tp_contract_are_frozen(monkeypatch):
    args = dict(model="/not/a/checkpoint", backend="qwen4_exp", device="cuda", dtype="half",
                enable_batching=True, backend_options={"expert_nvfp4": True})
    legacy = Qwen4ExpBackend(EngineArgs(**args, kv_cache_dtype="fp8"))
    assert not legacy._tiered_qsa_launch.gpu_only
    monkeypatch.setenv(qsa.KV_GPU_ONLY_ENV, "1")
    with pytest.raises(ConfigurationError, match="requires E4M3 KV"):
        Qwen4ExpBackend(EngineArgs(**args))
    monkeypatch.setenv(qsa.KV_FP8_ENV, "1")
    selected = Qwen4ExpBackend(EngineArgs(**args))
    assert selected._tiered_qsa_launch.gpu_only
    assert selected._tiered_qsa_launch != legacy._tiered_qsa_launch
    monkeypatch.setenv(qsa.KV_GPU_ONLY_ENV, "0")
    assert selected._tiered_qsa_launch.gpu_only
    selected._build_details()
    assert selected.capabilities.details["qsa_gpu_only_requested"] is True
    assert selected.capabilities.details["qsa_device_kv_dtype"] == "fp8_e4m3"
    monkeypatch.setenv(qsa.KV_GPU_ONLY_ENV, "enabled")
    with pytest.raises(ConfigurationError, match="must be 0 or 1"):
        Qwen4ExpBackend(EngineArgs(**args))
    with pytest.raises(UnsupportedFeatureError, match="requires formal Qwen4 SM75 FP8 token iteration"):
        Qwen4ExpBackend(EngineArgs(**(args | dict(dtype=None, enable_batching=False))))


def test_admission_is_full_capacity_and_cuda_sm75_only(monkeypatch):
    probes = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: probes.append(dev) or (7, 5))
    monkeypatch.setattr(qsa.TieredQSACache, "_check_score_precision", lambda self: None)
    assert not _cache(budget=13 * FP8_ROW_BYTES - 1)._try_gpu_only
    assert not _cache(budget=0)._try_gpu_only
    assert not _cache(gpu_only=False)._try_gpu_only and not probes
    exact = _cache()
    assert exact._try_gpu_only and not exact.gpu_only and exact.device_kv_bytes == 0
    assert probes == [torch.device("cuda:0")]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    assert not _cache()._try_gpu_only
    with pytest.raises(ValueError, match="requires a CUDA cache"):
        _cache(device="cpu")
    assert not _cache(device="cpu", fp8=False, gpu_only=False)._try_gpu_only


def test_resident_prefill_then_decode_append_has_no_host_read_and_preserves_codes(monkeypatch):
    cache = _simulate_device_storage(monkeypatch)
    data = _data(13)
    expected = _expected(data)

    def unexpected(*_args, **_kwargs):
        pytest.fail("device-only append reached a host/synchronization path")

    with monkeypatch.context() as mp:
        mp.setattr(cache, "_host_arena", unexpected)
        mp.setattr(cache, "_reserve_device_rows", unexpected)
        mp.setattr(torch.Tensor, "cpu", unexpected)
        mp.setattr(torch.Tensor, "item", unexpected)
        mp.setattr(torch.cuda, "synchronize", unexpected)
        _append(cache, data, 0, 7)
        assert cache.gpu_only and cache.length == 7
        bank = cache._device_kv
        assert cache.device_kv_bytes == 13 * FP8_ROW_BYTES
        assert cache.device_kv_logical_bytes == 7 * FP8_ROW_BYTES
        for row in range(7, 13):
            _append(cache, data, row, row + 1)
            assert cache._device_kv is bank
    prefix = cache.resident_prefill_kv()
    assert prefix.shape == (13, 2, HEADS, DIM) and prefix.dtype is torch.uint8
    assert torch.equal(prefix, expected.view(torch.uint8))
    assert prefix[0, 0, 0, 0].item() & 0x7F == 0x7F
    assert prefix[0, 0, 0, 1].item() == 0x80
    assert cache.stats()["gpu_only"] == 1
    assert cache.host_kv_bytes == cache.host_kv_mapped_bytes == cache.stats()["d2h_kv_bytes"] == 0
    with pytest.raises(RuntimeError, match="cannot be resized or evicted"):
        cache._reserve_device_rows(14)
    with pytest.raises(ValueError, match="exceeds capacity"):
        _append(cache, _data(14), 13, 14)
    # Normal device-aware staging decodes the same codes, without a host arena.
    ids = torch.tensor([[12, -1, 0, 12]], dtype=torch.int32)
    staged = cache.stage(ids, budget=BUDGET)
    want = expected.bfloat16()[ids.clamp_min(0).long()]
    want[ids < 0] = 0
    for got, val in zip(staged, want.unbind(2), strict=True):
        torch.testing.assert_close(got, val, equal_nan=True, rtol=0, atol=0)


def test_on_demand_host_read_and_mixed_decode_lanes_preserve_order(monkeypatch):
    resident = _simulate_device_storage(monkeypatch)
    mirror = _cache(device="cpu", fp8=False, gpu_only=False)
    data = _data(9)
    for cache in (resident, mirror):
        _append(cache, data, 0, 9)
    expected = _expected(data).bfloat16()
    rows = torch.tensor([8, 0, 8, 2], dtype=torch.int32)
    out = torch.empty(4, 2, HEADS, DIM, dtype=torch.bfloat16)
    assert resident.gather_host_kv(rows, out=out) is out
    assert torch.equal(out.view(torch.int16), expected[rows].view(torch.int16))
    with pytest.raises(IndexError, match="unwritten"):
        resident.gather_host_kv(torch.tensor([9]))  # inside capacity, outside the live prefix
    with pytest.raises(IndexError, match="unwritten"):
        resident.gather_host_kv(torch.tensor([-1]))
    with pytest.raises(ValueError, match="one-dimensional CPU integer"):
        resident.gather_host_kv(rows[None])

    indices = torch.tensor([[8, -8, 0, 2, -1]], dtype=torch.int32)
    calls = []
    gather = resident.gather_host_kv

    def traced(pos, **kw):
        calls.append(pos.tolist())
        return gather(pos, **kw)

    monkeypatch.setattr(resident, "gather_host_kv", traced)
    stager = _stager()
    with pytest.raises(IndexError, match="unwritten"):
        stager.stage((resident, mirror), (indices, torch.tensor([[9]])))
    assert not calls  # A bad later lane is detected before anyone gathers.
    (k, v), (mk, mv) = stager.stage((resident, mirror), (indices, torch.tensor([[8, 0]])))
    assert calls == [[8, 0, 2]]
    want = expected[indices.clamp_min(0).long()]
    want[indices < 0] = 0
    assert torch.equal(k.view(torch.int16), want[:, :, 0].view(torch.int16))
    assert torch.equal(v.view(torch.int16), want[:, :, 1].view(torch.int16))
    mir = mirror._host_kv[torch.tensor([[8, 0]])]
    assert torch.equal(mk.view(torch.int16), mir[:, :, 0].view(torch.int16))
    assert torch.equal(mv.view(torch.int16), mir[:, :, 1].view(torch.int16))
    assert resident.stats()["staged_unique_rows"] == 3
    assert resident.host_kv_bytes == resident.host_kv_mapped_bytes == 0
    assert mirror.host_kv_bytes == 9 * FP8_ROW_BYTES * 2
    blank, = stager.stage((resident,), (torch.full((1, 3), -1),))
    assert calls == [[8, 0, 2]] and all(torch.count_nonzero(t) == 0 for t in blank)


def test_initial_reservation_oom_and_ineligible_request_keep_the_host_policy(monkeypatch):
    data = _data(13, specials=False)
    over = _simulate_device_storage(monkeypatch, budget=12 * FP8_ROW_BYTES)
    first_oom = _simulate_device_storage(monkeypatch)
    empty = torch.empty
    attempts = []

    def fail_full(shape, *args, **kwargs):
        if shape == (13, 2, HEADS, DIM) and kwargs.get("dtype") is torch.uint8:
            attempts.append(shape)
            raise torch.cuda.OutOfMemoryError("synthetic full-reservation failure")
        return empty(shape, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", fail_full)
        for cache in (over, first_oom):
            _append(cache, data, 0, 2)
            _append(cache, data, 2, 13)
            assert not cache.gpu_only and cache.resident_prefill_kv() is None
            assert cache.host_kv_bytes == cache.host_kv_mapped_bytes == 13 * FP8_ROW_BYTES * 2
            torch.testing.assert_close(cache._host_kv, _expected(data).bfloat16(), rtol=0, atol=0)
    assert attempts == [(13, 2, HEADS, DIM)]


def test_failed_first_append_and_failed_decode_do_not_publish_unwritten_rows(monkeypatch):
    cache = _simulate_device_storage(monkeypatch)
    data = _data(13)
    original = cache._append_device_kv

    def failed(*args):
        original(*args)  # Fail after the provisional bytes and index were written.
        raise torch.cuda.OutOfMemoryError("synthetic pack failure")

    with monkeypatch.context() as mp:
        mp.setattr(cache, "_append_device_kv", failed)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="synthetic pack failure"):
            _append(cache, data, 0, 5)
    assert cache._try_gpu_only and not cache.gpu_only
    assert cache.length == cache.device_kv_bytes == cache.host_kv_mapped_bytes == cache.index_bytes == 0
    assert cache.resident_prefill_kv() is None
    _append(cache, data, 0, 7)
    bank = cache._device_kv
    before = cache.stats()
    before_prefix = cache.resident_prefill_kv().clone()
    before_tail = cache._raw_tail.clone()
    with monkeypatch.context() as mp:
        mp.setattr(cache, "_append_device_kv", failed)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="synthetic pack failure"):
            _append(cache, data, 7, 8)
    assert cache.stats() == before and cache._device_kv is bank
    assert torch.equal(cache.resident_prefill_kv(), before_prefix) and torch.equal(cache._raw_tail, before_tail)
    _append(cache, data, 7, 13)
    assert torch.equal(cache.resident_prefill_kv(), _expected(data).view(torch.uint8))
    cache.release()
    cache.release()
    assert cache.released and not cache.gpu_only
    assert cache.device_kv_bytes == cache.device_kv_logical_bytes == cache.host_kv_mapped_bytes == 0
    with pytest.raises(RuntimeError, match="released"):
        cache.gather_host_kv(torch.tensor([0]))
    with pytest.raises(RuntimeError, match="released"):
        _append(cache, data, 0, 1)


@pytest.mark.skipif(os.environ.get("POCKETLLM_TEST_QWEN4_FP8_DEVICE_CUDA") != "1", reason="opt-in SM75 check")
def test_sm75_append_and_explicit_decode_account_only_real_payloads():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires CUDA SM75")
    device = torch.device("cuda", torch.cuda.current_device())
    cache = _cache(device=device)
    data = _data(9, device=device)
    _append(cache, data, 0, 8)
    _append(cache, data, 8, 9)
    assert cache.gpu_only and cache._host_kv is None
    assert cache.stats()["d2h_kv_bytes"] == cache.host_kv_bytes == cache.host_kv_mapped_bytes == 0
    assert torch.equal(cache.resident_prefill_kv(), _expected(data).view(torch.uint8))
    ids = torch.tensor([[8, -1, 0, 1]], device=device, dtype=torch.int32)
    (k, v), = _stager(device).stage((cache,), (ids,))
    want = _expected(data).bfloat16()[ids.clamp_min(0).long()]
    want[ids < 0] = 0
    torch.testing.assert_close(k, want[:, :, 0], equal_nan=True, rtol=0, atol=0)
    torch.testing.assert_close(v, want[:, :, 1], equal_nan=True, rtol=0, atol=0)
    stats = cache.stats()
    assert stats["d2h_index_bytes"] == ids.nbytes
    assert stats["h2d_index_bytes"] == 3 * ids.element_size()
    assert stats["d2h_kv_bytes"] == 3 * FP8_ROW_BYTES  # No padding or whole prefix downloaded.
    assert stats["h2d_kv_bytes"] == 4 * FP8_ROW_BYTES * 2  # BF16 output including padding.
    assert cache.host_kv_bytes == cache.host_kv_mapped_bytes == 0
