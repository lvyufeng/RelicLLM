"""CPU-only wire and accounting checks for the Qwen4 TP2 Marlin serving bank."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from relicllm.loader.safetensors import MmapSafetensors
from relicllm.models.qwen4_exp import marlin_moe

PREFIX = "model.language_model"
LAYERS = (2, 7)
# Smaller checkpoint fixtures preserve the same K/2 packing and 16-channel group boundaries.
HIDDEN, INTER, EXPERTS = 32, 64, 4


def _key(layer, expert, projection, suffix):
    return f"{PREFIX}.layers.{layer}.mlp.experts.{expert}.{projection}.{suffix}"


@pytest.fixture(autouse=True)
def _no_a4(monkeypatch):
    monkeypatch.delenv("POCKETLLM_NVFP4_A4", raising=False)


@pytest.fixture
def small_geometry(monkeypatch):
    monkeypatch.setattr(marlin_moe, "_QWEN4_GEOMETRY", (HIDDEN, INTER, EXPERTS))


def _checkpoint(tmp_path, layers=LAYERS):
    tensors = {}
    for layer in layers:
        for expert in range(EXPERTS):
            for j, projection in enumerate(("gate_proj", "up_proj", "down_proj")):
                n, k = (HIDDEN, INTER) if j == 2 else (INTER, HIDDEN)
                seed = 11 * layer + 17 * expert + 23 * j
                words = ((torch.arange(n)[:, None] * 5 + torch.arange(k // 2) * 7 + seed) % 256).byte()
                groups = ((torch.arange(n)[:, None] * 13 + torch.arange(k // 16) * 5 + seed) % 119 + 8).byte()
                # Equal gate/up; a different down scale. Mix scalar and length-one headers.
                global_ = torch.tensor((5 * layer + expert + 1 + (10 if j == 2 else 0)) / 1024)
                tensors[_key(layer, expert, projection, "weight")] = words.contiguous()
                tensors[_key(layer, expert, projection, "weight_scale")] = groups.view(torch.float8_e4m3fn).contiguous()
                tensors[_key(layer, expert, projection, "weight_scale_2")] = global_ if j == 0 else global_[None]
                tensors[_key(layer, expert, projection, "input_scale")] = torch.tensor([.25 * (j + 1)])
    save_file(tensors, tmp_path / "model.safetensors")
    return MmapSafetensors(str(tmp_path)), tensors


def _bank(rank=0, device="cpu"):
    return marlin_moe.MarlinNvFp4ExpertBank(
        hidden=HIDDEN, inter=INTER, experts=EXPERTS, rank=rank, world_size=2, device=device,
    )


class _FakeMarlin:
    def __init__(self):
        self.packed = []
        self.calls = []

    def prepare(self, *tensors):
        gu, gs, gg, dn, ds, dg = tensors
        i = INTER // 2
        assert gu.shape == (EXPERTS, 2 * i, HIDDEN // 2)
        assert gs.shape == (EXPERTS, 2 * i, HIDDEN // 16)
        assert dn.shape == (EXPERTS, HIDDEN, i // 2)
        assert ds.shape == (EXPERTS, HIDDEN, i // 16)
        assert gg.shape == dg.shape == (EXPERTS,)
        assert gu.dtype == gs.dtype == dn.dtype == ds.dtype == torch.uint8
        assert gg.dtype == dg.dtype == torch.float32
        assert all(t.is_contiguous() and t.device.type == "cpu" for t in tensors)
        self.packed.append(tensors)
        return tensors

    def forward(self, x, packed, weights, indices):
        assert x.dtype == torch.float16 and weights.dtype == torch.float32
        assert x.is_contiguous() and weights.is_contiguous() and indices.is_contiguous()
        assert x.data_ptr() % 16 == 0
        self.calls.append((x, packed, weights, indices))
        return (x + 0.5).to(torch.float16)

    def ops(self, device):
        assert device.type == "cpu"
        return self.prepare, self.forward


def test_tp2_load_owns_exact_raw_bytes_for_every_expert(tmp_path, small_geometry, monkeypatch):
    native = _FakeMarlin()
    monkeypatch.setattr(marlin_moe, "_marlin_ops", native.ops)
    store, tensors = _checkpoint(tmp_path)
    bank0, bank1 = _bank(0), _bank(1)
    assert len(bank0) == bank0.resident_bytes == bank0.calls == 0
    bank0.load(store, prefix=PREFIX, layer_indices=LAYERS)
    bank1.load(store, prefix=PREFIX, layer_indices=LAYERS)
    assert len(native.packed) == 2 * len(LAYERS)
    i = INTER // 2
    for bank in (bank0, bank1):
        assert len(bank) == len(LAYERS)
        assert bank.resident_bytes == sum(t.nbytes for packed in bank._layers.values() for t in packed)
        assert bank.cache_hits == bank.cache_capacity == bank.stage_bytes == bank.stage_calls == 0
        for layer in LAYERS:
            gu, gs, gg, dn, ds, dg = bank._layers[layer]
            lo, hi = bank.rank * i, (bank.rank + 1) * i
            for expert in range(EXPERTS):
                # Both ranks must pack even and odd experts without changing global ID order.
                for start, projection in ((0, "gate_proj"), (i, "up_proj")):
                    gq = tensors[_key(layer, expert, projection, "weight")]
                    sc = tensors[_key(layer, expert, projection, "weight_scale")].view(torch.uint8)
                    assert torch.equal(gu[expert, start : start + i], gq[lo:hi])
                    assert torch.equal(gs[expert, start : start + i], sc[lo:hi])
                down = tensors[_key(layer, expert, "down_proj", "weight")]
                down_scale = tensors[_key(layer, expert, "down_proj", "weight_scale")].view(torch.uint8)
                assert torch.equal(dn[expert], down[:, lo // 2 : hi // 2])
                assert torch.equal(ds[expert], down_scale[:, lo // 16 : hi // 16])
                assert gg[expert] == tensors[_key(layer, expert, "gate_proj", "weight_scale_2")]
                assert dg[expert] == tensors[_key(layer, expert, "down_proj", "weight_scale_2")].reshape(())
    assert not store._views, "bank must not keep reconstructed or raw expert tensors in the reader cache"
    with pytest.raises(RuntimeError, match="already loaded"):
        bank0.load(store, prefix=PREFIX, layer_indices=LAYERS)


def test_real_tp2_geometry_resident_accounting_and_rejections(monkeypatch):
    args = dict(hidden=2048, inter=512, experts=256, rank=1, world_size=2, device="cuda:1")
    bank = marlin_moe.MarlinNvFp4ExpertBank(**args)
    assert bank.inter == 512 and bank.local_inter == 256 and bank.num_experts == 256
    assert bank.layer_bytes == 226_494_464
    assert 40 * bank.layer_bytes == 9_059_778_560
    assert bank.resident_bytes == 0
    for override, expected in (
        ({"world_size": 1}, "requires TP2"),
        ({"world_size": 4}, "requires TP2"),
        ({"rank": 2}, "requires TP2"),
        ({"inter": 256}, "full inter=512"),
        ({"hidden": 1024}, "hidden=2048"),
        ({"experts": 128}, "experts=256"),
        ({"swiglu_limit": 7.0}, "does not support SwiGLU clipping"),
        ({"swiglu_limit": float('nan')}, "does not support SwiGLU clipping"),
    ):
        with pytest.raises(ValueError, match=expected):
            marlin_moe.MarlinNvFp4ExpertBank(**(args | override))
    monkeypatch.setenv("POCKETLLM_NVFP4_A4", "1")
    with pytest.raises(ValueError, match="W4A16"):
        marlin_moe.MarlinNvFp4ExpertBank(**args)


@pytest.mark.parametrize("activation_dtype,index_dtype", [
    (torch.bfloat16, torch.int64), (torch.float16, torch.int32), (torch.float32, torch.int64),
])
def test_dispatch_passes_all_global_routes_and_restores_model_dtype(
    tmp_path, small_geometry, monkeypatch, activation_dtype, index_dtype,
):
    native = _FakeMarlin()
    monkeypatch.setattr(marlin_moe, "_marlin_ops", native.ops)
    store, _ = _checkpoint(tmp_path)
    bank = _bank(1)
    bank.load(store, prefix=PREFIX, layer_indices=LAYERS)
    # A contiguous but misaligned half view is legal at the bank boundary.
    pooled = torch.arange(1 + 2 * HIDDEN, dtype=torch.float32).to(activation_dtype) / 32
    if activation_dtype != torch.float16:
        x = pooled[1:].reshape(HIDDEN, 2).T
    else:
        x = pooled[1:].reshape(2, HIDDEN)
    indices = torch.tensor([[0, 2], [3, 1], [-1, 0]], dtype=index_dtype).T
    weights = torch.tensor([[.6, .2], [.4, .3], [0., .5]], dtype=torch.bfloat16).T

    def no_item(*_args, **_kwargs):
        pytest.fail("the forward path read back a tensor scalar")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", no_item)
        got = bank(LAYERS[-1], x, indices, weights)
    torch.testing.assert_close(got, (x.half() + 0.5).to(activation_dtype), rtol=0, atol=0)
    assert got.dtype == activation_dtype
    packed_x, packed, packed_w, packed_ids = native.calls[0]
    assert packed is native.packed[-1]
    assert torch.equal(packed_x, x.half()) and torch.equal(packed_w, weights.float())
    assert torch.equal(packed_ids, indices) and packed_ids.dtype == index_dtype
    assert bank.calls == bank.grouped_calls == 1
    assert bank.stage_bytes == bank.stage_calls == 0
    with pytest.raises(RuntimeError, match="no layer .* no staging fallback"):
        bank(9, x, indices, weights)
    with pytest.raises(ValueError, match="activation rows"):
        bank(LAYERS[-1], x[:0], indices[:0], weights[:0])
    with pytest.raises(ValueError, match="top_k"):
        bank(LAYERS[-1], x, indices[:, :1].expand(2, 9), weights[:, :1].expand(2, 9))
    assert len(native.packed) == len(LAYERS) and bank.calls == bank.grouped_calls == 1


@pytest.mark.parametrize("corruption,suffix,expected", [
    ("missing", "weight", "incomplete.*weight"),
    ("dtype", "weight", "expected U8"),
    ("shape", "weight_scale", "expected F8_E4M3"),
    ("nbytes", "weight_scale_2", "expected F32"),
    ("unequal", "weight_scale_2", "requires equal gate/up"),
    ("nan", "weight_scale_2", "invalid .*weight_scale_2"),
    ("zero", "input_scale", "invalid .*input_scale"),
])
def test_rejects_late_layer_headers_and_globals_before_repack(
    tmp_path, small_geometry, monkeypatch, corruption, suffix, expected,
):
    store, tensors = _checkpoint(tmp_path)
    key = _key(LAYERS[-1], EXPERTS - 1, "up_proj", suffix)
    entry = store.entry(key)
    if corruption == "missing":
        del store.entries[key]
    elif corruption == "dtype":
        store.entries[key] = replace(entry, dtype="I8")
    elif corruption == "shape":
        store.entries[key] = replace(entry, shape=entry.shape[::-1])
    elif corruption == "nbytes":
        store.entries[key] = replace(entry, end=entry.end + 4)
    else:
        # Match the metadata but read a single bad scalar instead of mutating mmap.
        entry_view = store.entry_view
        replacement = torch.tensor([0 if corruption == "zero" else (float('nan') if corruption == "nan" else 1.)],
                                   dtype=torch.float32)
        assert tensors[key].shape == replacement.shape
        monkeypatch.setattr(store, "entry_view", lambda e: replacement if e is entry else entry_view(e))
    monkeypatch.setattr(marlin_moe, "_marlin_ops", lambda *_: pytest.fail("bad checkpoint acquired CUDA ops"))
    bank = _bank()
    with pytest.raises(ValueError, match=expected):
        bank.load(store, prefix=PREFIX, layer_indices=LAYERS)
    assert len(bank) == bank.resident_bytes == 0


def test_repack_failure_publishes_no_partial_bank(tmp_path, small_geometry, monkeypatch):
    native = _FakeMarlin()
    store, _ = _checkpoint(tmp_path)
    key = _key(LAYERS[-1], EXPERTS - 1, "down_proj", "weight_scale")
    entry = store.entry(key)
    entry_view = store.entry_view
    corrupt = entry_view(entry).view(torch.uint8).clone()
    corrupt[0, -1] = 0x7F
    corrupt = corrupt.view(torch.float8_e4m3fn)
    monkeypatch.setattr(store, "entry_view", lambda e: corrupt if e is entry else entry_view(e))
    monkeypatch.setattr(marlin_moe, "_marlin_ops", native.ops)
    bank = _bank(1)
    with pytest.raises(ValueError, match="E4M3 group scale in layer 7 on rank 1"):
        bank.load(store, prefix=PREFIX, layer_indices=LAYERS)
    assert len(native.packed) == 1 and len(bank) == bank.resident_bytes == 0
    assert bank._forward is None


@pytest.mark.parametrize("reserve_layers", [0, 5])
def test_startup_reserves_peak_pack_space_without_cuda(tmp_path, small_geometry, monkeypatch, reserve_layers):
    store, _ = _checkpoint(tmp_path)
    bank = _bank(device="cuda:1")
    required = len(LAYERS) * bank.layer_bytes
    reserve = reserve_layers * bank.layer_bytes
    free = required + max(reserve, 2 * bank.layer_bytes) - 1
    monkeypatch.setattr(marlin_moe, "_marlin_ops", lambda _: (None, None))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free, 2 * free))
    monkeypatch.setattr(bank, "_pack_layer", lambda *_: pytest.fail("started packing without GPU headroom"))
    with pytest.raises(RuntimeError, match="load/reserve space.*no offload fallback"):
        bank.load(store, prefix=PREFIX, layer_indices=LAYERS, reserve_bytes=reserve)
    assert len(bank) == bank.resident_bytes == 0
