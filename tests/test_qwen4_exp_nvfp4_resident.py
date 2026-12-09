"""Contract and TP tests for the direct ModelOpt NVFP4 resident rows bank."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from relicllm.loader.safetensors import MmapSafetensors
from relicllm.models.qwen4_exp.builder import build_heterogeneous
from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig
from relicllm.models.qwen4_exp.nvfp4_moe import NvFp4ExpertBank, _GroupedPrefill

PREFIX = "model.language_model"
HIDDEN, INTER, EXPERTS = 32, 16, 6
LAYERS = (1, 3)
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


@pytest.fixture(autouse=True)
def _baseline_environment(monkeypatch):
    for name in ("POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS", "POCKETLLM_QWEN4_NVFP4_GROUPED_WORKSPACE_MIB",
                 "POCKETLLM_QWEN4_NVFP4_EXACT_FAST", "POCKETLLM_NVFP4_A4"):
        monkeypatch.delenv(name, raising=False)


def _key(layer, expert, projection, tensor):
    return f"{PREFIX}.layers.{layer}.mlp.experts.{expert}.{projection}.{tensor}"


def _unpack(codes, scales):
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
    return table[nibbles.long()] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)


def _fixture(hidden=HIDDEN, inter=INTER, experts=EXPERTS, layers=LAYERS):
    generator = torch.Generator().manual_seed(89301)
    tensors, reference = {}, {}
    for layer in layers:
        for expert in range(experts):
            projections = []
            for j, projection in enumerate(PROJECTIONS):
                out_dim, in_dim = (hidden, inter) if j == 2 else (inter, hidden)
                codes = torch.randint(0, 256, (out_dim, in_dim // 2), dtype=torch.uint8, generator=generator)
                scales = (torch.randint(1, 5, (out_dim, in_dim // 16), generator=generator) / 32).to(torch.float8_e4m3fn)
                scalar = torch.tensor((.001 + (expert + 1) * (.0037, .0059, .0022)[j]) * (layer + 1))
                tensors[_key(layer, expert, projection, "weight")] = codes
                tensors[_key(layer, expert, projection, "weight_scale")] = scales
                tensors[_key(layer, expert, projection, "weight_scale_2")] = scalar if j == 0 else scalar.reshape(1)
                tensors[_key(layer, expert, projection, "input_scale")] = torch.tensor(.0003 * (j + expert + 1))
                projections.append(_unpack(codes, scales).double() * scalar.double())
            reference[layer, expert] = projections
    return tensors, reference


def _write(tmp_path, tensors):
    save_file(tensors, tmp_path / "model.safetensors")
    return MmapSafetensors(str(tmp_path))


class _CpuRows:
    """Exercise the native wire contract with an independent dequantization oracle."""

    def __init__(self):
        self.calls = []

    def nvfp4_moe_token_forward(self, *_args):
        pytest.fail("resident multirow must not call the single-token binding")

    def nvfp4_moe_rows_forward(self, x, ids, weights, gq, gs, uq, us, dq, ds, start, clip, xs, dscl, gu, down, a4):
        assert x.dtype == weights.dtype == torch.float32 and ids.dtype == torch.int64
        assert x.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()
        assert ids.shape == weights.shape and ids.shape[0] == x.shape[0]
        assert all(t.dtype == torch.uint8 and t.is_contiguous() for t in (gq, gs, uq, us, dq, ds))
        assert gu.dtype == down.dtype == torch.float32
        assert start == 0 and xs == dscl == 1.0 and a4 is False
        self.calls.append((ids.clone(), tuple(t.data_ptr() for t in (gq, gs, uq, us, dq, ds, gu, down))))
        g = _unpack(gq, gs) * gu[:, None, None]
        u = _unpack(uq, us) * gu[:, None, None]
        d = _unpack(dq, ds) * down[:, None, None]
        out = torch.zeros_like(x)
        for row in range(x.shape[0]):
            for expert, mix in zip(ids[row].tolist(), weights[row]):
                if expert == -1:
                    continue
                gate = F.linear(x[row], g[expert])
                up = F.linear(x[row], u[expert])
                if clip:
                    gate = gate.clamp(max=clip)
                    up = up.clamp(-clip, clip)
                out[row] += F.linear(F.silu(gate) * up, d[expert]) * mix
        return out


def _reference(reference, layer, x, ids, weights, *, rank=0, world_size=1, clip=0.0):
    out = torch.zeros_like(x, dtype=torch.float64, device="cpu")
    rows = x.cpu().double()
    for i, (route, mix) in enumerate(zip(ids.cpu().tolist(), weights.cpu().double())):
        for expert, weight in zip(route, mix):
            if (layer, expert) not in reference or expert % world_size != rank:
                continue
            g, u, d = reference[layer, expert]
            gate, up = F.linear(rows[i], g), F.linear(rows[i], u)
            if clip:
                gate, up = gate.clamp(max=clip), up.clamp(-clip, clip)
            out[i] += F.linear(F.silu(gate) * up, d) * weight
    return out.to(x.dtype)


def _cpu_bank(ops=None, **kwargs):
    return NvFp4ExpertBank(
        _CpuRows() if ops is None else ops, hidden=HIDDEN, inter=INTER, experts=EXPERTS, device="cpu", **kwargs,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 4, 11])
def test_single_rows_call_with_round_robin_tp_and_independent_scales(tmp_path, rows, dtype):
    tensors, refr = _fixture()
    store = _write(tmp_path, tensors)
    x = (torch.randn(HIDDEN, rows, generator=torch.Generator().manual_seed(121)) * 3).to(dtype).T
    # TP1 sentinel, inputs outside int32, and a negative ID must not address row 0.
    routes = torch.tensor([[0, 1, 5], [3, -1, 4], [6, (1 << 32) + 1, 2], [1, 3, 5]])
    ids = routes.repeat((rows + 3) // 4, 1)[:rows]
    if dtype == torch.float16:
        ids = torch.where(ids < (1 << 31), ids, EXPERTS).to(torch.int32)
    weights = torch.tensor([.125, .25, .625], dtype=dtype).expand(rows, 3)
    layer = LAYERS[1]
    partials = []
    for rank in range(2):
        ops = _CpuRows()
        bank = _cpu_bank(ops, rank=rank, world_size=2)
        bank.load(store, prefix=PREFIX, layer_indices=LAYERS)
        out = bank(layer, x, ids, weights)
        assert len(bank) == 2 and len(store._views) == 0
        assert bank.stage_bytes == bank.stage_calls == bank.cache_hits == 0
        assert bank.resident_bytes == 2 * (EXPERTS // 2) * (HIDDEN * INTER * 3 * 9 // 16 + 8)
        assert len(ops.calls) == 1 and ops.calls[0][0].shape == (rows, 3)
        expected_ids = torch.where((ids >= 0) & (ids < EXPERTS) & (ids % 2 == rank), ids // 2, -1)
        torch.testing.assert_close(ops.calls[0][0], expected_ids.long(), rtol=0, atol=0)
        assert out.dtype == dtype and out.shape == x.shape
        torch.testing.assert_close(out, _reference(refr, layer, x, ids, weights, rank=rank, world_size=2))
        partials.append(out)
        torch.testing.assert_close(bank(layer, x[:1], ids[:1], weights[:1]), out[:1], rtol=0, atol=0)
        assert ops.calls[0][1] == ops.calls[1][1]
    if dtype == torch.float32:
        ops = _CpuRows()
        bank = _cpu_bank(ops)
        bank.load(store, prefix=PREFIX, layer_indices=LAYERS)
        out = bank(layer, x, ids, weights)
        torch.testing.assert_close(partials[0] + partials[1], out)
        torch.testing.assert_close(ops.calls[0][0], torch.where((ids >= 0) & (ids < EXPERTS), ids, -1))
        torch.testing.assert_close(out, _reference(refr, layer, x, ids, weights))


@pytest.mark.parametrize("problem", ["missing", "wrong code dtype", "wrong scale shape", "wrong scalar dtype"])
def test_refuses_incomplete_or_wrong_format_before_upload(tmp_path, monkeypatch, problem):
    tensors, _ = _fixture()
    base = (LAYERS[-1], EXPERTS - 1, "up_proj")
    if problem == "missing":
        del tensors[_key(*base, "weight_scale_2")]
    if problem == "wrong code dtype":
        key = _key(*base, "weight")
        tensors[key] = tensors[key].to(torch.int8)
    if problem == "wrong scale shape":
        key = _key(*base, "weight_scale")
        tensors[key] = tensors[key][:, :1].contiguous()
    if problem == "wrong scalar dtype":
        key = _key(*base, "input_scale")
        tensors[key] = tensors[key].bfloat16()
    store = _write(tmp_path, tensors)
    monkeypatch.setattr(store, "entry_view", lambda _: pytest.fail("bad header read expert payload"))
    bank = _cpu_bank(rank=1, world_size=2)
    with pytest.raises(ValueError, match=r"resident NVFP4.*layers\.3\.mlp\.experts\.5\.up_proj"):
        bank.load(store, prefix=PREFIX, layer_indices=LAYERS)
    assert len(bank) == bank.resident_bytes == 0


@pytest.mark.parametrize("problem", ["NaN global", "zero global", "negative group", "NaN group", "fold overflow"])
def test_refuses_bad_scales_without_publishing_partial_bank(tmp_path, problem):
    tensors, _ = _fixture()
    base = (LAYERS[-1], 1, "up_proj")
    if problem == "NaN global":
        tensors[_key(*base, "weight_scale_2")].fill_(float("nan"))
    if problem == "zero global":
        tensors[_key(*base, "weight_scale_2")].fill_(0)
    if problem in {"negative group", "NaN group"}:
        code = 0x90 if problem == "negative group" else 0x7F
        tensors[_key(*base, "weight_scale")].view(torch.uint8)[0, 0] = code
    if problem == "fold overflow":
        tensors[_key(*base, "weight_scale_2")].fill_(1e38)
        tensors[_key(LAYERS[-1], 1, "down_proj", "weight_scale_2")].fill_(1e38)
    bank = _cpu_bank(rank=1, world_size=2)
    with pytest.raises(ValueError, match=r"NVFP4.*scale"):
        bank.load(_write(tmp_path, tensors), prefix=PREFIX, layer_indices=LAYERS)
    assert len(bank) == 0


def test_requires_rows_binding_and_rejects_activation_quantization(monkeypatch):
    with pytest.raises(RuntimeError, match="nvfp4_moe_rows_forward"):
        _cpu_bank(SimpleNamespace(nvfp4_moe_token_forward=lambda *_: None))
    monkeypatch.setenv("POCKETLLM_NVFP4_A4", "1")
    with pytest.raises(ValueError, match="W4A16"):
        _cpu_bank()


def test_clipped_path_only_accepts_equal_gate_and_up_scale(tmp_path):
    tensors, _ = _fixture(layers=LAYERS[:1])
    clip = .01
    bank = _cpu_bank(swiglu_limit=clip)
    with pytest.raises(ValueError, match=r"distinct gate/up scales with SwiGLU clipping"):
        bank.load(_write(tmp_path, tensors), prefix=PREFIX, layer_indices=LAYERS[:1])
    layer = LAYERS[0]
    refr = {}
    for expert in range(EXPERTS):
        scales = tensors[_key(layer, expert, "gate_proj", "weight_scale_2")]
        tensors[_key(layer, expert, "up_proj", "weight_scale_2")] = scales.reshape(1).clone()
        refr[layer, expert] = [
            _unpack(tensors[_key(layer, expert, p, "weight")], tensors[_key(layer, expert, p, "weight_scale")]).double()
            * tensors[_key(layer, expert, p, "weight_scale_2")].double()
            for p in PROJECTIONS
        ]
    bank.load(_write(tmp_path, tensors), prefix=PREFIX, layer_indices=LAYERS[:1])
    x = torch.ones(2, HIDDEN) * 4
    ids = torch.tensor([[1, 2], [2, 3]])
    weights = torch.tensor([[.3, .7], [.4, .6]])
    torch.testing.assert_close(bank(layer, x, ids, weights), _reference(refr, layer, x, ids, weights, clip=clip))


def test_rejects_missing_layers_malformed_rows_and_mixed_devices(tmp_path):
    tensors, _ = _fixture()
    ops = _CpuRows()
    bank = _cpu_bank(ops)
    bank.load(_write(tmp_path, tensors), prefix=PREFIX, layer_indices=LAYERS)
    x = torch.empty(2, HIDDEN)
    ids = torch.zeros(2, 3, dtype=torch.int64)
    weights = torch.ones(2, 3)
    with pytest.raises(RuntimeError, match="refusing to stage"):
        bank(0, x, ids, weights)
    with pytest.raises(ValueError, match="activations must be"):
        bank(1, x[:, :2], ids, weights)
    with pytest.raises(ValueError, match="65535 activation rows"):
        bank(1, x[:1].expand(65536, -1), ids, weights)
    with pytest.raises(ValueError, match="same.*shape"):
        bank(1, x, ids[:, :1], weights)
    with pytest.raises(TypeError, match="route IDs must be"):
        bank(1, x, ids.float(), weights)
    with pytest.raises(TypeError, match="activations and routing weights must be"):
        bank(1, x.double(), ids, weights)
    with pytest.raises(ValueError, match="bank's device"):
        bank(1, x, ids, weights.to(device="meta"))
    assert ops.calls == []


def test_cuda_reserve_shortfall_is_rejected_before_any_expert_payload(tmp_path, monkeypatch):
    tensors, _ = _fixture()
    store = _write(tmp_path, tensors)
    bank = NvFp4ExpertBank(_CpuRows(), hidden=HIDDEN, inter=INTER, experts=EXPERTS, device="cuda:3")
    reserve = 2 << 20
    free = bank.layer_bytes * len(LAYERS) + reserve - 1

    def mem_get_info(device):
        assert device == torch.device("cuda:3")
        return free, free

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(store, "entry_view", lambda _: pytest.fail("insufficient reserve read expert payload"))
    with pytest.raises(RuntimeError, match="no expert offload fallback"):
        bank.load(store, prefix=PREFIX, layer_indices=LAYERS, reserve_bytes=reserve)
    assert bank.resident_bytes == bank.stage_bytes == 0


@pytest.mark.parametrize("extra", [
    {"expert_fused_fp8": True}, {"expert_deep_cache": .8}, {"expert_resident_layers": True},
    {"expert_cache_capacity": 12}, {"existing_shard": True}, {"block_fp8": True},
    {"mtp": True}, {"device": "cpu"},
])
def test_builder_rejects_other_expert_placements_before_reading_weights(extra):
    kwargs = extra.copy()
    checkpoint = SimpleNamespace(
        store=None,
        expert_shard=object() if kwargs.pop("existing_shard", False) else None,
        is_fp8=kwargs.pop("block_fp8", False),
    )
    device = kwargs.pop("device", "cuda:0")
    with pytest.raises(ValueError, match=r"--expert-nvfp4"):
        build_heterogeneous(Qwen4ExpTextConfig(), checkpoint, device=device, expert_nvfp4=True, **kwargs)


def test_resident_exact_rows_opt_in_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("POCKETLLM_QWEN4_NVFP4_EXACT_FAST", "1")
    with pytest.raises(RuntimeError, match="nvfp4_moe_rows_forward_exact_fast binding"):
        _cpu_bank()
    exact = _CpuRows()
    ops = SimpleNamespace(nvfp4_moe_rows_forward_exact_fast=exact.nvfp4_moe_rows_forward)
    bank = _cpu_bank(ops)
    tensors, reference = _fixture()
    bank.load(_write(tmp_path, tensors), prefix=PREFIX, layer_indices=LAYERS)
    x = torch.randn((4, HIDDEN), generator=torch.Generator().manual_seed(43))
    ids = torch.tensor([[0, 1], [4, 3], [2, -1], [5, 1]])
    weights = torch.ones(4, 2) / 2
    torch.testing.assert_close(bank(1, x, ids, weights), _reference(reference, 1, x, ids, weights))
    assert len(exact.calls) == 1 and bank.grouped_calls == 0


def test_grouped_planner_handles_padding_skew_and_many_experts():
    grouped = _GroupedPrefill(HIDDEN, INTER, 1 << 20, torch.device("cpu"))
    # Choose a cap that fits four routes for an expert but not eight. Most routes belong to one
    # expert. The next bucket mixes [1,2,3] counts and tests the cost of padding each slab.
    budget = grouped._weight_bytes + 5 * grouped._row_bytes
    bounds = [0, 0, 1, 3, 6, 43, 44]
    slabs = list(grouped._slabs(bounds, budget))
    assert sum(expert == 4 for _, slab in slabs for expert, _, _ in slab) > 1
    covered = []
    for width, slab in slabs:
        assert len(slab) * (grouped._weight_bytes + width * grouped._row_bytes) <= budget
        assert all(0 < count <= width for _, _, count in slab)
        for expert, start, count in slab:
            assert bounds[expert] <= start < start + count <= bounds[expert + 1]
            covered.extend(range(start, start + count))
    assert sorted(covered) == list(range(bounds[-1]))
    assert any(width > count for width, slab in slabs for _, _, count in slab)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_grouped_dispatch_keeps_independent_scales_and_masks_under_cap(tmp_path, monkeypatch, dtype):
    monkeypatch.setenv("POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS", "5")
    ops = _CpuRows()
    bank = _cpu_bank(ops, rank=1, world_size=2)
    tensors, reference = _fixture()
    bank.load(_write(tmp_path, tensors), prefix=PREFIX, layer_indices=LAYERS)
    x = (torch.randn(HIDDEN, 17, generator=torch.Generator().manual_seed(1290)) * 2.0).to(dtype).T
    ids = torch.tensor([[1, 3, 0]] * 7 + [[1, 5, -1]] * 3 + [[1, 2, 6]] * 6 + [[0, 6, -3]])
    mix = torch.tensor([.125, .375, .5], dtype=dtype).expand_as(ids).clone()
    mix[-1].fill_(float("nan"))
    calls = []
    project = bank._grouped._dequantize

    def record_projection(q, s, experts):
        calls.append(experts.tolist())
        return project(q, s, experts)

    monkeypatch.setattr(bank._grouped, "_dequantize", record_projection)
    # Force an actual split of the 16 repeated routes, not just a planner-only test.
    used_by_routes = ids.numel() * 32 + 16 * (EXPERTS // 2 + 1)
    bank._grouped.workspace_bytes = used_by_routes + bank._grouped._weight_bytes + 8 * bank._grouped._row_bytes
    out = bank(1, x, ids, mix)
    ref = _reference(reference, 1, x, ids, mix, rank=1, world_size=2)
    torch.testing.assert_close(out, ref, rtol=.01, atol=1e-6)
    assert not out[-1].any() and out.isfinite().all()
    assert len(calls) > 3 * (EXPERTS // 2) and bank.grouped_calls == 1 and not ops.calls
    assert bank.stage_bytes == bank.stage_calls == 0
    torch.testing.assert_close(bank(1, x[:4], ids[:4], mix[:4]), ref[:4])
    assert len(ops.calls) == 1 and bank.grouped_calls == 1
    assert not bank(1, x, torch.zeros_like(ids), torch.full_like(mix, float("nan"))).any()
    assert bank.grouped_calls == 2 and len(ops.calls) == 1
    bank._grouped.workspace_bytes = used_by_routes
    with pytest.raises(ValueError, match="workspace exhausted by route metadata"):
        bank(1, x, ids, mix)


def test_grouped_opt_in_rejects_invalid_threshold_or_workspace(monkeypatch):
    monkeypatch.setenv("POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS", "4")
    with pytest.raises(ValueError, match="minimum of 5"):
        _cpu_bank()
    monkeypatch.setenv("POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS", "32")
    monkeypatch.setenv("POCKETLLM_QWEN4_NVFP4_GROUPED_WORKSPACE_MIB", "0")
    with pytest.raises(ValueError, match="cannot hold one expert projection"):
        _cpu_bank()


@pytest.mark.skipif(os.environ.get("POCKETLLM_TEST_QWEN4_NVFP4_CUDA") != "1", reason="opt-in CUDA test")
def test_native_rows_release_geometry(tmp_path):
    """Native launch and actual TP2 dimensions, with independently varied global scales."""
    from relicllm.runtime.ops import load_ops

    hidden, inter, topk, experts = 2048, 512, 8, 16
    tensors, refr = _fixture(hidden, inter, experts, (0,))
    store = _write(tmp_path, tensors)
    x = torch.randn(4, hidden, generator=torch.Generator().manual_seed(9), dtype=torch.bfloat16).cuda()
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [1, 3, 5, 7, 9, 11, 13, 15],
                        [15, 14, 13, 12, 11, 10, 9, 8], [2, 4, 6, 8, 10, 12, 14, 16]], device="cuda")
    assert ids.shape[-1] == topk
    weights = torch.arange(1, topk + 1, device="cuda", dtype=torch.float32).expand_as(ids) / 36
    for rank in (0, 1):
        bank = NvFp4ExpertBank(load_ops("cuda"), hidden=hidden, inter=inter, experts=experts,
                              rank=rank, world_size=2, device=x.device)
        bank.load(store, prefix=PREFIX, layer_indices=(0,))
        out = bank(0, x, ids, weights)
        singles = torch.cat([bank(0, x[i:i+1], ids[i:i+1], weights[i:i+1]) for i in range(x.shape[0])])
        torch.testing.assert_close(out, singles, rtol=0, atol=0)
        torch.testing.assert_close(out.cpu(), _reference(refr, 0, x, ids, weights, rank=rank, world_size=2))
        assert bank.calls == 5 and bank.stage_calls == bank.stage_bytes == 0


@pytest.mark.skipif(os.environ.get("POCKETLLM_TEST_QWEN4_NVFP4_CUDA") != "1", reason="opt-in CUDA test")
def test_grouped_cuda_fp16_fp32_bmm_and_native_exact(tmp_path, monkeypatch):
    """Compare eager grouped prefill, the two native rows bindings, and independent scales."""
    from relicllm.runtime.ops import load_ops

    hidden, inter, experts, rows = 2048, 512, 8, 37
    torch.manual_seed(245)
    tensors, refr = _fixture(hidden, inter, experts, (0,))
    store = _write(tmp_path, tensors)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16).cuda() * .5
    # One skewed expert overlaps every row, a few odd local IDs fill other buckets, and rank 1
    # must ignore the remaining slots. The cap forces multiple slabs at the real model widths.
    ids = torch.zeros(rows, 8, dtype=torch.int64)
    ids[:, 0] = 1
    ids[:17, 1] = 3
    ids[:11, 2] = 5
    ids[:4, 3] = 7
    ids[-1].fill_(-1)
    ids = ids.cuda()
    weights = torch.rand(rows, 8).cuda() / 8
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False)
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
    monkeypatch.setenv("POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS", "5")
    monkeypatch.setenv("POCKETLLM_QWEN4_NVFP4_GROUPED_WORKSPACE_MIB", "7")
    ops = load_ops("cuda")
    geometry = dict(hidden=hidden, inter=inter, experts=experts, rank=1, world_size=2, device=x.device)
    grouped = NvFp4ExpertBank(ops, **geometry)
    grouped.load(store, prefix=PREFIX, layer_indices=(0,))
    out = grouped(0, x, ids, weights)
    ref = _reference(refr, 0, x, ids, weights, rank=1, world_size=2)
    rel_error = (out.cpu().float() - ref.float()).norm() / ref.float().norm()
    assert float(rel_error) < 0.005 and grouped.grouped_calls == 1
    assert not out[-1].any()
    assert grouped.stage_bytes == grouped.stage_calls == 0

    # Both numerical methods use the same CUDA-resident packed weights for the A/B.
    base = torch.cat([grouped(0, xx, ii, ww) for xx, ii, ww in zip(x.split(4), ids.split(4), weights.split(4))])
    exact = getattr(ops, "nvfp4_moe_rows_forward_exact_fast", None)
    assert callable(exact), "explicit native exact-fast validation needs the exact-fast binding"
    monkeypatch.setattr(grouped, "_rows_forward", exact)
    fast = torch.cat([grouped(0, xx, ii, ww) for xx, ii, ww in zip(x.split(4), ids.split(4), weights.split(4))])
    torch.testing.assert_close(fast, base, rtol=0, atol=0)
