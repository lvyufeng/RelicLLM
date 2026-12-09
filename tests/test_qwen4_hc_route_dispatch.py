"""Prefill-only FP16 mixer and routing boundaries; no CUDA launch required."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from relicllm.models.qwen4_exp.layers import GatedResidual, TopKRouter


@pytest.fixture
def sm75(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    monkeypatch.setenv("POCKETLLM_QWEN4_HC_PREFILL", "1")
    monkeypatch.setenv("POCKETLLM_QWEN4_ROUTE_PREFILL", "1")


def test_reference_mixer_keeps_one_padded_weight_and_passes_raw_injection(sm75, monkeypatch):
    module = ModuleType("relic_core.kernels.qwen4_hc_sm75")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config = SimpleNamespace(hc_count=2, hidden_size=8, rms_norm_eps=1e-6)
    rng = torch.Generator().manual_seed(453)
    def tensor(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float16)
    down, up, iw = tensor(7, 16), tensor(16, 7), tensor(2, 16)
    mixer = GatedResidual(config, tensor(16), down, up, iw)
    merged = mixer._reference_hc_weight
    assert merged.shape == (16, 16) and not merged[9:].count_nonzero()
    assert mixer.mix_down.data_ptr() == merged.data_ptr()
    assert mixer.block_inject.untyped_storage().data_ptr() == merged.untyped_storage().data_ptr()
    x, block = tensor(1, 64, 16), tensor(1, 64, 8)
    module.grouped_gemma_rmsnorm = lambda x, *_: x
    module.hc_combine_norm = lambda *_: pytest.fail("no pending block to combine yet")
    module.hc_silu = lambda x, n: F.silu(x.float() / n).half()
    module.hc_gate_mix = lambda x, g, n: (x.float() * g.float().sigmoid()).view(-1, n, 8).mean(1).half()
    stream, mixed, injection = mixer.reference_mix(x)
    packed = F.linear(x[0], merged)
    torch.testing.assert_close(injection, packed[:, 7:9], rtol=0, atol=0)
    gate = F.linear(module.hc_silu(packed[:, :7], 2), up)
    assert stream.data_ptr() == x.data_ptr()
    torch.testing.assert_close(mixed[0], module.hc_gate_mix(x[0], gate, 2), rtol=0, atol=0)

    calls = []
    def combine(x_, block_, logits_, n):
        assert x_.data_ptr() == stream.data_ptr() and block_.data_ptr() == block.data_ptr()
        assert logits_ is injection and n == 2
        weight = 2 * torch.sigmoid(logits_.float() / n)
        result = (x_.view(-1, n, 8).float() + block_[:, None, :].float() * weight[:, :, None]).half().view_as(x_)
        calls.append(True)
        return result
    module.hc_combine = combine
    module.hc_combine_norm = lambda x_, b, i, w, eps, n: (c := combine(x_, b, i, n), c)
    combined = mixer.reference_combine(stream, block, injection)
    final = GatedResidual(config, tensor(16), down, up, None)
    completed, out, logits = final.reference_mix(stream, (block, injection))
    assert calls == [True, True] and out.shape == (1, 64, 8) and logits is None
    torch.testing.assert_close(completed, combined, rtol=0, atol=0)


def test_reference_router_keeps_fp32_coefficients_without_changing_decode(sm75, monkeypatch):
    mod = ModuleType("relic_core.kernels.qwen4_route_sm75")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    rng = torch.Generator().manual_seed(136)
    weight = torch.randn(256, 8, generator=rng).half()
    x = torch.randn(64, 8, generator=rng).half()
    wanted = torch.full((64, 8), 0.1630987078, dtype=torch.float32)
    ids = torch.arange(8, dtype=torch.int32).expand_as(wanted)
    def route(logits):
        torch.testing.assert_close(logits, F.linear(x, weight), rtol=0, atol=0)
        return wanted, ids
    mod.qwen4_route_sm75 = route
    router = TopKRouter(weight, 8)
    coeff, selected = router(x)
    assert coeff is wanted and selected is ids
    assert not torch.equal(coeff, coeff.half().float())
    decode_coeff, decode_ids = router(x[:1])
    assert decode_coeff.dtype is torch.float16 and decode_ids.dtype is torch.int64
