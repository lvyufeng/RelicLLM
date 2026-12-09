"""Exercise FlashQLA and its reference prefill path without CUDA or a build."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from relicllm.models.qwen4_exp import attention as attn


_EXTENSION = "relic_core.kernels.qwen4_flashqla_sm75"
_PREP_EXTENSION = "relic_core.kernels.qwen4_gdn_prefill_sm75"


@pytest.fixture
def dispatch(monkeypatch):
    # The projections, convolution, beta/g calculation and cache transfers all
    # use CPU tensors. Only device eligibility and the native scans are mocked.
    device = SimpleNamespace(cuda=True, capability=(7, 5))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: device.cuda))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: device.capability)
    monkeypatch.setenv("POCKETLLM_QWEN4_FLASHQLA_PREFILL", "1")
    monkeypatch.setenv("POCKETLLM_QWEN4_GDN_CUDA", "1")
    monkeypatch.setenv("POCKETLLM_QWEN4_GDN_DECODE_FUSED", "1")
    monkeypatch.delenv("POCKETLLM_QWEN4_ATTN_PHASE_PROFILE", raising=False)
    monkeypatch.delenv("POCKETLLM_QWEN4_GDN_IN_PROJ_FUSED", raising=False)
    monkeypatch.delenv("POCKETLLM_QWEN4_GDN_PREP_PREFILL", raising=False)
    monkeypatch.delenv("POCKETLLM_QWEN4_GDN_CONV_PREFILL", raising=False)
    monkeypatch.setattr(attn, "prefill_linear", F.linear)
    monkeypatch.setattr(attn, "row_invariant_conv1d", F.conv1d)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected GDN backend")

    extension = ModuleType(_EXTENSION)
    extension.flashqla_legacy_chunk_gated_delta_rule = unexpected
    monkeypatch.setitem(sys.modules, _EXTENSION, extension)
    for rule in ("cuda_gated_delta_rule", "recurrent_gated_delta_rule", "chunk_gated_delta_rule"):
        monkeypatch.setattr(attn, rule, unexpected)
    return device, extension


def _layer_inputs(rows, *, dtype, dim, batch, activation, hq=1, hv=2):
    hidden = 2
    conv_dim = (2 * hq + hv) * dim
    v_heads = torch.arange(hv, dtype=dtype)
    zeros = torch.zeros_like(v_heads)
    config = SimpleNamespace(
        linear_num_key_heads=hq,
        linear_num_value_heads=hv,
        linear_key_head_dim=dim,
        linear_value_head_dim=dim,
        linear_conv_kernel_dim=2,
        rms_norm_eps=1e-6,
        output_gate_type=activation,
        hidden_act="silu",
    )
    weights = {
        "in_proj_qkv": torch.zeros(conv_dim, hidden, dtype=dtype),
        "in_proj_z": torch.zeros(hv * dim, hidden, dtype=dtype),
        "in_proj_b": torch.stack((0.375 - v_heads, zeros), dim=1),
        "in_proj_a": torch.stack((zeros, 0.5 + 0.25 * v_heads), dim=1),
        "conv1d": torch.zeros(conv_dim, 1, 2, dtype=dtype),
        "dt_bias": 0.125 - 0.375 * v_heads,
        "A_log": 0.25 - v_heads,
        "out_proj": torch.zeros(hidden, hv * dim, dtype=dtype),
        "norm": torch.ones(dim, dtype=dtype),
    }
    weights["out_proj"][0, 3] = 1
    weights["out_proj"][1, dim + 11] = 1
    return config, weights, torch.ones(batch, rows, hidden, dtype=dtype)


def _layer(rows=128, *, dtype=torch.bfloat16, dim=128, batch=1):
    config, weights, x = _layer_inputs(rows, dtype=dtype, dim=dim, batch=batch, activation="silu")
    layer = attn.GatedDeltaNet(config, weights)
    layer.norm = lambda output, _gate: output
    cache = attn.GatedDeltaNetCache(config, batch, torch.device("cpu"), dtype)
    return layer, x, cache


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_eligible_prefill_casts_beta_and_transposes_carry(dispatch, dtype):
    _, extension = dispatch
    layer, x, cache = _layer(dtype=dtype)
    b = F.linear(x, layer.in_proj_b)
    assert not torch.equal(b.float().sigmoid(), b.sigmoid().float())
    expected_gate = -layer.A_log.float().exp() * F.softplus(
        F.linear(x, layer.in_proj_a).float() + layer.dt_bias.float()
    )
    live = cache.recurrent_state
    calls = []

    def fake_flash(q, k, v, g, beta, initial_state, *, output_final_state, use_qk_l2norm_in_kernel):
        assert q.shape == k.shape == (1, 128, 1, 128)
        assert v.shape == (1, 128, 2, 128)
        assert q.dtype == k.dtype == v.dtype == dtype
        torch.testing.assert_close(beta, b.float().sigmoid(), rtol=0, atol=0)
        torch.testing.assert_close(g, expected_gate, rtol=0, atol=0)
        assert output_final_state and use_qk_l2norm_in_kernel
        if not calls:
            assert initial_state is None
            initial_state = torch.zeros_like(live)
        else:
            assert initial_state.is_contiguous()
            assert initial_state.data_ptr() != live.data_ptr()
            assert initial_state[0, 1, 11, 3] == 7
        initial_state[0, 1, 11, 3] += 7
        calls.append(initial_state)
        out = torch.zeros_like(v)
        out[:, :, 0, 3] = 3
        out[:, :, 1, 11] = -2
        return out, initial_state

    extension.flashqla_legacy_chunk_gated_delta_rule = fake_flash
    for carry_value in (7, 14):
        output = layer(x, cache)
        assert cache.initialized and cache.recurrent_state is live
        assert live[0, 1, 3, 11] == carry_value
        assert live.count_nonzero() == 1
        torch.testing.assert_close(output, x.new_tensor([3, -2]).expand_as(x), rtol=0, atol=0)
    assert len(calls) == 2


@pytest.mark.parametrize("reason", [
    "flag-off", "decode", "short", "recording", "state-slots", "dim", "device", "dtype", "arch",
])
def test_ineligible_inputs_keep_original_beta_and_scan(dispatch, monkeypatch, reason):
    device, _ = dispatch
    # Import must not even be attempted on any of these routes.
    monkeypatch.setitem(sys.modules, _EXTENSION, None)
    if reason == "flag-off":
        monkeypatch.delenv("POCKETLLM_QWEN4_FLASHQLA_PREFILL")
    elif reason == "device":
        device.cuda = False
    elif reason == "arch":
        device.capability = (8, 6)
    rows = {"decode": 1, "short": 63}.get(reason, 128)
    dim = 64 if reason == "dim" else 128
    dtype = torch.float32 if reason == "dtype" else torch.bfloat16
    layer, x, cache = _layer(rows, dtype=dtype, dim=dim, batch=128 if reason == "decode" else 1)
    if reason == "recording":
        cache.state_log = []
    elif reason == "state-slots":
        cache.state_slots = attn.slot_layout({"recurrent_state": [
            cache.recurrent_state, torch.empty_like(cache.recurrent_state),
        ]})
        cache.state_slot = 0
    expected_beta = F.linear(x, layer.in_proj_b).sigmoid()
    calls = []

    def native(q, k, v, g, beta, initial_state, *, with_states):
        torch.testing.assert_close(beta, expected_beta, rtol=0, atol=0)
        assert with_states == (reason == "recording")
        state = torch.ones_like(cache.recurrent_state)
        calls.append(rows)
        if with_states:
            return torch.zeros_like(v), state, state.expand(rows, -1, -1, -1)
        return torch.zeros_like(v), state

    monkeypatch.setattr(attn, "cuda_gated_delta_rule", native)
    layer(x, cache)
    assert calls == [rows]
    if reason == "recording":
        assert len(cache.state_log) == rows
    elif reason == "state-slots":
        assert cache.state_slots["recurrent_state"].stack[1].all()


def test_disabling_cuda_gdn_keeps_torch_fallback(dispatch, monkeypatch):
    monkeypatch.setitem(sys.modules, _EXTENSION, None)
    monkeypatch.setenv("POCKETLLM_QWEN4_GDN_CUDA", "0")
    layer, x, cache = _layer()
    b = F.linear(x, layer.in_proj_b)
    calls = []

    def chunk(q, k, v, g, beta, state):
        assert q.shape == k.shape == v.shape  # The old torch path repeats key heads.
        torch.testing.assert_close(beta, b.sigmoid(), rtol=0, atol=0)
        calls.append(True)
        return torch.zeros_like(v), torch.zeros_like(cache.recurrent_state)

    monkeypatch.setattr(attn, "chunk_gated_delta_rule", chunk)
    layer(x, cache)
    assert calls == [True]


@pytest.mark.parametrize("transposed_cache", [False, True])
def test_failed_flashqla_does_not_change_live_recurrent_carry(dispatch, transposed_cache):
    _, extension = dispatch
    layer, x, cache = _layer()
    cache.initialized = True
    if transposed_cache:
        # Here .transpose().contiguous() would alias the live state.
        cache.recurrent_state = cache.recurrent_state.transpose(-1, -2)
    live = cache.recurrent_state
    live[0, 1, 3, 11] = 7
    before = live.clone()

    def failed_launch(*args, initial_state, **kwargs):
        assert initial_state.is_contiguous()
        assert initial_state.data_ptr() != live.data_ptr()
        assert initial_state[0, 1, 11, 3] == 7
        initial_state.fill_(-91)
        raise RuntimeError("synthetic FlashQLA launch failure")

    extension.flashqla_legacy_chunk_gated_delta_rule = failed_launch
    with pytest.raises(RuntimeError, match="synthetic FlashQLA launch failure"):
        layer(x, cache)
    assert cache.recurrent_state is live
    torch.testing.assert_close(live, before, rtol=0, atol=0)


@pytest.mark.parametrize("native_conv", [False, True])
def test_reference_prep_runs_for_64_row_ar_span(dispatch, monkeypatch, native_conv):
    _, flash = dispatch
    monkeypatch.setenv("POCKETLLM_QWEN4_GDN_PREP_PREFILL", "1")
    if native_conv:
        monkeypatch.setenv("POCKETLLM_QWEN4_GDN_CONV_PREFILL", "1")
    rows, hq, hv, dim = 64, 8, 16, 128
    config, weights, x = _layer_inputs(
        rows, dtype=torch.float16, dim=dim, batch=1, activation="sigmoid", hq=hq, hv=hv,
    )
    # Nonzero, distinct Q/K/V/Z and nonuniform norm weights catch swapped slices,
    # hidden/head reshapes, and accidentally supplying a pre-activated gate.
    qkv = weights["in_proj_qkv"]
    qkv[:, 0] = torch.arange(qkv.shape[0]) % 13 / 16
    qkv[:, 1] = torch.arange(qkv.shape[0]) % 7 / -16
    weights["in_proj_z"][:, 0] = (torch.arange(hv * dim) % 11 - 5) / 8
    if native_conv:
        config.linear_conv_kernel_dim = 4
        weights["conv1d"] = torch.tensor([0.0, 0.0, 0.25, 1.0], dtype=x.dtype).expand(qkv.shape[0], 1, -1).clone()
    else:
        weights["conv1d"][:, 0, :] = torch.tensor([0.25, 1.0])
    weights["norm"][:] = torch.linspace(0.5, 1.5, dim)
    x[0, :, 0] = torch.arange(rows) % 5 / 4
    x[0, :, 1] = (torch.arange(rows) % 9 - 4) / 4
    layer = attn.GatedDeltaNet(config, weights)
    cache = attn.GatedDeltaNetCache(config, 1, x.device, x.dtype)
    assert layer.norm.activation == "sigmoid"

    linear = F.linear
    raw_qkv = linear(x, qkv)
    raw_z = linear(x, weights["in_proj_z"]).reshape(rows * hv, dim)
    raw_b = linear(x, weights["in_proj_b"])[0]
    raw_a = linear(x, weights["in_proj_a"])[0]
    taps = config.linear_conv_kernel_dim - 1
    padded = F.pad(raw_qkv.transpose(1, 2), (taps, 0))
    conv = F.silu(F.conv1d(padded, weights["conv1d"], groups=qkv.shape[0]))[0].T
    want_g = -weights["A_log"].float().exp() * F.softplus(raw_a.float() + weights["dt_bias"].float())
    want_beta = raw_b.float().sigmoid()
    assert not torch.equal(want_beta, raw_b.sigmoid().float())
    qkvz_weight = torch.cat((qkv, weights["in_proj_z"]))
    ba_weight = torch.cat((weights["in_proj_b"], weights["in_proj_a"]))
    calls = []
    prepared = None
    scan_out = torch.linspace(-2, 3, rows * hv * dim).half().reshape(1, rows, hv, dim)

    def merged_projection(hidden, weight):
        assert hidden is x
        if weight.shape == (6144, 2):
            calls.append("qkvz")
            torch.testing.assert_close(weight, qkvz_weight, rtol=0, atol=0)
        else:
            calls.append("ba")
            assert weight.shape == (32, 2)
            torch.testing.assert_close(weight, ba_weight, rtol=0, atol=0)
        return linear(hidden, weight)

    def prep(conv_output, a, b, a_log, dt_bias, num_k_heads):
        nonlocal prepared
        calls.append("prep")
        assert conv_output.shape == (64, 4096) and conv_output.is_contiguous()
        assert a.shape == b.shape == (64, 16) and a.stride(0) == b.stride(0) == 32
        assert a.dtype == b.dtype == conv_output.dtype == torch.float16
        assert a_log.dtype == torch.float32 and num_k_heads == hq
        for actual, expected in zip((conv_output, a, b, a_log, dt_bias),
                                    (conv, raw_a, raw_b, weights["A_log"].float(), weights["dt_bias"])):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        q, k, v = conv_output.split((hq * dim, hq * dim, hv * dim), dim=-1)
        q, k = (t.reshape(rows, hq, dim).float() for t in (q, k))
        q, k = ((t * (t.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).half() for t in (q, k))
        prepared = q, k, v.reshape(rows, hv, dim), want_g, want_beta
        return prepared

    def flash_scan(q, k, v, g, beta, initial_state, *, output_final_state, use_qk_l2norm_in_kernel):
        calls.append("scan")
        assert initial_state is None and output_final_state and not use_qk_l2norm_in_kernel
        assert g.dtype == beta.dtype == torch.float32 and g.shape == beta.shape == (1, rows, hv)
        assert (g < 0).all()
        for actual, expected in zip((q, k, v, g, beta), prepared):
            torch.testing.assert_close(actual, expected.unsqueeze(0), rtol=0, atol=0)
        return scan_out, cache.recurrent_state.new_zeros(cache.recurrent_state.shape)

    def gated_norm(norm_input, z, weight, eps):
        calls.append("norm")
        assert z.dtype == norm_input.dtype == torch.float16 and z.shape == (rows * hv, dim)
        assert weight is weights["norm"] and eps == config.rms_norm_eps
        torch.testing.assert_close(norm_input, scan_out.reshape_as(z), rtol=0, atol=0)
        torch.testing.assert_close(z, raw_z, rtol=0, atol=0)
        h = norm_input.float()
        return (h * (h.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float()
                * z.float().sigmoid()).half()

    def output_projection(hidden, weight):
        calls.append("output")
        assert hidden.shape == (1, rows, hv * dim) and weight is weights["out_proj"]
        return linear(hidden, weight)

    prepost = ModuleType(_PREP_EXTENSION)
    prepost.fused_post_conv_prep = prep
    prepost.gated_rms_norm = gated_norm
    monkeypatch.setitem(sys.modules, _PREP_EXTENSION, prepost)
    monkeypatch.setattr(attn.F, "linear", merged_projection)
    monkeypatch.setattr(attn, "prefill_linear", output_projection)
    if native_conv:
        conv_ext = ModuleType("relic_core.kernels.qwen4_gdn_conv_sm75")

        def run_conv(mixed, filt, window, *, has_initial_state):
            assert mixed.stride() == (qkvz_weight.shape[0], 1)
            assert filt is weights["conv1d"] and window is cache.conv_state and not has_initial_state
            torch.testing.assert_close(mixed, raw_qkv[0], rtol=0, atol=0)
            window.copy_(mixed[-taps:].T)
            calls.append("conv")
            return conv.contiguous()

        conv_ext.causal_conv_prefill = run_conv
        monkeypatch.setitem(sys.modules, conv_ext.__name__, conv_ext)
        monkeypatch.setattr(attn, "row_invariant_conv1d", lambda *a, **kw: pytest.fail("duplicate convolution"))
    flash.flashqla_legacy_chunk_gated_delta_rule = flash_scan
    output = layer(x, cache)
    assert calls == ["qkvz", "ba", *(["conv"] if native_conv else []), "prep", "scan", "norm", "output"]
    assert cache.initialized
    torch.testing.assert_close(cache.conv_state, raw_qkv[:, -taps:, :].transpose(1, 2), rtol=0, atol=0)
    scan = scan_out.reshape(rows * hv, dim).float()
    norm = scan * (scan.square().mean(-1, keepdim=True) + config.rms_norm_eps).rsqrt()
    gated = (norm * weights["norm"].float() / (1 + (-raw_z.float()).exp())).half()
    want = linear(gated.reshape(1, rows, hv * dim), weights["out_proj"])
    torch.testing.assert_close(output, want, rtol=0, atol=0)


@pytest.mark.parametrize(("rows", "verify"), [(1, False), (64, True)])
def test_reference_prep_preserves_decode_and_verify(dispatch, monkeypatch, rows, verify):
    monkeypatch.setenv("POCKETLLM_QWEN4_GDN_PREP_PREFILL", "1")
    # If either import is attempted here the test fails before launching a kernel.
    monkeypatch.setitem(sys.modules, _PREP_EXTENSION, None)
    monkeypatch.setitem(sys.modules, _EXTENSION, None)
    config, weights, x = _layer_inputs(rows, dtype=torch.float16, dim=128, batch=1, activation="sigmoid")
    layer = attn.GatedDeltaNet(config, weights)
    cache = attn.GatedDeltaNetCache(config, 1, x.device, x.dtype)
    if verify:
        cache.state_log = []
    assert layer._prep_prefill  # Both bypass checks are for an enabled layer.

    linear = F.linear
    want_beta = linear(x, weights["in_proj_b"]).sigmoid()
    want_g = -weights["A_log"].float().exp() * F.softplus(
        linear(x, weights["in_proj_a"]).float() + weights["dt_bias"].float(),
    )
    projection_weights = []
    scan_calls = []

    def separate_projection(hidden, weight):
        projection_weights.append(weight)
        return linear(hidden, weight)

    def no_merged_projection(*args, **kwargs):
        pytest.fail("reference merged projections must not run for decode or verify")

    def native(q, k, v, g, beta, initial_state, *, with_states):
        scan_calls.append(with_states)
        torch.testing.assert_close(beta, want_beta, rtol=0, atol=0)
        torch.testing.assert_close(g, want_g, rtol=0, atol=0)
        final = torch.ones_like(cache.recurrent_state)
        if with_states:
            per_position = final * torch.arange(1, rows + 1).view(-1, 1, 1, 1)
            return torch.zeros_like(v), per_position[-1:], per_position
        return torch.zeros_like(v), final

    monkeypatch.setattr(attn.F, "linear", no_merged_projection)
    monkeypatch.setattr(attn, "prefill_linear", separate_projection)
    monkeypatch.setattr(attn, "cuda_gated_delta_rule", native)
    assert layer(x, cache).count_nonzero() == 0
    assert scan_calls == [verify]
    assert len(projection_weights) == 5
    for actual, name in zip(projection_weights, ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")):
        torch.testing.assert_close(actual, weights[name], rtol=0, atol=0)
    if verify:
        assert len(cache.state_log) == rows
        assert cache.state_log[0][1][0, 0, 0, 0] == 1
        assert cache.state_log[-1][1][0, 0, 0, 0] == rows
