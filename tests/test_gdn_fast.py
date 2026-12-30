# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & CUDA parity tests for self-contained Triton causal_conv1d and chunk_gated_delta_rule."""
from __future__ import annotations

import math
import os

import pytest
import torch
import torch.nn.functional as F

from fitq.convert.runtime import gdn_fast


def _pretend_triton_card(monkeypatch, capability=(8, 0)):
    """Triton is installed and the card has this compute capability, also on machines without a GPU."""
    monkeypatch.setattr(gdn_fast, "_HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    monkeypatch.setenv("FITQ_FAST_GDN", "1")


def _ref_causal_conv1d(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None, activation: str | None = None):
    _, d, s = x.shape
    pad = w.shape[-1] - 1
    out = F.conv1d(x.to(w.dtype), w.unsqueeze(1), bias=bias, padding=pad, groups=d)[:, :, :s]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out.to(x.dtype)


def _ref_chunk_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
):
    init_dtype = query.dtype
    B, S, _, K = key.shape
    H, V = value.shape[-2:]
    q, k, v, b, dec = [
        t.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for t in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * (K ** -0.5)
    pad = (chunk_size - S % chunk_size) % chunk_size
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        b, dec = (F.pad(t, (0, pad)) for t in (b, dec))
    N = (S + pad) // chunk_size
    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)
    q, k, k_beta, v_beta = [t.reshape(B, H, N, chunk_size, t.shape[-1]) for t in (q, k, k_beta, v_beta)]
    dec = dec.reshape(B, H, N, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = dec.cumsum(dim=3)
    pdec = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pdec
    intra = (q @ k.transpose(-1, -2)) * pdec
    dec_kb = k_beta * cum.exp().unsqueeze(-1)
    u = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(ut, dec_kb, upper=False, unitriangular=True)
    state = torch.zeros((B, H, K, V), dtype=torch.float32, device=q.device) if initial_state is None else initial_state.to(torch.float32)
    out = torch.zeros_like(u)
    q_d = q * cum.exp().unsqueeze(-1)
    k_d = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    cdec = cum[..., -1].exp()[..., None, None]
    for i in range(N):
        v_new = u[:, :, i] - w[:, :, i] @ state
        out[:, :, i] = q_d[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * cdec[:, :, i] + k_d[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(B, H, -1, V)[:, :, :S].transpose(1, 2).to(init_dtype, memory_format=torch.contiguous_format)
    return out, (state if output_final_state else None)


_NEED_CUDA_TRITON = pytest.mark.skipif(
    (not torch.cuda.is_available()) or (not gdn_fast._HAS_TRITON),
    reason="CUDA + Triton required",
)


@_NEED_CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seq_len", [17, 64, 257])
@pytest.mark.parametrize("act", [None, "silu"])
@pytest.mark.parametrize("channel_last", [True, False])
def test_causal_conv1d_fwd_bwd_parity(dtype, seq_len, act, channel_last):
    torch.manual_seed(42)
    B, D, K = 2, 128, 4
    if channel_last:
        base = torch.randn(B, seq_len, D, device="cuda", dtype=dtype)
        x_ref = base.transpose(1, 2).detach().requires_grad_(True)
        x_tri = base.transpose(1, 2).detach().requires_grad_(True)
    else:
        base = torch.randn(B, D, seq_len, device="cuda", dtype=dtype)
        x_ref = base.detach().clone().requires_grad_(True)
        x_tri = base.detach().clone().requires_grad_(True)

    w_base = torch.randn(D, K, device="cuda", dtype=dtype) * 0.25
    b_base = torch.randn(D, device="cuda", dtype=dtype) * 0.1
    w_ref, b_ref = w_base.clone().requires_grad_(True), b_base.clone().requires_grad_(True)
    w_tri, b_tri = w_base.clone().requires_grad_(True), b_base.clone().requires_grad_(True)

    dy = torch.randn(B, D, seq_len, device="cuda", dtype=dtype)
    y_ref = _ref_causal_conv1d(x_ref, w_ref, b_ref, activation=act)
    y_tri = gdn_fast.fast_causal_conv1d_fn(x_tri, w_tri, b_tri, activation=act)

    y_ref.backward(dy)
    y_tri.backward(dy)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(y_tri.float(), y_ref.float(), atol=atol, rtol=rtol), (
        f"fwd max_diff={(y_tri.float() - y_ref.float()).abs().max().item()}"
    )
    assert torch.allclose(x_tri.grad.float(), x_ref.grad.float(), atol=atol, rtol=rtol)
    assert torch.allclose(w_tri.grad.float(), w_ref.grad.float(), atol=atol * 5, rtol=rtol)
    assert torch.allclose(b_tri.grad.float(), b_ref.grad.float(), atol=atol * 5, rtol=rtol)


@_NEED_CUDA_TRITON
@pytest.mark.parametrize("seq_len", [64, 137, 256])
@pytest.mark.parametrize("use_l2norm", [True, False])
@pytest.mark.parametrize("with_init_state", [False, True])
def test_chunk_gdn_fwd_bwd_parity(seq_len, use_l2norm, with_init_state):
    torch.manual_seed(123)
    B, H, K, V = 2, 4, 128, 128
    q0 = torch.randn(B, seq_len, H, K, device="cuda", dtype=torch.float32) * 0.3
    k0 = torch.randn(B, seq_len, H, K, device="cuda", dtype=torch.float32) * 0.3
    v0 = torch.randn(B, seq_len, H, V, device="cuda", dtype=torch.float32) * 0.3
    g0 = -F.softplus(torch.randn(B, seq_len, H, device="cuda", dtype=torch.float32)) * 0.2
    b0 = torch.sigmoid(torch.randn(B, seq_len, H, device="cuda", dtype=torch.float32))
    h0_base = torch.randn(B, H, K, V, device="cuda", dtype=torch.float32) * 0.1 if with_init_state else None

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        q_r, k_r, v_r, g_r, b_r = [t.clone().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]
        q_t, k_t, v_t, g_t, b_t = [t.clone().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]
        h0_r = h0_base.clone().requires_grad_(True) if h0_base is not None else None
        h0_t = h0_base.clone().requires_grad_(True) if h0_base is not None else None

        wrapped = gdn_fast.make_fast_chunk_gdn(_ref_chunk_gdn)
        o_r, hf_r = _ref_chunk_gdn(q_r, k_r, v_r, g_r, b_r, initial_state=h0_r, output_final_state=True, use_qk_l2norm_in_kernel=use_l2norm)
        o_t, hf_t = wrapped(q_t, k_t, v_t, g_t, b_t, initial_state=h0_t, output_final_state=True, use_qk_l2norm_in_kernel=use_l2norm)

        # Also verify inference (no_grad / need_grad=False) fast path matches exact reference
        with torch.no_grad():
            o_ng, hf_ng = wrapped(q0, k0, v0, g0, b0, initial_state=h0_base, output_final_state=True, use_qk_l2norm_in_kernel=use_l2norm)
        assert (o_ng - o_r.detach()).abs().max().item() < 1e-4, f"no_grad o max_diff={(o_ng - o_r.detach()).abs().max().item()}"
        assert (hf_ng - hf_r.detach()).abs().max().item() < 1e-4, f"no_grad hf max_diff={(hf_ng - hf_r.detach()).abs().max().item()}"

        do = torch.randn_like(o_r)
        dhf = torch.randn_like(hf_r)
        (o_r * do).sum().add((hf_r * dhf).sum()).backward()
        (o_t * do).sum().add((hf_t * dhf).sum()).backward()

        assert (o_t - o_r).abs().max().item() < 1e-4, f"o max_diff={(o_t - o_r).abs().max().item()}"
        assert (hf_t - hf_r).abs().max().item() < 1e-4, f"hf max_diff={(hf_t - hf_r).abs().max().item()}"
        for nm, gt, gr in [
            ("dq", q_t.grad, q_r.grad),
            ("dk", k_t.grad, k_r.grad),
            ("dv", v_t.grad, v_r.grad),
            ("dg", g_t.grad, g_r.grad),
            ("dbeta", b_t.grad, b_r.grad),
        ]:
            diff = (gt - gr).abs().max().item()
            assert diff < 1e-4, f"{nm} max_diff={diff}"
        if h0_base is not None:
            assert (h0_t.grad - h0_r.grad).abs().max().item() < 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def test_install_fast_gdn_idempotent_and_env_disable(monkeypatch):
    class DummyMod:
        def causal_conv1d_fn(self, *a, **kw):
            return "orig_cc"

        def torch_chunk_gated_delta_rule(self, *a, **kw):
            return "orig_gdn"

    monkeypatch.setenv("FITQ_FAST_GDN", "0")
    m0 = DummyMod()
    res0 = gdn_fast.install_fast_gdn(m0)
    assert res0 == {
        "causal_conv1d_fn": False,
        "torch_chunk_gated_delta_rule": False,
        "chunk_gated_delta_rule": False,
    }

    if gdn_fast._HAS_TRITON:
        monkeypatch.setenv("FITQ_FAST_GDN", "1")
        m1 = DummyMod()
        res1 = gdn_fast.install_fast_gdn(m1)
        assert res1 == {
            "causal_conv1d_fn": True,
            "torch_chunk_gated_delta_rule": True,
            "chunk_gated_delta_rule": False,
        }
        # Second call is a no-op (idempotent)
        res2 = gdn_fast.install_fast_gdn(m1)
        assert res2 == {
            "causal_conv1d_fn": False,
            "torch_chunk_gated_delta_rule": False,
            "chunk_gated_delta_rule": False,
        }


def test_install_fast_gdn_redirects_chunk_gated_delta_rule_away_from_external_kernel(monkeypatch):
    """When modeling_module.chunk_gated_delta_rule is bound (e.g. external BF16 kernel), redirect to exact-FP32 path + torch CPU fallback."""
    _pretend_triton_card(monkeypatch)

    calls: list[str] = []

    class DummyExternalMod:
        def causal_conv1d_fn(self, *a, **kw):
            return "orig_cc"

        def torch_chunk_gated_delta_rule(self, q, k, v, g, beta, **kw):
            calls.append("torch_fp32_fallback")
            return q, None

        def chunk_gated_delta_rule(self, q, k, v, g, beta, **kw):
            calls.append("external_bf16_should_not_run")
            raise AssertionError("external chunk_gated_delta_rule must not be invoked after install_fast_gdn")

    mod = DummyExternalMod()
    res = gdn_fast.install_fast_gdn(mod)
    assert res == {
        "causal_conv1d_fn": True,
        "torch_chunk_gated_delta_rule": True,
        "chunk_gated_delta_rule": True,
    }
    assert getattr(mod.chunk_gated_delta_rule, "_fitq_fast_gdn", False) is True
    assert getattr(mod.chunk_gated_delta_rule, "_fitq_fallback") == DummyExternalMod.torch_chunk_gated_delta_rule.__get__(mod, DummyExternalMod)

    # Calling chunk_gated_delta_rule on CPU tensors MUST route to torch_chunk_gated_delta_rule (never external BF16!)
    q = torch.zeros(1, 4, 2, 16)
    k = torch.zeros(1, 4, 2, 16)
    v = torch.zeros(1, 4, 2, 16)
    g = torch.zeros(1, 4, 2)
    b = torch.zeros(1, 4, 2)
    out, _ = mod.chunk_gated_delta_rule(q, k, v, g, b)
    assert out.shape == q.shape
    assert calls == ["torch_fp32_fallback"]

    # Idempotent on repeat call
    res2 = gdn_fast.install_fast_gdn(mod)
    assert res2 == {
        "causal_conv1d_fn": False,
        "torch_chunk_gated_delta_rule": False,
        "chunk_gated_delta_rule": False,
    }


@pytest.mark.parametrize("width,act", [(4, None), (4, "swish"), (9, "silu")])
@pytest.mark.parametrize("prebound", [False, True])
def test_install_conv_cpu_reference(monkeypatch, width, act, prebound):
    from types import SimpleNamespace

    _pretend_triton_card(monkeypatch)
    mod = SimpleNamespace(causal_conv1d_fn=pytest.fail if prebound else None)
    assert gdn_fast.install_fast_gdn(mod)["causal_conv1d_fn"]
    x, w, b = torch.randn(2, 5, 13), torch.randn(5, width), torch.randn(5)
    got = mod.causal_conv1d_fn(x, w, bias=b, activation=act)
    assert torch.equal(got, _ref_causal_conv1d(x, w, b, act))
    assert not gdn_fast.install_fast_gdn(mod)["causal_conv1d_fn"]


@pytest.mark.parametrize("capability,fast", [((7, 0), False), ((8, 0), True)])
def test_fast_gdn_needs_a_card_that_triton_supports(monkeypatch, capability, fast):
    from types import SimpleNamespace

    _pretend_triton_card(monkeypatch, capability)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    mod = SimpleNamespace(causal_conv1d_fn=None, torch_chunk_gated_delta_rule=lambda *a: None)
    applied = gdn_fast.install_fast_gdn(mod)
    assert applied["causal_conv1d_fn"] is fast and applied["torch_chunk_gated_delta_rule"] is fast


def test_disabled_fast_kernels_keep_reference_conv_callable(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("FITQ_FAST_GDN", "0")
    mod = SimpleNamespace(causal_conv1d_fn=pytest.fail)
    assert not any(gdn_fast.install_fast_gdn(mod).values())
    x, w = torch.randn(2, 5, 13), torch.randn(5, 4)
    got = mod.causal_conv1d_fn(x, w, activation="relu")
    assert torch.equal(got, _ref_causal_conv1d(x, w).relu())
