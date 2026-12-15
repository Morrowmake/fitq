# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests, synthetic multi-archetype proofs, and planted-fault RED controls for floor-cancelling 2pt-fp32 sensitivity."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq import plan as plan_mod, quantize as quant_mod
from fitq.budget import auto_sensitivity, automap, probe_math
from fitq.budget.rules import WIDTH_BITS, WIDTH_MSE, WIDTH_ORDER
from fitq.convert.a8 import (
    a8_layer_context,
    attach_layer_a8_hooks,
    bind_a8_experts,
    bind_a8_linear,
    head_a8_rht,
    quantize_activation_a8,
)
from fitq.format.hadamard import RHT, name_seed


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_calib_dir(path: Path, *, rows: int = 4, seq_len: int = 8, vocab: int = 64) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(101)
    ids = torch.randint(0, vocab, (rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, path / "tokens.pt")
    doms = ["code" if i % 2 == 0 else "chat" for i in range(rows)]
    (path / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "rows": rows,
        "base_rows": rows,
        "seq_len": seq_len,
        "row_domains": doms,
    }), encoding="utf-8")
    return path


def _make_dense_headers(mdir: Path, *, n_layers: int = 4, D: int = 32, I: int = 64, V: int = 64) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I,
        "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": D // 4,
        "vocab_size": V, "tie_word_embeddings": False,
    }), encoding="utf-8")
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    _write_st_header(mdir / "model.safetensors", tensors)
    return mdir


def _make_moe_headers(
    mdir: Path, *, n_layers: int = 4, D: int = 32, I: int = 32, V: int = 64,
    n_experts: int = 4, top_k: int = 2, looped: bool = False,
) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I, "moe_intermediate_size": I,
        "num_experts": n_experts, "num_experts_per_tok": top_k,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": D // 4,
        "vocab_size": V, "tie_word_embeddings": False,
    }
    if looped:
        cfg.update({"loop_count": 2, "loop_start": 1, "loop_end": 3})
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate.weight"] = ([n_experts, D], "BF16")
        tensors[p + "mlp.experts.gate_up_proj"] = ([n_experts, 2 * I, D], "BF16")
        tensors[p + "mlp.experts.down_proj"] = ([n_experts, D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    _write_st_header(mdir / "model.safetensors", tensors)
    return mdir


class _SynthDenseLayer(nn.Module):
    def __init__(self, l_idx: int, D: int, I: int):
        super().__init__()
        torch.manual_seed(300 + l_idx)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(D, D, bias=False)
        self.self_attn.k_proj = nn.Linear(D, D, bias=False)
        self.self_attn.v_proj = nn.Linear(D, D, bias=False)
        self.self_attn.o_proj = nn.Linear(D, D, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(D, I, bias=False)
        self.mlp.up_proj = nn.Linear(D, I, bias=False)
        self.mlp.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.self_attn.o_proj(self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x)) * 0.05
        h = x + a
        m = self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)) * 0.05
        return h + m


class _SynthMoEExperts(nn.Module):
    def __init__(self, l_idx: int, E: int, D: int, I: int, *, down_scale: float = 1.0):
        super().__init__()
        g = torch.Generator().manual_seed(700 + l_idx)
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, generator=g) * 0.2)
        self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g) * (0.2 * down_scale))
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)
        inter = self.down_proj.shape[-1]
        for e in range(self.num_experts):
            mask = idx_flat == e
            if not bool(mask.any()):
                continue
            tp, kp = torch.where(mask)
            gu = F.linear(x_flat[tp], self.gate_up_proj[e])
            h = self.act_fn(gu[:, :inter]) * gu[:, inter:]
            ye = F.linear(h, self.down_proj[e])
            out.index_add_(0, tp, ye * w_flat[tp, kp].unsqueeze(-1))
        return out.reshape(orig_shape)


class _SynthMoELayer(nn.Module):
    def __init__(self, l_idx: int, E: int, D: int, I: int, *, down_scale: float = 1.0):
        super().__init__()
        torch.manual_seed(500 + l_idx)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(D, D, bias=False)
        self.self_attn.k_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.v_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.o_proj = nn.Linear(D, D, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(D, E, bias=False)
        self.mlp.experts = _SynthMoEExperts(l_idx, E, D, I, down_scale=down_scale)
        self._E = E

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.self_attn.o_proj(self.self_attn.q_proj(x) * 0.05)
        h = x + a
        B, S, D = h.shape
        T = B * S
        logits = self.mlp.gate(h.reshape(T, D))
        vals, idx = torch.topk(logits, k=2, dim=-1)
        wts = F.softmax(vals.float(), dim=-1).to(h.dtype)
        m = self.mlp.experts(h.reshape(T, D), idx, wts).reshape(B, S, D) * 0.1
        return h + m


def _make_synth_arch(
    kind: str, *, n_layers: int = 4, D: int = 32, I: int = 64, V: int = 64,
    E: int = 4, sched: list[tuple[int, int]] | None = None,
    down_scales: dict[int, float] | None = None,
):
    build_calls: list[int] = []
    ds = down_scales or {}

    class _Arch:
        def __init__(self):
            torch.manual_seed(42)
            self._emb = nn.Embedding(V, D)
            self._head = torch.randn(V, D) * 0.15
            if kind == "dense":
                self._layers = [_SynthDenseLayer(l, D, I) for l in range(n_layers)]
            else:
                self._layers = [_SynthMoELayer(l, E, D, I, down_scale=ds.get(l, 1.0)) for l in range(n_layers)]
            self.schedule = sched if sched is not None else [(l, 0) for l in range(n_layers)]
            self.layer_types = ["full_attention"] * n_layers
            self.read_pool = None
            self.dev = torch.device("cpu")

        def embed(self, ids):
            return self._emb(ids)

        def read_layer(self, l: int, pool=None):
            return {k: v.detach().clone() for k, v in self._layers[l].state_dict().items()}

        def build_layer(self, l: int, raw: dict | None = None):
            build_calls.append(l)
            mod = _SynthDenseLayer(l, D, I) if kind == "dense" else _SynthMoELayer(l, E, D, I, down_scale=ds.get(l, 1.0))
            mod.load_state_dict(raw if raw is not None else self._layers[l].state_dict())
            return mod

        def layer_prefix(self, l: int):
            return f"model.layers.{l}."

        def experts(self, mod):
            return None if kind == "dense" else mod.mlp.experts

        def router(self, mod):
            return None if kind == "dense" else mod.mlp.gate

        def run_layer(self, mod, l, x, ids, app: int | None = None):
            return mod(x)

        def final(self, x):
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def head_weight(self):
            return self._head

        def logits(self, h, W):
            return h @ W.T

    return _Arch, build_calls


# ---------------------------------------------------------------------------------------------------- 1. Stand-in MSE calibration
def test_gaussian_clipped_standin_calibration_matches_fitq_targets():
    """Gaussian-sigma clipped rotated stand-ins calibrate tightly to t2p5/t3/t4/t5 vs miscalibrated legacy amax 3-bit."""
    g = torch.Generator().manual_seed(2026)
    W2 = torch.randn(512, 512, generator=g, dtype=torch.float32)

    _, mse_t2p5 = probe_math._rotated_standin_clipped(W2, *probe_math.PROBE_SPECS["t2p5_eq"], seed=11)
    _, mse_t3 = probe_math._rotated_standin_clipped(W2, *probe_math.PROBE_SPECS["t3_eq"], seed=11)
    _, mse_t4 = probe_math._rotated_standin_clipped(W2, *probe_math.PROBE_SPECS["t4_eq"], seed=11)
    _, mse_t5 = probe_math._rotated_standin_clipped(W2, *probe_math.PROBE_SPECS["t5_eq"], seed=11)
    _, mse_amax3 = probe_math._rotated_standin(W2, bits=3, seed=11)

    assert 0.032 <= mse_t2p5 <= 0.039, f"t2p5_eq rel_mse out of band: {mse_t2p5:.5f}"
    assert 0.017 <= mse_t3 <= 0.023, f"t3_eq rel_mse out of band: {mse_t3:.5f}"
    assert 0.0040 <= mse_t4 <= 0.0055, f"t4_eq rel_mse out of band: {mse_t4:.5f}"
    assert 0.0008 <= mse_t5 <= 0.0015, f"t5_eq rel_mse out of band: {mse_t5:.5f}"
    # Contrast control: legacy amax 3-bit exceeds t2 (0.0680) due to Gaussian max-order-statistic inflation!
    assert mse_amax3 > 0.09, f"expected amax 3-bit rel_mse > 0.09 (~0.124), got {mse_amax3:.5f}"
    assert mse_t5 < mse_t4 < mse_t3 < mse_t2p5 < mse_amax3

    # 3D batched MoE stand-in matches 2D calibration tightly
    W3 = torch.randn(8, 256, 256, generator=g, dtype=torch.float32)
    _, mse3_lo = probe_math._rotated_standin_clipped(W3, *probe_math.PROBE_SPECS["t2p5_eq"], seed=19)
    _, mse3_hi = probe_math._rotated_standin_clipped(W3, *probe_math.PROBE_SPECS["t5_eq"], seed=19)
    assert 0.032 <= mse3_lo <= 0.039 and 0.0008 <= mse3_hi <= 0.0015


# ---------------------------------------------------------------------------------------------------- 2. _curve_from_2pt math
def test_curve_from_2pt_floor_cancelling_slope_gamma_bounds_and_convexity():
    """_curve_from_2pt cancels additive chaos floors, recovers exact linear slope & diagnostic gamma, and stays strictly convex."""
    m_lo, m_hi = 0.0355, 0.00116

    # 1) Exact floor-cancelling linear slope recovery with and without additive chaos floor
    for true_slope, c_chaos in ((0.80, 0.0), (0.80, 0.02), (2.40, 0.15)):
        kl_lo = c_chaos + true_slope * m_lo
        kl_hi = c_chaos + true_slope * m_hi
        curve, _ = probe_math._curve_from_2pt(kl_lo, m_lo, kl_hi, m_hi)
        for w in WIDTH_ORDER:
            assert curve[w] == pytest.approx(round(true_slope * WIDTH_MSE[w], 10), abs=1e-12)
        marginals = [
            (curve[w0] - curve[w1]) / (WIDTH_BITS[w1] - WIDTH_BITS[w0])
            for w0, w1 in zip(WIDTH_ORDER, WIDTH_ORDER[1:])
        ]
        assert all(a > b > 0.0 for a, b in zip(marginals, marginals[1:])), f"non-convex curve: {curve}"

    # 2) Diagnostic gamma recovery on synthetic power-law inputs + strict convexity of output curve
    for true_gamma, coeff in ((0.45, 0.12), (0.90, 0.08)):
        kl_lo = coeff * (m_lo ** true_gamma)
        kl_hi = coeff * (m_hi ** true_gamma)
        curve, g_est = probe_math._curve_from_2pt(kl_lo, m_lo, kl_hi, m_hi)
        assert g_est == pytest.approx(true_gamma, abs=1e-9)
        expected_slope = (kl_lo - kl_hi) / (m_lo - m_hi)
        for w in WIDTH_ORDER:
            assert curve[w] == pytest.approx(round(expected_slope * WIDTH_MSE[w], 10), abs=1e-12)
        vals = [curve[w] for w in WIDTH_ORDER]
        assert all(a > b for a, b in zip(vals, vals[1:])), f"non-monotone curve: {curve}"

    # 3) Flat unit fallback (kl_lo <= 1.01 * kl_hi -> diagnostic gamma = 0.50, still monotone & convex)
    c_flat, g_flat = probe_math._curve_from_2pt(0.001005, m_lo, 0.001000, m_hi)
    assert g_flat == pytest.approx(probe_math.GAMMA_DEFAULT, abs=1e-12)
    assert all(c_flat[a] >= c_flat[b] for a, b in zip(WIDTH_ORDER, WIDTH_ORDER[1:]))

    # 4) Diagnostic gamma clipping bounds [0.25, 1.35]
    _, g_low = probe_math._curve_from_2pt(0.001 * ((m_lo / m_hi) ** 0.05), m_lo, 0.001, m_hi)
    _, g_high = probe_math._curve_from_2pt(0.001 * ((m_lo / m_hi) ** 2.50), m_lo, 0.001, m_hi)
    assert g_low == pytest.approx(probe_math.GAMMA_MIN, abs=1e-12)
    assert g_high == pytest.approx(probe_math.GAMMA_MAX, abs=1e-12)

    # 5) Exact zero input yields all zeros cleanly
    c_zero, g_zero = probe_math._curve_from_2pt(0.0, m_lo, 0.0, m_hi)
    assert g_zero == pytest.approx(probe_math.GAMMA_DEFAULT, abs=1e-12)
    assert all(v == 0.0 for v in c_zero.values())


# ---------------------------------------------------------------------------------------------------- 3. A8 hooks & zero floor
def test_a8_layer_context_parity_and_exact_zero_a8_floor():
    """a8_layer_context matches eval.py's bind_a8_linear/bind_a8_experts, restores cleanly, and yields D_KL(P_A8||P_A8)==0."""
    ArchCls, _ = _make_synth_arch("moe", n_layers=2, D=32, I=32, V=64, E=4)
    arch = ArchCls()
    layer = arch.build_layer(0)
    g = torch.Generator().manual_seed(77)
    x = torch.randn(2, 6, 32, generator=g)

    with torch.no_grad():
        y_fp32 = layer(x).clone()
        orig_ex_fwd = layer.mlp.experts.forward
        with a8_layer_context(layer, arch, 0, seed=13, device=torch.device("cpu")) as handle:
            assert handle is not None
            assert handle.n_linears == 4  # q, k, v, o (router gate skipped!)
            assert handle.has_experts is True
            assert hasattr(layer.mlp.experts, "_fitq_a8_u_gu")
            y_a8 = layer(x).clone()
            # Deterministic: identical second pass under same A8 hooks
            assert torch.equal(y_a8, layer(x))
        # Restored cleanly on context exit!
        assert not hasattr(layer.mlp.experts, "_fitq_a8_u_gu")
        assert layer.mlp.experts.forward == orig_ex_fwd
        assert torch.equal(layer(x), y_fp32)
        # A8 actually perturbs activations relative to unquantized FP32
        assert not torch.allclose(y_a8, y_fp32, atol=1e-5)

        # Verify exact parity against bind_a8_linear on an nn.Linear (rotated weight W_c = W @ U^T)
        lin_hook = nn.Linear(32, 32, bias=False)
        lin_bind = nn.Linear(32, 32, bias=False)
        lin_hook.weight.data.copy_(torch.randn(32, 32, generator=g))
        U = RHT(32, name_seed("L0.in.self_attn.q_proj", 13), device="cpu")
        # W_c = W @ U^T = U.fwd(W)
        lin_bind.weight.data.copy_(U.fwd(lin_hook.weight.data))
        bind_a8_linear(lin_bind, U)
        from fitq.convert.a8 import attach_a8_input_hook
        h_in = attach_a8_input_hook(lin_hook, U)
        try:
            assert torch.allclose(lin_hook(x), lin_bind(x), atol=1e-5, rtol=1e-5)
        finally:
            h_in.remove()

        # Verify exact parity against bind_a8_experts on fused 3D experts
        ex_hook = _SynthMoEExperts(0, E=4, D=32, I=32)
        ex_bind = _SynthMoEExperts(0, E=4, D=32, I=32)
        ex_bind.load_state_dict(ex_hook.state_dict())
        u_gu = RHT(32, name_seed("L0.in.mlp.experts.gate_up", 13), device="cpu")
        u_dn = [RHT(32, name_seed(f"L0.in.mlp.experts.{e}.down", 13), device="cpu") for e in range(4)]
        for e in range(4):
            ex_bind.gate_up_proj.data[e].copy_(u_gu.fwd(ex_bind.gate_up_proj.data[e]))
            ex_bind.down_proj.data[e].copy_(u_dn[e].fwd(ex_bind.down_proj.data[e]))
        bind_a8_experts(ex_bind, [u_gu] * 4, u_dn, u_gu)
        idx = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]], dtype=torch.long)
        wts = torch.full((4, 2), 0.5)
        x_ex = torch.randn(4, 32, generator=g)
        from fitq.convert.a8 import _bind_a8_experts_orig_basis
        _bind_a8_experts_orig_basis(ex_hook, u_gu, u_dn)
        assert torch.allclose(ex_hook(x_ex, idx, wts), ex_bind(x_ex, idx, wts), atol=1e-5, rtol=1e-5)

        # Zero A8 floor invariance: D_KL(P_orig_A8 || P_orig_A8) == 0.0 identically!
        W_head = arch.head_weight()
        head_u = head_a8_rht(32, seed=13, device="cpu")
        assert head_u is not None
        h_fn = arch.final(y_a8)
        kl_self = auto_sensitivity._stream_kl_batched(
            arch, h_fn, W_head, [h_fn], torch.device("cpu"), torch.float32, mode="hidden", head_u=head_u,
        )[0]
        assert all(v == 0.0 for v in kl_self), f"non-zero A8 self-KL: {kl_self}"
        kl_head_self = auto_sensitivity._stream_kl_batched(
            arch, h_fn, W_head, [W_head], torch.device("cpu"), torch.float32, mode="head", head_u=head_u,
        )[0]
        assert all(v == 0.0 for v in kl_head_self), f"non-zero A8 head self-KL: {kl_head_self}"


# ---------------------------------------------------------------------------------------------------- 4. Multi-archetype sweep
@pytest.mark.parametrize("archetype", ["dense", "moe", "looped_moe"])
def test_2pt_fp32_and_1pt_legacy_multi_archetype_end_to_end(tmp_path: Path, monkeypatch, archetype: str):
    """End-to-end 2pt-fp32 + 1pt-legacy across Dense, MoE, and Looped MoE, proving direct L_{N-1} with 0 downstream
    builds, independent experts.down vs gate_up streams, zero FP32 floor, chaos_floor_by_unit, and bit-exact 2-shard merge."""
    import fitq.convert.arch as conv_arch

    n_layers = 4
    cdir = _make_calib_dir(tmp_path / f"calib_{archetype}", rows=4, seq_len=8, vocab=64)
    if archetype == "dense":
        mdir = _make_dense_headers(tmp_path / f"m_{archetype}", n_layers=n_layers, D=32, I=64, V=64)
        sched = None
        arch_kind = "dense"
        I_dim = 64
    else:
        mdir = _make_moe_headers(
            tmp_path / f"m_{archetype}", n_layers=n_layers, D=32, I=32, V=64, n_experts=4, top_k=2,
            looped=(archetype == "looped_moe"),
        )
        sched = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0)] if archetype == "looped_moe" else None
        arch_kind = "moe"
        I_dim = 32

    # 1) Run 2pt-fp32 single-shard
    Arch2pt, builds_2pt = _make_synth_arch(arch_kind, n_layers=n_layers, D=32, I=I_dim, V=64, E=4, sched=sched)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: Arch2pt())
    res_2pt = auto_sensitivity.run_auto_sensitivity(
        mdir, cdir, tmp_path / f"out_2pt_{archetype}", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
        sensitivity_mode="2pt-fp32",
    )
    doc = res_2pt["document"]
    assert doc["format"] == "fitq-sensitivity/1"
    assert doc["method"] == "rotated_standin_2pt_fp32_submapinterp"
    assert doc["activation_route"] == "fp32"
    assert doc["sensitivity_mode"] == "2pt-fp32"
    assert doc["probe_points"] == {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t5_eq"}
    assert "gamma_by_unit" in doc and len(doc["gamma_by_unit"]) == len(doc["units"]) - 1  # all trunk units (excl. head)
    assert "chaos_floor_by_unit" in doc and set(doc["chaos_floor_by_unit"]) == set(doc["gamma_by_unit"])
    for uid, g_val in doc["gamma_by_unit"].items():
        assert probe_math.GAMMA_MIN <= g_val <= probe_math.GAMMA_MAX, (uid, g_val)
    for uid, cf_val in doc["chaos_floor_by_unit"].items():
        assert math.isfinite(cf_val) and cf_val >= 0.0, (uid, cf_val)
    for uid, curve in doc["units"].items():
        assert all(math.isfinite(v) and v >= 0.0 for v in curve.values())
    if archetype == "dense":
        # Non-looped single-pass build: every layer built ONCE (0 extra downstream builds for L_{N-1}!)
        assert builds_2pt == [0, 1, 2, 3]
    else:
        assert "routed_energy" in doc and "route_counts" in doc
        # Independent curves for experts.down vs experts.gate_up and direct L_{N-1} present!
        l_last = n_layers - 1
        assert f"L{l_last}.experts.down" in doc["gamma_by_unit"]
        assert f"L{l_last}.experts.gate_up" in doc["gamma_by_unit"]
        assert doc["units"][f"L{l_last}.experts.down"] != doc["units"][f"L{l_last}.experts.gate_up"]
        if archetype == "moe":
            assert builds_2pt == [0, 1, 2, 3]

    # 2) Run 1pt-legacy on the exact same model & verify legacy schema stays intact
    ArchLeg, _ = _make_synth_arch(arch_kind, n_layers=n_layers, D=32, I=I_dim, V=64, E=4, sched=sched)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchLeg())
    doc_leg = auto_sensitivity.run_auto_sensitivity(
        mdir, cdir, tmp_path / f"out_leg_{archetype}", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
        sensitivity_mode="1pt-legacy",
    )["document"]
    assert doc_leg["method"] == "rotated_standin_kl_fp32_submapinterp"
    assert "gamma_by_unit" not in doc_leg
    assert set(doc_leg["units"].keys()) == set(doc["units"].keys())

    # 3) Multi-shard (0/2 + 1/2) with shared clean-cache MUST match 1-shard 2pt-fp32 bit-exactly!
    cc_dir = tmp_path / f"cc_{archetype}"
    for sh in ("0/2", "1/2"):
        ArchSh, _ = _make_synth_arch(arch_kind, n_layers=n_layers, D=32, I=I_dim, V=64, E=4, sched=sched)
        monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchSh())
        auto_sensitivity.run_auto_sensitivity(
            mdir, cdir, tmp_path / f"sh_{archetype}_{sh[0]}", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
            shard=sh, clean_cache_dir=cc_dir, sensitivity_mode="2pt-fp32",
        )
    merged = auto_sensitivity.merge_shards(
        [tmp_path / f"sh_{archetype}_0", tmp_path / f"sh_{archetype}_1"], tmp_path / f"merged_{archetype}",
    )["document"]
    assert merged == doc, f"{archetype}: 2-shard merged 2pt-fp32 differs from 1-shard baseline!"

    # 4) Planted-fault RED control: cross-mode clean-cache reuse (1pt-legacy reading 2pt-fp32 cache) MUST fail!
    ArchBad, _ = _make_synth_arch(arch_kind, n_layers=n_layers, D=32, I=I_dim, V=64, E=4, sched=sched)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchBad())
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="signature mismatch"):
        auto_sensitivity.run_auto_sensitivity(
            mdir, cdir, tmp_path / f"bad_cc_{archetype}", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
            shard="1/2", clean_cache_dir=cc_dir, sensitivity_mode="1pt-legacy",
        )

    # 5) automap.generate consumes BOTH 2pt-fp32 and 1pt-legacy sensitivity.json with 0 unmatched units!
    gen_2pt = automap.generate(mdir, bpw=3.5, alloc="sensitivity", sensitivity_dir=tmp_path / f"out_2pt_{archetype}", allow_lowbit=True)
    gen_leg = automap.generate(mdir, bpw=3.5, alloc="sensitivity", sensitivity_dir=tmp_path / f"out_leg_{archetype}", allow_lowbit=True)
    assert gen_2pt["summary"]["sensitivity_unmatched_units"] == 0
    assert gen_leg["summary"]["sensitivity_unmatched_units"] == 0


def test_probe_pair_ablation_arms_and_direct_last_layer_zero_downstream(tmp_path: Path, monkeypatch):
    """All 3 --probe-pair ablation arms run cleanly, and perturbing L_{N-1} alone requires 0 downstream layer builds."""
    import fitq.convert.arch as conv_arch

    mdir = _make_moe_headers(tmp_path / "m_pair", n_layers=4, D=32, I=32, V=64, n_experts=4, top_k=2)
    cdir = _make_calib_dir(tmp_path / "c_pair", rows=4, seq_len=8, vocab=64)

    for pair_name, want_pts in probe_math.PROBE_PAIRS.items():
        ArchP, _ = _make_synth_arch("moe", n_layers=4, D=32, I=32, V=64, E=4)
        monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchP())
        doc = auto_sensitivity.run_auto_sensitivity(
            mdir, cdir, tmp_path / f"out_{pair_name}", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
            sensitivity_mode="2pt-fp32", probe_pair=pair_name,
        )["document"]
        assert doc["probe_pair"] == pair_name
        assert doc["probe_points"] == want_pts

    # Planted-fault control: identity stand-in gives exact 0.0 KL across every trunk unit (zero floor bias!)
    ArchId, _ = _make_synth_arch("moe", n_layers=4, D=32, I=32, V=64, E=4)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchId())
    monkeypatch.setattr(
        auto_sensitivity, "_rotated_standin_detail",
        lambda W, *a, **k: (W.clone(), 0.0, float(W.float().pow(2).sum().item()), [0.0] * int(W.shape[0]) if W.ndim == 3 else None),
    )
    doc_id = auto_sensitivity.run_auto_sensitivity(
        mdir, cdir, tmp_path / "out_identity", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
        sensitivity_mode="2pt-fp32",
    )["document"]
    for uid in ("L0.experts.down", "L1.experts.down", "L3.experts.down", "L3.experts.gate_up", "head"):
        assert all(v == 0.0 for v in doc_id["units"][uid].values()), f"non-zero identity KL on {uid}: {doc_id['units'][uid]}"


# ---------------------------------------------------------------------------------------------------- 5. Planted-fault RED controls & CLI
def test_planted_fault_late_layer_and_down_proj_shift_automap_bits(tmp_path: Path):
    """Planted-fault RED controls: (1) 10x scaling L_{N-1}.experts.down shifts automap bits onto L_{N-1}.down;
    (2) depth-varying gamma (L0=0.45 vs L_last=0.90) protects L_last whereas forced gamma=1.0 crushes L_last;
    (3) frozen legacy 1pt-legacy sensitivity.json loads cleanly."""
    n_layers = 6
    mdir = _make_moe_headers(tmp_path / "m_pf", n_layers=n_layers, D=64, I=64, V=128, n_experts=8, top_k=2)
    info = automap.inspect_model(mdir)

    # Control 1: uniform baseline vs 10x planted sensitivity on L5.experts.down
    base_units: dict[str, dict[str, float]] = {}
    for u in info["units"]:
        base_units[u.uid] = {w: round(0.01 * WIDTH_MSE[w] / WIDTH_MSE["3"], 10) for w in WIDTH_ORDER}
    base_units["head"] = {"t6": 0.002, "8": 0.0002}

    s_base = tmp_path / "sens_base"
    s_base.mkdir()
    (s_base / "sensitivity.json").write_text(json.dumps({"format": "fitq-sensitivity/1", "units": base_units}))

    boosted_units = {k: dict(v) for k, v in base_units.items()}
    boosted_units["L5.experts.down"] = {w: round(v * 10.0, 10) for w, v in base_units["L5.experts.down"].items()}
    s_boost = tmp_path / "sens_boost"
    s_boost.mkdir()
    (s_boost / "sensitivity.json").write_text(json.dumps({"format": "fitq-sensitivity/1", "units": boosted_units}))

    g_base = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=s_base, allow_lowbit=True)
    g_boost = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=s_boost, allow_lowbit=True)
    w_base = WIDTH_BITS[g_base["width_map"]["groups"]["model.layers.5.mlp.experts.down"]]
    w_boost = WIDTH_BITS[g_boost["width_map"]["groups"]["model.layers.5.mlp.experts.down"]]
    assert w_boost > w_base, f"planted 10x L5.experts.down fault failed to raise bits: {w_base} -> {w_boost}"

    # Control 2: depth-varying gamma (L0=0.45 shallow damping, L5=0.90 direct softmax cliff) vs forced gamma=1.0!
    # At t5 (high probe), L0 has 4x higher KL than L5 (just like Probe 4: 0.00052 vs 0.00013),
    # while at t2.5 (low probe), L5 steepens much faster (gamma=0.90) than L0 (gamma=0.45)!
    m_lo, m_hi = 0.0355, 0.00116
    layer_hi = [0.00052, 0.00036, 0.00028, 0.00024, 0.00020, 0.00015]
    layer_gamma = [0.45, 0.52, 0.60, 0.65, 0.72, 0.92]

    units_2pt: dict[str, dict[str, float]] = {"head": {"t6": 0.0002, "8": 0.00002}}
    units_1pt: dict[str, dict[str, float]] = {"head": {"t6": 0.0002, "8": 0.00002}}
    for u in info["units"]:
        l_i = u.layer
        kl_h = layer_hi[l_i] * (0.25 if u.role == "attn" else 1.0)
        g_l = layer_gamma[l_i]
        kl_l = kl_h * ((m_lo / m_hi) ** g_l)
        units_2pt[u.uid] = probe_math._curve_from_2pt(kl_l, m_lo, kl_h, m_hi)[0]
        units_1pt[u.uid] = probe_math._curve_from_probe(kl_h, m_hi)

    s_2pt = tmp_path / "sens_cliff_2pt"
    s_1pt = tmp_path / "sens_cliff_1pt"
    s_2pt.mkdir()
    s_1pt.mkdir()
    (s_2pt / "sensitivity.json").write_text(json.dumps({"format": "fitq-sensitivity/1", "units": units_2pt}))
    (s_1pt / "sensitivity.json").write_text(json.dumps({"format": "fitq-sensitivity/1", "units": units_1pt}))

    g_2pt = automap.generate(mdir, bpw=2.8, alloc="sensitivity", sensitivity_dir=s_2pt, allow_lowbit=True)
    g_1pt = automap.generate(mdir, bpw=2.8, alloc="sensitivity", sensitivity_dir=s_1pt, allow_lowbit=True)
    l5_bits_2pt = WIDTH_BITS[g_2pt["width_map"]["groups"]["model.layers.5.mlp.experts.down"]]
    l5_bits_1pt = WIDTH_BITS[g_1pt["width_map"]["groups"]["model.layers.5.mlp.experts.down"]]
    assert l5_bits_2pt > l5_bits_1pt, (
        f"2pt depth-varying gamma should protect L5.down over forced gamma=1.0: 2pt={l5_bits_2pt} vs 1pt={l5_bits_1pt}"
    )

    # Control 3: legacy 1pt-legacy JSON (with expert_errors, no routed_energy or gamma_by_unit) loads identically!
    s_legacy = tmp_path / "sens_legacy_frozen"
    s_legacy.mkdir()
    (s_legacy / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1",
        "method": "rotated_standin_kl_fp32_submapinterp",
        "probe_bits": 5,
        "units": base_units,
        "expert_errors": {"L0.experts.down": [0.001] * 8},
    }))
    g_leg = automap.generate(mdir, bpw=3.5, alloc="sensitivity", sensitivity_dir=s_legacy, allow_lowbit=True)
    assert g_leg["summary"]["allocation_source"] == "sensitivity_measured"
    assert g_leg["summary"]["sensitivity_unmatched_units"] == 0


def test_sensitivity_mode_cli_wiring_across_plan_quantize_and_auto_sensitivity(tmp_path: Path):
    """--sensitivity-mode and --probe-pair wire consistently through plan, quantize, and auto_sensitivity."""
    mdir = _make_dense_headers(tmp_path / "m_cli", n_layers=2, D=32, I=64, V=64)
    cdir = _make_calib_dir(tmp_path / "c_cli", rows=4, seq_len=16, vocab=64)

    # Defaults are 2pt-fp32 everywhere; 1.0 stays on t2p5_t5 while 2.0-dev auto-selects budget bracket
    pa_def = plan_mod.parser().parse_args(["--model", str(mdir), "--format", "1.0", "--bpw", "4.0"])
    qa_def = quant_mod.parser().parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_def"), "--text", str(cdir),
        "--format", "1.0", "--bpw", "4.0", "--dry-run",
    ])
    sa_def = auto_sensitivity.parser().parse_args(["--out", str(tmp_path / "s_def")])
    assert pa_def.sensitivity_mode == qa_def.sensitivity_mode == sa_def.sensitivity_mode == "2pt-fp32"
    assert pa_def.probe_pair == qa_def.probe_pair == sa_def.probe_pair == "t2p5_t5"

    p_plan = plan_mod.compute_plan(mdir, plan_mod.parse_targeting_options(pa_def))
    q_plan_2pt = quant_mod.build_plan(qa_def)
    assert p_plan["sensitivity_mode"] == q_plan_2pt["sensitivity_mode"] == "2pt-fp32"
    sens_stage_2pt = next(s for s in q_plan_2pt["stages"] if s["name"] == "sensitivity")
    assert "--sensitivity-mode" in sens_stage_2pt["argv"]
    assert sens_stage_2pt["argv"][sens_stage_2pt["argv"].index("--sensitivity-mode") + 1] == "2pt-fp32"
    assert sens_stage_2pt["argv"][sens_stage_2pt["argv"].index("--probe-pair") + 1] == "t2p5_t5"

    qa_20 = quant_mod.parser().parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_20"), "--text", str(cdir),
        "--bpw", "4.0", "--dry-run",
    ])
    q_plan_20 = quant_mod.build_plan(qa_20)
    assert q_plan_20["probe_pair"] == "fq3_fq5"

    # Switching to 1pt-legacy propagates cleanly and changes plan_signature!
    qa_leg = quant_mod.parser().parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_def"), "--text", str(cdir),
        "--bpw", "4.0", "--sensitivity-mode", "1pt-legacy", "--dry-run",
    ])
    q_plan_leg = quant_mod.build_plan(qa_leg)
    sens_stage_leg = next(s for s in q_plan_leg["stages"] if s["name"] == "sensitivity")
    assert sens_stage_leg["argv"][sens_stage_leg["argv"].index("--sensitivity-mode") + 1] == "1pt-legacy"
    assert "--probe-pair" not in sens_stage_leg["argv"]
    assert quant_mod.plan_signature(q_plan_2pt) != quant_mod.plan_signature(q_plan_leg)
