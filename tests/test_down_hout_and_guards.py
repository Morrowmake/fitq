# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Targeted unit and planted-fault tests for:
  1. Shared [D, D] H_out on routed MoE down_proj (zero extra capture, +0 B, per-expert out_signs,
     damp_out=1.0, graceful fallback, and composition with --offload-experts & cross-chunk batching).
  2. syrk_gram rank-deficient FP64 PSD guard (4x-repeated-stream [N, 4*D] passes hinv_chol at
     damp=0.01; planted truly-indefinite Hessian still raises HessianError RED).
  3. Opt-in --embedding int8row|exact plumbing through fitq plan / fitq quantize / automap
     (exact disk & replicated-VRAM delta, driver pass-through, default int8row unchanged).
"""
from __future__ import annotations

import json
import struct
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from fitq import cli as fq_cli
from fitq import plan as fq_plan
from fitq import quantize as fq_quantize
from fitq.budget import automap
from fitq.convert import layer as fq_layer
from fitq.convert import syrk as fq_syrk
from fitq.convert.capture import HessianHooks
from fitq.convert.layer import LayerCtx, round_experts, shared_down_hout_from_dense
from fitq.convert.rounding import HessianError, hinv_chol, prepare_hessian
from tests._enc_guard import needs_trellis_encoder
from fitq.convert.settings import load as load_settings
from fitq.convert.syrk import is_gram_psd, syrk_gram
from fitq.convert.twosided import prepare_hout
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import Rotations, rotate_hessian
from fitq.format.records import PackedTensor


def _dummy_moe_settings():
    return types.SimpleNamespace(
        experts_module="mlp.experts",
        onesided=(),
        shared_expert_inputs=("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
        checkpoint_local=lambda n: n,
        linear_role=lambda name, layer=None: (
            "shared" if name.startswith("mlp.shared_expert.") else "attn"
        ),
    )


def _record_payload_bytes(records: list) -> int:
    total = 0
    for r in records:
        for attr in ("states", "u8", "u6", "s_row", "out_neg", "neg"):
            t = getattr(r, attr, None)
            if isinstance(t, torch.Tensor):
                total += int(t.numel()) * int(t.element_size())
    return total


# ----------------------------------------------------------------------------------------------------------------------
# 1. Shared [D, D] H_out on Routed down_proj
# ----------------------------------------------------------------------------------------------------------------------
def test_shared_down_hout_from_dense_across_all_moe_families():
    """shared_down_hout_from_dense resolves the exact shared down_proj [D, D] tensor across all MoE families
    with a shared expert, and returns None cleanly on MoE models without a shared expert or when absent."""
    models_dir = Path(__file__).resolve().parents[1] / "fitq" / "format" / "models"
    D = 64
    I_sh = 32

    expected_shared_down = {
        "qwen3_5_moe.json": ("mlp.shared_expert.down_proj", "mlp.shared_expert.gate_proj"),
        "qwen4_exp.json": ("mlp.shared_expert.down_proj", "mlp.shared_expert.gate_proj"),
        "glm5_next.json": ("mlp.shared_experts.down_proj", "mlp.shared_experts.gate_proj"),
        "kolibri1.json": ("mlp.shared_experts.down_proj", "mlp.shared_experts.gate_proj"),
        "deepseek_v41.json": ("ffn.shared_experts.w2", "ffn.shared_experts.w1"),
        "ergo.json": ("feed_forward.shared_down_proj", "feed_forward.shared_up_proj"),
    }
    for fname, (down_k, in_k) in expected_shared_down.items():
        st = load_settings(models_dir / fname)
        t_down = torch.eye(D, dtype=torch.float32) * 3.5
        t_in = torch.eye(I_sh, dtype=torch.float32)
        t_in_same_d = torch.eye(D, dtype=torch.float32) * 9.0
        # Even if an input shared projection happens to have shape (D, D), it must NOT be picked over down_proj.
        hd = {"self_attn.o_proj": torch.eye(D), in_k: t_in_same_d, down_k: t_down}
        got = shared_down_hout_from_dense(hd, D, st, layer=0)
        assert got is t_down, f"{fname}: expected {down_k}, got {got}"
        # Wrong shape must be ignored
        assert shared_down_hout_from_dense({down_k: t_in}, D, st, layer=0) is None
        # MTP prefix kp='layers.0.'
        got_mtp = shared_down_hout_from_dense(
            {"fc": torch.eye(D), f"layers.0.{in_k}": t_in_same_d, f"layers.0.{down_k}": t_down},
            D,
            st,
            layer=-1,
            kp="layers.0.",
        )
        assert got_mtp is t_down, f"{fname}: MTP prefixed shared down not resolved"

    # MoE models without a shared expert must cleanly return None
    for fname in ("inkling2_loop.json", "inkling2_small.json", "olmoe.json"):
        st = load_settings(models_dir / fname)
        hd = {"self_attn.o_proj": torch.eye(D), "self_attn.q_proj": torch.eye(D)}
        assert shared_down_hout_from_dense(hd, D, st, layer=0) is None, f"{fname}: unexpected shared H_out"

    assert shared_down_hout_from_dense(None, D, None, layer=0) is None
    assert shared_down_hout_from_dense({}, D, None, layer=0) is None


@needs_trellis_encoder
def test_round_experts_shared_down_hout_activates_rotates_and_zero_extra_bytes(monkeypatch):
    """Shared [D, D] H_out activates on routed down_proj with per-expert out_signs and damp_out=1.0,
    preserves exact +0 B file size, falls back cleanly when absent or twosided=False, and actually
    lowers H_out-weighted error (planted-fault control fails RED if H_out is ignored)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261208)
    E, I, D = 4, 32, 64
    ex = types.SimpleNamespace(
        gate_up_proj=torch.randn(E, 2 * I, D, dtype=torch.float32, device=dev) * 0.1,
        down_proj=torch.randn(E, D, I, dtype=torch.float32, device=dev) * 0.1,
        act_fn=torch.nn.functional.silu,
    )
    x = torch.randn(48, D, dtype=torch.float32)
    idx = torch.randint(0, E, (48, 2), dtype=torch.long)
    w = torch.full((48, 2), 0.5, dtype=torch.float32)
    rec_calls = [(x, idx, w)]

    # Strongly anisotropic [D, D] shared_expert.down_proj H_out (non-diagonal + skewed spectrum)
    g_ho = torch.Generator(device="cpu").manual_seed(77)
    A = torch.randn(D, D, generator=g_ho, dtype=torch.float32)
    scale = torch.cat([torch.full((D // 4,), 25.0), torch.full((3 * D // 4,), 0.25)])
    A = A * scale[:, None]
    Ho_shared = (A @ A.T) / D
    Ho_shared = 0.5 * (Ho_shared + Ho_shared.T)

    c_t3 = CodeChoice("fq3", effort="keep64", kernel="generic")
    st = _dummy_moe_settings()
    pfx = "model.language_model.layers.0."

    # 1. Baseline: one-sided (shared_down_hout=None)
    ctx_one = LayerCtx(
        choice=c_t3,
        rots=Rotations(0, dev),
        device=dev,
        damp_out=1.0,
        twosided=True,
        experts_twosided=False,
        expert_chunk=4,
        keep_orig=True,
        settings=st,
    )
    recs_one, stats_one, orig_one = round_experts(
        ex, 0, pfx, "L0", "", rec_calls, None, ctx_one, lambda *_: None, tap_chunk=4, shared_down_hout=None
    )

    # 2. Shared [D, D] H_out on routed down_proj (hx=None -> zero extra expert H_out capture!)
    seen_items = {}
    orig_ri = fq_layer.round_items

    def spy_ri(items, *a, **kw):
        for it in items:
            seen_items[it.name] = None if it.Hop is None else it.Hop.detach().clone()
        return orig_ri(items, *a, **kw)

    monkeypatch.setattr(fq_layer, "round_items", spy_ri)
    ctx_sh = LayerCtx(
        choice=c_t3,
        rots=Rotations(0, dev),
        device=dev,
        damp_out=1.0,
        twosided=True,
        experts_twosided=False,
        expert_chunk=4,
        keep_orig=True,
        settings=st,
    )
    recs_sh, stats_sh, orig_sh = round_experts(
        ex, 0, pfx, "L0", "", rec_calls, None, ctx_sh, lambda *_: None, tap_chunk=4, shared_down_hout=Ho_shared
    )

    # Verify gate_up stayed one-sided while every down_proj received Ho_shared rotated by ITS OWN out_signs at damp_out=1.0
    rots_chk = Rotations(0, dev)
    Ho_dev = Ho_shared.to(dev)
    hops_down = []
    for e in range(E):
        gu_name = f"{pfx}mlp.experts.{e}.gate_up"
        dn_name = f"{pfx}mlp.experts.{e}.down"
        assert seen_items[gu_name] is None, f"{gu_name} must stay one-sided"
        assert stats_sh[gu_name]["proxy2"] is None
        hop = seen_items[dn_name]
        assert hop is not None and tuple(hop.shape) == (D, D)
        Vp = rots_chk.get(f"L0.out.mlp.experts.{e}.down", D)
        want_hop = prepare_hout(rotate_hessian(Ho_dev, Vp), 1.0)
        assert torch.allclose(hop, want_hop, atol=1e-10, rtol=1e-10), f"e={e}: Hop != prepare_hout(rot(Ho, Vp), 1.0)"
        hops_down.append(hop)
        assert stats_sh[dn_name]["proxy2"] is not None and stats_sh[dn_name]["proxy2"] > 0.0

    # Per-expert out_signs are distinct -> rotated Hop matrices must differ across experts!
    assert not torch.allclose(hops_down[0], hops_down[1]), "experts must use their own distinct out_signs"

    # Zero extra file bytes (+0 B) and identical record structure/out_signs!
    assert _record_payload_bytes(recs_sh) == _record_payload_bytes(recs_one)
    assert len(recs_sh) == len(recs_one)
    dn_changed = 0
    for r_sh, r_one in zip(recs_sh, recs_one):
        assert type(r_sh) is type(r_one)
        if isinstance(r_sh, PackedTensor):
            assert r_sh.name == r_one.name and r_sh.shape == r_one.shape
            assert tuple(r_sh.states.shape) == tuple(r_one.states.shape) and r_sh.states.dtype == r_one.states.dtype
            assert torch.equal(r_sh.out_neg, r_one.out_neg)
            if r_sh.name.endswith(".gate_up"):
                assert torch.equal(r_sh.states, r_one.states), "gate_up must remain bit-identical"
            else:
                if not torch.equal(r_sh.states, r_one.states):
                    dn_changed += 1

    # Planted-fault control: if shared_down_hout were silently ignored, states wouldn't change and Ho-weighted err wouldn't drop!
    assert dn_changed == E, f"expected all {E} down_proj experts to respond to shared H_out, got {dn_changed}"
    Ho_cpu = Ho_shared.double()
    err_one = 0.0
    err_sh = 0.0
    for e in range(E):
        W_e = ex.down_proj[e].detach().cpu().double()
        d1 = W_e - orig_one["down_proj"][e].double()
        d2 = W_e - orig_sh["down_proj"][e].double()
        err_one += float(((Ho_cpu @ d1) * d1).sum().item())
        err_sh += float(((Ho_cpu @ d2) * d2).sum().item())
    assert err_sh < err_one, f"shared H_out must reduce Ho-weighted down_proj error ({err_sh:.6e} vs {err_one:.6e})"

    # Graceful fallback when ctx.twosided=False (even if shared_down_hout is passed)
    ctx_off = LayerCtx(
        choice=c_t3,
        rots=Rotations(0, dev),
        device=dev,
        damp_out=1.0,
        twosided=False,
        experts_twosided=False,
        expert_chunk=4,
        settings=st,
    )
    recs_off, _, _ = round_experts(
        ex, 0, pfx, "L0", "", rec_calls, None, ctx_off, lambda *_: None, tap_chunk=4, shared_down_hout=Ho_shared
    )
    for r_off, r_one in zip(recs_off, recs_one):
        if isinstance(r_off, PackedTensor):
            assert torch.equal(r_off.states, r_one.states)

    # Planted-fault RED: mismatched shared_down_hout shape must refuse loudly
    with pytest.raises(ValueError, match="shared_down_hout shape"):
        round_experts(
            ex, 0, pfx, "L0", "", rec_calls, None, ctx_sh, lambda *_: None, tap_chunk=4,
            shared_down_hout=torch.eye(D // 2),
        )


@needs_trellis_encoder
def test_round_experts_shared_down_hout_composes_with_offload_and_batching(monkeypatch):
    """Shared down_proj H_out produces bit-identical results across Stream C (--offload-experts CPU tensors)
    and Stream D cross-chunk / slim chunked batching."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(99)
    E, I, D = 6, 32, 32
    gu_cpu = torch.randn(E, 2 * I, D, dtype=torch.float32) * 0.1
    dn_cpu = torch.randn(E, D, I, dtype=torch.float32) * 0.1
    x = torch.randn(32, D, dtype=torch.float32)
    idx = torch.randint(0, E, (32, 2), dtype=torch.long)
    w = torch.full((32, 2), 0.5, dtype=torch.float32)
    rec_calls = [(x, idx, w)]
    A = torch.randn(D, D)
    Ho_shared = 0.5 * ((A @ A.T) / D + ((A @ A.T) / D).T)

    c_t4 = CodeChoice("fq4", effort="keep64", kernel="generic")
    st = _dummy_moe_settings()
    pfx = "model.language_model.layers.0."

    # Reference: resident on dev, all 6 experts batched together (max_batch_exps=32)
    ex_res = types.SimpleNamespace(
        gate_up_proj=gu_cpu.to(dev),
        down_proj=dn_cpu.to(dev),
        act_fn=torch.nn.functional.silu,
    )
    monkeypatch.setattr(fq_layer, "_max_shared_down_expert_batch", lambda *a, **kw: 32)
    ctx_ref = LayerCtx(choice=c_t4, rots=Rotations(0, dev), device=dev, twosided=True, experts_twosided=False, expert_chunk=2, settings=st)
    recs_ref, _, _ = round_experts(
        ex_res, 0, pfx, "L0", "", rec_calls, None, ctx_ref, lambda *_: None, tap_chunk=6, shared_down_hout=Ho_shared
    )

    # Offloaded (CPU expert weights, _offload_experts=True, _offload_expert_chunk=2) + slim chunked down path (max_batch_exps=1 < expert_chunk=2)
    ex_off = types.SimpleNamespace(
        gate_up_proj=gu_cpu.clone(),
        down_proj=dn_cpu.clone(),
        act_fn=torch.nn.functional.silu,
        _offload_experts=True,
        _offload_expert_chunk=2,
    )
    monkeypatch.setattr(fq_layer, "_max_shared_down_expert_batch", lambda *a, **kw: 1)
    ctx_off = LayerCtx(choice=c_t4, rots=Rotations(0, dev), device=dev, twosided=True, experts_twosided=False, expert_chunk=2, settings=st)
    recs_off, _, _ = round_experts(
        ex_off, 0, pfx, "L0", "", rec_calls, None, ctx_off, lambda *_: None, tap_chunk=6, shared_down_hout=Ho_shared
    )

    assert len(recs_off) == len(recs_ref)
    for r1, r2 in zip(recs_off, recs_ref):
        if isinstance(r1, PackedTensor):
            assert r1.name == r2.name
            assert torch.equal(r1.states, r2.states), f"mismatch on {r1.name} under offload + slim batching"
            assert torch.equal(r1.s_row, r2.s_row)


# ----------------------------------------------------------------------------------------------------------------------
# 2. syrk_gram Rank-Deficient FP64 PSD Guard
# ----------------------------------------------------------------------------------------------------------------------
def test_syrk_gram_rank_deficient_4x_stream_guard_passes_hinv_chol(monkeypatch):
    """Rank-deficient 4x-repeated-stream [N, 4*D] input passes hinv_chol cleanly at damp=0.01 via syrk_gram's
    exact FP64 guard (both naturally and when fast FP32 SYRK produces a -0.021*mean_diag negative eigenvalue),
    while a planted truly-indefinite matrix still raises HessianError RED."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    N, D = 512, 64
    D4 = 4 * D
    # 4x-repeated stream with per-stream scales + strong outlier direction (rank <= D in 4*D)
    base = torch.randn(N, D, dtype=torch.float32, device=dev)
    u = torch.randn(1, D, dtype=torch.float32, device=dev)
    base = base + 80.0 * torch.randn(N, 1, dtype=torch.float32, device=dev) * u
    scales = [torch.rand(1, D, dtype=torch.float32, device=dev) * 2.0 + 0.1 for _ in range(4)]
    X = torch.cat([(base * s).to(torch.bfloat16) for s in scales], dim=1)

    # 1. Direct syrk_gram -> prepare_hessian -> hinv_chol at damp=0.01
    H = syrk_gram(X)
    assert tuple(H.shape) == (D4, D4)
    W = torch.randn(32, D4, device=dev, dtype=torch.float32)
    Hd, _ = prepare_hessian(H / N, W, damp=0.01)
    U = hinv_chol(Hd, "rank-deficient-4x-direct")
    assert bool(torch.isfinite(U).all())

    # 2. Planted FP32 SYRK rounding fault (-0.021 * mean_diag on a nullspace vector v = [s1*e0, -s0*e0, 0, 0]):
    #    simulate L0 mHC FP32 negative-eigenvalue corruption; verify syrk_gram detects it and recomputes exact FP64!
    H_exact = (X.double().T @ X.double())
    mean_d = float(H_exact.diagonal().mean().item())
    v = torch.zeros(D4, dtype=torch.float64, device=dev)
    v[0] = 1.0 / (2.0 ** 0.5)
    v[D] = -1.0 / (2.0 ** 0.5)
    H_corrupt_f32 = (H_exact - (0.021 * mean_d) * torch.outer(v, v)).float()

    # Confirm planted corruption WOULD fail hinv_chol at damp=0.01 without the guard (RED control!)
    assert not is_gram_psd(H_corrupt_f32, 1e-3), "planted corruption must trip is_gram_psd"
    Hd_bad, _ = prepare_hessian(H_corrupt_f32 / N, W, damp=0.01)
    with pytest.raises(HessianError):
        hinv_chol(Hd_bad, "planted-corrupt-syrk")

    # Now inject H_corrupt_f32 as the fast FP32 SYRK output and verify syrk_gram recovers exact FP64 PSD!
    fp64_calls = []
    orig_fp64 = fq_syrk._fp64_gram

    def spy_fp64(t):
        fp64_calls.append(tuple(t.shape))
        return orig_fp64(t)

    monkeypatch.setattr(fq_syrk, "_use_triton_for", lambda *a, **kw: True)
    monkeypatch.setattr(fq_syrk, "triton_syrk", lambda *a, **kw: H_corrupt_f32.clone())
    monkeypatch.setattr(fq_syrk, "_fp64_gram", spy_fp64)

    H_guarded = syrk_gram(X)
    assert fp64_calls == [(N, D4)], f"expected FP64 guard recompute on {(N, D4)}, got {fp64_calls}"
    assert is_gram_psd(H_guarded, 1e-3)
    Hd_ok, _ = prepare_hessian(H_guarded / N, W, damp=0.01)
    U_ok = hinv_chol(Hd_ok, "rank-deficient-4x-guarded")
    assert bool(torch.isfinite(U_ok).all())

    # 3. Through HessianHooks end-to-end on a 4x-stream linear
    mod = nn.Sequential(nn.Linear(D4, 16, bias=False).to(dev, dtype=torch.bfloat16))
    hooks = HessianHooks(mod)
    hooks.reset_call()
    with torch.no_grad():
        mod(X.view(4, N // 4, D4))
    hooks.remove()
    hres = hooks.result()
    H_hook = hres["H"]["0"].to(dev)
    Hd_hk, _ = prepare_hessian(H_hook, W, damp=0.01)
    U_hk = hinv_chol(Hd_hk, "rank-deficient-4x-hooks")
    assert bool(torch.isfinite(U_hk).all())

    # 4. Planted-fault RED control: a truly indefinite matrix passed directly to prepare_hessian/hinv_chol MUST fail!
    H_indef = torch.eye(64, dtype=torch.float64, device=dev)
    H_indef[0, 1] = 2.0
    H_indef[1, 0] = 2.0  # eigenvalues include 1 - 2 = -1.0 << -0.01
    Hd_indef, _ = prepare_hessian(H_indef, torch.randn(16, 64, device=dev), damp=0.01)
    with pytest.raises(HessianError):
        hinv_chol(Hd_indef, "planted-truly-indefinite")


# ----------------------------------------------------------------------------------------------------------------------
# 3. Opt-In --embedding int8row|exact on fitq plan & fitq quantize
# ----------------------------------------------------------------------------------------------------------------------
def _make_fake_hf_model(tmp_path: Path, *, vocab: int = 8192, hidden: int = 1024, inter: int = 2048, n_layers: int = 2) -> Path:
    mdir = tmp_path / "fake_llama"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Header-only safetensors stub (zero weight payload needed for header inspection / planning)
    hdr = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]},
        "lm_head.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]},
        "model.norm.weight": {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]},
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        hdr[f"{p}input_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}post_attention_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.q_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.v_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.o_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.gate_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.up_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.down_proj.weight"] = {"dtype": "BF16", "shape": [hidden, inter], "data_offsets": [0, 0]}
    hb = json.dumps(hdr).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb)
    return mdir


def test_embedding_opt_in_plan_and_quantize_accounting_and_cli(tmp_path: Path, capsys):
    """--embedding int8row|exact updates exact disk & replicated-VRAM bytes in fitq plan / automap,
    passes --embedding exact to fitq.convert.driver in fitq quantize, and leaves default int8row untouched."""
    vocab, hidden = 16384, 1024
    mdir = _make_fake_hf_model(tmp_path, vocab=vocab, hidden=hidden)

    # Expected exact byte delta for BF16 [vocab, hidden] exact vs int8row (u8 + fp16 per-row scale)
    int8_b = vocab * hidden * 1 + vocab * 2
    exact_b = vocab * hidden * 2
    delta_b = exact_b - int8_b
    assert delta_b > 0

    # 1. fitq plan via CLI (default int8row vs --embedding exact)
    assert fq_cli.main(["plan", "--model", str(mdir), "--bpw", "4.0", "--json"]) == 0
    p_def = json.loads(capsys.readouterr().out)
    assert fq_cli.main(["plan", "--model", str(mdir), "--bpw", "4.0", "--embedding", "exact", "--json"]) == 0
    p_ex = json.loads(capsys.readouterr().out)

    s_def, s_ex = p_def["summary"], p_ex["summary"]
    assert s_def["embedding_mode"] == "int8row"
    assert s_ex["embedding_mode"] == "exact"
    assert abs((s_ex["disk_gb"] - s_def["disk_gb"]) * 1e9 - delta_b) < 2e5
    assert abs((s_ex["text_gpu_vram_gib"] - s_def["text_gpu_vram_gib"]) * (1 << 30) - delta_b) < 2e5
    assert abs((s_ex["replicated_text_vram_gib"] - s_def["replicated_text_vram_gib"]) * (1 << 30) - delta_b) < 2e5
    assert p_def["width_map"]["groups"] == p_ex["width_map"]["groups"]

    # 2. fitq quantize plan + driver argv + plan_signature
    txt_dir = tmp_path / "calib_prebuilt"
    txt_dir.mkdir()
    torch.save(torch.zeros((8, 64), dtype=torch.long), txt_dir / "tokens.pt")
    (txt_dir / "manifest.json").write_text(json.dumps({"rows": 8, "seq_len": 64}), encoding="utf-8")

    out_def = tmp_path / "out_def"
    out_ex = tmp_path / "out_ex"
    a_def = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--out", str(out_def), "--calib", str(txt_dir),
        "--bpw", "4.0",
    ])
    a_ex = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--out", str(out_ex), "--calib", str(txt_dir),
        "--bpw", "4.0", "--embedding", "exact",
    ])
    q_def = fq_quantize.build_plan(a_def)
    q_ex = fq_quantize.build_plan(a_ex)

    assert q_def["embedding"] == "int8row"
    assert q_ex["embedding"] == "exact"
    conv_def = next(s for s in q_def["stages"] if s["name"] == "convert")["argv"]
    conv_ex = next(s for s in q_ex["stages"] if s["name"] == "convert")["argv"]
    assert "--embedding" not in conv_def, "default int8row must not alter convert argv"
    assert "--embedding" in conv_ex and conv_ex[conv_ex.index("--embedding") + 1] == "exact"

    # Also verify plan_map stage under --sensitivity-method fisher carries embedding="exact"
    a_max_ex = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--out", str(tmp_path / "out_max_ex"), "--calib", str(txt_dir),
        "--bpw", "4.0", "--sensitivity-method", "fisher", "--embedding", "exact",
    ])
    q_max_ex = fq_quantize.build_plan(a_max_ex)
    pm_cfg = next(s for s in q_max_ex["stages"] if s["name"] == "plan_map")["config"]
    assert pm_cfg["embedding"] == "exact"

    # Signature must differ between int8row and exact (even with same --out)
    a_ex_same_out = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--out", str(out_def), "--calib", str(txt_dir),
        "--bpw", "4.0", "--embedding", "exact",
    ])
    q_ex_same_out = fq_quantize.build_plan(a_ex_same_out)
    assert fq_quantize.plan_signature(q_def) != fq_quantize.plan_signature(q_ex_same_out)

    # Planted-fault RED: invalid --embedding value must be refused
    with pytest.raises(automap.AutoMapError, match="--embedding"):
        automap.generate(mdir, bpw=4.0, embedding="bogus")
