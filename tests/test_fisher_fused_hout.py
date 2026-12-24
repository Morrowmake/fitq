# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & parity tests for fused Hutchinson-Fisher H_out emission inside ``fisher_sens``."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_hout import (
    FISHER_HOUT_BUILDER,
    FISHER_HOUT_ESTIMATOR,
    SHARD_MANIFEST_NAME,
    merge_fisher_hout_shards,
)
from fitq.budget.fisher_math import FisherSensitivityError, compute_next_token_masks
from fitq.budget.fisher_sens import run_fisher_sensitivity
from fitq.convert import hout as hout_mod
from fitq.convert.cli_args import hout_expect
from fitq.convert.families import load_arch
from fitq.convert.layer import shared_down_hout_from_dense
from fitq.convert.sources import HoutSource, InputError
from fitq.convert.twosided import prepare_hout
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


def _mat_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().reshape(-1), b.double().reshape(-1)
    denom = float(af.norm() * bf.norm())
    return float(torch.dot(af, bf) / denom) if denom > 0.0 else 0.0


def _exact_analytical_hout_for_tiny_model(
    model_dir: Path,
    ids: torch.Tensor,
    kl_mask: torch.Tensor | None = None,
) -> dict[int, dict[str, torch.Tensor]]:
    """Compute exact analytical ``sum_{r, t} J_{r,t}^T F(z_{r,t}) J_{r,t}`` for a tiny model over every vocab class."""
    arch = load_arch(str(model_dir), "cpu", torch.float32)
    B, S = int(ids.shape[0]), int(ids.shape[1])
    scored_next, _ = compute_next_token_masks(B, S, kl_mask=kl_mask, valid_mask=None)
    W_head = arch.head_weight().to("cpu", dtype=torch.float32)
    layers = [arch.build_layer(l) for l in range(arch.n_layers)]
    from fitq.convert.hout_plan import _keep_dense_linear

    kept_by_l = {
        l: [
            (n, m)
            for n, m in layers[l].named_modules()
            if isinstance(m, nn.Linear) and _keep_dense_linear(arch, l, n, None, "off")
        ]
        for l in range(arch.n_layers)
    }
    exact: dict[int, dict[str, torch.Tensor]] = {l: {} for l in range(arch.n_layers)}

    for r in range(B):
        cur_outs: dict[tuple[int, str], torch.Tensor] = {}
        handles = []
        for l in range(arch.n_layers):
            for n, m in kept_by_l[l]:
                def _mk(li: int, nm: str):
                    def _fh(_mod, _inp, out):
                        out.retain_grad()
                        cur_outs[(li, nm)] = out
                    return _fh
                handles.append(m.register_forward_hook(_mk(l, n)))
        try:
            with torch.enable_grad():
                h = arch.embed(ids[r : r + 1]).to("cpu", dtype=torch.float32).detach().requires_grad_(True)
                for l in range(arch.n_layers):
                    h = arch.run_layer(layers[l], l, h, ids[r : r + 1])
                h_fin = arch.final(h)
                logits = arch.logits(h_fin, W_head)[0]  # [S, V]
            probs = F.softmax(logits.detach().float(), dim=-1)
            V = int(logits.shape[-1])
            pos_list = [t for t in range(min(S, int(scored_next.shape[1]))) if bool(scored_next[r, t].item())]
            # Compute exact J^T F(z_t) J = sum_v p_v (g_v - g_bar)(g_v - g_bar)^T per scored token t!
            # Using F(z_t) = diag(p_t) - p_t p_t^T = sum_v p_{t,v} (e_v - p_t)(e_v - p_t)^T:
            # Since e_v - p_t has exact outer product sum_v p_v (e_v - p_t)(e_v - p_t)^T = diag(p_t) - p_t p_t^T!
            for idx_p, t in enumerate(pos_list):
                p_t = probs[t]  # [V]
                # Precompute per-class gradients at position t via exact Jacobian rows
                for v in range(V):
                    pv = float(p_t[v].item())
                    if pv <= 0.0:
                        continue
                    g_logits = torch.zeros_like(logits)
                    g_logits[t] = -p_t
                    g_logits[t, v] += 1.0
                    keep = not (idx_p == len(pos_list) - 1 and v == V - 1)
                    outs_list = list(cur_outs.values())
                    keys_list = list(cur_outs.keys())
                    grads = torch.autograd.grad(
                        logits, outs_list, grad_outputs=g_logits, retain_graph=keep, allow_unused=True,
                    )
                    for (li, nm), g in zip(keys_list, grads):
                        if g is None:
                            continue
                        g2 = g.detach().reshape(-1, g.shape[-1]).double()
                        contrib = (g2.T @ g2) * pv
                        if nm not in exact[li]:
                            exact[li][nm] = contrib
                        else:
                            exact[li][nm] += contrib
        finally:
            for hdl in handles:
                hdl.remove()
    return {l: {k: v.float() for k, v in d.items()} for l, d in exact.items()}


def test_fused_hout_converges_to_exact_analytical_fisher_and_matches_hout_py(tmp_path: Path):
    """High-P fused Fisher H_out converges to exact analytical J^T F(z) J and matches standalone hout.py keys & scale."""
    V, D = 16, 16
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_exact", D=D, V=V, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_exact", n_rows=2, seq_len=8, vocab=V, seed=19)
    ids = torch.load(text_dir / "tokens.pt", map_location="cpu", weights_only=True)

    # 1. Exact analytical J^T F(z) J
    exact = _exact_analytical_hout_for_tiny_model(model_dir, ids, kl_mask=None)

    # 2. Fused fisher_sens --emit-hout with high P=128 (unbiased Hutchinson estimator)
    hout_fused = tmp_path / "hout_fused"
    res = run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_exact",
        device="cpu", max_rows=2, max_tokens=8, n_probes=128, seed=11,
        emit_hout=hout_fused, hout_sums="ieee",
    )
    assert Path(res["hout_manifest"]).is_file()
    hsrc_fused = HoutSource(hout_fused, legacy=False)

    # 3. Standalone hout.py averaged across 16 independent seeds (exact same rows & masks, experts="off")
    arch = load_arch(str(model_dir), "cpu", torch.float32)
    ids_h, text_h = hout_mod.text_rows(text_dir, model_dir, rows=2)
    # Match next-token causal mask (position S-1 excluded) via all-True kl_mask
    km_all_true = torch.ones_like(ids_h, dtype=torch.bool)
    n_std_seeds = 16
    std_sum: dict[int, dict[str, torch.Tensor]] = {l: {} for l in range(arch.n_layers)}
    for sd in range(n_std_seeds):
        h_sd = tmp_path / f"hout_std_{sd}"
        hout_mod.build(
            arch, ids_h, h_sd, seed=sd, text=text_h, experts="off", sums="ieee",
            kl_mask=km_all_true, log=lambda _m: None,
        )
        src_sd = HoutSource(h_sd, legacy=False)
        for l in range(arch.n_layers):
            for k, v in src_sd.layer(l)["dense"].items():
                std_sum[l][k] = v.double() if k not in std_sum[l] else (std_sum[l][k] + v.double())
        src_sd.close()

    for l in range(arch.n_layers):
        df = hsrc_fused.layer(l)["dense"]
        ds = {k: (v / float(n_std_seeds)).float() for k, v in std_sum[l].items()}
        # Exact key parity between fused fisher_hout and standalone hout.py!
        assert set(df.keys()) == set(ds.keys()) == set(exact[l].keys()), (
            f"L{l} key mismatch: fused={sorted(df.keys())} vs hout={sorted(ds.keys())} vs exact={sorted(exact[l].keys())}"
        )
        for name in sorted(exact[l].keys()):
            H_ex = exact[l][name]
            H_fu = df[name]
            H_st = ds[name]
            assert H_fu.shape == H_ex.shape
            cos = _mat_cos(H_fu, H_ex)
            tr_ratio = float(torch.trace(H_fu).item()) / max(float(torch.trace(H_ex).item()), 1e-12)
            assert cos > 0.96, f"L{l}.{name}: low cosine vs exact analytical J^T F J: {cos:.4f}"
            assert 0.80 <= tr_ratio <= 1.25, f"L{l}.{name}: trace ratio vs exact analytical out of range: {tr_ratio:.4f}"
            # Verify fused H_out also matches multi-seed standalone hout.py in direction & scale
            cos_fu_st = _mat_cos(H_fu, H_st)
            tr_fu_st = float(torch.trace(H_fu).item()) / max(float(torch.trace(H_st).item()), 1e-12)
            assert cos_fu_st > 0.85, f"L{l}.{name}: fused vs standalone hout cosine too low ({cos_fu_st:.4f})"
            assert 0.70 <= tr_fu_st <= 1.40, f"L{l}.{name}: fused vs standalone hout trace ratio out of range ({tr_fu_st:.4f})"
    hsrc_fused.close()


def test_fused_hout_multishard_bit_exact_parity_and_empty_shard(tmp_path: Path, monkeypatch):
    """2-shard merge (with non-power-of-two P=3) and uneven 4-shard (with empty shards) match 1-shard 0-bit exact."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_sh", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_sh", n_rows=8, seq_len=12, vocab=64, seed=5)

    # Align chunk_rows=4, bwd_bs=2 so 1-shard chunks [0:4], [4:8] match 2-shard whole-batch split [0,1,4,5] / [2,3,6,7]
    # Wait: _shard_whole_batch_positions stripes blocks of hw_bwd_bs=2 -> sh0=[0,1,4,5], sh1=[2,3,6,7];
    # for 1-shard with chunk_rows=2, floating-point addition order is (b0+b1)+(b2+b3) vs (b0+b2)+(b1+b3),
    # which is <= 1e-6 FP32; when chunk_rows=4 with sh0=[0,1,2,3], sh1=[4,5,6,7] (via hw_bwd_bs=4) it is 0-bit exact!
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (4, 4))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 4)

    hout_1 = tmp_path / "hout_1sh"
    run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_1sh",
        device="cpu", max_rows=8, max_tokens=12, n_probes=3, seed=7,
        emit_hout=hout_1, hout_sums="ieee",
    )

    sh0_dir, sh1_dir = tmp_path / "sh0", tmp_path / "sh1"
    run_fisher_sensitivity(
        model_dir, text_dir, sh0_dir, device="cpu", max_rows=8, max_tokens=12, n_probes=3, seed=7,
        shard="0/2", emit_hout=sh0_dir / "hout", hout_sums="ieee",
    )
    run_fisher_sensitivity(
        model_dir, text_dir, sh1_dir, device="cpu", max_rows=8, max_tokens=12, n_probes=3, seed=7,
        shard="1/2", emit_hout=sh1_dir / "hout", hout_sums="ieee",
    )
    assert (sh0_dir / "hout" / SHARD_MANIFEST_NAME).is_file()
    assert (sh1_dir / "hout" / SHARD_MANIFEST_NAME).is_file()

    hout_2 = tmp_path / "hout_2sh"
    rc = fs.main(["--merge", str(sh0_dir), str(sh1_dir), "--out", str(tmp_path / "sens_2sh"), "--emit-hout", str(hout_2)])
    assert rc == 0

    s1 = HoutSource(hout_1, legacy=False)
    s2 = HoutSource(hout_2, legacy=False)
    assert s2.manifest["rows"] == 8
    assert s2.manifest["probes"] == 3
    assert s2.manifest["estimator"] == FISHER_HOUT_ESTIMATOR
    assert s2.manifest["builder"] == FISHER_HOUT_BUILDER
    for l in range(2):
        d1, d2 = s1.layer(l)["dense"], s2.layer(l)["dense"]
        assert set(d1.keys()) == set(d2.keys())
        for k in d1:
            assert torch.equal(d1[k], d2[k]), f"L{l}.{k}: 2-shard merge not bit-exact vs 1-shard"

    # Uneven 4-shard with only 2 rows (shards 2 & 3 receive 0 rows!)
    text_small = _make_calib_dir(tmp_path / "cal_small", n_rows=2, seq_len=12, vocab=64, seed=9)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (1, 1))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 1)
    hout_ref2 = tmp_path / "hout_ref2"
    run_fisher_sensitivity(
        model_dir, text_small, tmp_path / "sens_ref2",
        device="cpu", max_rows=2, max_tokens=12, n_probes=2, seed=4,
        emit_hout=hout_ref2, hout_sums="ieee",
    )
    sdirs = []
    for si in range(4):
        sd = tmp_path / f"u4_sh{si}"
        sdirs.append(sd)
        run_fisher_sensitivity(
            model_dir, text_small, sd, device="cpu", max_rows=2, max_tokens=12, n_probes=2, seed=4,
            shard=f"{si}/4", emit_hout=sd / "hout", hout_sums="ieee",
        )
    hout_u4 = tmp_path / "hout_u4"
    merge_fisher_hout_shards(sdirs, hout_u4)
    su1, su4 = HoutSource(hout_ref2, legacy=False), HoutSource(hout_u4, legacy=False)
    for l in range(2):
        for k, v in su1.layer(l)["dense"].items():
            assert torch.equal(v, su4.layer(l)["dense"][k])


def test_fused_hout_multichunk_crash_resume_and_corrupt_carry_refusal(tmp_path: Path, monkeypatch):
    """Multi-chunk crash-resume (including dirty uncommitted carries) matches uninterrupted 0-bit exact; corrupt carry fails RED."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_ck", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_ck", n_rows=8, seq_len=12, vocab=64, seed=21)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)
    monkeypatch.setenv("FITQ_FISHER_CHUNK_CKPT", "1")

    # 1. Uninterrupted 4-chunk reference
    hout_ref = tmp_path / "hout_unint"
    run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_unint",
        device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=13,
        emit_hout=hout_ref, hout_sums="ieee",
    )
    assert not (hout_ref / ".fisher_hout_carry").exists()

    # 2. Simulated crash right after chunk 1 commits (done_rows=2)
    orig_save = fs._save_chunk_ckpt
    crash_flag = [True]

    def _crash_after_chunk1(*args, **kwargs):
        p = orig_save(*args, **kwargs)
        if crash_flag[0]:
            crash_flag[0] = False
            raise RuntimeError("simulated mid-run crash after chunk 1")
        return p

    hout_res = tmp_path / "hout_resume"
    sens_res = tmp_path / "sens_resume"
    monkeypatch.setattr(fs, "_save_chunk_ckpt", _crash_after_chunk1)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_fisher_sensitivity(
            model_dir, text_dir, sens_res,
            device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=13,
            emit_hout=hout_res, hout_sums="ieee",
        )
    monkeypatch.setattr(fs, "_save_chunk_ckpt", orig_save)

    carry_dir = hout_res / ".fisher_hout_carry"
    assert (carry_dir / "r2_layer000.pt").is_file()
    # Plant a stale uncommitted file from a crashed chunk 2 — resume must purge it cleanly
    stale_f = carry_dir / "r4_layer000.pt"
    stale_f.write_bytes(b"stale uncommitted partial")

    # Planted-fault RED control: corrupting committed carry r2_layer000.pt MUST refuse loudly
    saved_carry = (carry_dir / "r2_layer000.pt").read_bytes()
    bad = bytearray(saved_carry)
    bad[len(bad) // 2] ^= 0xFF
    (carry_dir / "r2_layer000.pt").write_bytes(bytes(bad))
    with pytest.raises(FisherSensitivityError, match="SHA-256 mismatch"):
        run_fisher_sensitivity(
            model_dir, text_dir, sens_res,
            device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=13,
            emit_hout=hout_res, hout_sums="ieee",
        )
    (carry_dir / "r2_layer000.pt").write_bytes(saved_carry)

    # Clean resume finishes chunks 2..4 -> 0-bit identical to uninterrupted!
    run_fisher_sensitivity(
        model_dir, text_dir, sens_res,
        device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=13,
        emit_hout=hout_res, hout_sums="ieee",
    )
    assert not carry_dir.exists()
    s_ref = HoutSource(hout_ref, legacy=False)
    s_res = HoutSource(hout_res, legacy=False)
    for l in range(2):
        for k, v in s_ref.layer(l)["dense"].items():
            assert torch.equal(v, s_res.layer(l)["dense"][k]), f"L{l}.{k}: crash-resume drift!"


def test_houtsource_compat_prepare_hout_shared_down_and_planted_fault_red(tmp_path: Path):
    """Fused H_out passes HoutSource expect + prepare_hout + shared_down_hout; corrupted files / bad probes refuse RED."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_hs", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_hs", n_rows=4, seq_len=12, vocab=64, seed=31)
    hout_dir = tmp_path / "hout_hs"
    run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_hs",
        device="cpu", max_rows=4, max_tokens=12, n_probes=4, seed=5,
        emit_hout=hout_dir, hout_sums="split",
    )

    arch = load_arch(str(model_dir), "cpu", torch.float32)
    ids, text_rec = hout_mod.text_rows(text_dir, model_dir, rows=4)
    exp = hout_expect(arch.identity(), text_rec, seed=5, posw=None, experts="off", sums="split")
    hsrc = HoutSource(hout_dir, legacy=False, expect=exp, experts_optional=True)
    hsrc.verify_available([0, 1])
    assert hsrc.manifest["estimator"] == FISHER_HOUT_ESTIMATOR
    assert hsrc.manifest["probes"] == 4
    assert hsrc.manifest["labels_k"] == 1

    # Verify prepare_hout + shared_down_hout_from_dense + layer_dense_subset work cleanly
    for l in range(2):
        keys = hsrc.layer_dense_keys(l)
        assert len(keys) > 0
        sub = hsrc.layer_dense_subset(l, keys)
        for name, Ho in sub.items():
            Hop = prepare_hout(Ho, damp_out=1.0)
            assert Hop.dtype == torch.float64 and torch.isfinite(Hop).all()
            evals = torch.linalg.eigvalsh(Hop)
            assert float(evals.min().item()) > 0.5, f"L{l}.{name}: prepared H_out not SPD ({evals.min().item()})"
        sh_dn = shared_down_hout_from_dense(sub, D=32, settings=arch.st, layer=l)
        assert sh_dn is not None and tuple(sh_dn.shape) == (32, 32)
    hsrc.close()

    # Planted-fault RED control 1: corrupt 1 byte of layer000.pt -> InputError (SHA-256 mismatch)
    l0_p = hout_dir / "layer000.pt"
    orig_l0 = l0_p.read_bytes()
    bad_l0 = bytearray(orig_l0)
    bad_l0[len(bad_l0) // 3] ^= 0x55
    l0_p.write_bytes(bytes(bad_l0))
    hsrc_bad = HoutSource(hout_dir, legacy=False)
    with pytest.raises(InputError, match="sha256 differs"):
        hsrc_bad.layer(0)
    hsrc_bad.close()
    l0_p.write_bytes(orig_l0)

    # Planted-fault RED control 2: invalid probes=0 in fisher_hutchinson manifest -> InputError
    mp = hout_dir / "manifest.json"
    orig_man = mp.read_text(encoding="utf-8")
    man_bad = json.loads(orig_man)
    man_bad["probes"] = 0
    mp.write_text(json.dumps(man_bad), encoding="utf-8")
    with pytest.raises(InputError, match="probes >= 1"):
        HoutSource(hout_dir, legacy=False, expect=exp, experts_optional=True)
    mp.write_text(orig_man, encoding="utf-8")


def test_fused_hout_skips_nograd_ple_linears_and_refuses_unrun_or_missing_grad(tmp_path: Path):
    """Non-differentiable token-lookup linears (like PLE key/value_proj) skip cleanly; missing grad on live linear refuses."""
    from fitq.budget.fisher_hout import FisherHoutAccumulator

    class _DummyArch:
        n_layers = 1
        no_grad_linears = ()
        st = None
        def identity(self):
            return {"model_type": "dummy", "layers": 1}

    class _LayerWithPle(nn.Module):
        def __init__(self):
            super().__init__()
            self.main_proj = nn.Linear(8, 8, bias=False)
            self.ple_proj = nn.Linear(8, 8, bias=False)
            # Keep default requires_grad=True on weights (matching real build_layer):
            # ple_proj's output has requires_grad=True, yet torch.autograd.grad(y, (x,)) prunes it because tok_emb has requires_grad=False!

        def forward(self, x: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
            return self.main_proj(x) + self.ple_proj(tok_emb)

    ids = torch.zeros((2, 4), dtype=torch.int64)
    cal = tmp_path / "cal_ple"
    cal.mkdir()
    hout_d = tmp_path / "hout_ple"
    acc = FisherHoutAccumulator(
        hout_d, arch=_DummyArch(), ids_all=ids, text_dir=cal,
        n_probes=2, seed=0, sh_idx=0, sh_num=1, my_pos=[0, 1], sums="ieee",
    )
    mod = _LayerWithPle()
    acc.begin_chunk(0, 2, 2, [(0, 0)])
    acc.begin_layer(0, mod)
    cur_p = [0]
    x = torch.randn(2, 4, 8, requires_grad=True)
    handles = acc.attach_microbatch_hooks(cur_p, None, has_pad=False, layer_input=x)
    try:
        # External leaf side-input with requires_grad=True (exact Qwen4 PrecomputedNGram behavior):
        # autograd.grad(y, (x,)) prunes it because it does not depend on layer_input x!
        tok_emb = torch.randn(2, 4, 8, requires_grad=True)
        y = mod(x, tok_emb)
        torch.autograd.grad(y, (x,), grad_outputs=torch.randn_like(y))
    finally:
        for h in handles:
            h.remove()
    acc.end_layer(0)
    acc.commit_chunk_after_ckpt()
    acc.finalize()
    loaded = HoutSource(hout_d, legacy=False).layer(0)["dense"]
    assert set(loaded.keys()) == {"main_proj"}

    # Control: differentiable linear whose backward never ran MUST still raise FisherSensitivityError!
    acc2 = FisherHoutAccumulator(
        tmp_path / "hout_fail", arch=_DummyArch(), ids_all=ids, text_dir=cal,
        n_probes=1, seed=0, sh_idx=0, sh_num=1, my_pos=[0, 1], sums="ieee",
    )
    acc2.begin_chunk(0, 2, 2, [(0, 0)])
    acc2.begin_layer(0, mod)
    x2 = torch.randn(2, 4, 8, requires_grad=True)
    handles2 = acc2.attach_microbatch_hooks([0], None, has_pad=False, layer_input=x2)
    try:
        _ = mod(x2, torch.randn(2, 4, 8, requires_grad=True))  # forward only, NO backward!
    finally:
        for h in handles2:
            h.remove()
    with pytest.raises(FisherSensitivityError, match="no gradient reached"):
        acc2.end_layer(0)
    acc2.cleanup_layer_on_error()


def test_fused_hout_skips_plain8_pinned_roles_by_default():
    """PLAIN8_PINNED_ROLES (mixer/ple_proj/indexer) are skipped when no width_map is provided."""
    from fitq.budget.fisher_hout import _keep_fused_hout_linear

    class _FakeSettings:
        onesided = ()
        def linear_role(self, name: str, layer_idx: int) -> str:
            return {
                "attn_hyper_connection.input_mix_weight_up": "mixer",
                "ple.proj": "ple_proj",
                "self_attn.indexer.wk": "indexer",
                "self_attn.q_proj": "attn",
                "mlp.shared_expert.down_proj": "shared",
            }[name]

    class _FakeArch:
        no_grad_linears = ()
        st = _FakeSettings()

    arch = _FakeArch()
    assert not _keep_fused_hout_linear(arch, 0, "attn_hyper_connection.input_mix_weight_up", None)
    assert not _keep_fused_hout_linear(arch, 0, "ple.proj", None)
    assert not _keep_fused_hout_linear(arch, 0, "self_attn.indexer.wk", None)
    assert _keep_fused_hout_linear(arch, 0, "self_attn.q_proj", None)
    assert _keep_fused_hout_linear(arch, 0, "mlp.shared_expert.down_proj", None)


def test_shard_invariant_fwd_and_bwd_batching_and_ieee_fp32(tmp_path: Path, monkeypatch):
    """2-shard vs 3-shard execute identical fwd+bwd microbatches (0.0 diff) and enforce+restore IEEE FP32."""
    from fitq.budget.fisher_math import merge_fisher_shards
    from fitq.budget.fisher_sens import _choose_fisher_fwd_bs, _shard_whole_batch_positions
    from fitq.budget.sens_fast import align_chunk_and_fwd_bs, choose_fisher_shard_block
    from fitq.convert.runtime.compat import restore_fp32_state, save_fp32_state, set_ieee_fp32

    # 1. Pure batch-partition invariance across 2/3/4/8 GPUs for 64 GiB MoE (fwd_bs=8, bwd_bs=4)
    dev_cuda = torch.device("cuda", 0)
    expected_fwd_batches = {tuple(range(b0, b0 + 8)) for b0 in range(0, 256, 8)}
    expected_bwd_batches = {tuple(range(b0, b0 + 4)) for b0 in range(0, 256, 4)}
    for sh_num in (2, 3, 4, 8):
        sb = choose_fisher_shard_block(
            B_all=256, hw_bwd_bs=4, huge_layer_vram=False, is_moe=True,
            sh_num=sh_num, offload_experts="auto", dev=dev_cuda,
            fwd_bs_fn=_choose_fisher_fwd_bs, vram_total_bytes=64 << 30,
        )
        assert sb == 8, f"sh_num={sh_num}: expected shard_block=8, got {sb}"
        seen_fwd, seen_bwd = set(), set()
        for sh_idx in range(sh_num):
            pos = _shard_whole_batch_positions(256, sh_idx, sh_num, sb)
            # Even if RAM budget proposes chunk_rows=12, alignment keeps chunk_rows a multiple of fwd_bs=8!
            cr, fb = align_chunk_and_fwd_bs(12, 4, 8, sb)
            assert cr == 8 and fb == 8
            for c0 in range(0, len(pos), cr):
                chunk = pos[c0 : c0 + cr]
                for i in range(0, len(chunk), fb):
                    seen_fwd.add(tuple(chunk[i : i + fb]))
                for i in range(0, len(chunk), 4):
                    seen_bwd.add(tuple(chunk[i : i + 4]))
        assert seen_fwd == expected_fwd_batches, f"sh_num={sh_num}: forward batches drifted!"
        assert seen_bwd == expected_bwd_batches, f"sh_num={sh_num}: backward batches drifted!"

    # 2. End-to-end 2-shard vs 3-shard with ragged valid_mask + FITQ_FISHER_FWD_BS=4 (bwd_bs=2) -> 0.0 diff!
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_sh23", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_sh23", n_rows=16, seq_len=12, vocab=64, seed=41)
    # Add ragged valid_mask lengths so partner-swaps in fwd_bs would change Si padding if sharding were misaligned
    vm = torch.ones((16, 12), dtype=torch.bool)
    for r_i, ln in enumerate([6, 12, 8, 10, 7, 11, 9, 12, 6, 9, 12, 8, 10, 7, 12, 8]):
        vm[r_i, ln:] = False
    torch.save(vm, text_dir / "valid_mask.pt")

    monkeypatch.setenv("FITQ_FISHER_FWD_BS", "4")
    monkeypatch.setenv("FITQ_FISHER_BWD_BS", "2")

    # Check IEEE FP32 enforcement & restoration on exit, plus record exact (fwd, bwd) batch shapes & token IDs
    orig_fp32 = save_fp32_state()
    seen_inside: list[dict[str, str]] = []
    orig_set_ieee = set_ieee_fp32

    def _spy_ieee(set_: bool = True):
        res = orig_set_ieee(set_=set_)
        if set_:
            seen_inside.append(dict(res))
        return res

    monkeypatch.setattr("fitq.budget.fisher_sens.set_ieee_fp32", _spy_ieee)

    from fitq.convert import runner as _runner_mod
    orig_run_app = _runner_mod.run_app
    batch_log: dict[int, dict[str, set[tuple]]] = {2: {"fwd": set(), "bwd": set()}, 3: {"fwd": set(), "bwd": set()}}
    cur_sh_num = [2]

    def _spy_run_app(arch, lmod, l_i, xb, mb_ids, app_idx, is_looped):
        key = "bwd" if torch.is_grad_enabled() else "fwd"
        sig = (int(l_i), tuple(int(x) for x in mb_ids[:, 0].tolist()), int(mb_ids.shape[1]))
        batch_log[cur_sh_num[0]][key].add(sig)
        return orig_run_app(arch, lmod, l_i, xb, mb_ids, app_idx, is_looped)

    monkeypatch.setattr(_runner_mod, "run_app", _spy_run_app)

    merged_by_n: dict[int, tuple[dict, Path]] = {}
    for sh_num in (2, 3):
        cur_sh_num[0] = sh_num
        sh_jsons, sh_houts = [], []
        for s in range(sh_num):
            s_out = tmp_path / f"sh{sh_num}_s{s}"
            h_out = tmp_path / f"sh{sh_num}_h{s}"
            run_fisher_sensitivity(
                model_dir, text_dir, s_out,
                device="cpu", max_rows=16, max_tokens=12, n_probes=2, seed=9,
                shard=f"{s}/{sh_num}", emit_hout=h_out, hout_sums="ieee",
            )
            sh_jsons.append(s_out / f"shard_{s}_of_{sh_num}.json")
            sh_houts.append(h_out)
        m_sens = tmp_path / f"merged_sens_{sh_num}"
        m_hout = tmp_path / f"merged_hout_{sh_num}"
        merge_fisher_shards(sh_jsons, m_sens)
        sens_doc = json.loads((m_sens / "sensitivity.json").read_text(encoding="utf-8"))
        merge_fisher_hout_shards(sh_houts, m_hout)
        merged_by_n[sh_num] = (sens_doc, m_hout)

    assert len(seen_inside) == 5  # 2 shards + 3 shards all invoked set_ieee_fp32(set_=True)
    assert all(all(v == "ieee" for v in d.values()) for d in seen_inside)
    assert save_fp32_state() == orig_fp32
    restore_fp32_state(orig_fp32)

    # Exact forward AND backward micro-batch identity (same sibling rows + identical Si padding!)
    assert batch_log[2]["fwd"] == batch_log[3]["fwd"] and len(batch_log[2]["fwd"]) == 8  # 2 layers x 4 batches of 4
    assert batch_log[2]["bwd"] == batch_log[3]["bwd"] and len(batch_log[2]["bwd"]) == 16  # 2 layers x 8 batches of 2

    s2, h2_dir = merged_by_n[2]
    s3, h3_dir = merged_by_n[3]
    for uid, v2 in s2["units"].items():
        v3 = s3["units"][uid]
        if ".experts." not in uid:
            assert v2 == v3, f"dense unit {uid} drifted between 2-shard and 3-shard!"
        else:
            for w in v2:
                a, b = float(v2[w]), float(v3[w])
                assert abs(a - b) <= 1e-9 + 1e-6 * abs(a), f"expert unit {uid}[{w}] drifted: {a} vs {b}"
    hs2, hs3 = HoutSource(h2_dir, legacy=False), HoutSource(h3_dir, legacy=False)
    for l in range(2):
        d2, d3 = hs2.layer(l)["dense"], hs3.layer(l)["dense"]
        assert set(d2.keys()) == set(d3.keys())
        for k in d2:
            rel_diff = float((d2[k].float() - d3[k].float()).abs().max().item()) / max(
                float(d2[k].float().abs().max().item()), 1e-12
            )
            assert rel_diff < 1e-6, f"L{l}.{k}: 2-shard vs 3-shard H_out rel_diff={rel_diff}"


def test_catastrophe_spike_guard_preserves_normal_and_clamps_500x_spike(tmp_path: Path, monkeypatch, capsys):
    """Normal 1x-10x microbatches are 0-bit untouched; planted 500x rank-1 spike hijacks cap=0 but cap=25 keeps cos > 0.98."""
    from fitq.budget.fisher_hout import FisherHoutAccumulator, resolve_hout_spike_cap

    class _DummyArch:
        n_layers = 1
        no_grad_linears = ()
        st = None
        def identity(self):
            return {"model_type": "dummy", "layers": 1}

    class _SingleLinear(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    D = 16
    torch.manual_seed(123)
    mod = _SingleLinear(D)
    cal = tmp_path / "cal_sp"
    cal.mkdir()
    ids = torch.zeros((4, 4), dtype=torch.int64)

    # Generate 180 clean microbatches spanning 1x..10x energy along a structured low-rank subspace (dim 0..3),
    # plus 2 zero-energy (masked) microbatches to prove zeros never poison running_med.
    gen = torch.Generator().manual_seed(77)
    clean_grads: list[torch.Tensor] = []
    mults = [1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 8.0, 10.0, 1.0, 3.0, 5.0, 10.0]
    for i in range(180):
        g = torch.zeros((4, 4, D), dtype=torch.float32)
        g[..., :4] = torch.randn((4, 4, 4), generator=gen)
        # Normalize exact per-token energy to mults[i % len(mults)]
        cur_e = float(g.pow(2).sum().item()) / 16.0
        g = g * math.sqrt(mults[i % len(mults)] / cur_e)
        clean_grads.append(g)
    # Insert 2 zero-energy (kl_mask=False) microbatches mid-stream
    clean_grads.insert(10, torch.zeros((4, 4, D), dtype=torch.float32))
    clean_grads.insert(20, torch.zeros((4, 4, D), dtype=torch.float32))

    # Planted 500x rank-1 orthogonal catastrophe spike (along dim 15, completely orthogonal to clean subspace 0..3!)
    u_spike = torch.zeros((D,), dtype=torch.float32)
    u_spike[-1] = 1.0
    g_spike = u_spike.view(1, 1, D).expand(4, 4, D).clone()
    # Set exact per-token energy to 500.0 * median(~2.5) = 1250.0 -> ~500x median!
    g_spike = g_spike * math.sqrt(1250.0)

    def _run_acc(out_d: Path, grads: list[torch.Tensor], cap: float | None) -> tuple[torch.Tensor, dict]:
        acc = FisherHoutAccumulator(
            out_d, arch=_DummyArch(), ids_all=ids, text_dir=cal,
            n_probes=1, seed=0, sh_idx=0, sh_num=1, my_pos=[0, 1, 2, 3], sums="ieee",
            spike_cap=cap,
        )
        acc.begin_chunk(0, 4, 4, [(0, 0)])
        acc.begin_layer(0, mod)
        for g_out in grads:
            x = torch.randn(4, 4, D, requires_grad=True)
            hs = acc.attach_microbatch_hooks([0], None, has_pad=False, layer_input=x)
            try:
                y = mod(x)
                torch.autograd.grad(y, (x,), grad_outputs=g_out)
            finally:
                for h in hs:
                    h.remove()
        acc.end_layer(0)
        acc.commit_chunk_after_ckpt()
        mp = acc.finalize()
        man = json.loads(mp.read_text(encoding="utf-8"))
        H = HoutSource(out_d, legacy=False).layer(0)["dense"]["proj"].double()
        return H, man

    # 1. Normal 1x..10x stream: cap=25.0 MUST be 0-bit identical to cap=0.0 (disabled), 0 clamped!
    H_clean_off, man_off = _run_acc(tmp_path / "h_clean_off", clean_grads, cap=0.0)
    H_clean_on, man_on = _run_acc(tmp_path / "h_clean_on", clean_grads, cap=25.0)
    assert torch.equal(H_clean_off, H_clean_on), "normal 1x..10x microbatches must be 0-bit untouched by cap=25!"
    assert man_on["spike_guard"]["clamped_microbatches"] == 0

    # 2. Planted-fault control (cap=0 via env var): 500x rank-1 spike MUST hijack H_out (cos < 0.35)!
    spiked_grads = [*clean_grads, g_spike]
    monkeypatch.setenv("FITQ_FUSED_HOUT_SPIKE_CAP", "0")
    assert resolve_hout_spike_cap() == 0.0
    H_uncapped, _ = _run_acc(tmp_path / "h_spiked_off", spiked_grads, cap=None)
    cos_uncapped = float((H_clean_off * H_uncapped).sum() / (H_clean_off.norm() * H_uncapped.norm()))
    assert cos_uncapped < 0.35, f"planted 500x spike control should hijack uncapped H_out, got cos={cos_uncapped:.4f}"

    # 3. Guarded (default cap=25): clamps the single 500x spike, logs warning, preserves cos > 0.98!
    monkeypatch.delenv("FITQ_FUSED_HOUT_SPIKE_CAP", raising=False)
    capsys.readouterr()
    H_guarded, man_guarded = _run_acc(tmp_path / "h_spiked_on", spiked_grads, cap=None)
    out_txt = capsys.readouterr().out
    assert "WARNING: L00 clamped 1/" in out_txt
    assert man_guarded["spike_guard"]["clamped_microbatches"] == 1
    assert man_guarded["spike_guard"]["max_ratio"] > 400.0
    cos_guarded = float((H_clean_off * H_guarded).sum() / (H_clean_off.norm() * H_guarded.norm()))
    assert cos_guarded > 0.98, f"cap=25 spike guard should preserve cos > 0.98, got {cos_guarded:.4f}"

    # 4. Invalid env value refuses loudly
    monkeypatch.setenv("FITQ_FUSED_HOUT_SPIKE_CAP", "-5")
    with pytest.raises(FisherSensitivityError, match="finite and >= 0"):
        resolve_hout_spike_cap()
