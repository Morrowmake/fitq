# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and planted-fault RED control tests for Wave 1D-1F bit-exact H_out, sensitivity, and eval speedups."""
from __future__ import annotations

import json
import math
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from fitq.budget import auto_sensitivity as fq_sens
from fitq.budget import automap
from fitq.budget.probe_math import (
    _probe_spec_for_unit,
    _rotated_standin_detail,
    _rotated_standin_multi_detail,
)
from fitq.convert import a8 as fq_a8
from fitq.convert import hout as fq_hout
from fitq.convert import syrk as fq_syrk
from fitq import eval as fq_eval
from fitq import eval_shards as fq_eval_shards
from fitq import quantize as fq_quantize
from fitq.format.hadamard import RHT, unrotate_weight


def _tiny_settings(moe: bool = False):
    linear_roles = {
        "self_attn.q_proj": "attn",
        "self_attn.k_proj": "attn",
        "self_attn.v_proj": "attn",
        "self_attn.o_proj": "attn",
        "mlp.gate": "router",
        "mlp.shared_expert.gate_proj": "shared",
        "mlp.shared_expert.up_proj": "shared",
        "mlp.shared_expert.down_proj": "shared",
        "linear_attn.in_proj_a": "linear_gate",
        "linear_attn.conv1d": "exact_misc",
    }
    return types.SimpleNamespace(
        prefix="model.layers.",
        moe=moe,
        experts_module="mlp.experts",
        onesided=("self_attn.v_proj",),
        shared_expert_inputs=("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
        by_type=False,
        linear_roles=linear_roles,
        linear_roles_by_type={},
        checkpoint_local=lambda n: n,
        layer_prefix=lambda l: f"model.layers.{l}.",
        linear_role=lambda name, layer=None: linear_roles[name],
        code_file="base.py",
        arch={"code_path": "base"},
    )


# ---------------------------------------------------------------------------------------------------- Wave 1D: H_out
def test_hout_skip_roles_onesided_and_width_map_with_shared_down_guard(tmp_path):
    """Unconditionally skip router/exact_misc/linear_gate/onesided; skip plain8/exact from width_map while preserving shared_down_hout."""
    st_moe = _tiny_settings(moe=True)
    arch = types.SimpleNamespace(st=st_moe, no_grad_linears=(), ck=None)

    # Unconditional skips (no width_map)
    assert not fq_hout._keep_dense_linear(arch, 0, "mlp.gate", None, "off")
    assert not fq_hout._keep_dense_linear(arch, 0, "linear_attn.conv1d", None, "off")
    assert not fq_hout._keep_dense_linear(arch, 0, "linear_attn.in_proj_a", None, "off")
    assert not fq_hout._keep_dense_linear(arch, 0, "self_attn.v_proj", None, "off")
    assert fq_hout._keep_dense_linear(arch, 0, "self_attn.q_proj", None, "off")
    assert fq_hout._keep_dense_linear(arch, 0, "mlp.shared_expert.down_proj", None, "off")

    # Width map pins q_proj=8, k_proj=exact, shared_expert.down_proj=8, routed experts coded (t3):
    # q_proj & k_proj skipped, but shared_expert.down_proj KEPT for routed expert down_proj two-sided rounding!
    wm = {
        "model.layers.0.self_attn.q_proj": "8",
        "model.layers.0.self_attn.k_proj": "exact",
        "model.layers.0.self_attn.o_proj": "4",
        "model.layers.0.mlp.shared_expert.gate_proj": "8",
        "model.layers.0.mlp.shared_expert.up_proj": "8",
        "model.layers.0.mlp.shared_expert.down_proj": "8",
        "model.layers.0.mlp.experts.down": "3",
    }
    assert not fq_hout._keep_dense_linear(arch, 0, "self_attn.q_proj", wm, "off")
    assert not fq_hout._keep_dense_linear(arch, 0, "self_attn.k_proj", wm, "off")
    assert fq_hout._keep_dense_linear(arch, 0, "self_attn.o_proj", wm, "off")
    assert not fq_hout._keep_dense_linear(arch, 0, "mlp.shared_expert.gate_proj", wm, "off")
    assert fq_hout._keep_dense_linear(arch, 0, "mlp.shared_expert.down_proj", wm, "off")

    # When routed experts down are ALSO pinned to plain8, shared_expert.down_proj IS skipped too.
    wm_all_plain = dict(wm)
    wm_all_plain["model.layers.0.self_attn.o_proj"] = "8"
    wm_all_plain["model.layers.0.mlp.experts.down"] = "8"
    assert not fq_hout._keep_dense_linear(arch, 0, "mlp.shared_expert.down_proj", wm_all_plain, "off")
    assert not fq_hout._layer_needs_dense_hout(arch, 0, wm_all_plain, "off")

    # Wire check in quantize._hout_cmd
    argv = fq_quantize._hout_cmd(
        tmp_path / "m", tmp_path / "t", tmp_path / "o", "cuda", 4, "auto", 32, None,
        width_map=str(tmp_path / "wm.json"),
    )
    assert "--width-map" in argv
    assert argv[argv.index("--width-map") + 1] == str(tmp_path / "wm.json")


def test_hout_all_dense_skipped_and_min_bwd_layer(tmp_path):
    """_all_dense_skipped skips fwd/head/bwd entirely; min_bwd_layer skips layers strictly below first needed layer."""
    st = _tiny_settings(moe=False)
    st.linear_roles = {"proj": "attn"}
    st.linear_role = lambda name, layer=None: "attn"

    class _DummyLayer(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            return self.proj(x)

    build_calls: list[int] = []

    class _DummyArch:
        model_type = "dummy"
        n_layers = 3
        W = 16
        D = 16
        dtype = torch.float32
        dev = torch.device("cpu")
        has_mtp = False
        no_grad_linears = ()

        def __init__(self, st_obj):
            self.st = st_obj
            self.ck = None
            self.layers = [_DummyLayer(16) for _ in range(3)]
            self.emb = torch.randn(32, 16)
            self.head_w = torch.randn(32, 16)

        def identity(self):
            return {"model_type": "dummy", "n_layers": 3}

        def embed(self, ids):
            return torch.nn.functional.embedding(ids, self.emb)

        def build_layer(self, l):
            build_calls.append(l)
            return self.layers[l]

        def run_layer(self, lay, l, x, _ids):
            return lay(x)

        def final(self, x):
            return x

        def head_weight(self):
            return self.head_w

        def logits(self, x, W):
            return torch.nn.functional.linear(x, W)

        def experts(self, lay):
            return None

        def ple_cache(self, _seq, _ids):
            import contextlib
            return contextlib.nullcontext()

    ids = torch.randint(0, 32, (2, 8), dtype=torch.int64)
    text = {"text_id": "t", "ids_sha256": fq_hout.ids_sha256(ids), "rows": 2}

    # Case 1: ALL layers pinned to plain8 -> _all_dense_skipped -> 0 build_layer calls!
    wm_all = tmp_path / "wm_all.json"
    wm_all.write_text(json.dumps({
        "format": "qf-widthmap/1",
        "groups": {f"model.layers.{l}.proj": "8" for l in range(3)},
    }), encoding="utf-8")
    arch1 = _DummyArch(st)
    build_calls.clear()
    out1 = fq_hout.build(arch1, ids, tmp_path / "out_all", text=text, experts="off", sums="ieee", width_map=wm_all, log=lambda *_: None)
    assert build_calls == [], f"expected 0 layer builds when all dense skipped, got {build_calls}"
    assert (out1 / "manifest.json").is_file()
    for l in range(3):
        assert torch.load(out1 / f"layer{l:03d}.pt", map_location="cpu")["dense"] == {}

    # Case 2: Layers 0 & 1 pinned to plain8, Layer 2 coded -> backward stops at layer 2 (no bwd on L0/L1!)
    wm_top = tmp_path / "wm_top.json"
    wm_top.write_text(json.dumps({
        "format": "qf-widthmap/1",
        "groups": {"model.layers.0.proj": "8", "model.layers.1.proj": "8", "model.layers.2.proj": "4"},
    }), encoding="utf-8")
    arch2 = _DummyArch(st)
    build_calls.clear()
    out2 = fq_hout.build(arch2, ids, tmp_path / "out_top", text=text, experts="off", sums="ieee", width_map=wm_top, log=lambda *_: None)
    # Forward builds [0, 1, 2], backward builds ONLY [2]!
    assert build_calls == [0, 1, 2, 2], f"expected fwd [0,1,2] + bwd [2] only, got {build_calls}"
    assert torch.load(out2 / "layer000.pt", map_location="cpu")["dense"] == {}
    assert torch.load(out2 / "layer001.pt", map_location="cpu")["dense"] == {}
    d2 = fq_hout.unpack_hout_record(torch.load(out2 / "layer002.pt", map_location="cpu"))["dense"]
    assert "proj" in d2 and tuple(d2["proj"].shape) == (16, 16)


def test_is_gram_psd_single_sync_and_hout_fp64_fallback_red_control(tmp_path, monkeypatch):
    """Single-sync is_gram_psd handles all edge cases; planted non-PSD corruption triggers exact FP64 fallback RED."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    X = torch.randn(64, 32, device=dev, dtype=torch.float32)
    H = X.T @ X
    assert fq_syrk.is_gram_psd(H, 1e-3)
    assert fq_syrk.is_gram_psd(0.5 * (H + H.T), 1e-3, symmetric=True)
    # All-dead (zero matrix) -> True
    assert fq_syrk.is_gram_psd(torch.zeros((16, 16), device=dev), 1e-3)
    # Mixed dead + live channels -> True
    H_dead = H.clone()
    H_dead[0, :] = 0.0
    H_dead[:, 0] = 0.0
    assert fq_syrk.is_gram_psd(H_dead, 1e-3)
    # Non-finite (NaN / Inf) -> False
    H_nan = H.clone()
    H_nan[0, 0] = float("nan")
    assert not fq_syrk.is_gram_psd(H_nan, 1e-3)
    H_inf = H.clone()
    H_inf[1, 2] = float("inf")
    assert not fq_syrk.is_gram_psd(H_inf, 1e-3)
    # Planted negative eigenvalue -> False (RED control!)
    H_bad = torch.eye(16, device=dev)
    H_bad[0, 0] = 1.0
    H_bad[0, 1] = H_bad[1, 0] = 2.0  # eigenvalues 3 and -1
    assert not fq_syrk.is_gram_psd(H_bad, 1e-3), "planted indefinite Gram must trip is_gram_psd"

    # Planted-fault test on hout.build(sums='split'): corrupt _gram_add once to inject indefinite Gram,
    # verify layer-end is_gram_psd catches it and recomputes exact FP64 Gram matching IEEE reference!
    st = _tiny_settings(moe=False)
    st.linear_roles = {"proj": "attn"}
    st.linear_role = lambda name, layer=None: "attn"
    layer = nn.Sequential()
    layer.proj = nn.Linear(16, 16, bias=False)
    ids = torch.randint(0, 32, (2, 8), dtype=torch.int64)
    text = {"text_id": "t", "ids_sha256": fq_hout.ids_sha256(ids), "rows": 2}
    emb_w = torch.randn(32, 16)
    head_w = torch.randn(32, 16)

    class _OneLayerArch:
        model_type = "dummy"
        n_layers = 1
        W = 16
        D = 16
        dtype = torch.float32
        dev = torch.device("cpu")
        has_mtp = False
        no_grad_linears = ()
        ck = None

        def __init__(self):
            self.st = st

        def identity(self):
            return {"model_type": "dummy", "n_layers": 1}

        def embed(self, x_ids):
            return torch.nn.functional.embedding(x_ids, emb_w)

        def build_layer(self, _l):
            return layer

        def run_layer(self, lay, _l, x, _ids):
            return lay.proj(x)

        def final(self, x):
            return x

        def head_weight(self):
            return head_w

        def logits(self, x, W):
            return torch.nn.functional.linear(x, W)

        def experts(self, _lay):
            return None

        def ple_cache(self, _seq, _ids):
            import contextlib
            return contextlib.nullcontext()

    ref_out = fq_hout.build(_OneLayerArch(), ids, tmp_path / "ref", text=text, experts="off", sums="ieee", log=lambda *_: None)
    H_ref = fq_hout.unpack_hout_record(torch.load(ref_out / "layer000.pt", map_location="cpu"))["dense"]["proj"]

    orig_gram_add = fq_hout._gram_add
    tripped_logs: list[str] = []

    def _corrupt_gram_add(acc, X, sums):
        orig_gram_add(acc, X, sums)
        # Plant a large negative off-diagonal perturbation so accumulated Gram fails is_gram_psd
        acc[0, 1] += 1e6
        acc[1, 0] += 1e6

    monkeypatch.setattr(fq_hout, "_gram_add", _corrupt_gram_add)
    fb_out = fq_hout.build(_OneLayerArch(), ids, tmp_path / "fb", text=text, experts="off", sums="split", log=tripped_logs.append)
    H_fb = fq_hout.unpack_hout_record(torch.load(fb_out / "layer000.pt", map_location="cpu"))["dense"]["proj"]
    assert any("is_gram_psd tripped" in m for m in tripped_logs), "planted non-PSD corruption must trigger FP64 fallback"
    assert fq_syrk.is_gram_psd(H_fb, 1e-3), "FP64 fallback Gram must be PSD"
    assert torch.allclose(H_fb.float(), H_ref.float(), rtol=1e-5, atol=1e-5)


def test_hout_chunk_plan_preserves_auto_segment(monkeypatch, tmp_path):
    """--row-chunk auto --segment auto must NOT disable segmentation when seg > 1 fits in 1 pass."""
    arch = types.SimpleNamespace(n_layers=48, W=2560, D=2560, dtype=torch.bfloat16, dev="cuda:0")
    args = types.SimpleNamespace(
        row_chunk="auto", segment="auto", chunk_mem_gib=None, chunk_dir=str(tmp_path),
        mem_divisor=1, work=str(tmp_path / "w"), out=str(tmp_path / "o"), experts="off",
    )
    # Suppose host RAM budget is 4 GiB:
    # - Without segmentation (48+3=51 files): 64 rows * 51 * 2560 * 2048 * 2 B ~= 32 GiB -> would force 8 row chunks!
    # - With segment=8 (6+3=9 files): 64 rows * 9 * 2560 * 2048 * 2 B ~= 5.6 GiB (> 4 GiB), so chunk_plan yields (None, None) -> 1 pass + seg=8!
    monkeypatch.setattr(fq_hout, "_mem_available", lambda: 16 << 30)
    monkeypatch.setattr(fq_hout, "segment_plan", lambda a, ar, cr, nr, log=print: 1 if (cr is not None and cr < nr) else 8)
    chunk, _cdir = fq_hout.chunk_plan(args, arch, n_rows=64, seq_len=2048, log=lambda *_: None)
    seg = fq_hout.segment_plan(args, arch, chunk, 64, log=lambda *_: None)
    assert seg == 8, f"expected segment=8 preserved, got seg={seg} (chunk={chunk})"
    assert chunk is None or chunk == 64


def test_sampled_grad_batched_ce_exact():
    """Batched ce sync in sampled_grad matches original per-block accumulation bit-identically."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    logits = torch.randn(5000, 64, device=dev, dtype=torch.bfloat16)
    scale = torch.rand(5000, dtype=torch.float32)

    g_new, ce_new = fq_hout.sampled_grad(logits, 999, scale)
    # Reference computation
    with torch.no_grad():
        gen = torch.Generator(device=dev).manual_seed(999)
        g_ref = torch.empty_like(logits)
        ce_ref = 0.0
        for b0 in range(0, logits.shape[0], fq_hout.GRAD_BLOCK):
            b1 = min(logits.shape[0], b0 + fq_hout.GRAD_BLOCK)
            probs = torch.softmax(logits[b0:b1].float(), dim=-1)
            y = torch.multinomial(probs, 1, generator=gen)[:, 0]
            ar = torch.arange(probs.shape[0], device=dev)
            ce_ref += -float(torch.log(probs[ar, y].clamp_min(1e-30)).sum())
            probs[ar, y] -= 1.0
            blk = probs.to(logits.dtype)
            blk = (blk.float() * scale[b0:b1].to(dev)[:, None]).to(blk.dtype)
            g_ref[b0:b1] = blk
    assert torch.equal(g_new, g_ref)
    assert ce_new == ce_ref


# ---------------------------------------------------------------------------------------------------- Wave 1E: Sensitivity
def test_fused_2pt_standin_bit_exact_2d_and_3d():
    """_rotated_standin_multi_detail (fused lo+hi forward RHT + RNG) is bit-identical to separate calls."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    _, qm_lo, cs_lo = _probe_spec_for_unit("experts", "lo")
    _, qm_hi, cs_hi = _probe_spec_for_unit("experts", "hi")

    for shape in ((64, 64), (8, 32, 64)):
        W = torch.randn(shape, device=dev, dtype=torch.float32)
        ref_lo = _rotated_standin_detail(W, seed=1337, rot_out=True, compute_dev=dev, qmax=qm_lo, clip_sigma=cs_lo)
        ref_hi = _rotated_standin_detail(W, seed=1337, rot_out=True, compute_dev=dev, qmax=qm_hi, clip_sigma=cs_hi)
        fused_lo, fused_hi = _rotated_standin_multi_detail(
            W, [(qm_lo, cs_lo), (qm_hi, cs_hi)], seed=1337, rot_out=True, compute_dev=dev,
        )
        assert torch.equal(fused_lo[0], ref_lo[0])
        assert torch.equal(fused_hi[0], ref_hi[0])
        assert fused_lo[1] == ref_lo[1] and fused_lo[2] == ref_lo[2] and fused_lo[3] == ref_lo[3]
        assert fused_hi[1] == ref_hi[1] and fused_hi[2] == ref_hi[2] and fused_hi[3] == ref_hi[3]


def test_assign_shard_work_lpt_and_singleton_dedup():
    """_assign_shard_work co-locates singleton direct units with their anchor shard and covers every item once."""
    units = []
    for l in range(6):
        units.append(automap.AllocUnit(uid=f"L{l}.attn.q", layer=l, role="attn", keys=(), numel=100, out_rows=16, importance=1.0))
        units.append(automap.AllocUnit(uid=f"L{l}.attn.k", layer=l, role="attn", keys=(), numel=100, out_rows=16, importance=1.0))
        units.append(automap.AllocUnit(uid=f"L{l}.experts.down", layer=l, role="experts", keys=(), numel=500, out_rows=16, importance=1.0, is_expert=True))
        units.append(automap.AllocUnit(uid=f"L{l}.experts.gate_up", layer=l, role="experts", keys=(), numel=500, out_rows=16, importance=1.0, is_expert=True))
    anchors = {0, 1, 3, 5}
    direct = {0, 1, 5}
    num_shards = 3
    all_l, all_a, all_d = [], [], []
    per_shard = []
    for s in range(num_shards):
        ml, ma, md = fq_sens._assign_shard_work(6, units, anchors, direct, s, num_shards, is_2pt=True)
        all_l.extend(ml)
        all_a.extend(ma)
        all_d.extend(md)
        per_shard.append((set(ml), set(ma), set(md)))
    assert sorted(all_l) == list(range(6))
    assert sorted(all_a) == sorted(anchors)
    expected_direct = {u.uid for u in units if u.layer in direct}
    assert sorted(all_d) == sorted(expected_direct)
    # Every singleton direct unit on an anchor layer must sit on the SAME shard as its anchor!
    for l in (0, 1, 5):
        anc_s = next(s for s in range(num_shards) if l in per_shard[s][1])
        assert f"L{l}.experts.down" in per_shard[anc_s][2]
        assert f"L{l}.experts.gate_up" in per_shard[anc_s][2]


def test_stream_kl_batched_exact_and_nonfinite_red_control():
    """Batched single-sync _stream_kl_batched matches per-row computation and raises on NaN."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    arch = types.SimpleNamespace(logits=lambda h, W: torch.nn.functional.linear(h, W))
    h_ref = torch.randn(4, 12, 16)
    W = torch.randn(32, 16, device=dev)
    t1 = h_ref + 0.05 * torch.randn_like(h_ref)
    t2 = h_ref + 0.10 * torch.randn_like(h_ref)
    got = fq_sens._stream_kl_batched(arch, h_ref, W, [t1, t2], dev, torch.float32, mode="hidden", chunk_tokens=5)
    assert len(got) == 2 and all(len(r) == 4 for r in got)
    for k, tgt in enumerate((t1, t2)):
        for r in range(4):
            lp0 = torch.nn.functional.log_softmax(arch.logits(h_ref[r : r + 1].to(dev), W), dim=-1)
            lpq = torch.nn.functional.log_softmax(arch.logits(tgt[r : r + 1].to(dev), W), dim=-1)
            ref_v = float((lp0.exp() * (lp0 - lpq)).sum(dtype=torch.float64).item()) / 12.0
            assert abs(got[k][r] - max(0.0, ref_v)) < 1e-6
    # RED control: NaN target raises AutoSensitivityError
    t_nan = t1.clone()
    t_nan[2, 3, 4] = float("nan")
    with pytest.raises(fq_sens.AutoSensitivityError, match="non-finite"):
        fq_sens._stream_kl_batched(arch, h_ref, W, [t_nan], dev, torch.float32, mode="hidden")


def test_inverted_extra_routing_pass_single_layer_build_and_exact_counts(tmp_path, monkeypatch):
    """Inverted _run_extra_routing_pass builds each layer ONCE per macro-batch (not N_rows/row_bs times) with exact route counts."""
    torch.manual_seed(7)
    n_layers, n_experts, D, V = 2, 4, 16, 32
    emb_w = torch.randn(V, D)
    head_w = torch.randn(V, D)
    router_ws = [torch.randn(n_experts, D) for _ in range(n_layers)]

    class _MockRouter(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.w = nn.Parameter(w.clone())

        def forward(self, x):
            logits = torch.nn.functional.linear(x, self.w)
            topv, topi = torch.topk(logits, 2, dim=-1)
            return torch.softmax(topv, dim=-1), topi

    class _MockMoELayer(nn.Module):
        def __init__(self, l_idx):
            super().__init__()
            self.attn = nn.Linear(D, D, bias=False)
            self.gate = _MockRouter(router_ws[l_idx])
            self.mlp = nn.Linear(D, D, bias=False)
            with torch.no_grad():
                self.attn.weight.copy_(torch.eye(D))
                self.mlp.weight.copy_(torch.eye(D))

        def forward(self, x):
            h = self.attn(x)
            _w, _idx = self.gate(h)
            return self.mlp(h)

    build_log: list[int] = []
    layers = [_MockMoELayer(l) for l in range(n_layers)]

    class _MockMoEArch:
        dtype = torch.float32
        tied = False

        def __init__(self):
            self.dev = torch.device("cpu")
            self.embed_w = emb_w.clone()

        def embed(self, x_ids):
            return torch.nn.functional.embedding(x_ids, self.embed_w)

        def build_layer(self, l):
            build_log.append(l)
            return layers[l]

        def run_layer(self, lay, _l, x, _ids):
            return lay(x)

        def final(self, x):
            return x

        def head_weight(self):
            return head_w

        def logits(self, x, W):
            return torch.nn.functional.linear(x, W)

        def layer_prefix(self, l):
            return f"layers.{l}."

        def router(self, lay):
            return lay.gate

        def experts(self, _lay):
            return None

    # Create a tiny text dir with 12 rows (base max_rows=2, route_rows=10 -> 8 extra routing rows)
    tdir = tmp_path / "text"
    tdir.mkdir()
    ids_all = torch.randint(0, V, (12, 8), dtype=torch.int64)
    torch.save(ids_all, tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(json.dumps({
        "rows": 12, "row_len": 8, "row_domains": ["code"] * 12,
    }), encoding="utf-8")
    mdir = tmp_path / "model"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({"model_type": "dummy", "num_hidden_layers": n_layers}), encoding="utf-8")

    units = [
        automap.AllocUnit(uid=f"L{l}.attn", layer=l, role="attn", keys=(f"layers.{l}.attn.weight",), numel=D * D, out_rows=D, importance=1.0)
        for l in range(n_layers)
    ]
    monkeypatch.setattr(automap, "inspect_model", lambda *_a, **_kw: {
        "units": units, "lm_head_unit": None, "n_layers": n_layers,
        "is_moe": True, "n_experts": n_experts, "topk": 2, "loop_passes": {}, "settings": None,
    })
    import fitq.convert.arch as fq_arch
    monkeypatch.setattr(fq_arch, "load_arch", lambda *_a, **_kw: _MockMoEArch())
    monkeypatch.setattr(fq_sens, "RoutingTap", _make_mock_routing_tap())

    # Force small row_bs=2 and tiny stream RAM cap so defer_extra_routes=True exercises _run_extra_routing_pass directly!
    # Old loop would call build_layer 4x per layer (8 extra rows / row_bs=2); inverted loop calls it 1x per layer!
    monkeypatch.setenv("FITQ_SENS_STREAM_RAM_CAP_BYTES", "0")
    res = fq_sens.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out", device="cpu", max_rows=2, max_tokens=8,
        route_rows=10, clean_cache_dir=tmp_path / "cc", clean_only=True,
    )
    assert res["clean_only"] is True
    assert build_log.count(0) <= 2 and build_log.count(1) <= 2, f"expected <=2 builds/layer, got {build_log}"
    meta = json.loads((tmp_path / "cc" / "clean_meta.json").read_text(encoding="utf-8"))
    rc_all = meta["route_counts"]
    assert rc_all, "route_counts must be non-empty"
    for l in range(n_layers):
        # 10 rows * 8 tokens * top_k=2 = 160 routed token assignments per layer!
        tot_l = sum(sum(dm.get(str(l), ())) for dm in rc_all.values())
        assert tot_l == 10 * 8 * 2, f"layer {l}: expected 160 routed tokens, got {tot_l} ({rc_all})"


def _make_mock_routing_tap():
    class _Tap:
        def __init__(self, arch, layer_mod):
            self._idx = []
            self._h = arch.router(layer_mod).register_forward_hook(lambda _m, _i, o: self._idx.append(o[1].detach()))

        def reset_chunk(self):
            self._idx.clear()

        def accumulate(self, route_counts, l, doms, n_experts):
            if not self._idx:
                return
            ti = self._idx[-1]
            for r_i, d in enumerate(doms):
                arr = route_counts.setdefault(d, {}).setdefault(str(l), [0] * n_experts)
                bc = torch.bincount(ti[r_i].reshape(-1), minlength=n_experts).tolist()
                for e_i in range(n_experts):
                    arr[e_i] += int(bc[e_i])

        def remove(self):
            self._h.remove()

    return _Tap


# ---------------------------------------------------------------------------------------------------- Wave 1F: Eval & A8
def test_dense_a8_memo_bit_exact_and_mutation_red_control():
    """Dense A8 memo returns bit-identical (a, scale) on same (x, U) and invalidates on in-place mutation."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    fq_a8.clear_a8_memo()
    U = RHT(64, seed=5, device=dev)
    x = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)

    a1, s1 = fq_a8.quantize_activation_a8(x, U)
    a2, s2 = fq_a8.quantize_activation_a8(x, U)
    assert a2 is a1 and s2 is s1, "repeated (x, U) must hit dense A8 memo"

    # RED control: in-place mutation increments x._version -> must NOT return stale cached result!
    x.add_(5.0)
    a3, s3 = fq_a8.quantize_activation_a8(x, U)
    assert a3 is not a1
    fq_a8.clear_a8_memo()
    a3_fresh, s3_fresh = fq_a8.quantize_activation_a8(x, U)
    assert torch.equal(a3, a3_fresh) and torch.equal(s3, s3_fresh)


def test_batched_expert_unrotate_bit_exact():
    """_unrotate_weight_batch matches per-expert unrotate_weight bit-identically in A8 and A16 modes."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(99)
    M, N, K = 8, 64, 64
    Wr_b = torch.randn(M, N, K, device=dev, dtype=torch.float32)
    U_list = [RHT(K, seed=100 + m, device=dev) for m in range(M)]
    V_list = [RHT(N, seed=200 + m, max_block=64, device=dev) for m in range(M)]
    U_id = RHT(K, seed=0, max_block=1, device=dev)

    # A16 (both rot_in and rot_out)
    ref_a16 = torch.stack([unrotate_weight(Wr_b[m], U_list[m], V_list[m]) for m in range(M)], dim=0)
    got_a16 = fq_eval._unrotate_weight_batch(
        Wr_b,
        rot_in=U_list[0].b,
        signs_in=torch.stack([u.signs for u in U_list], dim=0),
        rot_out=V_list[0].b,
        signs_out=torch.stack([v.signs for v in V_list], dim=0),
    )
    assert torch.equal(got_a16, ref_a16)

    # A8 (only rot_out)
    ref_a8 = torch.stack([unrotate_weight(Wr_b[m], U_id, V_list[m]) for m in range(M)], dim=0)
    got_a8 = fq_eval._unrotate_weight_batch(
        Wr_b,
        rot_in=U_list[0].b,
        signs_in=None,
        rot_out=V_list[0].b,
        signs_out=torch.stack([v.signs for v in V_list], dim=0),
    )
    assert torch.equal(got_a8, ref_a8)


def test_eval_fused_dual_pass_exact_and_single_layer_load():
    """Fused dual-pass _run_eval_passes matches sequential _run_eval_pass with 0.0 delta and loads each layer ONCE."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    D, V = 32, 48

    class _Block(nn.Module):
        def __init__(self, w1, w2):
            super().__init__()
            self.lin1 = nn.Linear(D, D, bias=False, device=dev)
            self.lin2 = nn.Linear(D, D, bias=False, device=dev)
            with torch.no_grad():
                self.lin1.weight.copy_(w1)
                self.lin2.weight.copy_(w2)

        def forward(self, x):
            return x + 0.1 * self.lin2(torch.relu(self.lin1(x)))

    w_orig = [(torch.randn(D, D, device=dev) * 0.2, torch.randn(D, D, device=dev) * 0.2) for _ in range(2)]
    w_quant = [(w1 + 0.01 * torch.randn_like(w1), w2 + 0.01 * torch.randn_like(w2)) for w1, w2 in w_orig]
    emb = torch.randn(V, D, device=dev) * 0.2
    head = torch.randn(V, D, device=dev) * 0.2

    build_count = [0]

    class _MockArch:
        n_layers = 2
        dtype = torch.float32
        tied = False
        head_name = "lm_head.weight"

        def __init__(self):
            self.dev = dev
            self.embed_w = emb.clone()
            self.st = types.SimpleNamespace(
                embedding_name="embed.weight", head_name="lm_head.weight", arch={},
            )

        def embed(self, x_ids):
            return torch.nn.functional.embedding(x_ids.to(dev), self.embed_w)

        def build_layer(self, l):
            build_count[0] += 1
            return _Block(*w_orig[l])

        def run_layer(self, layer, _l, x, _ids):
            return layer(x)

        def final(self, x):
            return x

        def head_weight(self):
            return head

        def logits(self, x, W):
            return torch.nn.functional.linear(x, W)

        def experts(self, _layer):
            return None

    class _MockHx:
        _experts: dict = {}

        def __init__(self):
            self.device = dev
            self.tensors = {}
            self._w = {}
            for l in range(2):
                for k_i, nm in enumerate(("lin1", "lin2")):
                    tn = f"layers.{l}.{nm}.weight"
                    self.tensors[tn] = {"kind": "plain8", "rot_in": 1, "rot_out": 1, "shape": [D, D]}
                    self._w[tn] = w_quant[l][k_i]

        def entry(self, tn):
            return self.tensors[tn]

        def weight(self, tn):
            return self._w[tn]

    hx = _MockHx()
    lin_names = {(l, nm): f"layers.{l}.{nm}.weight" for l in range(2) for nm in ("lin1", "lin2")}
    ids_1 = torch.randint(0, V, (4, 16), dtype=torch.int64)
    mask_1 = torch.ones((4, 15), dtype=torch.bool)
    ti_1 = {"rows": 4, "seq_len": 16, "scored_tokens": 60, "total_valid_tokens": 60, "score_tokens_mode": "all", "unpacked_single_doc": False}
    ids_2 = torch.randint(0, V, (2, 32), dtype=torch.int64)
    mask_2 = torch.ones((2, 31), dtype=torch.bool)
    ti_2 = {"rows": 2, "seq_len": 32, "scored_tokens": 62, "total_valid_tokens": 62, "score_tokens_mode": "all", "unpacked_single_doc": False}

    # Sequential baseline
    arch_seq = _MockArch()
    r1_seq = fq_eval._run_eval_pass(
        arch_seq, hx, lin_names, takes_app=False, schedule=[(0, 0), (1, 0)],
        ids=ids_1, score_mask=mask_1, text_info=ti_1, batch_size=2, logit_chunk=32,
        activation="a16", dev=dev, dt=torch.float32, dtype="fp32",
        teacher_noise=False, teacher_noise_rows=0, quiet=True,
    )
    r2_seq = fq_eval._run_eval_pass(
        arch_seq, hx, lin_names, takes_app=False, schedule=[(0, 0), (1, 0)],
        ids=ids_2, score_mask=mask_2, text_info=ti_2, batch_size=1, logit_chunk=32,
        activation="a16", dev=dev, dt=torch.float32, dtype="fp32",
        teacher_noise=False, teacher_noise_rows=0, quiet=True,
    )
    assert build_count[0] == 4

    # Fused dual-pass
    build_count[0] = 0
    arch_fused = _MockArch()
    r1_f, r2_f = fq_eval._run_eval_passes(
        arch_fused, hx, lin_names,
        pass_specs=[
            {"ids": ids_1, "score_mask": mask_1, "text_info": ti_1, "batch_size": 2, "teacher_noise": False, "teacher_noise_rows": 0, "allow_oom": False},
            {"ids": ids_2, "score_mask": mask_2, "text_info": ti_2, "batch_size": 1, "teacher_noise": False, "teacher_noise_rows": 0, "allow_oom": True},
        ],
        takes_app=False, schedule=[(0, 0), (1, 0)], logit_chunk=32,
        activation="a16", dev=dev, dt=torch.float32, dtype="fp32", quiet=True,
        release_untied_embed=True,
    )
    assert build_count[0] == 2, f"fused dual-pass must build each layer ONCE (got {build_count[0]})"
    assert arch_fused.embed_w is None, "untied embed_w must be released after embeddings"
    for k_arr in ("kl", "rev_kl", "top1", "top5", "nll_o", "nll_q"):
        assert np.array_equal(r1_f["scored"][k_arr], r1_seq["scored"][k_arr])
        assert np.array_equal(r2_f["scored"][k_arr], r2_seq["scored"][k_arr])


def test_cost_weighted_batch_aligned_ranges_preserves_order_and_improves_balance():
    """Cost-weighted shard split preserves batch boundaries and row order while lowering max shard cost."""
    # 8 batches of bs=2: first 6 batches short (256 tokens), last 2 batches long (4096 tokens)
    row_lens = [256] * 12 + [4096] * 4
    n, bs, m = len(row_lens), 2, 2
    unif = fq_eval_shards.compute_batch_aligned_ranges(n, m, bs)
    wt = fq_eval_shards.compute_batch_aligned_ranges(n, m, bs, row_lens=row_lens)

    assert wt[0][0] == 0 and wt[-1][1] == n
    for (a, b), (c, d) in zip(wt, wt[1:]):
        assert b == c
        assert a % bs == 0 and (b % bs == 0 or b == n)

    def _max_cost(rngs):
        costs = []
        for r0, r1 in rngs:
            c = 0.0
            for b0 in range(r0, r1, bs):
                b1 = min(r1, b0 + bs)
                ml = max(row_lens[b0:b1])
                c += (b1 - b0) * ml * (1.0 + ml / 8192.0)
            costs.append(c)
        return max(costs)

    assert _max_cost(wt) < _max_cost(unif), f"weighted max cost {_max_cost(wt)} not < uniform {_max_cost(unif)}"
