# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & planted-fault RED tests for T5 variable-length ``valid_mask`` / ``row_lengths`` consumer hooks.

Proves that changing right-padded token IDs / activations / routing indices to arbitrary garbage values
produces **exact 0.0 difference** across:
  1. ``fitq.convert.capture.HessianHooks`` (dense ``H_in``)
  2. ``fitq.convert.capture.ExpertRecorder`` and ``ExpertTap`` (MoE expert stats & counts)
  3. ``fitq.convert.hout.build`` (backward Fisher ``H_out`` on a real causal HF Llama checkpoint)
  4. ``fitq.budget.auto_sensitivity.run_auto_sensitivity`` + ``RoutingTap.accumulate`` (KL, iso_sq, routing counts)
Plus a planted-fault RED control for every consumer proving that disabling ``valid_mask`` immediately breaks invariance.
"""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from fitq.budget import auto_sensitivity
from fitq.convert import arch as fq_arch, capture as fq_cap, hout as fq_hout, runner as fq_runner
from fitq.convert.sources import _mask_sha256, ids_sha256, load_text, load_valid_mask


def _make_tiny_causal_llama(mdir: Path, *, n_layers: int = 2, D: int = 32, I: int = 64, V: int = 64, seed: int = 19) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": D // 4,
        "vocab_size": V,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(V, D, generator=g) * 0.4,
        "model.norm.weight": torch.ones(D),
        "lm_head.weight": torch.randn(V, D, generator=g) * 0.25,
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones(D)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(D)
        tensors[p + "self_attn.q_proj.weight"] = torch.randn(D, D, generator=g) * 0.15
        tensors[p + "self_attn.k_proj.weight"] = torch.randn(D, D, generator=g) * 0.15
        tensors[p + "self_attn.v_proj.weight"] = torch.randn(D, D, generator=g) * 0.15
        tensors[p + "self_attn.o_proj.weight"] = torch.randn(D, D, generator=g) * 0.15
        tensors[p + "mlp.gate_proj.weight"] = torch.randn(I, D, generator=g) * 0.15
        tensors[p + "mlp.up_proj.weight"] = torch.randn(I, D, generator=g) * 0.15
        tensors[p + "mlp.down_proj.weight"] = torch.randn(D, I, generator=g) * 0.15
    save_file(tensors, str(mdir / "model.safetensors"))
    return mdir


def _write_varlen_calib_dir(
    cdir: Path,
    ids: torch.Tensor,
    row_lengths: list[int] | None,
    *,
    include_mask: bool = True,
) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    ids_c = ids.to(torch.int64).contiguous()
    n_rows, seq_len = int(ids_c.shape[0]), int(ids_c.shape[1])
    torch.save(ids_c, cdir / "tokens.pt")
    sha = ids_sha256(ids_c)
    man: dict = {
        "format": "fitq-calib-ingest/1",
        "text_id": f"varlen_{sha[:12]}",
        "rows": n_rows,
        "base_rows": n_rows,
        "seq_len": seq_len,
        "row_domains": ["code" if i % 2 == 0 else "chat" for i in range(n_rows)],
        "files": {"tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": sha}},
    }
    if include_mask and row_lengths is not None:
        rl_t = torch.tensor(row_lengths, dtype=torch.int64).unsqueeze(1)
        vm = (torch.arange(seq_len, dtype=torch.int64).unsqueeze(0) < rl_t).contiguous()
        torch.save(vm, cdir / "valid_mask.pt")
        man["pack_mode"] = "single-doc"
        man["row_lengths"] = list(row_lengths)
        man["active_tokens"] = int(sum(row_lengths))
        man["pad_token_id"] = 0
        man["files"]["valid_mask.pt"] = {"rows": n_rows, "seq_len": seq_len, "mask_sha256": _mask_sha256(vm)}
    (cdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return cdir


def test_hessian_hooks_valid_mask_invariance_and_red_control():
    g = torch.Generator().manual_seed(101)
    block = nn.Sequential(nn.Linear(16, 16, bias=False), nn.SiLU(), nn.Linear(16, 16, bias=False))
    for p in block.parameters():
        p.requires_grad_(False)

    B, S, D = 2, 8, 16
    row_lengths = [5, 3]
    vm = torch.arange(S).unsqueeze(0) < torch.tensor(row_lengths).unsqueeze(1)

    x_a = torch.randn(B, S, D, generator=g)
    x_b = x_a.clone()
    # Overwrite padded positions with extreme garbage values
    x_b[~vm] = torch.randn(int((~vm).sum()), D, generator=g) * 500.0 + 1234.0

    def _run(x_in: torch.Tensor, mask: torch.Tensor | None):
        hk = fq_cap.HessianHooks(block)
        hk.valid_mask = mask
        hk.reset_call()
        with torch.no_grad():
            block(x_in)
        res = hk.result()
        hk.remove()
        return res

    ra = _run(x_a, vm)
    rb = _run(x_b, vm)
    assert ra["n_tok"] == rb["n_tok"] == sum(row_lengths)
    for k in ra["H"]:
        assert ra["n"][k] == rb["n"][k] == sum(row_lengths)
        assert torch.equal(ra["H"][k], rb["H"][k]), f"HessianHooks {k} polluted by pad tokens!"

    # Planted-fault RED control: disabling valid_mask immediately breaks invariance
    ra_un = _run(x_a, None)
    rb_un = _run(x_b, None)
    assert ra_un["n_tok"] == B * S
    assert max((ra_un["H"][k] - rb_un["H"][k]).abs().max().item() for k in ra_un["H"]) > 10.0


def test_expert_recorder_and_tap_valid_mask_invariance_and_red_control():
    g = torch.Generator().manual_seed(202)
    E, D, I, B, S, K = 4, 16, 24, 2, 8, 2
    row_lengths = [5, 3]
    vm = torch.arange(S).unsqueeze(0) < torch.tensor(row_lengths).unsqueeze(1)
    vm_flat = vm.reshape(-1)

    class _TinyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, generator=g) * 0.2, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g) * 0.2, requires_grad=False)
            self.act_fn = nn.SiLU()

        def forward(self, hs, idx, wts):
            return hs

    ex = _TinyExperts()
    hs_a = torch.randn(B * S, D, generator=g)
    idx_a = torch.randint(0, E, (B * S, K), generator=g)
    wts_a = torch.softmax(torch.randn(B * S, K, generator=g), dim=-1)

    hs_b = hs_a.clone()
    idx_b = idx_a.clone()
    wts_b = wts_a.clone()
    n_pad = int((~vm_flat).sum())
    hs_b[~vm_flat] = torch.randn(n_pad, D, generator=g) * 200.0 - 999.0
    idx_b[~vm_flat] = (idx_a[~vm_flat] + 1) % E
    wts_b[~vm_flat] = torch.full((n_pad, K), 0.5)

    def _run_rec_and_tap(hs, idx, wts, mask):
        rec = fq_cap.ExpertRecorder(ex)
        rec.valid_mask = mask
        with torch.no_grad():
            ex(hs, idx, wts)
        rec.remove()
        tap = fq_cap.ExpertTap(ex, list(range(E)), device="cpu")
        for x_c, i_c, w_c in rec.calls:
            tap.feed(x_c, i_c.long(), w_c)
        return rec.counts, rec.ntok, tap.result()

    ca, na, ta = _run_rec_and_tap(hs_a, idx_a, wts_a, vm)
    cb, nb, tb = _run_rec_and_tap(hs_b, idx_b, wts_b, vm)
    assert na == nb == sum(row_lengths)
    assert torch.equal(ca, cb)
    for field in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(ta[field], tb[field]), f"ExpertTap {field} polluted by pad tokens!"

    # Also verify direct ExpertTap.feed(..., valid_mask=vm)
    tap_da = fq_cap.ExpertTap(ex, list(range(E)), device="cpu")
    tap_db = fq_cap.ExpertTap(ex, list(range(E)), device="cpu")
    tap_da.feed(hs_a, idx_a, wts_a, valid_mask=vm)
    tap_db.feed(hs_b, idx_b, wts_b, valid_mask=vm)
    for field in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(tap_da.result()[field], tap_db.result()[field])
        assert torch.equal(tap_da.result()[field], ta[field])

    # Planted-fault RED control: disabling valid_mask breaks invariance immediately
    ca_u, na_u, ta_u = _run_rec_and_tap(hs_a, idx_a, wts_a, None)
    cb_u, nb_u, tb_u = _run_rec_and_tap(hs_b, idx_b, wts_b, None)
    assert na_u == B * S
    assert not torch.equal(ca_u, cb_u)
    assert (ta_u["Hall"] - tb_u["Hall"]).abs().max().item() > 10.0


def test_hout_and_auto_sensitivity_valid_mask_invariance_and_red_control(tmp_path: Path):
    mdir = _make_tiny_causal_llama(tmp_path / "llama2", n_layers=2, D=32, I=64, V=64, seed=7)
    g = torch.Generator().manual_seed(303)
    B, S, V = 2, 8, 64
    row_lengths = [5, 3]
    vm = torch.arange(S).unsqueeze(0) < torch.tensor(row_lengths).unsqueeze(1)

    ids_a = torch.randint(1, V - 1, (B, S), generator=g, dtype=torch.int64)
    ids_a[~vm] = 0
    ids_b = ids_a.clone()
    # Fill pad positions with completely different high-ID tokens
    ids_b[~vm] = torch.randint(V // 2, V, (int((~vm).sum()),), generator=g, dtype=torch.int64)

    cdir_a = _write_varlen_calib_dir(tmp_path / "calib_a", ids_a, row_lengths, include_mask=True)
    cdir_b = _write_varlen_calib_dir(tmp_path / "calib_b", ids_b, row_lengths, include_mask=True)
    cdir_a_un = _write_varlen_calib_dir(tmp_path / "calib_a_un", ids_a, None, include_mask=False)
    cdir_b_un = _write_varlen_calib_dir(tmp_path / "calib_b_un", ids_b, None, include_mask=False)

    # 1. H_out backward Fisher invariance
    ids_la, trec_a = load_text(str(cdir_a), None, str(mdir), None)
    ids_lb, trec_b = load_text(str(cdir_b), None, str(mdir), None)
    vm_a = load_valid_mask(cdir_a, ids_la, trec_a)
    vm_b = load_valid_mask(cdir_b, ids_lb, trec_b)
    assert vm_a is not None and vm_b is not None and torch.equal(vm_a, vm_b)

    arch = fq_arch.load_arch(str(mdir), "cpu", torch.float32)
    text_a = {"text_id": trec_a["text_id"], "ids_sha256": trec_a["ids_sha256"], "rows": B, "base_ids_sha256": ids_sha256(ids_la)}
    text_b = {"text_id": trec_b["text_id"], "ids_sha256": trec_b["ids_sha256"], "rows": B, "base_ids_sha256": ids_sha256(ids_lb)}
    ha_dir = fq_hout.build(arch, ids_la, tmp_path / "hout_a", seed=0, text=text_a, log=lambda *_: None, experts="off", valid_mask=vm_a)
    hb_dir = fq_hout.build(arch, ids_lb, tmp_path / "hout_b", seed=0, text=text_b, log=lambda *_: None, experts="off", valid_mask=vm_b)
    for l in range(2):
        da = torch.load(ha_dir / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)["dense"]
        db = torch.load(hb_dir / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)["dense"]
        assert set(da) == set(db) and len(da) > 0
        for name in da:
            diff = (da[name] - db[name]).abs().max().item()
            assert diff == 0.0, f"hout layer {l} {name} drifted by {diff} under pad-token change!"

    # Planted-fault RED control for hout: valid_mask=None immediately drifts
    ha_u = fq_hout.build(arch, ids_la, tmp_path / "hout_a_u", seed=0, text=text_a, log=lambda *_: None, experts="off", valid_mask=None)
    hb_u = fq_hout.build(arch, ids_lb, tmp_path / "hout_b_u", seed=0, text=text_b, log=lambda *_: None, experts="off", valid_mask=None)
    da_u = torch.load(ha_u / "layer000.pt", map_location="cpu", weights_only=False)["dense"]
    db_u = torch.load(hb_u / "layer000.pt", map_location="cpu", weights_only=False)["dense"]
    max_u = max((da_u[k] - db_u[k]).abs().max().item() for k in da_u)
    assert max_u > 1e-6, f"planted-fault RED control failed: hout without valid_mask did not drift (max={max_u})"

    # 2. auto_sensitivity KL & iso_sq invariance
    sa = auto_sensitivity.run_auto_sensitivity(
        mdir, cdir_a, tmp_path / "sens_a", device="cpu", max_rows=B, max_tokens=S, seed=0, sensitivity_mode="2pt-fp32",
    )["document"]
    sb = auto_sensitivity.run_auto_sensitivity(
        mdir, cdir_b, tmp_path / "sens_b", device="cpu", max_rows=B, max_tokens=S, seed=0, sensitivity_mode="2pt-fp32",
    )["document"]
    assert sa["units"].keys() == sb["units"].keys() and len(sa["units"]) > 0
    for uid in sa["units"]:
        assert sa["units"][uid]["kl"] == sb["units"][uid]["kl"], f"auto_sensitivity KL drifted on {uid}"
        assert sa["units"][uid].get("iso_sq") == sb["units"][uid].get("iso_sq"), f"iso_sq drifted on {uid}"
    assert sa.get("head_curve") == sb.get("head_curve")

    # Planted-fault RED control for auto_sensitivity: without valid_mask, KL immediately drifts
    sa_u = auto_sensitivity.run_auto_sensitivity(
        mdir, cdir_a_un, tmp_path / "sens_a_u", device="cpu", max_rows=B, max_tokens=S, seed=0, sensitivity_mode="2pt-fp32",
    )["document"]
    sb_u = auto_sensitivity.run_auto_sensitivity(
        mdir, cdir_b_un, tmp_path / "sens_b_u", device="cpu", max_rows=B, max_tokens=S, seed=0, sensitivity_mode="2pt-fp32",
    )["document"]
    any_kl_diff = any(sa_u["units"][uid]["kl"] != sb_u["units"][uid]["kl"] for uid in sa_u["units"])
    assert any_kl_diff, "planted-fault RED control failed: auto_sensitivity without valid_mask did not drift"


def test_routing_tap_valid_mask_invariance_and_red_control():
    B, S, K, E = 2, 8, 2, 4
    row_lengths = [5, 3]
    vm = torch.arange(S).unsqueeze(0) < torch.tensor(row_lengths).unsqueeze(1)

    class _DummyEx(nn.Module):
        def forward(self, x, idx, w):
            return x

    ex = _DummyEx()
    arch = types.SimpleNamespace(experts=lambda m: ex, router=lambda m: None)
    tap = fq_runner.RoutingTap(arch, ex)

    g = torch.Generator().manual_seed(404)
    idx_a = torch.randint(0, E, (B, S, K), generator=g)
    idx_b = idx_a.clone()
    idx_b[~vm] = (idx_a[~vm] + 1) % E
    x = torch.zeros(B * S, 4)
    w = torch.ones(B * S, K)

    rc_a: dict = {}
    rc_b: dict = {}
    tap.reset_chunk()
    ex(x, idx_a.reshape(-1, K), w)
    tap.accumulate(rc_a, 0, ["code", "chat"], E, valid_mask=vm)

    tap.reset_chunk()
    ex(x, idx_b.reshape(-1, K), w)
    tap.accumulate(rc_b, 0, ["code", "chat"], E, valid_mask=vm)
    assert rc_a == rc_b
    assert sum(rc_a["code"]["0"]) == row_lengths[0] * K
    assert sum(rc_a["chat"]["0"]) == row_lengths[1] * K

    # Planted-fault RED control: valid_mask=None counts pad tokens and drifts
    rc_au: dict = {}
    rc_bu: dict = {}
    tap.reset_chunk()
    ex(x, idx_a.reshape(-1, K), w)
    tap.accumulate(rc_au, 0, ["code", "chat"], E, valid_mask=None)
    tap.reset_chunk()
    ex(x, idx_b.reshape(-1, K), w)
    tap.accumulate(rc_bu, 0, ["code", "chat"], E, valid_mask=None)
    assert rc_au != rc_bu
    assert sum(rc_au["code"]["0"]) == S * K
    tap.remove()
