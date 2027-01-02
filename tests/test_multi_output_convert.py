# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for single-pass concurrent multi-output conversion (``--also-out OUT=SPEC``).

Covers:
  1. ``SharedCholeskyCache`` 0-bit parity vs ``precompute_ldlq`` / ``precompute_twosided_in``
     with spy proving a single ``hinv_chol`` factorization across one-sided and two-sided outputs.
  2. End-to-end MoE ``4bpw + 2bpw`` (+ uniform 3rd output) single-pass vs standalone 0-bit
     payload parity under both one-sided and two-sided ``H_out``, identical-code deduplication
     and Cholesky-reuse spy proofs, independent ``fitq verify`` PASS, and planted-fault RED check.
  3. ``FITQ_ENERGY_PRESERVE_SROW=1`` ON and OFF with ``>= 2048`` tokens per dense linear and per
     routed expert: verifies ``||Q||_F == ||W||_F``, 0-bit standalone parity, and zero ``s_row``
     leakage across different widths (``fq4`` vs ``fq1p5``/``fq2``/``fq3``).
  4. Upstream error correction (``primary_upstream`` carry) and ``--record-to`` / ``--round-from``
     multi-output parity.
  5. Upfront validation refusals, incompatible-flag refusals, mid-trunk and mid-assembly crash
     resume, and resume signature-mismatch refusal.
  6. High-level ``fitq quantize --also-out`` dry-run plan wiring, ``hout`` filter stripping,
     verify-stage generation, plan-signature sensitivity, and overwrite preflight.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fitq import quantize as fq_quantize
from fitq.convert import driver as fitq_driver
from fitq.convert import multi_output as mo
from fitq.convert import multi_round as mr
from fitq.convert import rounding as fq_rounding
from fitq.convert import twosided as fq_twosided
from fitq.convert.ckpt import Checkpoint
from fitq.convert.enc.pmvit import PMCode, qbytes_ref
from fitq.convert.families.ling3 import LingLayer
from fitq.convert.runtime.preflight import check_out_overwrite_preflight
from fitq.format import codes as fitq_codes
from fitq.format.container import MANIFEST_NAME, read as fitq_read
from fitq.verify import VerifyError, verify_target


# ----------------------------------------------------------------------------------------------------------------------
# Fast deterministic CPU tail-biting FITQ 2.0 encoder (for CPU-only test environments without CUDA/ROCm/MPS)
# ----------------------------------------------------------------------------------------------------------------------
def _cpu_fitq2_encode(self: PMCode, X: torch.Tensor, keep=None, info=None, out_dec=None) -> torch.Tensor:
    """Deterministic, batch-independent CPU tail-biting encoder for FITQ 2.0 codes (mode 9).

    Runs a short ``w_close = ceil(LG / kS_c)`` tail warmup to pick valid non-degenerate closing
    symbols ``c_tail`` (defining ``g_start``), then one greedy pass over ``0..n-1`` closing on
    ``c_tail``. Every sequence ``b`` is encoded independently of batch size/order, satisfies
    ``PMCode.check_tailbiting(st) is True``, stays well below ``recon_guard`` limits across
    ``fq1p5..fq6``, and exhibits realistic <1 norm shrinkage so ``FITQ_ENERGY_PRESERVE_SROW=1``
    performs non-trivial energy-preserving row-scale rescaling.
    """
    B, n, _V = X.shape
    f2 = self.fitq2
    assert f2 is not None
    kS_c, f_bits = int(f2["kS_c"]), int(f2["f_bits"])
    delta = int(f2["delta"])
    maskL = self.maskL
    R_full = 1 << kS_c
    max_cand = 256
    step_c = max(1, R_full // max_cand)
    c_grid = torch.arange(0, R_full, step_c, dtype=torch.int64, device=X.device)
    t_q = (X.float() / float(self.unit)) + float(self.centre)  # [B, n, V]
    f_max = (1 << f_bits) - 1 if f_bits > 0 else 0
    w_close = math.ceil(self.LG / kS_c)
    idx_b = torch.arange(B, device=X.device)

    def _greedy_step(g_prev: torch.Tensor, ph: int, t_step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cand_s = ((g_prev[:, None] << kS_c) | c_grid[None, :]) & maskL  # [B, C]
        qb_c = qbytes_ref(cand_s, ph, self).float()  # [B, C, V]
        if f_bits > 0:
            fv = torch.round((t_step[:, None, :] - qb_c) / float(delta)).clamp(0, f_max)
            qb = qb_c + float(delta) * fv
        else:
            fv = None
            qb = qb_c
        err = (qb - t_step[:, None, :]).pow(2).sum(dim=-1)
        best = err.argmin(dim=-1)
        best_s = cand_s[idx_b, best]
        best_c = c_grid[best]
        if fv is not None:
            best_fv = fv[idx_b, best].to(torch.int64)
            fp_word = best_fv[:, 0] | (best_fv[:, 1] << 4) | (best_fv[:, 2] << 8) | (best_fv[:, 3] << 12)
            full_s = best_s | (fp_word << 32)
        else:
            full_s = best_s
        return best_s, best_c, full_s

    # Pass 1 (full wrap): pick natural tail overlap state g_start and its closing symbols c_tail
    g = torch.full((B,), 0x9E3779B9 & maskL, dtype=torch.int64, device=X.device)
    c_tail: list[torch.Tensor] = []
    for t in range(n):
        g, c_t, _ = _greedy_step(g, t & 3, t_q[:, t, :])
        if t >= n - w_close:
            c_tail.append(c_t)
    g_start = g & self.maskG

    # Single forward pass starting at g_start, with joint lookahead at t = n - w_close - 1 over
    # the w_close forced closing steps so every step (including the tail closure) has low MSE.
    st = torch.empty((B, n), dtype=torch.int64, device=X.device)
    g = g_start
    for t in range(n):
        ph = t & 3
        if t == n - w_close - 1:
            cand_s = ((g[:, None] << kS_c) | c_grid[None, :]) & maskL  # [B, C]
            qb_c = qbytes_ref(cand_s, ph, self).float()
            if f_bits > 0:
                fv0 = torch.round((t_q[:, t, :][:, None, :] - qb_c) / float(delta)).clamp(0, f_max)
                qb0 = qb_c + float(delta) * fv0
            else:
                fv0 = None
                qb0 = qb_c
            tot_err = (qb0 - t_q[:, t, :][:, None, :]).pow(2).sum(dim=-1)
            sim_g = cand_s
            for j in range(w_close):
                tj = n - w_close + j
                sim_g = ((sim_g << kS_c) | c_tail[j][:, None]) & maskL
                qbj = qbytes_ref(sim_g, tj & 3, self).float()
                if f_bits > 0:
                    fvj = torch.round((t_q[:, tj, :][:, None, :] - qbj) / float(delta)).clamp(0, f_max)
                    qbj = qbj + float(delta) * fvj
                tot_err = tot_err + (qbj - t_q[:, tj, :][:, None, :]).pow(2).sum(dim=-1)
            best = tot_err.argmin(dim=-1)
            best_s = cand_s[idx_b, best]
            if fv0 is not None:
                best_fv = fv0[idx_b, best].to(torch.int64)
                fp_word = best_fv[:, 0] | (best_fv[:, 1] << 4) | (best_fv[:, 2] << 8) | (best_fv[:, 3] << 12)
                st[:, t] = best_s | (fp_word << 32)
            else:
                st[:, t] = best_s
            g = best_s
        elif t >= n - w_close:
            forced_c = c_tail[t - (n - w_close)]
            s_c = ((g << kS_c) | forced_c) & maskL
            if f_bits > 0:
                qb_c = qbytes_ref(s_c, ph, self).float()
                fv = torch.round((t_q[:, t, :] - qb_c) / float(delta)).clamp(0, f_max).to(torch.int64)
                fp_word = fv[:, 0] | (fv[:, 1] << 4) | (fv[:, 2] << 8) | (fv[:, 3] << 12)
                st[:, t] = s_c | (fp_word << 32)
            else:
                st[:, t] = s_c
            g = s_c
        else:
            g, _, full_s = _greedy_step(g, ph, t_q[:, t, :])
            st[:, t] = full_s
    return st


@pytest.fixture(autouse=True)
def _stub_transformers_version_if_missing(monkeypatch: pytest.MonkeyPatch):
    """Allow pure-PyTorch adapters (e.g. ling3) to run driver tests even in minimal containers without transformers."""
    import importlib.util
    import types

    if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
        monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="0.0-stub"))


@pytest.fixture
def cpu_trellis(monkeypatch: pytest.MonkeyPatch):
    """Route CPU test tensors through deterministic CPU tail-biting encoding on both CPU-only and CUDA hosts."""
    orig_encode = PMCode._encode

    def _dispatch_encode(self: PMCode, X: torch.Tensor, keep=None, info=None, out_dec=None):
        if not X.is_cuda and not X.is_mps:
            return _cpu_fitq2_encode(self, X, keep=keep, info=info, out_dec=out_dec)
        return orig_encode(self, X, keep, info, out_dec=out_dec)

    monkeypatch.setattr(PMCode, "_encode", _dispatch_encode)


# ----------------------------------------------------------------------------------------------------------------------
# Synthetic pure-PyTorch 2-layer MoE checkpoint (Layer 0 dense KDA+MLP, Layer 1 MLA+shared+4 routed experts)
# ----------------------------------------------------------------------------------------------------------------------
def _make_tiny_moe_ling3(root: Path, *, seed: int = 13, balanced_router: bool = False, all_dense: bool = False,
                         moe_intermediate_size: int = 64) -> Path:
    """Create a 2-layer pure-PyTorch Ling3 model (zero transformers dependency).

    By default layer 0 is dense (KDA+MLP) and layer 1 is MoE (MLA + shared experts + 4 routed experts).
    With ``all_dense=True``, both layers are dense (for testing ``up_on=True`` primary upstream carry).
    """
    c = SimpleNamespace(
        model_type="bailing_hybrid",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        layer_group_size=2,
        short_conv_kernel_size=4,
        no_kda_lora=True,
        kda_safe_gate=True,
        kda_lower_bound=-5,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=32,
        rope_theta=6000000,
        gated_attention_proj_granularity_type="head_wise",
        first_k_dense_replace=(2 if all_dense else 1),
        moe_intermediate_size=moe_intermediate_size,
        moe_shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
        score_function="sigmoid",
        expert_swiglu_limit_list=[0, 0.25],
        share_expert_swiglu_limit_list=[0, 0.25],
    )
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "bailing_moe_v3_vl", "text_config": vars(c)}, indent=2),
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab_size": 128}), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}), encoding="utf-8")

    rng = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {"model.norm.weight": torch.ones(64, dtype=torch.bfloat16)}
    for name in ("model.word_embeddings.weight", "lm_head.weight"):
        tensors[name] = (torch.randn(128, 64, generator=rng) / 10.0).to(torch.bfloat16).contiguous()
    for i in range(2):
        prefix = f"model.layers.{i}."
        with torch.device("meta"):
            layer = LingLayer(c, i)
        for name, p in layer.named_parameters():
            w = (torch.randn(p.shape, generator=rng) / 10.0)
            if "norm" in name:
                w = torch.ones(p.shape, dtype=torch.float32)
            elif name == "mlp.gate.expert_bias" and balanced_router:
                w = torch.zeros(p.shape, dtype=torch.float32)
            elif name == "mlp.gate.weight" and balanced_router:
                # Zero-mean orthogonal-ish router rows encourage balanced group selection across all 4 experts.
                w = (torch.randn(p.shape, generator=rng) * 0.25)
                w = w - w.mean(dim=0, keepdim=True)
            is_fp32 = name in ("attention.A_log", "attention.dt_bias", "mlp.gate.expert_bias")
            w_out = w.to(torch.float32 if is_fp32 else torch.bfloat16).contiguous()
            if name.startswith("mlp.experts."):
                for e, expert in enumerate(w_out):
                    if name.endswith("gate_up_proj"):
                        gate, up = expert.chunk(2)
                        tensors[prefix + f"mlp.experts.{e}.gate_proj.weight"] = gate.clone().contiguous()
                        tensors[prefix + f"mlp.experts.{e}.up_proj.weight"] = up.clone().contiguous()
                    else:
                        tensors[prefix + f"mlp.experts.{e}.down_proj.weight"] = expert.clone().contiguous()
            else:
                tensors[prefix + name] = w_out
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_calib_dir(root: Path, *, rows: int = 4, seq_len: int = 16, vocab: int = 128, seed: int = 77) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab - 4, (rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, root / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "format": "fitq-calib-ingest/1",
                "text_id": f"multiout_{sha[:12]}",
                "rows": rows,
                "base_rows": rows,
                "seq_len": seq_len,
                "files": {"tokens.pt": {"rows": rows, "seq_len": seq_len, "ids_sha256": sha}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def _write_4bpw_and_2bpw_maps(root: Path, model_dir: Path) -> tuple[Path, Path]:
    """Write a 4bpw-style and a 2bpw-style width map exercising BOTH dedup AND hot multi-encoding.

    - Shared across both maps (must deduplicate, quantized ONCE):
      * Layer 0 KDA attention (`q/k/v/o_proj`), Layer 0 MLP `gate_proj`/`up_proj`,
      * Layer 1 MLA attention + shared experts (`fq6`),
      * Routed expert 0 (`fq4` in both maps!).
    - Distinct between maps (must hot multi-encode sharing W / H_in Cholesky / H_out):
      * Layer 0 MLP `down_proj` (`fq6` in 4bpw vs `fq4` in 2bpw),
      * Routed experts 1, 2, 3 (`fq4` in 4bpw vs `fq3`, `fq2`, `fq1p5` in 2bpw).
    """
    from fitq.convert import widthmap as wm

    ck = Checkpoint(model_dir)
    try:
        units = wm.units(ck)
    finally:
        ck.close()

    g4: dict[str, str] = {}
    g2: dict[str, str] = {}
    exp_2bpw = {"0": "fq4", "1": "fq3", "2": "fq2", "3": "fq1p5"}
    for u, role in sorted(units.items()):
        if role == "linear_gate":
            g4[u] = "exact"
            g2[u] = "exact"
        elif role == "experts":
            # u looks like model.layers.1.mlp.experts.<e>.<kind>
            e_idx = u.split(".experts.")[1].split(".")[0]
            g4[u] = "fq4"
            g2[u] = exp_2bpw[e_idx]
        elif u == "model.layers.0.mlp.down_proj":
            g4[u] = "fq6"
            g2[u] = "fq4"
        else:
            g4[u] = "fq6"
            g2[u] = "fq6"

    p4 = root / "map_4bpw.json"
    p2 = root / "map_2bpw.json"
    p4.write_text(json.dumps({"format": wm.FORMAT, "groups": g4}, indent=2), encoding="utf-8")
    p2.write_text(json.dumps({"format": wm.FORMAT, "groups": g2}, indent=2), encoding="utf-8")
    return p4, p2


def _run_driver(argv: list[str]) -> None:
    prev_snap = fitq_codes.SNAPSHOT
    try:
        fitq_driver.main(argv)
    finally:
        fitq_codes.set_snapshot(prev_snap)


def _base_driver_argv(
    model_dir: Path,
    calib_dir: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    width_map: Path | None = None,
    rounding: str = "onesided",
    calib_bs: int = 2,
    device: str = "cpu",
    extra: list[str] | None = None,
) -> list[str]:
    argv = [
        "--model", str(model_dir),
        "--text", str(calib_dir),
        "--coverage", "none",
        "--bits", "4",
        "--format", "2.0",
        "--starts", "1",
        "--rounding", rounding,
        "--moe-dense", rounding,
        "--out", str(out_dir),
        "--work", str(work_dir),
        "--device", device,
        "--calib-bs", str(calib_bs),
        "--write-procs", "1",
        "--threads", "2",
        "--allow-lowbit",
        "--allow-split-groups",
        "--protect", "off",
        "--keep-work",
    ]
    if width_map is not None:
        argv += ["--width-map", str(width_map)]
    if extra:
        argv.extend(extra)
    return argv


@pytest.mark.parametrize("nested", ["model", "text", "alias", "none"])
def test_driver_cleanup_preserves_inputs_under_work(tmp_path: Path, cpu_trellis, nested: str):
    work = tmp_path / "work"
    model = _make_tiny_moe_ling3((work if nested == "model" else tmp_path) / "model")
    calib = _make_calib_dir((work if nested in ("text", "alias") else tmp_path) / "calib")
    before = {p: p.read_bytes() for source in (model, calib) for p in source.iterdir() if p.is_file()}
    if nested == "alias":
        alias = tmp_path / "linked_calib"
        alias.symlink_to(calib, target_is_directory=True)
        calib = alias
    out, other = tmp_path / "out", tmp_path / "other"
    extra = ["--also-out", f"{other}=plain8"] if nested == "text" else []
    argv = _base_driver_argv(model, calib, out, work, extra=extra)
    argv.remove("--keep-work")
    argv.remove("--allow-split-groups")
    _run_driver(argv)

    assert verify_target(out)["ok"]
    if extra:
        assert verify_target(other)["ok"]
    assert before and all(p.is_file() and p.read_bytes() == data for p, data in before.items())
    assert work.exists() == (nested != "none")


def _assert_checkpoints_0bit_identical(dir_a: Path, dir_b: Path) -> None:
    """Assert 100% 0-bit tensor payload, sign-vector, scale, and code identity between two FITQ 2.0 folders."""
    with fitq_read(dir_a) as ra, fitq_read(dir_b) as rb:
        assert sorted(ra.tensors.keys()) == sorted(rb.tensors.keys())
        for name in sorted(ra.tensors.keys()):
            ea, eb = ra.tensors[name], rb.tensors[name]
            assert ea["kind"] == eb["kind"], f"kind mismatch on {name}"
            assert ea.get("shape") == eb.get("shape"), f"shape mismatch on {name}"
            assert ea.get("code") == eb.get("code"), f"code mismatch on {name}"
            assert ea.get("rot_in") == eb.get("rot_in"), f"rot_in mismatch on {name}"
            assert ea.get("rot_out") == eb.get("rot_out"), f"rot_out mismatch on {name}"
            assert ea.get("sign_in") == eb.get("sign_in"), f"sign_in mismatch on {name}"
            if "sha256" in ea or "sha256" in eb:
                assert ea.get("sha256") == eb.get("sha256"), f"0-bit sha256 mismatch on {name}"
            if ea["kind"] == "signs":
                assert torch.equal(ra.signs(name), rb.signs(name)), f"sign bits mismatch on {name}"
            elif ea["kind"] in ("packed", "plain8"):
                pa, pb = ra.packed(name), rb.packed(name)
                assert torch.equal(pa["s_row"], pb["s_row"]), f"s_row mismatch on {name}"
                if ea["kind"] == "packed":
                    assert torch.equal(pa["states"], pb["states"]), f"states mismatch on {name}"
                else:
                    assert torch.equal(pa["u8"], pb["u8"]), f"u8 mismatch on {name}"
                assert torch.equal(ra.weight(name), rb.weight(name)), f"dequantized tensor mismatch on {name}"
            else:
                assert torch.equal(ra.weight(name), rb.weight(name)), f"tensor mismatch on {name}"


# ----------------------------------------------------------------------------------------------------------------------
# 1. SharedCholeskyCache: 0-bit parity + single hinv_chol proof
# ----------------------------------------------------------------------------------------------------------------------
def test_shared_cholesky_cache_0bit_parity_and_single_factorization(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(42)
    A = torch.randn(64, 64, generator=g, dtype=torch.float64)
    H = ((A @ A.T) / 64.0 + 0.05 * torch.eye(64, dtype=torch.float64)).float()
    damp = 0.01

    ref_d1 = fq_rounding.precompute_ldlq(H, damp, d=1, what="ref1")
    ref_d16 = fq_rounding.precompute_ldlq(H, damp, d=16, what="ref16")
    ref_two = fq_twosided.precompute_twosided_in(H, damp, d=16, what="ref2")

    calls = {"n": 0}
    orig_hinv = mr.hinv_chol

    def _spy_hinv(*args, **kwargs):
        calls["n"] += 1
        return orig_hinv(*args, **kwargs)

    monkeypatch.setattr(mr, "hinv_chol", _spy_hinv)
    cache = mr.SharedCholeskyCache(damp)
    got_d1 = cache.get_ldlq(H, 1, "c1")
    got_d16 = cache.get_ldlq(H, 16, "c16")
    got_two = cache.get_twosided_in(H, 16, "c2")

    assert calls["n"] == 1, f"expected exactly 1 hinv_chol across d=1, d=16, and two-sided; got {calls['n']}"
    assert torch.equal(got_d1[0], ref_d1[0]) and torch.equal(got_d1[1], ref_d1[1]) and got_d1[2] is None
    assert torch.equal(got_d16[0], ref_d16[0]) and torch.equal(got_d16[1], ref_d16[1]) and torch.equal(got_d16[2], ref_d16[2])
    for ga, ra in zip(got_two, ref_two):
        assert torch.equal(ga, ra)


# ----------------------------------------------------------------------------------------------------------------------
# 2. End-to-end MoE 4bpw + 2bpw (+ uniform 3rd output): 0-bit parity, dedup proof, Cholesky reuse, fitq verify
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rounding", ["onesided", "twosided"])
def test_multi_output_moe_4bpw_and_2bpw_0bit_parity_dedup_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_trellis, rounding: str
) -> None:
    model_dir = _make_tiny_moe_ling3(tmp_path / "model")
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)

    hout_extra: list[str] = []
    if rounding == "twosided":
        from fitq.convert import hout as fq_hout
        from fitq.convert.families import load_arch

        hout_dir = tmp_path / "hout_dir"
        ids = torch.load(calib_dir / "tokens.pt", weights_only=True)
        man_c = json.loads((calib_dir / "manifest.json").read_text(encoding="utf-8"))
        text_rec = {
            "text_id": man_c["text_id"],
            "ids_sha256": man_c["files"]["tokens.pt"]["ids_sha256"],
            "rows": int(ids.shape[0]),
            "base_ids_sha256": man_c["files"]["tokens.pt"]["ids_sha256"],
        }
        arch_h = load_arch(model_dir, device="cpu", dtype=torch.float32)
        fq_hout.build(arch_h, ids, hout_dir, seed=0, text=text_rec, experts="off", log=lambda *_: None)
        hout_extra = ["--hout", str(hout_dir)]

    # Standalone baselines (primary 4bpw and secondary 2bpw)
    solo4_out = tmp_path / "solo4"
    solo2_out = tmp_path / "solo2"
    _run_driver(_base_driver_argv(model_dir, calib_dir, solo4_out, tmp_path / "w_solo4", width_map=map4, rounding=rounding, extra=hout_extra))
    _run_driver(_base_driver_argv(model_dir, calib_dir, solo2_out, tmp_path / "w_solo2", width_map=map2, rounding=rounding, extra=hout_extra))

    # Count hinv_chol calls and per-tensor round_items items during multi-output run
    chol_calls = {"n": 0}
    orig_mr_hinv = mr.hinv_chol

    def _spy_mr_hinv(*args, **kwargs):
        chol_calls["n"] += 1
        return orig_mr_hinv(*args, **kwargs)

    monkeypatch.setattr(mr, "hinv_chol", _spy_mr_hinv)

    rounded_items: list[str] = []
    orig_mr_round_items = mr.round_items

    def _spy_mr_round_items(items, *args, **kwargs):
        rounded_items.extend(it.name for it in items)
        return orig_mr_round_items(items, *args, **kwargs)

    monkeypatch.setattr(mr, "round_items", _spy_mr_round_items)

    # Single-pass 3-output run: primary 4bpw + secondary 2bpw + uniform fq3
    mo4_out = tmp_path / "mo4"
    mo2_out = tmp_path / "mo2"
    mo3_out = tmp_path / "mo_u3"
    mo_work = tmp_path / "w_mo"
    _run_driver(
        _base_driver_argv(
            model_dir,
            calib_dir,
            mo4_out,
            mo_work,
            width_map=map4,
            rounding=rounding,
            extra=[*hout_extra, "--also-out", f"{mo2_out}={map2}", "--also-out", f"{mo3_out}=fq3"],
        )
    )

    # 1. Primary 4bpw AND secondary 2bpw are 0-bit identical to independent standalone runs
    _assert_checkpoints_0bit_identical(solo4_out, mo4_out)
    _assert_checkpoints_0bit_identical(solo2_out, mo2_out)

    # 2. All 3 outputs pass full fitq verify independently
    for out_d, role, idx in ((mo4_out, "primary", 0), (mo2_out, "secondary", 1), (mo3_out, "secondary", 2)):
        verify_target(out_d, check_payloads=True)
        man = json.loads((out_d / MANIFEST_NAME).read_text(encoding="utf-8"))
        mo_meta = man["meta"]["multi_output"]
        assert mo_meta == {
            "role": role,
            "index": idx,
            "num_outputs": 3,
            "activation_carry": "clean",
        }
        assert (out_d / "config.json").is_file()
        assert (out_d / "tokenizer.json").is_file()
        assert (out_d / "fitq_stats.json").is_file()

    # 3. Verify uniform fq3 output actually encoded trunk linears as fq3 (not leaking fq4/fq6)
    with fitq_read(mo3_out) as r3:
        exp_codes = {e["code"] for k, e in r3.tensors.items() if ".experts." in k and e["kind"] == "packed"}
        assert exp_codes == {"fq3"}

    # 4. Deduplication & Cholesky-sharing proofs (both run.json counters AND direct round_items spy!)
    run_doc = json.loads((mo_work / "run.json").read_text(encoding="utf-8"))
    dedup = run_doc["multi_output"]["dedup"]
    # 14 of 15 quantized dense linears share fq6 between 4bpw and 2bpw -> >= 14 reused
    assert dedup["dense_reused"] >= 14, f"expected dense dedup reuse >= 14, got {dedup}"
    # Expert 0 (gate_up + down) shares fq4 between 4bpw and 2bpw, plus expert 1 shares fq3 between 2bpw and u3 -> >= 4 reused
    assert dedup["experts_reused"] >= 4, f"expected expert dedup reuse >= 4, got {dedup}"
    # Direct spy check: shared fq6 linear q_proj appears ONCE for fq6 (plus once for u3=fq3, NEVER 3x);
    # shared fq4 expert 0 down appears ONCE for fq4 (plus once for u3=fq3, NEVER 3x), and shared fq3 expert 1
    # down appears twice total (fq4 + fq3, reused by u3, NEVER 3x)!
    e0_dn_calls = [nm for nm in rounded_items if nm == "model.layers.1.mlp.experts.0.down" or nm.startswith("model.layers.1.mlp.experts.0.down__v")]
    e1_dn_calls = [nm for nm in rounded_items if nm == "model.layers.1.mlp.experts.1.down" or nm.startswith("model.layers.1.mlp.experts.1.down__v")]
    q_proj_calls = [nm for nm in rounded_items if nm == "attention.q_proj" or nm.startswith("attention.q_proj__v")]
    assert len(e0_dn_calls) == 2, f"expert 0 down should quantize twice (fq4 shared by out0+out1, fq3 for out2), got {e0_dn_calls}"
    assert len(e1_dn_calls) == 2, f"expert 1 down should quantize twice (fq4 for out0, fq3 shared by out1+out2), got {e1_dn_calls}"
    assert len(q_proj_calls) == 2, f"q_proj should quantize twice (fq6 shared by out0+out1, fq3 for out2), got {q_proj_calls}"
    # Unique Hessians across 2 layers (not multiplied by 3 outputs!):
    # Dense unique input groups: L0 has 3 leaders (qkv, o, gate/up, down -> 4), L1 has 5 leaders (qa/kva, qb, kvb, dense, sh_gu, sh_dn -> 6);
    # Experts: 4 experts x 2 kinds = 8. Total input Cholesky <= 18 (plus output Cholesky in twosided).
    assert chol_calls["n"] > 0
    if rounding == "onesided":
        assert chol_calls["n"] <= 20, f"expected shared Cholesky <= 20 across 3 outputs, got {chol_calls['n']}"

    # 5. Planted-fault RED control: corrupting 1 byte in secondary output's shard must fail verify_target
    shards = sorted(mo2_out.glob("*.safetensors"))
    assert shards
    raw = bytearray(shards[0].read_bytes())
    raw[-1] ^= 0xFF
    shards[0].write_bytes(bytes(raw))
    with pytest.raises(VerifyError):
        verify_target(mo2_out, check_payloads=True)


# ----------------------------------------------------------------------------------------------------------------------
# 3. FITQ_ENERGY_PRESERVE_SROW=1 ON & OFF with >= 2048 tokens: ||Q||_F == ||W||_F + 0-bit parity + s_row isolation
# ----------------------------------------------------------------------------------------------------------------------
def test_multi_output_energy_preserve_srow_on_and_off_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_trellis
) -> None:
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_ep", seed=29, balanced_router=True)
    # 96 rows x 64 tokens = 6144 tokens (> 2048 for all dense linears AND ~3072 routed tokens per expert > 2048!)
    calib_dir = _make_calib_dir(tmp_path / "calib_ep", rows=96, seq_len=64, seed=91)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)

    # Run with FITQ_ENERGY_PRESERVE_SROW=0
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    off4, off2 = tmp_path / "off4", tmp_path / "off2"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, off4, tmp_path / "w_off", width_map=map4,
            rounding="onesided", calib_bs=32, extra=["--also-out", f"{off2}={map2}"],
        )
    )

    # Run with FITQ_ENERGY_PRESERVE_SROW=frob (exact Frobenius ||Q||_F == ||W||_F + 0-bit parity)
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "frob")
    frob4, frob2 = tmp_path / "frob4", tmp_path / "frob2"
    solo_frob4, solo_frob2 = tmp_path / "solo_frob4", tmp_path / "solo_frob2"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, frob4, tmp_path / "w_frob", width_map=map4,
            rounding="onesided", calib_bs=32, extra=["--also-out", f"{frob2}={map2}"],
        )
    )
    _run_driver(
        _base_driver_argv(model_dir, calib_dir, solo_frob4, tmp_path / "w_solo_frob4", width_map=map4, rounding="onesided", calib_bs=32)
    )
    _run_driver(
        _base_driver_argv(model_dir, calib_dir, solo_frob2, tmp_path / "w_solo_frob2", width_map=map2, rounding="onesided", calib_bs=32)
    )
    _assert_checkpoints_0bit_identical(solo_frob4, frob4)
    _assert_checkpoints_0bit_identical(solo_frob2, frob2)

    # Run with FITQ_ENERGY_PRESERVE_SROW=1 (v2.0.2 default activation-weighted gamma_H + 0-bit parity)
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "1")
    on4, on2 = tmp_path / "on4", tmp_path / "on2"
    solo_on4, solo_on2 = tmp_path / "solo_on4", tmp_path / "solo_on2"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, on4, tmp_path / "w_on", width_map=map4,
            rounding="onesided", calib_bs=32, extra=["--also-out", f"{on2}={map2}"],
        )
    )
    _run_driver(
        _base_driver_argv(model_dir, calib_dir, solo_on4, tmp_path / "w_solo_on4", width_map=map4, rounding="onesided", calib_bs=32)
    )
    _run_driver(
        _base_driver_argv(model_dir, calib_dir, solo_on2, tmp_path / "w_solo_on2", width_map=map2, rounding="onesided", calib_bs=32)
    )

    # 1. Exact 0-bit parity with standalone under FITQ_ENERGY_PRESERVE_SROW=1 (gamma_H) on BOTH outputs
    _assert_checkpoints_0bit_identical(solo_on4, on4)
    _assert_checkpoints_0bit_identical(solo_on2, on2)
    verify_target(on4, check_payloads=True)
    verify_target(on2, check_payloads=True)

    # 2. Verify every expert actually cleared the >= 2048 routed-token threshold so srow_refit + energy preserve ran
    st_on2 = json.loads((on2 / "fitq_stats.json").read_text(encoding="utf-8"))["stats"]
    for e in range(4):
        n_e = int(st_on2[f"model.layers.1.mlp.experts.{e}.down"]["n"])
        assert n_e >= 2048, f"expert {e} routed only {n_e} < 2048 tokens; test needs >= 2048 for srow_refit"

    # 3. Verify ||Q||_F == ||W||_F under frob mode AND norm boost + s_row isolation under both frob and default gamma_H!
    ck = Checkpoint(model_dir)
    try:
        with fitq_read(off4) as r_off4, fitq_read(off2) as r_off2, fitq_read(frob4) as r_frob4, fitq_read(frob2) as r_frob2, fitq_read(on4) as r_on4, fitq_read(on2) as r_on2:
            # Check routed experts 1 (fq3), 2 (fq2), 3 (fq1p5) vs primary (fq4)
            for e_idx in (1, 2, 3):
                tname = f"model.layers.1.mlp.experts.{e_idx}.down"
                W = ck.get(f"model.layers.1.mlp.experts.{e_idx}.down_proj.weight").float()
                Q4_frob = r_frob4.weight(tname).float()
                Q2_frob = r_frob2.weight(tname).float()
                Q2_on = r_on2.weight(tname).float()
                Q2_off = r_off2.weight(tname).float()
                ratio4_frob = float(Q4_frob.norm() / W.norm())
                ratio2_frob = float(Q2_frob.norm() / W.norm())
                ratio2_on = float(Q2_on.norm() / W.norm())
                ratio2_off = float(Q2_off.norm() / W.norm())
                assert abs(ratio4_frob - 1.0) < 1e-3, f"primary {tname} (frob): expected ||Q||/||W||==1, got {ratio4_frob}"
                assert abs(ratio2_frob - 1.0) < 1e-3, f"secondary {tname} (frob): expected ||Q||/||W||==1, got {ratio2_frob}"
                assert ratio2_frob > ratio2_off + 1e-3, f"expected frob energy-preserve norm boost on {tname}: frob={ratio2_frob}, off={ratio2_off}"
                assert ratio2_on > ratio2_off + 1e-3, f"expected gamma_H energy-preserve norm boost on {tname}: on={ratio2_on}, off={ratio2_off}"
                # Independent per-output s_row (zero leakage between primary fq4 and secondary fq3/fq2/fq1p5!)
                s4 = r_on4.packed(tname)["s_row"]
                s2 = r_on2.packed(tname)["s_row"]
                s2_off = r_off2.packed(tname)["s_row"]
                assert not torch.equal(s4, s2), f"{tname}: primary fq4 and secondary s_row must stay isolated"
                assert not torch.equal(s2, s2_off), f"{tname}: FITQ_ENERGY_PRESERVE_SROW=1 must update s_row"
            # Also check a dense linear (fq6 -> fq6) preserves Frobenius energy cleanly under frob mode
            dname = "model.layers.0.mlp.down_proj.weight"
            Wd = ck.get(dname).float()
            Qd4 = r_frob4.weight(dname).float()
            Qd2 = r_frob2.weight(dname).float()
            assert abs(float(Qd4.norm() / Wd.norm()) - 1.0) < 1e-3
            assert abs(float(Qd2.norm() / Wd.norm()) - 1.0) < 1e-3
    finally:
        ck.close()


# ----------------------------------------------------------------------------------------------------------------------
# 4. Primary-driven upstream error correction (up_on=True) & --record-to / --round-from multi-output parity
# ----------------------------------------------------------------------------------------------------------------------
def test_multi_output_upstream_primary_carry_and_round_from(tmp_path: Path, cpu_trellis) -> None:
    # Part A: pure-dense 2-layer model triggers KIND_DEFAULTS['dense'] (up_on=True, lam=0.5, rho=0.25 -> primary_upstream)
    dense_dir = _make_tiny_moe_ling3(tmp_path / "model_dense", all_dense=True)
    calib_dir = _make_calib_dir(tmp_path / "calib_up", rows=4, seq_len=16)
    ling_spec = json.loads((Path(__file__).resolve().parents[1] / "fitq" / "format" / "models" / "ling3.json").read_text(encoding="utf-8"))
    ling_spec["architecture"]["moe"] = False
    dense_settings = tmp_path / "ling3_dense.json"
    dense_settings.write_text(json.dumps(ling_spec, indent=2), encoding="utf-8")

    solo_up4 = tmp_path / "solo_up4"
    mo_up4, mo_up2 = tmp_path / "mo_up4", tmp_path / "mo_up2"
    def _dense_argv(out_d: Path, work_d: Path, extra: list[str]) -> list[str]:
        return [
            "--model", str(dense_dir),
            "--model-settings", str(dense_settings),
            "--text", str(calib_dir),
            "--bits", "4",
            "--format", "2.0",
            "--starts", "1",
            "--rounding", "onesided",
            "--out", str(out_d),
            "--work", str(work_d),
            "--device", "cpu",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--threads", "2",
            "--allow-lowbit",
            "--protect", "off",
            "--keep-work",
            *extra,
        ]

    _run_driver(_dense_argv(solo_up4, tmp_path / "w_sup4", []))
    _run_driver(_dense_argv(mo_up4, tmp_path / "w_mup", ["--also-out", f"{mo_up2}=fq3"]))
    _assert_checkpoints_0bit_identical(solo_up4, mo_up4)
    verify_target(mo_up4, check_payloads=True)
    verify_target(mo_up2, check_payloads=True)
    for d, expected_role in ((mo_up4, "primary"), (mo_up2, "secondary")):
        man = json.loads((d / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert man["meta"]["multi_output"]["activation_carry"] == "primary_upstream"
        assert man["meta"]["multi_output"]["role"] == expected_role

    # Part B: MoE partial layer --record-to once, then --round-from with --also-out matches direct multi-output 0-bit
    # (layer 1 contains MLA dense + shared experts + all 4 routed experts; partial mode omits lm_head/embeddings).
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_rf")
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)
    rec_dir = tmp_path / "recorded"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, tmp_path / "rec_unused_out", tmp_path / "w_rec",
            width_map=map4, extra=["--layers", "1", "--capture-spill", "--record-to", str(rec_dir)],
        )
    )
    rf4, rf2 = tmp_path / "rf4", tmp_path / "rf2"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, rf4, tmp_path / "w_rf",
            width_map=map4, extra=["--layers", "1", "--round-from", str(rec_dir), "--also-out", f"{rf2}={map2}"],
        )
    )
    dir4, dir2 = tmp_path / "dir4", tmp_path / "dir2"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, dir4, tmp_path / "w_dir",
            width_map=map4, extra=["--layers", "1", "--also-out", f"{dir2}={map2}"],
        )
    )
    _assert_checkpoints_0bit_identical(dir4, rf4)
    _assert_checkpoints_0bit_identical(dir2, rf2)
    verify_target(rf4, check_payloads=True)
    verify_target(rf2, check_payloads=True)


# ----------------------------------------------------------------------------------------------------------------------
# 5. Upfront validation refusals, incompatible flags, mid-trunk & mid-assembly crash resume
# ----------------------------------------------------------------------------------------------------------------------
def test_multi_output_validation_and_flag_refusals(tmp_path: Path) -> None:
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_val")
    calib_dir = _make_calib_dir(tmp_path / "calib_val", rows=2, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)
    out4 = tmp_path / "out4"
    out2 = tmp_path / "out2"
    work = tmp_path / "work"

    # Duplicate output dir colliding with --out
    with pytest.raises(SystemExit, match="collides"):
        _run_driver(_base_driver_argv(model_dir, calib_dir, out4, work, width_map=map4, extra=["--also-out", f"{out4}={map2}"]))

    # Duplicate output dir between two --also-out flags
    with pytest.raises(SystemExit, match="collides"):
        _run_driver(
            _base_driver_argv(
                model_dir, calib_dir, out4, work, width_map=map4,
                extra=["--also-out", f"{out2}={map2}", "--also-out", f"{out2}=fq3"],
            )
        )

    # Output overlapping --work or equal to --model
    with pytest.raises(SystemExit, match="overlaps"):
        _run_driver(_base_driver_argv(model_dir, calib_dir, out4, work, width_map=map4, extra=["--also-out", f"{work / 'sub'}={map2}"]))
    with pytest.raises(SystemExit, match="cannot equal --model"):
        _run_driver(_base_driver_argv(model_dir, calib_dir, out4, work, width_map=map4, extra=["--also-out", f"{model_dir}={map2}"]))

    # Malformed --also-out (no '=')
    with pytest.raises(SystemExit, match="expected OUT=WIDTH_MAP_PATH"):
        _run_driver(_base_driver_argv(model_dir, calib_dir, out4, work, width_map=map4, extra=["--also-out", str(out2)]))

    # Missing secondary width-map file refused before compute
    with pytest.raises(SystemExit):
        _run_driver(
            _base_driver_argv(model_dir, calib_dir, out4, work, width_map=map4, extra=["--also-out", f"{out2}={tmp_path / 'missing.json'}"])
        )

    # Bad secondary width-map (unknown tensor key) refused before compute
    from fitq.convert import widthmap as wm
    bad_map = tmp_path / "bad_map.json"
    bad_map.write_text(json.dumps({"format": wm.FORMAT, "groups": {"model.layers.99.nope": "fq2"}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        _run_driver(_base_driver_argv(model_dir, calib_dir, out4, tmp_path / "w_badmap", width_map=map4, extra=["--also-out", f"{out2}={bad_map}"]))

    # Pre-existing checkpoint in secondary output folder refused before compute
    existing_sec = tmp_path / "existing_sec"
    existing_sec.mkdir()
    (existing_sec / MANIFEST_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="also-out"):
        _run_driver(_base_driver_argv(model_dir, calib_dir, out4, tmp_path / "w_exist", width_map=map4, extra=["--also-out", f"{existing_sec}={map2}"]))

    # Incompatible CLI combinations refused cleanly
    for bad_flag in (
        ["--record-to", str(tmp_path / "rec")],
        ["--dense-only"],
        ["--pipeline", "1"],
        ["--low-disk-noresume"],
    ):
        av = [tok for tok in _base_driver_argv(model_dir, calib_dir, out4, tmp_path / "w_incompat", width_map=map4, extra=[*bad_flag, "--also-out", f"{out2}={map2}"]) if tok != "--keep-work"]
        with pytest.raises(SystemExit, match="--also-out"):
            _run_driver(av)


def test_multi_output_mid_trunk_and_mid_assembly_crash_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_trellis
) -> None:
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_res")
    calib_dir = _make_calib_dir(tmp_path / "calib_res", rows=4, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)

    # Clean uninterrupted baseline
    base4, base2 = tmp_path / "base4", tmp_path / "base2"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, base4, tmp_path / "w_base", width_map=map4,
            extra=["--also-out", f"{base2}={map2}"],
        )
    )

    # --- Case 1: Mid-trunk crash on layer 1 (after layer 0 commits BOTH primary & secondary) ---
    res4, res2, w_res = tmp_path / "res4", tmp_path / "res2", tmp_path / "w_res"
    orig_qlm = mo.quantise_layer_multi
    tripped = {"once": False}

    def _crash_layer1(**kw):
        if kw["l"] == 1 and not tripped["once"]:
            tripped["once"] = True
            assert (w_res / "layers" / "L000.pt").is_file()
            assert (w_res / "also" / "0" / "layers" / "L000.pt").is_file()
            raise RuntimeError("injected mid-trunk layer-1 crash")
        return orig_qlm(**kw)

    monkeypatch.setattr(mo, "quantise_layer_multi", _crash_layer1)
    with pytest.raises(RuntimeError, match="injected mid-trunk"):
        _run_driver(
            _base_driver_argv(
                model_dir, calib_dir, res4, w_res, width_map=map4,
                extra=["--also-out", f"{res2}={map2}"],
            )
        )
    monkeypatch.setattr(mo, "quantise_layer_multi", orig_qlm)

    # Planted-fault RED control: altering secondary width-map on resume MUST be refused by signature check
    map2_mut = tmp_path / "map_2bpw_mut.json"
    d_mut = json.loads(map2.read_text(encoding="utf-8"))
    d_mut["groups"]["model.layers.1.mlp.experts.2.down"] = "fq3"
    map2_mut.write_text(json.dumps(d_mut), encoding="utf-8")
    with pytest.raises(SystemExit):
        _run_driver(
            _base_driver_argv(
                model_dir, calib_dir, res4, w_res, width_map=map4,
                extra=["--also-out", f"{res2}={map2_mut}"],
            )
        )

    # Simulate partial-commit inconsistency on layer 0 (delete secondary L000.pt and rewind state.next to 0):
    # all_layer_files_exist MUST detect the missing secondary file and re-commit both cleanly!
    (w_res / "also" / "0" / "layers" / "L000.pt").unlink()
    st_doc = json.loads((w_res / "state.json").read_text(encoding="utf-8"))
    st_doc["next"] = 0
    st_doc["parity"] = 0
    (w_res / "state.json").write_text(json.dumps(st_doc), encoding="utf-8")

    # Resume with original args -> finishes both outputs to 0-bit parity!
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, res4, w_res, width_map=map4,
            extra=["--also-out", f"{res2}={map2}"],
        )
    )
    _assert_checkpoints_0bit_identical(base4, res4)
    _assert_checkpoints_0bit_identical(base2, res2)
    verify_target(res4, check_payloads=True)
    verify_target(res2, check_payloads=True)

    # --- Case 2: Mid-assembly crash (primary finishes, crash before secondary assembles) ---
    asm4, asm2, w_asm = tmp_path / "asm4", tmp_path / "asm2", tmp_path / "w_asm"
    from fitq.convert import assembly as fq_asm

    orig_asm = fq_asm.assemble_and_write
    asm_calls: list[Path] = []
    crashed_sec = {"once": False}

    def _crash_sec_asm(**kw):
        f = Path(kw["folder"])
        asm_calls.append(f)
        if f.resolve() == asm2.resolve() and not crashed_sec["once"]:
            crashed_sec["once"] = True
            raise RuntimeError("injected mid-assembly secondary crash")
        return orig_asm(**kw)

    monkeypatch.setattr(fitq_driver, "assemble_and_write", _crash_sec_asm)
    with pytest.raises(RuntimeError, match="injected mid-assembly"):
        _run_driver(
            _base_driver_argv(
                model_dir, calib_dir, asm4, w_asm, width_map=map4,
                extra=["--also-out", f"{asm2}={map2}"],
            )
        )
    assert (asm4 / MANIFEST_NAME).is_file()
    assert not (asm2 / MANIFEST_NAME).is_file()
    st_mid = json.loads((w_asm / "state.json").read_text(encoding="utf-8"))
    assert st_mid["outputs_done"] == [0]

    # Resume: primary MUST be skipped (not re-assembled!), secondary finishes to 0-bit parity
    asm_calls.clear()
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, asm4, w_asm, width_map=map4,
            extra=["--also-out", f"{asm2}={map2}"],
        )
    )
    monkeypatch.setattr(fitq_driver, "assemble_and_write", orig_asm)
    assert [p.resolve() for p in asm_calls] == [asm2.resolve()]
    _assert_checkpoints_0bit_identical(base4, asm4)
    _assert_checkpoints_0bit_identical(base2, asm2)
    verify_target(asm4, check_payloads=True)
    verify_target(asm2, check_payloads=True)


# ----------------------------------------------------------------------------------------------------------------------
# 6. High-level `fitq quantize --also-out` dry-run wiring, plan_signature, and overwrite preflight
# ----------------------------------------------------------------------------------------------------------------------
def test_quantize_also_out_dry_run_plan_and_preflight(tmp_path: Path) -> None:
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_q")
    calib_dir = _make_calib_dir(tmp_path / "calib_q", rows=4, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)
    out4 = tmp_path / "q_out4"
    out2 = tmp_path / "q_out2"
    out3 = tmp_path / "q_out3"

    r = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(model_dir),
            "--calib", str(calib_dir),
            "--width-map", str(map4),
            "--out", str(out4),
            "--also-out", f"{out2}={map2}",
            "--also-out", f"{out3}=fq3",
            "--device", "cpu",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"
    plan = json.loads(r.stdout)

    # also_out entries recorded cleanly
    assert len(plan["also_out"]) == 2
    assert plan["also_out"][0]["kind"] == "width_map"
    assert plan["also_out"][1]["kind"] == "uniform" and plan["also_out"][1]["spec"] == "fq3"

    # convert stage forwards --also-out and auto-enables --allow-split-groups for split expert keys
    conv_argv = next(s for s in plan["stages"] if s["name"] == "convert")["argv"]
    assert "--allow-split-groups" in conv_argv
    also_vals = [conv_argv[i + 1] for i, tok in enumerate(conv_argv) if tok == "--also-out"]
    assert len(also_vals) == 2

    # standalone hout stage strips primary --width-map filter so H_out covers all outputs
    hout_stages = [s for s in plan["stages"] if s["name"] == "hout"]
    for hs in hout_stages:
        assert "--width-map" not in hs["argv"]

    # independent verify stages appended for every secondary output
    stage_names = [s["name"] for s in plan["stages"]]
    assert "verify" in stage_names
    assert "verify_also_0" in stage_names
    assert "verify_also_1" in stage_names

    # plan_signature distinguishes --also-out specs
    a_single = fq_quantize.parser().parse_args([
        "--model", str(model_dir), "--calib", str(calib_dir), "--width-map", str(map4),
        "--out", str(out4), "--device", "cpu",
    ])
    a_multi = fq_quantize.parser().parse_args([
        "--model", str(model_dir), "--calib", str(calib_dir), "--width-map", str(map4),
        "--out", str(out4), "--also-out", f"{out2}={map2}", "--device", "cpu",
    ])
    p_single = fq_quantize.build_plan(a_single)
    p_multi = fq_quantize.build_plan(a_multi)
    assert fq_quantize.plan_signature(p_single) != fq_quantize.plan_signature(p_multi)

    # Preflight refuses pre-existing checkpoint in secondary output dir
    out2.mkdir(parents=True, exist_ok=True)
    (out2 / MANIFEST_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="existing"):
        check_out_overwrite_preflight(p_multi, plan_signature_fn=fq_quantize.plan_signature)


# ----------------------------------------------------------------------------------------------------------------------
# 7. Mixed primary-exact / secondary-packed & plain8 (d=1) + packed (d=16) shared-Cholesky parity
# ----------------------------------------------------------------------------------------------------------------------
def test_multi_output_sec_only_and_plain8_mixed_d1_d16_parity(tmp_path: Path, cpu_trellis) -> None:
    """Exercise secondary-only dense quantization (exact in primary, packed in secondary) and mixed
    plain8 (d=1) + trellis (d=16) on the same dense linear and routed expert sharing one Cholesky."""
    from fitq.convert import widthmap as wm

    model_dir = _make_tiny_moe_ling3(tmp_path / "model_mix")
    calib_dir = _make_calib_dir(tmp_path / "calib_mix", rows=4, seq_len=16)
    ck = Checkpoint(model_dir)
    try:
        units = wm.units(ck)
    finally:
        ck.close()

    g_a: dict[str, str] = {}
    g_b: dict[str, str] = {}
    for u, role in sorted(units.items()):
        if role == "linear_gate":
            g_a[u] = "exact"
            g_b[u] = "exact"
        elif u == "model.layers.0.mlp.down_proj":
            g_a[u] = "exact"   # exact in primary -> secondary-only dense batch!
            g_b[u] = "fq4"
        elif u == "model.layers.1.attention.dense":
            g_a[u] = "8"       # plain8 (d=1) in primary vs fq4 (d=16) in secondary
            g_b[u] = "fq4"
        elif role == "experts":
            e_idx = u.split(".experts.")[1].split(".")[0]
            g_a[u] = "8" if e_idx == "0" else "fq4"   # plain8 (d=1) vs fq2 (d=16) on expert 0
            g_b[u] = "fq2" if e_idx in ("0", "1") else "fq4"
        else:
            g_a[u] = "fq6"
            g_b[u] = "fq6"

    map_a = tmp_path / "map_a.json"
    map_b = tmp_path / "map_b.json"
    map_a.write_text(json.dumps({"format": wm.FORMAT, "groups": g_a}, indent=2), encoding="utf-8")
    map_b.write_text(json.dumps({"format": wm.FORMAT, "groups": g_b}, indent=2), encoding="utf-8")

    solo_a, solo_b = tmp_path / "solo_a", tmp_path / "solo_b"
    mo_a, mo_b = tmp_path / "mo_a", tmp_path / "mo_b"
    _run_driver(_base_driver_argv(model_dir, calib_dir, solo_a, tmp_path / "w_sa", width_map=map_a))
    _run_driver(_base_driver_argv(model_dir, calib_dir, solo_b, tmp_path / "w_sb", width_map=map_b))
    _run_driver(_base_driver_argv(model_dir, calib_dir, mo_a, tmp_path / "w_mo", width_map=map_a, extra=["--also-out", f"{mo_b}={map_b}"]))

    _assert_checkpoints_0bit_identical(solo_a, mo_a)
    _assert_checkpoints_0bit_identical(solo_b, mo_b)
    verify_target(mo_a, check_payloads=True)
    verify_target(mo_b, check_payloads=True)
    with fitq_read(mo_a) as ra, fitq_read(mo_b) as rb:
        assert ra.tensors["model.layers.0.mlp.down_proj.weight"]["kind"] == "exact"
        assert rb.tensors["model.layers.0.mlp.down_proj.weight"]["kind"] == "packed"
        assert ra.tensors["model.layers.1.attention.dense.weight"]["kind"] == "plain8"
        assert rb.tensors["model.layers.1.attention.dense.weight"]["kind"] == "packed"
        assert ra.tensors["model.layers.1.mlp.experts.0.down"]["kind"] == "plain8"
        assert rb.tensors["model.layers.1.mlp.experts.0.down"]["kind"] == "packed"


# ----------------------------------------------------------------------------------------------------------------------
# 8. Real CUDA end-to-end test: compiled CUDA FITQ 2.0 encoder + two-sided H_out + FITQ_ENERGY_PRESERVE_SROW=1
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_multi_output_cuda_real_encoder_4bpw_2bpw_srow_and_twosided(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real GPU end-to-end proof (zero monkeypatching of PMCode._encode):
    1. SharedCholeskyCache.precompute_base_batch on CUDA tensors matches precompute_ldlq/twosided_in.
    2. Real compiled CUDA FITQ 2.0 encoder produces 0-bit standalone parity on BOTH primary 4bpw
       and secondary 2bpw with two-sided H_out + FITQ_ENERGY_PRESERVE_SROW=1, real dedup,
       ||Q||_F == ||W||_F with isolated per-width s_row, and independent fitq verify PASS.
    """
    from fitq.convert import hout as fq_hout
    from fitq.convert.families import load_arch

    # 1. Verify SharedCholeskyCache CUDA batched precomputation + single factorization
    g = torch.Generator(device="cpu").manual_seed(73)
    Hs_cuda = []
    for _ in range(3):
        A = torch.randn(64, 64, generator=g, dtype=torch.float64)
        H = ((A @ A.T) / 64.0 + 0.05 * torch.eye(64, dtype=torch.float64)).float().cuda()
        Hs_cuda.append(H)
    cache = mr.SharedCholeskyCache(0.01)
    cache.precompute_base_batch(Hs_cuda, ["h0", "h1", "h2"], d=16)
    for idx_h, Hc in enumerate(Hs_cuda):
        d1, u1, b1 = cache.get_ldlq(Hc, 16, f"h{idx_h}")
        t_in = cache.get_twosided_in(Hc, 16, f"h{idx_h}")
        assert torch.isfinite(u1).all() and b1 is not None and torch.isfinite(b1).all()
        assert torch.equal(t_in[0], d1) and torch.equal(t_in[1], u1)

    # 2. End-to-end MoE 4bpw + 2bpw on CUDA with real compiled kernels, two-sided H_out, and FITQ_ENERGY_PRESERVE_SROW=1
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_cuda", seed=37, balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib_cuda", rows=96, seq_len=64, seed=107)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)

    hout_dir = tmp_path / "hout_cuda"
    ids = torch.load(calib_dir / "tokens.pt", weights_only=True)
    man_c = json.loads((calib_dir / "manifest.json").read_text(encoding="utf-8"))
    text_rec = {
        "text_id": man_c["text_id"],
        "ids_sha256": man_c["files"]["tokens.pt"]["ids_sha256"],
        "rows": int(ids.shape[0]),
        "base_ids_sha256": man_c["files"]["tokens.pt"]["ids_sha256"],
    }
    arch_h = load_arch(model_dir, device="cuda", dtype=torch.bfloat16)
    fq_hout.build(arch_h, ids, hout_dir, seed=0, text=text_rec, experts="off", log=lambda *_: None)
    del arch_h
    torch.cuda.empty_cache()

    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "1")
    solo4, solo2 = tmp_path / "cuda_solo4", tmp_path / "cuda_solo2"
    mo4, mo2, mo_work = tmp_path / "cuda_mo4", tmp_path / "cuda_mo2", tmp_path / "w_cuda_mo"
    common_kw = dict(rounding="twosided", calib_bs=32, device="cuda")

    _run_driver(_base_driver_argv(model_dir, calib_dir, solo4, tmp_path / "w_csolo4", width_map=map4, extra=["--hout", str(hout_dir)], **common_kw))
    _run_driver(_base_driver_argv(model_dir, calib_dir, solo2, tmp_path / "w_csolo2", width_map=map2, extra=["--hout", str(hout_dir)], **common_kw))
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, mo4, mo_work, width_map=map4,
            extra=["--hout", str(hout_dir), "--also-out", f"{mo2}={map2}"],
            **common_kw,
        )
    )

    # Exact 0-bit parity on GPU for BOTH primary 4bpw and secondary 2bpw!
    _assert_checkpoints_0bit_identical(solo4, mo4)
    _assert_checkpoints_0bit_identical(solo2, mo2)
    verify_target(mo4, check_payloads=True)
    verify_target(mo2, check_payloads=True)

    run_doc = json.loads((mo_work / "run.json").read_text(encoding="utf-8"))
    dedup = run_doc["multi_output"]["dedup"]
    assert dedup["dense_reused"] >= 14, f"expected CUDA dense dedup >= 14, got {dedup}"
    assert dedup["experts_reused"] >= 2, f"expected CUDA expert dedup >= 2, got {dedup}"

    # Verify activation-weighted energy preservation (gamma_H) and per-width s_row isolation on real CUDA outputs
    ck = Checkpoint(model_dir)
    try:
        with fitq_read(mo4) as r4, fitq_read(mo2) as r2:
            for e_idx in (1, 2, 3):
                tname = f"model.layers.1.mlp.experts.{e_idx}.down"
                W = ck.get(f"model.layers.1.mlp.experts.{e_idx}.down_proj.weight").float()
                Q4 = r4.weight(tname).float()
                Q2 = r2.weight(tname).float()
                assert abs(float(Q4.norm() / W.norm()) - 1.0) < 0.05, f"CUDA primary {tname} norm drift"
                assert abs(float(Q2.norm() / W.norm()) - 1.0) < 0.05, f"CUDA secondary {tname} norm drift"
                assert not torch.equal(r4.packed(tname)["s_row"], r2.packed(tname)["s_row"])
    finally:
        ck.close()


# ----------------------------------------------------------------------------------------------------------------------
# 9. Shared MTP with recon_guard protected:exact & default write_procs=None resume regressions
# ----------------------------------------------------------------------------------------------------------------------
def _make_tiny_moe_ling3_with_mtp(root: Path, *, seed: int = 13) -> Path:
    """Extend ``_make_tiny_moe_ling3`` with a layer-2 MTP block whose ``eh_proj.weight`` trips recon_guard."""
    from safetensors.torch import load_file

    from fitq.convert.layer import unrotate_weight
    from fitq.format.hadamard import Rotations

    _make_tiny_moe_ling3(root, seed=seed)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    tc["num_nextn_predict_layers"] = 1
    tc["expert_swiglu_limit_list"] = [0, 0.25, 0.25]
    tc["share_expert_swiglu_limit_list"] = [0, 0.25, 0.25]
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    c = SimpleNamespace(**tc)
    rng = torch.Generator().manual_seed(seed + 101)
    tensors = load_file(str(root / "model.safetensors"))
    prefix = "model.layers.2."
    with torch.device("meta"):
        layer = LingLayer(c, 2)
    for name, p in layer.named_parameters():
        w = torch.randn(p.shape, generator=rng) / 10.0
        if "norm" in name:
            w = torch.ones(p.shape, dtype=torch.float32)
        elif name == "eh_proj.weight":
            # Adversarial joining weight whose RHT-rotated representation has a single spike per row
            # (high crest factor), organically triggering recon_guard (> 1% wmse at fq6) -> exact.
            d = int(c.hidden_size)
            rots = Rotations(0, "cpu", 1024, 128)
            u_rot = rots.get("MTP.in.eh_proj", 2 * d)
            v_rot = rots.get("MTP.out.eh_proj", d)
            w_rot = 0.05 * torch.randn(d, 2 * d, generator=rng)
            w_rot[:, 0] = 3.0
            w = unrotate_weight(w_rot, u_rot, v_rot).float()
        is_fp32 = name in ("attention.A_log", "attention.dt_bias", "mlp.gate.expert_bias")
        w_out = w.to(torch.float32 if is_fp32 else torch.bfloat16).contiguous()
        if name.startswith("mlp.experts."):
            for e, expert in enumerate(w_out):
                if name.endswith("gate_up_proj"):
                    gate, up = expert.chunk(2)
                    tensors[prefix + f"mlp.experts.{e}.gate_proj.weight"] = gate.clone().contiguous()
                    tensors[prefix + f"mlp.experts.{e}.up_proj.weight"] = up.clone().contiguous()
                else:
                    tensors[prefix + f"mlp.experts.{e}.down_proj.weight"] = expert.clone().contiguous()
        else:
            tensors[prefix + name] = w_out
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_ling3_mtp2_settings(root: Path) -> Path:
    """Copy ling3.json with drafting rules moved from layer 72 to layer 2 for the 2-layer synthetic model."""
    src = Path(__file__).resolve().parents[1] / "fitq" / "format" / "models" / "ling3.json"
    doc = json.loads(src.read_text(encoding="utf-8"))
    for r in doc["roles"]:
        r["match"] = r["match"].replace("layers\\.72\\.", "layers\\.2\\.")
    doc["architecture"]["drafting"]["prefix"] = "model.layers.2."
    doc["architecture"]["drafting"]["marker"] = "model.layers.2.eh_proj.weight"
    out = root / "ling3_mtp2.json"
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out


def test_multi_output_shared_mtp_recon_guard_exact_and_stats_propagation(
    tmp_path: Path, cpu_trellis
) -> None:
    """Shared MTP.pt with a recon_guard protected:exact tensor (e.g. eh_proj) must propagate MTP stats
    into secondary assembly so secondary writes the exact tensor cleanly and matches standalone 0-bit."""
    from fitq.convert.settings import for_model

    model_dir = _make_tiny_moe_ling3_with_mtp(tmp_path / "model_mtp")
    settings_path = _make_ling3_mtp2_settings(tmp_path)
    for_model(model_dir, str(settings_path))
    calib_dir = _make_calib_dir(tmp_path / "calib_mtp", rows=4, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)

    mtp_extra = [
        "--model-settings", str(settings_path),
        "--mtp", "fq6",
    ]
    solo4, solo2 = tmp_path / "solo4_mtp", tmp_path / "solo2_mtp"
    _run_driver(_base_driver_argv(model_dir, calib_dir, solo4, tmp_path / "w_s4", width_map=map4, extra=mtp_extra))
    _run_driver(_base_driver_argv(model_dir, calib_dir, solo2, tmp_path / "w_s2", width_map=map2, extra=mtp_extra))

    # Sanity: standalone genuinely triggered recon_guard -> protected:exact on model.layers.2.eh_proj
    eh_unit = "model.layers.2.eh_proj"
    eh_key = eh_unit + ".weight"
    solo4_stats = json.loads((solo4 / "fitq_stats.json").read_text(encoding="utf-8"))["stats"]
    assert solo4_stats[eh_unit]["protected"] == "exact"
    assert solo4_stats[eh_unit]["protect_why"] == "recon_guard"

    # Multi-output single pass sharing MTP.pt across primary + secondary
    mo4, mo2, mo_work = tmp_path / "mo4_mtp", tmp_path / "mo2_mtp", tmp_path / "w_mo_mtp"
    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, mo4, mo_work, width_map=map4,
            extra=[*mtp_extra, "--also-out", f"{mo2}={map2}"],
        )
    )

    _assert_checkpoints_0bit_identical(solo4, mo4)
    _assert_checkpoints_0bit_identical(solo2, mo2)
    verify_target(mo4, check_payloads=True)
    verify_target(mo2, check_payloads=True)

    with fitq_read(mo4) as r4, fitq_read(mo2) as r2:
        assert r4.tensors[eh_key]["kind"] == "exact"
        assert r2.tensors[eh_key]["kind"] == "exact"
        assert torch.equal(r4.weight(eh_key), r2.weight(eh_key))

    mo4_stats = json.loads((mo4 / "fitq_stats.json").read_text(encoding="utf-8"))["stats"]
    mo2_stats = json.loads((mo2 / "fitq_stats.json").read_text(encoding="utf-8"))["stats"]
    mtp_keys_primary = {k for k in mo4_stats if k.startswith("model.layers.2.")}
    mtp_keys_secondary = {k for k in mo2_stats if k.startswith("model.layers.2.")}
    assert mtp_keys_primary and mtp_keys_secondary == mtp_keys_primary
    assert mo2_stats[eh_unit]["protected"] == "exact"
    assert mo2_stats[eh_unit]["protect_why"] == "recon_guard"

    # Direct helper check: prefers primary state['stats'] without touching disk, falls back to MTP.pt
    # when state['stats'] lacks MTP entries, and returns {} when shared_mtp is empty.
    st_stub = SimpleNamespace(drafting={"prefix": "model.layers.2."})
    mtp_path = mo_work / "layers" / "MTP.pt"
    assert mo._shared_mtp_stats({"stats": {eh_unit: {"protected": "exact"}}}, st_stub, []) == {}
    from_state = mo._shared_mtp_stats(
        {"stats": {eh_unit: {"protected": "exact"}, "model.layers.0.mlp.down_proj": {"wmse": 0.001}}},
        st_stub,
        [tmp_path / "nonexistent_MTP.pt"],
    )
    assert list(from_state.keys()) == [eh_unit]
    from_disk = mo._shared_mtp_stats({"stats": {}}, st_stub, [mtp_path])
    assert set(from_disk.keys()) == mtp_keys_primary
    assert from_disk[eh_unit]["protected"] == "exact"

    # Resume fallback check: even if state.json lost MTP keys in state['stats'] (or primary is already
    # done), secondary recovers MTP stats from MTP.pt and still assembles cleanly.
    import shutil

    shutil.rmtree(mo2)
    st_doc = json.loads((mo_work / "state.json").read_text(encoding="utf-8"))
    st_doc["outputs_done"] = [0]
    st_doc["stats"] = {k: v for k, v in st_doc["stats"].items() if not k.startswith("model.layers.2.")}
    st_doc["also"][0]["stats"] = {k: v for k, v in st_doc["also"][0]["stats"].items() if not k.startswith("model.layers.2.")}
    (mo_work / "state.json").write_text(json.dumps(st_doc), encoding="utf-8")

    _run_driver(
        _base_driver_argv(
            model_dir, calib_dir, mo4, mo_work, width_map=map4,
            extra=[*mtp_extra, "--also-out", f"{mo2}={map2}"],
        )
    )
    _assert_checkpoints_0bit_identical(solo2, mo2)
    verify_target(mo2, check_payloads=True)

    # Planted-fault negative control: stripping protected:exact from BOTH state['stats'] and MTP.pt['stats']
    # must still fail closed with RuntimeError(... was not written).
    shutil.rmtree(mo2)
    saved_mtp = torch.load(mtp_path, map_location="cpu", weights_only=False)
    saved_mtp["stats"].pop(eh_unit, None)
    torch.save(saved_mtp, mtp_path)
    st_doc = json.loads((mo_work / "state.json").read_text(encoding="utf-8"))
    st_doc["outputs_done"] = [0]
    st_doc["stats"].pop(eh_unit, None)
    st_doc["also"][0]["stats"].pop(eh_unit, None)
    (mo_work / "state.json").write_text(json.dumps(st_doc), encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"eh_proj\.weight.*was not written"):
        _run_driver(
            _base_driver_argv(
                model_dir, calib_dir, mo4, mo_work, width_map=map4,
                extra=[*mtp_extra, "--also-out", f"{mo2}={map2}"],
            )
        )


def test_multi_output_default_write_procs_none_writes_run_json_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_trellis
) -> None:
    """Omitting --write-procs (default None) must not raise TypeError writing work/run.json when
    resuming after primary is already done (a.write_procs stays None) or when all outputs are done."""
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_wp")
    calib_dir = _make_calib_dir(tmp_path / "calib_wp", rows=4, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)

    out4, out2, work = tmp_path / "wp_out4", tmp_path / "wp_out2", tmp_path / "w_wp"

    def _argv_default_write_procs() -> list[str]:
        raw = _base_driver_argv(
            model_dir, calib_dir, out4, work, width_map=map4,
            extra=["--also-out", f"{out2}={map2}"],
        )
        # Drop explicit --write-procs 1 so argparse leaves a.write_procs == None (default).
        idx = raw.index("--write-procs")
        return raw[:idx] + raw[idx + 2 :]

    from fitq.convert import assembly as fq_asm

    orig_asm = fq_asm.assemble_and_write
    crashed_sec = {"once": False}

    def _crash_before_sec(**kw):
        if Path(kw["folder"]).resolve() == out2.resolve() and not crashed_sec["once"]:
            crashed_sec["once"] = True
            raise RuntimeError("injected crash before secondary assembly")
        return orig_asm(**kw)

    monkeypatch.setattr(fitq_driver, "assemble_and_write", _crash_before_sec)
    with pytest.raises(RuntimeError, match="injected crash before secondary assembly"):
        _run_driver(_argv_default_write_procs())
    monkeypatch.setattr(fitq_driver, "assemble_and_write", orig_asm)

    assert (out4 / MANIFEST_NAME).is_file()
    assert not (out2 / MANIFEST_NAME).is_file()
    assert json.loads((work / "state.json").read_text(encoding="utf-8"))["outputs_done"] == [0]

    # Case 1: Resume with default write_procs=None while primary (0) is already done and secondary (1) runs.
    # Primary assemble_fn is skipped so a.write_procs remains None; sec.args.write_procs resolves cleanly.
    _run_driver(_argv_default_write_procs())

    run_doc = json.loads((work / "run.json").read_text(encoding="utf-8"))
    assert isinstance(run_doc["write_procs"], int) and run_doc["write_procs"] >= 1
    if run_doc["write_procs"] > 1:
        assert isinstance(run_doc["write_threads"], int) and run_doc["write_threads"] >= 1
    else:
        assert run_doc["write_threads"] is None
    verify_target(out4, check_payloads=True)
    verify_target(out2, check_payloads=True)

    # Case 2: Resume when ALL outputs [0, 1] are already done with default write_procs=None so
    # neither primary nor secondary runs assemble_fn (all write_procs remain None).
    (work / "run.json").unlink()
    _run_driver(_argv_default_write_procs())
    run_doc_all_done = json.loads((work / "run.json").read_text(encoding="utf-8"))
    assert run_doc_all_done["write_procs"] is None
    assert run_doc_all_done["write_threads"] is None


def test_quantize_also_out_preserves_multi_gpu_lead_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-GPU fitq quantize with --also-out must keep lead+workers across all GPUs (not downgrade to 1-GPU)."""
    model_dir = _make_tiny_moe_ling3(tmp_path / "model_mg")
    calib_dir = _make_calib_dir(tmp_path / "calib_mg", rows=4, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)
    out4, out2 = tmp_path / "mg_out4", tmp_path / "mg_out2"

    monkeypatch.setattr(fq_quantize, "parse_gpus", lambda spec: ["0", "1"])
    monkeypatch.setattr(fq_quantize, "_query_gpu_total_vram_bytes", lambda gpus: [24 * (1 << 30)] * len(gpus))
    a = fq_quantize.parser().parse_args([
        "--model", str(model_dir), "--calib", str(calib_dir), "--width-map", str(map4),
        "--out", str(out4), "--also-out", f"{out2}={map2}", "--gpus", "0,1",
    ])
    plan = fq_quantize.build_plan(a)
    conv = next(s for s in plan["stages"] if s["name"] == "convert")
    mg = conv.get("multi_gpu")
    assert isinstance(mg, dict), f"expected multi_gpu convert stage, got: {conv}"
    assert mg["mode"] == "moe_lead_workers"
    assert mg["gpus"] == ["0", "1"]
    assert "--also-out" in mg["lead"]["argv"]
    assert "--pipeline" not in mg["lead"]["argv"]
    assert "--expert-workers" in mg["lead"]["argv"]
    assert len(mg["workers"]) == 1
    assert "--also-out" in mg["workers"][0]["argv"]
    assert "--worker" in mg["workers"][0]["argv"]


def test_multi_output_expert_workers_lead_plus_worker_0bit_parity(tmp_path: Path, cpu_trellis) -> None:
    """Real 2-process (--expert-workers lead + --worker) --also-out MoE run must match 1-process 0-bit exactly."""
    import os as _os
    import time as _time

    model_dir = _make_tiny_moe_ling3(tmp_path / "model_mw")
    calib_dir = _make_calib_dir(tmp_path / "calib_mw", rows=4, seq_len=16)
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model_dir)

    # 1. Single-process reference (--tap-chunk 2 auto-aligns expert_chunk=2 -> 2 chunks over 4 experts)
    ref4, ref2, w_ref = tmp_path / "ref4", tmp_path / "ref2", tmp_path / "w_ref"
    _run_driver(_base_driver_argv(
        model_dir, calib_dir, ref4, w_ref, width_map=map4,
        extra=["--tap-chunk", "2", "--also-out", f"{ref2}={map2}"],
    ))

    # 2. 2-process multi-worker (--expert-workers + --worker, --capture-shards 2)
    mg4, mg2, w_mg = tmp_path / "mg4", tmp_path / "mg2", tmp_path / "w_mg"
    base_av = _base_driver_argv(
        model_dir, calib_dir, mg4, w_mg, width_map=map4,
        extra=[
            "--tap-chunk", "2",
            "--capture-shards", "2",
            "--lead-claim-idle-min", "0", "--lead-claim-grace-min", "0",
            "--also-out", f"{mg2}={map2}",
        ],
    )
    repo_root = str(Path(__file__).resolve().parents[1])
    cur_pp = _os.environ.get("PYTHONPATH", "")
    env = {
        **_os.environ,
        "PYTHONPATH": f"{repo_root}:{cur_pp}" if cur_pp else repo_root,
        "FITQ_CPU_TRELLIS_TEST": "1",
    }
    # Run lead & worker in subprocesses using our real driver CLI entry point (cpu_trellis patch via helper script).
    helper = tmp_path / "run_driver_cpu.py"
    helper.write_text(
        "import sys\n"
        "from fitq.convert.enc.pmvit import PMCode\n"
        "from fitq.convert import driver\n"
        "from tests.test_multi_output_convert import _cpu_fitq2_encode\n"
        "orig = PMCode._encode\n"
        "def _disp(self, X, keep=None, info=None, out_dec=None):\n"
        "    return _cpu_fitq2_encode(self, X, keep=keep, info=info, out_dec=out_dec) if (not X.is_cuda and not X.is_mps) else orig(self, X, keep, info, out_dec)\n"
        "PMCode._encode = _disp\n"
        "driver.main(sys.argv[1:])\n",
        encoding="utf-8",
    )
    lead_p = subprocess.Popen(
        [sys.executable, str(helper), *base_av, "--expert-workers"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    work_p = None
    try:
        # Wait for lead to initialize state.json before starting worker (same as fitq quantize orchestrator).
        deadline = _time.time() + 30.0
        while not (w_mg / "state.json").is_file() and _time.time() < deadline and lead_p.poll() is None:
            _time.sleep(0.1)
        work_p = subprocess.Popen(
            [sys.executable, str(helper), *base_av, "--worker"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        )
        lead_out, lead_err = lead_p.communicate(timeout=180)
        if lead_p.returncode != 0:
            work_p.terminate()
            w_out, w_err = work_p.communicate(timeout=15)
            raise AssertionError(
                f"lead rc={lead_p.returncode}\nLEAD STDOUT:\n{lead_out}\nLEAD STDERR:\n{lead_err}\n"
                f"WORK STDOUT:\n{w_out}\nWORK STDERR:\n{w_err}"
            )
        work_out, work_err = work_p.communicate(timeout=60)
    finally:
        if lead_p.poll() is None:
            lead_p.kill()
        if work_p is not None and work_p.poll() is None:
            work_p.kill()
    assert work_p.returncode == 0, f"worker rc={work_p.returncode}\nSTDOUT:\n{work_out}\nSTDERR:\n{work_err}"

    verify_target(mg4, check_payloads=True)
    verify_target(mg2, check_payloads=True)
    _assert_checkpoints_0bit_identical(ref4, mg4)
    _assert_checkpoints_0bit_identical(ref2, mg2)


def test_shared_cholesky_cache_no_stale_id_reuse_after_delete() -> None:
    """Deleting a cached Hessian tensor must never return its stale factor to a new tensor reusing id()."""
    g = torch.Generator().manual_seed(123)
    cache = mr.SharedCholeskyCache(0.01)

    def _spd(n: int, scale: float) -> torch.Tensor:
        A = torch.randn(n, n, generator=g, dtype=torch.float64)
        return (A @ A.T) / float(n) + scale * torch.eye(n, dtype=torch.float64)

    # Same-shape and mismatched-shape allocations after del Hop (matching round_dense_multi two-sided batch loop).
    for idx, (n, scale) in enumerate([(32, 0.1), (32, 5.0), (64, 0.2), (32, 2.5), (48, 0.5), (64, 8.0)]):
        Hop = _spd(n, scale)
        got = cache.get_out_chol(Hop, f"hop_{idx}")
        ref = fq_rounding.hinv_chol(Hop, f"ref_{idx}", out_dtype=torch.float32)
        assert tuple(got.shape) == (n, n), f"stale shape mismatch at idx={idx}: {tuple(got.shape)} vs {(n, n)}"
        assert torch.equal(got, ref), f"stale factor reused at idx={idx} (same-shape silent corruption)"
        # Calling again while Hop is still alive hits cache.
        assert cache.get_out_chol(Hop, f"hop_{idx}_hit") is got
        del Hop
        assert len(cache._out_chol) == 0 and len(cache._refs) == 0

    # Same protection for input Hessian cache (_base / get_ldlq / get_twosided_in).
    for idx, (n, scale) in enumerate([(32, 0.1), (32, 4.0), (64, 0.2), (32, 9.0)]):
        H = _spd(n, scale).float()
        dead_g, u_g, ub_g = cache.get_ldlq(H, 16, f"h_{idx}")
        dead_r, u_r, ub_r = fq_rounding.precompute_ldlq(H, 0.01, d=16, what=f"href_{idx}")
        assert tuple(u_g.shape) == (n, n)
        assert torch.equal(dead_g, dead_r) and torch.equal(u_g, u_r) and torch.equal(ub_g, ub_r)
        del H
        assert len(cache._base) == 0 and len(cache._ubinv) == 0 and len(cache._refs) == 0

    cache.clear()
    assert not hasattr(cache, "_finalizers")
    assert (
        len(cache._refs) == 0
        and len(cache._base) == 0
        and len(cache._ubinv) == 0
        and len(cache._two_in) == 0
        and len(cache._out_chol) == 0
    )


def test_shared_cholesky_cache_gc_without_clear_while_hessians_alive() -> None:
    """Dropping SharedCholeskyCache without clear() must release the cache and its cached tensors even while H lives."""
    g = torch.Generator().manual_seed(456)

    def _spd(n: int, scale: float) -> torch.Tensor:
        A = torch.randn(n, n, generator=g, dtype=torch.float64)
        return (A @ A.T) / float(n) + scale * torch.eye(n, dtype=torch.float64)

    H = _spd(32, 0.25).float()
    Hop = _spd(32, 0.5)
    cache = mr.SharedCholeskyCache(0.01)

    dead, U, ubinv = cache.get_ldlq(H, 16, "h_in")
    two_in = cache.get_twosided_in(H, 16, "h_two")
    Uo = cache.get_out_chol(Hop, "h_out")

    cache_w = weakref.ref(cache)
    u_w = weakref.ref(U)
    ubinv_w = weakref.ref(ubinv)
    two_w = weakref.ref(two_in[2])
    uo_w = weakref.ref(Uo)
    del dead, U, ubinv, two_in, Uo

    assert cache_w() is cache
    assert u_w() is not None and ubinv_w() is not None and two_w() is not None and uo_w() is not None

    # Drop cache without calling clear() while tracked H and Hop are still alive.
    del cache
    assert cache_w() is None
    gc.collect()
    assert cache_w() is None
    assert u_w() is None and ubinv_w() is None and two_w() is None and uo_w() is None
    assert tuple(H.shape) == (32, 32) and tuple(Hop.shape) == (32, 32)

    # Freeing H/Hop after the cache is already gone must be a no-op.
    del H, Hop
    gc.collect()

    # While a cache stays alive, freeing one tracked Hessian evicts only its entries and releases its cached factors,
    # and a stale weakref callback guard never evicts a live entry.
    H_keep = _spd(32, 0.3).float()
    H_drop = _spd(32, 0.7).float()
    cache2 = mr.SharedCholeskyCache(0.01)
    _, U_keep, _ = cache2.get_ldlq(H_keep, 16, "keep")
    _, U_drop, ub_drop = cache2.get_ldlq(H_drop, 16, "drop")
    two_drop = cache2.get_twosided_in(H_drop, 16, "drop_two")
    u_drop_w = weakref.ref(U_drop)
    ub_drop_w = weakref.ref(ub_drop)
    two_drop_w = weakref.ref(two_drop[2])
    del U_drop, ub_drop, two_drop

    stale_ref = weakref.ref(H_drop)
    cache2._evict_tid(id(H_keep), stale_ref)
    assert id(H_keep) in cache2._base and id(H_keep) in cache2._refs

    del H_drop, stale_ref
    gc.collect()
    assert u_drop_w() is None and ub_drop_w() is None and two_drop_w() is None
    assert len(cache2._refs) == 1 and id(H_keep) in cache2._refs
    assert cache2.get_ldlq(H_keep, 16, "keep_hit")[1] is U_keep

    cache2.clear()
    assert len(cache2._refs) == 0 and len(cache2._base) == 0
    del U_keep, H_keep
    gc.collect()
