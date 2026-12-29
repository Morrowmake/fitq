# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for fitq heal guard damped fallback, --alpha/--alpha-candidates, and per-eval checkpoints."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from safetensors import safe_open

from fitq.heal.engine import HealConfig, train_srow_healing

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockGuardHealer:
    def __init__(self, *, guard_coeff: float) -> None:
        self.device = torch.device("cpu")
        self.p = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.guard_coeff = float(guard_coeff)

    def reset_to_b0(self) -> None:
        with torch.no_grad():
            self.p.zero_()

    def srow_parameters(self):
        return [self.p]

    def clamp_scales(self) -> None:
        pass

    def snapshot_state(self):
        return {"p": self.p.detach().clone()}

    def load_snapshot(self, snap, alpha: float = 1.0) -> None:
        with torch.no_grad():
            self.p.copy_(snap["p"] * float(alpha))

    def audit_delta(self):
        d = float(self.p.detach().abs().mean().item())
        return {"rms_rel_delta": d, "max_rel_delta": d}

    def export_all_scales_fp32(self):
        return {"layer0.weight": (1.0 + self.p.detach().clone()).contiguous()}

    def forward_backward_microbatch(self, mb_rows, train_cache, *, total_step_tokens, sign, logit_chunk):
        loss = (self.p - 0.10).pow(2).sum() * sign
        loss.backward()
        return float(loss.item()) * len(mb_rows), len(mb_rows)

    def eval_val(self, cache, *, eval_bs, logit_chunk):
        x = float(self.p.detach().mean().item())
        if cache.get("kind") == "guard":
            # Quadratic guard drift: coeff=1.2 -> +1.2% at x=0.10 (>0.5% REJECT), +0.3% at x=0.05 (<=0.5% OK)
            kl = 0.040 * (1.0 + self.guard_coeff * (x ** 2))
        else:
            kl = 0.050 - 0.10 * min(x, 0.10)
        return {"overall_kl": kl, "domain_macro_kl": kl}


def test_guard_damped_fallback_and_eval_ckpt_save(tmp_path: Path):
    """Damped fallback rescues a safe alpha < 1.0 when alpha=1.0 fails the guard, and saves eval snapshots."""
    tr_cache = {"ids": torch.zeros((4, 8), dtype=torch.long), "score_mask": torch.ones((4, 8), dtype=torch.bool)}
    p_val, g_val = {"kind": "personal"}, {"kind": "guard"}
    cfg = HealConfig(steps=4, batch_rows=2, lr_max=0.08, lr_min=0.04, warmup_steps=1, eval_every=2, seed=7)

    # Rescuable case: alpha=1.0 fails +0.5% guard (+1.2%), alpha=0.5 passes (+0.3%)
    h = _MockGuardHealer(guard_coeff=1.2)
    b0 = h.eval_val(p_val, eval_bs=1, logit_chunk=64)
    ck_dir = tmp_path / "eval_ckpts"
    summary, snap = train_srow_healing(
        h, tr_cache, p_val, b0,
        cfg=cfg, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
        eval_ckpt_dir=ck_dir,
    )
    assert summary["guard_rejected_steps"] >= 1
    assert summary["best_step"] > 0
    assert summary["best_alpha"] < 1.0
    assert summary["guard_rejected"] is False
    assert summary["best_val_kl"] < summary["b0_val_kl"]
    assert float(snap["p"].mean().item()) > 0.01

    ck2, ck4 = ck_dir / "eval_step_002.safetensors", ck_dir / "eval_step_004.safetensors"
    assert ck2.is_file() and ck4.is_file()
    with safe_open(str(ck4), framework="pt", device="cpu") as f:
        assert "layer0.weight" in f.keys()
        assert f.metadata()["step"] == "4"

    # Planted fault: severe guard regression fails even at alpha=0.25 -> MUST revert cleanly to B0
    h_bad = _MockGuardHealer(guard_coeff=20.0)
    b0_bad = h_bad.eval_val(p_val, eval_bs=1, logit_chunk=64)
    sum_bad, snap_bad = train_srow_healing(
        h_bad, tr_cache, p_val, b0_bad,
        cfg=cfg, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
    )
    assert sum_bad["best_step"] == 0
    assert sum_bad["best_alpha"] == 0.0
    assert sum_bad["guard_rejected"] is True
    assert abs(float(snap_bad["p"].mean().item())) < 1e-9


def test_explicit_alpha_075_excludes_1_0():
    """Passing alpha_candidates=(0.75,) selects alpha=0.75 even when alpha=1.0 passes guard with lower val_kl."""
    tr_cache = {"ids": torch.zeros((4, 8), dtype=torch.long), "score_mask": torch.ones((4, 8), dtype=torch.bool)}
    p_val, g_val = {"kind": "personal"}, {"kind": "guard"}
    cfg = HealConfig(
        steps=4, batch_rows=2, lr_max=0.08, lr_min=0.04, warmup_steps=1,
        eval_every=2, seed=7, alpha_candidates=(0.75,),
    )
    h = _MockGuardHealer(guard_coeff=0.01)
    b0 = h.eval_val(p_val, eval_bs=1, logit_chunk=64)
    summary, _snap = train_srow_healing(
        h, tr_cache, p_val, b0,
        cfg=cfg, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=1.5,
    )
    assert summary["best_step"] > 0
    assert summary["best_alpha"] == 0.75
    assert "1.0" not in summary["alpha_sweep"]
    assert "0.75" in summary["alpha_sweep"]


def test_cli_alpha_flag_dry_run_and_invalid_values(tmp_path: Path):
    """CLI --alpha parses valid lists in (0, 1] and rejects invalid values loudly."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = ""

    ok = subprocess.run(
        [sys.executable, "-m", "fitq", "heal", str(tmp_path / "o"), str(tmp_path / "q"), "--alpha", "0.75,0.5", "--dry-run"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["alpha_candidates"] == [0.75, 0.5]

    for bad_val in ("0", "1.5", "not_a_float"):
        bad = subprocess.run(
            [sys.executable, "-m", "fitq", "heal", str(tmp_path / "o"), str(tmp_path / "q"), "--alpha", bad_val, "--dry-run"],
            capture_output=True, text=True, env=env, timeout=30,
        )
        assert bad.returncode == 2


def test_explicit_alpha_guard_fallback_stays_bounded():
    """Explicit --alpha values must not silently append (0.5, 0.25) outside the requested list during guard fallback."""
    tr_cache = {"ids": torch.zeros((4, 8), dtype=torch.long), "score_mask": torch.ones((4, 8), dtype=torch.bool)}
    p_val, g_val = {"kind": "personal"}, {"kind": "guard"}

    # 1) Explicit --alpha 0.75 when 0.75 fails guard (+1.04% > 0.5%) while 0.5 (+0.46%) would pass: MUST revert to B0.
    cfg_075 = HealConfig(
        steps=4, batch_rows=2, lr_max=0.08, lr_min=0.04, warmup_steps=1,
        eval_every=2, seed=7, alpha_candidates=(0.75,),
    )
    h1 = _MockGuardHealer(guard_coeff=1.0)
    b0_1 = h1.eval_val(p_val, eval_bs=1, logit_chunk=64)
    sum1, snap1 = train_srow_healing(
        h1, tr_cache, p_val, b0_1,
        cfg=cfg_075, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
    )
    assert sum1["best_step"] == 0
    assert sum1["best_alpha"] == 0.0
    assert sum1["guard_rejected"] is True
    assert set(sum1["alpha_sweep"].keys()) == {"0.75"}
    assert "0.5" not in sum1["alpha_sweep"] and "0.25" not in sum1["alpha_sweep"]
    assert abs(float(snap1["p"].mean().item())) < 1e-9

    # 2) Explicit --alpha 0.75 when 1.0 fails guard (+0.74% > 0.5%) and 0.75 passes (+0.42% <= 0.5%): rescues at 0.75 only.
    h2 = _MockGuardHealer(guard_coeff=0.40)
    b0_2 = h2.eval_val(p_val, eval_bs=1, logit_chunk=64)
    sum2, _snap2 = train_srow_healing(
        h2, tr_cache, p_val, b0_2,
        cfg=cfg_075, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
    )
    assert sum2["best_step"] > 0
    assert sum2["best_alpha"] == 0.75
    assert sum2["guard_rejected"] is False
    assert set(sum2["alpha_sweep"].keys()) == {"0.75"}

    # 3) Explicit --alpha 1.0,0.75,0.5 must NOT append 0.25, whereas default omitted --alpha DOES append 0.25.
    cfg_explicit_def = HealConfig(
        steps=4, batch_rows=2, lr_max=0.08, lr_min=0.04, warmup_steps=1,
        eval_every=2, seed=7, alpha_candidates=(1.0, 0.75, 0.5), alpha_candidates_explicit=True,
    )
    h3 = _MockGuardHealer(guard_coeff=3.0)  # 0.5 -> +0.75% REJECT, 0.25 -> +0.1875% OK
    b0_3 = h3.eval_val(p_val, eval_bs=1, logit_chunk=64)
    sum3, _snap3 = train_srow_healing(
        h3, tr_cache, p_val, b0_3,
        cfg=cfg_explicit_def, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
    )
    assert sum3["best_step"] == 0
    assert sum3["guard_rejected"] is True
    assert "0.25" not in sum3["alpha_sweep"]

    cfg_default = HealConfig(
        steps=4, batch_rows=2, lr_max=0.08, lr_min=0.04, warmup_steps=1,
        eval_every=2, seed=7,
    )
    h4 = _MockGuardHealer(guard_coeff=3.0)
    b0_4 = h4.eval_val(p_val, eval_bs=1, logit_chunk=64)
    sum4, _snap4 = train_srow_healing(
        h4, tr_cache, p_val, b0_4,
        cfg=cfg_default, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
    )
    assert sum4["best_step"] > 0
    assert sum4["best_alpha"] == 0.25
    assert sum4["guard_rejected"] is False
    assert "0.25" in sum4["alpha_sweep"]


def test_multi_gpu_wires_eval_ckpt_dir():
    """fitq.heal.multi_gpu must pass eval_ckpt_dir=work_p / 'eval_ckpts' to train_srow_healing."""
    import ast
    import inspect
    from fitq.heal import multi_gpu

    tree = ast.parse(inspect.getsource(multi_gpu))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "train_srow_healing"
    ]
    assert len(calls) == 1
    kw_map = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords if kw.arg is not None}
    assert "eval_ckpt_dir" in kw_map
    assert "eval_ckpts" in kw_map["eval_ckpt_dir"]
