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
