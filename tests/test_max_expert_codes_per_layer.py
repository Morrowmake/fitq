# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for exact per-layer routed-expert code subset cap (--max-expert-codes / max_expert_codes_per_layer)."""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from fitq import plan as fq_plan
from fitq import quantize as fq_quantize
from fitq.budget import automap, global_alloc
from fitq.budget.inspect_model import AllocUnit


def _make_synthetic_40x256_moe(
    *,
    n_layers: int = 40,
    n_experts: int = 256,
    seed: int = 2026,
):
    """Build a realistic 40-layer x 256-expert FITQ 2.0-dev heavy-tailed MoE problem for solve_global_per_expert."""
    rng = np.random.default_rng(seed)
    w_bits = automap.WIDTH_BITS_20
    w_mse = automap.WIDTH_MSE_20
    w_order = automap.WIDTH_ORDER_20

    # Realistic Qwen4-like proportions (scaled down cleanly so exact byte math is fast & exact).
    d_model = 256
    inter_e = 128
    solve_units: list[AllocUnit] = []
    allowed: dict[str, tuple[str, ...]] = {}
    unit_scales: dict[str, float] = {}
    expert_weights_by_uid: dict[str, list[float]] = {}
    p_true_by_layer: dict[int, list[float]] = {}

    # Heavy-tailed Zipf-like expert routing (top ~4 experts super-hot, ~40 warm, ~212 cold/dead)
    ranks = np.arange(1, n_experts + 1, dtype=np.float64)
    base_zipf = 1.0 / (ranks ** 1.45)

    for l in range(n_layers):
        depth_factor = float(np.exp(0.8 * (l / float(max(1, n_layers - 1)) - 0.5)))
        # Dense attention units (q_proj + o_proj)
        for pname, mult in (("q_proj", 0.35), ("o_proj", 0.30)):
            uid = f"L{l}.self_attn.{pname}"
            u_d = AllocUnit(
                uid=uid, layer=l, role="attn",
                keys=(f"model.layers.{l}.self_attn.{pname}",),
                numel=d_model * d_model, out_rows=d_model,
                importance=1.0, is_expert=False, scale_bytes_per_row=4,
            )
            solve_units.append(u_d)
            allowed[uid] = w_order
            unit_scales[uid] = depth_factor * mult

        # Layer-specific permuted heavy-tailed routing + routed energy spread
        perm = rng.permutation(n_experts)
        jitter = rng.lognormal(mean=0.0, sigma=0.35, size=n_experts)
        raw_p = base_zipf[perm] * jitter
        p_true = raw_p / raw_p.sum()
        p_true_by_layer[l] = p_true.tolist()

        # Strong heavy-tailed expert importance (so unconstrained spreads across ~6-9 codes!)
        for kind, numel_e, out_r_e, kmul in (
            ("gate_up", 2 * inter_e * d_model, 2 * inter_e, 1.15),
            ("down", d_model * inter_e, d_model, 1.00),
        ):
            uid = f"L{l}.experts.{kind}"
            u_e = AllocUnit(
                uid=uid, layer=l, role="experts",
                keys=(f"model.layers.{l}.mlp.experts.{kind}",),
                numel=n_experts * numel_e, out_rows=n_experts * out_r_e,
                importance=1.0, is_expert=True, expert_kind=kind, scale_bytes_per_row=4,
            )
            solve_units.append(u_e)
            allowed[uid] = w_order
            unit_scales[uid] = depth_factor * kmul * (0.85 + 0.3 * rng.random())
            # Heavy-tailed per-expert weights spanning ~3+ orders of magnitude
            w_e = (raw_p ** 0.85) * rng.lognormal(mean=0.0, sigma=0.25, size=n_experts)
            w_e = w_e / w_e.mean()
            expert_weights_by_uid[uid] = w_e.tolist()

    def base_q(u: AllocUnit, w: str) -> float:
        return unit_scales[u.uid] * float(w_mse[w])

    def active_read(u: AllocUnit, w: str, users: int) -> float:
        return automap._active_read_bytes(u, w, users, topk=8, n_experts=n_experts, p_true=p_true_by_layer.get(u.layer))

    mapped_params = sum(u.numel for u in solve_units)
    scale_total = sum(u.scale_bytes for u in solve_units)
    target_bpw = 3.20
    target_bytes = mapped_params * (target_bpw / 8.0) + scale_total
    return {
        "solve_units": solve_units,
        "allowed": allowed,
        "base_q": base_q,
        "active_read_fn": active_read,
        "n_experts": n_experts,
        "topk": 8,
        "expert_weights_by_uid": expert_weights_by_uid,
        "p_true_by_layer": p_true_by_layer,
        "role_mse_by_kind": automap._load_expert_role_mses(fmt="2.0-dev"),
        "target_solve_bytes": target_bytes,
        "target_bpw": target_bpw,
        "w_bits": w_bits,
        "w_mse": w_mse,
    }


def _make_stub_moe_dir(root: Path, *, n_layers: int = 4, n_experts: int = 16) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    D, I, V = 64, 32, 128
    cfg = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "moe_intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "num_experts": n_experts,
        "num_experts_per_tok": 4,
        "vocab_size": V,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": np.zeros((V, D), dtype=np.float16),
        "model.norm.weight": np.ones((D,), dtype=np.float16),
        "lm_head.weight": np.zeros((V, D), dtype=np.float16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = np.ones((D,), dtype=np.float16)
        tensors[p + "post_attention_layernorm.weight"] = np.ones((D,), dtype=np.float16)
        tensors[p + "self_attn.q_proj.weight"] = np.zeros((D, D), dtype=np.float16)
        tensors[p + "self_attn.o_proj.weight"] = np.zeros((D, D), dtype=np.float16)
        tensors[p + "mlp.gate.weight"] = np.zeros((n_experts, D), dtype=np.float16)
        tensors[p + "mlp.experts.gate_up_proj"] = np.zeros((n_experts, 2 * I, D), dtype=np.float16)
        tensors[p + "mlp.experts.down_proj"] = np.zeros((n_experts, D, I), dtype=np.float16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_heavy_sens_dir(sdir: Path, *, n_layers: int = 4, n_experts: int = 16, fmt: str = "2.0-dev") -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    is_20 = fmt == "2.0-dev"
    w_order = automap.WIDTH_ORDER_20 if is_20 else automap.WIDTH_ORDER
    w_mse = automap.WIDTH_MSE_20 if is_20 else automap.WIDTH_MSE
    units: dict[str, dict[str, float]] = {}
    for l in range(n_layers):
        sc = 1.0 + 0.3 * l
        for uid, mult in (
            (f"L{l}.self_attn.q_proj", 0.3),
            (f"L{l}.self_attn.o_proj", 0.25),
            (f"L{l}.experts.down", 1.0),
            (f"L{l}.experts.gate_up", 1.2),
        ):
            units[uid] = {w: round(sc * mult * float(w_mse[w]), 10) for w in w_order}
    units["head"] = ({"fq6": 0.002, "8": 0.0005} if is_20 else {"t6": 0.002, "8": 0.0005})
    # Heavy-tailed routes so unconstrained wants >= 5 distinct codes
    heavy = [5000, 1500, 400, 120, 40, 15, 5, 2] + [1] * max(0, n_experts - 8)
    rc = {dom: {str(l): list(heavy[:n_experts]) for l in range(n_layers)} for dom in ("chat", "code", "stem")}
    doc = {
        "format": "fitq-sensitivity/1",
        "fitq_format": fmt,
        "domains": ["chat", "code", "stem"],
        "units": units,
        "route_counts": rc,
    }
    (sdir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")
    return sdir


def _make_prebuilt_calib(cdir: Path) -> Path:
    import torch

    cdir.mkdir(parents=True, exist_ok=True)
    torch.zeros((4, 32), dtype=torch.long)
    torch.save(torch.zeros((4, 32), dtype=torch.long), cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({"format": "fitq-calib/1", "rows": 4, "seq_len": 32}), encoding="utf-8")
    return cdir


@pytest.mark.parametrize("k_cap", [1, 2, 3])
def test_best_subset_for_layer_matches_brute_force_exact(k_cap: int):
    """Vectorized _best_subset_for_layer matches brute-force combinations(range(M), K) bit-for-bit."""
    rng = np.random.default_rng(100 + k_cap)
    M = 15
    tbl = global_alloc._layer_subset_table(M, k_cap)
    for _ in range(8):
        lag = rng.uniform(0.01, 5.0, size=(64, M))
        sub_fast, picks_fast, val_fast = global_alloc._best_subset_for_layer(lag, k_cap, tbl)

        best_val_ref = float("inf")
        best_sub_ref: tuple[int, ...] = ()
        for sub in combinations(range(M), k_cap):
            sa = np.asarray(sub, dtype=np.int64)
            v = float(lag[:, sa].min(axis=1).sum())
            if v < best_val_ref - 1e-15:
                best_val_ref = v
                best_sub_ref = sub

        assert val_fast == pytest.approx(best_val_ref, rel=1e-12, abs=1e-12)
        assert len(sub_fast) == k_cap
        assert len(set(picks_fast.tolist())) <= k_cap
        assert set(picks_fast.tolist()).issubset(set(sub_fast))
        actual_val = float(lag[np.arange(lag.shape[0]), picks_fast].sum())
        assert actual_val == pytest.approx(best_val_ref, rel=1e-12, abs=1e-12)
        if len(np.unique(lag.argmin(axis=1))) > k_cap:
            assert sub_fast == best_sub_ref


def test_40x256_moe_k_1_2_3_0_invariants_budget_monotonicity_and_wide_subsets():
    """Realistic 40L x 256E heavy-tailed MoE: strict <= K/layer, <= target_bytes within 0.1%,
    wide non-adjacent subsets chosen, and monotonic error(1) >= error(2) >= error(3) >= error(0)."""
    prob = _make_synthetic_40x256_moe(n_layers=40, n_experts=256, seed=2026)
    target_b = prob["target_solve_bytes"]
    expert_units = [u for u in prob["solve_units"] if u.is_expert]

    results: dict[int, dict] = {}
    for k in (1, 2, 3, 0):
        res = global_alloc.solve_global_per_expert(
            solve_units=prob["solve_units"],
            allowed=prob["allowed"],
            base_q=prob["base_q"],
            active_read_fn=prob["active_read_fn"],
            n_experts=prob["n_experts"],
            topk=prob["topk"],
            expert_weights_by_uid=prob["expert_weights_by_uid"],
            p_true_by_layer=prob["p_true_by_layer"],
            role_mse_by_kind=prob["role_mse_by_kind"],
            target_solve_bytes=target_b,
            target_bpw=prob["target_bpw"],
            strict_cap=True,
            max_expert_codes_per_layer=k,
            fmt="2.0-dev",
            width_bits=prob["w_bits"],
            width_mse=prob["w_mse"],
        )
        assert res is not None
        results[k] = res

        # 1. Exact byte budget respected: <= target_bytes AND within 0.1%
        used_b = float(res["used_bytes"])
        assert used_b <= target_b + 1e-6, f"K={k} exceeded budget: {used_b} > {target_b}"
        gap_pct = 100.0 * (target_b - used_b) / target_b
        assert gap_pct <= 0.1, f"K={k} under-filled budget by {gap_pct:.4f}% (> 0.1%)"

        # 2. Strict per-layer distinct routed-expert code invariant (across gate_up + down together!)
        by_layer = global_alloc.verify_expert_codes_per_layer(
            res["expert_widths"], k, expert_units=expert_units,
        )
        assert len(by_layer) == 40
        max_dist = max(len(cs) for cs in by_layer.values())
        assert res["expert_codes_per_layer_max"] == max_dist
        if k > 0:
            assert max_dist <= k, f"K={k} violated per-layer cap: max_dist={max_dist}"
        else:
            # Unconstrained K=0 must actually use > 3 distinct codes on heavy-tailed 40x256 sensitivity
            assert max_dist > 3, f"K=0 expected > 3 distinct codes/layer on heavy-tailed MoE, got {max_dist}"

    # 3. Monotonic proxy error: error(K=1) >= error(K=2) >= error(K=3) >= error(K=0)
    err = {k: float(results[k]["total_obj"]) for k in (1, 2, 3, 0)}
    assert err[1] > err[2] > err[3] > err[0], f"expected strictly decreasing error with K, got {err}"

    # 4. Wide non-adjacent subsets genuinely selected for K=2 and K=3 (NOT adjacent half-bit clamping!)
    ladder_idx = {w: i for i, w in enumerate(automap.WIDTH_ORDER_20)}
    for k in (2, 3):
        non_adj_layers = 0
        for _l, codes in results[k]["expert_codes_by_layer"].items():
            idxs = sorted(ladder_idx[c] for c in codes)
            if len(idxs) >= 2 and any(idxs[i + 1] - idxs[i] >= 2 for i in range(len(idxs) - 1)):
                non_adj_layers += 1
        assert non_adj_layers >= 30, (
            f"K={k}: expected wide non-adjacent subsets across most layers, only {non_adj_layers}/40 layers had gaps >= 2"
        )


def test_wide_non_adjacent_subset_beats_adjacent_clamping_on_trimodal_layer():
    """On a trimodal heavy-tailed layer (hot/warm/cold experts), K=3 picks a wide spread (not adjacent half-bit steps)."""
    w_bits = automap.WIDTH_BITS_20
    w_mse = automap.WIDTH_MSE_20
    w_order = automap.WIDTH_ORDER_20
    n_experts = 64
    u_gu = AllocUnit(
        uid="L0.experts.gate_up", layer=0, role="experts",
        keys=("model.layers.0.mlp.experts.gate_up",),
        numel=n_experts * 256 * 128, out_rows=n_experts * 256,
        importance=1.0, is_expert=True, expert_kind="gate_up", scale_bytes_per_row=4,
    )
    u_dn = AllocUnit(
        uid="L0.experts.down", layer=0, role="experts",
        keys=("model.layers.0.mlp.experts.down",),
        numel=n_experts * 128 * 128, out_rows=n_experts * 128,
        importance=1.0, is_expert=True, expert_kind="down", scale_bytes_per_row=4,
    )
    # 3 distinct tiers spanning 4 orders of magnitude: 8 hot, 16 warm, 40 cold
    weights = [1000.0] * 8 + [30.0] * 16 + [1.0] * 40
    p_true = [w / sum(weights) for w in weights]
    target_bpw = 3.0
    target_b = (u_gu.numel + u_dn.numel) * (target_bpw / 8.0) + u_gu.scale_bytes + u_dn.scale_bytes

    res = global_alloc.solve_global_per_expert(
        solve_units=[u_gu, u_dn],
        allowed={u_gu.uid: w_order, u_dn.uid: w_order},
        base_q=lambda _u, w: float(w_mse[w]),
        active_read_fn=lambda u, w, n: u.storage_bytes(w) / float(n),
        n_experts=n_experts,
        topk=4,
        expert_weights_by_uid={u_gu.uid: weights, u_dn.uid: weights},
        p_true_by_layer={0: p_true},
        role_mse_by_kind=automap._load_expert_role_mses(fmt="2.0-dev"),
        target_solve_bytes=target_b,
        target_bpw=target_bpw,
        strict_cap=True,
        max_expert_codes_per_layer=3,
        fmt="2.0-dev",
        width_bits=w_bits,
        width_mse=w_mse,
    )
    assert res is not None
    chosen = res["expert_codes_by_layer"][0]
    assert len(chosen) == 3
    chosen_bits = [float(w_bits[c]) for c in chosen]
    # Must span a wide range (>= 2.5 bits from coldest to hottest, NOT adjacent {2.5, 3.0, 3.5}!)
    assert chosen_bits[-1] - chosen_bits[0] >= 2.5, f"expected wide spread for K=3, got {chosen} ({chosen_bits})"
    # Verify this beats forced adjacent {fq2p5, fq3, fq3p5} strictly
    res_adj = global_alloc.solve_global_per_expert(
        solve_units=[u_gu, u_dn],
        allowed={u_gu.uid: ("fq2p5", "fq3", "fq3p5"), u_dn.uid: ("fq2p5", "fq3", "fq3p5")},
        base_q=lambda _u, w: float(w_mse[w]),
        active_read_fn=lambda u, w, n: u.storage_bytes(w) / float(n),
        n_experts=n_experts,
        topk=4,
        expert_weights_by_uid={u_gu.uid: weights, u_dn.uid: weights},
        p_true_by_layer={0: p_true},
        role_mse_by_kind=automap._load_expert_role_mses(fmt="2.0-dev"),
        target_solve_bytes=target_b,
        target_bpw=target_bpw,
        strict_cap=True,
        max_expert_codes_per_layer=3,
        allowed_expert_widths=("fq2p5", "fq3", "fq3p5"),
        fmt="2.0-dev",
        width_bits=w_bits,
        width_mse=w_mse,
    )
    assert res_adj is not None
    assert float(res["total_obj"]) < 0.75 * float(res_adj["total_obj"])


def test_planted_fault_extra_code_fails_verifier(tmp_path: Path):
    """Planted-fault RED control: injecting a (K+1)-th code into any layer causes verifier to raise ValueError."""
    mdir = _make_stub_moe_dir(tmp_path / "m_fault", n_layers=4, n_experts=16)
    sdir = _make_heavy_sens_dir(tmp_path / "s_fault", n_layers=4, n_experts=16, fmt="2.0-dev")

    for k in (1, 2, 3):
        gen = automap.generate(
            mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
            per_expert=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
            max_expert_codes_per_layer=k,
        )
        # Clean plan passes verifier strictly
        by_l = global_alloc.verify_expert_codes_per_layer(gen["width_map"], k)
        assert max(len(cs) for cs in by_l.values()) <= k

        # Planted fault: inject a (K+1)-th distinct code into layer 0
        tampered = {"groups": dict(gen["width_map"]["groups"])}
        existing_l0 = set(by_l[0])
        spare = [w for w in automap.WIDTH_ORDER_20 if w not in existing_l0]
        # Ensure layer 0 actually reaches K codes first, then inject 1 more
        l0_keys = sorted(key for key in tampered["groups"] if "layers.0." in key and ".experts." in key)
        if len(l0_keys) == 2 and k == 1:
            # Layerwise uniform key: split one expert key to simulate a 2nd code
            tampered["groups"]["model.layers.0.mlp.experts.0.down"] = spare[0]
        else:
            need = max(1, (k + 1) - len(existing_l0))
            for idx_i in range(need):
                tampered["groups"][f"model.layers.0.mlp.experts.{idx_i}.down"] = spare[idx_i]

        with pytest.raises(ValueError, match="per-layer routed-expert code limit exceeded"):
            global_alloc.verify_expert_codes_per_layer(tampered, k)


def test_defaults_fitq20_vs_fitq10_and_cli_wiring(tmp_path: Path):
    """FITQ 2.0-dev MoE defaults to max_expert_codes_per_layer=3; FITQ 1.0 stays unchanged;
    CLI --max-expert-codes wires into plan, quantize, plan_map, Smart MoE, and summary output."""
    mdir = _make_stub_moe_dir(tmp_path / "m_cli", n_layers=4, n_experts=16)
    sdir20 = _make_heavy_sens_dir(tmp_path / "s20", n_layers=4, n_experts=16, fmt="2.0-dev")
    sdir10 = _make_heavy_sens_dir(tmp_path / "s10", n_layers=4, n_experts=16, fmt="1.0")
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    out = tmp_path / "out"

    # 1. FITQ 2.0-dev default == explicit K=3 (bit-identical width_map)
    g20_def = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir20, fmt="2.0-dev", depth_rebalance_beta=0.0)
    g20_k3 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir20, fmt="2.0-dev", depth_rebalance_beta=0.0,
        max_expert_codes_per_layer=3,
    )
    assert g20_def["width_map"] == g20_k3["width_map"]
    assert g20_def["summary"]["max_expert_codes_per_layer"] == 3
    assert g20_def["summary"]["expert_codes_per_layer_max"] <= 3

    # 2. FITQ 2.0-dev K=0 is genuinely unconstrained (uses > 3 codes on heavy-tailed routing)
    g20_k0 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir20, fmt="2.0-dev", depth_rebalance_beta=0.0,
        max_expert_codes_per_layer=0,
    )
    assert g20_k0["summary"]["max_expert_codes_per_layer"] == 0
    assert g20_k0["summary"]["expert_codes_per_layer_max"] > 3

    # 3. FITQ 1.0 default leaves max_expert_codes_per_layer unset (unchanged legacy behavior)
    g10_def = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir10, fmt="1.0", allow_lowbit=True, depth_rebalance_beta=0.0,
    )
    assert "max_expert_codes_per_layer" not in g10_def["summary"]
    assert g10_def["summary"]["expert_codes_per_layer_max"] >= 1

    # 4. fitq plan CLI: table prints Max expert codes / layer and --json exposes fields
    r_plan = subprocess.run(
        [sys.executable, "-m", "fitq", "plan", str(mdir), "--bpw", "3.2", "--sensitivity", str(sdir20), "--max-expert-codes", "2"],
        capture_output=True, text=True,
    )
    assert r_plan.returncode == 0, r_plan.stderr
    assert "Max expert codes / layer:" in r_plan.stdout
    assert "cap <= 2" in r_plan.stdout

    r_plan_json = subprocess.run(
        [sys.executable, "-m", "fitq", "plan", str(mdir), "--bpw", "3.2", "--sensitivity", str(sdir20), "--max-expert-codes", "2", "--json"],
        capture_output=True, text=True,
    )
    assert r_plan_json.returncode == 0, r_plan_json.stderr
    pdoc = json.loads(r_plan_json.stdout)
    assert pdoc["summary"]["max_expert_codes_per_layer"] == 2
    assert pdoc["summary"]["expert_codes_per_layer_max"] <= 2

    # 5. fitq convert / quantize CLI: --help-all exposes --max-expert-codes, default --help hides it,
    #    plan_map stage config & plan_signature wire --max-expert-codes cleanly (both max and Smart MoE balanced)
    r_h = subprocess.run([sys.executable, "-m", "fitq", "convert", "--help"], capture_output=True, text=True)
    assert r_h.returncode == 0 and "--max-expert-codes" not in r_h.stdout
    r_ha = subprocess.run([sys.executable, "-m", "fitq", "convert", "--help-all"], capture_output=True, text=True)
    assert r_ha.returncode == 0 and "--max-expert-codes" in r_ha.stdout

    p_k2 = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "3.2",
            "--max-expert-codes", "2", "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ])
    )
    p_k3 = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "3.2",
            "--max-expert-codes", "3", "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ])
    )
    assert p_k2["max_expert_codes_per_layer"] == 2
    pm_cfg = next(s for s in p_k2["stages"] if s["name"] == "plan_map")["config"]
    assert pm_cfg["max_expert_codes_per_layer"] == 2
    assert fq_quantize.plan_signature(p_k2) != fq_quantize.plan_signature(p_k3)

    # --fast-conversion forwards --max-expert-codes into plan_map
    p_sm = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "3.2", "--fast-conversion",
            "--max-expert-codes", "1", "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ])
    )
    assert p_sm["max_expert_codes_per_layer"] == 1
    pm_sm = next(s for s in p_sm["stages"] if s["name"] == "plan_map")["config"]
    assert pm_sm["max_expert_codes_per_layer"] == 1

    # 6. Invalid --max-expert-codes values refuse loudly across automap, plan, and quantize
    for bad in (-1, 4, 99):
        with pytest.raises(automap.AutoMapError, match="--max-expert-codes"):
            automap.generate(mdir, bpw=3.2, fmt="2.0-dev", max_expert_codes_per_layer=bad)
        with pytest.raises(fq_quantize.QuantizeError, match="--max-expert-codes"):
            fq_quantize.build_plan(
                fq_quantize.parser().parse_args([
                    str(mdir), str(out), "--bpw", "3.2", "--max-expert-codes", str(bad),
                    "--calib", str(cdir), "--device", "cpu", "--dry-run",
                ])
            )
        with pytest.raises(fq_plan.PlanError, match="--max-expert-codes"):
            opts = fq_plan.parse_targeting_options(
                fq_plan.parser().parse_args([str(mdir), "--bpw", "3.2", "--max-expert-codes", str(bad)])
            )
            fq_plan.compute_plan(mdir, opts)


def test_preset_fast_excludes_slow_expert_trellis_codes_and_keeps_cap_3(tmp_path: Path):
    """FITQ 2.0-dev --preset fast excludes fq1p5/fq2p5/fq4p5 from routed experts while keeping
    max_expert_codes_per_layer == 3; balanced/max still allow them; explicit overrides are honored."""
    mdir = _make_stub_moe_dir(tmp_path / "m_fast", n_layers=4, n_experts=16)
    sdir = _make_heavy_sens_dir(tmp_path / "s_fast", n_layers=4, n_experts=16, fmt="2.0-dev")
    excluded = {"fq1p5", "fq2p5", "fq4p5"}

    def _expert_codes(wmap: dict) -> set[str]:
        return {w for k, w in wmap["groups"].items() if ".experts." in k}

    # 1. --preset fast (quality="fast") excludes fq1p5/fq2p5/fq4p5 across Smart MoE, sensitivity, and header-only fast
    #    at bitrates right on top of 1.5, 2.5, and 4.5 bpw, while keeping max_expert_codes_per_layer == 3!
    for bpw in (1.5, 2.5, 4.5):
        g_sm_fast = automap.generate(
            mdir, bpw=bpw, alloc="fast", sensitivity_dir=sdir, smart_moe=True,
            quality="fast", fmt="2.0-dev", depth_rebalance_beta=0.0,
        )
        assert g_sm_fast["summary"]["max_expert_codes_per_layer"] == 3
        assert g_sm_fast["summary"]["expert_codes_per_layer_max"] <= 3
        assert not (_expert_codes(g_sm_fast["width_map"]) & excluded), (
            f"Smart MoE --preset fast at {bpw} bpw used excluded slow codes: {_expert_codes(g_sm_fast['width_map'])}"
        )

        g_sens_fast = automap.generate(
            mdir, bpw=bpw, alloc="sensitivity", sensitivity_dir=sdir,
            quality="fast", fmt="2.0-dev", depth_rebalance_beta=0.0,
        )
        assert g_sens_fast["summary"]["max_expert_codes_per_layer"] == 3
        assert g_sens_fast["summary"]["expert_codes_per_layer_max"] <= 3
        assert not (_expert_codes(g_sens_fast["width_map"]) & excluded)

        g_hdr_fast = automap.generate(mdir, bpw=bpw, alloc="fast", quality="fast", fmt="2.0-dev")
        assert g_hdr_fast["summary"]["max_expert_codes_per_layer"] == 3
        assert not (_expert_codes(g_hdr_fast["width_map"]) & excluded)

    # 2. --preset balanced (quality="standard") and --preset max (quality="max") STILL allow fq1p5/fq2p5/fq4p5
    seen_bal: set[str] = set()
    seen_max: set[str] = set()
    for bpw in (1.5, 2.5, 4.5):
        g_bal = automap.generate(
            mdir, bpw=bpw, alloc="fast", sensitivity_dir=sdir, smart_moe=True,
            quality="standard", fmt="2.0-dev", depth_rebalance_beta=0.0,
        )
        assert g_bal["summary"]["max_expert_codes_per_layer"] == 3
        seen_bal |= _expert_codes(g_bal["width_map"])

        g_max = automap.generate(
            mdir, bpw=bpw, alloc="sensitivity", sensitivity_dir=sdir,
            quality="max", fmt="2.0-dev", depth_rebalance_beta=0.0,
        )
        assert g_max["summary"]["max_expert_codes_per_layer"] == 3
        seen_max |= _expert_codes(g_max["width_map"])

    assert seen_bal & excluded, f"expected --preset balanced to still use slow codes across 1.5/2.5/4.5, got {seen_bal}"
    assert seen_max & excluded, f"expected --preset max to still use slow codes across 1.5/2.5/4.5, got {seen_max}"

    # 3. Explicit overrides (--role-widths experts=fq2p5,fq3 and uniform_bits=2.5) are honored even under --preset fast
    g_rw = automap.generate(
        mdir, bpw=2.6, alloc="sensitivity", sensitivity_dir=sdir,
        quality="fast", fmt="2.0-dev", role_widths={"experts": ("fq2p5", "fq3")}, depth_rebalance_beta=0.0,
    )
    assert "fq2p5" in _expert_codes(g_rw["width_map"])

    g_uni = automap.generate(mdir, uniform_bits=2.5, quality="fast", fmt="2.0-dev")
    assert _expert_codes(g_uni["width_map"]) == {"fq2p5"}

    # 4. fitq plan CLI with legacy --quality fast excludes slow codes and keeps max_expert_codes_per_layer == 3
    r_pf = subprocess.run(
        [sys.executable, "-m", "fitq", "plan", str(mdir), "--bpw", "2.5", "--quality", "fast", "--json"],
        capture_output=True, text=True,
    )
    assert r_pf.returncode == 0, r_pf.stderr
    pf_doc = json.loads(r_pf.stdout)
    assert pf_doc["summary"]["max_expert_codes_per_layer"] == 3
    assert not (_expert_codes(pf_doc["width_map"]) & excluded)

