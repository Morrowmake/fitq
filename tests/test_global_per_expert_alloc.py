# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for global cross-layer per-expert allocation & depth-bias sensitivity fixes."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from fitq.budget import automap, global_alloc, probe_math
from fitq.budget.rules import WIDTH_BITS, WIDTH_MSE, WIDTH_ORDER


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_moe_model(mdir: Path, *, n_layers: int = 4, n_experts: int = 16, top_k: int = 2, D: int = 64, I: int = 32) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "moe_intermediate_size": I,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": 128,
        "tie_word_embeddings": False,
    }), encoding="utf-8")
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([128, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([128, D], "BF16"),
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


def _make_dense_model(mdir: Path, *, n_layers: int = 4, D: int = 64, I: int = 128) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": D // 4,
        "vocab_size": 128,
        "tie_word_embeddings": False,
    }), encoding="utf-8")
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([128, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([128, D], "BF16"),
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


def _make_moe_sens(sdir: Path, *, n_layers: int = 4, n_experts: int = 16, layer_scales: list[float] | None = None,
                   route_by_layer: dict[int, list[int]] | None = None) -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    scales = layer_scales or [2.0, 1.5, 1.0, 0.5][:n_layers]
    units: dict[str, dict[str, float]] = {}
    for l in range(n_layers):
        sc = float(scales[l])
        for uid, mult in (
            (f"L{l}.self_attn.q_proj", 0.3),
            (f"L{l}.self_attn.o_proj", 0.25),
            (f"L{l}.experts.down", 1.0),
            (f"L{l}.experts.gate_up", 1.2),
        ):
            units[uid] = {w: round(sc * mult * WIDTH_MSE[w], 10) for w in WIDTH_ORDER}
    units["head"] = {"t6": 0.002, "8": 0.0005}
    rc = {}
    for dom in ("code", "chat"):
        rc[dom] = {}
        for l in range(n_layers):
            if route_by_layer and l in route_by_layer:
                rc[dom][str(l)] = list(route_by_layer[l])
            else:
                # Skewed routing: expert 0 is hot (500), tail experts cold (10)
                rc[dom][str(l)] = [500, 300, 180, 120] + [30] * (n_experts - 6) + [10, 5]
    doc = {
        "format": "fitq-sensitivity/1",
        "domains": ["chat", "code"],
        "units": units,
        "route_counts": rc,
    }
    (sdir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")
    return sdir


def test_global_per_expert_cross_layer_competition_and_budget_conservation(tmp_path: Path):
    """Hot experts in a less-sensitive layer must beat dead experts in a more-sensitive layer at <= +0 B."""
    mdir = _make_moe_model(tmp_path / "moe", n_layers=4, n_experts=16)
    # L0 has 4x higher layer sensitivity than L3, EXCEPT L0 has 12 cold experts (count=1) and 4 hot (count=800),
    # while L3 has 2 super-hot experts (count=2000) and 14 cold (count=5).
    routes = {
        0: [800] * 4 + [1] * 12,
        1: [200] * 8 + [20] * 8,
        2: [200] * 8 + [20] * 8,
        3: [2000, 2000] + [5] * 14,
    }
    sdir = _make_moe_sens(tmp_path / "sens", n_layers=4, n_experts=16, layer_scales=[4.0, 2.0, 1.5, 1.0], route_by_layer=routes)

    res_glob = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True)
    res_silo = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, per_expert_global=False, allow_lowbit=True,
    )
    assert res_glob["summary"]["solver"] == "global_per_expert_dp"
    assert res_glob["summary"]["per_expert"] is True
    assert res_glob["summary"]["predicted_bpw"] <= 3.20 + 1e-4

    # Global cross-layer allocation must place L3's super-hot expert 0 strictly wider than L0's dead expert 15!
    g_map = res_glob["width_map"]["groups"]
    l3_hot = WIDTH_BITS[g_map["model.layers.3.mlp.experts.0.down"]]
    l0_dead = WIDTH_BITS[g_map["model.layers.0.mlp.experts.15.down"]]
    assert l3_hot > l0_dead, f"expected L3 hot expert ({l3_hot}) > L0 dead expert ({l0_dead}) under global DP"

    # Global DP must stay <= siloed DP bytes at bpw=3.20 AND achieve strictly lower exact per-expert
    # damage when evaluated at the exact same byte budget (<= +0 B)!
    assert res_glob["summary"]["predicted_bpw"] <= res_silo["summary"]["predicted_bpw"] + 1e-9
    info = automap.inspect_model(mdir)
    sens_c = automap._load_sensitivity_costs(sdir, info["units"], head_unit=info["lm_head_unit"])
    rc = automap._load_route_counts(sdir)
    role_mses = automap._load_expert_role_mses()

    def _exact_dmg_and_bytes(wmap: dict[str, str]) -> tuple[float, int]:
        tot = 0.0
        tot_b = 0
        for u in info["units"]:
            if u.is_expert:
                kind = "down" if u.uid.endswith(".down") else "gate_up"
                we, _ = automap._compute_per_expert_weights(u, 16, rc)
                wsum = sum(we)
                base_k, suf = u.keys[0].rsplit(".", 1)
                rm = role_mses[kind]
                for e in range(16):
                    w_e = wmap.get(f"{base_k}.{e}.{suf}", wmap.get(u.keys[0]))
                    tot += (we[e] / wsum) * sens_c[u.uid][w_e] * (rm[w_e] / WIDTH_MSE[w_e])
                    tot_b += int(u.storage_bytes(w_e)) // 16
            else:
                w = wmap[u.keys[0]]
                tot += sens_c[u.uid][w]
                tot_b += int(u.storage_bytes(w))
        return tot, tot_b

    dmg_silo, bytes_silo = _exact_dmg_and_bytes(res_silo["width_map"]["groups"])
    dmg_glob_320, bytes_glob_320 = _exact_dmg_and_bytes(res_glob["width_map"]["groups"])
    assert bytes_glob_320 <= bytes_silo
    # Evaluate global DP at silo's exact realized bpw so both compete at identical byte budget (<= +0 B)
    res_glob_eq = automap.generate(
        mdir, bpw=res_silo["summary"]["predicted_bpw"], alloc="sensitivity",
        sensitivity_dir=sdir, per_expert=True, allow_lowbit=True,
    )
    dmg_glob_eq, bytes_glob_eq = _exact_dmg_and_bytes(res_glob_eq["width_map"]["groups"])
    assert bytes_glob_eq <= bytes_silo
    assert dmg_glob_eq < dmg_silo, f"global DP ({dmg_glob_eq:.6f} @ {bytes_glob_eq}B) did not beat siloed DP ({dmg_silo:.6f} @ {bytes_silo}B)"


def test_global_per_expert_strict_target_gb_cap_and_monotonicity(tmp_path: Path):
    """Strict --target-gb cap is never exceeded (<= +0 B), and increasing budget monotonically reduces damage."""
    mdir = _make_moe_model(tmp_path / "moe_mono", n_layers=4, n_experts=16)
    sdir = _make_moe_sens(tmp_path / "sens_mono", n_layers=4, n_experts=16)

    prev_dmg = math.inf
    prev_bpw = 0.0
    for bpw in (2.50, 3.00, 3.50, 4.00, 4.50):
        res = automap.generate(mdir, bpw=bpw, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True)
        dmg = res["summary"]["predicted_damage_proxy"]
        pb = res["summary"]["predicted_bpw"]
        assert pb <= bpw + 1e-4
        assert dmg <= prev_dmg + 1e-9, f"non-monotone damage at bpw={bpw}: {dmg} > {prev_dmg}"
        assert pb >= prev_bpw - 1e-6
        prev_dmg, prev_bpw = dmg, pb

    # Strict target_gb cap test
    ref = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True)
    cap_gb = ref["summary"]["predicted_gb"]
    strict = automap.generate(mdir, target_gb=cap_gb, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True)
    assert strict["summary"]["predicted_gb"] <= cap_gb + 1e-9


def test_global_per_expert_allow_lowbit_floor_role_widths_and_max_codes(tmp_path: Path):
    """Enforces allow_lowbit=False (>= 3.0 bpw), --role-widths experts=..., max_codes<=4, and deterministic ties."""
    mdir = _make_moe_model(tmp_path / "moe_guards", n_layers=4, n_experts=16)
    sdir = _make_moe_sens(tmp_path / "sens_guards", n_layers=4, n_experts=16)

    # 1. allow_lowbit=False forbids any expert < 3.0 bpw
    r_nolb = automap.generate(mdir, bpw=3.40, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=False)
    for k, w in r_nolb["width_map"]["groups"].items():
        if ".experts." in k:
            assert WIDTH_BITS[w] >= 3.0 - 1e-9, f"{k} got {w} < 3.0 under allow_lowbit=False"

    # 2. max_codes <= 4 per (layer, kind) unit (<= 3 when prefer_speed=True)
    for pref, cap_c in ((False, 4), (True, 3)):
        r_c = automap.generate(
            mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True, prefer_speed=pref,
        )
        for l in range(4):
            for kind in ("down", "gate_up"):
                codes = {
                    w for k, w in r_c["width_map"]["groups"].items()
                    if f"layers.{l}." in k and ".experts." in k and k.endswith(f".{kind}")
                }
                assert len(codes) <= cap_c, f"L{l}.{kind} used {len(codes)} codes > {cap_c}: {codes}"

    # 3. Deterministic tie-breaking: identical inputs produce bit-identical width_map
    r1 = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True)
    r2 = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True)
    assert r1["width_map"] == r2["width_map"]

    # 4. --role-widths experts=3,4 restricts every expert to {3, 4}
    r_rw = automap.generate(
        mdir, bpw=3.40, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True,
        role_widths={"experts": ("3", "4")},
    )
    for k, w in r_rw["width_map"]["groups"].items():
        if ".experts." in k:
            assert w in ("3", "4"), f"{k} got {w} outside role_widths={{3, 4}}"


def test_dense_model_passthrough_unchanged(tmp_path: Path):
    """Dense models bypass global per-expert DP and stay on standard dp_knapsack."""
    mdir = _make_dense_model(tmp_path / "dense_pt", n_layers=4)
    res = automap.generate(mdir, bpw=3.50, alloc="fast")
    assert res["summary"]["solver"] == "dp_knapsack"
    assert res["summary"]["per_expert"] is False
    assert res["summary"]["is_moe"] is False


def test_planted_fault_infeasible_budget_and_non_strict_red_control(tmp_path: Path):
    """Planted-fault RED controls: infeasible target_gb refuses loudly, and inverted weights flip hot/cold."""
    mdir = _make_moe_model(tmp_path / "moe_fault", n_layers=2, n_experts=8)
    sdir = _make_moe_sens(tmp_path / "sens_fault", n_layers=2, n_experts=8)

    # Planted fault 1: impossible target_gb below 2-bit floor must raise AutoMapError
    with pytest.raises(automap.AutoMapError):
        automap.generate(mdir, target_gb=1e-6, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, allow_lowbit=True)

    # Planted fault 2: inverting hot/cold routing counts must invert expert 0 vs expert 7 widths
    routes_a = {0: [1000, 500, 100, 100, 50, 50, 10, 1], 1: [1000, 500, 100, 100, 50, 50, 10, 1]}
    routes_b = {0: list(reversed(routes_a[0])), 1: list(reversed(routes_a[1]))}
    sa = _make_moe_sens(tmp_path / "sens_a", n_layers=2, n_experts=8, route_by_layer=routes_a)
    sb = _make_moe_sens(tmp_path / "sens_b", n_layers=2, n_experts=8, route_by_layer=routes_b)
    ga = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sa, per_expert=True, allow_lowbit=True)["width_map"]["groups"]
    gb = automap.generate(mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sb, per_expert=True, allow_lowbit=True)["width_map"]["groups"]
    assert WIDTH_BITS[ga["model.layers.0.mlp.experts.0.down"]] > WIDTH_BITS[ga["model.layers.0.mlp.experts.7.down"]]
    assert WIDTH_BITS[gb["model.layers.0.mlp.experts.7.down"]] > WIDTH_BITS[gb["model.layers.0.mlp.experts.0.down"]]


def test_combine_domain_curves_winsorizes_single_domain_spike_while_preserving_real_cliffs():
    """A 10x single-domain router-flip spike is capped at 2.5x median while genuine 2x domain cliffs remain exact."""
    # 5 equal-scale domains: u_flat = 1.0 everywhere, u_cliff = 2.0 on 1 domain (<=2.5x), u_spike = 10.0 on 1 domain (>2.5x)
    doms = {}
    for d in ("d0", "d1", "d2", "d3", "d4"):
        doms[d] = {
            "u_flat": {"4": 1.0, "2.5": 4.0},
            "u_cliff": {"4": 1.0, "2.5": 8.0 if d == "d4" else 4.0},
            "u_spike": {"4": 1.0, "2.5": 40.0 if d == "d4" else 4.0},
        }
    comb = probe_math._combine_domain_curves(doms, ["u_flat", "u_cliff", "u_spike"], max_weight=0.3, outlier_cap_mult=2.5)
    # u_cliff: [4, 4, 4, 4, 8] -> med=4, cap=10 -> untouched -> mean=4.8, max=8.0 -> 0.3*8 + 0.7*4.8 = 5.76
    assert comb["u_cliff"]["2.5"] == pytest.approx(5.76, rel=1e-6)
    # u_spike: [4, 4, 4, 4, 40] -> med=4, cap=10 -> [4, 4, 4, 4, 10] -> mean=5.2, max=10.0 -> 0.3*10 + 0.7*5.2 = 6.64 (vs uncapped 19.84!)
    assert comb["u_spike"]["2.5"] == pytest.approx(6.64, rel=1e-6)
    assert comb["u_spike"]["2.5"] < 7.0


def test_chaos_floor_debiasing_shifts_early_to_late_and_is_noop_on_dense():
    """chaos_floor_by_unit attenuates early router-cascade layers, leaves late/dense layers exact 1.0x."""
    units = {
        "L0.experts.down": {w: 0.005 * (WIDTH_MSE[w] / WIDTH_MSE["2.5"]) for w in WIDTH_ORDER},
        "L39.experts.down": {w: 0.002 * (WIDTH_MSE[w] / WIDTH_MSE["2.5"]) for w in WIDTH_ORDER},
        "L0.mlp.down_proj": {w: 0.005 * (WIDTH_MSE[w] / WIDTH_MSE["2.5"]) for w in WIDTH_ORDER},
        "head": {"t6": 0.001, "8": 0.0002},
    }
    # Dense-like doc: chaos_floor == 0 everywhere -> exact 1.0x no-op
    dense_doc = {"units": units, "chaos_floor_by_unit": {u: 0.0 for u in units if u != "head"}}
    out_dense = global_alloc.debias_sensitivity_doc(dense_doc)
    assert out_dense["L0.mlp.down_proj"]["2.5"] == pytest.approx(units["L0.mlp.down_proj"]["2.5"], rel=1e-12)
    assert out_dense["L39.experts.down"]["2.5"] == pytest.approx(units["L39.experts.down"]["2.5"], rel=1e-12)

    # MoE doc: L0 has large chaos floor (0.015 vs d25_5 ~ 0.00484 -> f_chaos ~ 0.756 -> scale ~ 0.509); L39 has 0.0
    moe_doc = {
        "units": units,
        "chaos_floor_by_unit": {"L0.experts.down": 0.015, "L39.experts.down": 0.0, "L0.mlp.down_proj": 0.0},
    }
    out_moe = global_alloc.debias_sensitivity_doc(moe_doc)
    assert out_moe["L39.experts.down"]["2.5"] == pytest.approx(units["L39.experts.down"]["2.5"], rel=1e-12)
    assert out_moe["L0.experts.down"]["2.5"] < 0.60 * units["L0.experts.down"]["2.5"]
    assert out_moe["L0.experts.down"]["2.5"] > 0.40 * units["L0.experts.down"]["2.5"]
    assert out_moe["head"]["t6"] == pytest.approx(0.001, rel=1e-12)


def test_dynamic_probe_points_non_default_pairs_and_planted_fault():
    """Dynamic probe_points works for t3_t5 and t2p5_t4 (fails if hardcoded '2.5'/'t5' were required)."""
    # Sparse curves containing ONLY the measured non-default probe keys:
    #   - t3_t5: keys {"3", "t5"} (NO "2.5" key!)
    #   - t2p5_t4: keys {"2.5", "4"} (NO "t5" key!)
    doc_t3_t5 = {
        "probe_pair": "t3_t5",
        "probe_points": {"low_mlp": "t3_eq", "low_attn": "t3_eq", "high": "t5_eq"},
        "units": {
            "L0.experts.down": {"3": 0.0060, "t5": 0.0010},
            "L1.experts.down": {"3": 0.0060, "t5": 0.0010},
        },
        "chaos_floor_by_unit": {"L0.experts.down": 0.015, "L1.experts.down": 0.0},
    }
    out_35 = global_alloc.debias_sensitivity_doc(doc_t3_t5)
    # raw_sig = 0.0060 - 0.0010 = 0.0050 -> f_chaos = 0.015 / 0.020 = 0.75 -> scale = 1 - 0.65 * 0.75 = 0.5125
    expected_scale_35 = 1.0 - global_alloc.CHAOS_FLOOR_DEBIAS_ETA * (0.015 / (0.015 + 0.005))
    assert out_35["L0.experts.down"]["3"] == pytest.approx(0.0060 * expected_scale_35, rel=1e-9)
    assert out_35["L1.experts.down"]["3"] == pytest.approx(0.0060, rel=1e-12)

    doc_t2p5_t4 = {
        "probe_pair": "t2p5_t4",
        "probe_points": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t4_eq"},
        "units": {
            "L0.experts.down": {"2.5": 0.0100, "4": 0.0020},
            "L1.experts.down": {"2.5": 0.0100, "4": 0.0020},
        },
        "chaos_floor_by_unit": {"L0.experts.down": 0.024, "L1.experts.down": 0.0},
    }
    out_254 = global_alloc.debias_sensitivity_doc(doc_t2p5_t4)
    # raw_sig = 0.0100 - 0.0020 = 0.0080 -> f_chaos = 0.024 / 0.032 = 0.75 -> scale = 0.5125
    expected_scale_254 = 1.0 - global_alloc.CHAOS_FLOOR_DEBIAS_ETA * (0.024 / (0.024 + 0.008))
    assert out_254["L0.experts.down"]["2.5"] == pytest.approx(0.0100 * expected_scale_254, rel=1e-9)
    assert out_254["L1.experts.down"]["2.5"] == pytest.approx(0.0100, rel=1e-12)

    # Planted-fault control: full curve where t3_t5 and t2p5_t5 have DIFFERENT dKL -> probe_points MUST govern!
    full_curve = {"2.5": 0.0210, "3": 0.0060, "4": 0.0020, "t5": 0.0010}
    doc_full_35 = {
        "probe_points": {"low_mlp": "t3_eq", "low_attn": "t3_eq", "high": "t5_eq"},
        "units": {"L0.experts.down": dict(full_curve)},
        "chaos_floor_by_unit": {"L0.experts.down": 0.015},
    }
    doc_full_255 = {
        "probe_points": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t5_eq"},
        "units": {"L0.experts.down": dict(full_curve)},
        "chaos_floor_by_unit": {"L0.experts.down": 0.015},
    }
    o35 = global_alloc.debias_sensitivity_doc(doc_full_35)["L0.experts.down"]["t5"]
    o255 = global_alloc.debias_sensitivity_doc(doc_full_255)["L0.experts.down"]["t5"]
    # Under t3_t5 raw_sig=0.005 (f_chaos=0.75 -> heavier debias) vs t2p5_t5 raw_sig=0.020 (f_chaos=0.428 -> lighter debias)
    assert o35 < o255 * 0.85, f"probe_points ignored: t3_t5={o35} vs t2p5_t5={o255}"


def test_structured_roles_and_expert_kind_without_fragile_substrings():
    """Structured unit_roles and expert_kind drive debiasing & MSE curves without '.experts.' or '.down' substrings."""
    # Non-standard UIDs with ZERO '.experts.' / '.mlp.' substrings
    units = {
        "L0.moe_routed_w2": {"3": 0.0060, "t5": 0.0010},
        "L0.gdn_recurrence": {"3": 0.0060, "t5": 0.0010},
        "L0.tiny_gate": {"3": 0.0060, "t5": 0.0010},
        "L0.hc_mixer": {"3": 0.0060, "t5": 0.0010},
        "head": {"t6": 0.0020, "8": 0.0005},
    }
    roles = {
        "L0.moe_routed_w2": "experts",
        "L0.gdn_recurrence": "linear_attn",
        "L0.tiny_gate": "attn",
        "L0.hc_mixer": "mixer",
        "head": "lm_head",
    }
    doc = {
        "probe_points": {"low_mlp": "t3_eq", "low_attn": "t3_eq", "high": "t5_eq"},
        "units": units,
        "chaos_floor_by_unit": {k: 0.015 for k in units},
    }
    # Default (debias_dense=False): ONLY structured role=='experts' is debiased; dense/tiny/mixer/head untouched
    out_def = global_alloc.debias_sensitivity_doc(
        doc, unit_roles=roles, tiny_uids=frozenset({"L0.tiny_gate"}), debias_dense=False,
    )
    assert out_def["L0.moe_routed_w2"]["3"] < 0.60 * units["L0.moe_routed_w2"]["3"]
    assert out_def["L0.gdn_recurrence"]["3"] == pytest.approx(0.0060, rel=1e-12)
    assert out_def["L0.tiny_gate"]["3"] == pytest.approx(0.0060, rel=1e-12)
    assert out_def["L0.hc_mixer"]["3"] == pytest.approx(0.0060, rel=1e-12)
    assert out_def["head"]["t6"] == pytest.approx(0.0020, rel=1e-12)

    # Opt-in (debias_dense=True): non-tiny dense GDN trunk IS debiased; tiny/mixer/head STILL untouched
    out_opt = global_alloc.debias_sensitivity_doc(
        doc, unit_roles=roles, tiny_uids=frozenset({"L0.tiny_gate"}), debias_dense=True,
    )
    assert out_opt["L0.moe_routed_w2"]["3"] < 0.60 * units["L0.moe_routed_w2"]["3"]
    assert out_opt["L0.gdn_recurrence"]["3"] < 0.60 * units["L0.gdn_recurrence"]["3"]
    assert out_opt["L0.tiny_gate"]["3"] == pytest.approx(0.0060, rel=1e-12)
    assert out_opt["L0.hc_mixer"]["3"] == pytest.approx(0.0060, rel=1e-12)
    assert out_opt["head"]["t6"] == pytest.approx(0.0020, rel=1e-12)

    # Structured expert_kind takes precedence over uid suffix
    u_dn = automap.AllocUnit(
        uid="L0.routed_w2", layer=0, role="experts", keys=("model.layers.0.mlp.experts.w2",),
        numel=1024, out_rows=32, importance=1.0, is_expert=True, expert_kind="down",
    )
    u_gu = automap.AllocUnit(
        uid="L0.routed_w13.down", layer=0, role="experts", keys=("model.layers.0.mlp.experts.w13",),
        numel=2048, out_rows=64, importance=1.0, is_expert=True, expert_kind="gate_up",
    )
    assert global_alloc.expert_kind_of_unit(u_dn) == "down"
    assert global_alloc.expert_kind_of_unit(u_gu) == "gate_up"


def test_opt_in_dense_chaos_debias_end_to_end_equal_bytes(tmp_path: Path):
    """debias_dense=False is an exact dense no-op; debias_dense=True shifts early-chaos GDN bits to late layers at <= +0 B."""
    mdir = _make_dense_model(tmp_path / "dense_gdn", n_layers=4, D=64, I=128)
    sdir = tmp_path / "dense_sens"
    sdir.mkdir(parents=True, exist_ok=True)
    # Early layers L0, L1 have inflated raw sensitivity + huge chaos_floor; late layers L2, L3 have lower raw sensitivity + 0 chaos_floor.
    units: dict[str, dict[str, float]] = {}
    cf: dict[str, float] = {}
    for l in range(4):
        raw_sc = 1.4 if l < 2 else 1.0
        cf_v = 0.025 if l < 2 else 0.0
        for uid in (f"L{l}.self_attn.q_proj", f"L{l}.self_attn.o_proj", f"L{l}.mlp.gate_proj", f"L{l}.mlp.down_proj"):
            units[uid] = {w: round(raw_sc * 0.005 * (WIDTH_MSE[w] / WIDTH_MSE["2.5"]), 10) for w in WIDTH_ORDER}
            cf[uid] = cf_v
    units["head"] = {"t6": 0.002, "8": 0.0005}
    doc = {
        "format": "fitq-sensitivity/1",
        "probe_pair": "t2p5_t5",
        "probe_points": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t5_eq"},
        "domains": ["chat", "code"],
        "units": units,
        "chaos_floor_by_unit": cf,
    }
    (sdir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")

    # Control: doc with zero chaos floor vs nonzero chaos floor MUST be 100% bit-exact when debias_dense=False
    sdir_zero = tmp_path / "dense_sens_zero"
    sdir_zero.mkdir(parents=True, exist_ok=True)
    doc_zero = dict(doc, chaos_floor_by_unit={k: 0.0 for k in cf})
    (sdir_zero / "sensitivity.json").write_text(json.dumps(doc_zero), encoding="utf-8")

    r_zero = automap.generate(mdir, bpw=3.50, alloc="sensitivity", sensitivity_dir=sdir_zero, debias_dense=False)
    r_def = automap.generate(mdir, bpw=3.50, alloc="sensitivity", sensitivity_dir=sdir, debias_dense=False)
    assert r_def["width_map"] == r_zero["width_map"]
    assert "dense_chaos_debias" not in r_def["summary"]

    # Opt-in: debias_dense=True shifts bits from early high-chaos layers (L0/L1) to zero-chaos late layers (L2/L3) at <= +0 B
    r_opt = automap.generate(mdir, bpw=3.50, alloc="sensitivity", sensitivity_dir=sdir, debias_dense=True)
    assert r_opt["summary"].get("dense_chaos_debias") is True
    assert r_opt["summary"]["predicted_bpw"] <= r_def["summary"]["predicted_bpw"] + 1e-4

    def _half_mean_bits(wmap: dict[str, str], layers: tuple[int, ...]) -> float:
        vals = [WIDTH_BITS[w] for k, w in wmap.items() if any(f"layers.{l}." in k for l in layers)]
        return sum(vals) / float(len(vals))

    early_def = _half_mean_bits(r_def["width_map"]["groups"], (0, 1))
    late_def = _half_mean_bits(r_def["width_map"]["groups"], (2, 3))
    early_opt = _half_mean_bits(r_opt["width_map"]["groups"], (0, 1))
    late_opt = _half_mean_bits(r_opt["width_map"]["groups"], (2, 3))
    assert late_opt > late_def and early_opt < early_def, (
        f"expected dense chaos debias to shift bits early->late: def=({early_def:.3f},{late_def:.3f}) opt=({early_opt:.3f},{late_opt:.3f})"
    )




# ==============================================================================
# FITQ 2.0-dev 14-code ladder + depth rebalancing tests
# ==============================================================================

def _make_moe_sens_20(
    sdir: Path,
    *,
    n_layers: int = 12,
    n_experts: int = 16,
    layer_scales: list[float] | None = None,
    route_by_layer: dict[int, list[int]] | None = None,
    chaos_by_layer: list[float] | None = None,
) -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    scales = layer_scales or [1.0] * n_layers
    w_order_20 = automap.WIDTH_ORDER_20
    w_mse_20 = automap.WIDTH_MSE_20
    units: dict[str, dict[str, float]] = {}
    cf: dict[str, float] = {}
    dom_units: dict[str, dict[str, dict[str, float]]] = {d: {} for d in ("chat", "code", "stem")}
    for l in range(n_layers):
        sc = float(scales[l])
        for uid, mult in (
            (f"L{l}.self_attn.q_proj", 0.3),
            (f"L{l}.self_attn.o_proj", 0.25),
            (f"L{l}.experts.down", 1.0),
            (f"L{l}.experts.gate_up", 1.2),
        ):
            curve = {w: round(sc * mult * w_mse_20[w], 10) for w in w_order_20}
            units[uid] = curve
            for dm in dom_units:
                dom_units[dm][uid] = dict(curve)
            if ".experts." in uid and chaos_by_layer is not None:
                cf[uid] = float(chaos_by_layer[l])
    units["head"] = {"fq6": 0.002, "8": 0.0005}
    rc = {}
    for dom in ("chat", "code", "stem"):
        rc[dom] = {}
        for l in range(n_layers):
            if route_by_layer and l in route_by_layer:
                rc[dom][str(l)] = list(route_by_layer[l])
            else:
                rc[dom][str(l)] = [500, 300, 180, 120] + [30] * (n_experts - 6) + [10, 5]
    doc = {
        "format": "fitq-sensitivity/1",
        "fitq_format": "2.0-dev",
        "probe_points": {"low_mlp": "fq2p5_eq", "low_attn": "fq3_eq", "high": "fq5_eq"},
        "domains": ["chat", "code", "stem"],
        "units": units,
        "domain_units": dom_units,
        "route_counts": rc,
        **({"chaos_floor_by_unit": cf} if cf else {}),
    }
    (sdir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")
    return sdir


def test_global_per_expert_fitq20_14code_ladder_budget_and_max_codes(tmp_path: Path):
    """FITQ 2.0-dev global allocator uses valid fq* codes, FP32 4B/row scales, <=4 codes/unit,
    enforces strict <= +0 B budget, unlocks <2.0 bpw under allow_lowbit=True, and beats siloed DP."""
    mdir = _make_moe_model(tmp_path / "moe20", n_layers=4, n_experts=16)
    routes = {
        0: [800] * 4 + [1] * 12,
        1: [200] * 8 + [20] * 8,
        2: [200] * 8 + [20] * 8,
        3: [2000, 2000] + [5] * 14,
    }
    sdir = _make_moe_sens_20(
        tmp_path / "sens20", n_layers=4, n_experts=16,
        layer_scales=[4.0, 2.0, 1.5, 1.0], route_by_layer=routes,
    )

    info20 = automap.inspect_model(mdir, fmt="2.0-dev")
    for u in info20["units"]:
        assert u.scale_bytes_per_row == 4
        assert u.scale_bytes == 4 * u.out_rows

    # Test both 3.20 bpw and 2.00 bpw (unlocking sub-2-bit fq0p5..fq1p75 codes!)
    valid_20_codes = set(automap.WIDTH_ORDER_20)
    for bpw in (3.20, 2.00):
        res_g = automap.generate(
            mdir, bpw=bpw, alloc="sensitivity", sensitivity_dir=sdir,
            per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
        )
        assert res_g["summary"]["solver"] == "global_per_expert_dp"
        assert res_g["summary"]["fitq_format"] == "2.0-dev"
        assert res_g["summary"]["predicted_bpw"] <= bpw + 1e-4
        g_map = res_g["width_map"]["groups"]
        for k, w in g_map.items():
            assert w in valid_20_codes, f"{k} got invalid 2.0-dev code {w!r}"
        for l in range(4):
            for kind in ("down", "gate_up"):
                codes = {
                    w for k, w in g_map.items()
                    if f"layers.{l}." in k and ".experts." in k and k.endswith(f".{kind}")
                }
                assert 1 <= len(codes) <= 4, f"L{l}.{kind} used {len(codes)} codes > 4: {codes}"

        # Strict target_gb conservation (<= +0 B)
        cap_gb = res_g["summary"]["predicted_gb"]
        res_strict = automap.generate(
            mdir, target_gb=cap_gb, alloc="sensitivity", sensitivity_dir=sdir,
            per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
        )
        assert res_strict["summary"]["predicted_gb"] <= cap_gb + 1e-9

    # At 2.00 bpw, allow_lowbit=True must actually use sub-2-bit fq* codes on cold experts
    res_200 = automap.generate(
        mdir, bpw=2.00, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    exp_bits_200 = [automap.WIDTH_BITS_20[w] for k, w in res_200["width_map"]["groups"].items() if ".experts." in k]
    assert min(exp_bits_200) < 2.0, f"expected sub-2-bit fq* codes at 2.00 bpw, got min={min(exp_bits_200)}"

    # Cross-layer competition at 3.20 bpw (unconstrained vs neighbouring-width safe floor):
    # unconstrained L3 super-hot expert 0 strictly beats L0 dead expert 15; default safe floor prevents cliff collapse.
    res_320_unc = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
        expert_safe_floor=False,
    )
    g320_unc = res_320_unc["width_map"]["groups"]
    w_l3_hot = g320_unc.get("model.layers.3.mlp.experts.0.down", g320_unc.get("model.layers.3.mlp.experts.down"))
    w_l0_dead = g320_unc.get("model.layers.0.mlp.experts.15.down", g320_unc.get("model.layers.0.mlp.experts.down"))
    assert automap.WIDTH_BITS_20[w_l3_hot] > automap.WIDTH_BITS_20[w_l0_dead]

    res_320 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    assert res_320["summary"].get("expert_safe_floor") is True
    g320 = res_320["width_map"]["groups"]
    w_l3_hot_sf = g320.get("model.layers.3.mlp.experts.0.down", g320.get("model.layers.3.mlp.experts.down"))
    w_l0_dead_sf = g320.get("model.layers.0.mlp.experts.15.down", g320.get("model.layers.0.mlp.experts.down"))
    assert automap.WIDTH_BITS_20[w_l3_hot_sf] >= automap.WIDTH_BITS_20[w_l0_dead_sf]

    # On FITQ 2.0-dev, allow_lowbit=False is ignored (full fq0p5..plain8 ladder always unlocked; identical to True)
    res_nolb = automap.generate(
        mdir, bpw=3.40, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=False, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    res_lb = automap.generate(
        mdir, bpw=3.40, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    assert res_nolb["width_map"] == res_lb["width_map"]
    assert res_nolb["summary"]["needs_lowbit"] is False


def test_depth_rebalance_inverts_early_bias_and_keeps_dense_untouched(tmp_path: Path):
    """Poly3 detrend + exp(1.2*(d-0.5)) protects late MoE layers vs early layers at <= +0 B
    while leaving dense units 100% untouched (plus planted-fault beta=0.0 control)."""
    n_layers = 12
    mdir = _make_moe_model(tmp_path / "moe12", n_layers=n_layers, n_experts=16)
    # Mimic real clean-BF16 bias: early/mid layers peak 3x higher than late layers
    early_biased_scales = [2.2, 2.5, 2.8, 3.0, 2.7, 2.2, 1.8, 1.4, 1.1, 0.9, 0.8, 0.7]
    chaos_early = [0.005] * 4 + [0.002] * 4 + [0.0] * 4
    sdir = _make_moe_sens_20(
        tmp_path / "sens12", n_layers=n_layers, n_experts=16,
        layer_scales=early_biased_scales, chaos_by_layer=chaos_early,
    )

    # Check linearly mass-preserving normalization directly (preserves dense/expert mass ratio)
    info12 = automap.inspect_model(mdir, fmt="2.0-dev")
    curves = automap._load_sensitivity_costs(sdir, info12["units"], head_unit=info12["lm_head_unit"], fmt="2.0-dev")
    dense_before = {u.uid: dict(curves[u.uid]) for u in info12["units"] if not u.is_expert}
    exp_mass_before = sum(sum(curves[u.uid].values()) for u in info12["units"] if u.is_expert)
    mults = global_alloc.apply_depth_rebalance(curves, info12["units"], fmt="2.0-dev", beta=1.2)
    assert len(mults) == n_layers
    exp_mass_after = sum(sum(curves[u.uid].values()) for u in info12["units"] if u.is_expert)
    assert exp_mass_after == pytest.approx(exp_mass_before, rel=1e-9)
    assert mults[n_layers - 1] > mults[0] * 2.0
    # Dense units MUST be 100% untouched by depth rebalancing
    for uid, orig_c in dense_before.items():
        assert curves[uid] == orig_c

    # Compare full allocation with depth rebalancing (beta=1.2) vs planted-fault control (beta=0.0)
    res_rebal = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=1.2,
    )
    res_ctrl = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    assert res_rebal["summary"]["depth_rebalance_beta"] == pytest.approx(1.2)
    assert res_rebal["summary"]["depth_rebalance_layers"] == n_layers
    assert res_rebal["summary"]["predicted_bpw"] <= 3.20 + 1e-4

    def _band_mean(res_obj: dict, l_range: range) -> float:
        vals = [
            automap.WIDTH_BITS_20[w]
            for k, w in res_obj["width_map"]["groups"].items()
            if ".experts." in k and any(f"layers.{l}." in k for l in l_range)
        ]
        return sum(vals) / float(len(vals))

    early_ctrl, late_ctrl = _band_mean(res_ctrl, range(0, 4)), _band_mean(res_ctrl, range(8, 12))
    early_rb, late_rb = _band_mean(res_rebal, range(0, 4)), _band_mean(res_rebal, range(8, 12))
    # Planted-fault control (beta=0.0) is early-heavy; depth rebalancing (beta=1.2) inverts it to late-heavy!
    assert early_ctrl > late_ctrl, f"control unexpectedly not early-heavy: {early_ctrl} vs {late_ctrl}"
    assert late_rb > early_rb, f"Depth rebalancing failed to protect late layers: early={early_rb}, late={late_rb}"
    assert late_rb > late_ctrl + 0.3
    # Lagrangian dual optimality certificate surfaced on summary and strictly tight (< 1% regret)
    assert "solver_regret_pct" in res_rebal["summary"]
    assert "cap_regret_pct" in res_rebal["summary"]
    assert 0.0 <= res_rebal["summary"]["solver_regret_pct"] <= res_rebal["summary"]["cap_regret_pct"] + 1e-6
    assert res_rebal["summary"]["solver_regret_pct"] < 1.0


def test_within_domain_usage_energy_prevents_fictitious_cross_domain_inflation():
    """Combining usage * per-hit energy within each domain first prevents a fictitious cross-domain
    worst case (hot in domain A + high per-hit energy only in domain B) from outranking a genuinely
    hot-and-high-energy expert."""
    E = 8
    u = automap.AllocUnit(
        uid="L0.experts.down", layer=0, role="experts",
        keys=("model.layers.0.mlp.experts.down",), numel=E * 64 * 64,
        out_rows=E * 64, importance=1.0, is_expert=True, expert_kind="down",
    )
    # Domain A: expert 0 is hot (500 hits) with LOW energy (1.0/hit); expert 1 is hot (500 hits) with HIGH energy (40.0/hit)
    # Domain B: expert 0 is cold (2 hits) with HIGH energy (80.0/hit); expert 1 is moderate (50 hits) with moderate energy (5.0/hit)
    rc = {
        "dom_a": {0: [500, 500, 100, 100, 100, 100, 100, 100]},
        "dom_b": {0: [2, 50, 100, 100, 100, 100, 100, 100]},
    }
    re_doc = {
        "down": {
            "dom_a": {0: [500 * 1.0, 500 * 40.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0]},
            "dom_b": {0: [2 * 80.0, 50 * 5.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0]},
        },
        "counts": rc,
    }
    w_e, _ = automap._compute_per_expert_weights(u, E, rc, routed_energy=re_doc, combine="max", max_weight=0.7, beta=0.5)
    assert w_e[1] > w_e[0] * 1.5, f"Fictitious cross-domain worst case inflated expert 0: w[0]={w_e[0]:.4f}, w[1]={w_e[1]:.4f}"


def test_automap_generate_e2e_reaches_within_domain_usage_energy(tmp_path: Path):
    """End-to-end through automap.generate (not just helper unit test): within-domain usage*energy
    must drive actual width_map allocation so genuinely hot+high-energy expert 1 outranks fictitious
    cross-domain expert 0."""
    n_layers, n_experts = 4, 8
    mdir = _make_moe_model(tmp_path / "m_e2e_joint", n_layers=n_layers, n_experts=n_experts)
    sdir = tmp_path / "sens_e2e_joint"
    sdir.mkdir()
    rc_a = {str(l): [500, 500, 100, 100, 100, 100, 100, 100] for l in range(n_layers)}
    rc_b = {str(l): [2, 50, 100, 100, 100, 100, 100, 100] for l in range(n_layers)}
    re_a = {str(l): [500 * 1.0, 500 * 40.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0] for l in range(n_layers)}
    re_b = {str(l): [2 * 80.0, 50 * 5.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0, 100 * 2.0] for l in range(n_layers)}
    units_sens = {}
    for l in range(n_layers):
        for role in ("experts.gate_up", "experts.down"):
            units_sens[f"L{l}.{role}"] = {"fq2": 0.08, "fq3": 0.02, "fq4": 0.005, "fq5": 0.0012, "fq6": 0.0003}
        units_sens[f"L{l}.self_attn"] = {"fq2": 0.04, "fq3": 0.01, "fq4": 0.0025, "fq5": 0.0006, "fq6": 0.00015}
    doc = {
        "format": "fitq-sensitivity/1",
        "fitq_format": "2.0-dev",
        "domains": ["dom_a", "dom_b"],
        "units": units_sens,
        "domain_units": {"dom_a": units_sens, "dom_b": units_sens},
        "route_counts": {"dom_a": rc_a, "dom_b": rc_b},
        "routed_energy": {
            "gate_up": {"dom_a": re_a, "dom_b": re_b},
            "down": {"dom_a": re_a, "dom_b": re_b},
            "counts": {"dom_a": rc_a, "dom_b": rc_b},
        },
    }
    (sdir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")

    res = automap.generate(
        mdir, bpw=3.00, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    groups = res["width_map"]["groups"]
    e0_bits = [automap.WIDTH_BITS_20[groups[f"model.layers.{l}.mlp.experts.0.down"]] for l in range(n_layers)]
    e1_bits = [automap.WIDTH_BITS_20[groups[f"model.layers.{l}.mlp.experts.1.down"]] for l in range(n_layers)]
    assert sum(e1_bits) > sum(e0_bits), (
        f"E2E automap.generate failed to apply within-domain usage*energy: e1={e1_bits}, e0={e0_bits}"
    )


def test_depth_rebalance_zero_layer_warns_and_preserves_remaining_layers(tmp_path: Path):
    """One zero-valued MoE layer must NOT silently turn off depth rebalancing for the whole model:
    it must warn explicitly and still rebalance the remaining positive layers; non-finite must raise."""
    n_layers, n_experts = 12, 8
    mdir = _make_moe_model(tmp_path / "m_zero_l", n_layers=n_layers, n_experts=n_experts)
    info = automap.inspect_model(mdir, fmt="2.0-dev")

    def _make_curves(zero_layers: set[int]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for u in info["units"]:
            if u.is_expert and u.layer in zero_layers:
                out[u.uid] = {"fq2": 0.0, "fq3": 0.0, "fq4": 0.0}
            else:
                early_bias = 4.0 * math.exp(-0.22 * u.layer)
                out[u.uid] = {"fq2": 0.08 * early_bias, "fq3": 0.02 * early_bias, "fq4": 0.005 * early_bias}
        return out

    # 1. Single zero layer: warns explicitly AND still rebalances the other 11 layers!
    c1 = _make_curves({5})
    warns: list[str] = []
    with pytest.warns(RuntimeWarning, match="zero measured sensitivity"):
        mults = global_alloc.apply_depth_rebalance(c1, info["units"], fmt="2.0-dev", beta=1.2, warnings_out=warns)
    assert len(mults) == n_layers - 1 and 5 not in mults
    assert mults[n_layers - 1] > mults[0] * 2.0
    assert any("layer(s) had zero measured sensitivity" in w for w in warns)

    # 2. Too many zero layers (< min_layers positive): warns explicitly rather than failing silently
    c2 = _make_curves({0, 1, 2, 3, 4, 5})
    warns2: list[str] = []
    with pytest.warns(RuntimeWarning, match="depth rebalance skipped"):
        mults2 = global_alloc.apply_depth_rebalance(c2, info["units"], fmt="2.0-dev", beta=1.2, warnings_out=warns2)
    assert mults2 == {}
    assert any("depth rebalance skipped" in w for w in warns2)

    # 3. Non-finite sensitivity raises ValueError loudly (planted fault control)
    c3 = _make_curves(set())
    first_exp = next(u.uid for u in info["units"] if u.is_expert)
    c3[first_exp]["fq3"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        global_alloc.apply_depth_rebalance(c3, info["units"], fmt="2.0-dev", beta=1.2)
