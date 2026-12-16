# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Targeted unit tests + planted-fault RED controls for routed output-perturbation energy and per-expert automap."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import auto_sensitivity, automap
from fitq.budget.rules import WIDTH_BITS, WIDTH_MSE


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_moe_headers(
    model_dir: Path,
    *,
    n_layers: int = 4,
    D: int = 64,
    I: int = 64,
    V: int = 256,
    n_experts: int = 16,
    top_k: int = 2,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps({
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
        "vocab_size": V,
        "tie_word_embeddings": False,
    }))
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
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
    _write_st_header(model_dir / "model.safetensors", tensors)


class _ImpactSkewMoEExperts(nn.Module):
    """MoE experts where all experts have IDENTICAL weight Frobenius norms (flat ||Q-W||/||W||),
    yet experts 0..1 have ~100x larger residual-stream impact than experts 2..3 via routing weights
    and down-projection / activation alignment."""

    def __init__(self, E: int, D: int, I: int, *, use_post_norm: bool = False):
        super().__init__()
        self.num_experts = E
        g = torch.Generator().manual_seed(1234)
        gu = torch.randn(E, 2 * I, D, generator=g) * 0.2
        dn = torch.randn(E, D, I, generator=g) * 0.2
        # Normalize every expert to IDENTICAL Frobenius norm so ||Q-W||/||W|| is flat across experts!
        for e in range(E):
            gu[e] = gu[e] / gu[e].norm().clamp_min(1e-6) * 2.0
            dn[e] = dn[e] / dn[e].norm().clamp_min(1e-6) * 2.0
        # Amplify experts 0..1 by 10x in weight scale (which leaves RELATIVE ||Q-W||/||W|| invariant!)
        # so residual-stream perturbation ||g_e (y_{q,e} - y_{0,e})||^2 is ~100x-10000x larger on experts 0..1!
        gu[0] *= 6.0
        gu[1] *= 6.0
        dn[0] *= 6.0
        dn[1] *= 6.0
        self.gate_up_proj = nn.Parameter(gu)
        self.down_proj = nn.Parameter(dn)
        self.act_fn = F.silu
        if use_post_norm:
            self.post_expert_norm = self._PerExpertNorm(E, D)

    class _PerExpertNorm(nn.Module):
        def __init__(self, E: int, D: int):
            super().__init__()
            w = torch.ones(E, D)
            w[0] *= 5.0
            w[1] *= 5.0
            self.weight = nn.Parameter(w)

        def forward(self, y: torch.Tensor, e: int) -> torch.Tensor:
            rms = y.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            return (y.float() * rms).to(y.dtype) * self.weight[e]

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
            g, u = gu[:, :inter], gu[:, inter:]
            h = self.act_fn(g) * u
            ye = F.linear(h, self.down_proj[e])
            if hasattr(self, "post_expert_norm"):
                ye = self.post_expert_norm(ye, e)
            out.index_add_(0, tp, ye * w_flat[tp, kp].unsqueeze(-1))
        return out.reshape(orig_shape)


class _BalancedRouterMoEMlp(nn.Module):
    """Routes EVERY token uniformly to all 4 experts (identical hit counts!), isolating pure output impact."""

    def __init__(self, E: int, D: int, I: int, *, use_post_norm: bool = False):
        super().__init__()
        self.E = E
        self.gate = nn.Linear(D, E, bias=False)
        self.experts = _ImpactSkewMoEExperts(E, D, I, use_post_norm=use_post_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        # Balanced deterministic routing: every expert gets exact same hit count & equal g_e = 0.5!
        T = B * S
        idx = torch.tensor([[0, 1] if (t % 2 == 0) else [2, 3] for t in range(T)], device=x.device, dtype=torch.long)
        wts = torch.full((T, 2), 0.5, device=x.device, dtype=x.dtype)
        return self.experts(x.reshape(T, -1), idx, wts).reshape(B, S, -1)


class _TinyImpactLayer(nn.Module):
    def __init__(self, E: int, D: int, I: int, *, use_post_norm: bool = False):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(D, D, bias=False)
        self.self_attn.k_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.v_proj = nn.Linear(D, D // 2, bias=False)
        self.self_attn.o_proj = nn.Linear(D, D, bias=False)
        self.mlp = _BalancedRouterMoEMlp(E, D, I, use_post_norm=use_post_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.self_attn.o_proj(self.self_attn.q_proj(x) * 0.05)
        h = x + a
        return h + self.mlp(h)


def _make_impact_arch(n_layers: int = 2, E: int = 4, D: int = 32, I: int = 32, V: int = 64, *, use_post_norm: bool = False):
    class _Arch:
        def __init__(self):
            torch.manual_seed(99)
            self._emb = nn.Embedding(V, D)
            self._head = torch.randn(V, D) * 0.1
            self._layers = [_TinyImpactLayer(E, D, I, use_post_norm=use_post_norm) for _ in range(n_layers)]
            self.schedule = [(l, 0) for l in range(n_layers)]
            self.layer_types = ["full_attention"] * n_layers
            self.read_pool = None

        def embed(self, ids):
            return self._emb(ids)

        def read_layer(self, l: int, pool=None):
            return {k: v.detach().clone() for k, v in self._layers[l].state_dict().items()}

        def build_layer(self, l: int, raw: dict | None = None):
            m = _TinyImpactLayer(E, D, I, use_post_norm=use_post_norm)
            m.load_state_dict(raw if raw is not None else self._layers[l].state_dict())
            return m

        def layer_prefix(self, l: int):
            return f"model.layers.{l}."

        def experts(self, mod):
            return mod.mlp.experts

        def router(self, mod):
            return mod.mlp.gate

        def run_layer(self, mod, l, x, ids, app: int | None = None):
            return mod(x)

        def final(self, x):
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def head_weight(self):
            return self._head

        def logits(self, h, W):
            return h @ W.T

    return _Arch


def test_routed_energy_separates_high_vs_low_impact_experts_where_rel_err_is_flat(tmp_path: Path, monkeypatch):
    """auto_sensitivity records per-expert routed output-perturbation energy separately for gate_up & down,
    clearly separating high-impact experts (0,1) from low-impact experts (2,3) even when BOTH route counts
    AND relative weight error ||Q-W||/||W|| are completely flat! Also verifies sharded merge bit-exactness
    and post_expert_norm (Ergo-like) support."""
    import fitq.convert.arch as conv_arch

    mdir = tmp_path / "m_impact"
    _make_moe_headers(mdir, n_layers=2, D=32, I=32, V=64, n_experts=4, top_k=2)
    tdir = tmp_path / "t_impact"
    tdir.mkdir()
    g = torch.Generator().manual_seed(55)
    # 8 rows x 32 tokens (4 code + 4 tools -> 64 hits/expert/domain, above the 16-hit empirical-Bayes prior)
    torch.save(torch.randint(0, 64, (8, 32), generator=g, dtype=torch.long), tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(json.dumps({
        "rows": 8, "seq_len": 32,
        "row_categories": ["code", "code", "code", "code", "tools", "tools", "tools", "tools"],
    }))

    ArchCls = _make_impact_arch(n_layers=2, E=4, D=32, I=32, V=64, use_post_norm=False)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls())

    res = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sens_1s", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
    )
    doc = res["document"]
    assert "routed_energy" in doc
    re_doc = doc["routed_energy"]
    assert set(re_doc.keys()) == {"gate_up", "down", "counts"}

    # Exact hit-count parity with route_counts when route_rows == max_rows
    assert re_doc["counts"] == doc["route_counts"]

    for l_str in ("0", "1"):
        # Confirm planted setup: BOTH route counts AND expert_errors (||Q-W||/||W||) are flat!
        rc_code = doc["route_counts"]["code"][l_str]
        assert rc_code == [64, 64, 64, 64], rc_code
        ee_gu = doc["expert_errors"][f"L{l_str}.experts.gate_up"]
        ee_dn = doc["expert_errors"][f"L{l_str}.experts.down"]
        # Relative weight error max/min is near 1.0 (completely flat!)
        assert max(ee_gu) / min(ee_gu) < 1.35, ee_gu
        assert max(ee_dn) / min(ee_dn) < 1.35, ee_dn

        # Routed output-perturbation energy MUST strongly separate high-impact (0,1) vs low-impact (2,3)!
        for kind in ("gate_up", "down"):
            e_vec = [re_doc[kind]["code"][l_str][i] + re_doc[kind]["tools"][l_str][i] for i in range(4)]
            hot_min = min(e_vec[0], e_vec[1])
            cold_max = max(e_vec[2], e_vec[3])
            assert hot_min > 50.0 * cold_max, f"L{l_str}.{kind}: routed energy failed to separate hot vs cold: {e_vec}"

    # Multi-shard (0/2 + 1/2) merge MUST match 1-shard routed_energy bit-exactly!
    cc_dir = tmp_path / "cc_re"
    auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sh0", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
        shard="0/2", clean_cache_dir=cc_dir,
    )
    auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sh1", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
        shard="1/2", clean_cache_dir=cc_dir,
    )
    merged = auto_sensitivity.merge_shards([tmp_path / "sh0", tmp_path / "sh1"], tmp_path / "merged")["document"]
    assert merged["routed_energy"] == doc["routed_energy"]

    # Post-expert-norm (Ergo-like) MoE family also separates high-impact experts cleanly!
    ArchPN = _make_impact_arch(n_layers=2, E=4, D=32, I=32, V=64, use_post_norm=True)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchPN())
    doc_pn = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sens_pn", device="cpu", max_rows=8, max_tokens=32, route_rows=8,
    )["document"]
    for kind in ("gate_up", "down"):
        ev_pn = [doc_pn["routed_energy"][kind]["code"]["0"][i] for i in range(4)]
        assert min(ev_pn[0], ev_pn[1]) > 10.0 * max(ev_pn[2], ev_pn[3]), (kind, ev_pn)

    # Downstream automap consumes routed_energy and assigns strictly wider codes to experts 0,1 than 2,3!
    # Planted-fault RED control: stripping routed_energy (leaving flat route_counts + flat expert_errors)
    # loses the high-impact expert preference!
    gen_re = automap.generate(
        mdir, bpw=3.75, alloc="sensitivity", sensitivity_dir=tmp_path / "sens_1s", per_expert=True, allow_lowbit=False,
    )
    wm_re = gen_re["width_map"]["groups"]
    strict_sep_units = 0
    for layer_idx in (0, 1):
        for kind in ("gate_up", "down"):
            w_hot = [WIDTH_BITS[wm_re[f"model.layers.{layer_idx}.mlp.experts.{e}.{kind}"]] for e in (0, 1)]
            w_cold = [WIDTH_BITS[wm_re[f"model.layers.{layer_idx}.mlp.experts.{e}.{kind}"]] for e in (2, 3)]
            assert sum(w_hot) > sum(w_cold) and min(w_hot) >= max(w_cold), (
                f"L{layer_idx}.{kind} with routed_energy failed to protect hot experts: hot={w_hot}, cold={w_cold}"
            )
            if min(w_hot) > max(w_cold):
                strict_sep_units += 1
    assert strict_sep_units >= 3, f"expected >=3/4 units with strict hot>cold separation, got {strict_sep_units}"

    sens_stripped = tmp_path / "sens_no_re"
    sens_stripped.mkdir()
    doc_no_re = dict(doc)
    doc_no_re.pop("routed_energy")
    (sens_stripped / "sensitivity.json").write_text(json.dumps(doc_no_re))
    gen_flat = automap.generate(
        mdir, bpw=3.75, alloc="sensitivity", sensitivity_dir=sens_stripped, per_expert=True, allow_lowbit=False,
    )
    wm_flat = gen_flat["width_map"]["groups"]
    # Without routed_energy (flat route_counts + flat expert_errors), experts cannot achieve the same clean hot > cold split!
    hot_beat_all = True
    for layer_idx in (0, 1):
        for kind in ("gate_up", "down"):
            if f"model.layers.{layer_idx}.mlp.experts.{kind}" in wm_flat:
                hot_beat_all = False
            else:
                wh = [WIDTH_BITS[wm_flat[f"model.layers.{layer_idx}.mlp.experts.{e}.{kind}"]] for e in (0, 1)]
                wc = [WIDTH_BITS[wm_flat[f"model.layers.{layer_idx}.mlp.experts.{e}.{kind}"]] for e in (2, 3)]
                if not (sum(wh) > sum(wc) and min(wh) >= max(wc)):
                    hot_beat_all = False
    assert not hot_beat_all, "planted-fault control FAILED: flat expert_errors unexpectedly separated hot vs cold!"


def test_automap_no_3bit_cliff_exact_budget_role_mses_and_backward_compat(tmp_path: Path):
    """automap enforces the t3 floor on target_mean>=3.0 (zero t2/t2p5 leakage even with allow_lowbit=True),
    splits cleanly at <3.0 (e.g. 2.5/2.75 with allow_lowbit=True) and at 3.20+ (both allow_lowbit=False/True),
    uses role-specific codes_fitq10.json MSE curves and L2+beta=0.5 weighting, preserves exact byte-budget
    conservation (+0 B), and remains backward-compatible with older sensitivity.json files."""
    mdir = tmp_path / "m_cliff"
    n_layers = 4
    E = 16
    _make_moe_headers(mdir, n_layers=n_layers, D=128, I=128, V=512, n_experts=E, top_k=2)
    info = automap.inspect_model(mdir)

    # Verify role-specific MSE curves loaded from codes_fitq10.json differ cleanly between gate_up and down
    role_mses = automap._load_expert_role_mses()
    assert set(role_mses.keys()) == {"gate_up", "down"}
    assert role_mses["gate_up"]["3"] == pytest.approx(WIDTH_MSE["3"])
    assert role_mses["down"]["3"] == pytest.approx(WIDTH_MSE["3"])
    assert role_mses["down"]["t6"] != role_mses["gate_up"]["t6"]

    # Build skewed sensitivity + route_counts + routed_energy (high spread across experts, realistic multi-domain)
    rng = np.random.default_rng(7)
    units_sens: dict[str, dict[str, float]] = {}
    rc: dict[str, dict[str, list[int]]] = {"code": {}, "tools": {}}
    re_gu: dict[str, dict[str, list[float]]] = {"code": {}, "tools": {}}
    re_dn: dict[str, dict[str, list[float]]] = {"code": {}, "tools": {}}
    for l in range(n_layers):
        l_scale = 1.0 + 0.25 * l
        for grp in ("attn_qkv", "attn_o"):
            units_sens[f"L{l}.{grp}"] = {w: round(0.02 * l_scale * WIDTH_MSE[w] / WIDTH_MSE["4"], 8) for w in automap.WIDTH_ORDER}
        for suf in ("gate_up", "down"):
            units_sens[f"L{l}.experts.{suf}"] = {w: round(0.05 * l_scale * WIDTH_MSE[w] / WIDTH_MSE["3"], 8) for w in automap.WIDTH_ORDER}
        # Strongly skewed counts & per-hit routed energy (first 4 experts hot & high-impact, last 4 cold)
        base_cnt = np.array([400, 320, 260, 200, 140, 110, 90, 80, 60, 50, 45, 40, 30, 25, 20, 15], dtype=int)
        base_ehit = np.array([12.0, 9.0, 7.0, 5.0, 3.0, 2.2, 1.8, 1.4, 1.0, 0.8, 0.6, 0.5, 0.35, 0.25, 0.18, 0.12])
        for dom in ("code", "tools"):
            c_d = np.maximum(1, (base_cnt * rng.uniform(0.85, 1.15, size=E)).astype(int))
            rc[dom][str(l)] = c_d.tolist()
            re_gu[dom][str(l)] = (c_d * base_ehit * rng.uniform(0.9, 1.1, size=E)).tolist()
            re_dn[dom][str(l)] = (c_d * base_ehit * 1.15 * rng.uniform(0.9, 1.1, size=E)).tolist()
    units_sens["head"] = {"t6": 0.0002, "8": 0.0001}

    sdir_v2 = tmp_path / "sens_v2"
    sdir_v2.mkdir()
    (sdir_v2 / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1",
        "units": units_sens,
        "route_counts": rc,
        "routed_energy": {"gate_up": re_gu, "down": re_dn, "counts": rc},
    }))

    # 1. Direct _evaluate_per_expert_option splits cleanly at target_mean=3.0 and 2.5 under allow_lowbit=True
    #    within [2.0, 6.0] with exact +0 B budget conservation (<= 4 distinct codes)!
    u_ex = next(u for u in info["units"] if u.is_expert)
    rc_loaded = automap._load_route_counts(sdir_v2)
    re_loaded = automap._load_routed_energy(sdir_v2)
    assert rc_loaded is not None and re_loaded is not None
    opt_3_lb1 = automap._evaluate_per_expert_option(
        u_ex, "3", E, 2, rc_loaded, routed_energy=re_loaded, allow_lowbit=True,
    )
    assert opt_3_lb1 is not None
    ws_3 = opt_3_lb1["widths"]
    assert 2 <= len(set(ws_3)) <= 4
    assert all(2.0 - 1e-9 <= WIDTH_BITS[w] <= 6.0 + 1e-9 for w in ws_3)
    assert sum(WIDTH_BITS[w] for w in ws_3) == pytest.approx(3.0 * E, abs=1e-9)
    assert WIDTH_BITS[ws_3[0]] > WIDTH_BITS[ws_3[-1]]

    opt_25_lb1 = automap._evaluate_per_expert_option(
        u_ex, "2.5", E, 2, rc_loaded, routed_energy=re_loaded, allow_lowbit=True,
    )
    assert opt_25_lb1 is not None
    ws_25 = opt_25_lb1["widths"]
    assert len(set(ws_25)) >= 2 and len(set(ws_25)) <= 4
    assert all(2.0 - 1e-9 <= WIDTH_BITS[w] <= 6.0 + 1e-9 for w in ws_25)
    assert sum(WIDTH_BITS[w] for w in ws_25) == pytest.approx(2.5 * E, abs=1e-9)
    assert WIDTH_BITS[ws_25[0]] > WIDTH_BITS[ws_25[-1]]

    # 2. Direct _evaluate_per_expert_option at fractional mean 3.25 under allow_lowbit=False splits within [3.0, 6.0] with ZERO <3b!
    opt_325_lb0 = automap._evaluate_per_expert_option(
        u_ex, "3.25", E, 2, rc_loaded, routed_energy=re_loaded, allow_lowbit=False,
    )
    assert opt_325_lb0 is not None
    ws_325 = opt_325_lb0["widths"]
    assert len(set(ws_325)) >= 2 and len(set(ws_325)) <= 4
    assert all(3.0 - 1e-9 <= WIDTH_BITS[w] <= 6.0 + 1e-9 for w in ws_325)
    assert sum(WIDTH_BITS[w] for w in ws_325) == pytest.approx(3.25 * E, abs=1e-9)

    # 3. End-to-end automap.generate at bpw=2.85 (allow_lowbit=True) AND bpw=3.20 (BOTH allow_lowbit=False & True)
    def _audit_splits(gen_res: dict) -> tuple[int, int, int, list[str]]:
        wm = gen_res["width_map"]["groups"]
        n_split = 0
        n_tot = 0
        uni_widths: list[str] = []
        for u in info["units"]:
            if not u.is_expert:
                continue
            n_tot += 1
            base_k, suf = u.keys[0].rsplit(".", 1)
            if u.keys[0] in wm:
                assert wm[u.keys[0]] in WIDTH_BITS
                uni_widths.append(wm[u.keys[0]])
            else:
                ws = [wm[f"{base_k}.{e}.{suf}"] for e in range(E)]
                assert all(w in WIDTH_BITS for w in ws), f"invalid non-canonical width emitted: {ws}"
                assert len(set(ws)) <= 4
                if len(set(ws)) > 1:
                    n_split += 1
                else:
                    uni_widths.append(ws[0])
        return n_split, n_tot, gen_res["summary"]["lowbit_params"], uni_widths

    g285_lb1 = automap.generate(
        mdir, bpw=2.85, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=True,
    )
    sp285, tot285, _, uni285 = _audit_splits(g285_lb1)
    assert sp285 >= tot285 // 2, f"expected low-bit splits at 2.85 bpw (allow_lowbit=True), got {sp285}/{tot285} (uni={uni285})"

    g320_lb0 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=False,
    )
    sp320_0, tot320_0, lb320_0, uni320_0 = _audit_splits(g320_lb0)
    assert lb320_0 == 0, f"allow_lowbit=False leaked {lb320_0} lowbit params!"
    assert sp320_0 >= tot320_0 // 2, f"3.20 bpw (allow_lowbit=False) collapsed to uniform: {sp320_0}/{tot320_0} split"
    # Every uniform unit under allow_lowbit=False MUST be strictly on the 3.0 floor (zero cliff above 3.0!)
    assert all(w == "3" for w in uni320_0), f"non-floor uniform units at 3.20 bpw (allow_lowbit=False): {uni320_0}"

    g320_lb1 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=True,
    )
    sp320_1, tot320_1, _, uni320_1 = _audit_splits(g320_lb1)
    assert sp320_1 >= tot320_1 // 2, f"expected splits at 3.20 bpw (allow_lowbit=True), got {sp320_1}/{tot320_1} (uni={uni320_1})"

    # 4. Strict byte-cap compliance under --target-gb with fractional per-expert splits (+0 B overshoot!)
    cap_gb = g320_lb0["summary"]["predicted_gb"]
    g_cap = automap.generate(
        mdir, target_gb=cap_gb, alloc="sensitivity", sensitivity_dir=sdir_v2, per_expert=True, allow_lowbit=False,
    )
    assert g_cap["summary"]["predicted_gb"] <= cap_gb + 1e-6
    assert g_cap["summary"]["lowbit_params"] == 0
    # Recompute exact payload bytes from emitted groups and assert exact match with predicted_bpw!
    wm_cap = g_cap["width_map"]["groups"]
    recomputed_payload = 0.0
    for u in info["units"]:
        if u.is_expert and u.keys[0] not in wm_cap:
            base_k, suf = u.keys[0].rsplit(".", 1)
            per_e = u.numel // E
            recomputed_payload += sum(per_e * (WIDTH_BITS[wm_cap[f"{base_k}.{e}.{suf}"]] / 8.0) for e in range(E))
        else:
            recomputed_payload += u.payload_bytes(wm_cap[u.keys[0]])
    recomputed_bpw = round((recomputed_payload * 8.0) / float(info["mapped_params"]), 4)
    assert recomputed_bpw == g_cap["summary"]["predicted_bpw"]

    # 5. Backward compatibility with older sensitivity.json lacking routed_energy
    sdir_old = tmp_path / "sens_old"
    sdir_old.mkdir()
    (sdir_old / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1",
        "units": units_sens,
        "route_counts": rc,
    }))
    g_old = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir_old, per_expert=True, allow_lowbit=False,
    )
    sp_old, tot_old, lb_old, uni_old = _audit_splits(g_old)
    assert lb_old == 0 and sp_old >= tot_old // 2 and all(w == "3" for w in uni_old)

    # 6. Planted-fault RED control: explicit allow_lowbit=False at exact 3.0 floor with NO headroom
    #    MUST refuse splitting below 3.0 (never silently emit 2/2.5-bit weights)!
    opt_3_lb0 = automap._evaluate_per_expert_option(
        u_ex, "3", E, 2, rc_loaded, routed_energy=re_loaded, allow_lowbit=False,
    )
    assert opt_3_lb0 is None


def test_per_expert_l2_domain_symmetry_t3_floor_and_max_bits_bound():
    """Verify L2 domain voting symmetry, beta=0.5 dampening, t3 floor on target_mean>=3.0, and max_bits bound."""
    E = 16
    # Domain A ("concentrated"): 1 expert gets 1000 hits, 15 get 0.
    # Domain B ("spread"): 4 disjoint experts get 250 hits each, 12 get 0.
    # Both have identical total token mass (1000), yet under L1/mean-1 Domain A's peak would shout ~4x louder
    # than Domain B's peaks. Under L2 domain normalization (unit L2 energy per domain), Domain A's peak is only
    # ~2x (sqrt(4)) louder than Domain B's peaks, and swapping/scaling domain counts leaves u_norm invariant!
    rc_sym = {
        "concentrated": {0: [1000.0] + [0.0] * (E - 1)},
        "spread": {0: [0.0] + [250.0] * 4 + [0.0] * (E - 5)},
    }
    res_l2 = automap._compute_per_expert_usage_and_shares(0, E, rc_sym)
    assert res_l2 is not None
    u_norm, p_true = res_l2
    assert float(np.mean(u_norm)) == pytest.approx(1.0, rel=1e-6)
    assert float(np.sum(p_true)) == pytest.approx(1.0, rel=1e-6)
    # Concentrated peak vs spread peak ratio is ~2.0 (sqrt(4)), NOT ~3.9x as under L1 mean-1 normalization!
    ratio_peak = u_norm[0] / u_norm[1]
    assert 1.8 <= ratio_peak <= 2.25, f"expected L2 peak ratio ~2.0, got {ratio_peak:.3f}"
    # Scaling one domain's total hits by 10x must leave u_norm identical (scale-invariant L2 voting)
    rc_scaled = {
        "concentrated": {0: [10000.0] + [0.0] * (E - 1)},
        "spread": {0: [0.0] + [250.0] * 4 + [0.0] * (E - 5)},
    }
    res_scaled = automap._compute_per_expert_usage_and_shares(0, E, rc_scaled)
    assert res_scaled is not None
    assert np.allclose(res_scaled[0], u_norm, rtol=1e-9, atol=1e-9)

    # Same L2 symmetry holds for within-domain _compute_per_expert_joint_usage_energy (beta=1.0 -> linear energy scale)
    rc_eq = {
        "concentrated": {0: [100.0] * E},
        "spread": {0: [100.0] * E},
    }
    re_sym = {
        "gate_up": {
            "concentrated": {0: [10000.0] + [10.0] * (E - 1)},
            "spread": {0: [10.0] + [2500.0] * 4 + [10.0] * (E - 5)},
        },
        "counts": rc_eq,
    }
    eh_l2 = automap._compute_per_expert_joint_usage_energy(0, "gate_up", E, rc_eq, re_sym, beta=1.0)
    assert eh_l2 is not None
    assert float(np.mean(eh_l2)) == pytest.approx(1.0, rel=1e-6)
    eh_ratio = eh_l2[0] / eh_l2[1]
    assert 1.8 <= eh_ratio <= 2.35, f"expected L2 e_hit ratio ~2.0, got {eh_ratio:.3f}"

    # Extreme 1000x weight skew: verify unclamped [2.0, 6.0] under allow_lowbit=True (freeing super-experts to t5/t6)
    # AND strict [3.0, 6.0] floor under allow_lowbit=False (zero <3b leakage)!
    dummy_u = automap.AllocUnit("L0.experts.gate_up", 0, "experts", ("model.layers.0.mlp.experts.gate_up",), E * 64, E * 8, 1.0, is_expert=True)
    rc_extreme = {"dom": {0: [100000.0, 50000.0] + [1.0] * (E - 2)}}
    re_extreme = {
        "gate_up": {"dom": {0: [1e9, 5e8] + [1.0] * (E - 2)}},
        "counts": rc_extreme,
    }

    # 1) target_mean=3.0 under allow_lowbit=False MUST refuse lowbit drop; under allow_lowbit=True splits cleanly!
    assert automap._evaluate_per_expert_option(
        dummy_u, "3", E, 2, rc_extreme, routed_energy=re_extreme, allow_lowbit=False,
    ) is None
    opt_3 = automap._evaluate_per_expert_option(
        dummy_u, "3", E, 2, rc_extreme, routed_energy=re_extreme, allow_lowbit=True,
    )
    assert opt_3 is not None
    ws_3 = [WIDTH_BITS[w] for w in opt_3["widths"]]
    assert min(ws_3) >= 2.0 - 1e-9 and max(ws_3) <= 6.0 + 1e-9
    assert max(ws_3) >= 4.0 - 1e-9, f"unclamped 3.0 failed to promote extreme super-expert: {ws_3}"
    assert sum(ws_3) == pytest.approx(3.0 * E, abs=1e-9)

    # 2) target_mean=3.25 under allow_lowbit=False: strictly >= 3.0 (zero <3b), uncapped ceiling up to t6!
    opt_325_lb0 = automap._evaluate_per_expert_option(
        dummy_u, "3.25", E, 2, rc_extreme, routed_energy=re_extreme, allow_lowbit=False,
    )
    assert opt_325_lb0 is not None
    ws_325_lb0 = [WIDTH_BITS[w] for w in opt_325_lb0["widths"]]
    assert min(ws_325_lb0) >= 3.0 - 1e-9, f"allow_lowbit=False dropped below t3 floor: {ws_325_lb0}"
    assert max(ws_325_lb0) <= 6.0 + 1e-9
    assert sum(ws_325_lb0) == pytest.approx(3.25 * E, abs=1e-9)

    # 3) target_mean=4.0 under allow_lowbit=True: uncapped ceiling allows super-experts to reach t5/t6!
    opt_4 = automap._evaluate_per_expert_option(
        dummy_u, "4", E, 2, rc_extreme, routed_energy=re_extreme, allow_lowbit=True,
    )
    assert opt_4 is not None
    ws_4 = [WIDTH_BITS[w] for w in opt_4["widths"]]
    assert min(ws_4) >= 2.0 - 1e-9 and max(ws_4) <= 6.0 + 1e-9
    assert max(ws_4) >= 5.0 - 1e-9, f"unclamped 4.0 failed to promote super-expert to t5+: {ws_4}"
    assert sum(ws_4) == pytest.approx(4.0 * E, abs=1e-9)

    # 4) target_mean=2.75 with allow_lowbit=True: full [2.0, 6.0] with exact byte conservation!
    opt_275 = automap._evaluate_per_expert_option(
        dummy_u, "2.75", E, 2, rc_extreme, routed_energy=re_extreme, allow_lowbit=True,
    )
    assert opt_275 is not None
    ws_275 = [WIDTH_BITS[w] for w in opt_275["widths"]]
    assert min(ws_275) >= 2.0 - 1e-9 and max(ws_275) <= 6.0 + 1e-9
    assert sum(ws_275) == pytest.approx(2.75 * E, abs=1e-9)


def test_adaptive_routing_convergence_stopper_and_dead_experts(tmp_path: Path, monkeypatch):
    """Adaptive routing stopper stops early when converged, continues when tail < 10 fraction is high or
    rankings have not stabilized, stops cleanly on genuinely dead experts, and integrates end-to-end
    with run_auto_sensitivity(route_rows='auto') while preserving explicit route_rows=N verbatim."""
    E = 20

    # 1. Safety ceiling scales with n_experts / top_k and stays bounded in [192, 512]
    assert auto_sensitivity.auto_route_rows_ceiling(0, 0) == 32
    assert auto_sensitivity.auto_route_rows_ceiling(64, 8) == 192
    assert auto_sensitivity.auto_route_rows_ceiling(128, 8) == 256
    assert auto_sensitivity.auto_route_rows_ceiling(256, 8) == 512
    assert auto_sensitivity.auto_route_rows_ceiling(512, 10) == 512

    # 2. Stops early on batch 1 when tail < 10 fraction is already <= 5%
    s_early1 = auto_sensitivity._AdaptiveRoutingStopper(n_experts=E)
    rc_full = {
        "code": {"0": [20 + i * 5 for i in range(E)], "1": [15 + i * 3 for i in range(E)]},
        "math": {"0": [12 + i * 4 for i in range(E)], "1": [14 + i * 2 for i in range(E)]},
    }
    stop1, info1 = s_early1.update(rc_full)
    assert stop1 is True and info1["reason"] == "converged"
    assert info1["tail_under_min_frac"] <= 0.05

    # 3. Continues when tail < 10 fraction is high (>5%), continues if Spearman < 0.99, then stops once BOTH hold
    s_conv = auto_sensitivity._AdaptiveRoutingStopper(n_experts=E)
    # Batch 1: half of experts under 10 hits -> tail_frac = 0.50 > 0.05 -> must continue!
    b1 = [100 - 4 * i if i < 10 else 2 for i in range(E)]
    stop, st = s_conv.update({"code": {"0": b1}, "math": {"0": b1}})
    assert stop is False and st["tail_under_min_frac"] == pytest.approx(0.50)

    # Batch 2: tail_frac drops to 0.0 <= 0.05, BUT expert rankings flipped sharply -> Spearman < 0.99 -> must continue!
    b2 = list(reversed([20 + 6 * i for i in range(E)]))
    stop, st = s_conv.update({"code": {"0": b2}, "math": {"0": b2}})
    assert stop is False and st["tail_under_min_frac"] == 0.0
    assert st["mean_spearman"] is not None and st["mean_spearman"] < 0.99

    # Batch 3: tail_frac = 0.0 AND ranking matches batch 2 (Spearman = 1.0 >= 0.99) -> stops cleanly!
    b3 = [2 * x for x in b2]
    stop, st = s_conv.update({"code": {"0": b3}, "math": {"0": b3}})
    assert stop is True and st["reason"] == "converged"
    assert st["mean_spearman"] is not None and st["mean_spearman"] >= 0.99

    # 4. Stops cleanly on genuinely dead experts (25% dead forever -> tail_frac = 0.25 > 0.05 permanently,
    #    yet Spearman >= 0.995 for 2 consecutive batches stops cleanly so it never scans forever!)
    s_dead = auto_sensitivity._AdaptiveRoutingStopper(n_experts=E)
    live_base = [0] * 5 + [100 + 25 * i for i in range(E - 5)]
    # Batch 1: no prior batch -> continue
    stop, st = s_dead.update({"code": {"0": live_base}, "math": {"0": live_base}})
    assert stop is False and st["tail_under_min_frac"] == pytest.approx(0.25)
    # Batch 2: 1st consecutive Spearman >= 0.995 -> still continue (needs 2 consecutive)
    live_b2 = [0] * 5 + [2 * x for x in live_base[5:]]
    stop, st = s_dead.update({"code": {"0": live_b2}, "math": {"0": live_b2}})
    assert stop is False and st["high_stab_streak"] == 1
    assert st["mean_spearman"] is not None and st["mean_spearman"] >= 0.995
    # Batch 3: 2nd consecutive Spearman >= 0.995 -> stops cleanly!
    live_b3 = [0] * 5 + [3 * x for x in live_base[5:]]
    stop, st = s_dead.update({"code": {"0": live_b3}, "math": {"0": live_b3}})
    assert stop is True and st["reason"] == "ranking_stabilized_dead_experts"
    assert st["high_stab_streak"] == 2

    # 5. End-to-end integration with run_auto_sensitivity(route_rows="auto") vs explicit route_rows=4:
    #    With 4 experts, 2 domains, max_rows=4, max_tokens=8: after 4 rows (2 rows/dom * 8 tok = 16 tok/dom ->
    #    8 hits/expert/dom < 10!), tail_frac == 1.0 > 0.05! Adaptive streaming MUST pull an extra batch and stop
    #    early well before scanning the entire 32-row pool, while explicit route_rows=4 stays at exactly 4 rows!
    import fitq.convert.arch as conv_arch

    mdir = tmp_path / "m_adapt"
    _make_moe_headers(mdir, n_layers=2, D=32, I=32, V=64, n_experts=4, top_k=2)
    tdir = tmp_path / "t_adapt"
    tdir.mkdir()
    g = torch.Generator().manual_seed(77)
    n_avail = 32
    torch.save(torch.randint(0, 64, (n_avail, 8), generator=g, dtype=torch.long), tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(json.dumps({
        "rows": n_avail, "seq_len": 8,
        "row_categories": ["code" if i % 2 == 0 else "math" for i in range(n_avail)],
    }))
    ArchCls = _make_impact_arch(n_layers=2, E=4, D=32, I=32, V=64, use_post_norm=False)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls())
    # Use a small batch size (4 rows) so we verify early stop strictly BEFORE exhausting the 32-row pool!
    monkeypatch.setattr(auto_sensitivity, "ADAPTIVE_ROUTE_BATCH_ROWS", 4)

    doc_auto = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sens_auto", device="cpu", max_rows=4, max_tokens=8, route_rows="auto",
    )["document"]
    # Initial 4 rows gave 8 hits/expert/dom (< 10); +4 rows gave 16 hits/expert/dom (>= 10, Spearman=1.0) -> stops at 8 < 32!
    assert doc_auto["rows"] == 4
    assert doc_auto["route_rows"] == 8, f"expected adaptive early stop at 8 rows (< {n_avail}), got {doc_auto['route_rows']}"

    # Explicit --route-rows 4 MUST remain verbatim at 4 rows (never overridden by adaptive loop!)
    doc_explicit = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "sens_exp4", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
    )["document"]
    assert doc_explicit["rows"] == 4 and doc_explicit["route_rows"] == 4
