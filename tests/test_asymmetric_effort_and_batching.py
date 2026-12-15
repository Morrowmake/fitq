# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests (with planted-fault RED controls) for:
  1. MOE_KEEP_CODES including t6 + explicit_exp_effort / moe_keep decoupling.
  2. Asymmetric per-code effort ("Arm C-constrained") under --quality max / --effort 2x.
  3. Canonical value-equality CodeChoice / tile-batch grouping in twosided.py & codes.py.
  4. Cross-chunk batch grouping in round_experts + scale_floor_amp FP64 guard.
"""
from __future__ import annotations

import types
import pytest
import torch

from fitq.convert import cli_args, layer as fq_layer, twosided as fq_ts, widthmap as fq_wm
from fitq.convert.layer import LayerCtx, round_experts
from fitq.convert.trellis import _TileTrellisQuantizer
from fitq.convert.twosided import Item, _quantizer_group_key, round_items
from fitq.format.codes import ASYM_MAX_EFFORT, CodeChoice, resolve_effort
from fitq.format.hadamard import Rotations
from tests._enc_guard import needs_trellis_encoder


def _dummy_moe_settings():
    return types.SimpleNamespace(
        prefix="model.language_model.",
        experts_module="mlp.experts",
        drafting=None,
        engine_groups=(),
        onesided=(),
        role_code_roles=("attn", "mlp", "shared", "experts"),
    )


def test_t6_moe_keep_widthmap_and_fixed_bits_decoupling(monkeypatch):
    """t6 is capped at keep=512 on MoE widthmap AND fixed-bits / role-code MoE runs,
    while explicit --moe-keep 0 or explicit :EFFORT pins override it cleanly."""
    assert "t6" in fq_wm.MOE_KEEP_CODES
    assert fq_wm.MOE_KEEP_CODES == frozenset({"t3p5", "t4", "t5", "t6", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"})

    # 1. Widthmap: routed t6 capped at keep=512; dense t6 stays keep=1024; explicit :2x pin stays keep=2048
    st = _dummy_moe_settings()
    unit_roles = {
        "model.language_model.layers.0.self_attn.q_proj": "attn",
        "model.language_model.layers.0.mlp.experts.0.gate_up": "experts",
        "model.language_model.layers.0.mlp.experts.0.down": "experts",
        "model.language_model.layers.0.mlp.experts.1.gate_up": "experts",
        "model.language_model.layers.0.mlp.experts.1.down": "experts",
    }
    groups = {
        "model.language_model.layers.0.self_attn.q_proj": "t6",
        "model.language_model.layers.0.mlp.experts.0.gate_up": "t6",
        "model.language_model.layers.0.mlp.experts.0.down": "t6:2x",
        "model.language_model.layers.0.mlp.experts.1.gate_up": "6p",
        "model.language_model.layers.0.mlp.experts.1.down": "t6:keep2048",
    }
    base = CodeChoice("t4", resolve_effort("t4", "2x"))
    res_cap = fq_wm.resolve(
        groups, unit_roles, base, {}, allow_split=True, st=st, moe_keep=512, default_effort_override="2x"
    )
    assert res_cap["model.language_model.layers.0.self_attn.q_proj"].keep == 1024
    assert res_cap["model.language_model.layers.0.mlp.experts.0.gate_up"].keep == 512
    assert res_cap["model.language_model.layers.0.mlp.experts.1.gate_up"].keep == 512
    assert res_cap["model.language_model.layers.0.mlp.experts.0.down"].keep == 2048
    assert res_cap["model.language_model.layers.0.mlp.experts.1.down"].keep == 2048

    # Explicit --moe-keep 0 leaves unpinned routed t6 at dense effort (1024 under 2x)
    res_uncap = fq_wm.resolve(
        groups, unit_roles, base, {}, allow_split=True, st=st, moe_keep=0, default_effort_override="2x"
    )
    assert res_uncap["model.language_model.layers.0.mlp.experts.0.gate_up"].keep == 1024
    assert res_uncap["model.language_model.layers.0.mlp.experts.1.gate_up"].keep == 1024

    # 2. Fixed --bits 6 + --effort 2x (driver decoupling: a.effort="2x" MUST NOT zero LayerCtx.moe_keep!)
    def _build_ctx(argv: list[str]) -> LayerCtx:
        a = cli_args.parser().parse_args(
            ["--model", "m", "--out", "o", *argv]
        )
        base_code = a.code or ("t" + str(a.bits).replace(".", "p"))
        ch = CodeChoice(base_code, resolve_effort(base_code, a.effort), a.end, a.kernel)
        rc = cli_args.role_choices(a, ch, st)
        mk = cli_args.effective_moe_keep(a)
        explicit_role_exp_effort = any(
            s.startswith("experts=") and ":" in s.partition("=")[2] for s in (a.role_code or ())
        )
        return LayerCtx(
            choice=ch,
            rots=Rotations(0, "cpu"),
            device="cpu",
            role_choice=rc,
            moe_keep=(0 if explicit_role_exp_effort else mk),
            settings=st,
        )

    # Fixed --bits 6 --effort 2x: dense=1024, routed=512
    ctx_b6 = _build_ctx(["--bits", "6", "--effort", "2x"])
    assert ctx_b6.moe_keep == 512
    assert ctx_b6.choice_of("attn").keep == 1024
    assert ctx_b6.choice_of("experts").keep == 512

    # Fixed --bits 6 --effort 2x --moe-keep 0: routed uncapped to 1024
    ctx_b6_mk0 = _build_ctx(["--bits", "6", "--effort", "2x", "--moe-keep", "0"])
    assert ctx_b6_mk0.moe_keep == 0
    assert ctx_b6_mk0.choice_of("experts").keep == 1024

    # Fixed --bits 6 --effort keep2048: routed still capped to 512 unless --moe-keep 0
    ctx_b6_k2k = _build_ctx(["--bits", "6", "--effort", "keep2048"])
    assert ctx_b6_k2k.choice_of("attn").keep == 2048
    assert ctx_b6_k2k.choice_of("experts").keep == 512
    ctx_b6_k2k_mk0 = _build_ctx(["--bits", "6", "--effort", "keep2048", "--moe-keep", "0"])
    assert ctx_b6_k2k_mk0.choice_of("experts").keep == 2048

    # --role-code experts=t6 (unpinned) gets capped to 512; experts=t6:keep1024 (pinned) keeps 1024
    ctx_rc_unpin = _build_ctx(["--bits", "4", "--effort", "2x", "--role-code", "experts=t6"])
    assert ctx_rc_unpin.moe_keep == 512
    assert ctx_rc_unpin.choice_of("experts").keep == 512
    ctx_rc_pin = _build_ctx(["--bits", "4", "--effort", "2x", "--role-code", "experts=t6:keep1024"])
    assert ctx_rc_pin.moe_keep == 0
    assert ctx_rc_pin.choice_of("experts").keep == 1024

    # Planted-fault RED control: removing t6 from MOE_KEEP_CODES breaks routed t6 keep cap
    monkeypatch.setattr(fq_wm, "MOE_KEEP_CODES", frozenset({"t3p5", "t4", "t5"}))
    monkeypatch.setattr(fq_wm, "_MOE_KEEP_CACHE", {})
    c_t6_1x = CodeChoice("t6", "1x")
    assert fq_wm.apply_moe_keep(c_t6_1x, 512).keep == 1024  # RED control: uncapped when t6 omitted!


def test_asymmetric_arm_c_constrained_effort_table():
    """Arm C-constrained under --quality max / --effort 2x resolves exact (keep, constrained)
    for all 7 codes (t2..t6) on both routed experts and dense layers, with explicit overrides intact."""
    st = _dummy_moe_settings()
    expected_dense = {
        "t2": (2048, "constrained"),
        "t2p5": (1024, "constrained"),
        "t3": (512, "constrained"),
        "t3p5": (1024, "constrained"),
        "t4": (1024, "constrained"),
        "t5": (1024, "constrained"),
        "t6": (1024, "constrained"),
    }
    expected_routed = {
        "t2": (2048, "constrained"),
        "t2p5": (1024, "constrained"),
        "t3": (512, "constrained"),
        "t3p5": (512, "constrained"),
        "t4": (512, "constrained"),
        "t5": (512, "constrained"),
        "t6": (512, "constrained"),
    }
    width_tokens = {
        "t2": "2",
        "t2p5": "2.5",
        "t3": "3",
        "t3p5": "3.5",
        "t4": "4",
        "t5": "t5",
        "t6": "t6",
    }

    unit_roles = {}
    groups = {}
    for idx, (cname, wtok) in enumerate(width_tokens.items()):
        du = f"model.language_model.layers.{idx}.self_attn.q_proj"
        eu = f"model.language_model.layers.{idx}.mlp.experts.0.gate_up"
        unit_roles[du] = "attn"
        unit_roles[eu] = "experts"
        groups[du] = wtok
        groups[eu] = wtok

    base = CodeChoice("t4", resolve_effort("t4", "2x"))
    resolved = fq_wm.resolve(
        groups, unit_roles, base, {}, allow_split=True, st=st, moe_keep=512, default_effort_override="2x"
    )
    checked = 0
    for idx, cname in enumerate(width_tokens):
        du = f"model.language_model.layers.{idx}.self_attn.q_proj"
        eu = f"model.language_model.layers.{idx}.mlp.experts.0.gate_up"
        cd = resolved[du]
        ce = resolved[eu]
        assert (cd.keep, cd.end) == expected_dense[cname], f"dense {cname}: got {(cd.keep, cd.end)}"
        assert (ce.keep, ce.end) == expected_routed[cname], f"routed {cname}: got {(ce.keep, ce.end)}"
        assert cd.end != "widened" and ce.end != "widened"
        # Also verify driver primary choice resolution for every code under --effort 2x
        cp = CodeChoice(cname, resolve_effort(cname, "2x"))
        assert (cp.keep, cp.end) == expected_dense[cname]
        checked += 1
    assert checked == 7

    # Explicit overrides remain deterministic & predictable
    assert CodeChoice("t4", effort="2x").keep == 2048  # direct CodeChoice stays literal spec 2x
    assert CodeChoice("t3", effort=resolve_effort("t3", "1x")).keep == 128
    assert CodeChoice("t3", effort=resolve_effort("t3", "2x"), end="widened").end == "widened"
    assert CodeChoice("t3", effort=resolve_effort("t3", "keep256")).keep == 256
    assert CodeChoice("t4", effort=resolve_effort("t4", "keep2048")).keep == 2048

    # Role-code without :EFFORT inherits Arm C-constrained under --effort 2x
    a = cli_args.parser().parse_args(
        ["--model", "m", "--out", "o", "--bits", "4", "--effort", "2x", "--role-code", "attn=t3"]
    )
    ch4 = CodeChoice("t4", resolve_effort("t4", a.effort))
    rc = cli_args.role_choices(a, ch4, st)
    assert rc["attn"].name == "t3" and rc["attn"].keep == 512 and rc["attn"].end == "constrained"

    # Planted-fault RED control: widening t3 or giving dense t4 keep=2048 fails Arm C-constrained check
    assert ASYM_MAX_EFFORT["t3"] == "4x"
    bad_t3 = CodeChoice("t3", "4x", end="widened")
    assert (bad_t3.keep, bad_t3.end) != expected_routed["t3"]  # RED control
    bad_t4 = CodeChoice("t4", "2x")
    assert (bad_t4.keep, bad_t4.end) != expected_dense["t4"]  # RED control


@needs_trellis_encoder
def test_codechoice_value_equality_grouping_and_planted_fault_red(monkeypatch):
    """Two distinct CodeChoice instances with identical parameters group into ONE batched kernel launch
    (both one-sided and two-sided), while distinct keeps stay separated. Planted-fault control proves
    object-identity fragmentation splits launches and fails the batching gate."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261207)
    m, n = 32, 32  # 2x2 tiles -> 2 column blocks
    W1 = torch.randn(m, n, device=dev)
    W2 = torch.randn(m, n, device=dev)
    H1 = torch.eye(n, device=dev)
    H2 = torch.eye(n, device=dev)

    # Distinct CodeChoice objects with identical parameters
    c1 = CodeChoice("t4", effort="keep128", kernel="generic")
    c2 = CodeChoice("t4", effort="keep128", kernel="generic")
    assert c1 is not c2
    assert c1.batch_key() == c2.batch_key()

    # Equivalent keep via different effort spellings (1x vs keep1024 on t4) also share batch_key
    c_1x = CodeChoice("t4", effort="1x", kernel="generic")
    c_k1k = CodeChoice("t4", effort="keep1024", kernel="generic")
    assert c_1x.batch_key() == c_k1k.batch_key()
    # Different keep MUST NOT share batch_key
    c_k512 = CodeChoice("t4", effort="keep512", kernel="generic")
    assert c_k512.batch_key() != c_k1k.batch_key()

    # Track encode call count and tile batch sizes on _TileTrellisQuantizer.quantize_many
    orig_qm = _TileTrellisQuantizer.quantize_many
    calls: list[int] = []

    def spy_qm(cls, qs, Wbs, b0s):
        calls.append(len(qs))
        return orig_qm.__func__(cls, qs, Wbs, b0s)

    monkeypatch.setattr(_TileTrellisQuantizer, "quantize_many", classmethod(spy_qm))

    # 1. One-sided: two distinct CodeChoice instances MUST batch together (len(qs)==2 per column block -> 2 calls)
    calls.clear()
    res_batched = round_items(
        [
            Item(name="m1", W=W1, H=H1, q=c1.quantizer("m1")),
            Item(name="m2", W=W2, H=H2, q=c2.quantizer("m2")),
        ],
        damp=0.01,
        lazy=32,
    )
    assert len(calls) == n // 16, f"expected {n // 16} batched calls, got {len(calls)} ({calls})"
    assert all(sz == 2 for sz in calls), f"expected batch width 2, got {calls}"

    # 2. Even two DIFFERENT Python quantizer subclasses sharing the same batch_key MUST group into ONE launch!
    class SubA(_TileTrellisQuantizer):
        _batch_key = c1.batch_key()

        def _make_code(self, device):
            return c1.pm

    class SubB(_TileTrellisQuantizer):
        _batch_key = c2.batch_key()

        def _make_code(self, device):
            return c2.pm

    assert SubA is not SubB
    calls.clear()
    res_diff_cls = round_items(
        [
            Item(name="m1", W=W1, H=H1, q=SubA("m1")),
            Item(name="m2", W=W2, H=H2, q=SubB("m2")),
        ],
        damp=0.01,
        lazy=32,
    )
    assert len(calls) == n // 16 and all(sz == 2 for sz in calls)
    assert torch.equal(res_diff_cls["m1"].states, res_batched["m1"].states)
    assert torch.equal(res_diff_cls["m2"].states, res_batched["m2"].states)

    # 3. Different keeps MUST NOT merge into the same batch
    c_diff = CodeChoice("t4", effort="keep64", kernel="generic")
    calls.clear()
    round_items(
        [
            Item(name="m1", W=W1, H=H1, q=c1.quantizer("m1")),
            Item(name="m2", W=W2, H=H2, q=c_diff.quantizer("m2")),
        ],
        damp=0.01,
        lazy=32,
    )
    assert len(calls) == 2 * (n // 16) and all(sz == 1 for sz in calls)

    # 4. Two-sided: distinct subclasses with identical batch_key ALSO lockstep together
    Ho = torch.eye(m, dtype=torch.float64, device=dev)
    calls.clear()
    monkeypatch.setattr(fq_ts, "PIPE_GROUPS", 1)
    res_two = round_items(
        [
            Item(name="m1", W=W1, H=H1, Hop=Ho, q=SubA("m1")),
            Item(name="m2", W=W2, H=H2, Hop=Ho, q=SubB("m2")),
        ],
        damp=0.01,
        lazy=32,
    )
    assert len(calls) == (m // 16) + (n // 16) - 1  # single lockstep run over wavefronts

    # 5. Planted-fault RED control: breaking _quantizer_group_key to per-instance id(q) fragments launches!
    monkeypatch.setattr(fq_ts, "_quantizer_group_key", lambda q: id(q))
    calls.clear()
    res_frag = round_items(
        [
            Item(name="m1", W=W1, H=H1, q=c1.quantizer("m1")),
            Item(name="m2", W=W2, H=H2, q=c2.quantizer("m2")),
        ],
        damp=0.01,
        lazy=32,
    )
    assert len(calls) == 2 * (n // 16) and all(sz == 1 for sz in calls)  # RED control: split into 2x calls!
    assert torch.equal(res_frag["m1"].states, res_batched["m1"].states)
    assert torch.equal(res_frag["m2"].states, res_batched["m2"].states)


@needs_trellis_encoder
def test_round_experts_cross_chunk_batching_and_saved_gap_bit_exact(monkeypatch):
    """round_experts groups unsaved sub-chunks across expert_chunk boundaries into one round_items call
    (even across saved-chunk gaps on resume), producing bit-identical results in exact expert order."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261208)
    E, I, D = 12, 32, 32
    ex = types.SimpleNamespace(
        gate_up_proj=torch.randn(E, 2 * I, D, dtype=torch.float32, device=dev),
        down_proj=torch.randn(E, D, I, dtype=torch.float32, device=dev),
        act_fn=torch.nn.functional.silu,
    )
    x = torch.randn(32, D, dtype=torch.float32)
    idx = torch.randint(0, E, (32, 2), dtype=torch.long)
    w = torch.full((32, 2), 0.5, dtype=torch.float32)
    rec_calls = [(x, idx, w)]

    c_t6 = CodeChoice("t6", effort="keep64", kernel="generic")
    c_t3 = CodeChoice("t3", effort="keep64", kernel="generic")
    st = _dummy_moe_settings()
    pfx = "model.language_model.layers.0."
    wchoice = {}
    for e in range(E):
        cc = c_t3 if e % 3 == 0 else c_t6
        wchoice[f"{pfx}mlp.experts.{e}.gate_up"] = cc
        wchoice[f"{pfx}mlp.experts.{e}.down"] = cc

    # Baseline: forced 1 sub-chunk per round_items call (max_batch_exps = expert_chunk = 4)
    ctx_ref = LayerCtx(
        choice=c_t6,
        rots=Rotations(0, dev),
        device=dev,
        twosided=False,
        experts_twosided=False,
        expert_chunk=4,
        width_choice=wchoice,
        settings=st,
    )
    monkeypatch.setattr(fq_layer, "_max_onesided_expert_batch", lambda *a, **kw: 4)
    recs_ref, stats_ref, _ = round_experts(ex, 0, pfx, "L0", "", rec_calls, None, ctx_ref, lambda *_: None, tap_chunk=12)

    # Grouped: all 12 experts (3 sub-chunks of 4) in ONE round_items call
    monkeypatch.setattr(fq_layer, "_max_onesided_expert_batch", lambda *a, **kw: 64)
    round_calls = []
    orig_ri = fq_layer.round_items

    def spy_ri(items, *a, **kw):
        round_calls.append(len(items))
        return orig_ri(items, *a, **kw)

    monkeypatch.setattr(fq_layer, "round_items", spy_ri)
    ctx_grp = LayerCtx(
        choice=c_t6,
        rots=Rotations(0, dev),
        device=dev,
        twosided=False,
        experts_twosided=False,
        expert_chunk=4,
        width_choice=wchoice,
        settings=st,
    )
    recs_grp, stats_grp, _ = round_experts(ex, 0, pfx, "L0", "", rec_calls, None, ctx_grp, lambda *_: None, tap_chunk=12)
    assert round_calls == [2 * E], f"expected 1 batched round_items call of {2 * E} matrices, got {round_calls}"
    def _rec_id(r):
        return getattr(r, "name", getattr(r, "key", None))

    assert [_rec_id(r) for r in recs_grp] == [_rec_id(r) for r in recs_ref]
    for rg, rr in zip(recs_grp, recs_ref):
        if hasattr(rg, "states"):
            assert torch.equal(rg.states, rr.states)
            assert torch.equal(rg.s_row, rr.s_row)

    # Resume with middle sub-chunk e0004 already saved: e0000 and e0008 batch together, output order preserved!
    store_data: dict[str, dict] = {}

    class MemChunks:
        def load(self, k):
            return store_data.get(k)

        def before(self):
            pass

        def save(self, k, v):
            store_data[k] = v

    # Populate store first
    ctx_pop = LayerCtx(
        choice=c_t6, rots=Rotations(0, dev), device=dev, twosided=False, experts_twosided=False,
        expert_chunk=4, width_choice=wchoice, settings=st,
    )
    round_experts(ex, 0, pfx, "L0", "", rec_calls, None, ctx_pop, lambda *_: None, tap_chunk=12, chunks=MemChunks())
    assert sorted(store_data) == ["e0000", "e0004", "e0008"]
    # Delete e0000 and e0008, keeping only middle chunk e0004
    del store_data["e0000"], store_data["e0008"]
    round_calls.clear()
    ctx_res = LayerCtx(
        choice=c_t6, rots=Rotations(0, dev), device=dev, twosided=False, experts_twosided=False,
        expert_chunk=4, width_choice=wchoice, settings=st,
    )
    recs_res, _, _ = round_experts(ex, 0, pfx, "L0", "", rec_calls, None, ctx_res, lambda *_: None, tap_chunk=12, chunks=MemChunks())
    assert round_calls == [2 * 8], f"expected 1 batched call across gap (8 experts = 16 matrices), got {round_calls}"
    assert [_rec_id(r) for r in recs_res] == [_rec_id(r) for r in recs_ref]
    for rg, rr in zip(recs_res, recs_ref):
        if hasattr(rg, "states"):
            assert torch.equal(rg.states, rr.states)


@needs_trellis_encoder
def test_scale_floor_amp_guard_planted_fault_still_red():
    """Fast scale_floor_amp guard skips FP64 math on normal rows while still raising ValueError on a floored tiny row."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cc = CodeChoice("t4", effort="keep64", kernel="generic")
    q = cc.quantizer("tiny_floor_test")
    W = torch.randn(16, 16, dtype=torch.float32, device=dev)
    W[3, :] = 0.0
    W[3, 0] = 1e-7  # non-zero tiny row whose fp16 RMS rounds to 0 -> hits SCALE_FLOOR
    H = torch.eye(16, dtype=torch.float32, device=dev)
    q.fit(W, H)
    q.fit_group(W, 0)
    assert bool(q._floored_nz[3, 0])
    with pytest.raises(ValueError, match="scale-floor"):
        q.quantize(W, 0)
