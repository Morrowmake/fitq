# SPDX-License-Identifier: Apache-2.0
"""Dead-neuron cleaning: which neurons go, block counts, compaction, and that the function is unchanged."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fitq.convert import clean_dead as cd

D, I = 32, 256


def _relu2(a):
    return F.relu(a).square()


def _swiglu(gu):
    g, u = gu.chunk(2, -1)
    return F.silu(g) * u


ACTS = {
    "relu2": (False, _relu2, cd.GateRules(z1_up=True)),
    "swiglu": (True, _swiglu, cd.GateRules(z1_up=True, z1_gate=True)),
    "gelu": (False, F.gelu, cd.GateRules(z1_up=True)),
}


def _expert(gated: bool, dead: str, seed: int = 0, dtype=torch.float32):
    """Random expert with planted dead neurons: Z2 columns, Z1 rows, and -0.0 entries."""
    g = torch.Generator().manual_seed(seed)
    gu = torch.randn((2 * I if gated else I, D), generator=g)
    dn = torch.randn((D, I), generator=g)
    if dead == "none":
        idx = torch.empty(0, dtype=torch.long)
    elif dead == "all":
        idx = torch.arange(I)
    else:
        idx = torch.randperm(I, generator=g)[:150]
    z2, z1 = idx[::2], idx[1::2]
    dn[:, z2] = 0.0
    dn[::2, z2] = -0.0
    if gated:
        gu[z1[::2]] = -0.0            # zero gate rows
        gu[I + z1[1::2]] = 0.0        # zero up rows
    else:
        gu[z1] = 0.0
    return gu.to(dtype), dn.to(dtype), idx


def _linear_fixed_tree(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T`` with a fixed left-to-right inner summation independent of output width and BLAS tiling."""
    out = torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    for k in range(x.shape[1]):
        out = out + x[:, k:k + 1] * w[:, k]
    return out


def _forward_fixed_tree(gu, dn, act, x):
    """y = sum_j down[:, j] * h_j added left to right, one neuron at a time, with fixed-order gate/up dots."""
    h = act(_linear_fixed_tree(x, gu))
    return _linear_fixed_tree(h, dn)


def test_modes_and_feature_name():
    assert cd.MODES == ("none", "zero", "empirical")
    assert cd.FEATURE == "ragged_expert_intermediate"


@pytest.mark.parametrize("name", sorted(ACTS))
@pytest.mark.parametrize("dead", ["none", "some", "all"])
def test_structural_live_finds_exactly_the_planted_neurons(name, dead):
    gated, act, rules = ACTS[name]
    gu, dn, idx = _expert(gated, dead)
    cd.check_gate_rules(act, rules, gated=gated)
    live = cd.structural_live(gu, dn, gated=gated, rules=rules)
    want = torch.ones(I, dtype=torch.bool)
    want[idx] = False
    assert torch.equal(live, want)
    # Z2 alone finds only the zero down columns.
    z2 = cd.structural_live(gu, dn, gated=gated)
    want2 = torch.ones(I, dtype=torch.bool)
    want2[idx[::2]] = False
    assert torch.equal(z2, want2)


def test_non_finite_weights_are_refused():
    gu, dn, _ = _expert(False, "some")
    dn[3, 5] = float("inf")
    with pytest.raises(cd.CleanDeadError, match="non-finite"):
        cd.structural_live(gu, dn, gated=False)
    gu, dn, _ = _expert(True, "some")
    gu[7, 1] = float("nan")
    with pytest.raises(cd.CleanDeadError, match="non-finite"):
        cd.structural_live(gu, dn, gated=True)


def test_check_gate_rules_refutes_a_wrong_listing():
    with pytest.raises(cd.CleanDeadError):
        cd.check_gate_rules(torch.sigmoid, cd.GateRules(z1_up=True), gated=False)
    plus_one = lambda gu: F.silu(gu.chunk(2, -1)[0]) * (gu.chunk(2, -1)[1] + 1.0)
    with pytest.raises(cd.CleanDeadError, match="zero up row"):
        cd.check_gate_rules(plus_one, cd.GateRules(z1_up=True), gated=True)
    cd.check_gate_rules(plus_one, cd.GateRules(z1_gate=True), gated=True)


def test_gate_rules_are_declared_by_the_experts_class_and_not_inherited():
    from fitq.convert.families import deepseek_v41, ergo, kimi_k3, ling3

    both, up = cd.GateRules(z1_up=True, z1_gate=True), cd.GateRules(z1_up=True)
    for cls, want in ((ergo.ErgoExperts, up), (deepseek_v41.DeepSeekV41Experts, both), (ling3.Experts, both),
                      (kimi_k3.KimiExperts, both)):
        assert cd.gate_rules_for(cls.__new__(cls)) == want, cls.__name__
        child = type("Child", (cls,), {})                   # may change the gate function: declares its own or gets Z2
        assert cd.gate_rules_for(child.__new__(child)) == cd.Z2_ONLY, cls.__name__

    class Plain:                                            # the default gated dispatch
        act_fn = staticmethod(F.silu)
        gate_up_proj, down_proj = torch.zeros((2, 8, 3)), torch.zeros((2, 3, 4))

    plain = Plain()
    plain.act_fn = F.silu
    assert cd.gate_rules_for(plain) == cd.GATED_SILU == both
    plain.gate_up_proj = torch.zeros((2, 4, 3))             # ungated, nothing declared
    assert cd.gate_rules_for(plain) == cd.Z2_ONLY
    Plain.dead_neuron_gate_rules = ("up", "down")
    with pytest.raises(cd.CleanDeadError, match="a tuple of 'up' and / or 'gate'"):
        cd.gate_rules_for(plain)


def test_kept_blocks():
    assert cd.kept_blocks(0, 7168) == 1
    assert cd.kept_blocks(1, 7168) == 1
    assert cd.kept_blocks(128, 7168) == 1
    assert cd.kept_blocks(129, 7168) == 2
    assert cd.kept_blocks(7168, 7168) == 56
    assert cd.kept_blocks(7168 - 128, 7168) == 55      # 128 dead neurons always free a block
    with pytest.raises(cd.CleanDeadError):
        cd.kept_blocks(10, 100)
    with pytest.raises(cd.CleanDeadError):
        cd.kept_blocks(7169, 7168)


def test_kept_order_is_stable_and_fill_comes_first_by_index():
    live = torch.tensor([0, 1, 0, 1, 1, 0, 0, 0], dtype=torch.bool)
    assert cd.kept_order(live, 4).tolist() == [1, 3, 4]
    fill = torch.tensor([1, 0, 1, 0, 0, 0, 1, 0], dtype=torch.bool)
    assert cd.kept_order(live, 5, fill).tolist() == [0, 1, 2, 3, 4]
    assert cd.kept_order(live, 8, fill).tolist() == [0, 1, 2, 3, 4, 6]
    with pytest.raises(cd.CleanDeadError):
        cd.kept_order(live, 2)


@pytest.mark.parametrize("name", sorted(ACTS))
@pytest.mark.parametrize("dead", ["none", "some", "all"])
def test_cleaned_expert_is_bit_identical_with_a_fixed_summation_tree(name, dead):
    gated, act, rules = ACTS[name]
    gu, dn, idx = _expert(gated, dead)
    live = cd.structural_live(gu, dn, gated=gated, rules=rules)
    n = cd.kept_blocks(int(live.sum()), I)
    order = cd.kept_order(live, n * cd.BLOCK)
    gu_c, dn_c = cd.compact(gu, dn, order, gated=gated, width=n * cd.BLOCK)
    assert dn_c.shape == (D, n * cd.BLOCK) and gu_c.shape[0] == (2 if gated else 1) * n * cd.BLOCK
    assert n == {"none": 2, "some": 1, "all": 1}[dead]
    x = torch.randn((64, D), generator=torch.Generator().manual_seed(1))
    y0 = _forward_fixed_tree(gu, dn, act, x)
    y1 = _forward_fixed_tree(gu_c, dn_c, act, x)
    assert torch.equal(y0, y1)          # value equality; -0.0 == +0.0
    if dead != "all":
        assert torch.equal(y0.view(torch.int32), y1.view(torch.int32))
    else:
        assert not y0.any()


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 5e-2), (torch.float64, 1e-13)])
def test_library_matmul_differs_only_by_summation_order(dtype, tol):
    """With the library's matmul the summation tree changes with the width, so only closeness holds."""
    worst = 0.0
    for name in sorted(ACTS):
        gated, act, rules = ACTS[name]
        gu, dn, _ = _expert(gated, "some", dtype=dtype)
        live = cd.structural_live(gu, dn, gated=gated, rules=rules)
        order = cd.kept_order(live, cd.BLOCK)
        gu_c, dn_c = cd.compact(gu, dn, order, gated=gated, width=cd.BLOCK)
        x = torch.randn((64, D), generator=torch.Generator().manual_seed(1)).to(dtype)
        y0 = F.linear(act(F.linear(x, gu)), dn).double()
        y1 = F.linear(act(F.linear(x, gu_c)), dn_c).double()
        worst = max(worst, float((y0 - y1).abs().max() / y0.abs().max()))
    print(f"clean_dead matmul order difference {dtype}: max |dy| / max |y| = {worst:.3e}")
    assert worst <= tol


def test_expand_pads_each_fused_half_on_its_own():
    gu, dn, _ = _expert(True, "some")
    live = cd.structural_live(gu, dn, gated=True, rules=ACTS["swiglu"][2])
    order = cd.kept_order(live, cd.BLOCK)
    gu_c, dn_c = cd.compact(gu, dn, order, gated=True, width=cd.BLOCK)
    gu_x, dn_x = cd.expand(gu_c, dn_c, I, gated=True)
    k = int(order.numel())
    assert gu_x.shape == (2 * I, D) and dn_x.shape == (D, I)
    assert torch.equal(gu_x[:k], gu[order]) and torch.equal(gu_x[I:I + k], gu[I + order])
    assert not gu_x[k:I].any() and not gu_x[I + k:].any() and not dn_x[:, k:].any()
    x = torch.randn((16, D), generator=torch.Generator().manual_seed(2))
    assert torch.equal(_forward_fixed_tree(gu, dn, _swiglu, x), _forward_fixed_tree(gu_x, dn_x, _swiglu, x))
    # an ungated expert has up rows only: one half
    up_x, _ = cd.expand(gu_c[:cd.BLOCK], dn_c, I, gated=False)
    assert up_x.shape == (I, D) and torch.equal(up_x[:cd.BLOCK], gu_c[:cd.BLOCK]) and not up_x[cd.BLOCK:].any()


def test_tp_split_is_contiguous_balanced_and_rotates_the_remainder():
    for n in range(1, 60):
        for tp in (1, 2, 3, 4, 6, 8):
            for e in range(9):
                parts = cd.tp_split(n, e, tp)
                assert parts[0][0] == 0 and sum(c for _, c in parts) == n
                assert all(parts[r + 1][0] == parts[r][0] + parts[r][1] for r in range(tp - 1))
                counts = [c for _, c in parts]
                assert max(counts) - min(counts) <= 1 and max(counts) == -(-n // tp)
                assert counts == [n // tp + (1 if (r - e) % tp < n % tp else 0) for r in range(tp)]
    # One block and four ranks: three ranks hold nothing, and which rank holds it follows the expert number.
    assert cd.tp_split(1, 0, 4) == [(0, 1), (1, 0), (1, 0), (1, 0)]
    assert cd.tp_split(1, 2, 4) == [(0, 0), (0, 0), (0, 1), (1, 0)]
    # A full-width expert whose blocks divide evenly keeps the equal split.
    assert cd.tp_split(56, 5, 4) == [(0, 14), (14, 14), (28, 14), (42, 14)]
    # Across a layer of equal experts no rank collects the remainder.
    tot = [sum(cd.tp_split(13, e, 4)[r][1] for e in range(512)) for r in range(4)]
    assert max(tot) - min(tot) == 0


def test_summary_lists_only_layers_that_shrank():
    full = {"1": 4, "2": 4, "mtp.0": 4}
    blocks = {"1": [4, 4, 4], "2": [4, 1, 3], "mtp.0": [2, 2, 2]}
    s = cd.summary(full, blocks)
    assert cd.ALIGN_BLOCKS == 1
    assert s == {"align_blocks": 1, "block": 128, "layers": {
        "2": {"blocks": [4, 1, 3], "full_blocks": 4}, "mtp.0": {"blocks": [2, 2, 2], "full_blocks": 4}}}
    assert cd.summary(full, {"1": [4, 4, 4]}) is None


def test_written_summary_counts_an_ungated_expert_once():
    """The weights the model has are counted from each expert's stored width, which is the column count of its
    ``down`` record: a gated expert's ``gate_up`` has two rows per neuron, an ungated one's has one."""
    from fitq.format.header import Names

    names = Names("model.layers.", "mlp.experts", "model.embed.weight", "lm_head.weight")
    d = 64

    def entry(rows: int, cols: int, kind: str, full: int | None) -> dict:
        return {"shape": [rows, cols], "kind": kind, **({"clean_dead": {"full": full, "kept": 100}} if full else {})}

    stats = {
        # layer 1, gated: expert 0 keeps 128 of 384 neurons, expert 1 keeps all of them
        "model.layers.1.mlp.experts.0.gate_up": entry(2 * 128, d, "gate_up", 384),
        "model.layers.1.mlp.experts.0.down": entry(d, 128, "down", 384),
        "model.layers.1.mlp.experts.1.gate_up": entry(2 * 384, d, "gate_up", None),
        "model.layers.1.mlp.experts.1.down": entry(d, 384, "down", None),
        # layer 2, ungated: its one expert keeps 128 of 256 neurons, and its "gate_up" record holds up rows only
        "model.layers.2.mlp.experts.0.gate_up": entry(128, d, "gate_up", 256),
        "model.layers.2.mlp.experts.0.down": entry(d, 128, "down", 256),
        "model.layers.2.attn.q": entry(d, d, "packed", None),     # not a routed expert
    }
    got = cd.written_summary(stats, names)
    assert got["experts"] == 3 and got["experts_narrowed"] == 2
    assert got["expert_weights_written"] == 3 * 128 * d + 3 * 384 * d + 2 * 128 * d
    assert got["expert_weights"] == 2 * (3 * 384 * d) + 2 * 256 * d
    # the record's kind alone would take the ungated record for a fused one and count its expert's up weights twice
    assert got["expert_weights"] != 2 * (3 * 384 * d) + 3 * 256 * d


def test_apply_zero_rows_rescales_in_fp64_without_subnormal_loss():
    """Rescaling r.Q to ZERO_ROW_SCALE in FP64 matches direct decoding even when old s_row > 1.0."""
    from types import SimpleNamespace

    ctx = SimpleNamespace(clean_dead="zero", clean_dead_sel={})
    Wr = torch.zeros((4, 8), dtype=torch.float32)
    Wr[1] = 1.0
    cd.note_zero_rows(ctx, "exp.gate_up", Wr)
    # Use old scales > 1.0 (where float32(ZERO_ROW_SCALE / old) would enter fp32 subnormals and lose bits).
    old_s = torch.tensor([12.5, 0.25, 1024.0, 7.3], dtype=torch.float32)
    q_unit = torch.tensor(
        [
            [1.25, -2.5, 3.75, -0.5, 1.5, -3.25, 0.75, -1.75],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [2.0, -1.0, 4.0, -3.0, 1.0, -2.0, 3.0, -4.0],
            [-1.125, 2.375, -0.625, 3.125, -2.875, 1.625, -0.375, 0.875],
        ],
        dtype=torch.float32,
    )
    r = SimpleNamespace(s=old_s.clone(), Q=(q_unit * old_s[:, None]).clone())
    cd.apply_zero_rows(ctx, "exp.gate_up", r)
    zero_rows = torch.tensor([True, False, True, True])
    assert torch.equal(r.s[zero_rows], torch.full((3,), cd.ZERO_ROW_SCALE, dtype=torch.float32))
    assert r.s[1].item() == old_s[1].item()
    want_zero = (q_unit[zero_rows].double() * cd.ZERO_ROW_SCALE).float()
    assert torch.equal(r.Q[zero_rows], want_zero)
    assert torch.equal(r.Q[1], q_unit[1] * old_s[1])


def test_rotate_weight_preserves_exact_cancelled_rows_for_block_128(monkeypatch):
    """Equal rows in a 128-wide Hadamard block cancel to exact 0.0 on CPU and CUDA (both FWHT and dgemm paths)."""
    from fitq.format.hadamard import RHT, rotate_weight

    g = torch.Generator().manual_seed(13)
    W = torch.zeros((128, 64), dtype=torch.float32)
    row = (torch.randn(64, generator=g) / 10.0).to(torch.bfloat16).float()
    W[0] = row
    W[1] = row

    cases = [("cpu", "1")]
    if torch.cuda.is_available():
        cases += [("cuda", "1"), ("cuda", "0")]
    for dev, fwht_env in cases:
        monkeypatch.setenv("FITQ_FWHT_FP64", fwht_env)
        U = RHT(64, 12345, 128, dev)
        V = RHT(128, 67890, 128, dev)
        Wr = rotate_weight(W.to(dev), U, V)
        n_zero = int((~(Wr != 0).any(dim=1)).sum())
        assert n_zero == 64, (dev, fwht_env, n_zero)
