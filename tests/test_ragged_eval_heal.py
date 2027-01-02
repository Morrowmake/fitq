# SPDX-License-Identifier: Apache-2.0
"""``fitq eval`` and ``fitq heal`` on routed experts of different widths (FORMAT.md 1.4).

Every test starts from a full-width checkpoint and makes two files of it: ``cut`` stores the first ``n_e`` blocks of
expert ``e``, ``zeroed`` stores all neurons and makes the others zero the way FORMAT.md 1.4 does (``s_row = 2^-126``).
Both are the same model, so every result has to be the same number."""
from __future__ import annotations

import functools
import json
import shutil
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import tests.test_multi_output_convert as moc
from fitq.convert.settings import for_model
from fitq.eval import evaluate_checkpoint
from fitq.eval_text import EvalError
from fitq.eval_weights import _apply_hx_layer
from fitq.format import reader as reader_mod
from fitq.format.container import MANIFEST_NAME, Names, code_choice, read as fitq_read
from fitq.format.header import MATRIX_KINDS, RAGGED_FEATURE, WRITER_META_KEYS_10, unpack_signs
from fitq.format.records import PackedTensor, Plain8Tensor, SignVector
from fitq.format.writer import PrepackedRecord, Writer
from fitq.heal.engine import Fitq2SRowHealer, HealConfig, estimate_checkpoint_q_bytes, heal_checkpoint
from fitq.heal.modules import GroupedFitq2PackedExperts
from fitq.heal.teacher import assemble_teacher_cache, compute_teacher_ref_activations_shard, save_teacher_cache
from fitq.verify import verify_target
from tests.test_ragged_reader import D as D_SMALL, _write

TINY = 2.0 ** -126
CPU = torch.device("cpu")


def _rows(proj: str, n: int, full: int) -> torch.Tensor:
    """The rows of a full-width gate/up record that belong to the first ``n`` neurons."""
    return torch.cat([torch.arange(n) + h * full for h in range(2 if proj == "gate_up" else 1)])


def _variant(src: Path, dst: Path, blocks: dict, *, cut: bool) -> Path:
    """Copy a full-width checkpoint; expert ``e`` of layer ``l`` keeps ``blocks[l][e]`` blocks (see the module text)."""
    with fitq_read(src) as f:
        names = Names.of_meta(f.meta)
        keep = {}        # record -> (projection, stored neurons, full width)
        full_blocks = {}
        for layer, ns in blocks.items():
            for e, pr in f._experts[layer].items():
                full = f.entry(pr["down"])["shape"][1]
                full_blocks[layer] = full // 128
                keep.update({name: (proj, 128 * ns[e], full) for proj, name in pr.items()})
                keep[f.entry(pr["down"])["sign_in"]] = ("signs", 128 * ns[e], full)
        dst.mkdir()
        for p in src.iterdir():
            if p.suffix != ".safetensors" and p.name not in (MANIFEST_NAME, "model.safetensors.index.json"):
                shutil.copy(p, dst)
        w = Writer(dst, dst.parent / f"spool_{dst.name}", names=names)
        for name, e in f.tensors.items():
            if name not in keep:
                fp32 = {"s_row_dtype": "fp32"} if e["kind"] in MATRIX_KINDS else {}
                w.add(PrepackedRecord(name, {k: v for k, v in e.items() if k not in ("parts", "shard")} | fp32,
                                      {p: f._raw(name, p).copy() for p in e["parts"]},
                                      f.meta["tensor_sha256"][name], names_meta=names.meta()))
                continue
            proj, n, full = keep[name]
            if proj == "signs":
                w.add(SignVector(key=name, neg=f.signs(name)[: n if cut else full], block=e["block"]))
                continue
            N, K = e["shape"]
            rows, cols = torch.arange(N), K
            s_row = f._s_row(name).clone()
            if proj == "down":
                cols = n if cut else full
            else:
                stored = _rows(proj, n, full)
                if cut:
                    rows = stored
                else:
                    dead = torch.ones(N, dtype=torch.bool)
                    dead[stored] = False
                    s_row[dead] = TINY
            neg = unpack_signs(f._raw(name, "out_signs"), N, name)[rows] if e["rot_out"] > 1 else None
            common = dict(name=name, layer=e["layer"], shape=(len(rows), cols), s_row=s_row[rows], sign_in=e["sign_in"],
                          rot_in=e["rot_in"], out_neg=neg, rot_out=e["rot_out"], role=e["role"])
            if e["kind"] == "plain8":
                w.add(Plain8Tensor(u8=f.u8(name)[rows, :cols].clone(), **common))
            else:   # tiles of 16 x 16 are coded one by one: cutting whole tiles leaves the others as they are
                w.add(PackedTensor(states=f.states(name)[rows[::16] // 16, : cols // 16].contiguous(),
                                   code=code_choice(e["code"], snapshot=f.snapshot).describe(), **common))
        drop = (*WRITER_META_KEYS_10, "file_bytes", "total_bytes", "shards", "final_bpw", "sizes")
        meta = {k: v for k, v in f.meta.items() if k not in drop}
        if cut:
            meta["required_features"] = [RAGGED_FEATURE]
            meta[RAGGED_FEATURE] = {"align_blocks": 1, "block": 128, "layers": {
                str(la): {"blocks": list(ns), "full_blocks": full_blocks[la]} for la, ns in blocks.items()}}
        w.close(meta)
    assert verify_target(dst, require_folder_files=False)["ok"]
    return dst


# ---------------------------------------------------------------------------------------------------- one layer
E, I = 3, 512
KEEP = [2, 4, 1]          # of 4 blocks


class _Experts(nn.Module):
    """The module layout every family uses: ``gate_up_proj`` [E, 2 I or I, D], ``down_proj`` [E, D, I]."""

    def __init__(self, gated: bool, dtype=torch.bfloat16):
        super().__init__()
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(torch.full((E, (1 + gated) * I, D_SMALL), 7.0, dtype=dtype))   # must all go
        self.down_proj = nn.Parameter(torch.full((E, D_SMALL, I), 7.0, dtype=dtype))

    def _apply_gate(self, gu):
        if gu.shape[-1] == 2 * I:
            g, u = gu.chunk(2, -1)
            return F.silu(g) * u
        return F.relu(gu).square()


def _layer_eval(folder: Path, gated: bool, *, activation="a8", sim_tp=1, dtype=torch.bfloat16):
    layer = nn.Module()
    layer.experts = _Experts(gated, dtype)
    arch = types.SimpleNamespace(st=None, dev=CPU, experts=lambda la: la.experts)
    with fitq_read(folder) as f:
        _apply_hx_layer(arch, layer, 0, f, {}, activation=activation, sim_tp=sim_tp)
    return layer.experts


def _routes(tokens=40):
    g = torch.Generator().manual_seed(11)
    x = torch.randn(tokens, D_SMALL, generator=g)
    return x, torch.stack([torch.randperm(E, generator=g)[:2] for _ in range(tokens)]), torch.rand(tokens, 2, generator=g)


@pytest.fixture(scope="module", params=["gate_up", "gate+up", "up"])
def pair(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("one_layer")
    src = _write(root / "src", {0: [I] * E}, {}, projs=tuple(request.param.split("+")))
    return (request.param, _variant(src, root / "cut", {0: KEEP}, cut=True),
            _variant(src, root / "zeroed", {0: KEEP}, cut=False), src)


@pytest.mark.parametrize("a8_block", [128, None])
def test_eval_loads_the_same_layer(pair, a8_block, tmp_path):
    """Same outputs to the bit; the only weights that differ are those of neurons that are zero."""
    from tests.test_v2_spec_and_reader2 import _rewrite_v2_manifest

    projs, *folders = pair
    if a8_block is None:
        folders = [_rewrite_v2_manifest(p, tmp_path / p.name, lambda h: h["meta"].__setitem__("a8_block_size", None))
                   for p in folders]
    x, idx, wts = _routes()
    cut, zeroed, full = (_layer_eval(p, projs != "up") for p in folders)
    out = [m(x.bfloat16(), idx, wts) for m in (cut, zeroed, full)]
    assert torch.equal(out[0], out[1]) and out[0].abs().max() > 0
    assert not torch.equal(out[0], out[2])                       # the neurons that were removed did something
    for e, n in enumerate(KEEP):
        assert torch.equal(cut.down_proj[e, :, : 128 * n], zeroed.down_proj[e, :, : 128 * n])
        assert not cut.down_proj[e, :, 128 * n :].any() and not cut._fitq_dn_lo[e, :, 128 * n :].any()
        for h in range(cut.gate_up_proj.shape[1] // I):
            a, b = cut.gate_up_proj[e, h * I :][:I], zeroed.gate_up_proj[e, h * I :][:I]
            assert torch.equal(a[: 128 * n], b[: 128 * n]) and not a[128 * n :].any()


def test_eval_a16_reads_what_the_reader_gives(pair):
    projs, folder = pair[:2]
    ex = _layer_eval(folder, projs != "up", activation="a16", dtype=torch.float32)
    with fitq_read(folder) as f:
        want = f.experts(0)
    assert torch.equal(ex.gate_up_proj, want["gate_up_proj"]) and torch.equal(ex.down_proj, want["down_proj"])


def test_sim_tp_splits_the_stored_blocks_over_the_ranks(pair):
    """Every rank gets half of an expert's stored blocks. In FP32 the sum over the ranks is the plain result."""
    projs, folder = pair[:2]
    one, two = (_layer_eval(folder, projs != "up", sim_tp=t, dtype=torch.float32) for t in (1, 2))
    for e, n in enumerate(KEEP):
        used = two.down_proj[e].abs().sum(0).reshape(2, 2, 128).bool().any(-1)
        assert used.sum(1).tolist() == [n // 2, n - n // 2]
        cols = two.down_proj[e][:, two.down_proj[e].abs().sum(0) > 0]
        assert torch.equal(cols, one.down_proj[e][:, one.down_proj[e].abs().sum(0) > 0])
    with pytest.raises(EvalError, match="--sim-tp 8 incompatible with expert 0 down"):
        _layer_eval(folder, projs != "up", sim_tp=8)
    x, idx, wts = _routes()
    a, b = one(x, idx, wts), two(x, idx, wts)
    assert (a - b).abs().max() <= 1e-5 * a.abs().max()           # FP32 sums in another order


def test_eval_refuses_a_model_of_another_width(pair, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "I", 384)
    with pytest.raises(EvalError, match="expert 0 .* shape mismatch: FITQ .* != model"):
        _layer_eval(pair[1], pair[0] != "up")


@pytest.mark.parametrize("mode, a8_block", [("resident", 128), ("resident", None), ("offload", 128), ("stream", 128)])
def test_heal_module_gives_the_same_outputs_and_gradients(pair, mode, a8_block):
    projs, cut, zeroed, _ = pair
    if projs == "gate+up":
        pytest.skip("the packed-experts module reads fused or ungated experts")
    x, idx, wts = _routes()
    got = []
    for folder in (cut, zeroed):
        with fitq_read(folder) as f:
            m = GroupedFitq2PackedExperts(f, 0, _Experts(projs != "up"), a8_block_size=a8_block, device=CPU,
                                          offload_q=mode == "offload", stream_packed=mode == "stream")
            for mask in (m.train_mask_gu, m.train_mask_dn):      # plain8 is never trained; here only the gradient counts
                mask.fill_(1.0)
            x_in = x.clone().requires_grad_(True)
            m.delta_gu.requires_grad_(True)
            m.delta_dn.requires_grad_(True)
            y = m(x_in, idx, wts)
            y.square().sum().backward()
            got.append((y.detach(), x_in.grad, m.delta_gu.grad, m.delta_dn.grad))
    (y0, gx0, gd0, dn0), (y1, gx1, gd1, dn1) = got
    assert torch.equal(y0, y1) and torch.equal(gx0, gx1) and torch.equal(dn0, dn1)
    assert all(t.abs().max() > 0 for t in (y0, gx0, dn0))
    for e, n in enumerate(KEEP):
        stored = _rows(projs, 128 * n, I)
        assert torch.equal(gd0[e][stored], gd1[e][stored]) and gd0[e][stored].abs().max() > 0
        rest = gd0[e].clone()
        rest[stored] = 0
        assert not rest.any()
    want = _layer_eval(cut, projs != "up")(x.bfloat16(), idx, wts) if a8_block else y1      # another implementation
    assert (y0 - want).norm() < 0.03 * want.norm()               # heal keeps weights in BF16 without a remainder


# ---------------------------------------------------------------------------------------------------- whole model
BLOCKS = {1: [3, 2, 1, 2], 2: [1, 3, 2, 2]}      # of 3 blocks; layer 2 is the drafting layer


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """A converted two-layer gated MoE model (packed experts) with a drafting layer, and its two variants."""
    import importlib.util

    root = tmp_path_factory.mktemp("ragged_model")
    with pytest.MonkeyPatch.context() as mp:
        if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
            mp.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="0.0-stub"))
        mp.setattr(moc.PMCode, "_encode", moc._cpu_fitq2_encode)
        mp.setattr(moc, "_make_tiny_moe_ling3", functools.partial(
            moc._make_tiny_moe_ling3, balanced_router=True, moe_intermediate_size=384))
        orig = moc._make_tiny_moe_ling3_with_mtp(root / "orig")
        settings = moc._make_ling3_mtp2_settings(root)
        for_model(orig, str(settings))
        calib = moc._make_calib_dir(root / "calib", rows=12, seq_len=24)
        argv = moc._base_driver_argv(orig, calib, root / "src", root / "work",
                                     extra=["--model-settings", str(settings), "--mtp", "fq6"])
        moc._run_driver([a for a in argv if a != "--allow-split-groups"])
        yield types.SimpleNamespace(
            root=root, orig=orig, settings=settings, calib=calib, src=root / "src",
            cut=_variant(root / "src", root / "cut", BLOCKS, cut=True),
            zeroed=_variant(root / "src", root / "zeroed", BLOCKS, cut=False))


def _eval(model, folder: Path, **kw) -> dict:
    rep = evaluate_checkpoint(model.orig, folder, [str(model.calib)], rows=8, seq_len=24, batch_size=2, device="cpu",
                              model_settings=model.settings, quiet=True, ref_cache=None, **kw)
    return {k: rep[k] for k in ("metrics", "per_row", "tensors_applied")}


@pytest.mark.parametrize("kw", [{}, {"activation": "a16", "dtype": "fp32"}], ids=["a8", "a16"])
def test_eval_reports_the_same_numbers(model, kw):
    cut = _eval(model, model.cut, **kw)
    assert cut == _eval(model, model.zeroed, **kw)
    assert cut["metrics"]["kl_mean"] != _eval(model, model.src, **kw)["metrics"]["kl_mean"]


def _pad_at_the_end(t, n, full, dim, *, ranks=1):
    """Planted fault: all padding behind the up half, none behind the gate half."""
    shape = list(t.shape)
    shape[dim] = shape[dim] // n * (full - n)
    return torch.cat([t, t.new_zeros(shape)], dim)


def _pad_too_short(t, n, full, dim, *, ranks=1):
    """Planted fault: one block less is taken as stored."""
    out = _pad(t, n, full, dim, ranks=ranks)
    for h in range(t.shape[dim] // n):
        out.narrow(dim, h * full + n - 128, 128).zero_()
    return out


_pad = reader_mod.pad_neurons


@pytest.mark.parametrize("fault", [_pad_at_the_end, _pad_too_short])
def test_planted_padding_faults_are_seen(model, monkeypatch, fault):
    want = _eval(model, model.zeroed)["metrics"]["kl_mean"]
    monkeypatch.setattr(reader_mod, "pad_neurons", fault)
    assert _eval(model, model.cut)["metrics"]["kl_mean"] != want
    healer = Fitq2SRowHealer(model.orig, model.cut, device=CPU, ckpt_mask=[False, False], quiet=True)
    monkeypatch.undo()
    ref = Fitq2SRowHealer(model.orig, model.zeroed, device=CPU, ckpt_mask=[False, False], quiet=True)
    val = _teacher(model)["val"]
    assert healer.eval_val(val, eval_bs=2)["overall_kl"] != ref.eval_val(val, eval_bs=2)["overall_kl"]


@functools.lru_cache(maxsize=1)
def _teacher_of(orig: Path, calib: Path) -> dict:
    ids = torch.load(calib / "tokens.pt")
    sm = torch.ones((len(ids), ids.shape[1] - 1), dtype=torch.bool)
    ref, ple, st = compute_teacher_ref_activations_shard(orig, ids, sm, device=CPU, eval_bs=4, rank_label="test")
    return assemble_teacher_cache(orig, ids[:8], sm[:8], ["default"] * 8, ids[8:], sm[8:], ["default"] * 4, ref, ple,
                                  meta_extra=st)


def _teacher(model) -> dict:
    return _teacher_of(model.orig, model.calib)


def test_heal_round_trip(model):
    """Healing the narrow file trains and stores exactly what healing the full-width file does for the same neurons."""
    tcache = model.root / "teacher.pt"
    save_teacher_cache(_teacher(model), tcache)
    cfg = HealConfig(steps=4, batch_rows=4, lr_max=2e-3, lr_min=2e-4, warmup_steps=1, eval_every=2, seq_len=24,
                     micro_bs=2, eval_bs=4, logit_chunk=64, ckpt_every=0, train_rows=8, val_rows=4)
    res = {}
    for name in ("cut", "zeroed"):
        out = model.root / f"healed_{name}"
        res[name] = heal_checkpoint(model.orig, getattr(model, name), out_dir=out, teacher_cache_path=tcache,
                                    work_dir=model.root / f"hwork_{name}", device="cpu", cfg=cfg)
    assert res["cut"].ok and res["cut"].best_step > 0 and res["cut"].best_val_kl < res["cut"].b0_val_kl
    assert [t.get("val_kl") for t in res["cut"].trace] == [t.get("val_kl") for t in res["zeroed"].trace]
    assert res["cut"].patch_receipt["disk_delta_bytes"] == 0

    healed = model.root / "healed_cut"
    assert verify_target(healed, check_payloads=True)["ok"]
    man, man0 = (json.loads((p / MANIFEST_NAME).read_text(encoding="utf-8")) for p in (healed, model.cut))
    assert man["meta"][RAGGED_FEATURE] == man0["meta"][RAGGED_FEATURE] and man["tensors"] == man0["tensors"]
    trained = 0
    with fitq_read(healed) as h, fitq_read(model.cut) as c, fitq_read(model.root / "healed_zeroed") as z:
        for key, ex in c._experts.items():
            for e, pr in ex.items():
                for proj, name in pr.items():
                    s, before, full = h._s_row(name), c._s_row(name), z._s_row(name)
                    if proj != "down":
                        full = full[_rows(proj, 128 * BLOCKS[key][e], 384)]
                    assert torch.equal(s, full), name
                    trained += int((s != before).sum())
                    if key == 2:                 # the drafting layer is not healed
                        assert torch.equal(s, before), name
        for name, ent in c.tensors.items():
            if ent["kind"] == "exact":
                assert torch.equal(h.exact_tensor(name), c.exact_tensor(name))
    assert trained > 1000


def test_a_value_in_a_filled_row_is_not_written(model, monkeypatch):
    healer = Fitq2SRowHealer(model.orig, model.cut, device=CPU, ckpt_mask=[False, False], quiet=True)
    ex, = healer.expert_mods
    before = healer.export_all_scales_fp32()
    filled = ex.train_mask_gu == 0
    n_stored = 2 * 128 * sum(BLOCKS[1])
    assert ex.train_mask_gu.sum() == n_stored
    n_params = healer.audit_delta()["n_params"]
    with torch.no_grad():
        ex.delta_gu[filled] = 0.25
    assert healer.audit_delta() == {"n_params": n_params, "rms_rel_delta": 0.0, "max_rel_delta": 0.0}
    after = healer.export_all_scales_fp32()
    assert all(torch.equal(before[k], after[k]) for k in before)
    # Planted fault: without the row mask the export no longer fits the stored rows and the patcher refuses it.
    ex.train_mask_gu.fill_(1.0)
    from fitq.heal.patcher import PatchFitq2Error, patch_fitq2_srow
    with pytest.raises(PatchFitq2Error, match="s_row byte mismatch"):
        patch_fitq2_srow(model.cut, model.root / "bad", healer.export_all_scales_fp32())


def test_heal_plans_memory_for_the_full_width(model):
    assert estimate_checkpoint_q_bytes(model.cut) == estimate_checkpoint_q_bytes(model.zeroed)
    for folder in (model.cut, model.zeroed):
        healer = Fitq2SRowHealer(model.orig, folder, device=CPU, ckpt_mask=[False, False], quiet=True)
        assert healer.expert_mods[0].resident_q_u8_bytes() == 4 * 3 * 384 * 64


def _reference_experts_forward(
    gu_w: torch.Tensor, dn_w: torch.Tensor, act_fn, x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor
) -> torch.Tensor:
    """Exact dense reference MoE forward from HxFile.experts(0) weights (padded down columns are exact 0)."""
    out = torch.zeros_like(x, dtype=torch.float32)
    T, K_top = idx.shape
    for t in range(T):
        xt = x[t].float()
        for k in range(K_top):
            e = int(idx[t, k])
            h = act_fn(F.linear(xt, gu_w[e].float()))
            out[t] += float(wts[t, k]) * F.linear(h, dn_w[e].float())
    return out


class _OffsetActExperts(nn.Module):
    """Ungated Z2-only experts module whose activation has act(0) = 1.0."""

    act_fn = staticmethod(lambda z: F.silu(z) + 1.0)

    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.num_experts = E
        self._experts_gated = False
        self.gate_up_proj = nn.Parameter(torch.zeros((E, I, D_SMALL), dtype=dtype))
        self.down_proj = nn.Parameter(torch.zeros((E, D_SMALL, I), dtype=dtype))


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", ["resident", "offload", "stream"])
@pytest.mark.parametrize("a8_block", [128, None])
def test_heal_module_masks_unstored_neurons_when_act_at_zero_is_nonzero(tmp_path, device_name, mode, a8_block):
    """Z2-only activations with act(0) != 0 must get exact 0 on unstored neuron slots in forward and backward."""
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device(device_name)
    src = _write(tmp_path / "src", {0: [I] * E}, {}, projs=("up",))
    cut = _variant(src, tmp_path / "cut", {0: KEEP}, cut=True)
    x_cpu, idx_cpu, wts_cpu = _routes(tokens=24)
    x = x_cpu.to(dev)
    idx = idx_cpu.to(dev)
    wts = wts_cpu.to(dev)

    with fitq_read(cut) as f:
        ex_ref = f.experts(0)
        act_fn = lambda z: F.silu(z) + 1.0
        y_ref = _reference_experts_forward(
            ex_ref["gate_up_proj"], ex_ref["down_proj"], act_fn, x_cpu, idx_cpu, wts_cpu
        )

        m = GroupedFitq2PackedExperts(
            f, 0, _OffsetActExperts(), a8_block_size=a8_block, device=dev,
            offload_q=(mode == "offload"), stream_packed=(mode == "stream"),
        )
        assert m.neuron_mask_dn is not None
        for e, n in enumerate(KEEP):
            assert int(m.neuron_mask_dn[e, : 128 * n].sum()) == 128 * n
            assert not m.neuron_mask_dn[e, 128 * n :].any()

        # Enable all masks to verify zero gradient leaks into unstored gate_up rows even when train_mask_gu == 1.
        m.train_mask_gu.fill_(1.0)
        m.train_mask_dn.fill_(1.0)
        x_in = x.clone().requires_grad_(True)
        m.delta_gu.requires_grad_(True)
        m.delta_dn.requires_grad_(True)
        y = m(x_in, idx, wts)
        y.square().sum().backward()

        rel_err = float((y.detach().cpu().float() - y_ref).norm() / y_ref.norm())
        assert rel_err < 0.05, f"mode={mode} dev={device_name} a8={a8_block}: rel_err={rel_err:.4f}"
        gx0 = x_in.grad.detach().clone()
        gd0 = m.delta_gu.grad.detach().clone()
        dn0 = m.delta_dn.grad.detach().clone()
        for e, n in enumerate(KEEP):
            assert not gd0[e, 128 * n :].any(), f"expert {e}: non-zero grad on unstored neuron slots"

        # Perturbing padded down q_u8 columns must change neither forward nor backward by a single bit.
        if mode != "stream":
            q_dn = m._q_u8_dn_cpu if mode == "offload" else m.q_u8_dn
            assert q_dn is not None
            for e, n in enumerate(KEEP):
                q_dn[e, :, 128 * n :] = 255
            x_in2 = x.clone().requires_grad_(True)
            m.delta_gu.grad = None
            m.delta_dn.grad = None
            y2 = m(x_in2, idx, wts)
            y2.square().sum().backward()
            assert torch.equal(y.detach(), y2.detach())
            assert torch.equal(gx0, x_in2.grad.detach())
            if device_name == "cpu":
                assert torch.equal(gd0, m.delta_gu.grad.detach())
                assert torch.equal(dn0, m.delta_dn.grad.detach())
            else:
                # CUDA index_add_ uses atomicAdd on s_row grads (1-2 FP32 ULPs of tensor scale across runs).
                gd2 = m.delta_gu.grad.detach()
                dn2 = m.delta_dn.grad.detach()
                assert float((gd0 - gd2).abs().max()) <= 1e-5 * float(gd0.abs().max())
                assert float((dn0 - dn2).abs().max()) <= 1e-5 * float(dn0.abs().max())
                for e, n in enumerate(KEEP):
                    assert not gd2[e, 128 * n :].any()

        # Planted fault: without neuron_mask_dn, zero-padded down q_u8 = 0 (-128 * s_row) corrupts the output.
        if mode == "resident" and a8_block == 128:
            for e, n in enumerate(KEEP):
                m.q_u8_dn[e, :, 128 * n :] = 0
            m.neuron_mask_dn = None
            with torch.no_grad():
                y_bad = m(x, idx, wts)
            bad_rel_err = float((y_bad.cpu().float() - y_ref).norm() / y_ref.norm())
            assert bad_rel_err > 0.10, f"planted fault should corrupt output, got rel_err={bad_rel_err:.4f}"


def test_pad_neurons_validates_ranks_and_block_alignment(tmp_path):
    """pad_neurons fails closed when ranks > 1 and full % (ranks * 128) != 0, and aligns valid multi-rank splits."""
    # Exact reproducers for negative pad dim (ranks=4) and 128-block misalignment (ranks=2) at full=384.
    with pytest.raises(ValueError, match="multiple of ranks \\* 128"):
        reader_mod.pad_neurons(torch.ones((64, 256)), n=256, full=384, dim=-1, ranks=4)
    with pytest.raises(ValueError, match="multiple of ranks \\* 128"):
        reader_mod.pad_neurons(torch.arange(1, 257), n=256, full=384, dim=-1, ranks=2)

    # Other invalid arguments also fail closed.
    with pytest.raises(ValueError, match="positive integer"):
        reader_mod.pad_neurons(torch.ones((64, 256)), n=256, full=512, dim=-1, ranks=0)
    with pytest.raises(ValueError, match="positive integer"):
        reader_mod.pad_neurons(torch.ones((64, 256)), n=256, full=512, dim=-1, ranks=True)
    with pytest.raises(ValueError, match="multiples of 128"):
        reader_mod.pad_neurons(torch.ones((64, 100)), n=100, full=256, dim=-1, ranks=1)
    with pytest.raises(ValueError, match="multiples of 128"):
        reader_mod.pad_neurons(torch.ones((64, 256)), n=256, full=128, dim=-1, ranks=1)
    with pytest.raises(ValueError, match="not a multiple of n"):
        reader_mod.pad_neurons(torch.ones((64, 300)), n=256, full=512, dim=-1, ranks=1)

    # Valid aligned multi-rank padding keeps every stored block at a 128-aligned boundary.
    v = torch.arange(1, 257)
    got2 = reader_mod.pad_neurons(v, n=256, full=512, dim=-1, ranks=2)
    assert got2.shape == (512,)
    assert torch.equal(got2[:128], v[:128]) and not got2[128:256].any()
    assert torch.equal(got2[256:384], v[128:256]) and not got2[384:512].any()

    v3 = torch.arange(1, 385)
    got4 = reader_mod.pad_neurons(v3, n=384, full=512, dim=-1, ranks=4)
    assert got4.shape == (512,)
    assert not got4[:128].any()
    assert torch.equal(got4[128:256], v3[:128])
    assert torch.equal(got4[256:384], v3[128:256])
    assert torch.equal(got4[384:512], v3[256:384])

    # Fused gate_up along dim=-2 with ranks=2 pads each half independently at 128-aligned rank slices.
    gu = torch.arange(1, 512 * 4 + 1).reshape(512, 4)
    got_gu = reader_mod.pad_neurons(gu, n=256, full=512, dim=-2, ranks=2)
    assert got_gu.shape == (1024, 4)
    assert torch.equal(got_gu[0:128], gu[0:128]) and not got_gu[128:256].any()
    assert torch.equal(got_gu[256:384], gu[128:256]) and not got_gu[384:512].any()
    assert torch.equal(got_gu[512:640], gu[256:384]) and not got_gu[640:768].any()
    assert torch.equal(got_gu[768:896], gu[384:512]) and not got_gu[896:1024].any()

    # _apply_hx_layer also fails closed with EvalError on a 384-wide ragged layer under --sim-tp 2 or 4 (even in A16).
    src384 = _write(tmp_path / "src384", {0: [384] * E}, {}, projs=("gate_up",))
    cut384 = _variant(src384, tmp_path / "cut384", {0: [3, 1, 2]}, cut=True)
    for bad_tp in (2, 4):
        layer = nn.Module()
        layer.experts = nn.Module()
        layer.experts.num_experts = E
        layer.experts.gate_up_proj = nn.Parameter(torch.zeros((E, 2 * 384, D_SMALL), dtype=torch.float32))
        layer.experts.down_proj = nn.Parameter(torch.zeros((E, D_SMALL, 384), dtype=torch.float32))
        arch = types.SimpleNamespace(st=None, dev=CPU, experts=lambda la: la.experts)
        with fitq_read(cut384) as f:
            with pytest.raises(EvalError, match=f"--sim-tp {bad_tp} incompatible with ragged experts"):
                _apply_hx_layer(arch, layer, 0, f, {}, activation="a16", sim_tp=bad_tp)
