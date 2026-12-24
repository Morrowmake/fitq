# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for v1.0.2 memory & disk cleanup items:
  1. --offload-experts auto ExpertTap/expert_hessians working-set VRAM estimate.
  2. Per-matrix eager .bin unlink in capshard.finalize_accum & assembly capshard/hout_work scratch reclaim.
  3. Bit-exact avoidable W.clone() / W_ref.clone() trim in rounding.py + opt-in inplace / consume_w callers.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch

from fitq.convert.families._common import DEFAULT_OFFLOAD_HEADROOM_BYTES, DEFAULT_OFFLOAD_TAP_CHUNK
from fitq.convert.families.base import FamilyAdapter


# ----------------------------------------------------------------------------------------------------------------------
# 1. --offload-experts auto tap/Hessian working-set estimate
# ----------------------------------------------------------------------------------------------------------------------
class _DummyMoEArch(FamilyAdapter):
    def new_layer(self, l: int):
        raise NotImplementedError


def _dummy_moe_arch(dtype: torch.dtype = torch.bfloat16) -> FamilyAdapter:
    arch = object.__new__(_DummyMoEArch)
    arch.dev = "cpu"
    arch.dtype = dtype
    arch.moe = True
    arch.st = types.SimpleNamespace(arch={"experts": {"module": "mlp.experts"}})
    arch.offload_experts = "auto"
    arch.offload_expert_chunk = None
    arch.offload_tap_chunk = None
    arch.offload_vram_headroom_bytes = DEFAULT_OFFLOAD_HEADROOM_BYTES
    arch.offload_chunk_budget_bytes = 4 << 30
    arch.offload_log = None
    arch._offload_free_vram_override = None
    return arch


def test_offload_auto_accounts_for_tap_working_set_and_avoids_false_positives():
    arch = _dummy_moe_arch(torch.bfloat16)
    logs: list[str] = []
    arch.offload_log = logs.append

    # (a) Large MoE layer (Ergo-scale: E=256, D=8192, I=4096 ungated -> 32 GiB experts, ~1.5 GiB dense).
    # With tap_chunk=16: tap working set = 12 * 16 * (8192^2 + 2*4096^2) + 12 * 8192^2 = 18.75 GiB.
    # Total = 32 + 1.5 + 18.75 = 52.25 GiB > 50 GiB usable (60 GiB free - 10 GiB headroom on a 64 GiB GPU).
    ergo_raw = {
        "mlp.experts.gate_up_proj": torch.empty((256, 4096, 8192), dtype=torch.bfloat16, device="meta"),
        "mlp.experts.down_proj": torch.empty((256, 8192, 4096), dtype=torch.bfloat16, device="meta"),
        "attn.qkv_proj.weight": torch.empty((24576, 8192), dtype=torch.bfloat16, device="meta"),
        "mlp.shared_up.weight": torch.empty((8192, 8192), dtype=torch.bfloat16, device="meta"),
        "mlp.shared_down.weight": torch.empty((8192, 8192), dtype=torch.bfloat16, device="meta"),
        "attn.o_proj.weight": torch.empty((8192, 8192), dtype=torch.bfloat16, device="meta"),
        "mlp.extra.weight": torch.empty((49152, 8192), dtype=torch.bfloat16, device="meta"),
    }
    arch._offload_free_vram_override = 60 << 30
    arch.configure_expert_offload("auto", chunk_size=None, tap_chunk=16)
    logs.clear()
    off_names, chunk = arch._plan_layer_offload(ergo_raw, "layer 0")
    assert off_names == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    assert chunk is not None and 1 <= chunk <= 256
    assert len(logs) == 1 and "tap[16]" in logs[0]

    # (b) Conservative fallback when tap_chunk is unset (None -> DEFAULT_OFFLOAD_TAP_CHUNK = 64): also offloads!
    arch.offload_tap_chunk = None
    assert DEFAULT_OFFLOAD_TAP_CHUNK == 64
    logs.clear()
    off_default, chunk_default = arch._plan_layer_offload(ergo_raw, "layer 0")
    assert off_default == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    assert chunk_default is not None
    assert len(logs) == 1 and f"tap[{DEFAULT_OFFLOAD_TAP_CHUNK}]" in logs[0]

    # (c) Planted-fault control: with tap_chunk=0 (old experts+dense-only behavior: ~33.5 GiB <= 50 GiB usable),
    # offload does NOT trigger on the exact same layer and free VRAM — proving tap working set drove the trigger.
    arch.configure_expert_offload("auto", chunk_size=None, tap_chunk=0)
    logs.clear()
    assert arch._plan_layer_offload(ergo_raw, "layer 0") == (set(), None)
    assert logs == []

    # (d) Compact MoE layer (Qwen4-35B-A3B-scale: E=256, D=2048, I=512 gated -> 1.50 GiB experts + ~3.42 GiB tap[64]
    # = ~5.0 GiB total): MUST stay on GPU on both 64 GiB (60 GiB free) and 24 GiB (22 GiB free) cards!
    qwen4_raw = {
        "mlp.experts.gate_up_proj": torch.empty((256, 1024, 2048), dtype=torch.bfloat16, device="meta"),
        "mlp.experts.down_proj": torch.empty((256, 2048, 512), dtype=torch.bfloat16, device="meta"),
        "attn.q_proj.weight": torch.empty((4096, 2048), dtype=torch.bfloat16, device="meta"),
        "attn.o_proj.weight": torch.empty((2048, 4096), dtype=torch.bfloat16, device="meta"),
    }
    for free_gib in (60, 22):
        arch._offload_free_vram_override = free_gib << 30
        arch.configure_expert_offload("auto", chunk_size=None, tap_chunk=64)
        logs.clear()
        assert arch._plan_layer_offload(qwen4_raw, "layer 0") == (set(), None)
        assert logs == []

    # (e) Validation of invalid tap_chunk values
    for bad in (-1, True, False):
        with pytest.raises(ValueError, match="tap_chunk"):
            arch.configure_expert_offload("auto", tap_chunk=bad)


# ----------------------------------------------------------------------------------------------------------------------
# 2. capshard.finalize_accum eager per-matrix unlink + assembly scratch cleanup
# ----------------------------------------------------------------------------------------------------------------------
def test_capshard_finalize_accum_unlinks_bins_eagerly_and_matches_hessian_sum(tmp_path: Path, monkeypatch):
    from fitq.convert.runtime import capshard

    d = tmp_path / "capshard" / "L000"
    plan = capshard.make_plan(
        l=0, parity=0, k=2, bs=4, n_base=8, n_pool=0, stats=True, inputs=False, spill=False, stop_at=None,
        sig="eager_unlink", up=True,
    )
    capshard.open_plan(d, plan)
    # Force accumulator under d / "accum" so we can inspect files deterministically without touching /dev/shm.
    monkeypatch.setattr(capshard, "_shm_accum_dir", lambda _d, _plan, _est: Path(_d) / "accum")

    g = torch.Generator().manual_seed(7)
    raw_H = [
        {"a": torch.randn(16, 16, generator=g, dtype=torch.float64), "b": torch.randn(12, 12, generator=g, dtype=torch.float64)}
        for _ in range(2)
    ]
    raw_C = [
        {"a": torch.randn(16, 16, generator=g, dtype=torch.float64)}
        for _ in range(2)
    ]
    raw_N = [
        {"a": torch.randn(16, 16, generator=g, dtype=torch.float64)}
        for _ in range(2)
    ]
    n_per = [{"a": 5, "b": 5}, {"a": 7, "b": 7}]

    # Reference via HessianSum
    hsum = capshard.HessianSum()
    for j in range(2):
        hsum.add({
            "slice": j,
            "H": {k: v.clone() for k, v in raw_H[j].items()},
            "n": dict(n_per[j]),
            "n_tok": n_per[j]["a"],
            "leader": {"a": "a", "b": "b"},
        })
    ref = hsum.result("cpu")

    # Reduce both slices into shared accumulator
    for j in range(2):
        hooks = types.SimpleNamespace(
            H={k: v.clone() for k, v in raw_H[j].items()},
            n=dict(n_per[j]),
            leader={"a": "a", "b": "b"},
            total_tokens=lambda _n=n_per[j]["a"]: _n,
        )
        utap = types.SimpleNamespace(
            C={k: v.clone() for k, v in raw_C[j].items()},
            N={k: v.clone() for k, v in raw_N[j].items()},
            n={"a": n_per[j]["a"]},
        )
        adir = capshard.reduce_slice_stats(d, plan, j, hooks, utap=utap)
        assert adir == d / "accum"

    assert (d / "accum" / "H_0000.bin").exists()
    assert (d / "accum" / "H_0001.bin").exists()
    assert (d / "accum" / "C_0000.bin").exists()
    assert (d / "accum" / "N_0000.bin").exists()

    # Spy on _mmap_f64 to prove prior .bin files are already unlinked before the next matrix is opened.
    orig_mmap = capshard._mmap_f64
    seen_exists_at_open: list[tuple[str, bool]] = []
    seen_labels: set[str] = set()

    def spy_mmap(path: Path, shape: tuple[int, ...], create_zero: bool):
        if path.name == "H_0001.bin":
            lbl = "H_0000_exists_when_H_0001_opens"
            if lbl not in seen_labels:
                seen_labels.add(lbl)
                seen_exists_at_open.append((lbl, (path.parent / "H_0000.bin").exists()))
        if path.name == "C_0000.bin":
            lbl = "H_0001_exists_when_C_0000_opens"
            if lbl not in seen_labels:
                seen_labels.add(lbl)
                seen_exists_at_open.append((lbl, (path.parent / "H_0001.bin").exists()))
        return orig_mmap(path, shape, create_zero)

    monkeypatch.setattr(capshard, "_mmap_f64", spy_mmap)
    got = capshard.finalize_accum(d, plan, "cpu")
    assert got is not None
    assert seen_exists_at_open == [
        ("H_0000_exists_when_H_0001_opens", False),
        ("H_0001_exists_when_C_0000_opens", False),
    ]
    assert not (d / "accum").exists()
    assert not (d / "accum.loc").exists()
    assert capshard.read_accum_state(d) == capshard.AccumState.FINALIZED

    # Exact bit parity against HessianSum
    for k in ("a", "b"):
        assert torch.equal(got["H"][k], ref["H"][k])
    assert torch.equal(got["up"]["a"]["C"], ((raw_C[0]["a"] + raw_C[1]["a"]) / 12).float())
    assert torch.equal(got["up"]["a"]["N"], ((raw_N[0]["a"] + raw_N[1]["a"]) / 12).float())


def test_capshard_finalize_accum_corrupt_control_cleans_up(tmp_path: Path, monkeypatch):
    from fitq.convert.runtime import capshard

    d = tmp_path / "capshard" / "L001"
    plan = capshard.make_plan(
        l=1, parity=0, k=2, bs=4, n_base=8, n_pool=0, stats=True, inputs=False, spill=False, stop_at=None,
        sig="corrupt_ctrl", up=False,
    )
    capshard.open_plan(d, plan)
    monkeypatch.setattr(capshard, "_shm_accum_dir", lambda _d, _plan, _est: Path(_d) / "accum")
    for j in range(2):
        hooks = types.SimpleNamespace(
            H={"a": torch.ones(4, 4, dtype=torch.float64), "b": torch.ones(4, 4, dtype=torch.float64)},
            n={"a": 4, "b": 4},
            leader={"a": "a", "b": "b"},
            total_tokens=lambda: 4,
        )
        capshard.reduce_slice_stats(d, plan, j, hooks)

    # Planted-fault control: truncate H_0001.slices.json so it is missing slice 1 -> MUST fail before opening any bin.
    (d / "accum" / "H_0001.slices.json").write_text(json.dumps([0]))
    opened: list[str] = []
    monkeypatch.setattr(capshard, "_mmap_f64", lambda p, *a, **k: opened.append(p.name))
    with pytest.raises(capshard.AccumCorruptError, match="H_0001"):
        capshard.finalize_accum(d, plan, "cpu")
    assert opened == []
    assert not (d / "accum").exists()
    assert capshard.read_accum_state(d) == capshard.AccumState.CORRUPT


def test_assembly_reclaim_and_cleanup_remove_capshard_and_hout_work(tmp_path: Path):
    from fitq.convert.assembly import _cleanup_work_after_verify, _reclaim_pre_assembly_scratch
    from fitq.format.records import ExactTensor
    from fitq.format.writer import write as fitq_write

    work = tmp_path / "work"
    tdir = tmp_path / "transient"
    folder = tmp_path / "out_model"
    model_dir = tmp_path / "src_model"
    ext_accum = tmp_path / "ext_shm_accum"
    for p in (work, tdir / "streams", tdir / "capture", tdir / "capshard" / "L000", tdir / "hout_work", folder, model_dir, ext_accum):
        p.mkdir(parents=True, exist_ok=True)
    (tdir / "streams" / "base.0.bin").write_bytes(b"\x00" * 1024)
    (tdir / "capture" / "L000.calls.pt").write_bytes(b"\x00" * 1024)
    (tdir / "capshard" / "L000" / "s000.pt").write_bytes(b"\x00" * 2048)
    (ext_accum / "H_0000.bin").write_bytes(b"\x00" * 4096)
    (tdir / "capshard" / "L000" / "accum.loc").write_text(str(ext_accum))
    (tdir / "hout_work" / "tmp.bin").write_bytes(b"\x00" * 1024)

    # 1) keep_work=True must not delete anything
    assert _reclaim_pre_assembly_scratch(
        work=work, tdir=tdir, capd=tdir / "capture", folder=folder, model_dir=model_dir,
        streams={}, keep_work=True, log=lambda _m: None,
    ) == 0
    assert (tdir / "capshard" / "L000" / "s000.pt").exists()
    assert ext_accum.exists()

    # 2) Pre-assembly reclaim cleans streams, capture, capshard, and any locator-referenced accum dir
    reclaimed = _reclaim_pre_assembly_scratch(
        work=work, tdir=tdir, capd=tdir / "capture", folder=folder, model_dir=model_dir,
        streams={}, keep_work=False, log=lambda _m: None,
    )
    assert reclaimed >= 4096
    assert not (tdir / "capshard").exists()
    assert not ext_accum.exists()
    assert not (tdir / "capture").exists()
    assert not (tdir / "streams").exists()

    # 3) Post-verify cleanup cleans remaining capshard / hout_work and rmdirs empty separate transient dir
    (tdir / "capshard" / "L001").mkdir(parents=True)
    (tdir / "capshard" / "L001" / "plan.json").write_text("{}")
    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "model": {"model_type": "qwen3"},
    }
    fitq_write(folder, [ExactTensor(name="w", tensor=torch.zeros(4, 4, dtype=torch.bfloat16))], meta=meta)
    assert _cleanup_work_after_verify(folder, folder, work, tdir, keep_work=False, log=lambda _m: None) is True
    assert not work.exists()
    assert not tdir.exists()


# ----------------------------------------------------------------------------------------------------------------------
# 3. rounding.py avoidable W.clone() / W_ref.clone() VRAM trim (0-bit parity + zero aliasing + clone count)
# ----------------------------------------------------------------------------------------------------------------------
class _Block16DummyQuantizer:
    """Minimal row-separable block_cols=16 quantizer with quantize_many (no refit_row_scales)."""

    block_cols = 16
    row_separable = True

    def __init__(self, step: float = 0.125):
        self.step = float(step)
        self.s = None
        self.last_states = None

    def group_cols(self, n_in: int) -> int:
        return n_in

    def fit(self, W: torch.Tensor, H: torch.Tensor) -> None:
        pass

    def fit_group(self, Wg: torch.Tensor, g0: int) -> None:
        self.s = Wg.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 7.0

    def quantize(self, Wb: torch.Tensor, b0: int) -> torch.Tensor:
        q = torch.clamp(torch.round(Wb / self.s), -7.0, 7.0)
        self.last_states = q.to(torch.int64).reshape(Wb.shape[0] // 16, 16, 16)[:, :, 0]
        return q * self.s

    @classmethod
    def quantize_many(cls, qs, wbs, cols):
        return [q.quantize(wb, c) for q, wb, c in zip(qs, wbs, cols)]


def _make_pd_hessian(n: int, seed: int, *, dead_cols: tuple[int, ...] = ()) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float32)
    H = (A.T @ A) / n + 0.1 * torch.eye(n, dtype=torch.float32)
    for c in dead_cols:
        H[c, :] = 0.0
        H[:, c] = 0.0
    return H


@pytest.mark.parametrize("dead_cols", [(), (3, 19)])
@pytest.mark.parametrize("use_precomputed", [False, True])
def test_rounding_inplace_and_wref_trim_bit_exact(dead_cols, use_precomputed):
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.rounding import ldlq, precompute_ldlq

    g = torch.Generator().manual_seed(123)
    m, n = 64, 64
    W0 = torch.randn(m, n, generator=g, dtype=torch.float32) * 0.4
    H = _make_pd_hessian(n, seed=456, dead_cols=dead_cols)

    for q_cls in (Plain8Quantizer, _Block16DummyQuantizer):
        q_ref = q_cls("ref") if q_cls is not _Block16DummyQuantizer else q_cls()
        q_inp = q_cls("inp") if q_cls is not _Block16DummyQuantizer else q_cls()
        pre = precompute_ldlq(H, 0.01, q_ref.block_cols, "test") if use_precomputed else None

        W_keep = W0.clone()
        Q_ref = ldlq(W_keep, H, q_ref, damp=0.01, lazy=32, what="ref", precomputed=pre, inplace=False)
        # inplace=False MUST leave caller's W untouched
        assert torch.equal(W_keep, W0)

        W_mut = W0.clone()
        Q_inp = ldlq(W_mut, H, q_inp, damp=0.01, lazy=32, what="inp", precomputed=pre, inplace=True)
        # 0-bit exact parity
        assert torch.equal(Q_inp, Q_ref)
        assert torch.equal(q_inp.s, q_ref.s)
        if isinstance(q_ref, Plain8Quantizer):
            assert torch.equal(q_inp._u8, q_ref._u8)

        # Planted-fault control: if W_mut was mutated (no refit), re-running ldlq on the mutated W_mut
        # MUST NOT match Q_ref (proves our equality check detects aliasing / mutation bugs!).
        if q_cls is not Plain8Quantizer:
            assert not torch.equal(W_mut, W0)
            q_bad = q_cls("bad") if q_cls is not _Block16DummyQuantizer else q_cls()
            Q_bad = ldlq(W_mut.clone(), H, q_bad, damp=0.01, lazy=32, what="bad", precomputed=pre, inplace=False)
            assert not torch.equal(Q_bad, Q_ref)


def test_rounding_clone_count_reduction_and_view_safety(monkeypatch):
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.rounding import ldlq

    g = torch.Generator().manual_seed(99)
    m, n = 48, 64
    W0 = torch.randn(m, n, generator=g, dtype=torch.float32) * 0.3
    H = _make_pd_hessian(n, seed=101)

    orig_clone = torch.Tensor.clone
    full_clones = [0]

    def counting_clone(self, *args, **kwargs):
        if self.ndim == 2 and tuple(self.shape) == (m, n):
            full_clones[0] += 1
        return orig_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", counting_clone)

    # 1) Non-refit quantizer (_Block16DummyQuantizer): inplace=False does 1 full clone; inplace=True does 0 full clones!
    W_a = orig_clone(W0)
    full_clones[0] = 0
    Q_safe = ldlq(W_a, H, _Block16DummyQuantizer(), damp=0.01, lazy=32, inplace=False)
    assert full_clones[0] == 1
    assert torch.equal(W_a, W0)

    W_b = orig_clone(W0)
    full_clones[0] = 0
    Q_inp = ldlq(W_b, H, _Block16DummyQuantizer(), damp=0.01, lazy=32, inplace=True)
    assert full_clones[0] == 0
    assert torch.equal(Q_inp, Q_safe)

    # 2) Plain8Quantizer (with refit_row_scales) on live H: only 1 full clone instead of 2, and W untouched!
    W_c = orig_clone(W0)
    full_clones[0] = 0
    Q_p8 = ldlq(W_c, H, Plain8Quantizer("p8"), damp=0.01, lazy=32, inplace=False)
    assert full_clones[0] == 1
    assert torch.equal(W_c, W0)
    assert torch.isfinite(Q_p8).all()

    # 3) Broadcast / non-contiguous view with inplace=True MUST safely clone instead of aliasing rows!
    monkeypatch.setattr(torch.Tensor, "clone", orig_clone)
    row = torch.randn(1, n, generator=g, dtype=torch.float32) * 0.3
    W_view = row.expand(m, n)
    Q_view_safe = ldlq(W_view.contiguous(), H, _Block16DummyQuantizer(), damp=0.01, lazy=32, inplace=False)
    Q_view_inp = ldlq(W_view, H, _Block16DummyQuantizer(), damp=0.01, lazy=32, inplace=True)
    assert torch.equal(Q_view_inp, Q_view_safe)


def test_round_items_consume_w_and_alias_guard_bit_exact():
    from fitq.convert.twosided import Item, round_items

    g = torch.Generator().manual_seed(321)
    m, n = 32, 64
    W1 = torch.randn(m, n, generator=g, dtype=torch.float32) * 0.3
    W2 = torch.randn(m, n, generator=g, dtype=torch.float32) * 0.3
    H = _make_pd_hessian(n, seed=654)

    # 1) Unaliased lockstep batch with consume_w=True vs consume_w=False -> 0-bit identical
    r_safe = round_items(
        [
            Item(name="a", W=W1.clone(), H=H, q=_Block16DummyQuantizer(), consume_w=False),
            Item(name="b", W=W2.clone(), H=H, q=_Block16DummyQuantizer(), consume_w=False),
        ],
        damp=0.01,
        lazy=32,
    )
    W1_c, W2_c = W1.clone(), W2.clone()
    r_cons = round_items(
        [
            Item(name="a", W=W1_c, H=H, q=_Block16DummyQuantizer(), consume_w=True),
            Item(name="b", W=W2_c, H=H, q=_Block16DummyQuantizer(), consume_w=True),
        ],
        damp=0.01,
        lazy=32,
    )
    assert torch.equal(r_cons["a"].Q, r_safe["a"].Q)
    assert torch.equal(r_cons["b"].Q, r_safe["b"].Q)
    assert torch.equal(r_cons["a"].states, r_safe["a"].states)
    assert torch.equal(r_cons["b"].states, r_safe["b"].states)

    # 2) Stacked group (len(u) > 1): caller's it.W MUST remain untouched even though stacked temp runs in-place
    W1_g, W2_g = W1.clone(), W2.clone()
    r_grp = round_items(
        [
            Item(name="a", W=W1_g, H=H, q=_Block16DummyQuantizer(), group="g0", consume_w=False),
            Item(name="b", W=W2_g, H=H, q=_Block16DummyQuantizer(), group="g0", consume_w=False),
        ],
        damp=0.01,
        lazy=32,
    )
    assert torch.equal(W1_g, W1) and torch.equal(W2_g, W2)
    assert torch.equal(r_grp["a"].Q, r_safe["a"].Q)
    assert torch.equal(r_grp["b"].Q, r_safe["b"].Q)

    # 3) Alias guard: two distinct items pointing to the SAME tensor with consume_w=True MUST NOT corrupt each other
    W_shared = W1.clone()
    r_alias = round_items(
        [
            Item(name="a1", W=W_shared, H=H, q=_Block16DummyQuantizer(), consume_w=True),
            Item(name="a2", W=W_shared, H=H, q=_Block16DummyQuantizer(), consume_w=True),
        ],
        damp=0.01,
        lazy=32,
    )
    assert torch.equal(W_shared, W1)
    assert torch.equal(r_alias["a1"].Q, r_safe["a"].Q)
    assert torch.equal(r_alias["a2"].Q, r_safe["a"].Q)


def test_sensitivity_post_merge_cleans_clean_cache_and_shards(tmp_path: Path):
    """After sensitivity shard merge verifies sensitivity.json, transient clean_cache and shard_* dirs are deleted."""
    import json
    from fitq.convert.runtime.subprocess_orch import run_parallel_shard_merge

    sens_dir = tmp_path / "sensitivity"
    cc_dir = sens_dir / "clean_cache"
    sh0 = sens_dir / "shard_0"
    sh1 = sens_dir / "shard_1"
    for d in (cc_dir, sh0, sh1):
        d.mkdir(parents=True)
        (d / "dummy.bin").write_bytes(b"x" * 1024)
    (cc_dir / "clean_meta.json").write_text("{}", encoding="utf-8")
    (sh0 / "shard_0_of_2.json").write_text(
        json.dumps({"schema": "fitq-fisher-shard/1", "shard": 0, "num_shards": 2}), encoding="utf-8"
    )
    (sh1 / "shard_1_of_2.json").write_text(
        json.dumps({"schema": "fitq-fisher-shard/1", "shard": 1, "num_shards": 2}), encoding="utf-8"
    )

    stage = {
        "name": "sensitivity",
        "module": "fitq.budget.auto_sensitivity",
        "multi_gpu": {
            "gpus": ["0", "1"],
            "clean_cache_dir": str(cc_dir),
            "clean_argv": ["--clean-only"],
            "shards": [
                {"gpu": "0", "shard": "0/2", "out": str(sh0), "argv": []},
                {"gpu": "1", "shard": "1/2", "out": str(sh1), "argv": []},
            ],
            "merge_argv": ["--merge", str(sh0), str(sh1), "--out", str(sens_dir)],
        },
    }

    # Planted control: merge returns 0 but fails to write valid sensitivity.json -> MUST NOT delete clean_cache/shards
    rc_bad = run_parallel_shard_merge(stage, keep_work=True, run_stage_fn=lambda _m, _a, extra_env=None: 0)
    assert rc_bad == 0
    assert cc_dir.is_dir() and sh0.is_dir() and sh1.is_dir()

    # Valid merge writes verified sensitivity.json with non-empty units -> cleans clean_cache + shard_0 + shard_1
    def _ok_merge(_m, _a, extra_env=None):
        (sens_dir / "sensitivity.json").write_text(json.dumps({"units": [{"uid": "L0.attn"}]}), encoding="utf-8")
        return 0

    rc_ok = run_parallel_shard_merge(stage, keep_work=True, run_stage_fn=_ok_merge)
    assert rc_ok == 0
    assert (sens_dir / "sensitivity.json").is_file()
    assert not cc_dir.exists()
    assert not sh0.exists()
    assert not sh1.exists()
