# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Write-once sidecar carry (``sidecar-v1``) unit, lifecycle, and 0-bit E2E parity tests.

Covers:
  1. Family-agnostic ``SidecarStore`` multi-slot I/O, planted-fault integrity, and reclamation
  2. Plan/bijection invariants for ``GlmLoopArch``, ``KimiArch``, ``Inkling2SmallArch``, ``Inkling2LoopArch``
  3. End-to-end ``driver.py`` 0-bit exact parity (``sidecar-v1`` vs full-width carry) + crash-resume:
       - ``glm_loop`` (prelude/loop/coda, mixed full/shared indexers, base/long/pool, valid_mask, MTP + HEAD)
       - ``kimi_k3`` and ``kimi_k31`` (dense/sparse DSA, 3 AttnRes blocks, pool drop, mid-trunk & HEAD resume)
       - ``inkling2_small`` (unlooped AttnRes, sliding+full layers, pool drop, HEAD resume)
       - ``inkling2_loop`` (3-pass looped AttnRes, early dead-pass reclamation, mid-loop resume)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fitq.convert.families.glm_loop import GlmLoopArch
from fitq.convert.families.inkling2 import Inkling2LoopArch, Inkling2SmallArch
from fitq.convert.families.kimi_k3 import KimiArch, KimiBlock
from fitq.convert.runtime.carry import SIDECAR_VERSION
from fitq.convert.runtime.sidecar import (
    SIDECAR_DIRNAME,
    SidecarSlot,
    SidecarStore,
    dead_slots,
    live_slots,
    open_carry_streams,
    sidecar_path,
    sidecar_root,
)
from fitq.convert.runtime.workers import Stream
from fitq.format.container import MANIFEST_NAME, read as fitq_read

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------------------------------------------------
# 1. Family-agnostic SidecarStore unit tests & family plan invariants
# ----------------------------------------------------------------------------------------------------------------------
def test_sidecar_store_multi_slot_integrity_and_reclamation(tmp_path: Path):
    """SidecarStore reads/writes multiple named slots per step, fails closed on 1-byte corruption, and reclaims."""

    class _MockMultiSlotArch:
        def sidecar_plan(self, seq_len: int) -> list[SidecarSlot]:
            return [
                SidecarSlot(name="block_0", width=8, produced_at=0, read_at=(2, 3), last_read_at=3, kind="block", index=0),
                SidecarSlot(name="block_1", width=8, produced_at=1, read_at=(3,), last_read_at=3, kind="block", index=1),
            ]

    N, S, D = 4, 16, 8
    ids = torch.zeros((N, S), dtype=torch.int64)
    st_base = Stream(tmp_path / "streams", "base", ids, D, torch.bfloat16)
    st_pool = Stream(tmp_path / "streams", "pool", ids, D, torch.bfloat16)
    store = SidecarStore(tmp_path, _MockMultiSlotArch(), {"base": st_base, "pool": st_pool}, torch.bfloat16)

    g = torch.Generator().manual_seed(7)
    b0 = torch.randn((N, S, D), generator=g, dtype=torch.bfloat16)
    b1 = torch.randn((N, S, D), generator=g, dtype=torch.bfloat16)

    state: dict = {"next": 0, "parity": 0}
    step0_recs = {}
    for sname in ("base", "pool"):
        with store.open_step(sname, 0, bs=2, dev="cpu") as sio:
            for i in range(0, N, 2):
                sio.put_outputs(i, {"block_0": b0[i : i + 2]})
        step0_recs[sname] = sio.written_receipts
    store.record_committed_sidecars(state, step0_recs)
    state["next"] = 1

    step1_recs = {}
    for sname in ("base", "pool"):
        with store.open_step(sname, 1, bs=2, dev="cpu") as sio:
            for i in range(0, N, 2):
                sio.put_outputs(i, {"block_1": b1[i : i + 2]})
        step1_recs[sname] = sio.written_receipts
    store.record_committed_sidecars(state, step1_recs)
    state["next"] = 2

    # Retiring pool drops its sidecars immediately while leaving base intact.
    freed_pool = store.reclaim_dead_sidecars(2, state, drop_streams={"pool"})
    assert freed_pool > 0
    assert not sidecar_path(tmp_path, "pool", "block_0").exists()
    assert not sidecar_path(tmp_path, "pool", "block_1").exists()
    assert "pool" not in state.get("sidecar_receipts", {})
    store.verify_live_sidecars(state, 3, ["base"])

    # Step 3 reads both block_0 and block_1 simultaneously.
    got0, got1 = [], []
    with store.open_step("base", 3, bs=2, dev="cpu") as sio:
        for _ in range(0, N, 2):
            ins = sio.next_inputs(S)
            assert set(ins.keys()) == {"block_0", "block_1"}
            got0.append(ins["block_0"])
            got1.append(ins["block_1"])
    assert torch.equal(torch.cat(got0, dim=0), b0)
    assert torch.equal(torch.cat(got1, dim=0), b1)

    # Planted-fault control: 1-byte flip in block_0 MUST fail resume verification loudly.
    p0 = sidecar_path(tmp_path, "base", "block_0")
    raw = bytearray(p0.read_bytes())
    raw[13] ^= 0x5A
    p0.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="failed integrity check"):
        store.verify_live_sidecars(state, 3, ["base"])

    # Post-commit reclamation unlinks both consumed slots cleanly.
    assert [s.name for s in dead_slots(store.plans["base"], 4)] == ["block_0", "block_1"]
    store.reclaim_dead_sidecars(4, state)
    assert not p0.exists() and not sidecar_path(tmp_path, "base", "block_1").exists()
    assert not state.get("sidecar_receipts")


@pytest.mark.parametrize(
    "layout,start,count,cycles,coda",
    [
        ("FSFSFFS", 2, 3, 2, 2),
        ("FFSFSSF", 2, 3, 2, 2),
        ("FFSFSSS", 2, 3, 2, 2),
        ("FSFSFSFS", 2, 4, 2, 2),
        ("FSFSFSF", 2, 3, 3, 2),
        ("FSFF", 1, 1, 2, 2),
    ],
)
def test_glm_loop_sidecar_plan_matches_carry_fields(layout, start, count, cycles, coda):
    """At every step a=1..len(schedule)-1, GlmLoopArch live sidecars + narrow carry match carry_fields(a) 1-to-1."""
    arch = GlmLoopArch.__new__(GlmLoopArch)
    arch.D = 128
    arch.n_layers = len(layout)
    arch.dtype = torch.bfloat16
    arch.tc = SimpleNamespace(
        hidden_size=128,
        num_hidden_layers=len(layout),
        loop_prelude_layers=start,
        loop_layers=count,
        loop_cycles=cycles,
        loop_coda_layers=coda,
        kv_lora_rank=32,
        qk_rope_head_dim=16,
        index_topk=16,
        indexer_types=["full" if c == "F" else "shared" for c in layout],
    )
    arch._init_carry()
    arch.configure_sequence_length(128)
    plan = arch.sidecar_plan(seq_len=128)
    for step in range(1, len(arch.schedule)):
        expected = set(arch.carry_fields(step))
        got = {(0, arch.D)}
        if arch._reads_last_selection(step):
            got.add((arch.D + arch._latent, arch._select))
        for slot in live_slots(plan, step):
            got.add((slot.wide_offset, slot.wide_width))
        assert got == expected, (layout, step, got ^ expected)


def test_kimi_k3_sidecar_plan_and_narrow_width():
    """KimiArch sidecar plan narrows ping-pong streams to 1*D and keeps sealed AttnRes blocks live through final()."""
    arch = KimiArch.__new__(KimiArch)
    arch.D = 128
    arch.n_layers = 6
    arch.block = 2
    arch.W = arch.D * (1 + (arch.n_layers + arch.block - 1) // arch.block)

    assert arch.W == 4 * arch.D
    assert arch.sidecar_stream_width(64) == arch.D
    plan = arch.sidecar_plan(64)
    assert [(s.name, s.produced_at, s.last_read_at, s.read_at) for s in plan] == [
        ("block_000", 0, 6, (1, 2, 3, 4, 5, 6)),
        ("block_001", 2, 6, (3, 4, 5, 6)),
        ("block_002", 4, 6, (5, 6)),
    ]
    assert [s.name for s in live_slots(plan, 6)] == ["block_000", "block_001", "block_002"]
    assert [s.name for s in dead_slots(plan, 7)] == ["block_000", "block_001", "block_002"]


def test_inkling2_sidecar_plan_and_early_reclamation():
    """Inkling2SmallArch and Inkling2LoopArch narrow streams to 1*D and reclaim dead intermediate pass blocks early."""
    # 1. Unlooped Inkling2SmallArch (n_layers=6, block=2)
    small = Inkling2SmallArch.__new__(Inkling2SmallArch)
    small.D = 64
    small.n_layers = 6
    small.block = 2
    small.final_blocks = 3
    small.slots = {"h": (0, 1), "blocks": (1, 3)}
    small.W = 4 * small.D
    assert small.sidecar_stream_width(64) == small.D
    plan_s = small.sidecar_plan(64)
    assert [(s.name, s.produced_at, s.last_read_at) for s in plan_s] == [
        ("hist_000", 0, 6),
        ("hist_002", 1, 6),
        ("hist_004", 3, 6),
    ]

    # 2. Looped Inkling2LoopArch (L=8, block=2, ls=2, le=6, passes=3 -> 16 apps):
    #    Pass-0 loop snapshots (hist_004, hist_006) are only read in pass 1 (steps 6..9) and MUST become dead by step 10!
    loop = Inkling2LoopArch.__new__(Inkling2LoopArch)
    loop.D = 64
    loop.n_layers = 8
    loop.tc = SimpleNamespace(
        loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, n_layers_per_attn_res_block=2
    )
    loop._init_conversion_mapping = lambda: None
    loop._init_carry()
    assert loop.W > 5 * loop.D
    assert loop.sidecar_stream_width(64) == loop.D
    plan_l = loop.sidecar_plan(64)
    by_name = {s.name: s for s in plan_l}
    # Pass-0 internal block (j=4) & pass-0 output (j=6) die after pass-1 finishes (step 9 -> dead at step 10).
    assert by_name["hist_004"].produced_at == 3 and by_name["hist_004"].last_read_at == 9
    assert by_name["hist_006"].produced_at == 5 and by_name["hist_006"].last_read_at == 9
    assert {"hist_004", "hist_006"}.issubset({s.name for s in dead_slots(plan_l, 10)})
    # Final AttnRes blocks stay live through final() at step 16.
    _, final_b, _, _ = loop._sidecar_step_refs(len(loop.schedule))
    assert {f"hist_{j:03d}" for j in final_b} == {s.name for s in live_slots(plan_l, len(loop.schedule))}


# ----------------------------------------------------------------------------------------------------------------------
# 2. Shared E2E driver helpers & exact 0-bit comparison
# ----------------------------------------------------------------------------------------------------------------------
def _make_calib(path: Path, *, base_rows: int = 4, pool_rows: int = 4, seq_len: int = 128,
                long_rows: int = 0, long_len: int = 192, seed: int = 2026) -> Path:
    from fitq.convert.sources import _mask_sha256, ids_sha256

    path.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    total_rows = base_rows + pool_rows
    ids = torch.randint(1, 128, (total_rows, seq_len), generator=g)
    vm = torch.zeros((total_rows, seq_len), dtype=torch.bool)
    # Trigger align=64 trimmed stream I/O with mixed short and full rows.
    pattern = [40, seq_len, 55, min(seq_len, 100), 48, seq_len, 30, min(seq_len, 96)]
    row_lens = [pattern[r % len(pattern)] for r in range(total_rows)]
    for r, rl in enumerate(row_lens):
        vm[r, :rl] = True
        ids[r, rl:] = 0

    torch.save(ids, path / "tokens.pt")
    torch.save(vm, path / "valid_mask.pt")
    meta = dict(rows=total_rows, seq_len=seq_len, ids_sha256=ids_sha256(ids))
    files = {
        "tokens.pt": meta,
        "valid_mask.pt": {"mask_sha256": _mask_sha256(vm)},
    }
    manifest = {
        "format": "fitq-calib-ingest/1",
        "text_id": f"sidecar_parity_{seed}",
        "pack_mode": "single-doc",
        "base_rows": base_rows,
        "row_lengths": row_lens,
        "files": files,
        **meta,
    }
    if long_rows > 0:
        long_ids = torch.randint(1, 128, (long_rows, long_len), generator=g)
        long_vm = torch.zeros((long_rows, long_len), dtype=torch.bool)
        long_lens = [min(long_len, 100 if r % 2 == 0 else long_len) for r in range(long_rows)]
        for r, rl in enumerate(long_lens):
            long_vm[r, :rl] = True
            long_ids[r, rl:] = 0
        torch.save(long_ids, path / "tokens_long.pt")
        torch.save(long_vm, path / "valid_mask_long.pt")
        files["tokens_long.pt"] = dict(rows=long_rows, seq_len=long_len, ids_sha256=ids_sha256(long_ids))
        files["valid_mask_long.pt"] = {"mask_sha256": _mask_sha256(long_vm)}
        manifest["long_row_lengths"] = long_lens
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def _assert_packages_bit_exact(dir_a: Path, dir_b: Path, label: str) -> None:
    from tests.test_speed_s6_moe_pipe import _logical_fitq_digest

    assert _logical_fitq_digest(dir_a / MANIFEST_NAME) == _logical_fitq_digest(dir_b / MANIFEST_NAME), (
        f"{label}: logical FITQ digest mismatch"
    )
    with fitq_read(dir_a / MANIFEST_NAME) as fa, fitq_read(dir_b / MANIFEST_NAME) as fb:
        assert sorted(fa.tensors.keys()) == sorted(fb.tensors.keys()), f"{label}: tensor keys differ"
        assert len(fa.tensors) > 0
        for name in sorted(fa.tensors.keys()):
            ea, eb = fa.entry(name), fb.entry(name)
            assert ea["kind"] == eb["kind"], f"{label} {name}: kind mismatch"
            if ea["kind"] == "signs":
                continue
            ta = (fa.exact_tensor(name) if ea["kind"] == "exact" else fa.weight(name)).contiguous()
            tb = (fb.exact_tensor(name) if eb["kind"] == "exact" else fb.weight(name)).contiguous()
            assert ta.dtype == tb.dtype and ta.shape == tb.shape, f"{label} {name}: shape/dtype mismatch"
            assert torch.equal(ta.view(torch.uint8), tb.view(torch.uint8)), f"{label} {name}: bits differ"


def _assert_head_hessian_bit_exact(work_a: Path, work_b: Path, label: str) -> None:
    ha = torch.load(work_a / "head_hessian.pt", map_location="cpu", weights_only=False)
    hb = torch.load(work_b / "head_hessian.pt", map_location="cpu", weights_only=False)
    assert ha["ne"] == hb["ne"], f"{label}: head_hessian token count differs"
    assert torch.equal(ha["He"].view(torch.uint8), hb["He"].view(torch.uint8)), f"{label}: head_hessian bits differ"


_STOP_AT_SCRIPT = """
import os
from fitq.convert.runtime import ux
ux.reap_stale_fitq_shm = lambda **kw: []
from fitq.convert import driver
from fitq.convert.runtime import atomic

stop_next = int(os.environ["STOP_AFTER_NEXT"])
orig_save = atomic.atomic_write_json

def patched(path, obj, *args, **kw):
    orig_save(path, obj, *args, **kw)
    if path.name == "state.json" and obj.get("next") == stop_next:
        os._exit(77)

atomic.atomic_write_json = patched
driver.atomic_write_json = patched
driver.main()
"""

_RUN_CLEAN_SCRIPT = """
from fitq.convert.runtime import ux
ux.reap_stale_fitq_shm = lambda **kw: []
from fitq.convert import driver
driver.main()
"""

_STOP_AT_CAPSHARD_SLICE_SCRIPT = """
import os
from fitq.convert.runtime import ux
ux.reap_stale_fitq_shm = lambda **kw: []
from fitq.convert import driver
from fitq.convert.runtime import capshard

stop_layer_dir = os.environ["STOP_CAPSHARD_DIR"]
stop_slice = int(os.environ["STOP_CAPSHARD_SLICE"])
orig_save_partial = capshard.save_partial

def patched_save_partial(d, j, obj):
    orig_save_partial(d, j, obj)
    if d.name == stop_layer_dir and int(j) == stop_slice:
        os._exit(78)

capshard._shm_accum_dir = lambda d, plan, est_bytes, **kw: d / "accum"
capshard.save_partial = patched_save_partial
driver.main()
"""


def _run_driver(
    model_dir: Path,
    calib_dir: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    extra: tuple[str, ...] = (),
    rc: int | None = 0,
    stop_after_next: int | None = None,
    stop_capshard: tuple[str, int] | None = None,
    calib_n: int = 4,
    calib_bs: int = 2,
) -> tuple[int, str]:
    if stop_capshard is not None:
        script = _STOP_AT_CAPSHARD_SLICE_SCRIPT
    elif stop_after_next is not None:
        script = _STOP_AT_SCRIPT
    else:
        script = _RUN_CLEAN_SCRIPT
    cmd = [
        sys.executable, "-c", script,
        "--model", str(model_dir),
        "--text", str(calib_dir),
        "--calib-n", str(calib_n),
        "--calib-bs", str(calib_bs),
        "--format", "2.0-dev",
        "--bits", "4",
        "--code", "fq4",
        "--rounding", "onesided",
        "--head", "plain8",
        "--device", "cpu",
        "--write-procs", "1",
        "--threads", "1",
        "--out", str(out_dir),
        "--work", str(work_dir),
        *extra,
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        FITQ_SHM_STREAMS="0",
        FITQ_SHARED_EXPERTS="0",
    )
    if stop_after_next is not None:
        env["STOP_AFTER_NEXT"] = str(stop_after_next)
    if stop_capshard is not None:
        env["STOP_CAPSHARD_DIR"] = str(stop_capshard[0])
        env["STOP_CAPSHARD_SLICE"] = str(int(stop_capshard[1]))
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    if rc is not None:
        assert proc.returncode == rc, proc.stdout[-6000:]
    return proc.returncode, proc.stdout


# ----------------------------------------------------------------------------------------------------------------------
# 3. Family 1: glm_loop E2E parity + crash-resume + sidecar unlink
# ----------------------------------------------------------------------------------------------------------------------
def test_glm_loop_e2e_sidecar_parity_and_crash_resume(tmp_path: Path):
    import tests.test_glm_loop as tgl

    p_start, p_count, p_coda = 2, 4, 2
    p_layers = p_start + p_count + p_coda
    p_layout = "FSFSFSFS"
    saved = (tgl.START, tgl.COUNT, tgl.CODA, tgl.LAYERS, tgl.TOPK, tgl.WINDOW)
    tgl.START, tgl.COUNT, tgl.CODA, tgl.LAYERS, tgl.TOPK, tgl.WINDOW = p_start, p_count, p_coda, p_layers, 16, 8
    try:
        model = tgl.make_model(tmp_path / "model", p_layout, dtype=torch.bfloat16)
    finally:
        tgl.START, tgl.COUNT, tgl.CODA, tgl.LAYERS, tgl.TOPK, tgl.WINDOW = saved

    calib = _make_calib(tmp_path / "calib", base_rows=4, pool_rows=4, seq_len=128, long_rows=2, long_len=192)
    role_args = tuple(x for r in ("attn", "indexer", "mlp", "experts", "shared") for x in ("--role-code", f"{r}=plain8"))
    common = (
        "--model-settings", str(model.profile),
        "--coverage", "auto", "--moe-cover-cap", "2.0", "--moe-cover-n", "80",
        "--capture-spill", "--mtp", "plain8", *role_args,
    )

    # Full-width baseline (--keep-work disables carry_storage -> unmodified wide stream path)
    wide_out, wide_work = tmp_path / "wide_out", tmp_path / "wide_work"
    _run_driver(model.path, calib, wide_out, wide_work, extra=common + ("--keep-work",))
    assert "carry_storage" not in json.loads((wide_work / "state.json").read_text())

    # Fresh sidecar-v1 run
    sc_out, sc_work = tmp_path / "sc_out", tmp_path / "sc_work"
    _run_driver(model.path, calib, sc_out, sc_work, extra=common + ("--defer-work-cleanup",))
    assert json.loads((sc_work / "state.json").read_text())["carry_storage"] == SIDECAR_VERSION
    sc_dir = sidecar_root(sc_work)
    assert not sc_dir.exists() or not list(sc_dir.rglob("*.bin"))
    _assert_packages_bit_exact(wide_out, sc_out, "glm_loop fresh")
    _assert_head_hessian_bit_exact(wide_work, sc_work, "glm_loop fresh")

    # Crash-resume mid-pass-1 + verified reclamation of consumed sidecars
    cr_out, cr_work = tmp_path / "cr_out", tmp_path / "cr_work"
    stop_mid = p_start + p_count + 2  # step 8 (layer 4, pass 1)
    _run_driver(model.path, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",),
                rc=77, stop_after_next=stop_mid)
    for sname in ("base", "long", "pool"):
        assert not sidecar_path(cr_work, sname, "cycle_0").exists()
        assert not sidecar_path(cr_work, sname, "kv_000").exists()
        assert sidecar_path(cr_work, sname, "cycle_1").is_file()
        assert sidecar_path(cr_work, sname, "kv_002").is_file()
        assert sidecar_path(cr_work, sname, "sel_001").is_file()

    # Stop once after loop finishes: every sidecar file must be unlinked.
    stop_coda = p_start + 2 * p_count + 1
    _run_driver(model.path, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",),
                rc=77, stop_after_next=stop_coda)
    for sname in ("base", "long", "pool"):
        assert list((sidecar_root(cr_work) / sname).glob("*.bin")) == []

    _, log = _run_driver(model.path, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",))
    assert f"resuming at layer {stop_coda}" in log
    _assert_packages_bit_exact(wide_out, cr_out, "glm_loop crash-resume")
    _assert_head_hessian_bit_exact(wide_work, cr_work, "glm_loop crash-resume")


# ----------------------------------------------------------------------------------------------------------------------
# 4. Family 2: kimi_k3 & kimi_k31 E2E parity + pool drop + planted-fault + HEAD resume
# ----------------------------------------------------------------------------------------------------------------------
def _make_kimi_checkpoint(path: Path, *, sparse: bool, n_layers: int = 6, block: int = 2,
                          width: int = 64, latent: int = 32) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    pfx = "language_model.model."
    kda = [i + 1 for i in range(n_layers) if i % 2 == 0]
    full = [i + 1 for i in range(n_layers) if i % 2 == 1]
    tc = dict(
        model_type="kimi_linear", num_hidden_layers=n_layers, hidden_size=width, vocab_size=128,
        rms_norm_eps=1e-5, attn_res_block_size=block, first_k_dense_replace=1, intermediate_size=64,
        hidden_act="situ", activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
        moe_layer_freq=1, moe_router_activation_func="sigmoid", topk_method="noaux_tc",
        moe_renormalize=True, num_expert_group=1, topk_group=1, num_experts_per_token=2,
        routed_scaling_factor=1.25, num_experts=4, num_shared_experts=1, moe_intermediate_size=latent,
        routed_expert_hidden_size=latent, latent_moe_use_norm=True, num_attention_heads=2,
        qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16, q_lora_rank=32, kv_lora_rank=32,
        mla_use_nope=True, mla_use_output_gate=True,
        linear_attn_config=dict(kda_layers=kda, full_attn_layers=full, head_dim=16, num_heads=2,
                                short_conv_kernel_size=4, use_full_rank_gate=True, gate_lower_bound=-5.0),
    )
    if sparse:
        tc["dsa_config"] = dict(dsa_layers=full, index_topk=8, index_head_dim=16, index_num_heads=2,
                                index_rope_dim=0, index_topk_freq=1, index_k_norm_type="layernorm")
    cfg = dict(model_type="kimi_k31" if sparse else "kimi_k3", text_config=tc)
    (path / "config.json").write_text(json.dumps(cfg))
    rng = torch.Generator().manual_seed(309 if sparse else 305)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.08).to(torch.bfloat16)

    weights = {
        pfx + "embed_tokens.weight": rand(128, width),
        pfx + "norm.weight": (1.0 + rand(width).float()).to(torch.bfloat16),
        pfx + "output_attn_res_norm.weight": (1.0 + rand(width).float()).to(torch.bfloat16),
        pfx + "output_attn_res_proj.weight": rand(1, width),
        "language_model.lm_head.weight": rand(128, width),
    }
    for l in range(n_layers):
        p = f"{pfx}layers.{l}."
        with torch.device("meta"):
            layer = KimiBlock(SimpleNamespace(**tc), l)
        for name, tensor in layer.named_parameters():
            if ".experts." in name:
                continue
            val = rand(*tensor.shape)
            if "norm.weight" in name:
                val = (1.0 + val.float()).to(torch.bfloat16)
            weights[p + name] = val
        if l >= 1:
            for e in range(4):
                for w in ("w1", "w2", "w3"):
                    weights[f"{p}block_sparse_moe.experts.{e}.{w}.weight"] = rand(latent, latent)
    save_file(weights, path / "model.safetensors")
    (path / "tokenizer.json").write_text("{}\n")
    (path / "LICENSE").write_text("Apache-2.0\n")
    return path


@pytest.mark.parametrize("sparse", [False, True], ids=["kimi_k3", "kimi_k31_dsa"])
def test_kimi_k3_e2e_sidecar_parity_and_crash_resume(tmp_path: Path, sparse: bool):
    n_layers, block = 6, 2
    model = _make_kimi_checkpoint(tmp_path / "model", sparse=sparse, n_layers=n_layers, block=block)
    calib = _make_calib(tmp_path / "calib", base_rows=4, pool_rows=4, seq_len=128, seed=401)
    role_args = tuple(
        x for r in ("attn", "indexer", "linear_attn", "mlp", "experts", "shared")
        for x in ("--role-code", f"{r}=plain8")
    )
    common = (
        "--coverage", "auto", "--moe-cover-cap", "2.0", "--moe-cover-n", "64",
        "--capture-spill", *role_args,
    )

    wide_out, wide_work = tmp_path / "wide_out", tmp_path / "wide_work"
    _run_driver(model, calib, wide_out, wide_work, extra=common + ("--keep-work",))
    assert "carry_storage" not in json.loads((wide_work / "state.json").read_text())

    sc_out, sc_work = tmp_path / "sc_out", tmp_path / "sc_work"
    _run_driver(model, calib, sc_out, sc_work, extra=common + ("--defer-work-cleanup",))
    assert json.loads((sc_work / "state.json").read_text())["carry_storage"] == SIDECAR_VERSION
    assert not sidecar_root(sc_work).exists() or not list(sidecar_root(sc_work).rglob("*.bin"))
    _assert_packages_bit_exact(wide_out, sc_out, f"kimi sparse={sparse} fresh")
    _assert_head_hessian_bit_exact(wide_work, sc_work, f"kimi sparse={sparse} fresh")

    if not sparse:
        # Crash-resume at mid-trunk (next=4), planted-fault check, AND exact trunk-to-HEAD boundary (next=6)!
        cr_out, cr_work = tmp_path / "cr_out", tmp_path / "cr_work"
        _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",),
                    rc=77, stop_after_next=4)
        p0 = sidecar_path(cr_work, "base", "block_000")
        assert p0.is_file() and sidecar_path(cr_work, "base", "block_001").is_file()

        # Planted-fault: corrupt 1 byte in live block_000.bin -> resume MUST fail closed!
        saved_bytes = p0.read_bytes()
        bad = bytearray(saved_bytes)
        bad[7] ^= 0x3C
        p0.write_bytes(bytes(bad))
        rc_bad, out_bad = _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",), rc=None)
        assert rc_bad != 0 and "failed integrity check" in out_bad
        p0.write_bytes(saved_bytes)

        # Resume to exact trunk-to-HEAD boundary (next=6): all 3 base blocks live for HEAD!
        _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",),
                    rc=77, stop_after_next=n_layers)
        for b in range(n_layers // block):
            assert sidecar_path(cr_work, "base", f"block_{b:03d}").is_file()

        # Resume through HEAD + assembly -> 0-bit identical, all sidecars reclaimed!
        _, log = _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",))
        assert f"resuming at layer {n_layers}" in log
        assert not sidecar_root(cr_work).exists() or not list(sidecar_root(cr_work).rglob("*.bin"))
        _assert_packages_bit_exact(wide_out, cr_out, "kimi_k3 crash-resume")
        _assert_head_hessian_bit_exact(wide_work, cr_work, "kimi_k3 crash-resume")


# ----------------------------------------------------------------------------------------------------------------------
# 5. Family 3 & 4: inkling2_small & inkling2_loop E2E parity + early dead-block reclamation + HEAD resume
# ----------------------------------------------------------------------------------------------------------------------
def _make_inkling2_checkpoint(path: Path, *, looped: bool, n_layers: int, block: int = 2,
                              ls: int = 2, le: int = 6, passes: int = 3) -> Path:
    if looped:
        mod = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
        cfg_cls = pytest.importorskip("transformers.models.inkling2_loop.configuration_inkling2_loop").Inkling2LoopTextConfig
    else:
        mod = pytest.importorskip("transformers.models.inkling2.modeling_inkling2")
        cfg_cls = pytest.importorskip("transformers.models.inkling2.configuration_inkling2").Inkling2TextConfig

    path.mkdir(parents=True, exist_ok=True)
    D, V, E, I = 64, 128, 4, 32
    layer_types = ["hybrid_sliding" if i % 2 == 0 else "hybrid" for i in range(n_layers)]
    tc_dict = dict(
        model_type="inkling2_loop_text" if looped else "inkling2_text",
        vocab_size=V, unpadded_vocab_size=V, hidden_size=D, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=16, d_rel=8, rel_extent=16, log_scaling_n_floor=64,
        layer_types=layer_types, conv_kernel_size=4, moe_intermediate_size=I,
        n_routed_experts=E, num_experts_per_tok=2, n_layers_per_attn_res_block=block,
        eos_token_id=1, use_cache=False,
    )
    if looped:
        tc_dict.update(loop_layer_index_start=ls, loop_layer_index_end=le, loop_num_passes=passes, loop_gate_rank=16)

    cfg = dict(
        model_type="inkling2_loop" if looped else "inkling2",
        text_config=tc_dict,
        vision_config={"text_hidden_size": D},
    )
    (path / "config.json").write_text(json.dumps(cfg))
    tc_obj = cfg_cls(**tc_dict)
    rng = torch.Generator().manual_seed(507 if looped else 503)

    def rand(*shape, dt=torch.bfloat16):
        return (torch.randn(*shape, generator=rng) * 0.08).to(dt)

    pfx = "model.llm."
    weights: dict[str, torch.Tensor] = {
        pfx + "embed.weight": rand(V, D),
        pfx + "embed_norm.weight": (1.0 + rand(D).float()).to(torch.bfloat16),
        pfx + "norm.weight": (1.0 + rand(D).float()).to(torch.bfloat16),
        pfx + "unembed.weight": rand(V, D),
        pfx + "attn_res.output_query": rand(D),
    }
    if looped:
        n_loop = le - ls
        weights[pfx + "middle_cycle_cross_pass_queries"] = rand(2 * n_loop, D)
        weights[pfx + "middle_cycle_cross_pass_kv_queries"] = rand(2 * n_loop, D)

    def _ckpt_name(layer_idx: int, mod_param: str) -> str:
        if mod_param == "attention_input.query":
            return f"{pfx}attn_res.attn_queries.{layer_idx - 1}"
        if mod_param == "mlp_input.query":
            return f"{pfx}attn_res.mlp_queries.{layer_idx}"
        lp = f"{pfx}layers.{layer_idx}."
        direct = {
            "self_attn.q_proj.linear.weight": "attn.wq_du.weight",
            "self_attn.q_proj.norm.scale": "attn.q_l2_clip.scale",
            "self_attn.k_proj.linear.weight": "attn.wk_dv.weight",
            "self_attn.k_proj.sconv.conv1d.weight": "attn.k_sconv.weight",
            "self_attn.k_proj.sconv.static_weight": "attn.k_sconv.static_w",
            "self_attn.k_proj.sconv.weight_proj.weight": "attn.k_sconv.weight_proj",
            "self_attn.v_proj.linear.weight": "attn.wv_dv.weight",
            "self_attn.v_proj.sconv.conv1d.weight": "attn.v_sconv.weight",
            "self_attn.v_proj.sconv.static_weight": "attn.v_sconv.static_w",
            "self_attn.v_proj.sconv.weight_proj.weight": "attn.v_sconv.weight_proj",
            "self_attn.o_proj.gate_proj.weight": "attn.gate_attn.weight",
            "self_attn.o_proj.linear.weight": "attn.wo_ud.weight",
            "self_attn.sink_proj.weight": "attn.attn_sink_proj.weight",
            "self_attn.relative_position_bias.proj": "attn.rel_logits_proj.proj",
            "self_attn.relative_position_bias.linear.weight": "attn.wr_du.weight",
            "self_attn.relative_position_bias.norm.scale": "attn.rel_l2_clip.scale",
            "mlp.experts.gate_up_proj": "mlp.experts.w13_weight",
            "mlp.experts.down_proj": "mlp.experts.w2_weight",
            "mlp.gate.weight": "mlp.gate.weight",
            "input_layernorm.weight": "attn_norm.weight",
            "q_input_layernorm.weight": "q_input_norm.weight",
            "k_input_layernorm.weight": "k_input_norm.weight",
            "v_input_layernorm.weight": "v_input_norm.weight",
            "post_attention_layernorm.weight": "mlp_norm.weight",
            "post_attention_convolution.conv1d.weight": "attn_sconv.weight",
            "post_mlp_convolution.conv1d.weight": "mlp_sconv.weight",
        }
        if mod_param in direct:
            return lp + direct[mod_param]
        for mod_g, ck_g in (("q_message_gate", "attn"), ("k_message_gate", "k"),
                            ("v_message_gate", "v"), ("mlp_message_gate", "mlp")):
            for mod_w, ck_w in (("down_proj.weight", "down_weight"),
                                ("forget_gate_proj.weight", "forget_weight"),
                                ("message_gate_proj.weight", "gain_weight")):
                if mod_param == f"{mod_g}.{mod_w}":
                    return f"{lp}controllers.{ck_g}.{ck_w}"
        raise KeyError(f"unmapped Inkling2 param: layer {layer_idx} {mod_param}")

    for l in range(n_layers):
        is_sliding = layer_types[l] == "hybrid_sliding"
        if looped:
            is_lp = ls <= l < le
            cls_name = (
                ("Inkling2LoopSlidingLoopDecoderLayer" if is_lp else "Inkling2LoopSlidingDecoderLayer")
                if is_sliding
                else ("Inkling2LoopFullLoopDecoderLayer" if is_lp else "Inkling2LoopFullDecoderLayer")
            )
        else:
            cls_name = "Inkling2SlidingDecoderLayer" if is_sliding else "Inkling2FullDecoderLayer"
        with torch.device("meta"):
            layer = getattr(mod, cls_name)(tc_obj, l)
        for pname, param in layer.named_parameters():
            val = rand(*param.shape)
            if "layernorm.weight" in pname or pname.endswith(".scale"):
                val = (1.0 + val.float()).to(torch.bfloat16)
            weights[_ckpt_name(l, pname)] = val
        weights[f"{pfx}layers.{l}.mlp.gate.bias"] = rand(E, dt=torch.float32)

    save_file(weights, path / "model.safetensors")
    (path / "tokenizer.json").write_text("{}\n")
    (path / "LICENSE").write_text("Apache-2.0\n")
    return path


def test_inkling2_small_e2e_sidecar_parity_and_crash_resume(tmp_path: Path):
    n_layers, block = 6, 2
    model = _make_inkling2_checkpoint(tmp_path / "model", looped=False, n_layers=n_layers, block=block)
    calib = _make_calib(tmp_path / "calib", base_rows=4, pool_rows=4, seq_len=128, seed=601)
    role_args = tuple(x for r in ("attn", "experts") for x in ("--role-code", f"{r}=plain8"))
    common = (
        "--coverage", "auto", "--moe-cover-cap", "2.0", "--moe-cover-n", "64",
        "--capture-spill", *role_args,
    )

    wide_out, wide_work = tmp_path / "wide_out", tmp_path / "wide_work"
    _run_driver(model, calib, wide_out, wide_work, extra=common + ("--keep-work",))
    assert "carry_storage" not in json.loads((wide_work / "state.json").read_text())

    sc_out, sc_work = tmp_path / "sc_out", tmp_path / "sc_work"
    _run_driver(model, calib, sc_out, sc_work, extra=common + ("--defer-work-cleanup",))
    assert json.loads((sc_work / "state.json").read_text())["carry_storage"] == SIDECAR_VERSION
    assert not sidecar_root(sc_work).exists() or not list(sidecar_root(sc_work).rglob("*.bin"))
    _assert_packages_bit_exact(wide_out, sc_out, "inkling2_small fresh")
    _assert_head_hessian_bit_exact(wide_work, sc_work, "inkling2_small fresh")

    # Crash-resume at trunk-to-HEAD boundary (next=6): base hist_000/002/004 live for HEAD!
    cr_out, cr_work = tmp_path / "cr_out", tmp_path / "cr_work"
    _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",),
                rc=77, stop_after_next=n_layers)
    for j in (0, 2, 4):
        assert sidecar_path(cr_work, "base", f"hist_{j:03d}").is_file()

    _, log = _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",))
    assert f"resuming at layer {n_layers}" in log
    assert not sidecar_root(cr_work).exists() or not list(sidecar_root(cr_work).rglob("*.bin"))
    _assert_packages_bit_exact(wide_out, cr_out, "inkling2_small crash-resume")
    _assert_head_hessian_bit_exact(wide_work, cr_work, "inkling2_small crash-resume")


def test_inkling2_loop_e2e_sidecar_parity_and_crash_resume(tmp_path: Path):
    # L=8, block=2, ls=2, le=6, passes=3 -> 16 trunk steps; pass-0 snapshots die cleanly at step 10!
    model = _make_inkling2_checkpoint(tmp_path / "model", looped=True, n_layers=8, block=2, ls=2, le=6, passes=3)
    calib = _make_calib(tmp_path / "calib", base_rows=4, pool_rows=4, seq_len=128, seed=701)
    role_args = tuple(x for r in ("attn", "experts") for x in ("--role-code", f"{r}=plain8"))
    common = (
        "--coverage", "auto", "--moe-cover-cap", "2.0", "--moe-cover-n", "64",
        *role_args,
    )

    wide_out, wide_work = tmp_path / "wide_out", tmp_path / "wide_work"
    _run_driver(model, calib, wide_out, wide_work, extra=common + ("--keep-work",))
    assert "carry_storage" not in json.loads((wide_work / "state.json").read_text())

    sc_out, sc_work = tmp_path / "sc_out", tmp_path / "sc_work"
    _run_driver(model, calib, sc_out, sc_work, extra=common + ("--defer-work-cleanup",))
    assert json.loads((sc_work / "state.json").read_text())["carry_storage"] == SIDECAR_VERSION
    assert not sidecar_root(sc_work).exists() or not list(sidecar_root(sc_work).rglob("*.bin"))
    _assert_packages_bit_exact(wide_out, sc_out, "inkling2_loop fresh")
    _assert_head_hessian_bit_exact(wide_work, sc_work, "inkling2_loop fresh")

    # Crash-resume mid-pass-2 (next=12): pass-0 hist_004/hist_006 MUST already be unlinked on disk!
    cr_out, cr_work = tmp_path / "cr_out", tmp_path / "cr_work"
    stop_mid = 12
    _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",),
                rc=77, stop_after_next=stop_mid)
    for sname in ("base", "pool"):
        assert not sidecar_path(cr_work, sname, "hist_004").exists()
        assert not sidecar_path(cr_work, sname, "hist_006").exists()
        assert sidecar_path(cr_work, sname, "hist_000").is_file()
        assert sidecar_path(cr_work, sname, "hist_002").is_file()
        assert sidecar_path(cr_work, sname, "hist_008").is_file()
        assert sidecar_path(cr_work, sname, "hist_010").is_file()

    _, log = _run_driver(model, calib, cr_out, cr_work, extra=common + ("--defer-work-cleanup",))
    assert f"resuming at layer {stop_mid}" in log
    _assert_packages_bit_exact(wide_out, cr_out, "inkling2_loop crash-resume")
    _assert_head_hessian_bit_exact(wide_work, cr_work, "inkling2_loop crash-resume")


# ----------------------------------------------------------------------------------------------------------------------
# 6. Sharded capture (--capture-shards > 1) + sidecar-v1 mid-layer crash-resume & driver.Stream hook tests
# ----------------------------------------------------------------------------------------------------------------------
def test_sidecar_sharded_prepare_verify_merge_and_stream_hook(tmp_path: Path):
    """prepare_sharded_step preserves intact resume slices, verify_sharded_partial & merge_sharded_receipts work,
    and open_carry_streams honors an injected stream_cls (driver.Stream test hook compatibility)."""

    class _MockShardedArch:
        dtype = torch.bfloat16
        W = 16

        def sidecar_plan(self, seq_len: int) -> list[SidecarSlot]:
            return [
                SidecarSlot(name="block_0", width=8, produced_at=0, read_at=(1,), last_read_at=1, kind="block", index=0),
            ]

        def sidecar_stream_width(self, seq_len: int) -> int:
            return 8

    # 1. Verify open_carry_streams honors custom stream_cls (e.g. driver.Stream monkeypatch)
    seen_streams: list[str] = []

    def _forbid_stream(*args, **kwargs):
        seen_streams.append(str(args[1]))
        raise RuntimeError("injected stream_cls fired")

    ids_small = torch.zeros((2, 8), dtype=torch.int64)
    with pytest.raises(RuntimeError, match="injected stream_cls fired"):
        open_carry_streams(
            roots=tmp_path / "streams", tdir=tmp_path, arch=_MockShardedArch(), state={}, sig="sig",
            base=ids_small, base_vm=None, long_ids=None, long_vm=None,
            pool=torch.empty((0, 8), dtype=torch.int64), pool_vm=None,
            up_on=False, is_worker=False, sidecar_mode=False, stream_cls=_forbid_stream,
        )
    assert seen_streams == ["base"]

    # 2. Verify prepare_sharded_step non-truncation, verify_sharded_partial, and merge_sharded_receipts
    N, S, D = 4, 16, 8
    ids = torch.zeros((N, S), dtype=torch.int64)
    st_base = Stream(tmp_path / "streams", "base", ids, D, torch.bfloat16)
    st_long = Stream(tmp_path / "streams", "long", ids[:2], D, torch.bfloat16)
    store = SidecarStore(tmp_path, _MockShardedArch(), {"base": st_base, "long": st_long}, torch.bfloat16)

    g = torch.Generator().manual_seed(99)
    b0 = torch.randn((N, S, D), generator=g, dtype=torch.bfloat16)
    b0_long = torch.randn((2, S, D), generator=g, dtype=torch.bfloat16)

    store.prepare_sharded_step(0)
    p_base = sidecar_path(tmp_path, "base", "block_0")
    p_long = sidecar_path(tmp_path, "long", "block_0")
    assert p_base.is_file() and p_base.stat().st_size == store.slot_nbytes("base", store.plans["base"][0])
    assert p_long.is_file() and p_long.stat().st_size == store.slot_nbytes("long", store.plans["long"][0])

    cap_plan = {"base": [[0, 2], [2, 4]], "long": [[0, 2], [2, 2]]}

    # Slice 0 writes base [0, 2) and long [0, 2)
    with store.open_step("base", 0, bs=2, dev="cpu", rows=(0, 2)) as sio_b0:
        sio_b0.put_outputs(0, {"block_0": b0[0:2]})
    with store.open_step("long", 0, bs=2, dev="cpu", rows=(0, 2)) as sio_l0:
        sio_l0.put_outputs(0, {"block_0": b0_long[0:2]})
    part0 = {
        "slice": 0,
        "sidecar_receipts": {
            "base": dict(sio_b0.written_receipts),
            "long": dict(sio_l0.written_receipts),
        },
    }
    snap_slice0 = p_base.read_bytes()

    # Re-calling prepare_sharded_step MUST NOT truncate or zero already-written bytes!
    store.prepare_sharded_step(0)
    assert p_base.read_bytes() == snap_slice0
    assert store.verify_sharded_partial(part0, 0, cap_plan=cap_plan) is True

    # Planted-fault #1: empty slices list MUST fail verify_sharded_partial
    bad_empty = {"slice": 0, "sidecar_receipts": {"base": {"block_0": {"slices": []}}, "long": part0["sidecar_receipts"]["long"]}}
    assert store.verify_sharded_partial(bad_empty, 0, cap_plan=cap_plan) is False

    # Planted-fault #2: 1-byte flip in slice 0 MUST fail verify_sharded_partial
    corrupt = bytearray(snap_slice0)
    corrupt[5] ^= 0xAA
    p_base.write_bytes(bytes(corrupt))
    assert store.verify_sharded_partial(part0, 0, cap_plan=cap_plan) is False
    p_base.write_bytes(snap_slice0)
    assert store.verify_sharded_partial(part0, 0, cap_plan=cap_plan) is True

    # Slice 1 writes base [2, 4) and has empty long [2, 2)
    with store.open_step("base", 0, bs=2, dev="cpu", rows=(2, 4)) as sio_b1:
        sio_b1.put_outputs(2, {"block_0": b0[2:4]})
    part1 = {"slice": 1, "sidecar_receipts": {"base": dict(sio_b1.written_receipts)}}
    assert store.verify_sharded_partial(part1, 0, cap_plan=cap_plan) is True

    # Merge both slices -> full contiguous [0, 4) receipt passing verify_live_sidecars
    merged = store.merge_sharded_receipts(0, cap_plan, [part1, part0])
    state: dict = {"next": 1, "parity": 1}
    store.record_committed_sidecars(state, merged)
    assert [sl[:2] for sl in state["sidecar_receipts"]["base"]["block_0"]["slices"]] == [[0, 2], [2, 4]]
    assert [sl[:2] for sl in state["sidecar_receipts"]["long"]["block_0"]["slices"]] == [[0, 2]]
    store.verify_live_sidecars(state, 1, ["base", "long"])

    # Read back merged sidecar file and assert 0-bit equality with original tensor
    got = []
    with store.open_step("base", 1, bs=2, dev="cpu") as sio_r:
        for _ in range(0, N, 2):
            got.append(sio_r.next_inputs(S)["block_0"])
    assert torch.equal(torch.cat(got, dim=0), b0)


def test_kimi_k3_sharded_sidecar_mid_layer_crash_resume(tmp_path: Path):
    """Real E2E --capture-shards 2 + sidecar-v1 mid-layer crash-resume covering prepare_sharded_step,
    verify_sharded_partial (intact reuse + planted-fault reset), and merge_sharded_receipts."""
    n_layers, block = 6, 2
    model = _make_kimi_checkpoint(tmp_path / "model", sparse=False, n_layers=n_layers, block=block)
    calib = _make_calib(tmp_path / "calib", base_rows=4, pool_rows=4, seq_len=128, seed=809)
    role_args = tuple(
        x for r in ("attn", "indexer", "linear_attn", "mlp", "experts", "shared")
        for x in ("--role-code", f"{r}=plain8")
    )
    common = (
        "--coverage", "auto", "--moe-cover-cap", "2.0", "--moe-cover-n", "64",
        "--capture-spill", *role_args,
    )

    # 1. Sharded wide baseline (--capture-shards 2 --keep-work: same shard boundaries / length grouping, wide carry)
    wide_out, wide_work = tmp_path / "wide_out", tmp_path / "wide_work"
    _run_driver(model, calib, wide_out, wide_work, extra=common + ("--capture-shards", "2", "--keep-work"))

    # 2. Sharded sidecar-v1 run crashing mid-layer at L002 (produces block_001) right after slice 0 saves!
    cr_out, cr_work = tmp_path / "cr_out", tmp_path / "cr_work"
    sharded_extra = common + ("--capture-shards", "2", "--defer-work-cleanup")
    _run_driver(
        model, calib, cr_out, cr_work,
        extra=sharded_extra, rc=78, stop_capshard=("L002", 0),
    )

    st_mid = json.loads((cr_work / "state.json").read_text())
    assert st_mid["carry_storage"] == SIDECAR_VERSION
    assert st_mid["next"] == 2
    cap_l2 = cr_work / "capshard" / "L002"
    assert (cap_l2 / "s000.pt").is_file()
    assert not (cap_l2 / "s001.pt").exists()
    p0 = torch.load(cap_l2 / "s000.pt", map_location="cpu", weights_only=False)
    assert "block_001" in (p0.get("sidecar_receipts") or {}).get("base", {})
    assert "block_001" in (p0.get("sidecar_receipts") or {}).get("pool", {})
    sc_b1 = sidecar_path(cr_work, "base", "block_001")
    assert sc_b1.is_file()

    # 3. Clean mid-layer resume on untouched cr_work: slice 0 MUST be kept (not wiped by prepare_sharded_step!),
    #    slice 1 finishes, merge_sharded_receipts commits contiguous receipts, and final output is 0-bit exact!
    _, ok_log = _run_driver(model, calib, cr_out, cr_work, extra=sharded_extra)
    assert "layer 2: capture slices [0] kept from an earlier job (same plan)" in ok_log
    assert not sidecar_root(cr_work).exists() or not list(sidecar_root(cr_work).rglob("*.bin"))
    _assert_packages_bit_exact(wide_out, cr_out, "kimi_k3 sharded mid-layer crash-resume")
    _assert_head_hessian_bit_exact(wide_work, cr_work, "kimi_k3 sharded mid-layer crash-resume")

    # 4. Planted-fault control (RED) in an isolated work dir: crash mid-layer at L002 slice 0,
    #    corrupt 1 byte in slice 0 of block_001.bin -> outputs_intact / verify_sharded_partial
    #    MUST reject slice 0 (no reuse), reset L002 cleanly, and finish 0-bit identical!
    bad_out, bad_work = tmp_path / "bad_out", tmp_path / "bad_work"
    _run_driver(
        model, calib, bad_out, bad_work,
        extra=sharded_extra, rc=78, stop_capshard=("L002", 0),
    )
    bad_b1 = sidecar_path(bad_work, "base", "block_001")
    raw = bytearray(bad_b1.read_bytes())
    raw[11] ^= 0x5A
    bad_b1.write_bytes(bytes(raw))
    _, bad_log = _run_driver(model, calib, bad_out, bad_work, extra=sharded_extra)
    assert "layer 2: capture slices [0] kept from an earlier job" not in bad_log
    assert not sidecar_root(bad_work).exists() or not list(sidecar_root(bad_work).rglob("*.bin"))
    _assert_packages_bit_exact(wide_out, bad_out, "kimi_k3 sharded planted-fault reset")
    _assert_head_hessian_bit_exact(wide_work, bad_work, "kimi_k3 sharded planted-fault reset")
