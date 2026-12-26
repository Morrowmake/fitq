# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for Zero-Copy Shared Read-Only Offloaded Experts across Multi-GPU Workers.

Verifies:
  1. SharedExpertStore binary format roundtrip (BF16/FP16/FP32), page-aligned PROT_READ mmap,
     and planted corrupt-header RED controls (bad magic, version, CRC32 flip, truncation,
     signature mismatch, layer mismatch, shape/dtype mismatch, overlapping offsets).
  2. 0-bit exact ``torch.equal`` tensor, forward, and ExpertTap parity between eager full-layer
     decode and SharedExpertStore (covering native BF16, DeepSeek-V4.1 MXFP4, Ergo MXFP8/MXFP4
     PackedBlockFP, and native BF16 ``--expert-source mmap`` zero-copy bypass).
  3. Real 4-worker concurrent multi-process verification:
     - Exactly 1 decode happens per layer across all 4 concurrent workers (atomic lock+rename).
     - Peak private anonymous RSS (``RssAnon``) & proportional set size (``Pss``) across 4 live
       workers stay flat (~1x physical RAM instead of 4x private RAM).
     - 0-bit exact parity across all 4 workers.
  4. Immediate per-layer cleanup on ``L###.pt`` commit, simulated mid-write crash/resume
     recovery (orphan ``.tmp`` pruning), and ``shm_signal_guard`` SIGTERM cleanup + resume.
  5. End-to-end multi-process ``driver.main`` conversion parity (Lead ``--expert-workers`` +
     ``--capture-shards 2`` + live ``--worker`` vs single-process eager reference -> 0-bit exact
     ``model.fitq`` parity and 0 leftover shared blobs).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time
import zlib

import numpy as np
import pytest
import torch

from fitq.convert.shared_experts import (
    MAGIC,
    PAGE_ALIGN,
    PREFIX_FMT,
    PREFIX_SIZE,
    SharedExpertCorruptError,
    SharedExpertStore,
    SharedTensorSpec,
    VERSION,
    is_ro_mmap_tensor,
    resolve_shared_experts_store,
)
from tests._enc_guard import needs_trellis_encoder


def _dev() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _read_proc_mem_kib(pid: int) -> dict[str, int] | None:
    """Read Linux ``/proc/<pid>/status`` (RssAnon/VmRSS) and ``smaps_rollup`` (Pss/Private_Dirty)."""
    status_p = Path(f"/proc/{pid}/status")
    smaps_p = Path(f"/proc/{pid}/smaps_rollup")
    if not status_p.is_file() or not smaps_p.is_file():
        return None
    out: dict[str, int] = {}
    for line in status_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        for k in ("RssAnon:", "RssFile:", "RssShmem:", "VmRSS:"):
            if line.startswith(k):
                out[k[:-1]] = int(line.split()[1])
    for line in smaps_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        for k in ("Pss:", "Private_Dirty:", "Private_Clean:", "Shared_Clean:", "Shared_Dirty:"):
            if line.startswith(k):
                out[k[:-1]] = int(line.split()[1])
    return out


# -------------------------------------------------------------------------------------- 1. Format & RED controls
def test_shared_store_format_roundtrip_and_corrupt_red_controls(tmp_path: Path):
    store = SharedExpertStore(tmp_path / "shx", sig="sig_alpha", is_shm=False, is_lead=True)
    g = torch.Generator().manual_seed(7)
    t_bf = torch.randn(4, 32, 16, generator=g, dtype=torch.bfloat16)
    t_f16 = torch.randn(4, 16, 16, generator=g, dtype=torch.float16)
    t_f32 = torch.randn(4, 8, 8, generator=g, dtype=torch.float32)

    specs = [
        SharedTensorSpec("ex.gate_up_proj", tuple(t_bf.shape), torch.bfloat16),
        SharedTensorSpec("ex.down_proj", tuple(t_f16.shape), torch.float16),
        SharedTensorSpec("ex.extra_f32", tuple(t_f32.shape), torch.float32),
    ]
    calls = [0]

    def _pop(dst: dict[str, torch.Tensor]) -> None:
        calls[0] += 1
        dst["ex.gate_up_proj"].copy_(t_bf)
        dst["ex.down_proj"].copy_(t_f16)
        dst["ex.extra_f32"].copy_(t_f32)

    ro1, created1 = store.get_or_create(0, specs, _pop)
    assert created1 is True
    assert calls[0] == 1
    assert store.created_count == 1

    # Second open must NOT call populate_fn again
    ro2, created2 = store.get_or_create(0, specs, _pop)
    assert created2 is False
    assert calls[0] == 1

    for name, ref in (("ex.gate_up_proj", t_bf), ("ex.down_proj", t_f16), ("ex.extra_f32", t_f32)):
        for got in (ro1[name], ro2[name]):
            assert got.dtype == ref.dtype
            assert got.shape == ref.shape
            assert got.device.type == "cpu"
            assert got.is_contiguous()
            assert is_ro_mmap_tensor(got)
            assert getattr(got, "_fitq_shared_expert", False) is True
            assert torch.equal(got, ref)

    # Verify true OS kernel PROT_READ hardware enforcement (write into ro mmap must SIGSEGV)
    if os.name == "posix":
        ro_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"from pathlib import Path; from fitq.convert.shared_experts import SharedExpertStore; "
                    f"t = SharedExpertStore(Path({str(tmp_path / 'shx')!r}), sig='sig_alpha').open_readonly(0)['ex.extra_f32']; "
                    f"t[0, 0, 0] = 1.0"
                ),
            ],
            capture_output=True,
            timeout=15,
        )
        assert ro_probe.returncode in (-signal.SIGSEGV, -signal.SIGBUS, 128 + signal.SIGSEGV, 128 + signal.SIGBUS), (
            f"expected PROT_READ SIGSEGV/SIGBUS on write, got rc={ro_probe.returncode}"
        )

    bp = store.blob_path(0)
    raw = bytearray(bp.read_bytes())

    # RED control 1: corrupt magic
    bad_magic = tmp_path / "c1"
    bad_magic.mkdir()
    b1 = bytearray(raw)
    b1[:8] = b"BADMAGIC"
    (bad_magic / "L000.bin").write_bytes(b1)
    with pytest.raises(SharedExpertCorruptError, match="bad magic"):
        SharedExpertStore(bad_magic, sig="sig_alpha").open_readonly(0)

    # RED control 2: unsupported version
    bad_ver = tmp_path / "c2"
    bad_ver.mkdir()
    _, _, hdr_len, hdr_crc = struct.unpack(PREFIX_FMT, bytes(raw[:PREFIX_SIZE]))
    b2 = bytearray(raw)
    b2[:PREFIX_SIZE] = struct.pack(PREFIX_FMT, MAGIC, 99, hdr_len, hdr_crc)
    (bad_ver / "L000.bin").write_bytes(b2)
    with pytest.raises(SharedExpertCorruptError, match="version"):
        SharedExpertStore(bad_ver, sig="sig_alpha").open_readonly(0)

    # RED control 3: 1-bit flip inside header JSON -> CRC32 mismatch
    bad_crc = tmp_path / "c3"
    bad_crc.mkdir()
    b3 = bytearray(raw)
    b3[PREFIX_SIZE + 5] ^= 0x01
    (bad_crc / "L000.bin").write_bytes(b3)
    with pytest.raises(SharedExpertCorruptError, match="CRC32"):
        SharedExpertStore(bad_crc, sig="sig_alpha").open_readonly(0)

    # RED control 4: truncated payload
    bad_trunc = tmp_path / "c4"
    bad_trunc.mkdir()
    (bad_trunc / "L000.bin").write_bytes(bytes(raw[:-16]))
    with pytest.raises(SharedExpertCorruptError, match="file size"):
        SharedExpertStore(bad_trunc, sig="sig_alpha").open_readonly(0)

    # RED control 5: signature mismatch
    with pytest.raises(SharedExpertCorruptError, match="signature mismatch"):
        SharedExpertStore(tmp_path / "shx", sig="sig_other").open_readonly(0)

    # RED control 6: layer tag mismatch (L000 blob renamed to L001)
    bad_layer = tmp_path / "c6"
    bad_layer.mkdir()
    (bad_layer / "L001.bin").write_bytes(bytes(raw))
    with pytest.raises(SharedExpertCorruptError, match="layer mismatch"):
        SharedExpertStore(bad_layer, sig="sig_alpha").open_readonly(1)

    # RED control 7: expected shape/dtype mismatch
    with pytest.raises(SharedExpertCorruptError, match="layout"):
        store.open_readonly(0, expected_specs={
            "ex.gate_up_proj": ((4, 32, 16), torch.float16),
            "ex.down_proj": ((4, 16, 16), torch.float16),
            "ex.extra_f32": ((4, 8, 8), torch.float32),
        })

    # RED control 8: overlapping tensor offsets with recomputed valid CRC32
    bad_ovl = tmp_path / "c8"
    bad_ovl.mkdir()
    hdr_obj = json.loads(bytes(raw[PREFIX_SIZE : PREFIX_SIZE + hdr_len]).decode("utf-8"))
    hdr_obj["tensors"][1]["offset"] = hdr_obj["tensors"][0]["offset"]
    new_hdr = json.dumps(hdr_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    new_crc = zlib.crc32(new_hdr) & 0xFFFFFFFF
    b8 = bytearray(raw)
    assert PREFIX_SIZE + len(new_hdr) <= PAGE_ALIGN
    b8[:PREFIX_SIZE] = struct.pack(PREFIX_FMT, MAGIC, VERSION, len(new_hdr), new_crc)
    b8[PREFIX_SIZE : PREFIX_SIZE + len(new_hdr)] = new_hdr
    (bad_ovl / "L000.bin").write_bytes(b8)
    with pytest.raises(SharedExpertCorruptError, match="overlapping"):
        SharedExpertStore(bad_ovl, sig="sig_alpha").open_readonly(0)


# -------------------------------------------------------------------------------------- 2. 0-bit parity (BF16 + MXFP4 + FP8)
@pytest.mark.parametrize("quantized_src", [False, True])
def test_zero_bit_parity_dsv41_bf16_and_mxfp4(tmp_path: Path, quantized_src: bool):
    from fitq.convert.families import load_arch
    from fitq.convert.capture import ExpertTap
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    dev = _dev()
    mdir = _make_synthetic_dsv41_dir(tmp_path / f"dsv41_q{int(quantized_src)}", quantized_src=quantized_src, seed=23)

    # Eager full-layer reference (no shared store)
    arch_ref = load_arch(mdir, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    layer_ref = arch_ref.build_layer(0)
    ex_ref = arch_ref.experts(layer_ref)

    # Lead creates shared blob ONCE
    store_lead = SharedExpertStore(tmp_path / f"shx_q{int(quantized_src)}", sig="test_sig", is_lead=True)
    arch_lead = load_arch(mdir, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_lead.configure_shared_experts(store_lead)
    layer_lead = arch_lead.build_layer(0)
    ex_lead = arch_lead.experts(layer_lead)
    assert store_lead.created_count == 1
    assert store_lead.has_layer(0)
    assert is_ro_mmap_tensor(ex_lead.gate_up_proj)
    assert is_ro_mmap_tensor(ex_lead.down_proj)
    assert torch.equal(ex_lead.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex_lead.down_proj, ex_ref.down_proj)

    # Worker opens shared blob with ZERO safetensors expert reads and ZERO decodes
    store_w = SharedExpertStore(tmp_path / f"shx_q{int(quantized_src)}", sig="test_sig", is_lead=False)
    arch_w = load_arch(mdir, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_w.configure_shared_experts(store_w)

    orig_ck_get = arch_w.ck.get
    expert_reads: list[str] = []

    def _spy_get(name: str):
        if ".experts." in name:
            expert_reads.append(name)
        return orig_ck_get(name)

    arch_w.ck.get = _spy_get
    raw_w = arch_w.read_layer(0)
    assert "_shared_experts" in raw_w
    assert "_mxfp4_experts" not in raw_w
    assert expert_reads == [], f"Worker must skip safetensors expert reads when L000.bin exists, got {expert_reads}"

    layer_w = arch_w.build_layer(0, raw_w)
    ex_w = arch_w.experts(layer_w)
    assert store_w.created_count == 0
    assert store_w.opened_count == 1
    assert is_ro_mmap_tensor(ex_w.gate_up_proj)
    assert is_ro_mmap_tensor(ex_w.down_proj)
    assert torch.equal(ex_w.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex_w.down_proj, ex_ref.down_proj)

    # Forward + ExpertTap (contiguous zero-copy slice!) must be 0-bit exact
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(0, int(arch_ref.tc.vocab_size), (2, 16), generator=g)
    x = arch_ref.embed(ids)
    with torch.no_grad():
        y_ref = arch_ref.run_layer(layer_ref, 0, x, ids)
        y_lead = arch_lead.run_layer(layer_lead, 0, x, ids)
        y_w = arch_w.run_layer(layer_w, 0, x, ids)
    assert torch.equal(y_lead, y_ref)
    assert torch.equal(y_w, y_ref)

    E = int(ex_ref.gate_up_proj.shape[0])
    D = int(ex_ref.gate_up_proj.shape[2])
    xt = torch.randn(24, D, generator=g).to(device=dev, dtype=torch.bfloat16)
    top_idx = torch.randint(0, E, (24, 2), generator=g).to(dev)
    top_w = torch.softmax(torch.randn(24, 2, generator=g), dim=-1).to(device=dev, dtype=torch.bfloat16)
    subset = list(range(0, min(4, E)))
    tap_ref = ExpertTap(ex_ref, subset, device=dev)
    tap_w = ExpertTap(ex_w, subset, device=dev)
    tap_ref.feed(xt, top_idx, top_w, call_idx=0)
    tap_w.feed(xt, top_idx, top_w, call_idx=0)
    r_ref, r_w = tap_ref.result(), tap_w.result()
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(r_w[k], r_ref[k]), f"ExpertTap mismatch on {k}"


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4"])
def test_zero_bit_parity_ergo_blockfp_and_native_bf16_mmap_bypass(tmp_path: Path, mode: str):
    """Covers PackedBlockFP.dequant_into (MXFP8/MXFP4) in fill_module AND zero-copy safetensors mmap bypass."""
    from safetensors.torch import load_file, save_file
    from fitq.convert.families import load_arch
    from tests.test_ergo_family import _make_synthetic_ergo_dir
    from tests.test_shared_blockfp_gpu import _pack_mxfp8

    dev = _dev()
    mdir = _make_synthetic_ergo_dir(tmp_path / f"ergo_{mode}", mxfp4=(mode == "mxfp4"), n_layers=2, seed=41)
    if mode == "mxfp8":
        tensors = load_file(str(mdir / "model.safetensors"))
        up_t = tensors["layers.1.feed_forward.up_proj"].transpose(-2, -1).contiguous()
        dn_t = tensors["layers.1.feed_forward.down_proj"].transpose(-2, -1).contiguous()
        up_q, up_s = _pack_mxfp8(up_t)
        dn_q, dn_s = _pack_mxfp8(dn_t)
        tensors["layers.1.feed_forward.up_proj"] = up_q
        tensors["layers.1.feed_forward.up_proj_scale"] = up_s
        tensors["layers.1.feed_forward.down_proj"] = dn_q
        tensors["layers.1.feed_forward.down_proj_scale"] = dn_s
        save_file(tensors, str(mdir / "model.safetensors"))

    arch_ref = load_arch(mdir, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    layer_ref = arch_ref.build_layer(1)
    ex_ref = arch_ref.experts(layer_ref)

    store_lead = SharedExpertStore(tmp_path / f"shx_{mode}", sig="ergo_sig", is_lead=True)
    arch_lead = load_arch(mdir, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_lead.configure_shared_experts(store_lead)
    layer_lead = arch_lead.build_layer(1)
    ex_lead = arch_lead.experts(layer_lead)
    assert store_lead.created_count == 1
    assert is_ro_mmap_tensor(ex_lead.gate_up_proj)
    assert torch.equal(ex_lead.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex_lead.down_proj, ex_ref.down_proj)

    # Worker opens shared blob directly
    store_w = SharedExpertStore(tmp_path / f"shx_{mode}", sig="ergo_sig", is_lead=False)
    arch_w = load_arch(mdir, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_w.configure_shared_experts(store_w)
    layer_w = arch_w.build_layer(1)
    ex_w = arch_w.experts(layer_w)
    assert store_w.created_count == 0
    assert store_w.opened_count == 1
    assert torch.equal(ex_w.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex_w.down_proj, ex_ref.down_proj)

    # Native BF16 + --expert-source mmap (already file-backed RO mmap): MUST NOT duplicate into L001.bin!
    if mode == "mxfp8":
        mdir_bf = _make_synthetic_ergo_dir(tmp_path / "ergo_bf16_mmap", mxfp4=False, n_layers=2, seed=43)
        store_mm = SharedExpertStore(tmp_path / "shx_bf16_mmap", sig="ergo_bf_sig", is_lead=True)
        arch_mm = load_arch(
            mdir_bf, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2, expert_source="mmap"
        )
        arch_mm.configure_shared_experts(store_mm)
        layer_mm = arch_mm.build_layer(1)
        ex_mm = arch_mm.experts(layer_mm)
        assert store_mm.created_count == 0
        assert not store_mm.has_layer(1)
        assert is_ro_mmap_tensor(ex_mm.gate_up_proj)
        assert is_ro_mmap_tensor(ex_mm.down_proj)
        arch_cp = load_arch(
            mdir_bf, device=dev, dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2, expert_source="copy"
        )
        layer_cp = arch_cp.build_layer(1)
        assert torch.equal(ex_mm.gate_up_proj, arch_cp.experts(layer_cp).gate_up_proj)
        assert torch.equal(ex_mm.down_proj, arch_cp.experts(layer_cp).down_proj)


# -------------------------------------------------------------------------------------- 3. Real 4-worker RSS & single-decode proof
def _mp_worker_entry(
    worker_id: int,
    mode: str,
    store_dir: str,
    sig: str,
    decode_log_dir: str,
    shape_gu: tuple[int, int, int],
    shape_dn: tuple[int, int, int],
    seed: int,
    barrier_start,
    barrier_loaded,
    barrier_done,
    out_q,
):
    """Real spawned worker process racing to open/decode a ~48 MiB BF16 expert layer."""
    import gc
    import hashlib
    import torch
    from fitq.convert.shared_experts import SharedExpertStore, SharedTensorSpec

    gc.collect()
    mem_before = _read_proc_mem_kib(os.getpid())
    barrier_start.wait()

    def _fill_chunked(gu_dst: torch.Tensor, dn_dst: torch.Tensor) -> None:
        # Deterministic chunk-by-chunk synthetic decode (4 experts at a time, matching MXFP4 streaming)
        E = int(shape_gu[0])
        for e0 in range(0, E, 4):
            e1 = min(E, e0 + 4)
            g = torch.Generator().manual_seed(seed * 1000 + e0)
            gu_dst[e0:e1].copy_(torch.randn((e1 - e0, *shape_gu[1:]), generator=g, dtype=torch.bfloat16))
            dn_dst[e0:e1].copy_(torch.randn((e1 - e0, *shape_dn[1:]), generator=g, dtype=torch.bfloat16))

    created = False
    if mode == "shared":
        store = SharedExpertStore(Path(store_dir), sig=sig, is_lead=(worker_id == 0))
        specs = [
            SharedTensorSpec("ffn.experts.gate_up_proj", shape_gu, torch.bfloat16),
            SharedTensorSpec("ffn.experts.down_proj", shape_dn, torch.bfloat16),
        ]

        def _populate(dst: dict[str, torch.Tensor]) -> None:
            # Record every actual decode execution as a unique marker file
            (Path(decode_log_dir) / f"decode_{os.getpid()}_{worker_id}.txt").write_text("1", encoding="utf-8")
            _fill_chunked(dst["ffn.experts.gate_up_proj"], dst["ffn.experts.down_proj"])

        got, created = store.get_or_create(0, specs, _populate)
        gu, dn = got["ffn.experts.gate_up_proj"], got["ffn.experts.down_proj"]
    else:
        (Path(decode_log_dir) / f"decode_{os.getpid()}_{worker_id}.txt").write_text("1", encoding="utf-8")
        gu = torch.empty(shape_gu, dtype=torch.bfloat16)
        dn = torch.empty(shape_dn, dtype=torch.bfloat16)
        _fill_chunked(gu, dn)
        created = True

    # Fault in EVERY page of both tensors zero-copy via memoryview (no .tobytes() heap copy)
    h = hashlib.sha256()
    h.update(memoryview(gu.view(torch.uint16).numpy()))
    h.update(memoryview(dn.view(torch.uint16).numpy()))
    digest = h.hexdigest()

    gc.collect()
    mem_after = _read_proc_mem_kib(os.getpid())
    out_q.put({
        "worker_id": worker_id,
        "pid": os.getpid(),
        "created": created,
        "digest": digest,
        "mem_before": mem_before,
        "mem_after": mem_after,
    })
    barrier_loaded.wait()
    # Stay alive while parent inspects /proc/<pid>/smaps_rollup across all 4 concurrent workers
    barrier_done.wait()


def _run_4_workers(tmp_path: Path, mode: str, *, shape_gu=(48, 512, 512), shape_dn=(48, 512, 256), seed: int = 77):
    ctx = mp.get_context("spawn")
    n_workers = 4
    store_dir = tmp_path / f"store_{mode}"
    decode_log_dir = tmp_path / f"decodes_{mode}"
    store_dir.mkdir(parents=True, exist_ok=True)
    decode_log_dir.mkdir(parents=True, exist_ok=True)
    b_start = ctx.Barrier(n_workers)
    b_loaded = ctx.Barrier(n_workers + 1)
    b_done = ctx.Barrier(n_workers + 1)
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_worker_entry,
            args=(wid, mode, str(store_dir), "mp_sig", str(decode_log_dir), shape_gu, shape_dn, seed, b_start, b_loaded, b_done, q),
        )
        for wid in range(n_workers)
    ]
    for p in procs:
        p.start()
    try:
        b_loaded.wait(timeout=60)
        results = [q.get(timeout=30) for _ in range(n_workers)]
        live_mems = {r["pid"]: _read_proc_mem_kib(r["pid"]) for r in results}
    finally:
        try:
            b_done.wait(timeout=15)
        except Exception:
            pass
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
    assert all(p.exitcode == 0 for p in procs), f"worker failed: {[p.exitcode for p in procs]}"
    decode_files = list(decode_log_dir.glob("decode_*.txt"))
    return results, live_mems, len(decode_files)


def test_multiprocess_4_workers_flat_rss_and_single_decode(tmp_path: Path):
    """4 concurrent spawned worker processes: exactly 1 decode, 0-bit exact parity, and ~1x RAM vs 4x private."""
    # Layer size: 64 * (512*512 + 512*512) * 2 bytes = 64 MiB BF16 per layer (4x = 256 MiB)
    shape_gu = (64, 512, 512)
    shape_dn = (64, 512, 512)
    layer_kib = (64 * (512 * 512 + 512 * 512) * 2) // 1024  # 65,536 KiB

    res_priv, live_priv, n_dec_priv = _run_4_workers(tmp_path, "private", shape_gu=shape_gu, shape_dn=shape_dn, seed=77)
    res_shx, live_shx, n_dec_shx = _run_4_workers(tmp_path, "shared", shape_gu=shape_gu, shape_dn=shape_dn, seed=77)

    # 1. Decode count: 4 in private control, EXACTLY 1 in shared mode!
    assert n_dec_priv == 4
    assert n_dec_shx == 1
    assert sum(1 for r in res_shx if r["created"]) == 1

    # 2. 0-bit exact parity across all 4 shared workers and all 4 private workers
    digests_priv = {r["digest"] for r in res_priv}
    digests_shx = {r["digest"] for r in res_shx}
    assert len(digests_priv) == 1 and digests_shx == digests_priv

    # 3. Linux /proc/<pid> RSS proof: shared RssAnon stays flat (~0) & sum(Pss) stays ~1x instead of 4x!
    if all(live_shx[r["pid"]] is not None and r["mem_before"] is not None for r in res_shx):
        delta_anon_priv = sum(max(0, live_priv[r["pid"]]["RssAnon"] - r["mem_before"]["RssAnon"]) for r in res_priv)
        delta_anon_shx = sum(max(0, live_shx[r["pid"]]["RssAnon"] - r["mem_before"]["RssAnon"]) for r in res_shx)
        delta_pss_priv = sum(max(0, live_priv[r["pid"]]["Pss"] - r["mem_before"]["Pss"]) for r in res_priv)
        delta_pss_shx = sum(max(0, live_shx[r["pid"]]["Pss"] - r["mem_before"]["Pss"]) for r in res_shx)
        # Private control MUST allocate ~4x layer_kib in anonymous RAM
        assert delta_anon_priv >= 3.0 * layer_kib, f"expected >=3x private anon RSS, got {delta_anon_priv}/{layer_kib} KiB"
        # Shared workers MUST have near-zero anonymous RSS growth (creator may have brief heap overhead < 0.75x)
        assert delta_anon_shx < 1.0 * layer_kib, (
            f"shared 4-worker RssAnon grew too much: {delta_anon_shx} KiB vs layer {layer_kib} KiB (priv={delta_anon_priv} KiB)"
        )
        # Total physical PSS across all 4 concurrent shared workers MUST stay ~1x (well below 2.0x vs ~4x private)
        assert delta_pss_shx < 2.0 * layer_kib, (
            f"shared 4-worker total PSS {delta_pss_shx} KiB >= 2x layer {layer_kib} KiB (priv={delta_pss_priv} KiB)"
        )
        assert delta_pss_shx * 2.0 < delta_pss_priv, (
            f"expected >2x PSS reduction: shared={delta_pss_shx} KiB vs private={delta_pss_priv} KiB"
        )


# -------------------------------------------------------------------------------------- 4. Cleanup, crash/resume, SIGTERM guard
def test_cleanup_on_commit_crash_resume_and_shm_signal_guard(tmp_path: Path):
    from fitq.convert.moe_pipe import write_and_cleanup_layer_commit
    from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json

    work = tmp_path / "work"
    capd = tmp_path / "capd"
    (work / "layers").mkdir(parents=True)
    capd.mkdir(parents=True)

    # (a) Immediate per-layer unlink on L000.pt commit (leaving L001.bin intact)
    store = SharedExpertStore(work / "shared_experts", sig="c_sig", is_lead=True)
    ref_t = torch.randn(2, 16, 16, dtype=torch.bfloat16)
    specs = [SharedTensorSpec("ex.gate_up_proj", (2, 16, 16), torch.bfloat16)]
    store.get_or_create(0, specs, lambda dst: dst["ex.gate_up_proj"].copy_(ref_t))
    store.get_or_create(1, specs, lambda dst: dst["ex.gate_up_proj"].copy_(ref_t))
    assert store.has_layer(0) and store.has_layer(1)

    write_and_cleanup_layer_commit(
        name="L000",
        work=work,
        capd=capd,
        records=[],
        stats={},
        orig=None,
        orig_experts=None,
        use_prepacked=False,
        file_names_hdr=None,
        save_prepacked_fn=None,
        atomic_torch_save_fn=atomic_torch_save,
        atomic_write_json_fn=atomic_write_json,
        enc_total_fn=lambda _n: {},
        drop_spill_fn=lambda _c, _n: None,
        round_from=None,
        save_orig=False,
        fingerprint=False,
        arch_dtype=torch.bfloat16,
        shared_expert_store=store,
    )
    assert (work / "layers" / "L000.pt").is_file()
    assert not store.has_layer(0), "L000.bin must be unlinked immediately on L000.pt commit"
    assert store.has_layer(1), "L001.bin must remain intact until L001.pt commits"

    # (b) Simulated mid-write crash leaves NO partial L002.bin; stale dead-PID tmp is pruned; resume succeeds
    def _failing_populate(dst: dict[str, torch.Tensor]) -> None:
        dst["ex.gate_up_proj"].zero_()
        raise RuntimeError("simulated mid-write crash")

    with pytest.raises(RuntimeError, match="simulated mid-write crash"):
        store.get_or_create(2, specs, _failing_populate)
    assert not store.has_layer(2)
    assert list(store.root.glob("L002.bin.*.tmp")) == []

    # Plant an orphaned dead-PID tmp file (simulating SIGKILL) and verify prune_stale_tmps cleans it
    orphan_tmp = store.root / "L002.bin.99999999.1.tmp"
    orphan_tmp.write_bytes(b"partial garbage")
    assert store.prune_stale_tmps() == 1
    assert not orphan_tmp.exists()

    ro2, created2 = store.get_or_create(2, specs, lambda dst: dst["ex.gate_up_proj"].copy_(ref_t))
    assert created2 is True and torch.equal(ro2["ex.gate_up_proj"], ref_t)
    store.cleanup()
    assert not store.has_layer(1) and not store.has_layer(2)

    # (c) Simulated SIGTERM with /dev/shm-style fitq-ex-* + shm_signal_guard -> immediate unlink + clean resume
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    tdir = tmp_path / "tdir_sigterm"
    tdir.mkdir()
    ready_file = tmp_path / "ready.json"

    helper_code = f"""
import json, os, time
from pathlib import Path
from fitq.convert.shared_experts import resolve_shared_experts_store, SharedTensorSpec
from fitq.convert.runtime.ux import register_shm_cleanup_path, shm_signal_guard
import torch

store, shm_dir = resolve_shared_experts_store(
    tdir=Path({str(tdir)!r}),
    work=Path({str(tdir)!r}),
    sig="sigterm_sig",
    est_layer_bytes=1 << 20,
    is_worker=False,
    shm_root=Path({str(fake_shm)!r}),
    shm_free_override=64 << 30,
    avail_ram_override=64 << 30,
    log=lambda _m: None,
)
assert shm_dir is not None and shm_dir.is_dir()
register_shm_cleanup_path(shm_dir, cleanup_cb=store.cleanup)
with shm_signal_guard(()):
    specs = [SharedTensorSpec("ex.gate_up_proj", (2, 8, 8), torch.bfloat16)]
    store.get_or_create(0, specs, lambda dst: dst["ex.gate_up_proj"].fill_(1.0))
    Path({str(ready_file)!r}).write_text(json.dumps({{"shm_dir": str(shm_dir)}}), encoding="utf-8")
    time.sleep(30)
"""
    proc = subprocess.Popen([sys.executable, "-c", helper_code])
    try:
        t0 = time.time()
        while not ready_file.is_file() and time.time() - t0 < 20:
            time.sleep(0.05)
        assert ready_file.is_file(), "child did not create shared shm dir in time"
        shm_dir_p = Path(json.loads(ready_file.read_text(encoding="utf-8"))["shm_dir"])
        assert shm_dir_p.is_dir() and (shm_dir_p / "L000.bin").is_file()

        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
        assert not shm_dir_p.exists(), f"shm_signal_guard failed to unlink {shm_dir_p} on SIGTERM"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Resume after crash: Lead cleanly re-resolves a fresh fitq-ex-* dir even if old shm vanished
    store_res, shm_res = resolve_shared_experts_store(
        tdir=tdir,
        work=tdir,
        sig="sigterm_sig",
        est_layer_bytes=1 << 20,
        is_worker=False,
        shm_root=fake_shm,
        shm_free_override=64 << 30,
        avail_ram_override=64 << 30,
        log=lambda _m: None,
    )
    assert store_res is not None and shm_res is not None and shm_res.is_dir()
    ro_res, c_res = store_res.get_or_create(0, specs, lambda dst: dst["ex.gate_up_proj"].copy_(ref_t))
    assert c_res is True and torch.equal(ro_res["ex.gate_up_proj"], ref_t)
    store_res.cleanup()
    assert not shm_res.exists()


# -------------------------------------------------------------------------------------- 5. End-to-end driver lead+worker parity
@needs_trellis_encoder
@pytest.mark.parametrize("quantized_src", [False, True])
def test_end_to_end_multigpu_driver_lead_and_worker_parity(tmp_path: Path, quantized_src: bool):
    """Real Lead (--expert-workers --capture-shards 2) + real --worker subprocess vs 1-process ref: 0-bit exact."""
    import hashlib
    from safetensors.torch import load_file, save_file
    from fitq.format.reader import HxFile
    from tests.test_expert_offload import _make_synthetic_dsv41_128

    dev = _dev()
    mdir = _make_synthetic_dsv41_128(tmp_path / f"m_e2e_q{int(quantized_src)}", E=8, K=2, n_layers=2, seed=61)
    if quantized_src:
        from tests.test_deepseek_v41_family import _pack_mxfp4_i8

        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        }
        (mdir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        tensors = load_file(str(mdir / "model.safetensors"))
        for l in range(2):
            for e in range(8):
                for wn in ("w1", "w2", "w3"):
                    k = f"layers.{l}.ffn.experts.{e}.{wn}.weight"
                    q, s = _pack_mxfp4_i8(tensors[k].float())
                    tensors[k] = q
                    tensors[f"layers.{l}.ffn.experts.{e}.{wn}.scale"] = s
        save_file(tensors, str(mdir / "model.safetensors"))

    text_dir = tmp_path / f"calib_q{int(quantized_src)}"
    text_dir.mkdir()
    ids = torch.randint(0, 128, (4, 16), dtype=torch.int64, generator=torch.Generator().manual_seed(5))
    torch.save(ids, text_dir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (text_dir / "manifest.json").write_text(
        json.dumps({
            "format": "fitq-calib-ingest/1",
            "text_id": f"shx_{sha[:12]}",
            "rows": 4,
            "base_rows": 4,
            "seq_len": 16,
            "files": {"tokens.pt": {"rows": 4, "seq_len": 16, "ids_sha256": sha}},
        }),
        encoding="utf-8",
    )

    common_args = [
        "--model", str(mdir),
        "--text", str(text_dir),
        "--bits", "4",
        "--effort", "1x",
        "--kernel", "generic",
        "--rounding", "onesided",
        "--coverage", "none",
        "--protect", "off",
        "--calib-n", "4",
        "--calib-bs", "2",
        "--tap-chunk", "4",
        "--offload-experts", "always",
        "--offload-expert-chunk", "4",
        "--device", dev,
        "--seed", "0",
    ]
    env_base = dict(os.environ)
    env_base["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # (a) Reference run: single-process eager (FITQ_SHARED_EXPERTS=0)
    out_ref = tmp_path / f"out_ref_q{int(quantized_src)}"
    work_ref = tmp_path / f"work_ref_q{int(quantized_src)}"
    env_ref = dict(env_base, FITQ_SHARED_EXPERTS="0")
    r_ref = subprocess.run(
        [sys.executable, "-m", "fitq.convert.driver", *common_args, "--out", str(out_ref), "--work", str(work_ref)],
        env=env_ref,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r_ref.returncode == 0, f"ref failed:\nSTDOUT:\n{r_ref.stdout}\nSTDERR:\n{r_ref.stderr}"

    # (b) Multi-process shared run: Lead (--expert-workers --capture-shards 2) + Worker (--worker)
    out_shx = tmp_path / f"out_shx_q{int(quantized_src)}"
    work_shx = tmp_path / f"work_shx_q{int(quantized_src)}"
    env_shx = dict(env_base, FITQ_SHARED_EXPERTS="disk", FITQ_MOE_PIPE="0")
    lead_cmd = [
        sys.executable, "-m", "fitq.convert.driver",
        *common_args,
        "--out", str(out_shx),
        "--work", str(work_shx),
        "--expert-workers",
        "--capture-shards", "2",
        "--lead-claim-idle-min", "0.05",
        "--lead-claim-grace-min", "0.05",
    ]
    worker_cmd = [
        sys.executable, "-m", "fitq.convert.driver",
        *common_args,
        "--out", str(out_shx),
        "--work", str(work_shx),
        "--worker",
        "--capture-shards", "2",
    ]
    p_lead = subprocess.Popen(lead_cmd, env=env_shx, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p_worker = None
    try:
        # Wait for lead to initialize state.json + shared_experts/placement.json
        t0 = time.time()
        while not (work_shx / "state.json").is_file() and p_lead.poll() is None and time.time() - t0 < 60:
            time.sleep(0.05)
        assert (work_shx / "shared_experts" / "placement.json").is_file(), "Lead did not publish shared_experts/placement.json"
        p_worker = subprocess.Popen(worker_cmd, env=env_shx, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out_l, err_l = p_lead.communicate(timeout=300)
        out_w, err_w = p_worker.communicate(timeout=120)
    finally:
        for p in (p_lead, p_worker):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=5)
    assert p_lead.returncode == 0, f"lead failed:\nSTDOUT:\n{out_l}\nSTDERR:\n{err_l}"
    assert p_worker.returncode == 0, f"worker failed:\nSTDOUT:\n{out_w}\nSTDERR:\n{err_w}"

    # Verify zero leftover shared expert blobs
    shx_dir = work_shx / "shared_experts"
    if shx_dir.is_dir():
        assert list(shx_dir.glob("*.bin")) == [], f"leftover shared expert blobs: {list(shx_dir.glob('*.bin'))}"

    # Verify 0-bit exact FITQ 2.0 payload parity
    f_ref = HxFile(out_ref)
    f_shx = HxFile(out_shx)
    try:
        assert f_shx.meta["weights_sha256"] == f_ref.meta["weights_sha256"], (
            f"model.fitq weights_sha256 mismatch: ref={f_ref.meta['weights_sha256']} shx={f_shx.meta['weights_sha256']}"
        )
        names_ref = sorted(f_ref.tensors.keys())
        names_shx = sorted(f_shx.tensors.keys())
        assert len(names_ref) > 0 and names_shx == names_ref
        assert f_shx.meta["tensor_sha256"] == f_ref.meta["tensor_sha256"]
    finally:
        f_ref.close()
        f_shx.close()


def test_shared_expert_store_max_blobs_eviction_and_cleanup(tmp_path: Path):
    """SharedExpertStore(max_blobs=2) bounds live blobs without breaking existing RO mmaps, and cleanup removes all."""
    from fitq.convert.shared_experts import (
        SharedExpertStore,
        SharedTensorSpec,
        cleanup_shared_experts_at,
        resolve_shared_experts_store,
    )

    store, _ = resolve_shared_experts_store(
        work=tmp_path,
        tdir=tmp_path,
        sig="evict_sig",
        est_layer_bytes=4096,
        is_worker=False,
        shm_root=tmp_path / "fake_shm",
        max_blobs=2,
    )
    assert store is not None
    specs = [SharedTensorSpec("w", (8, 8), torch.float32)]

    w0 = torch.full((8, 8), 1.0, dtype=torch.float32)
    w1 = torch.full((8, 8), 2.0, dtype=torch.float32)
    w2 = torch.full((8, 8), 3.0, dtype=torch.float32)

    m0, c0 = store.get_or_create("L000", specs, lambda d: d["w"].copy_(w0))
    assert c0 is True
    time.sleep(0.02)
    m1, c1 = store.get_or_create("L000_std_fq3_eq", specs, lambda d: d["w"].copy_(w1))
    assert c1 is True
    assert len(list(store.root.glob("*.bin"))) == 2
    time.sleep(0.02)
    m2, c2 = store.get_or_create("L001", specs, lambda d: d["w"].copy_(w2))
    assert c2 is True

    # Eviction kept at most max_blobs=2 on disk (evicting oldest L000), while existing mmap m0 remains valid!
    bins = sorted(p.name for p in store.root.glob("*.bin"))
    assert bins == ["L000_std_fq3_eq.bin", "L001.bin"]
    assert torch.equal(m0["w"], w0)
    assert torch.equal(m1["w"], w1)
    assert torch.equal(m2["w"], w2)
    del m0, m1, m2

    cleanup_shared_experts_at(tmp_path)
    assert not (tmp_path / "shared_experts" / "placement.json").exists()
    assert list(store.root.glob("*.bin")) == []


def test_shared_expert_open_readonly_eviction_toctou_and_retry(tmp_path: Path, monkeypatch):
    """Single-fd open_readonly survives post-open unlink, get_or_create retries on pre-open eviction, and corrupt headers fail."""
    import fitq.convert.shared_experts as shx
    from fitq.convert.shared_experts import SharedExpertCorruptError, SharedExpertStore, SharedTensorSpec

    store = SharedExpertStore(tmp_path / "shx", sig="toctou_sig", is_shm=False, is_lead=True, max_blobs=2)
    specs = [SharedTensorSpec("w", (8, 8), torch.float32)]
    w0 = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    _, created = store.get_or_create("L000", specs, lambda d: d["w"].copy_(w0))
    assert created is True

    # 1. Simulate peer evicting L000.bin *after* open() and *before* np.memmap(): single-fd open_readonly still succeeds!
    bp = store.blob_path("L000")
    orig_validate = shx._validate_and_read_header

    def _unlink_mid_open(*args, **kwargs):
        res = orig_validate(*args, **kwargs)
        if bp.exists():
            bp.unlink()
        return res

    monkeypatch.setattr(shx, "_validate_and_read_header", _unlink_mid_open)
    mapped = store.open_readonly("L000")
    assert not bp.exists()
    assert torch.equal(mapped["w"], w0)
    del mapped
    monkeypatch.setattr(shx, "_validate_and_read_header", orig_validate)

    # 2. Simulate peer evicting blob *between* _create_locked and post-create open_readonly: get_or_create retries and recovers.
    orig_open = store.open_readonly
    injected = {"done": False}

    def _evict_once_after_create(tag, **kw):
        if not injected["done"] and store.blob_path(tag).exists():
            injected["done"] = True
            store.blob_path(tag).unlink()
        return orig_open(tag, **kw)

    monkeypatch.setattr(store, "open_readonly", _evict_once_after_create)
    m_retry, _ = store.get_or_create("L001", specs, lambda d: d["w"].copy_(w0 + 1.0))
    assert injected["done"] is True
    assert torch.equal(m_retry["w"], w0 + 1.0)
    del m_retry
    monkeypatch.setattr(store, "open_readonly", orig_open)

    # 3. Planted-fault control: truncated blob still raises SharedExpertCorruptError via the single-fd path.
    bad = store.blob_path("L002")
    bad.write_bytes(b"SHORT")
    with pytest.raises(SharedExpertCorruptError, match="truncated"):
        store.open_readonly("L002")


def test_plan_layer_offload_reclaims_gc_before_triggering(monkeypatch):
    """_plan_layer_offload reclaims GC/CUDA cache once before committing to auto CPU expert offload."""
    import gc
    from types import SimpleNamespace
    from fitq.convert.families.base import FamilyAdapter
    import fitq.convert.enc.pmvit as pmvit_mod

    gib = 1 << 30

    class _StubAdapter(FamilyAdapter):
        def new_layer(self, l: int):
            raise NotImplementedError

    arch = object.__new__(_StubAdapter)
    arch.dev = "cpu"
    arch.dtype = torch.bfloat16
    arch.moe = True
    arch.offload_experts = "auto"
    arch.offload_tap_chunk = 16
    arch.offload_vram_headroom_bytes = 10 * gib
    arch.st = SimpleNamespace(arch={"experts": {"module": "mlp.experts"}})

    raw = {
        "mlp.experts.gate_up_proj": SimpleNamespace(shape=(384, 3072, 5120)),
        "mlp.experts.down_proj": SimpleNamespace(shape=(384, 5120, 1536)),
        "attn.wq_b.weight": SimpleNamespace(shape=(32768, 5120)),
    }
    gc_calls = [0]
    ws_calls = [0]
    orig_gc = gc.collect

    def _spy_gc(*args, **kwargs):
        gc_calls[0] += 1
        return orig_gc(*args, **kwargs)

    monkeypatch.setattr(gc, "collect", _spy_gc)
    monkeypatch.setattr(pmvit_mod, "clear_workspaces", lambda: (ws_calls.__setitem__(0, ws_calls[0] + 1), 1)[1])

    # Case 1: first reading misses usable VRAM (40 GiB free -> 30 GiB usable < ~38 GiB needed), after reclaim 63 GiB fits -> NO offload.
    readings = iter([int(40.0 * gib), int(63.0 * gib)])
    arch._free_vram_bytes = lambda: next(readings)
    logs: list[str] = []
    arch.offload_log = logs.append
    names, chunk = arch._plan_layer_offload(raw, "layer 3")
    assert names == set() and chunk is None
    assert gc_calls[0] == 1 and ws_calls[0] == 1
    assert logs == []

    # Case 2: VRAM stays genuinely tight (30 GiB free even after reclaim) -> still offloads cleanly.
    gc_calls[0] = 0
    ws_calls[0] = 0
    readings2 = iter([30 * gib, 30 * gib])
    arch._free_vram_bytes = lambda: next(readings2)
    names2, chunk2 = arch._plan_layer_offload(raw, "layer 3")
    assert len(names2) == 2 and chunk2 is not None and chunk2 > 0
    assert gc_calls[0] == 1 and ws_calls[0] == 1
    assert any("[offload-experts]" in line for line in logs)


def test_dense_only_worker_reclaims_workspaces_and_vram_before_experts(tmp_path: Path, monkeypatch):
    """After a use_dense_only wide-H_out task, WorkerCoordinator clears workspaces and reclaims VRAM before get_layer."""
    import contextlib
    from dataclasses import dataclass, field
    from types import SimpleNamespace
    import fitq.convert.driver_workers as dw
    import fitq.convert.enc.pmvit as pmvit_mod

    @dataclass
    class _Ctx:
        up_on: bool = False
        signs_done: set = field(default_factory=set)

    events: list[str] = []
    capd = tmp_path / "capture"
    capd.mkdir()
    (capd / "L003.dense.pt").write_bytes(b"stub")
    (capd / "L003.calls.pt").write_bytes(b"stub")
    layers_dir = tmp_path / "layers" / "L003.parts"
    layers_dir.mkdir(parents=True)

    monkeypatch.setattr(dw, "load_dense_task", lambda p: {"x": 1})
    monkeypatch.setattr(pmvit_mod, "clear_workspaces", lambda: events.append("clear_workspaces"))
    monkeypatch.setattr(dw, "plan_expert_tap_chunks", lambda *a, **kw: [])

    class _FakeStore:
        def __init__(self, d: Path):
            self.dir = d
            self.saved = []

        def claim(self, k: str) -> bool:
            return k == "dense"

        def before(self) -> None:
            pass

        def save(self, k: str, val) -> None:
            self.saved.append(k)
            events.append(f"save:{k}")

    arch = SimpleNamespace(
        moe=True,
        tc=SimpleNamespace(),
        layer_prefix=lambda l: f"layers.{l}.",
        build_dense_rounding_layer=lambda l: (events.append(f"build_dense:{l}"), object())[1],
    )
    st = SimpleNamespace(
        value=lambda tc, k: 4,
        experts_module="mlp.experts",
    )
    clock = SimpleNamespace(phase=lambda name: contextlib.nullcontext())
    coord = object.__new__(dw.WorkerCoordinator)
    coord.arch = arch
    coord.st = st
    coord.dev = "cuda:0"
    coord.work = tmp_path
    coord.capd = capd
    coord.ctx = _Ctx()
    coord._cache_lru = {}
    coord.a = SimpleNamespace(tap_chunk=16, expert_chunk=16)
    coord.clock = clock
    coord.log = lambda msg: None
    coord._part_saver = None
    coord.hsrc = SimpleNamespace(layer=lambda l, **kw: {"dense": {"attn.wq_b": torch.zeros(1)}, "experts": None})
    coord.shared_store_cls = lambda name, lead=False, part_saver=None: _FakeStore(layers_dir)
    coord.poll_part_errors = lambda: None
    coord.lead_gate_fn = None
    coord._should_use_dense_only_for_wide_hout = lambda l, hd: True
    coord.clear_layer = lambda: events.append("clear_layer")
    coord.dense_part_fn = lambda blk, l, hres, hd, ctx: (events.append("dense_part"), {"ok": True})[1]

    did = coord.work_layer("L003", who="worker")
    assert did is True
    assert events[:4] == ["clear_layer", "build_dense:3", "dense_part", "clear_workspaces"]
    assert "save:dense" in events


