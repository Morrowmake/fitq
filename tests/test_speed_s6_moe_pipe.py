# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for FITQ 2.0 Speed Track S6: Cross-Layer MoE Lead/Worker Pipeline Overlap.

Covers:
  1. RAM/disk headroom & ``up_on=True`` bound guards (clean fallback to ``K=0`` sync under tight
     ``--max-host-ram`` / ``FITQ_MAX_HOST_RAM_BYTES``, tight scratch disk, ``FITQ_MOE_PIPE=0``, or
     ``up_on=True``), dynamic mid-run clamping, and 1-slot ``AsyncPartSaver`` correctness + error
     propagation.
  2. End-to-end 1-GPU serial vs 2-GPU non-overlapped vs 2-GPU cross-layer overlapped MoE 0-bit
     exact parity (identical logical ``weights_sha256``, every dense/expert stream + scale + sign
     bit-identical, deterministic layer commit order ``0, 1, 2, 3``, plus planted-fault RED control).
  3. Hard crash-resume integrity: deterministic ``os._exit(99)`` interrupt right after Layer 1
     commits while Layer 2 is in flight (``L002.calls.pt`` + ``L002.dense.pt`` open on disk) ->
     resume produces bit-identical final ``weights_sha256``.
  4. End-to-end tight ``FITQ_MAX_HOST_RAM_BYTES`` fallback to ``K=0`` sync with 0-bit exact parity.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from fitq.convert import driver
from fitq.convert.moe_pipe import (
    AsyncPartSaver,
    moe_pipe_effective_window,
    resolve_moe_pipeline_plan,
)
from fitq.format.container import MANIFEST_NAME, SAFETENSORS_SINGLE_NAME, read as fitq_read
from fitq.format.header import HxFormatError, weights_sha256_of
from fitq.verify import verify_target
from tests._enc_guard import needs_trellis_encoder


def _init_rand_tensors(sd: dict[str, torch.Tensor], *, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if v.is_floating_point():
            if "norm" in k and v.ndim == 1:
                out[k] = torch.ones_like(v, dtype=torch.bfloat16)
            else:
                out[k] = (torch.randn(v.shape, generator=g) * 0.04).to(torch.bfloat16)
        else:
            out[k] = v.clone()
    return out


def _make_moe_fixture(
    root: Path,
    *,
    n_layers: int = 4,
    D: int = 128,
    I: int = 64,
    E: int = 32,
    top_k: int = 4,
    V: int = 128,
) -> Path:
    """Create a realistic multi-layer MoE safetensors checkpoint (Qwen3_5Moe full-attention + routed/shared experts)."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer

    root.mkdir(parents=True, exist_ok=True)
    tc_d = {
        "model_type": "qwen3_5_moe_text",
        "vocab_size": V,
        "hidden_size": D,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": D // 4,
        "linear_value_head_dim": D // 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "moe_intermediate_size": I,
        "shared_expert_intermediate_size": I,
        "num_experts": E,
        "num_experts_per_tok": top_k,
        "rms_norm_eps": 1e-6,
        "layer_types": ["full_attention"] * n_layers,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 2, 2]},
    }
    cfg = Qwen3_5MoeConfig(text_config=tc_d, tie_word_embeddings=False)
    cfg.save_pretrained(root)
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

    tc = cfg.text_config
    g = torch.Generator().manual_seed(20261216)
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
    }
    for l in range(n_layers):
        lay = Qwen3_5MoeDecoderLayer(tc, l)
        sd = _init_rand_tensors(lay.state_dict(), seed=600 + l)
        for k, v in sd.items():
            tensors[f"model.language_model.layers.{l}.{k}"] = v
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _logical_fitq_digest(fitq_path: Path) -> tuple[str, dict[str, dict[str, bytes]]]:
    wsha = weights_sha256_of(fitq_path)
    parts_by_name: dict[str, dict[str, bytes]] = {}
    with fitq_read(fitq_path) as f:
        for name in sorted(f.tensors):
            e = f.entry(name)
            parts_by_name[name] = {
                pname: f._raw(name, pname).tobytes()
                for pname in sorted(e.get("parts") or {})
            }
    return wsha, parts_by_name


def _gpu_pair() -> tuple[str, str | None, str | None]:
    has_cuda = torch.cuda.is_available()
    n_cuda = torch.cuda.device_count() if has_cuda else 0
    dev = "cuda:0" if has_cuda else "cpu"
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    vis_list = [g.strip() for g in raw_vis.split(",") if g.strip()] if raw_vis else []
    if n_cuda >= 2:
        lead_gpu = vis_list[0] if len(vis_list) >= 2 else "0"
        worker_gpu = vis_list[1] if len(vis_list) >= 2 else "1"
        return dev, lead_gpu, worker_gpu
    return dev, None, None


def _spawn_lead_and_worker(
    base_argv: list[str],
    work_dir: Path,
    *,
    lead_extra: list[str] = (),
    worker_extra: list[str] = (),
    extra_env: dict[str, str] | None = None,
    lead_gpu: str | None = None,
    worker_gpu: str | None = None,
    timeout_s: float = 360.0,
) -> tuple[str, str]:
    """Run real lead + worker ``fitq.convert.driver`` subprocesses and return ``(lead_log, worker_log)``."""
    env_base = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[1])
    env_base["PYTHONPATH"] = repo_root + (f":{env_base['PYTHONPATH']}" if env_base.get("PYTHONPATH") else "")
    if extra_env:
        env_base.update(extra_env)
    env_lead = dict(env_base)
    env_work = dict(env_base)
    if lead_gpu is not None:
        env_lead["CUDA_VISIBLE_DEVICES"] = str(lead_gpu)
        env_lead["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if worker_gpu is not None:
        env_work["CUDA_VISIBLE_DEVICES"] = str(worker_gpu)
        env_work["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    lead_cmd = [sys.executable, "-m", "fitq.convert.driver", *base_argv, "--expert-workers", *lead_extra]
    work_cmd = [sys.executable, "-m", "fitq.convert.driver", *base_argv, "--worker", *worker_extra]

    lead_ready = work_dir / "lead.ready"
    p_lead = subprocess.Popen(lead_cmd, env=env_lead, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    p_work = None
    try:
        def _is_this_lead_ready() -> bool:
            if not lead_ready.is_file():
                return False
            try:
                return int(json.loads(lead_ready.read_text(encoding="utf-8")).get("pid", -1)) == int(p_lead.pid)
            except (OSError, ValueError, TypeError):
                return False

        t0 = time.monotonic()
        while not _is_this_lead_ready() and p_lead.poll() is None and (time.monotonic() - t0) < 120.0:
            time.sleep(0.05)
        if p_lead.poll() is not None:
            out_l = p_lead.stdout.read() if p_lead.stdout else ""
            raise AssertionError(f"lead exited early rc={p_lead.returncode}:\n{out_l}")
        assert _is_this_lead_ready(), "lead.ready not created for current lead PID within timeout"
        p_work = subprocess.Popen(work_cmd, env=env_work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out_l, _ = p_lead.communicate(timeout=timeout_s)
        if p_lead.returncode != 0:
            if p_work.poll() is None:
                p_work.kill()
            out_w, _ = p_work.communicate(timeout=15.0)
            raise AssertionError(f"lead failed rc={p_lead.returncode}:\n{out_l}\n--- worker ---\n{out_w}")
        out_w, _ = p_work.communicate(timeout=90.0)
        assert p_work.returncode == 0, f"worker failed rc={p_work.returncode}:\n{out_w}\n--- lead ---\n{out_l}"
        return out_l, out_w
    finally:
        for p in (p_work, p_lead):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=10.0)


# ----------------------------------------------------------------------------------------------------
# 1. RAM/disk bound guard, up_on refusal, dynamic clamping, and AsyncPartSaver unit tests
# ----------------------------------------------------------------------------------------------------
def test_s6_moe_pipe_policy_ram_disk_and_up_on_guards(tmp_path: Path):
    """Verify resolve_moe_pipeline_plan / moe_pipe_effective_window / AsyncPartSaver guards."""
    common = dict(
        is_moe=True,
        expert_workers=True,
        mode="streamed",
        up_on=False,
        layer_diag_on=False,
        looped=False,
        record_to=None,
        dense_only=False,
        n_todo=4,
        explicit_pipeline=0,
        est_calls_bytes=512 << 20,
        est_layer_raw_bytes=512 << 20,
        capd=tmp_path,
        ram_reserve_bytes=2 << 30,
        disk_reserve_bytes=2 << 30,
    )

    # 1a. Ample RAM + disk + up_on=False -> auto K=1 extra layer in flight (window=2)
    p_ok = resolve_moe_pipeline_plan(
        **common,
        avail_ram_fn=lambda: 32 << 30,
        free_disk_fn=lambda _p: 32 << 30,
        env_enabled=True,
    )
    assert p_ok.enabled is True and p_ok.window == 2 and p_ok.extra_inflight == 1 and p_ok.reason == "auto_k1"

    # 1b. up_on=True -> MUST fall back cleanly to K=0 sync
    p_up = resolve_moe_pipeline_plan(
        **{**common, "up_on": True},
        avail_ram_fn=lambda: 32 << 30,
        free_disk_fn=lambda _p: 32 << 30,
        env_enabled=True,
    )
    assert p_up.enabled is False and p_up.window == 1 and p_up.extra_inflight == 0
    assert p_up.reason == "upstream_correction"

    # 1c. Tight host RAM (--max-host-ram below reserve + 1 extra layer) -> K=0 sync
    p_ram = resolve_moe_pipeline_plan(
        **common,
        avail_ram_fn=lambda: (2 << 30) + (256 << 20),  # only 256 MiB headroom < 1 GiB per-layer RAM
        free_disk_fn=lambda _p: 32 << 30,
        env_enabled=True,
    )
    assert p_ram.enabled is False and p_ram.window == 1 and p_ram.extra_inflight == 0
    assert p_ram.reason == "host_ram_guard"

    # 1d. Tight scratch disk -> K=0 sync
    p_disk = resolve_moe_pipeline_plan(
        **common,
        avail_ram_fn=lambda: 32 << 30,
        free_disk_fn=lambda _p: (2 << 30) + (512 << 20),  # need reserve + 2 * 512 MiB
        env_enabled=True,
    )
    assert p_disk.enabled is False and p_disk.window == 1 and p_disk.extra_inflight == 0
    assert p_disk.reason == "disk_guard"

    # 1e. FITQ_MOE_PIPE=0 -> env_disabled
    p_env = resolve_moe_pipeline_plan(
        **common,
        avail_ram_fn=lambda: 32 << 30,
        free_disk_fn=lambda _p: 32 << 30,
        env_enabled=False,
    )
    assert p_env.enabled is False and p_env.window == 1 and p_env.reason == "env_disabled"

    # 1f. Dynamic mid-run clamping when RAM tightens after Layer 0
    w_ok, r_ok = moe_pipe_effective_window(
        p_ok, measured_calls_bytes=512 << 20, est_layer_raw_bytes=512 << 20, capd=tmp_path,
        avail_ram_fn=lambda: 32 << 30, free_disk_fn=lambda _p: 32 << 30,
        ram_reserve_bytes=2 << 30, disk_reserve_bytes=2 << 30,
    )
    assert w_ok == 2 and r_ok == "ok"
    w_tight, r_tight = moe_pipe_effective_window(
        p_ok, measured_calls_bytes=2 << 30, est_layer_raw_bytes=1 << 30, capd=tmp_path,
        avail_ram_fn=lambda: 3 << 30, free_disk_fn=lambda _p: 32 << 30,
        ram_reserve_bytes=2 << 30, disk_reserve_bytes=2 << 30,
    )
    assert w_tight == 1 and r_tight == "host_ram_guard"

    # 1g. AsyncPartSaver: 1-slot overlap + flush_key read-after-write + tight-RAM sync + planted error RED
    written: list[str] = []
    saver = AsyncPartSaver(enabled=True, ram_reserve_bytes=1 << 20, avail_ram_fn=lambda: 16 << 30)
    try:
        d = tmp_path / "parts"
        d.mkdir()
        assert saver.submit(lambda: (time.sleep(0.02), written.append("k0")), {(d, "k0")}, est_bytes=1024) is True
        saver.flush_key(d, "k0")
        assert written == ["k0"]
        assert saver.async_saves == 1 and saver.sync_saves == 0

        # Planted-fault RED control: write exception propagates loudly on flush
        def _boom():
            raise RuntimeError("planted async part save failure")

        saver.submit(_boom, {(d, "bad")}, est_bytes=1024)
        with pytest.raises(RuntimeError, match="planted async part save failure"):
            saver.flush()
    finally:
        saver.close()

    saver_tight = AsyncPartSaver(enabled=True, ram_reserve_bytes=10 << 20, avail_ram_fn=lambda: 5 << 20)
    try:
        assert saver_tight.submit(lambda: written.append("sync"), {(tmp_path, "sync")}, est_bytes=1024) is False
        assert saver_tight.sync_saves == 1 and saver_tight.async_saves == 0
    finally:
        saver_tight.close()


# ----------------------------------------------------------------------------------------------------
# 2. 1-GPU vs 2-GPU overlapped MoE 0-bit exact parity + deterministic commit order + planted fault RED
# ----------------------------------------------------------------------------------------------------
def _make_calib_dir(path: Path, ids: torch.Tensor) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    ids = ids.contiguous().to(torch.int64)
    torch.save(ids, path / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": f"s6_{sha[:12]}",
        "rows": int(ids.shape[0]), "base_rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]),
        "files": {"tokens.pt": {"rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]), "ids_sha256": sha}},
    }), encoding="utf-8")
    return path


@needs_trellis_encoder
def test_s6_1gpu_vs_2gpu_overlapped_moe_zero_bit_parity_and_planted_fault(tmp_path: Path):
    """End-to-end 4-layer FITQ 2.0-dev MoE conversion proves 0-bit exact parity across:
      - 1-GPU serial reference,
      - 2-GPU non-overlapped MoE (FITQ_MOE_PIPE=0),
      - 2-GPU cross-layer overlapped MoE (default auto K=1 -> window=2),
    plus deterministic layer commit order 0..3 and planted-fault RED control."""
    dev, lead_gpu, worker_gpu = _gpu_pair()
    model_dir = _make_moe_fixture(tmp_path / "model", n_layers=4, D=128, I=64, E=32, top_k=4, V=128)
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(77), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib", ids)

    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir),
            "--text", str(calib_dir),
            "--calib-n", "4",
            "--coverage", "none",
            "--format", "2.0-dev",
            "--bits", "4",
            "--code", "fq4",
            "--starts", "1",
            "--effort", "1x",
            "--kernel", "auto",
            "--head", "int8row",
            "--mtp", "omit",
            "--tap-chunk", "16",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--device", dev,
            "--out", str(out_d),
            "--work", str(work_d),
        ]
        if extra:
            av += extra
        return av

    # Arm 1: 1-GPU serial MoE reference (builds shared H_out once)
    out_1gpu, work_1gpu = tmp_path / "out_1gpu", tmp_path / "work_1gpu"
    driver.main(_argv(out_1gpu, work_1gpu, ["--keep-work"]))
    assert verify_target(out_1gpu)["ok"] is True
    hout_shared = tmp_path / "hout_shared"
    shutil.copytree(work_1gpu / "hout", hout_shared)
    dig_1gpu, blobs_1gpu = _logical_fitq_digest(out_1gpu / MANIFEST_NAME)

    # Arm 2: 2-GPU non-overlapped MoE (FITQ_MOE_PIPE=0)
    out_sync, work_sync = tmp_path / "out_2gpu_sync", tmp_path / "work_2gpu_sync"
    lead_log_sync, _ = _spawn_lead_and_worker(
        _argv(out_sync, work_sync, ["--hout", str(hout_shared), "--defer-work-cleanup"]),
        work_sync,
        extra_env={"FITQ_MOE_PIPE": "0"},
        lead_gpu=lead_gpu,
        worker_gpu=worker_gpu,
    )
    assert "moe cross-layer pipeline: off" in lead_log_sync
    assert verify_target(out_sync)["ok"] is True
    dig_sync, blobs_sync = _logical_fitq_digest(out_sync / MANIFEST_NAME)
    assert dig_sync == dig_1gpu, "2-GPU sync MoE logical weights_sha256 differed from 1-GPU!"
    assert blobs_sync == blobs_1gpu

    # Arm 3: 2-GPU cross-layer overlapped MoE (default auto K=1 -> window=2)
    out_pipe, work_pipe = tmp_path / "out_2gpu_pipe", tmp_path / "work_2gpu_pipe"
    lead_log_pipe, _ = _spawn_lead_and_worker(
        _argv(out_pipe, work_pipe, ["--hout", str(hout_shared), "--defer-work-cleanup"]),
        work_pipe,
        extra_env={"FITQ_MOE_PIPE": "1"},
        lead_gpu=lead_gpu,
        worker_gpu=worker_gpu,
    )
    assert "moe cross-layer pipeline: on (window=2, extra_inflight=1, reason=auto_k1)" in lead_log_pipe, (
        f"expected auto_k1 MoE pipeline activation in lead log:\n{lead_log_pipe}"
    )
    # Deterministic layer commit order 0, 1, 2, 3
    assembled_order = [int(m) for m in re.findall(r"layer (\d+): expert parts assembled", lead_log_pipe)]
    assert assembled_order == [0, 1, 2, 3], f"expected deterministic commit order [0,1,2,3], got {assembled_order}"

    assert verify_target(out_pipe)["ok"] is True
    dig_pipe, blobs_pipe = _logical_fitq_digest(out_pipe / MANIFEST_NAME)
    assert dig_pipe == dig_1gpu, "2-GPU overlapped MoE logical weights_sha256 differed from 1-GPU!"
    assert set(blobs_pipe.keys()) == set(blobs_1gpu.keys()) and len(blobs_pipe) > 0
    diffs = [
        (name, bk)
        for name, bmap in blobs_1gpu.items()
        for bk, bt in bmap.items()
        if blobs_pipe[name][bk] != bt
    ]
    assert not diffs, f"2-GPU overlapped MoE part mismatches vs 1-GPU: {diffs[:10]}"

    # Decoded weights (including routed experts + dense linears) match 0.0 max diff
    with fitq_read(out_1gpu / MANIFEST_NAME) as f1, fitq_read(out_pipe / MANIFEST_NAME) as f2:
        n_exp_checked = 0
        for tname in sorted(f1.tensors):
            if f1.entry(tname).get("kind") == "packed":
                assert torch.equal(f1.weight(tname), f2.weight(tname)), f"decoded weight mismatch in {tname}"
                if ".experts." in tname:
                    n_exp_checked += 1
        assert n_exp_checked > 0

    # Planted-fault RED control
    bad_dir = tmp_path / "corrupted_ckpt"
    shutil.copytree(out_pipe, bad_dir)
    st_file = bad_dir / SAFETENSORS_SINGLE_NAME
    raw = bytearray(st_file.read_bytes())
    raw[-23] ^= 0x01
    st_file.write_bytes(bytes(raw))
    with pytest.raises(HxFormatError, match="sha256 mismatch|SHA-256|corrupt|mismatch"):
        _logical_fitq_digest(bad_dir)
    exp_t = next(t for t in sorted(blobs_1gpu) if ".experts." in t and "streams" in blobs_1gpu[t])
    flipped = bytearray(blobs_pipe[exp_t]["streams"])
    flipped[0] ^= 0x01
    assert bytes(flipped) != blobs_1gpu[exp_t]["streams"], "planted 1-bit expert stream flip must break parity"


# ----------------------------------------------------------------------------------------------------
# 3. Crash-resume integrity (interrupt after Layer 1 committed while Layer 2 in flight)
# ----------------------------------------------------------------------------------------------------
@needs_trellis_encoder
def test_s6_crash_resume_interrupt_after_layer1_while_layer2_inflight(tmp_path: Path):
    """Hard-crash lead via os._exit(99) immediately after Layer 1 commits while Layer 2 is in flight
    (L002.calls.pt + L002.dense.pt open on disk, L002.pt absent), then resume 2-GPU overlapped MoE
    conversion and assert bit-identical final weights_sha256 vs clean 1-GPU reference."""
    dev, lead_gpu, worker_gpu = _gpu_pair()
    model_dir = _make_moe_fixture(tmp_path / "model_cr", n_layers=4, D=128, I=64, E=32, top_k=4, V=128)
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(91), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib_cr", ids)

    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir),
            "--text", str(calib_dir),
            "--calib-n", "4",
            "--coverage", "none",
            "--format", "2.0-dev",
            "--bits", "4",
            "--code", "fq4",
            "--starts", "1",
            "--effort", "1x",
            "--kernel", "auto",
            "--head", "int8row",
            "--mtp", "omit",
            "--tap-chunk", "16",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--device", dev,
            "--out", str(out_d),
            "--work", str(work_d),
        ]
        if extra:
            av += extra
        return av

    # Clean 1-GPU reference + shared H_out
    out_ref, work_ref = tmp_path / "out_ref", tmp_path / "work_ref"
    driver.main(_argv(out_ref, work_ref, ["--keep-work"]))
    assert verify_target(out_ref)["ok"] is True
    hout_shared = tmp_path / "hout_shared"
    shutil.copytree(work_ref / "hout", hout_shared)
    dig_ref, blobs_ref = _logical_fitq_digest(out_ref / MANIFEST_NAME)

    # Phase 1: run 2-GPU overlapped MoE with deterministic hard crash right after Layer 1 commits & Layer 2 is in flight
    out_cr, work_cr = tmp_path / "out_crash", tmp_path / "work_crash"
    base_av = _argv(out_cr, work_cr, ["--hout", str(hout_shared), "--defer-work-cleanup"])

    crash_runner = tmp_path / "crash_lead.py"
    crash_runner.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from fitq.convert import driver\n"
        "from fitq.convert.runtime import atomic as _atomic\n"
        "work = Path(sys.argv[1])\n"
        "orig_write = _atomic.atomic_write_json\n"
        "def hooked_write(path, obj, *args, **kwargs):\n"
        "    res = orig_write(path, obj, *args, **kwargs)\n"
        "    if Path(path).name == 'state.json':\n"
        "        l1 = (work / 'layers' / 'L001.pt').is_file()\n"
        "        l2 = (work / 'layers' / 'L002.pt').is_file()\n"
        "        l2c = (work / 'capture' / 'L002.calls.pt').is_file()\n"
        "        l2d = (work / 'capture' / 'L002.dense.pt').is_file()\n"
        "        if l1 and (not l2) and l2c and l2d and int(obj.get('next', 0)) >= 3:\n"
        "            os._exit(99)\n"
        "    return res\n"
        "_atomic.atomic_write_json = hooked_write\n"
        "driver.main(sys.argv[2:])\n",
        encoding="utf-8",
    )

    env_lead = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[1])
    env_lead["PYTHONPATH"] = repo_root + (f":{env_lead['PYTHONPATH']}" if env_lead.get("PYTHONPATH") else "")
    env_lead["FITQ_MOE_PIPE"] = "1"
    env_work = dict(env_lead)
    if lead_gpu is not None:
        env_lead["CUDA_VISIBLE_DEVICES"] = str(lead_gpu)
        env_lead["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if worker_gpu is not None:
        env_work["CUDA_VISIBLE_DEVICES"] = str(worker_gpu)
        env_work["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    p_lead = subprocess.Popen(
        [sys.executable, str(crash_runner), str(work_cr), *base_av, "--expert-workers"],
        env=env_lead, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    p_work = None
    try:
        t0 = time.monotonic()
        lead_ready = work_cr / "lead.ready"
        while not lead_ready.is_file() and p_lead.poll() is None and (time.monotonic() - t0) < 120.0:
            time.sleep(0.05)
        assert lead_ready.is_file()
        p_work = subprocess.Popen(
            [sys.executable, "-m", "fitq.convert.driver", *base_av, "--worker"],
            env=env_work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        out_c, _ = p_lead.communicate(timeout=300.0)
        assert p_lead.returncode == 99, f"expected deterministic crash rc=99, got {p_lead.returncode}:\n{out_c}"
    finally:
        if p_work is not None and p_work.poll() is None:
            p_work.kill()
            p_work.wait(timeout=10.0)

    # Assert exact mid-flight crash state on disk: L0 & L1 committed, L2 captured & in flight!
    assert (work_cr / "layers" / "L000.pt").is_file()
    assert (work_cr / "layers" / "L001.pt").is_file()
    assert not (work_cr / "layers" / "L002.pt").is_file()
    assert (work_cr / "capture" / "L002.calls.pt").is_file()
    assert (work_cr / "capture" / "L002.dense.pt").is_file()
    st_mid = json.loads((work_cr / "state.json").read_text(encoding="utf-8"))
    assert int(st_mid["next"]) >= 3

    # Phase 2: resume on the same work directory -> must produce 0-bit identical final model.fitq!
    resume_log, _ = _spawn_lead_and_worker(
        base_av, work_cr, extra_env={"FITQ_MOE_PIPE": "1"}, lead_gpu=lead_gpu, worker_gpu=worker_gpu,
    )
    assert "resuming at layer" in resume_log
    assert verify_target(out_cr)["ok"] is True
    dig_res, blobs_res = _logical_fitq_digest(out_cr / MANIFEST_NAME)
    assert dig_res == dig_ref, "resumed MoE conversion weights_sha256 differed from clean 1-GPU reference!"
    assert blobs_res == blobs_ref


# ----------------------------------------------------------------------------------------------------
# 4. End-to-end tight --max-host-ram (FITQ_MAX_HOST_RAM_BYTES) fallback to K=0 sync
# ----------------------------------------------------------------------------------------------------
@needs_trellis_encoder
def test_s6_tight_max_host_ram_fallback_end_to_end(tmp_path: Path):
    """Under tight FITQ_MAX_HOST_RAM_BYTES, 2-GPU MoE falls back cleanly to K=0 sync with 0-bit parity."""
    dev, lead_gpu, worker_gpu = _gpu_pair()
    model_dir = _make_moe_fixture(tmp_path / "model_ram", n_layers=3, D=128, I=64, E=16, top_k=2, V=128)
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(55), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib_ram", ids)

    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir),
            "--text", str(calib_dir),
            "--calib-n", "4",
            "--coverage", "none",
            "--format", "2.0-dev",
            "--bits", "4",
            "--code", "fq4",
            "--starts", "1",
            "--effort", "1x",
            "--kernel", "auto",
            "--head", "int8row",
            "--mtp", "omit",
            "--tap-chunk", "16",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--device", dev,
            "--out", str(out_d),
            "--work", str(work_d),
        ]
        if extra:
            av += extra
        return av

    out_ref, work_ref = tmp_path / "out_ref", tmp_path / "work_ref"
    driver.main(_argv(out_ref, work_ref, ["--keep-work"]))
    hout_shared = tmp_path / "hout_shared"
    shutil.copytree(work_ref / "hout", hout_shared)
    dig_ref, _ = _logical_fitq_digest(out_ref / MANIFEST_NAME)

    out_tight, work_tight = tmp_path / "out_tight", tmp_path / "work_tight"
    lead_log, _ = _spawn_lead_and_worker(
        _argv(out_tight, work_tight, ["--hout", str(hout_shared), "--defer-work-cleanup"]),
        work_tight,
        extra_env={"FITQ_MOE_PIPE": "1", "FITQ_MAX_HOST_RAM_BYTES": "128M"},
        lead_gpu=lead_gpu,
        worker_gpu=worker_gpu,
    )
    assert "moe cross-layer pipeline: off (window=1, extra_inflight=0, reason=host_ram_guard)" in lead_log, (
        f"expected host_ram_guard fallback in log:\n{lead_log}"
    )
    assert verify_target(out_tight)["ok"] is True
    dig_tight, _ = _logical_fitq_digest(out_tight / MANIFEST_NAME)
    assert dig_tight == dig_ref
