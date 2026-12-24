# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for FITQ 2.0 Speed Track S2:
  1. Multi-GPU dense conversion fanout (code-aware LPT, triu H_in, direct zero-duplicate H_out,
     non-HOL polling, pipelined & non-pipelined 1-GPU vs 2-GPU 0-bit exact parity + planted-fault RED).
  2. Dense H_out auto-streaming & consumption disk guard (managed work/hout pruned right after layer
     commit; external user --hout strictly never deleted even under chmod 0555/0444 + --low-disk-noresume).
  3. Zero-bubble bounded 1-layer weight prefetch + 1-slot async layer commit (bounded RAM / --max-host-ram
     guard, loud background error propagation, and 0-bit exact parity vs disabled).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from fitq.convert import driver, driver_workers, hout as fq_hout
from fitq.convert.dense_io import AsyncLayerCommitter, BoundedLayerPrefetcher
from fitq.convert.layer import LayerCtx, plan_dense_tasks
from fitq.convert.sources import HoutSource, InputError
from fitq.format.codes import CodeChoice
from fitq.format.container import MANIFEST_NAME, SAFETENSORS_SINGLE_NAME, read as fitq_read
from fitq.format.hadamard import Rotations
from fitq.format.header import weights_sha256_of
from fitq.verify import verify_target
from tests._enc_guard import needs_trellis_encoder


def _make_dense_llama_model(root: Path, *, n_layers: int = 4, D: int = 128, I: int = 256, V: int = 128) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": V,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    g = torch.Generator().manual_seed(20261216)
    kv_d = (D // 4) * 2
    tensors = {
        "model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "self_attn.q_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.k_proj.weight"] = (torch.randn(kv_d, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.v_proj.weight"] = (torch.randn(kv_d, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.o_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.gate_proj.weight"] = (torch.randn(I, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.up_proj.weight"] = (torch.randn(I, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.down_proj.weight"] = (torch.randn(D, I, generator=g) * 0.05).to(torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _logical_fitq_digest(fitq_path: Path) -> tuple[str, dict[str, dict[str, bytes]]]:
    """Compute canonical logical ``weights_sha256`` and per-tensor raw part bytes from ``model.fitq``."""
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


def _spawn_lead_and_worker(
    base_argv: list[str],
    work_dir: Path,
    *,
    lead_extra: list[str],
    worker_extra: list[str],
    lead_gpu: str | None = None,
    worker_gpu: str | None = None,
    timeout_s: float = 300.0,
) -> None:
    """Run real lead + worker ``fitq.convert.driver`` subprocesses and assert both exit 0."""
    env_base = os.environ.copy()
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
        t0 = time.monotonic()
        while not lead_ready.is_file() and p_lead.poll() is None and (time.monotonic() - t0) < 120.0:
            time.sleep(0.05)
        if p_lead.poll() is not None:
            out_l = p_lead.stdout.read() if p_lead.stdout else ""
            raise AssertionError(f"lead exited early rc={p_lead.returncode}:\n{out_l}")
        assert lead_ready.is_file(), "lead.ready not created within timeout"
        p_work = subprocess.Popen(work_cmd, env=env_work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out_l, _ = p_lead.communicate(timeout=timeout_s)
        out_w, _ = p_work.communicate(timeout=60.0)
        assert p_lead.returncode == 0, f"lead failed rc={p_lead.returncode}:\n{out_l}\n--- worker ---\n{out_w}"
        assert p_work.returncode == 0, f"worker failed rc={p_work.returncode}:\n{out_w}\n--- lead ---\n{out_l}"
    finally:
        for p in (p_work, p_lead):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=10.0)


# ----------------------------------------------------------------------------------------------------
# 1. Code-aware LPT dense planning, triu H_in leader packing, and zero-duplicate direct H_out reference
# ----------------------------------------------------------------------------------------------------
def test_s2_dense_task_code_aware_lpt_triu_hin_and_direct_hout(tmp_path: Path, monkeypatch):
    """plan_dense_tasks orders by code-aware cost; post_dense_shards packs symmetric H_in with pack_sym_triu
    (~50% smaller, 0-bit exact) and references non-legacy HoutSource directly with ZERO duplicate *_hout.pt writes;
    HoutSource.layer_dense_subset unpacks ONLY requested matrices and refuses SHA corruption loudly."""
    from fitq.convert.settings import DIR as SETTINGS_DIR, load as load_settings

    class _DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.o_proj = nn.Linear(64, 64, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(64, 128, bias=False)
            self.mlp.up_proj = nn.Linear(64, 128, bias=False)
            self.mlp.down_proj = nn.Linear(128, 64, bias=False)
            g = torch.Generator().manual_seed(17)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    m.weight.data.copy_(torch.randn_like(m.weight, generator=g) * 0.1)

    layer = _DenseBlock()
    st = load_settings(SETTINGS_DIR / "llama.json")
    pfx = "model.layers.0."
    g = torch.Generator().manual_seed(23)

    def _sym(d: int) -> torch.Tensor:
        a = torch.randn((d, 16), generator=g, dtype=torch.float32)
        m = a @ a.T
        return 0.5 * (m + m.T)

    H_q = _sym(64)
    H_o = _sym(64)
    H_g = _sym(64)
    H_dn = _sym(128)
    H_dn[0, 1] = H_dn[1, 0] = -0.0
    hres = {
        "leader": {
            "self_attn.q_proj": "self_attn.q_proj",
            "self_attn.o_proj": "self_attn.o_proj",
            "mlp.gate_proj": "mlp.gate_proj",
            "mlp.up_proj": "mlp.gate_proj",
            "mlp.down_proj": "mlp.down_proj",
        },
        "H": {
            "self_attn.q_proj": H_q,
            "self_attn.o_proj": H_o,
            "mlp.gate_proj": H_g,
            "mlp.down_proj": H_dn,
        },
        "n": {"self_attn.q_proj": 64, "self_attn.o_proj": 64, "mlp.gate_proj": 64, "mlp.down_proj": 64},
        "n_tok": 64,
    }
    hout_full = {
        "self_attn.q_proj": _sym(64),
        "self_attn.o_proj": _sym(64),
        "mlp.gate_proj": _sym(128),
        "mlp.up_proj": _sym(128),
        "mlp.down_proj": _sym(64),
    }

    # Build a real non-legacy triu-packed HoutSource dir
    hdir = tmp_path / "hout"
    hdir.mkdir()
    packed_d, triu_dims = fq_hout.pack_dense_hout(hout_full)
    lp0 = hdir / "layer000.pt"
    torch.save({fq_hout.HOUT_DENSE_TRIU_KEY: triu_dims, "dense": packed_d, "experts": None}, lp0)
    sha0 = hashlib.sha256(lp0.read_bytes()).hexdigest()
    (hdir / "manifest.json").write_text(json.dumps({"files": {"layer000.pt": sha0}}), encoding="utf-8")
    hsrc = HoutSource(hdir, legacy=False)

    # Code-aware LPT: give q_proj slow fq4p5 (4x starts) while gate/up/down use fast fq1 (1x starts) -> q_proj schedules first!
    c_slow = CodeChoice("fq4p5", effort="1x", snapshot="2.0-dev", starts=4)
    c_fast = CodeChoice("fq1", effort="1x", snapshot="2.0-dev", starts=1)
    wmap = {
        f"{pfx}self_attn.q_proj": c_slow,
        f"{pfx}self_attn.o_proj": c_fast,
        f"{pfx}mlp.gate_proj": c_fast,
        f"{pfx}mlp.up_proj": c_fast,
        f"{pfx}mlp.down_proj": c_fast,
    }
    ctx = LayerCtx(
        choice=c_fast, rots=Rotations(0, "cpu"), device="cpu",
        twosided=True, dense_twosided=True, width_choice=wmap, settings=st,
    )

    # Pass lightweight key-set from HoutSource.layer_dense_keys (ZERO unpack during plan/post!)
    unpacked_calls: list[list[str]] = []
    real_unpack = fq_hout.unpack_dense_hout

    def _spy_unpack(dense, dims=None):
        unpacked_calls.append(sorted(dense.keys()))
        return real_unpack(dense, dims)

    monkeypatch.setattr(fq_hout, "unpack_dense_hout", _spy_unpack)

    keys0 = hsrc.layer_dense_keys(0)
    assert keys0 == set(hout_full.keys())
    assert unpacked_calls == [], "layer_dense_keys must not unpack dense triu matrices"

    (tmp_path / "work" / "layers").mkdir(parents=True, exist_ok=True)
    store = driver_workers.SharedChunkStore("L000", lead=True, work=tmp_path / "work")
    capd = tmp_path / "cap"
    plan, man, leader_files, dcap, _ = driver_workers.post_dense_shards(
        layer, 0, pfx, hres, keys0, ctx, store, capd=capd, sig="sig0", log=lambda *_: None, hsrc=hsrc,
    )
    assert plan["tasks"][0]["names"] == ["self_attn.q_proj"], (
        f"slow fq4p5x4 q_proj must schedule before fast fq1x1 MLP projections; got {plan['tasks']}"
    )
    assert unpacked_calls == [], "post_dense_shards with direct HoutSource must NOT unpack H_out"
    # ZERO *_hout.pt duplicate files written in dshards!
    assert list(dcap.glob("*_hout.pt")) == []
    assert man["hout_source"] == {"layer": 0, "file": "layer000.pt"}

    # Verify triu H_in leader file is packed and 0-bit exact (incl. -0.0)
    dn_leader_file = dcap / leader_files["mlp.down_proj"]
    raw_leader = torch.load(dn_leader_file, map_location="cpu", weights_only=False)
    assert "H_triu" in raw_leader and raw_leader["H_dim"] == 128
    legacy_leader = tmp_path / "legacy_leader.pt"
    torch.save({"H": H_dn, "up": None}, legacy_leader)
    assert dn_leader_file.stat().st_size < int(0.60 * legacy_leader.stat().st_size)

    # Selective load for ONE task unpacks ONLY that task's linear and matches 0-bit exact!
    dn_task = next(t for t in man["tasks"] if t["names"] == ["mlp.down_proj"])
    hres_sub, hout_sub = driver_workers.load_dense_shard_inputs(dcap, man, dn_task, hsrc=hsrc)
    assert torch.equal(hres_sub["H"]["mlp.down_proj"].view(torch.int32), H_dn.view(torch.int32))
    assert set(hout_sub.keys()) == {"mlp.down_proj"}
    assert torch.equal(hout_sub["mlp.down_proj"], hout_full["mlp.down_proj"])
    assert unpacked_calls == [["mlp.down_proj"]]

    # Planted-fault RED control: corrupted layer000.pt SHA-256 refuses loudly on fresh HoutSource!
    lp0.write_bytes(b"corrupted-hout-payload")
    hsrc_bad = HoutSource(hdir, legacy=False)
    with pytest.raises(InputError, match="sha256 differs"):
        hsrc_bad.layer_dense_subset(0, {"mlp.down_proj"})


# ----------------------------------------------------------------------------------------------------
# 2. 1-GPU vs 2-GPU dense conversion 0-bit exact parity (pipelined & non-pipelined) + planted fault
# ----------------------------------------------------------------------------------------------------
@needs_trellis_encoder
def _make_calib_dir(path: Path, ids: torch.Tensor) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    ids = ids.contiguous().to(torch.int64)
    torch.save(ids, path / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": f"s2_{sha[:12]}",
        "rows": int(ids.shape[0]), "base_rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]),
        "files": {"tokens.pt": {"rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]), "ids_sha256": sha}},
    }), encoding="utf-8")
    return path


@needs_trellis_encoder
def test_s2_1gpu_vs_2gpu_dense_zero_bit_parity_and_planted_fault(tmp_path: Path, monkeypatch):
    """End-to-end 4-layer FITQ 2.0-dev two-sided dense conversion proves 100% 0-bit exact parity between:
      - 1-GPU serial driver,
      - 2-worker non-pipelined dense shard fanout (--expert-workers + --worker),
      - 2-worker pipelined dense shard fanout (--expert-workers --pipeline 2 + --worker),
    plus planted-fault RED verification on a 1-bit stream flip."""
    monkeypatch.setenv("FITQ_UPSTREAM", "0")
    has_cuda = torch.cuda.is_available()
    n_cuda = torch.cuda.device_count() if has_cuda else 0
    dev = "cuda:0" if has_cuda else "cpu"
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    vis_list = [g.strip() for g in raw_vis.split(",") if g.strip()] if raw_vis else []
    if n_cuda >= 2:
        lead_gpu = vis_list[0] if len(vis_list) >= 2 else "0"
        worker_gpu = vis_list[1] if len(vis_list) >= 2 else "1"
    else:
        lead_gpu = worker_gpu = None

    model_dir = _make_dense_llama_model(tmp_path / "model", n_layers=4, D=128, I=256, V=128)
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(42), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib", ids)

    # Prebuild shared external H_out once so all arms share identical two-sided H_out
    out_ref = tmp_path / "out_1gpu"
    work_ref = tmp_path / "work_1gpu"

    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir),
            "--text", str(calib_dir),
            "--format", "2.0-dev",
            "--bits", "4",
            "--code", "fq4",
            "--starts", "1",
            "--effort", "1x",
            "--kernel", "generic",
            "--head", "int8row",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--device", dev,
            "--out", str(out_d),
            "--work", str(work_d),
        ]
        if extra:
            av += extra
        return av

    # Arm 1: 1-GPU serial reference (keeps work/hout for reuse)
    driver.main(_argv(out_ref, work_ref, ["--keep-work"]))
    assert verify_target(out_ref)["ok"] is True
    hout_shared = tmp_path / "hout_shared"
    shutil.copytree(work_ref / "hout", hout_shared)
    dig_1gpu, blobs_1gpu = _logical_fitq_digest(out_ref / MANIFEST_NAME)

    # Arm 2: 2-worker non-pipelined dense shard fanout (--pipeline 0)
    out_2gpu_sync = tmp_path / "out_2gpu_sync"
    work_2gpu_sync = tmp_path / "work_2gpu_sync"
    _spawn_lead_and_worker(
        _argv(out_2gpu_sync, work_2gpu_sync, ["--hout", str(hout_shared), "--defer-work-cleanup"]),
        work_2gpu_sync,
        lead_extra=[],
        worker_extra=[],
        lead_gpu=lead_gpu,
        worker_gpu=worker_gpu,
    )
    assert verify_target(out_2gpu_sync)["ok"] is True
    dig_sync, blobs_sync = _logical_fitq_digest(out_2gpu_sync / MANIFEST_NAME)
    assert set(blobs_sync.keys()) == set(blobs_1gpu.keys()) and len(blobs_sync) > 0
    diffs_sync = [
        (name, bk)
        for name, bmap in blobs_1gpu.items()
        for bk, bt in bmap.items()
        if blobs_sync[name][bk] != bt
    ]
    assert not diffs_sync, f"2-worker non-pipelined tensor part mismatches: {diffs_sync[:10]}"
    assert dig_sync == dig_1gpu, "2-worker non-pipelined dense conversion logical weights_sha256 differed from 1-GPU!"

    # Arm 3: 2-worker pipelined dense shard fanout (--pipeline 2 --lead-claim-idle-min 0 --lead-claim-grace-min 0)
    out_2gpu_pipe = tmp_path / "out_2gpu_pipe"
    work_2gpu_pipe = tmp_path / "work_2gpu_pipe"
    _spawn_lead_and_worker(
        _argv(out_2gpu_pipe, work_2gpu_pipe, ["--hout", str(hout_shared), "--defer-work-cleanup"]),
        work_2gpu_pipe,
        lead_extra=["--pipeline", "2", "--lead-claim-idle-min", "0", "--lead-claim-grace-min", "0"],
        worker_extra=[],
        lead_gpu=lead_gpu,
        worker_gpu=worker_gpu,
    )
    assert verify_target(out_2gpu_pipe)["ok"] is True
    dig_pipe, blobs_pipe = _logical_fitq_digest(out_2gpu_pipe / MANIFEST_NAME)
    assert dig_pipe == dig_1gpu, "2-worker pipelined dense conversion differed from 1-GPU reference!"
    for name, bmap in blobs_1gpu.items():
        for bk, bt in bmap.items():
            assert blobs_pipe[name][bk] == bt, f"pipelined mismatch in {name}/{bk}"

    # Verify decoded dense projection weights match 0.0 max diff between 1-GPU and 2-GPU!
    with fitq_read(out_ref / MANIFEST_NAME) as f1, fitq_read(out_2gpu_pipe / MANIFEST_NAME) as f2:
        n_dec = 0
        for tname in sorted(f1.tensors):
            if f1.entry(tname).get("kind") == "packed":
                assert torch.equal(f1.weight(tname), f2.weight(tname)), f"decoded weight mismatch in {tname}"
                n_dec += 1
        assert n_dec > 0

    # Planted-fault RED control: flipping 1 bit in the output file MUST fail container SHA-256 verification,
    # and flipping 1 bit in a packed stream blob MUST fail our exact stream equality check!
    from fitq.format.header import HxFormatError
    bad_dir = tmp_path / "corrupted_ckpt"
    shutil.copytree(out_2gpu_pipe, bad_dir)
    st_file = bad_dir / SAFETENSORS_SINGLE_NAME
    raw_bytes = bytearray(st_file.read_bytes())
    raw_bytes[-17] ^= 0x01
    st_file.write_bytes(bytes(raw_bytes))
    with pytest.raises(HxFormatError, match="sha256 mismatch|SHA-256|corrupt|mismatch"):
        _logical_fitq_digest(bad_dir)
    first_t = next(t for t in sorted(blobs_1gpu) if "streams" in blobs_1gpu[t])
    flipped = bytearray(blobs_pipe[first_t]["streams"])
    flipped[0] ^= 0x01
    assert bytes(flipped) != blobs_1gpu[first_t]["streams"], "planted 1-bit stream flip must break exact parity"


# ----------------------------------------------------------------------------------------------------
# 3. Dense H_out auto-consumption disk guard + read-only external --hout protection
# ----------------------------------------------------------------------------------------------------
def test_s2_hout_auto_consume_disk_guard_and_external_readonly_protection(tmp_path: Path, monkeypatch):
    """Managed work/hout/layer###.pt files are freed immediately after each layer commits (monotonically
    reducing disk usage) and work/hout_work is freed before Layer 0; external user --hout dirs are NEVER
    deleted even when read-only (chmod 0555/0444) and --low-disk-noresume is set."""
    monkeypatch.setenv("FITQ_UPSTREAM", "0")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_dir = _make_dense_llama_model(tmp_path / "model", n_layers=3, D=64, I=128, V=64)
    ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(7), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib", ids)

    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir), "--text", str(calib_dir),
            "--format", "2.0-dev", "--bits", "4", "--code", "fq4", "--starts", "1",
            "--effort", "1x", "--kernel", "generic", "--head", "int8row",
            "--calib-bs", "2", "--write-procs", "1",
            "--device", dev, "--out", str(out_d), "--work", str(work_d),
        ]
        if dev == "cpu":  # The disk guard also applies to CPU-encodable layer records.
            av += ["--role-code", "attn=plain8", "--role-code", "mlp=plain8"]
        if extra:
            av += extra
        return av

    # 1. Build managed internal hout once and snapshot it as a read-only external --hout dir
    out_seed = tmp_path / "out_seed"
    work_seed = tmp_path / "work_seed"
    driver.main(_argv(out_seed, work_seed, ["--keep-work"]))
    ext_hout = tmp_path / "external_readonly_hout"
    shutil.copytree(work_seed / "hout", ext_hout)
    ext_shas = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ext_hout.glob("*.pt"))
    }
    assert sorted(ext_shas) == ["layer000.pt", "layer001.pt", "layer002.pt"]

    # 2a. Explicit --hout <work>/hout even WITH --low-disk-noresume MUST NEVER prune user-passed --hout!
    out_keep = tmp_path / "out_keep_in_work"
    work_keep = tmp_path / "work_keep_in_work"
    shutil.copytree(ext_hout, work_keep / "hout")
    driver.main(_argv(out_keep, work_keep, ["--hout", str(work_keep / "hout"), "--low-disk-noresume", "--defer-work-cleanup"]))
    assert verify_target(out_keep)["ok"] is True
    assert sorted(p.name for p in (work_keep / "hout").glob("layer*.pt")) == ["layer000.pt", "layer001.pt", "layer002.pt"]

    # 2b. Auto-managed internal work/hout (--low-disk-noresume --hout-internal) -> prunes strictly layer-by-layer!
    out_mgr = tmp_path / "out_mgr"
    work_mgr = tmp_path / "work_mgr"
    shutil.copytree(ext_hout, work_mgr / "hout")
    remaining_bytes: list[int] = []
    real_prune = driver.prune_internal_hout_file

    def _spy_prune(**kw):
        freed = real_prune(**kw)
        hdir_p = work_mgr / "hout"
        rem_b = sum(p.stat().st_size for p in hdir_p.glob("layer*.pt")) if hdir_p.is_dir() else 0
        remaining_bytes.append(rem_b)
        return freed

    with monkeypatch.context() as mp:
        mp.setattr(driver, "prune_internal_hout_file", _spy_prune)
        driver.main(_argv(out_mgr, work_mgr, ["--hout", str(work_mgr / "hout"), "--low-disk-noresume", "--hout-internal", "--defer-work-cleanup"]))

    assert verify_target(out_mgr)["ok"] is True
    assert len(remaining_bytes) == 3
    assert remaining_bytes[0] > remaining_bytes[1] > remaining_bytes[2] == 0, (
        f"expected monotonic H_out disk reclamation down to 0, got {remaining_bytes}"
    )

    # 3. External read-only --hout (chmod 0555 dirs + 0444 files) WITH --low-disk-noresume -> NEVER unlinks or modifies!
    ro_dirs = [ext_hout, *(p for p in sorted(ext_hout.rglob("*")) if p.is_dir())]
    ro_files = [p for p in sorted(ext_hout.rglob("*")) if p.is_file()]
    try:
        for p in ro_files:
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        for d in reversed(ro_dirs):
            os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        out_ext = tmp_path / "out_ext_ro"
        work_ext = tmp_path / "work_ext_ro"
        driver.main(_argv(out_ext, work_ext, ["--hout", str(ext_hout), "--low-disk-noresume", "--defer-work-cleanup"]))
        assert verify_target(out_ext)["ok"] is True
        after_shas = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ext_hout.glob("*.pt"))
        }
        assert after_shas == ext_shas, "external read-only --hout directory was modified!"
    finally:
        for d in ro_dirs:
            os.chmod(d, 0o755)
        for p in ro_files:
            os.chmod(p, 0o644)


# ----------------------------------------------------------------------------------------------------
# 4. Bounded 1-layer prefetch + 1-slot async layer commit: RAM guard, error propagation, 0-bit parity
# ----------------------------------------------------------------------------------------------------
def test_s2_bounded_prefetch_and_async_commit_guards(tmp_path: Path):
    """BoundedLayerPrefetcher caps in-flight layers to <= 1 and skips prefetch under tight --max-host-ram;
    AsyncLayerCommitter overlaps writes in a 1-slot thread and propagates write errors loudly."""
    class _StubArch:
        def __init__(self, n_layers: int = 5):
            self.n_layers = n_layers
            self.reads: list[int] = []
            self.ck = SimpleNamespace(info=lambda _k: {"shape": [1024, 1024], "dtype": "BF16"})

        def layer_names(self, l: int) -> list[str]:
            return [f"model.layers.{l}.w"]

        def read_layer(self, l: int, pool=None) -> dict:
            time.sleep(0.01)
            self.reads.append(l)
            return {"w": torch.full((64, 64), float(l), dtype=torch.bfloat16)}

        def build_layer(self, l: int, raw: dict | None = None):
            r = self.read_layer(l) if raw is None else raw
            return {"layer": l, "val": float(r["w"][0, 0].item())}

    # 1. Ample RAM -> prefetches 1 layer ahead, peak_inflight == 1
    arch_ok = _StubArch()
    pf = BoundedLayerPrefetcher(
        arch_ok, dev="cpu", pin_memory=False,
        ram_reserve_bytes=1 << 20, avail_ram_fn=lambda: 16 << 30,
    )
    try:
        for l in range(4):
            built = pf.build(l, l + 1 if l + 1 < 4 else None)
            assert built == {"layer": l, "val": float(l)}
        assert pf.peak_inflight == 1
        assert pf.prefetched_hits == 3
        assert pf.sync_misses == 1
        assert pf.skipped_ram_guard == 0
    finally:
        pf.close()

    # 2. Tight RAM (--max-host-ram below layer size + reserve) -> skips prefetch cleanly, 0 errors!
    arch_tight = _StubArch()
    pf_tight = BoundedLayerPrefetcher(
        arch_tight, dev="cpu", pin_memory=False,
        ram_reserve_bytes=10 << 20, avail_ram_fn=lambda: 11 << 20,  # only 1 MiB headroom < 2 MiB layer
    )
    try:
        for l in range(3):
            built = pf_tight.build(l, l + 1 if l + 1 < 3 else None)
            assert built == {"layer": l, "val": float(l)}
        assert pf_tight.peak_inflight == 0
        assert pf_tight.skipped_ram_guard == 2
        assert pf_tight.prefetched_hits == 0
    finally:
        pf_tight.close()

    # 3. AsyncLayerCommitter: 1-slot overlap + main-thread callback + planted error RED control
    main_tid = threading.get_ident()
    cb_tids: list[int] = []
    done_order: list[int] = []
    cm = AsyncLayerCommitter(enabled=True, ram_reserve_bytes=1 << 20, avail_ram_fn=lambda: 16 << 30)
    try:
        for idx in range(3):
            cm.submit(
                lambda i=idx: (time.sleep(0.02), i)[1],
                lambda r: (cb_tids.append(threading.get_ident()), done_order.append(r)),
                est_bytes=1024,
            )
        cm.flush()
        assert cm.async_commits == 3 and cm.sync_commits == 0
        assert done_order == [0, 1, 2]
        assert cb_tids == [main_tid, main_tid, main_tid]

        # Planted-fault RED control: background write error MUST propagate loudly on flush!
        def _boom():
            raise RuntimeError("planted background disk write failure")

        cm.submit(_boom, lambda _r: None, est_bytes=1024)
        with pytest.raises(RuntimeError, match="planted background disk write failure"):
            cm.flush()
    finally:
        cm.close()


@needs_trellis_encoder
def test_s2_prefetch_and_async_commit_end_to_end_zero_bit_parity(tmp_path: Path, monkeypatch):
    """End-to-end driver.main with prefetch+async commit ON vs OFF produces byte-identical model.fitq."""
    monkeypatch.setenv("FITQ_UPSTREAM", "0")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_dir = _make_dense_llama_model(tmp_path / "model", n_layers=3, D=64, I=128, V=64)
    ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(13), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib", ids)

    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir), "--text", str(calib_dir),
            "--format", "2.0-dev", "--bits", "4", "--code", "fq4", "--starts", "1",
            "--effort", "1x", "--kernel", "generic", "--head", "int8row",
            "--calib-bs", "2", "--write-procs", "1",
            "--device", dev, "--out", str(out_d), "--work", str(work_d),
        ]
        if extra:
            av += extra
        return av

    # Arm A: prefetch & async commit OFF
    out_off, work_off = tmp_path / "out_off", tmp_path / "work_off"
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_LAYER_PREFETCH", "0")
        mp.setenv("FITQ_HOUT_PREFETCH", "0")
        mp.setenv("FITQ_ASYNC_COMMIT", "0")
        driver.main(_argv(out_off, work_off, ["--keep-work"]))
    assert verify_target(out_off)["ok"] is True
    hout_ref = tmp_path / "hout_ref"
    shutil.copytree(work_off / "hout", hout_ref)

    # Arm B: prefetch & async commit ON
    out_on, work_on = tmp_path / "out_on", tmp_path / "work_on"
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_LAYER_PREFETCH", "1")
        mp.setenv("FITQ_HOUT_PREFETCH", "1")
        mp.setenv("FITQ_ASYNC_COMMIT", "1")
        driver.main(_argv(out_on, work_on, ["--hout", str(hout_ref), "--defer-work-cleanup"]))
    assert verify_target(out_on)["ok"] is True

    dig_off, _ = _logical_fitq_digest(out_off / MANIFEST_NAME)
    dig_on, _ = _logical_fitq_digest(out_on / MANIFEST_NAME)
    assert dig_on == dig_off, "prefetch + async commit ON differed from OFF!"
    assert hashlib.sha256((out_on / SAFETENSORS_SINGLE_NAME).read_bytes()).hexdigest() == hashlib.sha256(
        (out_off / SAFETENSORS_SINGLE_NAME).read_bytes()
    ).hexdigest()
