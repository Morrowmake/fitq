# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for Fix #1 (peak scratch disk & ratio), Fix #2 (per-layer hout merge shard prune), and Fix #3 (/dev/shm hout chunks)."""
from __future__ import annotations

import json
import os
import shutil
import types
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch
from safetensors.torch import save_file

from fitq import plan as fq_plan
from fitq import quantize as fq_quantize
from fitq.budget import automap
from fitq.budget import memory as mem
from fitq.convert import hout as fq_hout
from fitq.convert import hout_plan as fq_hout_plan
from fitq.convert.arch import load_arch
from fitq.convert.sources import ids_sha256


def _make_header_only_model(
    root: Path,
    *,
    name: str,
    n_layers: int,
    hidden: int,
    inter: int,
    vocab: int = 151936,
    is_moe: bool = False,
    n_experts: int = 256,
    moe_inter: int = 512,
    shared_inter: int = 512,
) -> Path:
    mdir = root / name
    mdir.mkdir(parents=True, exist_ok=True)
    if is_moe:
        cfg = {
            "model_type": "qwen3_moe",
            "num_hidden_layers": n_layers,
            "hidden_size": hidden,
            "intermediate_size": shared_inter,
            "moe_intermediate_size": moe_inter,
            "num_experts": n_experts,
            "num_experts_per_tok": 8,
            "num_attention_heads": max(8, hidden // 128),
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": vocab,
            "tie_word_embeddings": False,
        }
    else:
        cfg = {
            "model_type": "qwen3",
            "num_hidden_layers": n_layers,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": max(8, hidden // 128),
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": vocab,
            "tie_word_embeddings": False,
        }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, dict] = {
        "model.embed_tokens.weight": {"shape": [vocab, hidden], "dtype": "BF16"},
        "lm_head.weight": {"shape": [vocab, hidden], "dtype": "BF16"},
        "model.norm.weight": {"shape": [hidden], "dtype": "BF16"},
    }
    kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]
    q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[f"{p}self_attn.q_proj.weight"] = {"shape": [q_dim, hidden], "dtype": "BF16"}
        tensors[f"{p}self_attn.k_proj.weight"] = {"shape": [kv_dim, hidden], "dtype": "BF16"}
        tensors[f"{p}self_attn.v_proj.weight"] = {"shape": [kv_dim, hidden], "dtype": "BF16"}
        tensors[f"{p}self_attn.o_proj.weight"] = {"shape": [hidden, q_dim], "dtype": "BF16"}
        if is_moe:
            tensors[f"{p}mlp.shared_expert.gate_proj.weight"] = {"shape": [shared_inter, hidden], "dtype": "BF16"}
            tensors[f"{p}mlp.shared_expert.up_proj.weight"] = {"shape": [shared_inter, hidden], "dtype": "BF16"}
            tensors[f"{p}mlp.shared_expert.down_proj.weight"] = {"shape": [hidden, shared_inter], "dtype": "BF16"}
            tensors[f"{p}mlp.experts.gate_up_proj"] = {"shape": [n_experts, 2 * moe_inter, hidden], "dtype": "BF16"}
            tensors[f"{p}mlp.experts.down_proj"] = {"shape": [n_experts, hidden, moe_inter], "dtype": "BF16"}
        else:
            tensors[f"{p}mlp.gate_proj.weight"] = {"shape": [inter, hidden], "dtype": "BF16"}
            tensors[f"{p}mlp.up_proj.weight"] = {"shape": [inter, hidden], "dtype": "BF16"}
            tensors[f"{p}mlp.down_proj.weight"] = {"shape": [hidden, inter], "dtype": "BF16"}
    (mdir / ".fitq_safetensors_headers.json").write_text(json.dumps({"tensors": tensors}), encoding="utf-8")
    return mdir


def _make_tiny_dense_model(
    root: Path,
    *,
    n_layers: int = 4,
    hidden: int = 32,
    inter: int = 64,
    vocab: int = 128,
    seed: int = 41,
) -> Path:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    mdir = root / f"tiny_qwen3_{n_layers}l"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
    )
    cfg.save_pretrained(mdir)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            if v.ndim == 1 and "norm" in k.lower():
                sd[k] = torch.ones(v.shape, dtype=torch.bfloat16).contiguous()
            elif "bias" in k.lower():
                sd[k] = torch.zeros(v.shape, dtype=torch.bfloat16).contiguous()
            else:
                sd[k] = (torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
        else:
            sd[k] = torch.zeros(v.shape, dtype=v.dtype).contiguous()
    save_file(sd, str(mdir / "model.safetensors"))
    return mdir


def _assert_hout_bit_exact(out_a: Path, out_b: Path, n_layers: int) -> None:
    man_a = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    man_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert man_a["files"] == man_b["files"]
    for l in range(n_layers):
        fn = f"layer{l:03d}.pt"
        da = torch.load(out_a / fn, map_location="cpu", weights_only=False)
        db = torch.load(out_b / fn, map_location="cpu", weights_only=False)
        assert set(da["dense"].keys()) == set(db["dense"].keys())
        for k in sorted(da["dense"]):
            assert torch.equal(da["dense"][k], db["dense"][k]), f"H_out mismatch on {fn}:{k}"


# ----------------------------------------------------------------------------------------------------
# Fix #1: Accurate Peak Scratch Disk & estimated_scratch_ratio_orig
# ----------------------------------------------------------------------------------------------------
def test_memory_dense_hout_matrix_sizing_and_scratch_ratio_orig(tmp_path: Path):
    """Wide Dense 2-sided is >= 2x orig (counting exact dense H_out upper-tri FP32), MoE is lower, --preset fast is < 0.7x orig."""
    # Wide Dense ~27B (Qwen3.8-27B geometry: 64L, D=5120, d_ff=17408)
    dense_dir = _make_header_only_model(
        tmp_path, name="qwen38_27b_hdr", n_layers=64, hidden=5120, inter=17408, is_moe=False,
    )
    # MoE ~35B (Qwen4-35B-A3B geometry: 40L, D=2048, 256 experts x 512)
    moe_dir = _make_header_only_model(
        tmp_path, name="qwen4_35b_a3b_hdr", n_layers=40, hidden=2048, inter=512,
        is_moe=True, n_experts=256, moe_inter=512, shared_inter=512,
    )

    info_d = automap.inspect_model(dense_dir)
    info_m = automap.inspect_model(moe_dir)

    # Exact upper-tri FP32 dense H_out per layer for 64L wide Dense (excluding onesided self_attn.v_proj):
    # 2 * triu(17408) [gate, up] + 3 * triu(5120) [q, o, down] + 1 * triu(1024) [k]
    triu = lambda d: (d * (d + 1) // 2) * 4
    expected_dense_per_layer = 2 * triu(17408) + 3 * triu(5120) + triu(1024)
    assert info_d["hout_dense_matrix_bytes"] == 64 * expected_dense_per_layer
    assert info_d["hout_dense_matrix_bytes"] / 1e9 > 85.0
    assert info_m["hout_dense_matrix_bytes"] / 1e9 < 5.0
    assert info_d["orig_model_bytes"] > 45e9
    assert info_m["orig_model_bytes"] > 60e9

    # 1. Wide Dense 2-sided (1 GPU, 2 GPUs legacy N*x, and 2 GPUs shared-reduce O(1)): >= 2.0x orig on 1 GPU;
    # legacy shared_hout_reduce=False adds 1x dense H_out matrix, whereas default shared_hout_reduce=True stays O(1)!
    est_d_1g = mem.estimate_conversion_resources(
        n_layers=info_d["n_layers"], hidden_size=info_d["hidden_size"],
        max_layer_params=info_d["max_layer_params"], max_linear_dim=info_d["max_linear_dim"],
        is_moe=False, quality="standard", calib_rows=128, seq_len=2048,
        total_params=info_d["total_params"],
        hout_dense_matrix_bytes=info_d["hout_dense_matrix_bytes"],
        orig_model_bytes=info_d["orig_model_bytes"], n_gpus=1,
    )
    est_d_2g_legacy = mem.estimate_conversion_resources(
        n_layers=info_d["n_layers"], hidden_size=info_d["hidden_size"],
        max_layer_params=info_d["max_layer_params"], max_linear_dim=info_d["max_linear_dim"],
        is_moe=False, quality="standard", calib_rows=128, seq_len=2048,
        total_params=info_d["total_params"],
        hout_dense_matrix_bytes=info_d["hout_dense_matrix_bytes"],
        orig_model_bytes=info_d["orig_model_bytes"], n_gpus=2, shared_hout_reduce=False,
    )
    est_d_2g = mem.estimate_conversion_resources(
        n_layers=info_d["n_layers"], hidden_size=info_d["hidden_size"],
        max_layer_params=info_d["max_layer_params"], max_linear_dim=info_d["max_linear_dim"],
        is_moe=False, quality="standard", calib_rows=128, seq_len=2048,
        total_params=info_d["total_params"],
        hout_dense_matrix_bytes=info_d["hout_dense_matrix_bytes"],
        orig_model_bytes=info_d["orig_model_bytes"], n_gpus=2,
    )
    assert est_d_1g["estimated_hout_matrix_gb"] > 85.0
    assert est_d_1g["estimated_scratch_ratio_orig"] >= 2.0
    assert est_d_2g_legacy["estimated_scratch_disk_gb"] - est_d_1g["estimated_scratch_disk_gb"] == pytest.approx(
        est_d_1g["estimated_hout_matrix_gb"], abs=0.5,
    )
    assert est_d_2g["shared_hout_reduce"] is True
    assert est_d_2g["estimated_scratch_disk_gb"] - est_d_1g["estimated_scratch_disk_gb"] < 15.0

    # 2. MoE 2-sided has dramatically lower ratio than wide Dense 2-sided
    est_m_1g = mem.estimate_conversion_resources(
        n_layers=info_m["n_layers"], hidden_size=info_m["hidden_size"],
        max_layer_params=info_m["max_layer_params"], max_linear_dim=info_m["max_linear_dim"],
        is_moe=True, quality="standard", calib_rows=128, seq_len=2048,
        total_params=info_m["total_params"],
        hout_dense_matrix_bytes=info_m["hout_dense_matrix_bytes"],
        orig_model_bytes=info_m["orig_model_bytes"], n_gpus=1,
    )
    assert est_m_1g["estimated_hout_matrix_gb"] < 5.0
    assert est_m_1g["estimated_scratch_ratio_orig"] < est_d_1g["estimated_scratch_ratio_orig"] * 0.5

    # 3. --preset fast (1-sided): 0 dense H_out matrix and < 0.7x orig on BOTH wide Dense and MoE!
    for info_x, is_m in ((info_d, False), (info_m, True)):
        est_fast = mem.estimate_conversion_resources(
            n_layers=info_x["n_layers"], hidden_size=info_x["hidden_size"],
            max_layer_params=info_x["max_layer_params"], max_linear_dim=info_x["max_linear_dim"],
            is_moe=is_m, quality="fast", calib_rows=128, seq_len=2048,
            total_params=info_x["total_params"],
            hout_dense_matrix_bytes=info_x["hout_dense_matrix_bytes"],
            orig_model_bytes=info_x["orig_model_bytes"], n_gpus=2,
        )
        assert est_fast["estimated_hout_matrix_gb"] == 0.0
        assert est_fast["estimated_scratch_ratio_orig"] < 0.7

    # 4. fitq plan --json & table expose estimated_scratch_disk_gb and estimated_scratch_ratio_orig cleanly
    p_args_bal = fq_plan.parser().parse_args([str(dense_dir), "--bpw", "4.0", "--preset", "balanced", "--json"])
    plan_bal = fq_plan.compute_plan(dense_dir, fq_plan.parse_targeting_options(p_args_bal))
    ce_bal = plan_bal["summary"]["conversion_resources"]
    assert ce_bal["estimated_scratch_ratio_orig"] >= 2.0
    assert ce_bal["estimated_scratch_disk_gb"] > 100.0
    tbl_bal = fq_plan.format_plan_table(plan_bal)
    assert "x orig)" in tbl_bal

    p_args_fast = fq_plan.parser().parse_args([str(dense_dir), "--bpw", "4.0", "--preset", "fast", "--json"])
    plan_fast = fq_plan.compute_plan(dense_dir, fq_plan.parse_targeting_options(p_args_fast))
    ce_fast = plan_fast["summary"]["conversion_resources"]
    assert ce_fast["estimated_hout_matrix_gb"] == 0.0
    assert ce_fast["estimated_scratch_ratio_orig"] < 0.7


# ----------------------------------------------------------------------------------------------------
# Fix #2: Crash-resume-safe per-layer shard unlink during hout.merge
# ----------------------------------------------------------------------------------------------------
def test_hout_merge_prune_shards_peak_files_bit_exact_and_crash_resume(tmp_path: Path, monkeypatch):
    """prune_shards=True bounds simultaneous layer files <= N*L+1, matches unpruned 0-bit, survives mid-merge crash, and rejects corrupt layers."""
    L, N_SHARDS = 4, 2
    N, S = 6, 16
    mdir = _make_tiny_dense_model(tmp_path, n_layers=L)
    g = torch.Generator().manual_seed(91)
    ids = torch.randint(4, 120, (N, S), generator=g, dtype=torch.int64)
    text_meta = {"text_id": "test_merge_prune", "ids_sha256": ids_sha256(ids), "rows": N}
    device = (
        "cuda:0"
        if (torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"))
        else "cpu"
    )

    # Build 2 real hout row-range shards [0:3) and [3:6)
    base_shards: list[Path] = []
    for si, (r0, r1) in enumerate(((0, 3), (3, 6))):
        sdir = tmp_path / f"base_shard_{si}"
        sub_ids = ids[r0:r1].contiguous()
        sub_text = dict(text_meta, rows=r1 - r0, base_ids_sha256=ids_sha256(sub_ids))
        arch = load_arch(mdir, device=device)
        fq_hout.build(
            arch, sub_ids, sdir, seed=7, text=sub_text, work_dir=tmp_path / f"base_work_{si}",
            row0=r0, experts="off", sums="ieee", log=lambda *_: None,
        )
        base_shards.append(sdir)

    # 1. Reference unpruned merge
    out_ref = tmp_path / "merged_ref"
    fq_hout.merge(base_shards, out_ref, ids, text_meta, seed=7, log=lambda *_: None, procs=1, prune_shards=False)
    for sd in base_shards:
        assert len(list(sd.glob("layer*.pt"))) == L

    # 2. Pruned merge: monitor peak simultaneous layer*.pt files across shards + out on every save & state write
    pruned_shards = [tmp_path / f"pruned_shard_{i}" for i in range(N_SHARDS)]
    for src, dst in zip(base_shards, pruned_shards):
        shutil.copytree(src, dst)
    out_pruned = tmp_path / "merged_pruned"
    peak_files = [0]
    fsync_seen = [0]
    orig_save = fq_hout_plan.atomic_hash_torch_save

    def _count_layer_files() -> int:
        tot = sum(len(list(sd.glob("layer*.pt"))) for sd in pruned_shards)
        if out_pruned.is_dir():
            tot += len(list(out_pruned.glob("layer*.pt")))
        return tot

    def _spy_save(obj, dst_path, *a, **kw):
        if kw.get("fsync"):
            fsync_seen[0] += 1
        res = orig_save(obj, dst_path, *a, **kw)
        peak_files[0] = max(peak_files[0], _count_layer_files())
        return res

    monkeypatch.setattr(fq_hout_plan, "atomic_hash_torch_save", _spy_save)
    fq_hout.merge(pruned_shards, out_pruned, ids, text_meta, seed=7, log=lambda *_: None, procs=1, prune_shards=True)

    assert fsync_seen[0] == L
    assert peak_files[0] <= N_SHARDS * L + 1, f"expected peak <= {N_SHARDS * L + 1}, got {peak_files[0]}"
    assert peak_files[0] == N_SHARDS * L + 1  # exactly N*L+1 at layer 0 before immediate unlink!
    for sd in pruned_shards:
        assert len(list(sd.glob("layer*.pt"))) == 0, f"expected all shard layers unlinked in {sd}"
        assert (sd / "manifest.json").is_file()
    assert not (out_pruned / ".merge_state.json").exists()
    _assert_hout_bit_exact(out_ref, out_pruned, L)

    # 3. Mid-merge crash-resume: inject crash after L // 2 layers committed & pruned, then resume!
    monkeypatch.setattr(fq_hout_plan, "atomic_hash_torch_save", orig_save)
    crash_shards = [tmp_path / f"crash_shard_{i}" for i in range(N_SHARDS)]
    for src, dst in zip(base_shards, crash_shards):
        shutil.copytree(src, dst)
    out_crash = tmp_path / "merged_crash"
    orig_json = fq_hout_plan._atomic_json
    crashed = [False]

    class _MidMergeCrash(RuntimeError):
        pass

    def _crash_halfway(path, doc, *a, **kw):
        res = orig_json(path, doc, *a, **kw)
        if (
            not crashed[0]
            and Path(path) == (out_crash / ".merge_state.json")
            and isinstance(doc, dict)
            and len(doc.get("merged") or {}) == L // 2
        ):
            crashed[0] = True
            raise _MidMergeCrash("injected mid-merge crash after L//2 layers")
        return res

    monkeypatch.setattr(fq_hout_plan, "_atomic_json", _crash_halfway)
    with pytest.raises(_MidMergeCrash):
        fq_hout.merge(crash_shards, out_crash, ids, text_meta, seed=7, log=lambda *_: None, procs=1, prune_shards=True)
    assert crashed[0] is True

    # Verify exact mid-crash disk state: L//2 merged layers present, their shards pruned, remaining L//2 shards intact!
    assert sorted(p.name for p in out_crash.glob("layer*.pt")) == ["layer000.pt", "layer001.pt"]
    for sd in crash_shards:
        assert sorted(p.name for p in sd.glob("layer*.pt")) == ["layer002.pt", "layer003.pt"]

    # Resume -> reuses verified layer000/layer001 without touching pruned shards, finishes layer002/layer003 0-bit exact!
    monkeypatch.setattr(fq_hout_plan, "_atomic_json", orig_json)
    fq_hout.merge(crash_shards, out_crash, ids, text_meta, seed=7, log=lambda *_: None, procs=1, prune_shards=True)
    for sd in crash_shards:
        assert len(list(sd.glob("layer*.pt"))) == 0
    assert not (out_crash / ".merge_state.json").exists()
    _assert_hout_bit_exact(out_ref, out_crash, L)

    # 4. Planted-fault control (RED): corrupted pre-merged layer with missing shards MUST fail loudly!
    bad_shards = [tmp_path / f"bad_shard_{i}" for i in range(N_SHARDS)]
    for src, dst in zip(base_shards, bad_shards):
        shutil.copytree(src, dst)
    out_bad = tmp_path / "merged_bad"
    out_bad.mkdir()
    (out_bad / "layer000.pt").write_bytes(b"corrupted-not-a-torch-file")
    for sd in bad_shards:
        (sd / "layer000.pt").unlink()
    with pytest.raises(fq_hout.HoutError, match="corrupted"):
        fq_hout.merge(bad_shards, out_bad, ids, text_meta, seed=7, log=lambda *_: None, procs=1, prune_shards=True)

    # 5. quantize._build_hout_waves_plan passes --prune-shards when keep_work=False (omits when True) & --mem-divisor on off
    wp_prune = fq_quantize._build_hout_waves_plan(
        work_dir=tmp_path / "qw", hout_dir=tmp_path / "qh", model_dir=mdir, effective_text_dir=tmp_path,
        gpus=["0", "1"], stage_device="cuda:0", threads=4, hout_row_chunk="off", hout_rows=16,
        n_est_rows=16, n_apps=L, seq_len=S, hidden_size=32, hc_mult=1, is_looped=False,
        model_settings=None, keep_work=False,
    )
    assert wp_prune is not None
    assert "--prune-shards" in wp_prune["merge_argv"]
    assert all("--mem-divisor" in sh["argv"] for sh in wp_prune["shards"])

    wp_keep = fq_quantize._build_hout_waves_plan(
        work_dir=tmp_path / "qw2", hout_dir=tmp_path / "qh2", model_dir=mdir, effective_text_dir=tmp_path,
        gpus=["0", "1"], stage_device="cuda:0", threads=4, hout_row_chunk="off", hout_rows=16,
        n_est_rows=16, n_apps=L, seq_len=S, hidden_size=32, hc_mult=1, is_looped=False,
        model_settings=None, keep_work=True,
    )
    assert wp_keep is not None
    assert "--prune-shards" not in wp_keep["merge_argv"]


# ----------------------------------------------------------------------------------------------------
# Fix #3: /dev/shm auto-routing for ephemeral hout activation/gradient chunks + zero leaks
# ----------------------------------------------------------------------------------------------------
def test_hout_shm_chunk_dir_auto_select_fallback_and_zero_leaks(tmp_path: Path, monkeypatch):
    """Auto-routes ephemeral hout x*.bin/g*.bin to /dev/shm when >=1.5x free + RAM margin, falls back when tight, never leaks."""
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    work_d = tmp_path / "work"
    work_d.mkdir()
    est_1gpu = 10 << 30  # 10 GiB per GPU

    # 1. Ample /dev/shm (20 GiB >= 1.5 * 10 GiB) & ample RAM (64 GiB) -> selects PID-tagged fitq-hout-* under shm_root
    sel_ok = fq_hout.select_shm_hout_chunk_dir(
        work_d, est_1gpu, n_gpus=1, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 20 << 30, avail_ram_fn=lambda: 64 << 30,
    )
    assert sel_ok is not None
    assert sel_ok.parent == fake_shm
    assert sel_ok.name.startswith(f"fitq-hout-{os.getpid()}-")

    # 2. Tight /dev/shm (12 GiB < 1.5 * 10 GiB) -> seamless disk fallback (None)
    sel_tight_shm = fq_hout.select_shm_hout_chunk_dir(
        work_d, est_1gpu, n_gpus=1, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 12 << 30, avail_ram_fn=lambda: 64 << 30,
    )
    assert sel_tight_shm is None

    # 3. Multi-GPU accounting: 2 GPUs x 10 GiB = 20 GiB -> needs >= 30 GiB free /dev/shm; 25 GiB falls back to disk!
    sel_2gpu_tight = fq_hout.select_shm_hout_chunk_dir(
        work_d, est_1gpu, n_gpus=2, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 25 << 30, avail_ram_fn=lambda: 128 << 30,
    )
    assert sel_2gpu_tight is None
    sel_2gpu_ok = fq_hout.select_shm_hout_chunk_dir(
        work_d, est_1gpu, n_gpus=2, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 32 << 30, avail_ram_fn=lambda: 128 << 30,
    )
    assert sel_2gpu_ok is not None and sel_2gpu_ok.parent == fake_shm

    # 4. Tight host RAM (16 GiB avail for 10 GiB -> only 6 GiB margin < 8 GiB) -> disk fallback (None)
    sel_tight_ram = fq_hout.select_shm_hout_chunk_dir(
        work_d, est_1gpu, n_gpus=1, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 64 << 30, avail_ram_fn=lambda: 16 << 30,
    )
    assert sel_tight_ram is None

    # 5. chunk_plan with --row-chunk off auto-routes to shm_root when ample, falls back to None when tight!
    arch_stub = types.SimpleNamespace(n_layers=8, W=64, D=64, dtype=torch.bfloat16, dev="cpu")
    a_off = types.SimpleNamespace(
        row_chunk="off", segment="1", chunk_mem_gib=None, chunk_dir=None,
        mem_divisor=2, work=str(work_d), out=str(tmp_path / "hout_out"), experts="off",
    )
    monkeypatch.setattr(fq_hout, "_mem_available", lambda: 64 << 30)
    rows_ok, cdir_ok = fq_hout.chunk_plan(
        a_off, arch_stub, n_rows=8, seq_len=128, log=lambda *_: None,
        shm_root=fake_shm, shm_free_bytes_fn=lambda _p: 32 << 30,
    )
    assert rows_ok is None
    assert cdir_ok is not None and cdir_ok.parent == fake_shm

    rows_fb, cdir_fb = fq_hout.chunk_plan(
        a_off, arch_stub, n_rows=8, seq_len=128, log=lambda *_: None,
        shm_root=fake_shm, shm_free_bytes_fn=lambda _p: 1024,
    )
    assert rows_fb is None
    assert cdir_fb is None

    # 6. End-to-end hout.build with auto-selected shm_dir: 0-bit parity, ZERO leaks on success AND on mid-run crash + resume!
    L, N, S = 3, 4, 16
    mdir = _make_tiny_dense_model(tmp_path, n_layers=L)
    g = torch.Generator().manual_seed(55)
    ids = torch.randint(4, 120, (N, S), generator=g, dtype=torch.int64)
    text_meta = {"text_id": "test_shm_hout", "ids_sha256": ids_sha256(ids), "rows": N}
    device = (
        "cuda:0"
        if (torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"))
        else "cpu"
    )

    out_disk = tmp_path / "hout_disk"
    fq_hout.build(
        load_arch(mdir, device=device), ids, out_disk, seed=5, text=text_meta,
        work_dir=tmp_path / "work_disk", experts="off", sums="ieee", log=lambda *_: None,
    )

    # Normal run routed to fake_shm -> zero leaked dirs after completion!
    shm_run_dir = fq_hout.select_shm_hout_chunk_dir(
        tmp_path / "work_shm", 1 << 20, n_gpus=1, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 32 << 30, avail_ram_fn=lambda: 64 << 30,
    )
    assert shm_run_dir is not None
    out_shm = tmp_path / "hout_shm"
    fq_hout.build(
        load_arch(mdir, device=device), ids, out_shm, seed=5, text=text_meta,
        work_dir=tmp_path / "work_shm", chunk_dir=shm_run_dir,
        experts="off", sums="ieee", log=lambda *_: None,
    )
    assert not shm_run_dir.exists(), f"leaked shm dir after normal completion: {shm_run_dir}"
    assert list(fake_shm.iterdir()) == []
    _assert_hout_bit_exact(out_disk, out_shm, L)

    # Mid-run crash during backward -> shm_dir cleaned up immediately in finally:, and resume succeeds 0-bit exact!
    work_c = tmp_path / "work_shm_crash"
    out_c = tmp_path / "hout_shm_crash"
    shm_c1 = fq_hout.select_shm_hout_chunk_dir(
        work_c, 1 << 20, n_gpus=1, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 32 << 30, avail_ram_fn=lambda: 64 << 30,
    )
    assert shm_c1 is not None
    orig_json = fq_hout._atomic_json
    crashed = [False]

    class _ShmCrash(RuntimeError):
        pass

    def _crash_in_bwd(path, doc, *a, **kw):
        res = orig_json(path, doc, *a, **kw)
        if not crashed[0] and Path(path) == (work_c / "state.json") and doc.get("phase") == "bwd" and doc.get("next") == 1:
            crashed[0] = True
            raise _ShmCrash("injected crash mid-backward with /dev/shm chunk_dir")
        return res

    monkeypatch.setattr(fq_hout, "_atomic_json", _crash_in_bwd)
    with pytest.raises(_ShmCrash):
        fq_hout.build(
            load_arch(mdir, device=device), ids, out_c, seed=5, text=text_meta,
            work_dir=work_c, chunk_dir=shm_c1, experts="off", sums="ieee", log=lambda *_: None,
        )
    assert crashed[0] is True
    assert not shm_c1.exists(), f"leaked shm dir after crash: {shm_c1}"
    assert list(fake_shm.iterdir()) == []

    # Resume with fresh shm dir -> cleanly restarts ephemeral pass and finishes 0-bit exact with 0 leaks!
    monkeypatch.setattr(fq_hout, "_atomic_json", orig_json)
    shm_c2 = fq_hout.select_shm_hout_chunk_dir(
        work_c, 1 << 20, n_gpus=1, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 32 << 30, avail_ram_fn=lambda: 64 << 30,
    )
    assert shm_c2 is not None
    fq_hout.build(
        load_arch(mdir, device=device), ids, out_c, seed=5, text=text_meta,
        work_dir=work_c, chunk_dir=shm_c2, experts="off", sums="ieee", log=lambda *_: None,
    )
    assert not shm_c2.exists(), f"leaked shm dir after resumed completion: {shm_c2}"
    assert list(fake_shm.iterdir()) == []
    _assert_hout_bit_exact(out_disk, out_c, L)
