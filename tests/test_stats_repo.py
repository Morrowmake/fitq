# SPDX-License-Identifier: Apache-2.0
"""Unit tests for per-model calibration statistics repositories and bit-exact lossless H_out packing."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors
import torch
from safetensors.torch import save_file

from fitq import quantize, stats_repo
from fitq.budget import automap, sens_clean, solver
from fitq.convert import hout_pack, sources as hout_sources
from fitq.convert.hout import HOUT_DENSE_TRIU_KEY, pack_dense_hout
from fitq.convert.hout_pack import (
    ENCODING_FP32_BLOCK_TRIU_U32,
    ENCODING_FP32_TRIU_U32,
    ENCODING_RAW,
    HOUT_SAFETENSORS_FORMAT,
    HoutPackError,
    canonical_tensor_sha256,
    export_hout_to_safetensors,
    is_bitwise_symmetric_fp32,
    load_hout_safetensors_layer,
    pack_hout_tensor,
    reconstructed_triu_sha256,
    unpack_hout_tensor,
)
from fitq.convert.hout_plan import BLK, _BLOCK_LAYOUT, pack_expert_blocks
from fitq.convert.sources import HoutSource, InputError, file_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_tiny_dense_model(model_dir: Path, *, n_layers: int = 2, d: int = 64, inter: int = 128, vocab: int = 256) -> dict[str, Any]:
    """Create a minimal header-valid Qwen2-like dense HF checkpoint directory on disk."""
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab_size": vocab}), encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|eos|>"}), encoding="utf-8")
    (model_dir / "chat_template.jinja").write_text("{{ messages | length }}", encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.zeros((vocab, d), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones((d,), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((vocab, d), dtype=torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones((d,), dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones((d,), dtype=torch.bfloat16)
        for proj, shape in (
            ("self_attn.q_proj.weight", (d, d)),
            ("self_attn.k_proj.weight", (d, d)),
            ("self_attn.v_proj.weight", (d, d)),
            ("self_attn.o_proj.weight", (d, d)),
            ("mlp.gate_proj.weight", (inter, d)),
            ("mlp.up_proj.weight", (inter, d)),
            ("mlp.down_proj.weight", (d, inter)),
        ):
            tensors[p + proj] = torch.zeros(shape, dtype=torch.bfloat16)
    save_file(tensors, str(model_dir / "model.safetensors"))
    return cfg


def _make_tiny_sensitivity(model_dir: Path, sens_dir: Path, *, rows: int = 8) -> tuple[Path, dict[str, Any]]:
    """Build a valid fitq-sensitivity/2 table matching every unit of the tiny 2-layer model."""
    info = automap.inspect_model(model_dir, fmt="2.0")
    units: dict[str, dict[str, float]] = {}
    for idx, u in enumerate(info["units"]):
        base = 1e-4 * float(idx + 1)
        units[u.uid] = {"fq3": base}
    if info.get("lm_head_unit") is not None:
        units["head"] = {"fq6": 5e-5}
    doc = {
        "schema": "fitq-sensitivity/2",
        "format": "fitq-sensitivity/2",
        "fitq_format": "2.0",
        "method": "fisher_1bwd",
        "model": str(model_dir.resolve()),
        "rows": rows,
        "seq_len": 64,
        "probes": 2,
        "seed": 0,
        "ref_spec": "fq3_eq",
        "ref_width": "fq3",
        "specs": ["fq3_eq"],
        "aggregation": "session_kl",
        "domain_weighting": "session",
        "expert_accum_mode": "incoherent",
        "within_layer_mode": "direct_fisher",
        "n_layers": int(info["n_layers"]),
        "n_experts": 0,
        "domains": ["code", "chat"],
        "domain_scored_tokens": {"code": 200, "chat": 200},
        "units": units,
        "domain_units": {"code": units, "chat": units},
    }
    sens_dir.mkdir(parents=True, exist_ok=True)
    sp = sens_dir / "sensitivity.json"
    sp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sp, doc


def _make_tiny_calib_dir(calib_dir: Path, model_dir: Path, *, rows: int = 8, seq_len: int = 32) -> Path:
    calib_dir.mkdir(parents=True, exist_ok=True)
    ids = torch.arange(rows * seq_len, dtype=torch.int64).reshape(rows, seq_len) % 200
    vm = torch.ones((rows, seq_len), dtype=torch.bool)
    km = torch.ones((rows, seq_len), dtype=torch.bool)
    km[:, :4] = False
    torch.save(ids, calib_dir / "tokens.pt")
    torch.save(vm, calib_dir / "valid_mask.pt")
    torch.save(km, calib_dir / "kl_mask.pt")
    ids_sha = __import__("hashlib").sha256(ids.numpy().tobytes()).hexdigest()
    vm_sha = __import__("hashlib").sha256(vm.numpy().tobytes()).hexdigest()
    km_sha = __import__("hashlib").sha256(km.numpy().tobytes()).hexdigest()
    man = {
        "format": "fitq-calib-ingest/1",
        "text_id": f"ingest_{ids_sha[:16]}",
        "pack_mode": "single-doc",
        "rows": rows,
        "base_rows": rows,
        "seq_len": seq_len,
        "row_lengths": [seq_len] * rows,
        "row_categories": ["code" if r % 2 == 0 else "chat" for r in range(rows)],
        "row_ids": [f"cal_row_{r:03d}" for r in range(rows)],
        "row_doc_ids": [f"doc_{r:03d}" for r in range(rows)],
        "row_is_unbroken": [True] * rows,
        "tokenizer": {
            "vocab_size": 256,
            "eos_token_id": 2,
            "bos_token_id": None,
            "files_sha256": {
                "tokenizer.json": file_sha256(model_dir / "tokenizer.json"),
                "tokenizer_config.json": file_sha256(model_dir / "tokenizer_config.json"),
                "chat_template.jinja": file_sha256(model_dir / "chat_template.jinja"),
            },
        },
        "files": {
            "tokens.pt": {"rows": rows, "seq_len": seq_len, "ids_sha256": ids_sha},
            "valid_mask.pt": {"rows": rows, "seq_len": seq_len, "mask_sha256": vm_sha},
            "kl_mask.pt": {"rows": rows, "seq_len": seq_len, "mask_sha256": km_sha},
        },
    }
    (calib_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return calib_dir


def _make_tiny_pt_hout(
    hout_dir: Path,
    model_dir: Path,
    *,
    n_layers: int = 2,
    d: int = 64,
    include_mtp: bool = True,
    prepack_layer0: bool = True,
) -> tuple[Path, dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Create a valid legacy .pt H_out directory with symmetric, asymmetric, signed-zero, and rectangular tensors."""
    hout_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(1234)
    originals: dict[str, dict[str, torch.Tensor]] = {}
    files_sha: dict[str, str] = {}

    for l in range(n_layers):
        a = torch.randn((d, d), generator=rng, dtype=torch.float32)
        sym = ((a + a.T) * 0.5).contiguous()
        # Force exact bitwise symmetry on sym
        sym_u32 = sym.numpy().view(np.uint32).copy()
        tril_r, tril_c = np.tril_indices(d, k=-1)
        sym_u32[tril_r, tril_c] = sym_u32[tril_c, tril_r]
        sym = torch.from_numpy(sym_u32.view(np.float32)).contiguous()

        # Signed-zero asymmetric matrix: numerically equal, bitwise unequal (+0.0 vs -0.0)!
        sz = sym.clone()
        sz_u32 = sz.numpy().view(np.uint32)
        sz_u32[0, 1] = np.uint32(0x00000000)  # +0.0
        sz_u32[1, 0] = np.uint32(0x80000000)  # -0.0

        asym = torch.randn((d, d), generator=rng, dtype=torch.float32)
        asym[0, 1] = 1.25
        asym[1, 0] = -3.5

        rect = torch.randn((d, d // 2), generator=rng, dtype=torch.float32)

        originals[f"layer{l:03d}"] = {
            "self_attn.q_proj": sym.clone(),
            "self_attn.k_proj": sz.clone(),
            "self_attn.v_proj": asym.clone(),
            "mlp.down_proj": rect.clone(),
        }
        if l == 0 and prepack_layer0:
            # Already-packed dense_triu for sym only, raw for others
            packed_sym, triu_dims = pack_dense_hout({"self_attn.q_proj": sym})
            rec = {
                "dense": {
                    "self_attn.q_proj": packed_sym["self_attn.q_proj"],
                    "self_attn.k_proj": sz,
                    "self_attn.v_proj": asym,
                    "mlp.down_proj": rect,
                },
                HOUT_DENSE_TRIU_KEY: triu_dims,
            }
        else:
            rec = {"dense": dict(originals[f"layer{l:03d}"])}
        fp = hout_dir / f"layer{l:03d}.pt"
        torch.save(rec, fp)
        files_sha[fp.name] = file_sha256(fp)

    if include_mtp:
        m_raw = torch.randn((d, d), generator=rng, dtype=torch.float32)
        m_sym = (m_raw @ m_raw.T).contiguous()
        m_u32 = m_sym.numpy().view(np.uint32).copy()
        tril_r, tril_c = np.tril_indices(d, k=-1)
        m_u32[tril_r, tril_c] = m_u32[tril_c, tril_r]
        m_sym = torch.from_numpy(m_u32.view(np.float32)).contiguous()
        originals["mtp"] = {"layers.0.self_attn.q_proj": m_sym.clone()}
        fp_m = hout_dir / "mtp.pt"
        torch.save({"dense": {"layers.0.self_attn.q_proj": m_sym}}, fp_m)
        files_sha[fp_m.name] = file_sha256(fp_m)

    model_id = {
        "config_sha256": file_sha256(model_dir / "config.json"),
        "model_type": "qwen2",
        "layers": n_layers,
        "hidden": d,
    }
    text_rec = {"text_id": "ingest_demo", "ids_sha256": "a" * 64, "rows": 8, "base_ids_sha256": "a" * 64}
    man = {
        "builder": "fitq.convert.hout",
        "version": 2,
        "model": model_id,
        "text": text_rec,
        "rows": 8,
        "seq_len": 32,
        "seed": 0,
        "rows_sha256": "a" * 64,
        "arith": {"experts": "off", "sums": "split"},
        "labels": {"trunk": "1-draw", "mtp": "1-draw" if include_mtp else None},
        "files": files_sha,
    }
    (hout_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return hout_dir, originals, man


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_hout_finite_validation_rejects_non_finite_value_in_last_chunk(monkeypatch, value):
    monkeypatch.setattr(hout_pack, "_FINITE_CHECK_CHUNK_ELEMS", 8)
    matrix = torch.ones((5, 5), dtype=torch.float32)
    stored, meta = pack_hout_tensor(matrix, name="test")
    assert torch.equal(unpack_hout_tensor(stored, meta, name="test"), matrix)
    matrix[-1, -1] = value
    with pytest.raises(HoutPackError, match="test: non-finite value"):
        pack_hout_tensor(matrix, name="test")


def test_hout_lossless_packing_symmetry_signed_zero_asymmetric_rect_already_packed_and_nonfinite():
    n = 32
    rng = torch.Generator().manual_seed(7)
    base = torch.randn((n, n), generator=rng, dtype=torch.float32)
    sym_u32 = base.numpy().view(np.uint32).copy()
    tril_r, tril_c = np.tril_indices(n, k=-1)
    sym_u32[tril_r, tril_c] = sym_u32[tril_c, tril_r]
    # Also plant matching -0.0 on BOTH (2, 5) and (5, 2) -> bit-exact symmetric!
    sym_u32[2, 5] = np.uint32(0x80000000)
    sym_u32[5, 2] = np.uint32(0x80000000)
    sym = torch.from_numpy(sym_u32.view(np.float32)).contiguous()

    # 1. Exact bitwise symmetric FP32 -> packed to n*(n+1)//2 (~halves size), bit-exact round-trip
    assert is_bitwise_symmetric_fp32(sym) is True
    packed, meta = pack_hout_tensor(sym, name="dense.sym")
    assert meta["encoding"] == ENCODING_FP32_TRIU_U32
    assert meta["logical_shape"] == [n, n]
    assert meta["stored_shape"] == [n * (n + 1) // 2]
    assert packed.numel() == n * (n + 1) // 2
    assert packed.numel() * 4 < sym.numel() * 4 * 0.55
    assert meta["reconstructed_sha256"] == canonical_tensor_sha256(sym)
    assert reconstructed_triu_sha256(packed, n) == canonical_tensor_sha256(sym)
    strided = torch.empty(packed.numel() * 2, dtype=packed.dtype)[::2]
    strided.copy_(packed)
    assert reconstructed_triu_sha256(strided, n) == meta["reconstructed_sha256"]
    strided[-1] = strided[-1] + 1
    assert reconstructed_triu_sha256(strided, n) != meta["reconstructed_sha256"]
    recon = unpack_hout_tensor(packed, meta, name="dense.sym", verify=True)
    assert np.array_equal(recon.numpy().view(np.uint32), sym.numpy().view(np.uint32))

    # 2. Signed-zero mismatch (+0.0 vs -0.0) -> MUST NOT pack, stays raw, preserves bit patterns!
    sz = sym.clone()
    sz_u32 = sz.numpy().view(np.uint32)
    sz_u32[0, 3] = np.uint32(0x00000000)  # +0.0
    sz_u32[3, 0] = np.uint32(0x80000000)  # -0.0
    assert torch.equal(sz, sz.T)  # numeric equality misses signed zero!
    assert is_bitwise_symmetric_fp32(sz) is False
    sz_stored, sz_meta = pack_hout_tensor(sz, name="dense.signed_zero")
    assert sz_meta["encoding"] == ENCODING_RAW
    assert sz_meta["stored_shape"] == [n, n]
    sz_recon = unpack_hout_tensor(sz_stored, sz_meta, name="dense.signed_zero", verify=True)
    assert np.array_equal(sz_recon.numpy().view(np.uint32), sz.numpy().view(np.uint32))
    assert sz_recon.numpy().view(np.uint32)[0, 3] == np.uint32(0x00000000)
    assert sz_recon.numpy().view(np.uint32)[3, 0] == np.uint32(0x80000000)

    # 3. General asymmetric square stays raw
    asym = torch.randn((n, n), generator=rng, dtype=torch.float32)
    asym[0, 1] = 2.0
    asym[1, 0] = -2.0
    assert is_bitwise_symmetric_fp32(asym) is False
    a_stored, a_meta = pack_hout_tensor(asym, name="dense.asym")
    assert a_meta["encoding"] == ENCODING_RAW
    assert a_meta["stored_shape"] == [n, n]
    assert torch.equal(unpack_hout_tensor(a_stored, a_meta, verify=True), asym)

    # 4. Rectangular stays raw
    rect = torch.randn((16, 24), generator=rng, dtype=torch.float32)
    r_stored, r_meta = pack_hout_tensor(rect, name="dense.rect")
    assert r_meta["encoding"] == ENCODING_RAW
    assert r_meta["stored_shape"] == [16, 24]
    assert torch.equal(unpack_hout_tensor(r_stored, r_meta, verify=True), rect)

    # 5. Already-packed input stays intact (NEVER double-halved!)
    repacked, remeta = pack_hout_tensor(packed, name="dense.already_packed", already_triu_dim=n)
    assert remeta["encoding"] == ENCODING_FP32_TRIU_U32
    assert remeta["logical_shape"] == [n, n]
    assert remeta["stored_shape"] == [n * (n + 1) // 2]
    assert remeta["stored_sha256"] == meta["stored_sha256"]
    assert remeta["reconstructed_sha256"] == meta["reconstructed_sha256"]
    assert np.array_equal(repacked.numpy().view(np.uint32), packed.numpy().view(np.uint32))

    # 6. Expert blocks (symmetric packed, already-packed preserved, signed-zero asymmetric raw)
    eb = torch.randn((2, 1, BLK, BLK), generator=rng, dtype=torch.float32)
    eb_u32 = eb.numpy().view(np.uint32).copy()
    bt_r, bt_c = np.tril_indices(BLK, k=-1)
    eb_u32[..., bt_r, bt_c] = eb_u32[..., bt_c, bt_r]
    eb_sym = torch.from_numpy(eb_u32.view(np.float32)).contiguous()
    eb_packed, eb_meta = pack_hout_tensor(eb_sym, name="experts.Rd", is_expert_block=True)
    assert eb_meta["encoding"] == ENCODING_FP32_BLOCK_TRIU_U32
    assert eb_meta["stored_shape"] == [2, 1, BLK * (BLK + 1) // 2]
    eb_recon = unpack_hout_tensor(eb_packed, eb_meta, name="experts.Rd", verify=True)
    assert np.array_equal(eb_recon.numpy().view(np.uint32), eb_sym.numpy().view(np.uint32))

    # Already-packed expert block via FITQ's pack_expert_blocks is never double-halved
    fitq_eb = pack_expert_blocks({
        "Rg": eb_sym, "Ru": eb_sym, "Rd": eb_sym, "Ad": eb_sym[0],
        "gsum": torch.ones(2, dtype=torch.float64), "n": torch.ones(2, dtype=torch.long), "ntok": 10,
    })
    eb_re, eb_re_meta = pack_hout_tensor(
        fitq_eb["Rd"], name="experts.Rd", already_block_shape=fitq_eb["block_triu_v1"]["Rd"],
    )
    assert eb_re_meta["stored_shape"] == [2, 1, BLK * (BLK + 1) // 2]
    assert eb_re_meta["reconstructed_sha256"] == canonical_tensor_sha256(eb_sym)

    # 7. Non-finite values (NaN, +Inf, -Inf) rejected loudly
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_mat = sym.clone()
        bad_mat[0, 0] = bad_val
        with pytest.raises(HoutPackError, match="non-finite"):
            pack_hout_tensor(bad_mat, name="dense.bad")
        bad_packed = packed.clone()
        bad_packed[0] = bad_val
        with pytest.raises(HoutPackError, match="non-finite"):
            pack_hout_tensor(bad_packed, name="dense.bad_packed", already_triu_dim=n)


def test_stats_repo_export_and_standalone_root_only_load_no_hout_no_silent_mode_change(tmp_path: Path):
    model_dir = tmp_path / "local_private_model_dir"
    _make_tiny_dense_model(model_dir)
    orig_sens_dir = tmp_path / "orig_sens"
    sp, _ = _make_tiny_sensitivity(model_dir, orig_sens_dir, rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib", model_dir, rows=8, seq_len=32)

    stats_dir = tmp_path / "exported_stats_root_only"
    exp = stats_repo.export_stats_repo(
        sp,
        stats_dir,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        model_revision="abc123def456",
        panel_repo="example-org/fitq-panel-v1",
        panel_revision="fedcba987654",
        calib_dir=calib_dir,
        include_hout=False,
    )
    assert exp["hout_dir"] is None

    # 1. Root layout invariant: ONLY sensitivity.json sits at root!
    root_jsons = sorted(f.name for f in stats_dir.glob("*.json"))
    assert root_jsons == ["sensitivity.json"]
    assert (stats_dir / "meta" / "recipe.json").is_file()
    assert (stats_dir / "meta" / "fisher_rows.json").is_file()
    assert not (stats_dir / "hout").exists()

    # Local filesystem path sanitized to public model_repo
    san_sens = json.loads((stats_dir / "sensitivity.json").read_text(encoding="utf-8"))
    assert san_sens["model"] == "example-org/tiny-model-bf16"
    assert str(tmp_path) not in (stats_dir / "sensitivity.json").read_text(encoding="utf-8")

    # 2. Root JSON scanner does not choke on meta/recipe.json or meta/fisher_rows.json
    assert automap._collect_sensitivity_files(stats_dir) == [stats_dir / "sensitivity.json"]

    # 3. Exact identical allocator outputs vs original local sensitivity.json
    gen_orig = automap.generate(model_dir, bpw=4.0, alloc="sensitivity", sensitivity_dir=orig_sens_dir)
    gen_stats = automap.generate(model_dir, bpw=4.0, alloc="sensitivity", sensitivity_dir=stats_dir)
    assert gen_stats["width_map"] == gen_orig["width_map"]
    assert gen_stats["summary"]["final_bpw"] == gen_orig["summary"]["final_bpw"]
    assert gen_stats["summary"]["code_shares"] == gen_orig["summary"]["code_shares"]

    # 4. Standalone load in quantize plan: ZERO silent mode change (stays twosided and schedules local hout!)
    ns = quantize.parser().parse_args([
        str(model_dir),
        str(tmp_path / "out_q"),
        "--bpw", "4.0",
        "--sensitivity", str(stats_dir),
        "--calib", str(calib_dir),
        "--device", "cpu",
        "--dry-run",
    ])
    plan = quantize.build_plan(ns)
    stage_names = [s["name"] for s in plan["stages"]]
    assert "sensitivity" not in stage_names, "precomputed --sensitivity must skip sensitivity stage"
    assert "hout" in stage_names, "absent hout/ must schedule local hout rather than silently changing rounding mode"
    conv = next(s for s in plan["stages"] if s["name"] == "convert")
    assert conv["argv"][conv["argv"].index("--rounding") + 1] == "twosided"

    # 5. Explicitly passing root-only stats repo as --hout MUST fail closed (no silent onesided fallback!)
    ns_bad_hout = quantize.parser().parse_args([
        str(model_dir),
        str(tmp_path / "out_q2"),
        "--bpw", "4.0",
        "--sensitivity", str(stats_dir),
        "--hout", str(stats_dir),
        "--calib", str(calib_dir),
        "--device", "cpu",
        "--dry-run",
    ])
    with pytest.raises(quantize.QuantizeError, match="H_out required"):
        quantize.build_plan(ns_bad_hout)

    with pytest.raises(InputError, match="H_out required"):
        HoutSource(stats_dir, legacy=False)

    # 6. Deleting root sensitivity.json does NOT cause _collect_sensitivity_files to pick up meta/*.json
    (stats_dir / "sensitivity.json").unlink()
    assert automap._collect_sensitivity_files(stats_dir) == []


@pytest.mark.parametrize("layout", ["view", "parent", "alias", "inside", "ancestor"])
def test_stats_export_refuses_overlapping_prepared_paths(tmp_path: Path, monkeypatch, layout: str):
    model = tmp_path / "model"
    _make_tiny_dense_model(model)
    sp, _ = _make_tiny_sensitivity(model, tmp_path / "sens")
    calib = _make_tiny_calib_dir(tmp_path / "calib", model, rows=8, seq_len=32)
    opts = dict(model_repo="org/tiny", model_dir=model, calib_dir=calib, include_hout=False)
    repo = tmp_path / "repo"
    stats_repo.export_stats_repo(sp, repo, prepared_render_id="view", **opts)
    view = repo / "prepared" / "view"
    src, dest = view, repo
    if layout == "parent":
        src = view.parent
    elif layout == "alias":
        src = tmp_path / "view"
        src.symlink_to(view, target_is_directory=True)
    elif layout == "inside":
        dest = view / "nested"
    elif layout == "ancestor":
        src = view / "view"
        src.mkdir()
        for path in view.iterdir():
            if path.is_file():
                shutil.copyfile(path, src / path.name)

    # Make even a premature rewrite of the root sensitivity file observable.
    with (repo / "sensitivity.json").open("ab") as f:
        f.write(b"\n")

    def snapshot():
        return {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}

    before = snapshot()
    with monkeypatch.context() as mp:
        if layout == "inside":
            # Avoid recursive copying on an implementation without the guard.
            mp.setattr(shutil, "copytree", lambda *a, **kw: pytest.fail("started recursive copy"))
        with pytest.raises(stats_repo.StatsRepoError, match="overlap"):
            stats_repo.export_stats_repo(sp, dest, prepared_dir=src, **opts)
    assert snapshot() == before
    assert not (view / "nested").exists()

    retry = tmp_path / "retry"
    stats_repo.export_stats_repo(sp, retry, prepared_dir=src, **opts)
    assert stats_repo.verify_stats_repo(retry, model_dir=model, require_prepared=True)["prepared_manifest"]["rows"] == 8
    assert snapshot() == before


def test_full_stats_repo_with_hout_prepared_reexport_hf_mock_and_refusals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    model_dir = tmp_path / "model"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    orig_sens_dir = tmp_path / "orig_sens"
    sp, _ = _make_tiny_sensitivity(model_dir, orig_sens_dir, rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib", model_dir, rows=8, seq_len=32)
    pt_hout_dir, originals, pt_man = _make_tiny_pt_hout(
        tmp_path / "pt_hout", model_dir, n_layers=2, d=64, include_mtp=True, prepack_layer0=True,
    )

    stats_dir = tmp_path / "full_stats_repo"
    exp = stats_repo.export_stats_repo(
        sp,
        stats_dir,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        model_revision="rev111",
        panel_repo="example-org/fitq-panel-v1",
        panel_revision="rev222",
        calib_dir=calib_dir,
        prepared_render_id="tiny_view",
        hout_dir=pt_hout_dir,
        include_hout=True,
    )
    assert exp["hout_dir"] == str(stats_dir / "hout")
    assert exp["prepared_dir"] == str(stats_dir / "prepared" / "tiny_view")
    assert (stats_dir / "hout" / "layer-000.safetensors").is_file()
    assert (stats_dir / "hout" / "layer-001.safetensors").is_file()
    assert (stats_dir / "hout" / "mtp.safetensors").is_file()

    # 1. Full verification including exact bit-level tensor reconstruction
    ver = stats_repo.verify_stats_repo(
        stats_dir,
        model_dir=model_dir,
        model_repo="example-org/tiny-model-bf16",
        require_hout=True,
        verify_hout_tensors=True,
    )
    assert ver["hout_available"] is True
    assert ver["prepared_manifest"]["rows"] == 8

    # 2. HoutSource loads directly from stats_dir root OR stats_dir/hout with bit-exact equality
    expect = {
        "model": pt_man["model"],
        "text": pt_man["text"],
        "seed": pt_man["seed"],
        "arith": pt_man["arith"],
    }
    hsrc = HoutSource(stats_dir, legacy=False, expect=expect)
    assert hsrc.is_safetensors is True
    hsrc.verify_available([0, 1], need_mtp=True)
    assert hsrc.layer_dense_keys(0) == set(originals["layer000"].keys())
    assert hsrc.layer_dense_shapes(0)["self_attn.q_proj"] == (64, 64)
    assert hsrc.layer_dense_shapes(0)["mlp.down_proj"] == (64, 32)
    sub0 = hsrc.layer_dense_subset(0, {"self_attn.q_proj", "self_attn.k_proj"})
    assert np.array_equal(sub0["self_attn.q_proj"].numpy().view(np.uint32), originals["layer000"]["self_attn.q_proj"].numpy().view(np.uint32))
    assert np.array_equal(sub0["self_attn.k_proj"].numpy().view(np.uint32), originals["layer000"]["self_attn.k_proj"].numpy().view(np.uint32))
    for l in (0, 1):
        loaded = hsrc.layer(l)
        for k, orig_t in originals[f"layer{l:03d}"].items():
            assert np.array_equal(loaded["dense"][k].numpy().view(np.uint32), orig_t.numpy().view(np.uint32))
    mtp_loaded = hsrc.mtp()
    assert np.array_equal(
        mtp_loaded["dense"]["layers.0.self_attn.q_proj"].numpy().view(np.uint32),
        originals["mtp"]["layers.0.self_attn.q_proj"].numpy().view(np.uint32),
    )
    hsrc.close()

    # 3. Re-exporting already-packed safetensors hout/ never double-halves any matrix!
    reexp_hout = tmp_path / "reexported_hout"
    re_res = export_hout_to_safetensors(stats_dir / "hout", reexp_hout, recipe_id=exp["recipe_id"])
    f0 = re_res["manifest"]["files"]["layer-000.safetensors"]["tensors"]
    assert f0["dense.self_attn.q_proj"]["encoding"] == ENCODING_FP32_TRIU_U32
    assert f0["dense.self_attn.q_proj"]["stored_shape"] == [64 * 65 // 2]
    assert f0["dense.self_attn.k_proj"]["encoding"] == ENCODING_RAW
    assert f0["dense.self_attn.k_proj"]["stored_shape"] == [64, 64]
    re_loaded0 = load_hout_safetensors_layer(
        reexp_hout / "layer-000.safetensors", re_res["manifest"]["files"]["layer-000.safetensors"], unpack=True, verify=True,
    )
    assert np.array_equal(
        re_loaded0["dense"]["self_attn.q_proj"].numpy().view(np.uint32),
        originals["layer000"]["self_attn.q_proj"].numpy().view(np.uint32),
    )

    # 4. Offline mock HF stats repo: standalone root-only NEVER downloads hout/; full download pulls hout/
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    all_rel = sorted(p.relative_to(stats_dir).as_posix() for p in stats_dir.rglob("*") if p.is_file())
    dl_log: list[str] = []

    def fake_list(repo_id: str, *, revision: str | None = None):
        return all_rel, "cafebabe0001"

    def fake_dl(repo_id: str, filename: str, *, revision: str | None = None, local_files_only: bool = False, cache_dir=None):
        dl_log.append(filename)
        return stats_dir / filename

    monkeypatch.setattr(stats_repo, "list_hf_stats_files", fake_list)
    monkeypatch.setattr(stats_repo, "download_hf_stats_file", fake_dl)

    hf_cache = tmp_path / "hf_stats_cache"
    res_hf_root = stats_repo.load_stats_repo(
        "example-org/tiny-model-fitq-stats-r1@v1",
        model_dir=model_dir,
        include_hout=False,
        cache_dir=hf_cache,
    )
    assert res_hf_root["hout_available"] is False
    assert not any(f.startswith("hout/") for f in dl_log), f"root-only load must not download hout/: {dl_log}"

    dl_log.clear()
    res_hf_full = stats_repo.load_stats_repo(
        "example-org/tiny-model-fitq-stats-r1@v1",
        model_dir=model_dir,
        include_hout=True,
        verify_hout_tensors=True,
        cache_dir=hf_cache,
    )
    assert res_hf_full["hout_available"] is True
    assert "hout/manifest.json" in dl_log and "hout/layer-000.safetensors" in dl_log

    # 5. Refusal tests: changed model, changed tokenizer, corrupt files, missing layer, extra root JSON
    # 5a. Changed model config.json
    model_changed = tmp_path / "model_changed"
    _make_tiny_dense_model(model_changed, n_layers=2, d=64, inter=128)
    cfg_m = json.loads((model_changed / "config.json").read_text(encoding="utf-8"))
    cfg_m["rms_norm_eps"] = 1e-5
    (model_changed / "config.json").write_text(json.dumps(cfg_m, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(stats_repo.StatsRepoError, match="config.json changed"):
        stats_repo.verify_stats_repo(stats_dir, model_dir=model_changed)
    with pytest.raises(automap.AutoMapError, match="config.json changed"):
        automap.generate(model_changed, bpw=4.0, alloc="sensitivity", sensitivity_dir=stats_dir)

    # 5b. Changed tokenizer file
    tok_changed = tmp_path / "model_tok_changed"
    _make_tiny_dense_model(tok_changed, n_layers=2, d=64, inter=128)
    (tok_changed / "chat_template.jinja").write_text("{{ messages | reverse | list }}", encoding="utf-8")
    with pytest.raises(stats_repo.StatsRepoError, match="tokenizer file 'chat_template.jinja' changed"):
        stats_repo.verify_stats_repo(stats_dir, model_dir=tok_changed)

    # 5c. Corrupt H_out shard file (flip 1 byte)
    corrupt_hout_repo = tmp_path / "corrupt_hout_repo"
    shutil.copytree(stats_dir, corrupt_hout_repo)
    target_shard = corrupt_hout_repo / "hout" / "layer-000.safetensors"
    raw_b = bytearray(target_shard.read_bytes())
    raw_b[-1] ^= 0xFF
    target_shard.write_bytes(bytes(raw_b))
    with pytest.raises(stats_repo.StatsRepoError, match="SHA-256 mismatch"):
        stats_repo.verify_stats_repo(corrupt_hout_repo, model_dir=model_dir, require_hout=True)
    with pytest.raises(InputError, match="SHA-256 mismatch|sha256 differs"):
        HoutSource(corrupt_hout_repo, legacy=False)

    # 5d. Missing H_out layer file
    missing_layer_repo = tmp_path / "missing_layer_repo"
    shutil.copytree(stats_dir, missing_layer_repo)
    (missing_layer_repo / "hout" / "layer-001.safetensors").unlink()
    with pytest.raises(stats_repo.StatsRepoError, match="missing H_out shard"):
        stats_repo.verify_stats_repo(missing_layer_repo, model_dir=model_dir, require_hout=True)
    with pytest.raises(InputError, match="missing"):
        hs_miss = HoutSource(missing_layer_repo / "hout", legacy=False)
        hs_miss.verify_available([0, 1])

    # 5e. Corrupt prepared view file
    corrupt_prep_repo = tmp_path / "corrupt_prep_repo"
    shutil.copytree(stats_dir, corrupt_prep_repo)
    prep_st = corrupt_prep_repo / "prepared" / "tiny_view" / "tokens-00000.safetensors"
    pb = bytearray(prep_st.read_bytes())
    pb[-1] ^= 0x01
    prep_st.write_bytes(bytes(pb))
    with pytest.raises(stats_repo.StatsRepoError, match="SHA-256 mismatch"):
        stats_repo.verify_stats_repo(corrupt_prep_repo, model_dir=model_dir)

    # 5f. Corrupt root sensitivity.json
    corrupt_sens_repo = tmp_path / "corrupt_sens_repo"
    shutil.copytree(stats_dir, corrupt_sens_repo)
    (corrupt_sens_repo / "sensitivity.json").write_text('{"units": {}}\n', encoding="utf-8")
    with pytest.raises(stats_repo.StatsRepoError, match="SHA-256 mismatch"):
        stats_repo.verify_stats_repo(corrupt_sens_repo, model_dir=model_dir)

    # 5g. Unexpected extra JSON at root
    extra_json_repo = tmp_path / "extra_json_repo"
    shutil.copytree(stats_dir, extra_json_repo)
    (extra_json_repo / "manifest.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(stats_repo.StatsRepoError, match="unexpected root JSON"):
        stats_repo.verify_stats_repo(extra_json_repo, model_dir=model_dir)

    # 6. CLI smoke: fitq stats export / verify / info
    cli_out = tmp_path / "cli_stats"
    assert stats_repo.main([
        "export",
        "--sensitivity", str(sp),
        "--out", str(cli_out),
        "--model-repo", "example-org/tiny-model-bf16",
        "--model", str(model_dir),
        "--calib", str(calib_dir),
        "--hout", str(pt_hout_dir),
    ]) == 0
    assert stats_repo.main(["verify", str(cli_out), "--model", str(model_dir), "--require-hout", "--verify-tensors", "--json"]) == 0
    assert stats_repo.main(["info", str(cli_out), "--json"]) == 0


def _make_sym_fp32(shape: tuple[int, ...], rng: torch.Generator) -> torch.Tensor:
    raw = torch.randn(shape, generator=rng, dtype=torch.float32)
    u32 = raw.numpy().view(np.uint32).copy()
    b = shape[-1]
    tr, tc = np.tril_indices(b, k=-1)
    u32[..., tr, tc] = u32[..., tc, tr]
    return torch.from_numpy(u32.view(np.float32)).contiguous()


def test_moe_pt_hout_roundtrip_0d_ntok_mtp_packed_dense_and_single_pass_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Full MoE .pt (0-D experts.ntok + expert blocks) -> safetensors -> HoutSource, mtp(packed_dense=True), and 1x SHA/safe_open."""
    model_dir = tmp_path / "moe_model"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    rng = torch.Generator().manual_seed(99)
    pt_dir = tmp_path / "moe_pt_hout"
    pt_dir.mkdir(parents=True)

    orig_layers: dict[str, dict[str, Any]] = {}
    files_sha: dict[str, str] = {}
    for idx, fname in ((0, "layer000.pt"), (1, "layer001.pt"), (None, "mtp.pt")):
        d_sym = _make_sym_fp32((64, 64), rng)
        d_asym = torch.randn((64, 64), generator=rng, dtype=torch.float32)
        d_asym[0, 1], d_asym[1, 0] = 1.5, -2.5
        rg = _make_sym_fp32((2, 1, BLK, BLK), rng)
        ru = _make_sym_fp32((2, 1, BLK, BLK), rng)
        rd = _make_sym_fp32((2, 1, BLK, BLK), rng)
        ad = _make_sym_fp32((1, BLK, BLK), rng)
        gsum = torch.tensor([12.5, 7.25], dtype=torch.float64)
        n_cnt = torch.tensor([100, 64], dtype=torch.int64)
        ntok = 164 + (idx or 5)

        ex_raw = {"Rg": rg.clone(), "Ru": ru.clone(), "Rd": rd.clone(), "Ad": ad.clone(), "gsum": gsum.clone(), "n": n_cnt.clone(), "ntok": ntok}
        orig_layers[fname] = {"dense": {"self_attn.q_proj": d_sym.clone(), "self_attn.v_proj": d_asym.clone()}, "experts": ex_raw}

        # Pre-pack layer 0 experts via pack_expert_blocks to prove already-packed MoE blocks are never double-halved
        ex_save = pack_expert_blocks(ex_raw) if idx == 0 else ex_raw
        rec = {"dense": {"self_attn.q_proj": d_sym, "self_attn.v_proj": d_asym}, "experts": ex_save}
        fp = pt_dir / fname
        torch.save(rec, fp)
        files_sha[fname] = file_sha256(fp)

    man = {
        "builder": "fitq.convert.hout",
        "version": 2,
        "model": {"config_sha256": file_sha256(model_dir / "config.json"), "model_type": "qwen2", "layers": 2, "hidden": 64},
        "text": {"text_id": "ingest_moe", "ids_sha256": "b" * 64, "rows": 4, "base_ids_sha256": "b" * 64},
        "rows": 4,
        "seq_len": 32,
        "seed": 0,
        "rows_sha256": "b" * 64,
        "arith": {"experts": "loop", "sums": "split"},
        "labels": {"trunk": "1-draw", "mtp": "1-draw"},
        "files": files_sha,
    }
    (pt_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

    st_dir = tmp_path / "moe_st_hout"
    exp = export_hout_to_safetensors(pt_dir, st_dir, recipe_id="moe_roundtrip")
    l0_tmeta = exp["manifest"]["files"]["layer-000.safetensors"]["tensors"]
    assert l0_tmeta["experts.ntok"]["stored_shape"] == []
    assert l0_tmeta["experts.Rg"]["encoding"] == ENCODING_FP32_BLOCK_TRIU_U32
    assert l0_tmeta["experts.Rg"]["stored_shape"] == [2, 1, BLK * (BLK + 1) // 2]

    hsrc = HoutSource(st_dir, legacy=False)
    assert hsrc.is_safetensors is True
    assert hsrc.layer_filename(0) == "layer-000.safetensors"

    # Full unpacked round-trip across layer 0, layer 1, and MTP (dense + experts + ntok)
    for l_idx, key in ((0, "layer000.pt"), (1, "layer001.pt")):
        got = hsrc.layer(l_idx)
        for k, orig_t in orig_layers[key]["dense"].items():
            assert np.array_equal(got["dense"][k].numpy().view(np.uint32), orig_t.numpy().view(np.uint32))
        assert got["experts"]["ntok"] == orig_layers[key]["experts"]["ntok"]
        for ek in ("Rg", "Ru", "Rd", "Ad"):
            assert list(got["experts"][ek].shape) == list(orig_layers[key]["experts"][ek].shape)
            assert np.array_equal(got["experts"][ek].numpy().view(np.uint32), orig_layers[key]["experts"][ek].numpy().view(np.uint32))
        assert torch.equal(got["experts"]["gsum"], orig_layers[key]["experts"]["gsum"])
        assert torch.equal(got["experts"]["n"], orig_layers[key]["experts"]["n"])

    # Regression: BOTH layer(0, packed_dense=True) and mtp(packed_dense=True) return
    # packed dense + UNPACKED [E, ..., BLK, BLK] experts (no block_triu_v1).
    for label, got_pd, orig_key in (
        ("layer0", hsrc.layer(0, packed_dense=True), "layer000.pt"),
        ("mtp", hsrc.mtp(packed_dense=True), "mtp.pt"),
    ):
        assert HOUT_DENSE_TRIU_KEY in got_pd, f"{label}: packed_dense=True must keep dense_triu"
        assert got_pd[HOUT_DENSE_TRIU_KEY]["self_attn.q_proj"] == 64
        assert got_pd["dense"]["self_attn.q_proj"].shape == (64 * 65 // 2,)
        assert _BLOCK_LAYOUT not in got_pd["experts"], f"{label}: experts must be unpacked even when packed_dense=True"
        assert got_pd["experts"]["ntok"] == orig_layers[orig_key]["experts"]["ntok"]
        for ek in ("Rg", "Ru", "Rd", "Ad"):
            assert list(got_pd["experts"][ek].shape) == list(orig_layers[orig_key]["experts"][ek].shape)
            assert np.array_equal(
                got_pd["experts"][ek].numpy().view(np.uint32),
                orig_layers[orig_key]["experts"][ek].numpy().view(np.uint32),
            )

    # Single-pass verification: hash each shard ONCE per load, no duplicate raw_d on
    # unpack_dense prefetch, and safe_open reads ONLY requested dense keys on layer_dense_subset.
    sha_calls: list[str] = []
    orig_src_sha = hout_sources.file_sha256
    orig_pack_sha = hout_pack.file_sha256

    def _spy_sha(p):
        sha_calls.append(Path(p).name)
        return orig_src_sha(p)

    monkeypatch.setattr(hout_sources, "file_sha256", _spy_sha)
    monkeypatch.setattr(hout_pack, "file_sha256", _spy_sha)

    hsrc.clear_cache()
    sha_calls.clear()
    _ = hsrc.layer(0)
    assert sha_calls == ["layer-000.safetensors"], f"expected single SHA-256 hash on layer(0), got {sha_calls}"

    sha_calls.clear()
    assert hsrc.prefetch(1, unpack_dense=True) is True
    _ = hsrc.layer(1)
    assert sha_calls == ["layer-001.safetensors"], f"expected single SHA-256 hash on prefetch+layer(1), got {sha_calls}"
    assert hsrc._cached_layer is None, "unpack_dense prefetch must not retain duplicate packed raw_d"

    sha_calls.clear()
    _ = hsrc.mtp(packed_dense=True)
    assert sha_calls == ["mtp.safetensors"], f"expected single SHA-256 hash on mtp(packed_dense=True), got {sha_calls}"

    # Verify layer_dense_subset uses safe_open and reads ONLY requested key
    read_keys: list[str] = []
    orig_safe_open = safetensors.safe_open

    class _SpySafeOpen:
        def __init__(self, path, *args, **kwargs):
            self._inner = orig_safe_open(path, *args, **kwargs)

        def __enter__(self):
            self._fh = self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def keys(self):
            return self._fh.keys()

        def get_tensor(self, k):
            read_keys.append(k)
            return self._fh.get_tensor(k)

    monkeypatch.setattr(safetensors, "safe_open", _SpySafeOpen)
    sha_calls.clear()
    sub = hsrc.layer_dense_subset(0, {"self_attn.q_proj"})
    assert sha_calls == ["layer-000.safetensors"]
    assert read_keys == ["dense.self_attn.q_proj"], f"expected safe_open to read only requested key, got {read_keys}"
    assert np.array_equal(
        sub["self_attn.q_proj"].numpy().view(np.uint32),
        orig_layers["layer000.pt"]["dense"]["self_attn.q_proj"].numpy().view(np.uint32),
    )
    hsrc.close()


def test_stats_repo_torch_and_numpy_free_subprocess(tmp_path: Path):
    """fitq.stats_repo + fitq stats info run with ZERO torch and ZERO numpy; fitq plan --sensitivity runs with ZERO torch."""
    model_dir = tmp_path / "model_notorch"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, _ = _make_tiny_sensitivity(model_dir, tmp_path / "sens_src", rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib_nt", model_dir, rows=8, seq_len=32)
    pt_hout_dir, _, _ = _make_tiny_pt_hout(tmp_path / "pt_hout_nt", model_dir, n_layers=2, d=64, include_mtp=False)

    stats_dir = tmp_path / "stats_notorch"
    stats_repo.export_stats_repo(
        sp,
        stats_dir,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        calib_dir=calib_dir,
        prepared_render_id="view_nt",
        hout_dir=pt_hout_dir,
        include_hout=True,
    )

    def _run_blocked(blocked: tuple[str, ...], cli_args: list[str]) -> subprocess.CompletedProcess[str]:
        bootstrap = f"""
import importlib.abc, sys

BLOCKED = {blocked!r}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in BLOCKED or any(fullname.startswith(b + ".") for b in BLOCKED):
            raise ModuleNotFoundError(f"No module named '{{fullname}}' (blocked by test)")
        return None

sys.meta_path.insert(0, _Blocker())
for k in list(sys.modules):
    if k in BLOCKED or any(k.startswith(b + ".") for b in BLOCKED):
        del sys.modules[k]

import fitq.stats_repo  # must stay importable under blocked modules
from fitq.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["CUDA_VISIBLE_DEVICES"] = ""
        return subprocess.run(
            [sys.executable, "-c", bootstrap, *cli_args],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

    # 1. fitq stats info runs with BOTH torch AND numpy blocked (even when prepared/ and hout/ are present!)
    r_info = _run_blocked(("torch", "numpy"), ["stats", "info", str(stats_dir), "--json"])
    assert r_info.returncode == 0, f"stdout={r_info.stdout}\nstderr={r_info.stderr}"
    info_doc = json.loads(r_info.stdout)
    assert info_doc["schema"] == stats_repo.STATS_RECIPE_SCHEMA

    # 2. fitq plan --sensitivity <stats_repo> runs with ZERO torch installed!
    r_plan = _run_blocked(("torch",), ["plan", str(model_dir), "--bpw", "4.0", "--sensitivity", str(stats_dir), "--json"])
    assert r_plan.returncode == 0, f"stdout={r_plan.stdout}\nstderr={r_plan.stderr}"
    plan_doc = json.loads(r_plan.stdout)
    assert plan_doc["format"] == "fitq-plan/1"
    assert plan_doc["summary"]["predicted_bpw"] > 0


def test_root_only_sensitivity_and_info_do_not_hash_hout_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """resolve_stats_repo_sensitivity and fitq stats info must NEVER read/hash multi-GB hout/*.safetensors shards."""
    model_dir = tmp_path / "model_nohash"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, _ = _make_tiny_sensitivity(model_dir, tmp_path / "sens_nh", rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib_nh", model_dir, rows=8, seq_len=32)
    pt_hout_dir, _, _ = _make_tiny_pt_hout(tmp_path / "pt_hout_nh", model_dir, n_layers=2, d=64, include_mtp=True)

    stats_dir = tmp_path / "stats_nohash"
    stats_repo.export_stats_repo(
        sp,
        stats_dir,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        calib_dir=calib_dir,
        prepared_render_id="view_nh",
        hout_dir=pt_hout_dir,
        include_hout=True,
    )

    hashed: list[Path] = []
    orig_sha = stats_repo.file_sha256

    def _spy(p):
        hashed.append(Path(p))
        return orig_sha(p)

    monkeypatch.setattr(stats_repo, "file_sha256", _spy)

    # 1. resolve_stats_repo_sensitivity must not touch hout/ shards
    hashed.clear()
    got_p = stats_repo.resolve_stats_repo_sensitivity(stats_dir, model_dir=model_dir)
    assert got_p == stats_dir
    assert not any("hout" in p.parts for p in hashed), f"resolve_stats_repo_sensitivity hashed hout/: {hashed}"

    # 2. fitq stats info must not touch hout/ shards
    hashed.clear()
    assert stats_repo.main(["info", str(stats_dir), "--json"]) == 0
    assert not any("hout" in p.parts for p in hashed), f"fitq stats info hashed hout/: {hashed}"

    # 3. fitq stats verify DOES verify hout/ shards when present
    hashed.clear()
    assert stats_repo.main(["verify", str(stats_dir), "--json"]) == 0
    hout_hashed = {p.name for p in hashed if "hout" in p.parts}
    assert {"manifest.json", "layer-000.safetensors", "layer-001.safetensors", "mtp.safetensors"} <= hout_hashed


def test_download_hf_stats_repo_offline_local_files_only_and_traversal_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """local_files_only=True never calls list_hf_stats_files and discovers prepared/ + hout/ from manifests."""
    model_dir = tmp_path / "model_off"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, _ = _make_tiny_sensitivity(model_dir, tmp_path / "sens_off", rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib_off", model_dir, rows=8, seq_len=32)
    pt_hout_dir, _, _ = _make_tiny_pt_hout(tmp_path / "pt_hout_off", model_dir, n_layers=2, d=64, include_mtp=False)

    sha40 = "a1b2c3d4" * 5
    snap_root = tmp_path / "hf_cache" / "datasets--example-org--tiny-stats" / "snapshots" / sha40
    stats_repo.export_stats_repo(
        sp,
        snap_root,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        calib_dir=calib_dir,
        prepared_render_id="view_off",
        hout_dir=pt_hout_dir,
        include_hout=True,
    )

    def _boom_list(*args, **kwargs):
        raise AssertionError("list_hf_stats_files must NOT be called when local_files_only=True")

    dl_calls: list[tuple[str, bool]] = []

    def _fake_dl(repo_id, filename, *, revision=None, local_files_only=False, cache_dir=None):
        dl_calls.append((filename, local_files_only))
        fp = snap_root / filename
        if not fp.is_file():
            raise FileNotFoundError(filename)
        return fp

    monkeypatch.setattr(stats_repo, "list_hf_stats_files", _boom_list)
    monkeypatch.setattr(stats_repo, "download_hf_stats_file", _fake_dl)

    out_cache = tmp_path / "local_stats_cache"
    # Root-only offline load: zero list_hf_stats_files, zero hout/ downloads
    res_root = stats_repo.load_stats_repo(
        "example-org/tiny-stats@v1",
        model_dir=model_dir,
        include_hout=False,
        local_files_only=True,
        cache_dir=out_cache,
    )
    assert Path(res_root["dir"]).name == sha40
    assert all(lfo is True for _, lfo in dl_calls)
    assert not any(fn.startswith("hout/") for fn, _ in dl_calls)

    # Full offline load (prepared + hout): zero list_hf_stats_files, discovers files from recipe/manifests!
    dl_calls.clear()
    res_full = stats_repo.load_stats_repo(
        "example-org/tiny-stats@v1",
        model_dir=model_dir,
        include_hout=True,
        include_prepared=True,
        verify_hout_tensors=True,
        local_files_only=True,
        cache_dir=out_cache,
    )
    assert res_full["hout_available"] is True
    assert res_full["prepared_manifest"]["rows"] == 8
    fetched = {fn for fn, _ in dl_calls}
    assert {"sensitivity.json", "meta/recipe.json", "meta/fisher_rows.json",
            "prepared/view_off/manifest.json", "prepared/view_off/rows.jsonl",
            "prepared/view_off/tokens-00000.safetensors",
            "hout/manifest.json", "hout/layer-000.safetensors", "hout/layer-001.safetensors"} <= fetched

    # Traversal guards on prepared_render_id and HF repo_files
    with pytest.raises(stats_repo.StatsRepoError, match="prepared_render_id"):
        stats_repo.export_stats_repo(
            sp,
            tmp_path / "bad_rid_out",
            model_repo="example-org/tiny-model-bf16",
            calib_dir=calib_dir,
            prepared_render_id="../escape",
            include_hout=False,
        )

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(
        stats_repo,
        "list_hf_stats_files",
        lambda repo_id, revision=None: (
            ["sensitivity.json", "meta/recipe.json", "hout/manifest.json", "hout/../../escape.safetensors"],
            sha40,
        ),
    )
    with pytest.raises(stats_repo.StatsRepoError, match="unsafe"):
        stats_repo.download_hf_stats_repo("example-org/bad-repo", include_hout=True, cache_dir=out_cache)


def test_fisher_rows_derivation_matches_sens_clean_kl_mask_tiers(tmp_path: Path):
    """Exported meta/fisher_rows.json matches sens_clean selection when prompt-only or low-KL rows exist."""
    model_dir = tmp_path / "model_kl"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, sens_doc = _make_tiny_sensitivity(model_dir, tmp_path / "sens_kl", rows=4)
    sens_doc["seq_len"] = 32
    sp.write_text(json.dumps(sens_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    calib_dir = tmp_path / "calib_kl"
    calib_dir.mkdir(parents=True)
    n_rows, seq_len = 12, 32
    ids = torch.arange(n_rows * seq_len, dtype=torch.int64).reshape(n_rows, seq_len) % 200
    vm = torch.ones((n_rows, seq_len), dtype=torch.bool)
    km = torch.zeros((n_rows, seq_len), dtype=torch.bool)
    # Rows 0..3: prompt-only (0 scored tokens); rows 4..5: low-KL (2 scored tokens); rows 6..11: full scored tokens
    km[4:6, -2:] = True
    km[6:, 4:] = True
    torch.save(ids, calib_dir / "tokens.pt")
    torch.save(vm, calib_dir / "valid_mask.pt")
    torch.save(km, calib_dir / "kl_mask.pt")
    ids_sha = __import__("hashlib").sha256(ids.numpy().tobytes()).hexdigest()
    vm_sha = __import__("hashlib").sha256(vm.numpy().tobytes()).hexdigest()
    km_sha = __import__("hashlib").sha256(km.numpy().tobytes()).hexdigest()
    row_ids = [f"r_{r:02d}" for r in range(n_rows)]
    man = {
        "format": "fitq-calib-ingest/1",
        "text_id": f"ingest_{ids_sha[:16]}",
        "pack_mode": "single-doc",
        "rows": n_rows,
        "base_rows": n_rows,
        "seq_len": seq_len,
        "row_lengths": [seq_len] * n_rows,
        "row_categories": ["code" if r % 2 == 0 else "chat" for r in range(n_rows)],
        "row_ids": row_ids,
        "row_doc_ids": row_ids,
        "row_is_unbroken": [True] * n_rows,
        "files": {
            "tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": ids_sha},
            "valid_mask.pt": {"rows": n_rows, "seq_len": seq_len, "mask_sha256": vm_sha},
            "kl_mask.pt": {"rows": n_rows, "seq_len": seq_len, "mask_sha256": km_sha},
        },
    }
    (calib_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

    # Ground truth from sens_clean._load_calib_tokens_stratified_plan
    _sel_ids_t, _sel_doms, sens_clean_positions, _ex_ids, _ex_doms, _ex_idx = sens_clean._load_calib_tokens_stratified_plan(
        calib_dir, max_rows=4, max_tokens=seq_len,
    )
    assert all(pos >= 6 for pos in sens_clean_positions), f"sens_clean should skip prompt-only/low-KL rows: {sens_clean_positions}"

    out_stats = tmp_path / "stats_kl"
    stats_repo.export_stats_repo(
        sp,
        out_stats,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        calib_dir=calib_dir,
        include_hout=False,
    )
    fr = json.loads((out_stats / "meta" / "fisher_rows.json").read_text(encoding="utf-8"))
    assert fr["positions"] == sens_clean_positions
    assert fr["ids"] == [row_ids[p] for p in sens_clean_positions]


def test_verify_stats_repo_rejects_bad_recipe_schema_and_missing_sens_sha(tmp_path: Path):
    """verify_stats_repo fails closed on {}, bad schema, or missing/non-64-hex sensitivity.json SHA-256."""
    model_dir = tmp_path / "model_sch"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, _ = _make_tiny_sensitivity(model_dir, tmp_path / "sens_sch", rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib_sch", model_dir, rows=8, seq_len=32)

    base_repo = tmp_path / "base_sch_repo"
    stats_repo.export_stats_repo(
        sp, base_repo, model_repo="example-org/tiny-model-bf16", model_dir=model_dir, calib_dir=calib_dir, include_hout=False,
    )
    good_recipe = json.loads((base_repo / "meta" / "recipe.json").read_text(encoding="utf-8"))

    bad_recipes = [
        ("empty", {}, "schema"),
        ("bad_schema", {**good_recipe, "schema": "fitq-sensitivity/2"}, "schema"),
        ("no_files", {k: v for k, v in good_recipe.items() if k != "files"}, "files"),
        ("missing_sens_entry", {**good_recipe, "files": {}}, "64-hex SHA-256"),
        ("bad_sens_sha", {**good_recipe, "files": {"sensitivity.json": {"sha256": "not-a-sha"}}}, "64-hex SHA-256"),
        ("empty_sens_sha", {**good_recipe, "files": {"sensitivity.json": {"sha256": ""}}}, "64-hex SHA-256"),
    ]
    for name, rec_obj, match_re in bad_recipes:
        rdir = tmp_path / f"bad_recipe_{name}"
        shutil.copytree(base_repo, rdir)
        (rdir / "meta" / "recipe.json").write_text(json.dumps(rec_obj) + "\n", encoding="utf-8")
        with pytest.raises(stats_repo.StatsRepoError, match=match_re):
            stats_repo.verify_stats_repo(rdir)


def test_parse_hf_stats_repo_spec_and_prepared_long_and_dtype_guards(tmp_path: Path):
    """Test Windows/backslash/@filename spec edge cases, isabs sanitization, tokens_long.pt, and prepared dtype/neg checks."""
    # 1. Local/non-HF specs return None and is_hf_stats_repo_spec is False (never raise!)
    for non_hf in (
        "C:/foo",
        "C:/foo/bar",
        r"C:\foo\bar",
        r"foo\bar/baz",
        r"foo\bar/baz@",
        "data/sens@1.json",
        "runs/stats@v1.safetensors",
        "data/sens.json@",
        "a/b/c@",
        ".hidden/repo@",
        "org/.hidden@",
        "org name/repo@",
        "org/repo name@",
    ):
        assert stats_repo.parse_hf_stats_repo_spec(non_hf) is None, f"expected None for {non_hf!r}"
        assert stats_repo.is_hf_stats_repo_spec(non_hf) is False, f"expected False for {non_hf!r}"

    # Valid owner/repo with malformed @revision stays True in is_hf_stats_repo_spec and raises cleanly on parse!
    assert stats_repo.is_hf_stats_repo_spec("example-org/model-stats@") is True
    with pytest.raises(stats_repo.StatsRepoError, match="revision"):
        stats_repo.parse_hf_stats_repo_spec("example-org/model-stats@")
    # Solver targeting check does not fall through to misleading 'path not found' for 'owner/repo@'
    solver.validate_targeting_opts({"bpw": 4.0, "sensitivity": "example-org/model-stats@"}, check_sensitivity_exists=True)
    with pytest.raises(stats_repo.StatsRepoError, match="revision"):
        stats_repo.resolve_stats_repo_sensitivity("example-org/model-stats@")

    # 2. os.path.isabs sanitization catches arbitrary POSIX absolute paths
    san = stats_repo.sanitize_sensitivity_doc(
        {"model": "/workspace/private/my-model", "units": {"L0": {"fq3": 1e-4}}, "note": "/workspace/private/run.json"},
        model_repo="example-org/my-model",
    )
    assert san["model"] == "example-org/my-model"
    assert san["note"] == "run.json"

    # 3. tokens_long.pt preservation in prepared export + float/negative input_ids refusal in _verify_prepared_manifest
    model_dir = tmp_path / "model_prep"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, _ = _make_tiny_sensitivity(model_dir, tmp_path / "sens_prep", rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib_prep", model_dir, rows=8, seq_len=32)
    long_ids = torch.arange(2 * 48, dtype=torch.int64).reshape(2, 48) % 200
    long_vm = torch.ones((2, 48), dtype=torch.bool)
    long_km = torch.ones((2, 48), dtype=torch.bool)
    long_km[:, :4] = False
    torch.save(long_ids, calib_dir / "tokens_long.pt")
    torch.save(long_vm, calib_dir / "valid_mask_long.pt")
    torch.save(long_km, calib_dir / "kl_mask_long.pt")
    cman = json.loads((calib_dir / "manifest.json").read_text(encoding="utf-8"))
    cman["long_row_lengths"] = [48, 40]
    cman["long_row_ids"] = ["long_0", "long_1"]
    cman["long_row_categories"] = ["code", "agentic"]
    (calib_dir / "manifest.json").write_text(json.dumps(cman, indent=2) + "\n", encoding="utf-8")

    out_stats = tmp_path / "stats_prep_long"
    stats_repo.export_stats_repo(
        sp,
        out_stats,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        calib_dir=calib_dir,
        prepared_render_id="view_long",
        include_hout=False,
    )
    ver = stats_repo.verify_stats_repo(out_stats, model_dir=model_dir, require_prepared=True)
    assert ver["prepared_manifest"]["stream_rows"] == {"base": 8, "long": 2, "reserve": 0}
    assert ver["prepared_manifest"]["rows"] == 10

    # Corrupt prepared safetensors with float input_ids and negative input_ids (updating manifest SHA so dtype/neg check runs)
    for bad_name, bad_ids, match_re in (
        ("float", torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32), "integer dtypes"),
        ("negative", torch.tensor([1, -1, 3], dtype=torch.int64), "negative token ID"),
    ):
        bad_dir = tmp_path / f"bad_prep_{bad_name}"
        bad_dir.mkdir(parents=True)
        st_p = bad_dir / "tokens-00000.safetensors"
        save_file({"input_ids": bad_ids, "offsets": torch.tensor([0, 3], dtype=torch.int64)}, str(st_p))
        pm_p = bad_dir / "manifest.json"
        pm_p.write_text(
            json.dumps({"format": stats_repo.PREPARED_MANIFEST_FORMAT, "files": {"tokens-00000.safetensors": file_sha256(st_p)}}),
            encoding="utf-8",
        )
        with pytest.raises(stats_repo.StatsRepoError, match=match_re):
            stats_repo._verify_prepared_manifest(pm_p)


def test_hf_hub_offline_env_and_offline_mode_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """HF_HUB_OFFLINE=1, --offline CLI flags, and OfflineModeIsEnabled fallback succeed against cached HF stats repos."""
    model_dir = tmp_path / "model_env_off"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, _ = _make_tiny_sensitivity(model_dir, tmp_path / "sens_env_off", rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib_env_off", model_dir, rows=8, seq_len=32)
    pt_hout_dir, _, _ = _make_tiny_pt_hout(tmp_path / "pt_hout_env_off", model_dir, n_layers=2, d=64, include_mtp=False)

    sha40 = "b2c3d4e5" * 5
    snap_root = tmp_path / "hf_cache" / "datasets--example-org--cached-stats" / "snapshots" / sha40
    stats_repo.export_stats_repo(
        sp,
        snap_root,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        calib_dir=calib_dir,
        prepared_render_id="view_env_off",
        hout_dir=pt_hout_dir,
        include_hout=True,
    )

    dl_calls: list[tuple[str, bool]] = []

    def _boom_list(*args, **kwargs):
        raise AssertionError("list_hf_stats_files must NOT be called when HF_HUB_OFFLINE is enabled")

    def _fake_dl(repo_id, filename, *, revision=None, local_files_only=False, cache_dir=None):
        dl_calls.append((filename, local_files_only))
        fp = snap_root / filename
        if not fp.is_file():
            raise FileNotFoundError(filename)
        return fp

    monkeypatch.setattr(stats_repo, "list_hf_stats_files", _boom_list)
    monkeypatch.setattr(stats_repo, "download_hf_stats_file", _fake_dl)

    out_cache = tmp_path / "stats_cache_env"
    monkeypatch.setenv("FITQ_CACHE_DIR", str(out_cache))

    # 1. HF_HUB_OFFLINE=1 (plus truthy variants) auto-enables local_files_only=True across all entrypoints
    for raw_val in ("1", "true", "yes"):
        monkeypatch.setenv("HF_HUB_OFFLINE", raw_val)
        dl_calls.clear()
        sens_p = stats_repo.resolve_stats_repo_sensitivity("example-org/cached-stats@v1", model_dir=model_dir)
        assert (sens_p / "sensitivity.json").is_file()
        assert dl_calls and all(lfo is True for _, lfo in dl_calls)
        assert not any(fn.startswith("hout/") for fn, _ in dl_calls)

        dl_calls.clear()
        hout_p = stats_repo.resolve_stats_repo_hout("example-org/cached-stats@v1", model_dir=model_dir)
        assert (hout_p / "manifest.json").is_file()
        assert dl_calls and all(lfo is True for _, lfo in dl_calls)
        assert any(fn == "hout/layer-000.safetensors" for fn, _ in dl_calls)

    # resolve_quantize_hout_dir + CLI info/verify under HF_HUB_OFFLINE=1
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    dl_calls.clear()
    q_hout = stats_repo.resolve_quantize_hout_dir(
        "example-org/cached-stats@v1",
        work_dir=tmp_path / "work_q",
        model_dir=model_dir,
        dry_run=False,
    )
    assert (q_hout / "layer-000.safetensors").is_file()
    assert stats_repo.main(["info", "example-org/cached-stats@v1", "--json"]) == 0
    assert stats_repo.main(["verify", "example-org/cached-stats@v1", "--model", str(model_dir), "--require-hout", "--json"]) == 0

    # 2. Explicit --offline CLI flag works with HF_HUB_OFFLINE unset
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    dl_calls.clear()
    assert stats_repo.main(["info", "example-org/cached-stats@v1", "--offline", "--json"]) == 0
    assert stats_repo.main(["verify", "example-org/cached-stats@v1", "--offline", "--require-hout", "--json"]) == 0
    assert dl_calls and all(lfo is True for _, lfo in dl_calls)

    # 3. OfflineModeIsEnabled raised by list_hf_stats_files falls back cleanly to offline cache branch
    class OfflineModeIsEnabled(ConnectionError):
        pass

    list_attempts: list[str] = []

    def _offline_list(repo_id, *, revision=None):
        list_attempts.append(repo_id)
        raise OfflineModeIsEnabled("Cannot reach hub in offline mode")

    monkeypatch.setattr(stats_repo, "list_hf_stats_files", _offline_list)
    dl_calls.clear()
    res_fb = stats_repo.load_stats_repo(
        "example-org/cached-stats@v1",
        model_dir=model_dir,
        include_hout=True,
        cache_dir=out_cache / "fallback",
    )
    assert list_attempts == ["example-org/cached-stats"]
    assert res_fb["hout_available"] is True
    assert dl_calls and all(lfo is True for _, lfo in dl_calls)


def test_legacy_hout_model_path_sanitized_missing_sha_refusals_and_weights_only(tmp_path: Path):
    """Legacy string hout model path is sanitized; missing/bad sha256 in hout/prepared fails closed; weights_only=True rejects arbitrary pickles."""
    model_dir = tmp_path / "model_nit"
    _make_tiny_dense_model(model_dir, n_layers=2, d=64, inter=128)
    sp, _ = _make_tiny_sensitivity(model_dir, tmp_path / "sens_nit", rows=8)
    calib_dir = _make_tiny_calib_dir(tmp_path / "calib_nit", model_dir, rows=8, seq_len=32)
    pt_hout_dir, _, pt_man = _make_tiny_pt_hout(tmp_path / "pt_hout_nit", model_dir, n_layers=2, d=64, include_mtp=False)

    # 1. Plant a string local filesystem path in legacy hout/manifest.json["model"]
    pt_man["model"] = "/workspace/private/local_checkpoint_dir"
    (pt_hout_dir / "manifest.json").write_text(json.dumps(pt_man, indent=2) + "\n", encoding="utf-8")

    stats_dir = tmp_path / "stats_nit"
    stats_repo.export_stats_repo(
        sp,
        stats_dir,
        model_repo="example-org/tiny-model-bf16",
        model_dir=model_dir,
        calib_dir=calib_dir,
        prepared_render_id="view_nit",
        hout_dir=pt_hout_dir,
        include_hout=True,
    )
    hout_man_raw = (stats_dir / "hout" / "manifest.json").read_text(encoding="utf-8")
    assert "/workspace/private" not in hout_man_raw
    hout_man = json.loads(hout_man_raw)
    assert isinstance(hout_man["model"], dict)
    assert hout_man["model"]["repo"] == "example-org/tiny-model-bf16"
    assert hout_man["model"]["config_sha256"] == file_sha256(model_dir / "config.json")

    # 2. Missing or malformed sha256 in hout/manifest.json dict entries MUST fail verify_stats_repo
    for tag, bad_sha in (("missing", None), ("empty", ""), ("short", "abcd1234")):
        bad_repo = tmp_path / f"bad_hout_sha_{tag}"
        shutil.copytree(stats_dir, bad_repo)
        hman_p = bad_repo / "hout" / "manifest.json"
        hman = json.loads(hman_p.read_text(encoding="utf-8"))
        if bad_sha is None:
            hman["files"]["layer-000.safetensors"].pop("sha256", None)
        else:
            hman["files"]["layer-000.safetensors"]["sha256"] = bad_sha
        hman_p.write_text(json.dumps(hman, indent=2) + "\n", encoding="utf-8")
        # Update recipe.json manifest_sha256 so verification reaches the per-shard sha check
        rec_p = bad_repo / "meta" / "recipe.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        rec["hout"]["manifest_sha256"] = file_sha256(hman_p)
        rec_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        with pytest.raises(stats_repo.StatsRepoError, match="64-hex SHA-256"):
            stats_repo.verify_stats_repo(bad_repo, model_dir=model_dir, require_hout=True)

    # 3. Missing or malformed sha256 in prepared/manifest.json dict entries MUST fail verify_stats_repo
    for tag, bad_sha in (("missing", None), ("empty", ""), ("short", "deadbeef")):
        bad_repo = tmp_path / f"bad_prep_sha_{tag}"
        shutil.copytree(stats_dir, bad_repo)
        pman_p = bad_repo / "prepared" / "view_nit" / "manifest.json"
        pman = json.loads(pman_p.read_text(encoding="utf-8"))
        if bad_sha is None:
            pman["files"]["rows.jsonl"].pop("sha256", None)
        else:
            pman["files"]["rows.jsonl"]["sha256"] = bad_sha
        pman_p.write_text(json.dumps(pman, indent=2) + "\n", encoding="utf-8")
        rec_p = bad_repo / "meta" / "recipe.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        rec["prepared"]["manifest_sha256"] = file_sha256(pman_p)
        rec_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        with pytest.raises(stats_repo.StatsRepoError, match="64-hex SHA-256"):
            stats_repo.verify_stats_repo(bad_repo, model_dir=model_dir, require_prepared=True)

    # 4. export_hout_to_safetensors enforces weights_only=True on legacy .pt shards (refuses non-tensor custom pickle)
    unsafe_dir = tmp_path / "unsafe_pt_hout"
    unsafe_dir.mkdir(parents=True)
    bad_pt = unsafe_dir / "layer000.pt"
    # Save a pathlib.PosixPath inside the dict (disallowed under PyTorch weights_only=True)
    torch.save({"dense": {"self_attn.q_proj": Path("/tmp/not_a_tensor")}}, bad_pt)
    (unsafe_dir / "manifest.json").write_text(
        json.dumps({"files": {"layer000.pt": file_sha256(bad_pt)}}),
        encoding="utf-8",
    )
    with pytest.raises(HoutPackError, match="weights_only=True"):
        export_hout_to_safetensors(unsafe_dir, tmp_path / "unsafe_out")
