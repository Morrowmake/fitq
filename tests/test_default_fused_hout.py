# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for default-ON fused fisher_sens --emit-hout, --personalize H_out blending, and path-free plan_signature."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import pytest
import torch

from fitq import quantize as fq_quantize
from fitq.budget import fisher_hout, fisher_sens
from fitq.budget.fisher_math import FisherSensitivityError
from fitq.convert.hout import HOUT_DENSE_TRIU_KEY
from fitq.convert.hout_fast import pack_sym_triu_fast
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save
from fitq.convert.sources import HoutSource, InputError, ids_sha256
from fitq.text.personal_blend import blend_personal_calib_dir
from tests.test_architecture_invariants import _make_synthetic_archetype
from tests.test_fitq2_modes_and_hybrid import _make_prebuilt_calib, _make_stub_moe
from tests.test_presets_and_role_shorthand import _make_stub_dense
from tests.test_unified_allocator import _make_real_tiny_llama_ckpt


def _make_packed_hout_dir(
    out_dir: Path,
    layer_mats: list[dict[str, torch.Tensor]],
    *,
    ids_sha: str,
    text_id: str = "calib_test",
    rows: int = 128,
    seed: int = 0,
    probes: int = 4,
    model_id: dict | None = None,
    sums: str = "split",
    kl_sha: str | None = "kl_sha_test",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for li, mats in enumerate(layer_mats):
        packed = {}
        triu_dims = {}
        for name, mat in mats.items():
            sym = 0.5 * (mat + mat.T)
            packed[name] = pack_sym_triu_fast(sym.to(torch.float32))
            triu_dims[name] = int(sym.shape[0])
        fname = f"layer{li:03d}.pt"
        files[fname] = atomic_hash_torch_save(
            {"dense": packed, HOUT_DENSE_TRIU_KEY: triu_dims},
            out_dir / fname,
        )
    man = {
        "builder": fisher_hout.FISHER_HOUT_BUILDER,
        "version": fisher_hout.FISHER_HOUT_VERSION,
        "estimator": fisher_hout.FISHER_HOUT_ESTIMATOR,
        "probes": probes,
        "labels_k": 1,
        "probe_scaled": True,
        "model": model_id or {"arch": "stub", "layers": len(layer_mats)},
        "text": {
            "text_id": text_id,
            "ids_sha256": ids_sha,
            "rows": rows,
            "base_ids_sha256": f"base_{ids_sha[:12]}",
        },
        "rows": rows,
        "seq_len": 32,
        "seed": seed,
        "rows_sha256": f"base_{ids_sha[:12]}",
        "row0": 0,
        "files": files,
        "arith": {"experts": "off", "sums": sums},
        "labels": {"trunk": "fused test", "mtp": None},
        "arithmetic": "test fused",
    }
    if kl_sha is not None:
        man["kl_mask_sha256"] = kl_sha
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return out_dir


def test_blend_hout_dirs_exact_linearity_sha_guard_and_prune(tmp_path: Path) -> None:
    """blend_hout_dirs reproduces exact float64->float32 weighted sum w_g*H_g + w_p*H_p, catches corruption, and prunes cleanly."""
    gen = torch.Generator().manual_seed(123)
    mats_a = [
        {"q_proj": torch.randn(16, 16, generator=gen), "o_proj": torch.randn(12, 12, generator=gen)},
        {"q_proj": torch.randn(16, 16, generator=gen), "down_proj": torch.randn(8, 8, generator=gen)},
    ]
    mats_b = [
        {"q_proj": torch.randn(16, 16, generator=gen), "o_proj": torch.randn(12, 12, generator=gen)},
        {"q_proj": torch.randn(16, 16, generator=gen), "down_proj": torch.randn(8, 8, generator=gen)},
    ]
    # Symmetrize into PSD-like matrices
    mats_a = [{k: v @ v.T for k, v in lm.items()} for lm in mats_a]
    mats_b = [{k: v @ v.T for k, v in lm.items()} for lm in mats_b]

    dir_a = _make_packed_hout_dir(tmp_path / "hout_gen", mats_a, ids_sha="sha_gen_111")
    dir_b = _make_packed_hout_dir(tmp_path / "hout_pers", mats_b, ids_sha="sha_pers_222")
    out_keep = tmp_path / "hout_blended_keep"

    res = fisher_hout.blend_hout_dirs([dir_a, dir_b], [0.75, 0.25], out_keep, prune_inputs=False)
    assert (out_keep / "manifest.json").is_file()
    assert dir_a.is_dir() and dir_b.is_dir()
    assert res["manifest"]["blend"]["weights"] == [0.75, 0.25]
    assert len(res["manifest"]["blend"]["sources"]) == 2

    hsrc = HoutSource(out_keep, legacy=False)
    for li in range(2):
        unpacked = hsrc.layer(li)["dense"]
        assert set(unpacked.keys()) == set(mats_a[li].keys())
        for name in mats_a[li]:
            want = (0.75 * mats_a[li][name].to(torch.float64) + 0.25 * mats_b[li][name].to(torch.float64)).to(torch.float32)
            assert torch.equal(unpacked[name], want), f"layer {li}.{name} linearity mismatch"

    # Unequal row counts (e.g. 256 general rows vs 32 personal rows): per-row normalization preserves exact 75/25 mix
    dir_big = _make_packed_hout_dir(tmp_path / "hout_big", mats_a, ids_sha="sha_gen_111", rows=256)
    dir_small = _make_packed_hout_dir(tmp_path / "hout_small", mats_b, ids_sha="sha_pers_222", rows=32)
    out_uneq = tmp_path / "hout_blended_uneq"
    fisher_hout.blend_hout_dirs([dir_big, dir_small], [0.75, 0.25], out_uneq, prune_inputs=False)
    hsrc_u = HoutSource(out_uneq, legacy=False)
    for li in range(2):
        unpacked = hsrc_u.layer(li)["dense"]
        for name in mats_a[li]:
            want = (0.75 * mats_a[li][name].to(torch.float64) + 0.25 * (256.0 / 32.0) * mats_b[li][name].to(torch.float64)).to(torch.float32)
            assert torch.equal(unpacked[name], want), f"layer {li}.{name} unequal-row scale mismatch"

    # Planted-fault RED: corrupting an input layer file fails SHA-256 verification before writing manifest
    bad_a = _make_packed_hout_dir(tmp_path / "hout_bad_a", mats_a, ids_sha="sha_gen_111")
    (bad_a / "layer000.pt").write_bytes((bad_a / "layer000.pt").read_bytes() + b"\x00")
    with pytest.raises(Exception, match="sha256|SHA-256|mismatch|corrupt"):
        fisher_hout.blend_hout_dirs([bad_a, dir_b], [0.75, 0.25], tmp_path / "hout_bad_out")
    assert not (tmp_path / "hout_bad_out" / "manifest.json").exists()

    # CLI execution with --prune-inputs removes source dirs only after verified atomic blend
    out_pruned = tmp_path / "hout_blended_pruned"
    rc = fisher_hout.main([
        "--blend-dirs", str(dir_a), str(dir_b),
        "--weights", "0.75,0.25",
        "--out", str(out_pruned),
        "--prune-inputs",
    ])
    assert rc == 0
    assert (out_pruned / "manifest.json").is_file()
    assert not dir_a.exists()
    assert not dir_b.exists()
    hsrc2 = HoutSource(out_pruned, legacy=False)
    for li in range(2):
        for name in mats_a[li]:
            want = (0.75 * mats_a[li][name].to(torch.float64) + 0.25 * mats_b[li][name].to(torch.float64)).to(torch.float32)
            assert torch.equal(hsrc2.layer(li)["dense"][name], want)


def test_real_cpu_fisher_hout_personalize_blend_and_hout_source_verification(tmp_path: Path) -> None:
    """Real CPU end-to-end: general + personal fisher_sens --emit-hout -> blend_personal_calib -> blend_hout -> HoutSource."""
    mdir = tmp_path / "tiny_llama"
    _make_real_tiny_llama_ckpt(mdir, n_layers=2, D=32, I=64, V=64)

    def _make_calib_with_kl(p: Path, seed: int, n_rows: int = 4) -> Path:
        p.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(seed)
        ids = torch.randint(0, 64, (n_rows, 16), generator=g, dtype=torch.int64)
        km = torch.ones((n_rows, 16), dtype=torch.bool)
        torch.save(ids, p / "tokens.pt")
        torch.save(km, p / "kl_mask.pt")
        id_sha = ids_sha256(ids)
        km_sha = hashlib.sha256(km.numpy().tobytes()).hexdigest()
        (p / "manifest.json").write_text(json.dumps({
            "format": "fitq-calib-ingest/1",
            "text_id": f"calib_{seed}",
            "rows": n_rows,
            "base_rows": n_rows,
            "seq_len": 16,
            "active_tokens": n_rows * 16,
            "kl_scored_tokens": n_rows * 15,
            "distinct_sessions": 64,
            "files": {
                "tokens.pt": {"shape": [n_rows, 16], "dtype": "torch.int64", "ids_sha256": id_sha},
                "kl_mask.pt": {"shape": [n_rows, 16], "dtype": "torch.bool", "mask_sha256": km_sha},
            },
        }), encoding="utf-8")
        return p

    c_gen = _make_calib_with_kl(tmp_path / "calib_gen", seed=11, n_rows=4)
    c_pers = _make_calib_with_kl(tmp_path / "calib_pers", seed=22, n_rows=4)
    c_blend = tmp_path / "calib_blend"
    blend_man = blend_personal_calib_dir(c_gen, c_pers, c_blend, blend_frac=0.25, seed=0)
    assert blend_man["personal_blend"]["general_ids_sha256"]
    assert blend_man["personal_blend"]["personal_ids_sha256"]

    h_gen, h_pers = tmp_path / "hout_gen", tmp_path / "hout_pers"
    assert fisher_sens.main([
        "--model", str(mdir), "--text", str(c_gen), "--out", str(tmp_path / "sens_gen"),
        "--device", "cpu", "--max-rows", "4", "--max-tokens", "16", "--probes", "2", "--seed", "0",
        "--emit-hout", str(h_gen), "--hout-sums", "split",
    ]) == 0
    assert fisher_sens.main([
        "--model", str(mdir), "--text", str(c_pers), "--out", str(tmp_path / "sens_pers"),
        "--device", "cpu", "--max-rows", "4", "--max-tokens", "16", "--probes", "2", "--seed", "0",
        "--emit-hout", str(h_pers), "--hout-sums", "split",
    ]) == 0

    h_out = tmp_path / "hout_final"
    fisher_hout.blend_hout_dirs([h_gen, h_pers], [0.75, 0.25], h_out, text_dir=c_blend, prune_inputs=False)

    # Verify exact linearity against unpacked general & personal H_out
    s_gen = HoutSource(h_gen, legacy=False)
    s_pers = HoutSource(h_pers, legacy=False)
    blend_ids = torch.load(c_blend / "tokens.pt", map_location="cpu", weights_only=True)
    blend_km = torch.load(c_blend / "kl_mask.pt", map_location="cpu", weights_only=True)
    from fitq.convert.cli_args import hout_expect
    from fitq.text.kl_mask import kl_mask_sha256
    expect = hout_expect(
        s_gen.manifest["model"],
        {
            "text_id": blend_man["text_id"],
            "ids_sha256": blend_man["files"]["tokens.pt"]["ids_sha256"],
            "rows": int(blend_ids.shape[0]),
            "base_ids_sha256": ids_sha256(blend_ids),
        },
        0,
        None,
        "off",
        "split",
        kl_mask_sha256=kl_mask_sha256(blend_km),
        valid_mask_sha256=None,
        domain_weight_sha256=None,
    )
    s_blend = HoutSource(h_out, legacy=False, expect=expect, experts_optional=True)
    for li in range(2):
        dg = s_gen.layer(li)["dense"]
        dp = s_pers.layer(li)["dense"]
        db = s_blend.layer(li)["dense"]
        assert set(db.keys()) == set(dg.keys()) and len(db) > 0
        for k in dg:
            want = (0.75 * dg[k].to(torch.float64) + 0.25 * dp[k].to(torch.float64)).to(torch.float32)
            assert torch.equal(db[k], want), f"real CPU linearity mismatch on L{li}.{k}"

    # Planted-fault RED: mismatched --text-dir personal_blend source SHA is refused
    c_other = _make_calib_with_kl(tmp_path / "calib_other", seed=99, n_rows=4)
    c_bad_blend = tmp_path / "calib_bad_blend"
    blend_personal_calib_dir(c_gen, c_other, c_bad_blend, blend_frac=0.25, seed=0)
    with pytest.raises(FisherSensitivityError, match="personal_blend"):
        fisher_hout.blend_hout_dirs([h_gen, h_pers], [0.75, 0.25], tmp_path / "hout_bad", text_dir=c_bad_blend)


def test_default_fused_hout_plan_matrix(tmp_path: Path, monkeypatch) -> None:
    """Verify fused H_out wiring across standard MoE, --fast-conversion MoE, multi-GPU, --hout, dense, looped, and --personalize."""
    moe_dir = _make_stub_moe(tmp_path / "moe", n_layers=4, n_experts=8)
    dense_dir = _make_stub_dense(tmp_path / "dense", n_layers=4)
    looped_dir = _make_synthetic_archetype(tmp_path / "looped_moe", "looped_moe")
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    ext_hout = tmp_path / "ext_hout"
    ext_hout.mkdir()
    (ext_hout / "manifest.json").write_text(json.dumps({"arith": {"experts": "off", "sums": "split"}}), encoding="utf-8")
    pdata = tmp_path / "personal.jsonl"
    pdata.write_text('{"text": "personalized coding session"}\n', encoding="utf-8")
    out = tmp_path / "out"
    work = tmp_path / "work"

    # 1. Standard MoE (1 GPU): fused H_out on sensitivity, no hout stage, convert gets --hout + --hout-sums split
    p_std = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--work", str(work), "--device", "cpu", "--dry-run",
    ]))
    st_std = {s["name"]: s for s in p_std["stages"]}
    assert "hout" not in st_std
    sav_std = st_std["sensitivity"]["argv"]
    assert sav_std[sav_std.index("--emit-hout") + 1] == str(work / "hout")
    assert sav_std[sav_std.index("--hout-sums") + 1] == "split"
    cav_std = st_std["convert"]["argv"]
    assert cav_std[cav_std.index("--rounding") + 1] == "twosided"
    assert cav_std[cav_std.index("--hout") + 1] == str(work / "hout")
    assert cav_std[cav_std.index("--hout-sums") + 1] == "split"

    # 2. --fast-conversion MoE (multi-GPU 0,1): 128x2 fused H_out on shards & merge, 2-sided convert, no hout stage
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    p_fc_mg = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.2", "--fast-conversion", "--calib", str(cdir),
        "--work", str(work), "--gpus", "0,1", "--dry-run",
    ]))
    st_fc_mg = {s["name"]: s for s in p_fc_mg["stages"]}
    assert "hout" not in st_fc_mg
    mg_s = st_fc_mg["sensitivity"]["multi_gpu"]
    assert len(mg_s["shards"]) == 2
    for idx, sh in enumerate(mg_s["shards"]):
        assert sh["argv"][sh["argv"].index("--emit-hout") + 1] == str(work / "sensitivity" / f"shard_{idx}" / "hout")
        assert sh["argv"][sh["argv"].index("--hout-sums") + 1] == "split"
        assert sh["argv"][sh["argv"].index("--max-rows") + 1] == "128"
        assert sh["argv"][sh["argv"].index("--probes") + 1] == "2"
    assert mg_s["merge_argv"][mg_s["merge_argv"].index("--emit-hout") + 1] == str(work / "hout")
    assert st_fc_mg["convert"]["argv"][st_fc_mg["convert"]["argv"].index("--rounding") + 1] == "twosided"
    assert st_fc_mg["convert"]["argv"][st_fc_mg["convert"]["argv"].index("--hout") + 1] == str(work / "hout")

    # 3. External --hout supplied: skip --emit-hout AND skip standalone hout stage
    p_ext = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--hout", str(ext_hout),
        "--work", str(work), "--device", "cpu", "--dry-run",
    ]))
    st_ext = {s["name"]: s for s in p_ext["stages"]}
    assert "hout" not in st_ext
    assert "--emit-hout" not in st_ext["sensitivity"]["argv"]
    assert st_ext["convert"]["argv"][st_ext["convert"]["argv"].index("--hout") + 1] == str(ext_hout)

    # 4. Dense structural default keeps standalone hout unchanged
    p_dense = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(dense_dir), str(out), "--bpw", "4.0", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert [s["name"] for s in p_dense["stages"]] == ["hout", "convert", "verify"]

    # 5. Looped MoE keeps standalone hout unchanged (even with --sensitivity-method fisher)
    for extra in ((), ("--sensitivity-method", "fisher")):
        p_loop = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(looped_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), *extra, "--device", "cpu", "--dry-run",
        ]))
        st_loop = {s["name"]: s for s in p_loop["stages"]}
        assert "hout" in st_loop
        assert "--emit-hout" not in st_loop["sensitivity"]["argv"]

    # 6. Non-Fisher MoE (fixed --bits 4) keeps standalone hout (standard) and onesided (--fast-conversion)
    p_bits_std = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bits", "4", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert [s["name"] for s in p_bits_std["stages"]] == ["hout", "convert", "verify"]
    p_bits_fc = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bits", "4", "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert [s["name"] for s in p_bits_fc["stages"]] == ["convert", "verify"]
    assert p_bits_fc["stages"][0]["argv"][p_bits_fc["stages"][0]["argv"].index("--rounding") + 1] == "onesided"

    # 7. --personalize multi-GPU: emits hout_general & hout_personal, adds blend_hout, skips standalone hout
    p_pers_mg = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--personalize", str(pdata),
        "--work", str(work), "--gpus", "0,1", "--dry-run",
    ]))
    st_pmg = {s["name"]: s for s in p_pers_mg["stages"]}
    assert "hout" not in st_pmg
    assert "blend_hout" in st_pmg
    assert st_pmg["sensitivity"]["multi_gpu"]["merge_argv"][-1] == str(work / "hout_general")
    assert st_pmg["sensitivity_personal"]["multi_gpu"]["merge_argv"][-1] == str(work / "hout_personal")
    bh_av = st_pmg["blend_hout"]["argv"]
    assert bh_av[bh_av.index("--blend-dirs") + 1 : bh_av.index("--blend-dirs") + 3] == [
        str(work / "hout_general"), str(work / "hout_personal"),
    ]
    assert bh_av[bh_av.index("--weights") + 1] == "0.75,0.25"
    assert bh_av[bh_av.index("--out") + 1] == str(work / "hout")
    assert bh_av[bh_av.index("--text-dir") + 1] == str(work / "calib_personal_blend")
    assert st_pmg["convert"]["argv"][st_pmg["convert"]["argv"].index("--hout") + 1] == str(work / "hout")
    assert st_pmg["convert"]["argv"][st_pmg["convert"]["argv"].index("--hout-sums") + 1] == "split"


def test_plan_signature_pathfree_with_fused_hout_and_personalize(tmp_path: Path, monkeypatch) -> None:
    """Moving --work produces identical plan_signature across fused single-GPU, multi-GPU, and --personalize plans."""
    moe_dir = _make_stub_moe(tmp_path / "moe", n_layers=4, n_experts=8)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    pdata = tmp_path / "personal.jsonl"
    pdata.write_text('{"text": "personal trace"}\n', encoding="utf-8")
    out = tmp_path / "out"
    w1, w2 = tmp_path / "work_alpha", tmp_path / "nested" / "work_beta"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    for extra in (
        ["--device", "cpu"],
        ["--gpus", "0,1"],
        ["--fast-conversion", "--gpus", "0,1"],
        ["--personalize", str(pdata), "--gpus", "0,1"],
    ):
        p1 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--work", str(w1), *extra, "--dry-run",
        ]))
        p2 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--work", str(w2), *extra, "--dry-run",
        ]))
        assert fq_quantize.plan_signature(p1) == fq_quantize.plan_signature(p2), extra

    # Toggling --low-disk-noresume / --keep-work preserves plan_signature with fused H_out
    p_def = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--work", str(w1), "--device", "cpu", "--dry-run",
    ]))
    p_ld = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--work", str(w1),
        "--low-disk-noresume", "--device", "cpu", "--dry-run",
    ]))
    p_kw = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--work", str(w1),
        "--keep-work", "--device", "cpu", "--dry-run",
    ]))
    assert "--hout-internal" in next(s for s in p_ld["stages"] if s["name"] == "convert")["argv"]
    assert fq_quantize.plan_signature(p_def) == fq_quantize.plan_signature(p_ld) == fq_quantize.plan_signature(p_kw)

    # External --hout paths remain strictly bound in plan_signature
    h_ext1, h_ext2 = tmp_path / "ext_h1", tmp_path / "ext_h2"
    for d in (h_ext1, h_ext2):
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"arith": {"experts": "off", "sums": "split"}}), encoding="utf-8")
    pe1 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--hout", str(h_ext1), "--device", "cpu", "--dry-run",
    ]))
    pe2 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.5", "--calib", str(cdir), "--hout", str(h_ext2), "--device", "cpu", "--dry-run",
    ]))
    assert fq_quantize.plan_signature(pe1) != fq_quantize.plan_signature(pe2)
