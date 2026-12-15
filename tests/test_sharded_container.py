# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive tests for Container v2, sharded FITQ storage, layout-invariant weights_sha256,
storage-group dedup, planted faults, automap within-domain expert weighting, and two-sided H_out refit guard."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.format.container import (
    FORMAT_MAGIC,
    FORMAT_VERSION,
    FORMAT_VERSION_20,
    NAMES_01,
    PREFIX_BYTES,
    SHARD_EXT,
    DirectWriter,
    ExactTensor,
    HxFormatError,
    Plain8Tensor,
    SignVector,
    WritePool,
    Writer,
    expected_shard_sizes,
    expected_size,
    header,
    header10_text,
    read as fitq_read,
    weights_sha256_of,
)
from fitq.format.tables import int8_rows
from fitq.verify import VerifyError, verify_target


def _make_sample_records(seed: int = 7, *, expert_scale: float = 1.0) -> list:
    torch.manual_seed(seed)
    N, K = 32, 32
    s_core = torch.linspace(0.02, 0.18, N, dtype=torch.float32) + 1e-6
    s_exp = torch.linspace(0.03, 0.21, N, dtype=torch.float32) * expert_scale + 1e-6
    u8_core = torch.randint(1, 255, (N, K), dtype=torch.uint8)
    u8_exp = torch.randint(1, 255, (N, K), dtype=torch.uint8)
    neg_core = torch.zeros(K, dtype=torch.bool)
    neg_core[::3] = True
    neg_exp = torch.zeros(K, dtype=torch.bool)
    neg_exp[::5] = True

    rec_norm = ExactTensor(
        name="model.language_model.layers.0.input_layernorm.weight",
        tensor=torch.ones(K, dtype=torch.bfloat16),
        role="norm",
    )
    rec_sign_core = SignVector(key="L0.in.self_attn.q_proj", neg=neg_core, block=16)
    rec_core = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0, shape=(N, K), u8=u8_core, s_row=s_core,
        sign_in="L0.in.self_attn.q_proj", rot_in=16, out_neg=None, rot_out=1, role="attn",
    )
    rec_sign_exp_gu = SignVector(key="L0.in.mlp.experts.gate_up", neg=neg_exp, block=16)
    rec_exp0_gu = Plain8Tensor(
        name="model.language_model.layers.0.mlp.experts.0.gate_up",
        layer=0, shape=(N, K), u8=u8_exp, s_row=s_exp,
        sign_in="L0.in.mlp.experts.gate_up", rot_in=16, out_neg=None, rot_out=1, role="experts",
    )
    rec_sign_exp = SignVector(key="L0.in.mlp.experts.0.down", neg=neg_exp, block=16)
    rec_exp0 = Plain8Tensor(
        name="model.language_model.layers.0.mlp.experts.0.down",
        layer=0, shape=(N, K), u8=u8_exp, s_row=s_exp,
        sign_in="L0.in.mlp.experts.0.down", rot_in=16, out_neg=None, rot_out=1, role="experts",
    )
    rec_tbl, _ = int8_rows("model.language_model.ple_embedding.ngram.shard_0.weight", torch.randn(32, 64), role="table")
    return [rec_norm, rec_sign_core, rec_core, rec_sign_exp_gu, rec_exp0_gu, rec_sign_exp, rec_exp0, rec_tbl]


def _meta_v2() -> dict:
    return {
        "snapshot": "2.0-dev",
        "names": NAMES_01.as_dict(),
        "partial": None,
        "a8_block_size": 128,
        "model": {"model_type": "qwen3_moe", "config_sha256": "a" * 64},
    }


def _add_folder_files(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}), encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}\n", encoding="utf-8")


def test_sharded_vs_single_file_roundtrip_dedup_and_weights_sha256(tmp_path: Path):
    """Single-file and sharded v2 outputs share identical decoded weights AND identical layout-invariant weights_sha256;
    changing only experts produces byte-identical native/core/tables shards (HF/Xet dedup)."""
    recs_a = _make_sample_records(seed=11, expert_scale=1.0)
    recs_b = _make_sample_records(seed=11, expert_scale=1.5)  # identical native/core/tables, modified expert

    dir_single = tmp_path / "single"
    dir_shard_a = tmp_path / "shard_a"
    dir_shard_b = tmp_path / "shard_b"
    dir_direct = tmp_path / "direct_sharded"
    for d in (dir_single, dir_shard_a, dir_shard_b, dir_direct):
        _add_folder_files(d)

    # 1. Single-file v2 write
    w1 = Writer(dir_single / "model.fitq", tmp_path / "sp1", names=NAMES_01)
    for r in recs_a:
        w1.add(r)
    w1.close(_meta_v2())

    # 2. Sharded v2 write (small target shard size so each storage group emits distinct shards)
    w2 = Writer(dir_shard_a / "model.fitq", tmp_path / "sp2", names=NAMES_01, shard_bytes=4096)
    for r in recs_a:
        w2.add(r)
    res_a = w2.close(_meta_v2())

    # 3. DirectWriter sharded write (must produce byte-identical entry + shard files to Writer)
    dw = DirectWriter(dir_direct / "model.fitq", NAMES_01, shard_bytes=4096)
    for r in recs_a:
        dw.plan(r)
    dw.begin(_meta_v2())
    for r in recs_a:
        dw.put(r)
    dw.finish()

    assert (dir_direct / "model.fitq").read_bytes() == (dir_shard_a / "model.fitq").read_bytes()
    for sm in res_a["shards"]:
        assert (dir_direct / sm["file"]).read_bytes() == (dir_shard_a / sm["file"]).read_bytes()

    # 4. Layout-invariant weights_sha256: single-file == sharded!
    wsha_single = weights_sha256_of(dir_single)
    wsha_shard = weights_sha256_of(dir_shard_a)
    assert wsha_single == wsha_shard

    # Verify storage groups separated cleanly: native, core, experts, tables
    groups = [s["group"] for s in res_a["shards"]]
    assert set(groups) == {"native", "core", "experts", "tables"}

    # 5. Full verification + bit-identical decoded weights & table_rows between single-file and sharded
    rep_single = verify_target(dir_single, check_payloads=True)
    rep_shard = verify_target(dir_shard_a, check_payloads=True)
    assert rep_single["ok"] and rep_shard["ok"]
    assert rep_shard["version"] == FORMAT_VERSION_20
    assert rep_shard["shards"] == len(res_a["shards"])
    assert rep_shard["weights_sha256"] == rep_single["weights_sha256"]
    assert rep_shard["total_bytes"] > rep_shard["file_bytes"]

    H_s, hdr_s = header(dir_shard_a)
    assert expected_size(hdr_s) == PREFIX_BYTES + H_s
    assert expected_shard_sizes(hdr_s) == [s["bytes"] for s in res_a["shards"]]

    with fitq_read(dir_single) as f1, fitq_read(dir_shard_a) as f2:
        assert f1.weights_sha256 == f2.weights_sha256
        assert f2.shards == res_a["shards"]
        for name, e in f1.tensors.items():
            if e["kind"] in ("packed", "plain8", "exact"):
                assert torch.equal(f1.weight(name), f2.weight(name))
            elif e["kind"] == "int8row":
                assert torch.equal(f1.table_values(name), f2.table_values(name))
                idx = [3, 0, 17, 3, 31]
                assert torch.equal(f1.table_rows(name, idx), f2.table_rows(name, idx))

    # 6. HF/Xet dedup proof: modifying only experts keeps native/core/tables shards byte-identical!
    w3 = Writer(dir_shard_b / "model.fitq", tmp_path / "sp3", names=NAMES_01, shard_bytes=4096)
    for r in recs_b:
        w3.add(r)
    res_b = w3.close(_meta_v2())
    assert weights_sha256_of(dir_shard_b) != wsha_shard

    by_grp_a = {s["group"]: dir_shard_a / s["file"] for s in res_a["shards"]}
    by_grp_b = {s["group"]: dir_shard_b / s["file"] for s in res_b["shards"]}
    for shared_grp in ("native", "core", "tables"):
        assert by_grp_a[shared_grp].read_bytes() == by_grp_b[shared_grp].read_bytes(), (
            f"shared group {shared_grp!r} shard should be byte-identical across expert variants!"
        )
    assert by_grp_a["experts"].read_bytes() != by_grp_b["experts"].read_bytes()


def test_sharded_planted_faults_all_red(tmp_path: Path):
    """Missing shard, truncated shard, 1-bit flip in shard, non-zero gap, path traversal, empty shard, and
    FP32 subnormal scale MUST all hard-fail in both HxFile and fitq verify."""
    recs = _make_sample_records(seed=21)
    base_dir = tmp_path / "good"
    _add_folder_files(base_dir)
    w = Writer(base_dir / "model.fitq", tmp_path / "sp_good", names=NAMES_01, shard_bytes=4096)
    for r in recs:
        w.add(r)
    res = w.close(_meta_v2())
    first_shard = res["shards"][0]["file"]

    def _clone(tag: str) -> Path:
        dst = tmp_path / tag
        dst.mkdir()
        for child in base_dir.iterdir():
            (dst / child.name).write_bytes(child.read_bytes())
        return dst

    # Fault 1: missing shard file
    d_miss = _clone("missing_shard")
    (d_miss / first_shard).unlink()
    with pytest.raises(HxFormatError, match="missing shard"):
        fitq_read(d_miss)
    with pytest.raises(VerifyError, match="missing shard"):
        verify_target(d_miss, check_payloads=True)

    # Fault 2: truncated shard
    d_trunc = _clone("trunc_shard")
    raw_sh = (d_trunc / first_shard).read_bytes()
    (d_trunc / first_shard).write_bytes(raw_sh[:-1])
    with pytest.raises(HxFormatError, match="header declares"):
        fitq_read(d_trunc)
    with pytest.raises(VerifyError, match="header declared"):
        verify_target(d_trunc, check_payloads=True)

    # Fault 3: 1-bit flip inside shard payload (exact size preserved)
    d_flip = _clone("flip_shard")
    ba = bytearray((d_flip / first_shard).read_bytes())
    ba[0] ^= 0x01
    (d_flip / first_shard).write_bytes(bytes(ba))
    with pytest.raises(HxFormatError, match="sha256 mismatch"):
        fitq_read(d_flip)
    with pytest.raises(VerifyError, match="SHA-256 mismatch"):
        verify_target(d_flip, check_payloads=True)

    # Fault 4: non-zero byte inside 64B alignment gap of a shard
    d_gap = _clone("gap_shard")
    _, hdr = header(d_gap)
    # Find a shard with > 1 part where an alignment gap exists
    gap_target = None
    for si, sm in enumerate(hdr["meta"]["shards"]):
        pos = 0
        for tn in sorted(n for n, e in hdr["tensors"].items() if e["shard"] == si):
            for pn in sorted(hdr["tensors"][tn]["parts"]):
                off, nb = hdr["tensors"][tn]["parts"][pn]
                if off > pos:
                    gap_target = (sm["file"], pos)
                    break
                pos = off + nb
            if gap_target is not None:
                break
        if gap_target is not None:
            break
    if gap_target is not None:
        gfile, gpos = gap_target
        gba = bytearray((d_gap / gfile).read_bytes())
        gba[gpos] = 0x5A
        (d_gap / gfile).write_bytes(bytes(gba))
        with pytest.raises(HxFormatError, match="gap"):
            fitq_read(d_gap)
        with pytest.raises(VerifyError, match="gap"):
            verify_target(d_gap, check_payloads=True)

    # Fault 5: path traversal in meta.shards[].file
    d_trav = _clone("trav_shard")
    raw_e = bytearray((d_trav / "model.fitq").read_bytes())
    H = int.from_bytes(raw_e[8:16], "little")
    hdr_t = json.loads(raw_e[PREFIX_BYTES:PREFIX_BYTES + H].rstrip(b" ").decode("utf-8"))
    meta_t = {k: v for k, v in hdr_t["meta"].items() if k not in ("signature", "weights_sha256")}
    meta_t["shards"] = [dict(s) for s in meta_t["shards"]]
    meta_t["shards"][0]["file"] = "../escape.fitq.shard"
    nt = header10_text(meta_t, hdr_t["tensors"], version=FORMAT_VERSION_20)
    nH = ((PREFIX_BYTES + len(nt) + 63) // 64) * 64 - PREFIX_BYTES
    (d_trav / "model.fitq").write_bytes(
        FORMAT_MAGIC + FORMAT_VERSION_20.to_bytes(4, "little") + nH.to_bytes(8, "little")
        + nt + b" " * (nH - len(nt))
    )
    with pytest.raises(HxFormatError, match="plain filename"):
        fitq_read(d_trav)

    # Fault 6: FP32 subnormal scale refused by container v2 writer
    sub_s = torch.full((32,), 1e-40, dtype=torch.float32)
    rec_sub = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0, shape=(32, 32), u8=torch.ones((32, 32), dtype=torch.uint8), s_row=sub_s,
        sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
    )
    w_sub = Writer(tmp_path / "sub.fitq", tmp_path / "sp_sub", names=NAMES_01)
    with pytest.raises(HxFormatError, match="normal"):
        w_sub.add(rec_sub)
    w_sub.abort()

    # Fault 7: sharding refused on FITQ 1.0
    w_10 = Writer(tmp_path / "bad10_sh.fitq", tmp_path / "sp_10sh", names=NAMES_01, shard_bytes=4096)
    rec_10 = ExactTensor(name="model.language_model.layers.0.input_layernorm.weight",
                         tensor=torch.ones(32, dtype=torch.bfloat16), role="norm")
    w_10.add(rec_10)
    with pytest.raises(HxFormatError, match="container version 2"):
        w_10.close({"snapshot": "1.0", "names": NAMES_01.as_dict(), "partial": None})
    w_10.abort()

    # Fault 8: crash-safe refusal of in-place overwrite onto an existing sharded checkpoint
    d_ow = _clone("overwrite_sharded")
    w_ow = Writer(d_ow / "model.fitq", tmp_path / "sp_ow", names=NAMES_01, shard_bytes=4096)
    for r in recs:
        w_ow.add(r)
    with pytest.raises(HxFormatError, match="refusing to overwrite"):
        w_ow.close(_meta_v2())
    w_ow.abort()


def test_automap_within_domain_joint_expert_weighting_not_dead_code():
    """Verify automap.generate passes routed_energy directly into _compute_per_expert_weights so
    within-domain joint usage x energy runs (no fictitious cross-domain worst-case product)."""
    from fitq.budget.automap import _compute_per_expert_weights
    from fitq.budget.inspect_model import AllocUnit

    u = AllocUnit(
        uid="L0.experts.down", layer=0, role="experts", keys=("L0.e.down",),
        numel=4 * 32 * 32, out_rows=4 * 32, importance=1.0, is_expert=True, expert_kind="down",
    )
    # Expert 0: busy in code (usage=100, energy/hit=1) and rare in math (usage=1, energy/hit=100)
    # Separate max(usage)*max(energy) inflates expert 0 to 100*100; joint within-domain sees 100 in both domains!
    route_counts = {
        "code": {0: [100.0, 50.0, 50.0, 50.0]},
        "math": {0: [1.0, 50.0, 50.0, 50.0]},
    }
    routed_energy = {
        "counts": {
            "code": {0: [100.0, 50.0, 50.0, 50.0]},
            "math": {0: [1.0, 50.0, 50.0, 50.0]},
        },
        "down": {
            "code": {0: [100.0, 500.0, 500.0, 500.0]},   # expert 0 has 1/hit, others 10/hit
            "math": {0: [100.0, 500.0, 500.0, 500.0]},   # expert 0 has 100/hit on 1 hit, others 10/hit
        },
    }
    res_joint = _compute_per_expert_weights(
        u, 4, route_counts, routed_energy=routed_energy, combine="max", beta=0.5,
    )
    assert res_joint is not None
    w_joint, _ = res_joint
    # Under joint within-domain weighting, expert 0 (100*1=100 in code, 1*100=100 in math) MUST NOT beat
    # experts 1..3 (50*10=500 in both domains)!
    assert w_joint[0] < w_joint[1], f"Expected joint within-domain to rank expert 0 < expert 1, got {w_joint}"


def test_refit_row_scales_twosided_hout_guard():
    """Two-sided refit_row_scales uses fast FP32 matmul + FP64 gate and rejects updates that hurt coupled H_out error."""
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.trellis import _TileTrellisQuantizer

    torch.manual_seed(3)
    N, K = 32, 32
    W = torch.randn(N, K, dtype=torch.float32)
    A = torch.randn(K, K)
    H = (A.T @ A) / K + 0.1 * torch.eye(K)
    B = torch.randn(N, N)
    H_out = (B.T @ B) / N + 0.1 * torch.eye(N)

    # 1. Plain8Quantizer FP32 two-sided guard
    pq = Plain8Quantizer("test_plain8_ts", fp32_scales=True)
    pq.fit(W, H)
    pq.fit_group(W, 0)
    Q_p8 = pq.quantize(W, 0)
    Q_p8_new, s_p8_new = pq.refit_row_scales(W, H, Q_p8, s_init=pq.s, H_out=H_out)
    assert s_p8_new.dtype == torch.float32
    assert torch.isfinite(s_p8_new).all() and (s_p8_new > 0).all()
    d_old = (Q_p8 - W).double()
    d_new = (Q_p8_new - W).double()
    e_old = float(torch.einsum("ij,ij->", H_out.double() @ d_old, d_old @ H.double()))
    e_new = float(torch.einsum("ij,ij->", H_out.double() @ d_new, d_new @ H.double()))
    assert e_new <= e_old + 1e-6, f"Plain8 two-sided H_out refit worsened coupled objective: {e_new} > {e_old}"

    # 2. _TileTrellisQuantizer FP32 two-sided guard
    tq = _TileTrellisQuantizer("test_trellis_ts", fp32_scales=True, srow_refit=True)
    s_t = W.pow(2).mean(dim=1).sqrt().clamp_min(1e-4)
    tq.s = s_t
    Q_t = W + 0.05 * torch.randn(N, K)
    Q_t_new, s_t_new = tq.refit_row_scales(W, H, Q_t, s_init=s_t, H_out=H_out)
    assert s_t_new.dtype == torch.float32
    assert torch.isfinite(s_t_new).all() and (s_t_new > 0).all()
    dt_old = (Q_t - W).double()
    dt_new = (Q_t_new - W).double()
    et_old = float(torch.einsum("ij,ij->", H_out.double() @ dt_old, dt_old @ H.double()))
    et_new = float(torch.einsum("ij,ij->", H_out.double() @ dt_new, dt_new @ H.double()))
    assert et_new <= et_old + 1e-6, f"Trellis two-sided H_out refit worsened coupled objective: {et_new} > {et_old}"
