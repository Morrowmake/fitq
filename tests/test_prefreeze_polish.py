# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Pre-freeze polish & audit-closure unit + planted-fault RED tests for FITQ 2.0-dev."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

from fitq.budget import automap
from fitq.budget.auto_sensitivity import HEAD_FQ6_VS_PLAIN6_RATIO, HEAD_T6_VS_PLAIN6_RATIO
from fitq.budget.probe_math import HEAD_STANDIN_CALIB_20, calibrate_head_curve_point
from fitq.convert import drafter as fq_drafter
from fitq.format import container as hx
from fitq.format.hadamard import native_tp_compatibility
from fitq.format.header import HxFormatError, Names
from fitq.format.records import ExactTensor, Plain8Tensor, SignVector
from fitq.format.reader import load as hx_load, read as hx_read
from fitq.text.long_calib import select_long_context_rows
from fitq.verify import verify_target


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, object] = {}
    off = 0
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        bpe = 2 if dtype in ("BF16", "F16") else 4
        nb = n * bpe
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)


def _make_qwen4_like_host_table_spec(tmp_path: Path, *, with_host_tables: bool = True) -> Path:
    """Header-only synthetic Qwen4-35B-A3B-scale safetensors spec (~35B GPU + optional ~21B host PLE tables)."""
    mdir = tmp_path / ("qwen4_host_tbl" if with_host_tables else "qwen4_no_tbl")
    mdir.mkdir()
    D, V, E, I_e, L = 2048, 248320, 256, 512, 40
    cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe",
            "hidden_size": D,
            "intermediate_size": 2048,
            "moe_intermediate_size": I_e,
            "shared_expert_intermediate_size": 512,
            "num_hidden_layers": L,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "num_experts": E,
            "num_experts_per_tok": 8,
            "vocab_size": V,
            "tie_word_embeddings": False,
        },
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    p0 = "model.language_model."
    tensors: dict[str, tuple[str, list[int]]] = {
        f"{p0}embed_tokens.weight": ("BF16", [V, D]),
        "lm_head.weight": ("BF16", [V, D]),
        f"{p0}norm.weight": ("BF16", [D]),
        # MTP layer (omitted with mtp="omit")
        "mtp.fc.weight": ("BF16", [D, 2 * D]),
    }
    if with_host_tables:
        # ~21.0B host-offloaded PLE n-gram lookup tables across 40 layers (21e9 * 1 B = 21.0 GB in int8row)
        for l in range(L):
            tensors[f"{p0}layers.{l}.ple.ple_embedding.ngram_embedding.shard_0.weight"] = ("BF16", [4_101_562, 128])
            tensors[f"{p0}layers.{l}.ple.ple_embedding.layer_multipliers"] = ("F32", [128])
    for l in range(L):
        lp = f"{p0}layers.{l}."
        tensors[f"{lp}input_layernorm.weight"] = ("BF16", [D])
        tensors[f"{lp}post_attention_layernorm.weight"] = ("BF16", [D])
        tensors[f"{lp}self_attn.q_proj.weight"] = ("BF16", [4096, D])
        tensors[f"{lp}self_attn.k_proj.weight"] = ("BF16", [1024, D])
        tensors[f"{lp}self_attn.v_proj.weight"] = ("BF16", [1024, D])
        tensors[f"{lp}self_attn.o_proj.weight"] = ("BF16", [D, 4096])
        tensors[f"{lp}mlp.gate.weight"] = ("BF16", [E, D])
        tensors[f"{lp}mlp.shared_expert.gate_proj.weight"] = ("BF16", [512, D])
        tensors[f"{lp}mlp.shared_expert.up_proj.weight"] = ("BF16", [512, D])
        tensors[f"{lp}mlp.shared_expert.down_proj.weight"] = ("BF16", [D, 512])
        tensors[f"{lp}mlp.experts.gate_up_proj"] = ("BF16", [E, 2 * I_e, D])
        tensors[f"{lp}mlp.experts.down_proj"] = ("BF16", [E, D, I_e])
    _write_fake_safetensors(mdir / "model.safetensors", tensors)
    return mdir


def _make_small_dense_spec(tmp_path: Path) -> Path:
    mdir = tmp_path / "small_dense"
    mdir.mkdir()
    D, I, V, L = 256, 512, 8192, 2
    cfg = {
        "model_type": "qwen2",
        "hidden_size": D,
        "intermediate_size": I,
        "num_hidden_layers": L,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": V,
        "tie_word_embeddings": False,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [V, D]),
        "lm_head.weight": ("BF16", [V, D]),
        "model.norm.weight": ("BF16", [D]),
    }
    for l in range(L):
        lp = f"model.layers.{l}."
        tensors[f"{lp}input_layernorm.weight"] = ("BF16", [D])
        tensors[f"{lp}post_attention_layernorm.weight"] = ("BF16", [D])
        tensors[f"{lp}self_attn.q_proj.weight"] = ("BF16", [D, D])
        tensors[f"{lp}self_attn.k_proj.weight"] = ("BF16", [D // 2, D])
        tensors[f"{lp}self_attn.v_proj.weight"] = ("BF16", [D // 2, D])
        tensors[f"{lp}self_attn.o_proj.weight"] = ("BF16", [D, D])
        tensors[f"{lp}mlp.gate_proj.weight"] = ("BF16", [I, D])
        tensors[f"{lp}mlp.up_proj.weight"] = ("BF16", [I, D])
        tensors[f"{lp}mlp.down_proj.weight"] = ("BF16", [D, I])
    _write_fake_safetensors(mdir / "model.safetensors", tensors)
    return mdir


# ---------------------------------------------------------------------------------------------------- Fix 1
def test_automap_target_gb_distinguishes_gpu_weights_from_host_tables(tmp_path: Path):
    mdir_tbl = _make_qwen4_like_host_table_spec(tmp_path, with_host_tables=True)
    mdir_no = _make_qwen4_like_host_table_spec(tmp_path, with_host_tables=False)

    # Tight GPU budgets (10..24 GB) previously failed with "below the 0.5-bit floor for 55.96B kept params (need >= 24.80 GB)"
    for gb in (10.0, 14.0, 18.0, 24.0):
        res = automap.generate(mdir_tbl, target_gb=gb, fmt="2.0-dev", mtp="omit", allow_lowbit=True)
        s = res["summary"]
        assert s["has_table"] is True
        assert s["host_table_gb"] > 20.0
        assert s["gpu_weights_gb"] <= gb + 1e-3
        assert s["disk_gb"] == pytest.approx(s["gpu_weights_gb"] + s["host_table_gb"], abs=1e-3)
        assert s["kept_gpu_params"] < 36_000_000_000
        assert s["host_table_params"] > 20_000_000_000
        # GPU allocation matches identical model without host tables
        s_no = automap.generate(mdir_no, target_gb=gb, fmt="2.0-dev", mtp="omit", allow_lowbit=True)["summary"]
        assert s["gpu_weights_gb"] == pytest.approx(s_no["gpu_weights_gb"], abs=1e-4)
        assert s["predicted_bpw"] == pytest.approx(s_no["predicted_bpw"], abs=1e-4)
        assert s_no["host_table_gb"] == 0.0
        assert s_no["gpu_weights_gb"] == pytest.approx(s_no["disk_gb"], abs=1e-4)

    # FITQ 1.0 --target-gb also respects GPU floor cleanly (e.g. 14 GB GPU + 21 GB host table)
    s10 = automap.generate(mdir_tbl, target_gb=14.0, fmt="1.0", mtp="omit", allow_lowbit=True)["summary"]
    assert s10["gpu_weights_gb"] <= 14.0 + 1e-3
    assert s10["disk_gb"] > 34.0

    # Planted-fault RED controls: impossible GPU floor / ceiling still refused loudly with clear GPU vs host-table msg
    with pytest.raises(automap.AutoMapError, match=r"kept GPU params.*host tables \+"):
        automap.generate(mdir_tbl, target_gb=1.0, fmt="2.0-dev", mtp="omit", allow_lowbit=True)
    with pytest.raises(automap.AutoMapError, match=r"exceeds the 8-bit ceiling.*kept GPU params.*host tables \+"):
        automap.generate(mdir_tbl, target_gb=50.0, fmt="2.0-dev", mtp="omit", allow_lowbit=True)
    # Without host tables, original message wording stays intact
    with pytest.raises(automap.AutoMapError, match=r"below the 0\.5-bit floor for \d+\.\d+B kept params \(need >="):
        automap.generate(mdir_no, target_gb=1.0, fmt="2.0-dev", mtp="omit", allow_lowbit=True)


# ---------------------------------------------------------------------------------------------------- Fix 2
def test_lm_head_fq6_standin_calibration_and_tight_vram_trade(tmp_path: Path):
    # Measured stand-in raw points: kl_p8 = 7.84e-5, kl_p6 * ratio = 3.30e-4 (uncalibrated delta = 2.516e-4)
    kl_p8_raw = 7.84e-5
    kl_p6_raw = 3.30e-4 / HEAD_FQ6_VS_PLAIN6_RATIO

    c20 = calibrate_head_curve_point(kl_p6_raw, kl_p8_raw, head_ratio=HEAD_FQ6_VS_PLAIN6_RATIO, fmt="2.0-dev")
    assert set(c20) == {"fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8"}
    assert c20["8"] == pytest.approx(kl_p8_raw * HEAD_STANDIN_CALIB_20, rel=1e-6)
    assert c20["fq6"] == pytest.approx(3.30e-4 * HEAD_STANDIN_CALIB_20, rel=1e-6)
    assert c20["fq4"] > c20["fq4p5"] > c20["fq5"] > c20["fq5p5"] > c20["fq6"] > c20["8"]
    delta_20 = c20["fq6"] - c20["8"]
    assert delta_20 == pytest.approx(0.0001258, rel=1e-3)
    # Ratio fq6/plain8 is preserved
    assert (c20["fq6"] / c20["8"]) == pytest.approx(3.30e-4 / 7.84e-5, rel=1e-4)

    # Frozen FITQ 1.0 stays at 1.0x unchanged
    c10 = calibrate_head_curve_point(3.30e-4 / HEAD_T6_VS_PLAIN6_RATIO, kl_p8_raw, head_ratio=HEAD_T6_VS_PLAIN6_RATIO, fmt="1.0")
    assert set(c10) == {"t6", "8"}
    assert c10["8"] == pytest.approx(kl_p8_raw, rel=1e-6)
    assert c10["t6"] == pytest.approx(3.30e-4, rel=1e-6)

    # Monotonic clamp when kl_p6 * ratio < kl_p8; planted fault on unsupported fmt
    c_clamped = calibrate_head_curve_point(1e-8, 1e-4, head_ratio=HEAD_FQ6_VS_PLAIN6_RATIO, fmt="2.0-dev")
    assert c_clamped["fq6"] == c_clamped["8"]
    with pytest.raises(ValueError, match="unsupported FITQ format"):
        calibrate_head_curve_point(1e-3, 1e-4, head_ratio=0.25, fmt="3.0")

    # End-to-end DP check: with calibrated cheap head delta vs steep trunk damage, tight target_gb trades lm_head to fq6
    mdir = _make_small_dense_spec(tmp_path)
    info = automap.inspect_model(mdir, fmt="2.0-dev")
    w_order = automap.WIDTH_ORDER_20
    w_mse = automap.WIDTH_MSE_20
    sens_units = {u.uid: {w: float(w_mse[w]) * 10.0 for w in w_order} for u in info["units"]}
    sens_units["head"] = c20
    sdir = tmp_path / "sens_head"
    sdir.mkdir()
    (sdir / "sensitivity.json").write_text(
        json.dumps({"format": "fitq-sensitivity/1", "fitq_format": "2.0-dev", "units": sens_units}),
        encoding="utf-8",
    )
    ref_4b = automap.generate(mdir, bpw=4.0, fmt="2.0-dev")["summary"]["gpu_weights_gb"]
    tight = automap.generate(
        mdir, target_gb=ref_4b * 0.96, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True,
    )
    assert tight["summary"]["head_width"] in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    tight_fq6 = automap.generate(
        mdir, target_gb=ref_4b * 0.96, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir,
        allow_lowbit=True, role_widths=["lm_head=fq6,8"],
    )
    assert tight_fq6["summary"]["head_width"] == "fq6"


# ---------------------------------------------------------------------------------------------------- Fix 3
def test_native_tp_a8_block_and_fused_gate_up_halves(tmp_path: Path):
    # 1. a8_block_size check on col_sharded slice: K=512, rot_in=64 allows TP=8 without A8, refuses TP=8 with a8=128
    assert 8 in native_tp_compatibility([(512, 64)], a8_block_size=None)
    assert native_tp_compatibility([(512, 64)], a8_block_size=128) == [1, 2, 4]
    assert native_tp_compatibility([(1024, 64)], a8_block_size=128) == [1, 2, 4, 8]

    # 2. Fused gate_up halves checked individually: 2I=1024 (I=512), rot_out=128 -> TP=8 gives 64/half (refused!)
    assert 8 in native_tp_compatibility([(4096, 128)], row_sharded=[(1024, 128)], a8_block_size=128)
    assert native_tp_compatibility([(4096, 128)], fused_gate_up=[(1024, 128)], a8_block_size=128) == [1, 2, 4]

    # Planted-fault RED controls: odd fused gate_up dim cannot split across any TP > 1; invalid a8_block_size raises
    assert native_tp_compatibility([(4096, 128)], fused_gate_up=[(1026, 16)]) == [1]
    for bad_a8 in (0, -128, True):
        with pytest.raises(ValueError, match="a8_block_size"):
            native_tp_compatibility([(512, 64)], a8_block_size=bad_a8)

    # 3. Real Container v2 verify_target checks both a8_block_size and gate_up halves
    def _plain8_rec(name: str, rows: int, cols: int, rot_in: int, rot_out: int, sign_key: str, *, layer: int = 0, role: str = "mlp"):
        u8 = torch.full((rows, cols), 129, dtype=torch.uint8)
        s = torch.ones(rows, dtype=torch.float32)
        out_s = torch.zeros(rows, dtype=torch.bool) if rot_out > 1 else None
        return Plain8Tensor(
            name=name, layer=layer, shape=(rows, cols), u8=u8, s_row=s,
            sign_in=sign_key, rot_in=rot_in, out_neg=out_s, rot_out=rot_out, role=role,
        )

    names_dense = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    p_v2 = tmp_path / "fused_v2.fitq"
    recs = [
        SignVector("L0.in.self_attn.o_proj", torch.zeros(512, dtype=torch.bool), 64),
        SignVector("L0.in.mlp.gate_up_proj", torch.zeros(256, dtype=torch.bool), 128),
        _plain8_rec("model.layers.0.self_attn.o_proj.weight", 256, 512, 64, 1, "L0.in.self_attn.o_proj", role="attn"),
        _plain8_rec("model.layers.0.mlp.gate_up_proj.weight", 1024, 256, 128, 128, "L0.in.mlp.gate_up_proj", role="mlp"),
    ]
    hx.write(
        p_v2, recs,
        {"snapshot": "2.0-dev", "partial": None, "names": names_dense.as_dict(), "a8_block_size": 128},
        spool_dir=tmp_path / "sp1",
    )
    rep = verify_target(p_v2, require_folder_files=False)
    assert rep["ok"] is True
    assert rep["native_tp"] == [1, 2, 4]

    # 4. Ungated Ergo-like expert pair (.gate_up [512, 256] paired with .down [256, 512]): NOT halved -> TP=4 valid!
    p_ergo = tmp_path / "ergo_tp_v2.fitq"
    names_ergo = Names("layers.", "feed_forward.experts", "tok_embeddings.weight", "output.weight")
    recs_ergo = [
        SignVector("L0.in.feed_forward.experts.gate_up", torch.zeros(256, dtype=torch.bool), 128),
        SignVector("L0.in.feed_forward.experts.0.down", torch.zeros(512, dtype=torch.bool), 128),
        _plain8_rec("layers.0.feed_forward.experts.0.gate_up", 512, 256, 128, 128, "L0.in.feed_forward.experts.gate_up", role="experts"),
        _plain8_rec("layers.0.feed_forward.experts.0.down", 256, 512, 128, 1, "L0.in.feed_forward.experts.0.down", role="experts"),
    ]
    hx.write(
        p_ergo, recs_ergo,
        {"snapshot": "2.0-dev", "partial": None, "names": names_ergo.as_dict(), "a8_block_size": 128},
        spool_dir=tmp_path / "sp2",
    )
    rep_ergo = verify_target(p_ergo, require_folder_files=False)
    assert rep_ergo["ok"] is True
    assert rep_ergo["native_tp"] == [1, 2, 4]


# ---------------------------------------------------------------------------------------------------- Fix 4
def test_drafter_and_reader_refuse_partial_and_trim_checkpoints(tmp_path: Path):
    names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    cfg_sha = "a" * 64
    base_recs = [ExactTensor(name="model.layers.0.input_layernorm.weight", tensor=torch.ones(16, dtype=torch.bfloat16), role="norms")]

    p_complete = tmp_path / "complete.fitq"
    p_partial = tmp_path / "partial.fitq"
    p_trim = tmp_path / "trimmed.fitq"
    p_drafter = tmp_path / "drafter.fitq"

    hx.write(
        p_complete, base_recs,
        {"snapshot": "2.0-dev", "partial": None, "names": names.as_dict(), "model": {"model_type": "qwen4_moe", "config_sha256": cfg_sha}},
        spool_dir=tmp_path / "sp_c",
    )
    hx.write(
        p_partial, base_recs,
        {"snapshot": "2.0-dev", "partial": {"layers": [0]}, "names": names.as_dict(), "model": {"model_type": "qwen4_moe", "config_sha256": cfg_sha}},
        spool_dir=tmp_path / "sp_p",
    )
    hx.write(
        p_trim, base_recs,
        {
            "snapshot": "2.0-dev", "partial": None, "trim": {"layers": 1, "source_layers": 4},
            "names": names.as_dict(), "model": {"model_type": "qwen4_moe", "config_sha256": cfg_sha},
        },
        spool_dir=tmp_path / "sp_t",
    )
    ident = fq_drafter.target_identity(p_complete)
    assert ident == {"model_type": "qwen4_moe", "config_sha256": cfg_sha}

    hx.write(
        p_drafter,
        [ExactTensor(name="draft.norm.weight", tensor=torch.ones(16, dtype=torch.bfloat16), role="drafter")],
        {"snapshot": "2.0-dev", "partial": None, "names": names.as_dict(), "drafter": {"target": ident}},
        spool_dir=tmp_path / "sp_d",
    )

    # Complete pairs cleanly; partial & trim targets are REFUSED in both target_identity() and pairs()
    ok_c, _ = fq_drafter.pairs(p_drafter, p_complete)
    assert ok_c is True

    with pytest.raises(SystemExit, match="partial"):
        fq_drafter.target_identity(p_partial)
    with pytest.raises(SystemExit, match="trimmed"):
        fq_drafter.target_identity(p_trim)

    ok_p, why_p = fq_drafter.pairs(p_drafter, p_partial)
    assert ok_p is False and "partial" in why_p
    ok_t, why_t = fq_drafter.pairs(p_drafter, p_trim)
    assert ok_t is False and "trimmed" in why_t

    # reader.read() surfaces partial/trim clearly; reader.load() refuses both by default and allows opt-in
    with hx_read(p_complete) as fc, hx_read(p_partial) as fp, hx_read(p_trim) as ft:
        assert fc.partial is None and fc.trim is None and fc.is_complete_model is True
        assert fp.partial == {"layers": [0]} and fp.trim is None and fp.is_complete_model is False
        assert ft.partial is None and ft.trim == {"layers": 1, "source_layers": 4} and ft.is_complete_model is False

    with pytest.raises(HxFormatError, match="layer-set"):
        hx_load(p_partial)
    with pytest.raises(HxFormatError, match="trimmed"):
        hx_load(p_trim)

    with hx_load(p_partial, allow_partial=True) as fp_ok:
        assert fp_ok.partial == {"layers": [0]}
    with hx_load(p_trim, allow_trim=True) as ft_ok:
        assert ft_ok.trim == {"layers": 1, "source_layers": 4}
    with hx_load(p_trim, allow_partial=True) as ft_ok2:
        assert ft_ok2.trim is not None


# ---------------------------------------------------------------------------------------------------- Fix 5
def test_long_calib_disjoint_offset_and_fair_subdomain_redistribution():
    def _encode_batch(_tok, texts: list[str]) -> list[list[int]]:
        return [[int(x) for x in t.split()] for t in texts]

    def _doc_kl_mask(_cdoc, _txt, ids, _tok):
        return [True] * len(ids)

    # 1. Disjoint offset test: doc0 has 160 tokens, its [0:32] prefix is in exclude_rows -> must select [32:128]!
    doc0_ids = list(range(1000, 1160))
    doc1_ids = list(range(2000, 2120))
    exclude = [doc0_ids[:32]]
    by_cat = {"long_context": [" ".join(map(str, doc0_ids)), " ".join(map(str, doc1_ids))]}
    by_docs = {"long_context": [None, None]}
    by_sds = {"long_context": ["sd_a", "sd_a"]}

    rows, lens, cats, _sds = select_long_context_rows(
        by_cat, by_docs, by_sds, None,
        long_rows=2, long_seq_len=96, min_seq_len=32, seed=0, pad_id=0,
        encode_batch=_encode_batch, doc_kl_mask=_doc_kl_mask, exclude_rows=exclude,
    )
    assert len(rows) == 2 and lens == [96, 96] and cats == ["long_context", "long_context"]
    base_pref = tuple(doc0_ids[:32])
    assert all(tuple(r[:32]) != base_pref for r in rows)
    assert doc0_ids[32:128] in rows
    assert doc1_ids[:96] in rows

    # 2. Fair water-filling quota redistribution: A=8 full, B=8 full, C=1 full, D=0 full, want=10 -> all 10 full!
    texts_q, docs_q, sds_q = [], [], []
    base_tok = 10_000
    for sd, count in (("A", 8), ("B", 8), ("C", 1), ("D", 0)):
        for _ in range(count):
            texts_q.append(" ".join(str(base_tok + k) for k in range(110)))
            docs_q.append(None)
            sds_q.append(sd)
            base_tok += 200
    rows_q, lens_q, _cats_q, out_sds_q = select_long_context_rows(
        {"long_context": texts_q}, {"long_context": docs_q}, {"long_context": sds_q}, None,
        long_rows=10, long_seq_len=96, min_seq_len=32, seed=7, pad_id=0,
        encode_batch=_encode_batch, doc_kl_mask=_doc_kl_mask,
    )
    assert len(rows_q) == 10 and lens_q == [96] * 10
    counts = {sd: out_sds_q.count(sd) for sd in ("A", "B", "C", "D")}
    assert counts["C"] == 1 and counts["D"] == 0
    assert counts["A"] + counts["B"] == 9
    assert abs(counts["A"] - counts["B"]) == 1  # fair 5/4 split of remaining 9 slots!


def test_ergo_ungated_experts_gate_up_and_v2_up_reader_consistency(tmp_path: Path):
    names = Names("layers.", "feed_forward.experts", "tok_embeddings.weight", "output.weight")

    def _mk_exp(name: str, rows: int, cols: int, s_key: str):
        return Plain8Tensor(
            name=name, layer=0, shape=(rows, cols),
            u8=torch.full((rows, cols), 130, dtype=torch.uint8),
            s_row=torch.ones(rows, dtype=torch.float32),
            sign_in=s_key, rot_in=16, out_neg=None, rot_out=1, role="experts",
        )

    # Both canonical .gate_up + .down and Container v2 .up + .down read cleanly
    for up_suf in ("gate_up", "up"):
        p_out = tmp_path / f"ergo_{up_suf}.fitq"
        recs = [
            SignVector("L0.in.feed_forward.experts.gate_up", torch.zeros(16, dtype=torch.bool), 16),
            SignVector("L0.in.feed_forward.experts.0.down", torch.zeros(32, dtype=torch.bool), 16),
            _mk_exp(f"layers.0.feed_forward.experts.0.{up_suf}", 32, 16, "L0.in.feed_forward.experts.gate_up"),
            _mk_exp("layers.0.feed_forward.experts.0.down", 16, 32, "L0.in.feed_forward.experts.0.down"),
        ]
        hx.write(
            p_out, recs,
            {"snapshot": "2.0-dev", "partial": None, "names": names.as_dict(), "a8_block_size": 128},
            spool_dir=tmp_path / f"sp_{up_suf}",
        )
        with hx_load(p_out) as f:
            ex = f.experts(0)
            assert ex is not None
            assert tuple(ex["gate_up_proj"].shape) == (1, 32, 16)
            assert tuple(ex["down_proj"].shape) == (1, 16, 32)
            assert f.input_rotation(0, f"feed_forward.experts.0.{up_suf}") is not None
            assert f.input_rotation(0, "feed_forward.experts.0.down") is not None

    # Planted-fault RED control: mixing .gate_up and .up on the same layer must be refused
    p_bad = tmp_path / "ergo_mixed.fitq"
    recs_bad = [
        SignVector("L0.in.feed_forward.experts.gate_up", torch.zeros(16, dtype=torch.bool), 16),
        SignVector("L0.in.feed_forward.experts.0.down", torch.zeros(32, dtype=torch.bool), 16),
        SignVector("L0.in.feed_forward.experts.1.down", torch.zeros(32, dtype=torch.bool), 16),
        _mk_exp("layers.0.feed_forward.experts.0.gate_up", 32, 16, "L0.in.feed_forward.experts.gate_up"),
        _mk_exp("layers.0.feed_forward.experts.0.down", 16, 32, "L0.in.feed_forward.experts.0.down"),
        _mk_exp("layers.0.feed_forward.experts.1.up", 32, 16, "L0.in.feed_forward.experts.gate_up"),
        _mk_exp("layers.0.feed_forward.experts.1.down", 16, 32, "L0.in.feed_forward.experts.1.down"),
    ]
    hx.write(
        p_bad, recs_bad,
        {"snapshot": "2.0-dev", "partial": None, "names": names.as_dict(), "a8_block_size": 128},
        spool_dir=tmp_path / "sp_bad",
    )
    with pytest.raises(HxFormatError, match="experts must be"):
        hx_load(p_bad)
