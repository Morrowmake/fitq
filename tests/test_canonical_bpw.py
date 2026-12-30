# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for the single canonical text-decoder ``final_bpw`` definition across FITQ 2.0.

Verifies:
  1. Exact EXL3-parity formula ``sum(numel * code_bits) / sum(numel)`` over quantized text-decoder
     linear weights only; mutating ``lm_head``, ``embed_tokens``, ``vision``, ``mtp``/drafter,
     host ``table``/``table_const``, ``norms``, ``router``, ``signs``, or pad tensors leaves
     ``final_bpw`` 0.000 unchanged.
  2. Single source of truth: ``automap`` / ``plan``, ``fitq_manifest.json`` (``Writer`` and
     ``DirectWriter``), ``fitq verify``, and ``model_card.py`` (``README.md``) all agree identically.
  3. Existing checkpoints without ``meta["final_bpw"]`` (including frozen ``vectors_v2/``) fall back
     seamlessly to the exact same computed ``final_bpw``.
  4. Low-bitrate ``--bpw 1.75`` targeting produces ``final_bpw`` ~ 1.75 cleanly without distortion
     from ``lm_head``, vision, MTP, embeddings, or host tables.
  5. Planted-fault RED controls catch invalid ``meta["final_bpw"]`` values in ``fitq verify``.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

from fitq import cli_ux, plan as fq_plan, verify as fq_verify
from fitq.budget import automap, memory as mem
from fitq.convert.model_card import (
    summarize_manifest_for_model_card,
    write_model_card,
)
from fitq.format import header as hx
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    DirectWriter,
    ExactTensor,
    NAMES_01,
    Names,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    Writer,
)
from fitq.format.tables import TableRowsTensor

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_packed_record(
    name: str,
    code_name: str,
    shape: tuple[int, int],
    *,
    layer: int = 0,
    role: str = "attn",
) -> PackedTensor:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    rows, cols = shape
    st = torch.zeros((rows // 16, cols // 16, 256 // cc.V), dtype=torch.int64)
    return PackedTensor(
        name=name,
        layer=layer,
        shape=shape,
        states=st,
        s_row=torch.ones(rows, dtype=torch.float32) * 0.1,
        code=cc.describe(),
        sign_in=None,
        rot_in=1,
        out_neg=None,
        rot_out=1,
        role=role,
    )


def _make_plain8_record(
    name: str,
    shape: tuple[int, int],
    *,
    layer: int = 0,
    role: str = "attn",
) -> Plain8Tensor:
    rows, cols = shape
    return Plain8Tensor(
        name=name,
        layer=layer,
        shape=shape,
        u8=torch.full((rows, cols), 128, dtype=torch.uint8),
        s_row=torch.ones(rows, dtype=torch.float32) * 0.1,
        sign_in=None,
        rot_in=1,
        out_neg=None,
        rot_out=1,
        role=role,
    )


def _make_packedrow_record(
    name: str,
    code_name: str,
    shape: tuple[int, int],
    *,
    role: str,
) -> TableRowsTensor:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    rows, cols = shape
    return TableRowsTensor(
        name=name,
        kind="packedrow",
        shape=shape,
        scale=torch.ones(rows, dtype=torch.float16) * 0.1,
        data=torch.zeros((rows, cols // cc.V), dtype=torch.int64),
        code=cc.describe(),
        role=role,
    )


def _build_folder_with_records(
    out_dir: Path,
    tmp_path: Path,
    records: list,
    *,
    use_direct: bool = False,
    names: Names = NAMES_01,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"snapshot": "2.0-dev", "names": names.as_dict(), "partial": None, "a8_block_size": 128}
    if use_direct:
        w = DirectWriter(out_dir, names=names)
        try:
            for r in records:
                w.plan(r)
            w.begin(meta)
            for r in records:
                w.put(r)
            w.finish()
        finally:
            w.abort()
    else:
        w = Writer(out_dir, tmp_path / f"sp_{out_dir.name}", names=names)
        try:
            for r in records:
                w.add(r)
            w.close(meta)
        finally:
            w.abort()
    (out_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "quantization_config": hx.quantization_config_dict(snapshot="2.0-dev")}),
        encoding="utf-8",
    )
    (out_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return out_dir


def test_exl3_exact_formula_invariance_to_non_decoder_tensors():
    """Mutating lm_head, embed_tokens, vision, mtp, table, norms, routers, signs, or pads leaves final_bpw 0.000 unchanged."""
    base_tensors = {
        # Quantized text decoder linears:
        # 64*64=4096 at fq2 (2.0), 64*64=4096 at fq3 (3.0), 64*32=2048 at plain8 (8.0), 32*64=2048 at packedrow fq1p5 (1.5)
        # sum(numel*bits) = 4096*2 + 4096*3 + 2048*8 + 2048*1.5 = 8192 + 12288 + 16384 + 3072 = 39936
        # sum(numel) = 4096 + 4096 + 2048 + 2048 = 12288
        # exact raw_bpw = 39936 / 12288 = 3.25
        "model.layers.0.self_attn.q_proj.weight": {"kind": "packed", "code": "fq2", "shape": [64, 64], "role": "attn"},
        "model.layers.0.mlp.gate_proj.weight": {"kind": "packed", "code": "fq3", "shape": [64, 64], "role": "mlp"},
        "model.layers.0.self_attn.o_proj.weight": {"kind": "plain8", "shape": [64, 32], "role": "attn"},
        "model.layers.0.custom_linear.weight": {"kind": "packedrow", "code": "fq1p5", "shape": [32, 64], "role": "mlp"},
    }
    raw_base, params_base = mem.compute_manifest_decoder_bpw(base_tensors)
    assert params_base == 12288
    assert raw_base == pytest.approx(3.25, abs=1e-12)
    assert mem.resolve_manifest_final_bpw(None, base_tensors) == 3.25

    # Now add giant non-decoder tensors of every excluded category & storage kind
    noisy_variants = [
        # lm_head (by role and by name without role)
        {**base_tensors, "lm_head.weight": {"kind": "plain8", "shape": [256000, 4096], "role": "head"}},
        {**base_tensors, "lm_head.weight": {"kind": "packed", "code": "fq6", "shape": [256000, 4096], "role": "other"}},
        {**base_tensors, "output.weight": {"kind": "packed", "code": "fq4", "shape": [256000, 4096], "role": "other"}},
        # embed_tokens (int8row, packedrow, exact, with and without role)
        {**base_tensors, "model.embed_tokens.weight": {"kind": "int8row", "shape": [256000, 4096], "role": "embedding"}},
        {**base_tensors, "model.embed_tokens.weight": {"kind": "packedrow", "code": "fq4", "shape": [256000, 4096], "role": "embedding"}},
        {**base_tensors, "model.language_model.embed_tokens.weight": {"kind": "packedrow", "code": "fq6", "shape": [256000, 4096]}},
        # vision (role and name-based, packed and plain8)
        {**base_tensors, "model.visual.blocks.0.attn.qkv.weight": {"kind": "packed", "code": "fq6", "shape": [4096, 4096], "role": "vision"}},
        {**base_tensors, "vision_tower.encoder.layers.0.fc1.weight": {"kind": "plain8", "shape": [4096, 4096], "role": "other"}},
        # mtp / drafter (mtp, mtp_experts, mtp_fc, drafter, name-only)
        {**base_tensors, "mtp.layers.0.self_attn.q_proj.weight": {"kind": "packed", "code": "fq6", "shape": [4096, 4096], "role": "mtp"}},
        {**base_tensors, "mtp.layers.0.mlp.experts.0.down": {"kind": "packed", "code": "fq6", "shape": [4096, 4096], "role": "mtp_experts"}},
        {**base_tensors, "mtp.fc.weight": {"kind": "plain8", "shape": [4096, 4096], "role": "mtp_fc"}},
        {**base_tensors, "drafter.layers.0.fc.weight": {"kind": "packed", "code": "fq6", "shape": [4096, 4096], "role": "drafter"}},
        {**base_tensors, "model.mtp.layers.0.mlp.gate_proj.weight": {"kind": "packed", "code": "fq6", "shape": [4096, 4096]}},
        # host tables (PLE / Engram)
        {**base_tensors, "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": {"kind": "packedrow", "code": "fq4", "shape": [100000, 128], "role": "table"}},
        {**base_tensors, "model.ple_embedding.ngram.fq6.weight": {"kind": "packedrow", "code": "fq6", "shape": [100000, 128]}},
        {**base_tensors, "model.layers.0.ple.table_idx": {"kind": "exact", "shape": [100000], "role": "table_const"}},
        # norms, routers, biases, scales, signs, pad, exact BF16 decoder weight
        {
            **base_tensors,
            "model.layers.0.input_layernorm.weight": {"kind": "exact", "shape": [4096], "role": "norms"},
            "model.layers.0.mlp.gate.weight": {"kind": "exact", "shape": [256, 4096], "role": "router"},
            "model.layers.0.self_attn.q_proj.bias": {"kind": "plain8", "shape": [4096], "role": "other"},
            "L0.in.self_attn.q_proj": {"kind": "signs", "shape": [4096], "role": "signs"},
            "__fitq_shard_pad_0": {"kind": "plain8", "shape": [4096, 4096], "role": "other"},
            "model.layers.0.linear_attn.in_proj_a.weight": {"kind": "exact", "shape": [64, 4096], "role": "linear_gate"},
        },
    ]
    for idx, variant in enumerate(noisy_variants):
        raw_v, params_v = mem.compute_manifest_decoder_bpw(variant)
        assert params_v == params_base, f"variant {idx}: params changed ({params_v} != {params_base})"
        assert raw_v == pytest.approx(raw_base, abs=0.0), f"variant {idx}: raw_bpw drifted ({raw_v} != {raw_base})"
        assert mem.resolve_manifest_final_bpw(None, variant) == 3.25


def _make_stub_model_with_aux(mdir: Path, *, is_moe: bool = False) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    D, V, L = 128, 512, 4
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        "model.visual.blocks.0.attn.qkv.weight": ([D * 3, D], "BF16"),
        "mtp.layers.0.self_attn.q_proj.weight": ([D, D], "BF16"),
    }
    if not is_moe:
        cfg = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": L,
            "hidden_size": D,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": V,
        }
        for l in range(L):
            p = f"model.layers.{l}."
            tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
            tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
            tensors[p + "mlp.gate_proj.weight"] = ([256, D], "BF16")
            tensors[p + "mlp.up_proj.weight"] = ([256, D], "BF16")
            tensors[p + "mlp.down_proj.weight"] = ([D, 256], "BF16")
            tensors[p + "input_layernorm.weight"] = ([D], "BF16")
            tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    else:
        n_exp, topk, I_e = 16, 4, 128
        cfg = {
            "architectures": ["MixtralForCausalLM"],
            "model_type": "mixtral",
            "num_hidden_layers": L,
            "hidden_size": D,
            "intermediate_size": I_e,
            "num_local_experts": n_exp,
            "num_experts_per_tok": topk,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": V,
        }
        for l in range(L):
            p = f"model.layers.{l}."
            tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
            tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
            tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
            tensors[p + "block_sparse_moe.gate.weight"] = ([n_exp, D], "BF16")
            for e in range(n_exp):
                ep = f"{p}block_sparse_moe.experts.{e}."
                tensors[ep + "w1.weight"] = ([I_e, D], "BF16")
                tensors[ep + "w3.weight"] = ([I_e, D], "BF16")
                tensors[ep + "w2.weight"] = ([D, I_e], "BF16")
            tensors[p + "input_layernorm.weight"] = ([D], "BF16")
            tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_st_header(mdir / "model.safetensors", tensors)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


@pytest.mark.parametrize("use_direct", [False, True])
def test_single_source_of_truth_plan_manifest_verify_model_card(tmp_path: Path, use_direct: bool):
    """automap/plan, fitq_manifest.json, fitq verify, and model_card.py README.md all report the exact same final_bpw."""
    mdir = _make_stub_model_with_aux(tmp_path / f"src_{int(use_direct)}", is_moe=False)
    p_args = fq_plan.parser().parse_args([str(mdir), "--bpw", "3.5", "--json"])
    plan_doc = fq_plan.compute_plan(mdir, fq_plan.parse_targeting_options(p_args))
    am_doc = automap.generate(mdir, bpw=3.5, fmt="2.0-dev")

    plan_bpw = plan_doc["summary"]["final_bpw"]
    assert plan_bpw == am_doc["summary"]["final_bpw"]
    assert plan_bpw == round(am_doc["summary"]["predicted_bpw"], 2)
    plan_tbl = fq_plan.format_plan_table(plan_doc)
    assert f"{plan_bpw:.2f} bpw" in plan_tbl
    assert "(total " not in plan_tbl  # no competing second bpw number in plan table

    # Build an actual FITQ 2.0 checkpoint with the EXACT width_map assignments from automap,
    # PLUS giant lm_head (plain8), embed_tokens (packedrow fq4), vision (fq6), mtp (fq6), table (packedrow fq3), and norms!
    groups = am_doc["width_map"]["groups"]
    info = automap.inspect_model(mdir, fmt="2.0-dev")
    hdr_tensors = automap.read_safetensors_headers(mdir)
    records = []
    for u in info["units"]:
        for key in u.keys:
            w_spell = groups[key]
            tname = f"{key}.weight"
            sh = tuple(hdr_tensors[tname]["shape"])
            if w_spell == "8":
                records.append(_make_plain8_record(tname, sh, layer=u.layer, role=u.role))
            else:
                records.append(_make_packed_record(tname, w_spell, sh, layer=u.layer, role=u.role))

    # Add all non-decoder tensors that MUST NOT shift final_bpw:
    records.append(_make_plain8_record("lm_head.weight", (512, 128), layer=-1, role="head"))
    records.append(_make_packedrow_record("model.embed_tokens.weight", "fq4", (512, 128), role="embedding"))
    records.append(_make_packed_record("model.visual.blocks.0.attn.qkv.weight", "fq6", (384, 128), layer=-1, role="vision"))
    records.append(_make_packed_record("mtp.layers.0.self_attn.q_proj.weight", "fq6", (128, 128), layer=-1, role="mtp"))
    records.append(_make_packedrow_record("model.ple_embedding.ngram.fq3.weight", "fq3", (32, 64), role="table"))
    records.append(ExactTensor(name="model.norm.weight", tensor=torch.ones(128, dtype=torch.bfloat16), role="norms"))

    llama_names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    out_dir = _build_folder_with_records(
        tmp_path / f"ckpt_{int(use_direct)}", tmp_path, records, use_direct=use_direct, names=llama_names,
    )

    # 1. fitq_manifest.json meta["final_bpw"]
    man = json.loads((out_dir / "fitq_manifest.json").read_text(encoding="utf-8"))
    assert man["meta"]["final_bpw"] == plan_bpw

    # 2. fitq verify receipt + formatted receipt
    rec = fq_verify.verify_target(out_dir)
    assert rec["ok"] is True
    assert rec["final_bpw"] == plan_bpw
    rec_txt = fq_verify.format_receipt(rec)
    assert f"Average width:     {plan_bpw:.2f} bpw" in rec_txt

    # 3. model_card.py summary + README.md title
    mc_sum = summarize_manifest_for_model_card(out_dir)
    assert mc_sum["final_bpw"] == plan_bpw
    readme_p = write_model_card(out_dir, base_model_hint="AcmeOrg/Acme-Test")
    assert readme_p is not None
    readme_txt = readme_p.read_text(encoding="utf-8")
    assert f"# Acme-Test (FITQ 2.0 — {plan_bpw:.2f} bpw)" in readme_txt
    assert "Loader Compatibility" not in readme_txt
    assert "Effective" not in readme_txt


def test_legacy_manifest_without_meta_final_bpw_and_frozen_vectors_fallback(tmp_path: Path):
    """Older manifests missing meta['final_bpw'] fall back seamlessly to the exact same computed final_bpw."""
    records = [
        _make_packed_record("model.language_model.layers.0.self_attn.q_proj.weight", "fq3", (64, 64), layer=0, role="attn"),
        _make_packed_record("model.language_model.layers.0.self_attn.o_proj.weight", "fq4", (64, 64), layer=0, role="attn"),
        _make_plain8_record("lm_head.weight", (64, 64), layer=-1, role="head"),
        ExactTensor(name="model.language_model.layers.0.input_layernorm.weight", tensor=torch.ones(64, dtype=torch.bfloat16), role="norms"),
    ]
    out_dir = _build_folder_with_records(tmp_path / "ckpt_legacy", tmp_path, records, use_direct=False)

    # Confirm Writer wrote meta["final_bpw"] == 3.5 first
    man_p = out_dir / "fitq_manifest.json"
    hdr = json.loads(man_p.read_text(encoding="utf-8"))
    assert hdr["meta"]["final_bpw"] == 3.5

    # Strip meta["final_bpw"] and re-sign manifest to simulate a pre-existing checkpoint
    old_meta = {k: v for k, v in hdr["meta"].items() if k not in ("final_bpw", "signature", "weights_sha256")}
    man_p.write_bytes(hx.header10_text(old_meta, hdr["tensors"], version=hx.FORMAT_VERSION_20))
    assert "final_bpw" not in json.loads(man_p.read_text(encoding="utf-8"))["meta"]

    rec = fq_verify.verify_target(out_dir)
    assert rec["ok"] is True
    assert rec["final_bpw"] == 3.5

    mc_sum = summarize_manifest_for_model_card(out_dir)
    assert mc_sum["final_bpw"] == 3.5
    readme_p = write_model_card(out_dir, base_model_hint="AcmeOrg/Legacy-Model")
    assert readme_p is not None
    assert "# Legacy-Model (FITQ 2.0 — 3.50 bpw)" in readme_p.read_text(encoding="utf-8")

    # Frozen vectors_v2/single and vectors_v2/sharded (no meta.final_bpw) agree identically
    v_single = fq_verify.verify_target(REPO_ROOT / "vectors_v2" / "single")
    v_sharded = fq_verify.verify_target(REPO_ROOT / "vectors_v2" / "sharded")
    mc_single = summarize_manifest_for_model_card(REPO_ROOT / "vectors_v2" / "single")
    mc_sharded = summarize_manifest_for_model_card(REPO_ROOT / "vectors_v2" / "sharded")
    assert v_single["final_bpw"] is not None
    assert v_single["final_bpw"] == v_sharded["final_bpw"] == mc_single["final_bpw"] == mc_sharded["final_bpw"]


@pytest.mark.parametrize("is_moe", [False, True])
def test_low_bpw_1p75_targeting_unaffected_by_head_vision_mtp_embedding(tmp_path: Path, is_moe: bool):
    """Targeting --bpw 1.75 hits final_bpw ~ 1.75 and stays invariant to vision/mtp/embedding modes."""
    mdir = _make_stub_model_with_aux(tmp_path / f"lowbpw_{int(is_moe)}", is_moe=is_moe)
    res_a = automap.generate(mdir, bpw=1.75, vision="fq6", mtp="exact", embedding="int8", fmt="2.0-dev")
    res_b = automap.generate(mdir, bpw=1.75, vision="omit", mtp="omit", embedding="exact", fmt="2.0-dev")

    fbpw_a = res_a["summary"]["final_bpw"]
    fbpw_b = res_b["summary"]["final_bpw"]
    assert abs(fbpw_a - 1.75) <= 0.05, f"is_moe={is_moe}: --bpw 1.75 produced final_bpw={fbpw_a}"
    assert fbpw_a == fbpw_b, f"aux storage modes shifted canonical final_bpw: {fbpw_a} != {fbpw_b}"

    # Preflight card renders the same canonical final_bpw
    fake_plan = {
        "model": str(mdir),
        "out": str(tmp_path / "out"),
        "moe": is_moe,
        "sizing": {"final_bpw": fbpw_a, "predicted_bpw": res_a["summary"]["predicted_bpw"], "target_bpw": 1.75},
        "auto_width_map": res_a["summary"],
        "gpus": [],
        "device": "cpu",
    }
    card = cli_ux.format_convert_preflight_card(fake_plan, probe_info={"backend": "cpu", "cpu_count": 4, "gpus": []})
    assert f"{fbpw_a:.2f} bpw" in card


def test_verify_refuses_corrupted_meta_final_bpw_and_handles_zero_decoder_tensors(tmp_path: Path):
    """Planted-fault RED control: corrupted meta.final_bpw is refused; 0-decoder-linear manifests omit final_bpw."""
    records = [
        _make_packed_record("model.language_model.layers.0.self_attn.q_proj.weight", "fq3", (64, 64), layer=0, role="attn"),
    ]
    out_dir = _build_folder_with_records(tmp_path / "ckpt_fault", tmp_path, records, use_direct=False)
    man_p = out_dir / "fitq_manifest.json"
    hdr = json.loads(man_p.read_text(encoding="utf-8"))

    for bad_val in ("bad", -1.0, 0.0, 9.5, True):
        bad_meta = {k: v for k, v in hdr["meta"].items() if k not in ("signature", "weights_sha256")}
        bad_meta["final_bpw"] = bad_val
        man_p.write_bytes(hx.header10_text(bad_meta, hdr["tensors"], version=hx.FORMAT_VERSION_20))
        with pytest.raises(fq_verify.VerifyError, match="meta.final_bpw"):
            fq_verify.verify_target(out_dir)

    # Zero text-decoder linear tensors (exact + drafter only): Writer omits meta["final_bpw"]
    exact_only = [
        ExactTensor(name="model.language_model.layers.0.input_layernorm.weight", tensor=torch.ones(64, dtype=torch.bfloat16), role="norms"),
        _make_packed_record("drafter.layers.0.fc.weight", "fq6", (64, 64), layer=-1, role="drafter"),
    ]
    d_zero = _build_folder_with_records(tmp_path / "ckpt_zero_dec", tmp_path, exact_only, use_direct=False)
    man_zero = json.loads((d_zero / "fitq_manifest.json").read_text(encoding="utf-8"))
    assert "final_bpw" not in man_zero["meta"]
    rec_zero = fq_verify.verify_target(d_zero)
    assert rec_zero["ok"] is True
    assert rec_zero["final_bpw"] is None
    assert "Average width:" not in fq_verify.format_receipt(rec_zero)
