# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for drafter codebook int8row quantization, hot_vocab slicing, and strict verify gates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fitq import verify as fq_verify
from fitq.convert import drafter as fq_drafter
from fitq.format import container as hx
from fitq.format.header import Names
from fitq.format.records import ExactTensor

V = 512
D = 32
RANK = 32
K_HOT = 128


def _make_target(target_dir: Path, vocab: int = V, dim: int = D) -> Path:
    names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    cfg = {
        "model_type": "synth_target",
        "vocab_size": vocab,
        "hidden_size": dim,
        "num_hidden_layers": 1,
    }
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()
    recs = [
        ExactTensor("model.embed_tokens.weight", torch.zeros((vocab, dim), dtype=torch.bfloat16), role="embedding"),
        ExactTensor("lm_head.weight", torch.zeros((vocab, dim), dtype=torch.bfloat16), role="head"),
    ]
    target_dir.mkdir(parents=True, exist_ok=True)
    hx.write(
        target_dir / hx.MANIFEST_NAME,
        recs,
        {
            "snapshot": "2.0",
            "partial": None,
            "names": names.as_dict(),
            "model": {"model_type": "synth_target", "config_sha256": cfg_sha},
        },
        spool_dir=target_dir,
    )
    return target_dir


def _make_src_drafter(
    src_dir: Path,
    vocab: int = V,
    dim: int = D,
    rank: int = RANK,
    *,
    include_embed: bool = False,
) -> tuple[Path, dict[str, np.ndarray]]:
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    cfg = {
        "model_type": "synth_drafter",
        "vocab_size": vocab,
        "draft_vocab_size": vocab,
        "hidden_size": dim,
        "num_hidden_layers": 1,
    }
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    pred = (rng.standard_normal((vocab, rank)) * 0.05).astype(np.float32)
    succ = (rng.standard_normal((vocab, rank)) * 0.05).astype(np.float32)
    tensors = {
        "layers.0.self_attn.q_proj.weight": (rng.standard_normal((dim, dim)) * 0.05).astype(np.float32),
        "candidate_selector.hidden_projection.weight": (rng.standard_normal((rank, dim)) * 0.05).astype(np.float32),
        "candidate_selector.predecessor_codebook": pred,
        "candidate_selector.successor_codebook": succ,
        "norm.weight": np.ones((dim,), dtype=np.float32),
    }
    if include_embed:
        tensors["embed_tokens.weight"] = (rng.standard_normal((vocab, dim)) * 0.05).astype(np.float32)
    st_tensors = {k: torch.from_numpy(v).to(torch.bfloat16) for k, v in tensors.items()}
    from safetensors.torch import save_file as save_torch_file

    save_torch_file(st_tensors, str(src_dir / "model.safetensors"))
    return src_dir, tensors


def _write_hot_vocab_bin(path: Path, ids: np.ndarray) -> Path:
    path.write_bytes(np.asarray(ids, dtype="<u4").tobytes())
    return path


def _write_raw_drafter(
    out_dir: Path,
    target_dir: Path,
    *,
    hv_tensor: torch.Tensor | None,
    hv_meta: dict | None,
    include_hv_meta: bool = True,
    vocab_size: int = V,
    codebooks_sliced: bool = False,
) -> Path:
    ident = fq_drafter.target_identity(target_dir)
    names = Names("layers.", "mlp.experts", "embed_tokens.weight", "lm_head.weight")
    recs = [ExactTensor("norm.weight", torch.ones((D,), dtype=torch.bfloat16), role="drafter")]
    if hv_tensor is not None:
        recs.append(ExactTensor("hot_vocab", hv_tensor, role="drafter"))
    dmeta: dict = {
        "target": ident,
        "source": {"config": {"vocab_size": vocab_size}},
        "linear": "exact",
        "statistics": None,
    }
    if include_hv_meta and hv_meta is not None:
        dmeta["hot_vocab"] = hv_meta
    if codebooks_sliced:
        dmeta["codebooks_sliced_to_hot_vocab"] = True
    out_dir.mkdir(parents=True, exist_ok=True)
    hx.write(
        out_dir / hx.MANIFEST_NAME,
        recs,
        {
            "snapshot": "2.0",
            "partial": None,
            "names": names.as_dict(),
            "drafter": dmeta,
        },
        spool_dir=out_dir,
    )
    return out_dir


def test_drafter_fq4_int8row_sliced_codebooks_e2e(tmp_path: Path):
    target_dir = _make_target(tmp_path / "target")
    src_dir, src_np = _make_src_drafter(tmp_path / "src_drafter", include_embed=True)
    rng = np.random.default_rng(7)
    hot_ids = rng.choice(V, size=K_HOT, replace=False).astype(np.uint32)
    hv_path = _write_hot_vocab_bin(tmp_path / "hot_vocab.bin", hot_ids)
    out_dir = tmp_path / "out_drafter"

    # Parse via CLI parser to verify flags are wired cleanly
    args = fq_drafter.parser().parse_args([
        str(src_dir),
        str(target_dir),
        str(out_dir),
        "--linear", "fq4",
        "--hot-vocab", str(hv_path),
        "--codebook-kind", "int8row",
        "--slice-codebooks-to-hot-vocab",
        "--device", "cpu",
    ])
    assert args.codebook_kind == "int8row"
    assert args.slice_codebooks_to_hot_vocab is True

    fq_drafter.convert(
        args.model,
        args.target,
        args.out,
        linear=args.linear,
        device=args.device,
        hot_vocab=args.hot_vocab,
        codebook_kind=args.codebook_kind,
        slice_codebooks_to_hot_vocab=args.slice_codebooks_to_hot_vocab,
        log=lambda *_: None,
    )

    # 1. Verify passes strictly
    receipt = fq_verify.verify_target(out_dir)
    assert receipt["ok"] is True
    assert receipt["is_drafter"] is True

    # 2. pairs() returns True
    ok, why = fq_drafter.pairs(out_dir, target_dir)
    assert ok is True, why

    # 3. Inspect manifest metadata and tensor records
    _, hdr = hx.header(out_dir / hx.MANIFEST_NAME)
    dmeta = hdr["meta"]["drafter"]
    assert dmeta["codebook_kind"] == "int8row"
    assert dmeta["codebooks_sliced_to_hot_vocab"] is True
    assert dmeta["hot_vocab"]["count"] == K_HOT

    tensors = hdr["tensors"]
    assert tensors["norm.weight"]["kind"] == "exact"
    assert tensors["hot_vocab"]["kind"] == "exact"
    assert tensors["hot_vocab"]["dtype"] == "U32"
    assert tensors["hot_vocab"]["shape"] == [K_HOT]

    # Embedding is quantized to int8row but NOT sliced to hot_vocab
    assert tensors["embed_tokens.weight"]["kind"] == "int8row"
    assert tensors["embed_tokens.weight"]["shape"] == [V, D]

    # Codebooks are int8row and sliced to [K_HOT, RANK] with high cosine similarity
    rdr = hx.read(out_dir / hx.MANIFEST_NAME)
    try:
        for cb_name in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            ent = tensors[cb_name]
            assert ent["kind"] == "int8row"
            assert ent["shape"] == [K_HOT, RANK]
            deq = rdr.table_values(cb_name)
            assert tuple(deq.shape) == (K_HOT, RANK)
            ref_bf16 = torch.from_numpy(src_np[cb_name]).to(torch.bfloat16).float()
            ref_sliced = ref_bf16[torch.from_numpy(hot_ids.astype(np.int64))]
            cos = F.cosine_similarity(deq.reshape(-1), ref_sliced.reshape(-1), dim=0).item()
            assert cos > 0.9999, f"{cb_name}: cosine similarity {cos:.6f} <= 0.9999"
    finally:
        rdr.close()


def test_drafter_defaults_preserve_exact_unsliced_codebooks(tmp_path: Path):
    target_dir = _make_target(tmp_path / "target")
    src_dir, _ = _make_src_drafter(tmp_path / "src_drafter")
    hot_ids = np.arange(K_HOT, dtype=np.uint32)
    hv_path = _write_hot_vocab_bin(tmp_path / "hot_vocab.bin", hot_ids)
    out_dir = tmp_path / "out_default"

    args = fq_drafter.parser().parse_args([str(src_dir), str(target_dir), str(out_dir), "--hot-vocab", str(hv_path)])
    assert args.codebook_kind == "exact"
    assert args.slice_codebooks_to_hot_vocab is False

    fq_drafter.convert(
        src_dir, target_dir, out_dir, linear="int8", hot_vocab=hv_path, device="cpu", log=lambda *_: None
    )
    receipt = fq_verify.verify_target(out_dir)
    assert receipt["ok"] is True

    _, hdr = hx.header(out_dir / hx.MANIFEST_NAME)
    dmeta = hdr["meta"]["drafter"]
    assert "codebook_kind" not in dmeta
    assert "codebooks_sliced_to_hot_vocab" not in dmeta
    for cb_name in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
        assert hdr["tensors"][cb_name]["kind"] == "exact"
        assert hdr["tensors"][cb_name]["shape"] == [V, RANK]


def test_drafter_slice_without_hot_vocab_refuses(tmp_path: Path):
    target_dir = _make_target(tmp_path / "target")
    src_dir, _ = _make_src_drafter(tmp_path / "src_drafter")
    with pytest.raises(SystemExit, match="requires --hot-vocab"):
        fq_drafter.convert(
            src_dir,
            target_dir,
            tmp_path / "out_bad",
            slice_codebooks_to_hot_vocab=True,
            log=lambda *_: None,
        )


def test_verify_hot_vocab_planted_faults_fail_loudly(tmp_path: Path):
    target_dir = _make_target(tmp_path / "target")

    # 1. Duplicate hot_vocab ID
    dup_ids = np.arange(K_HOT, dtype=np.uint32)
    dup_ids[1] = dup_ids[0]
    d_dup = _write_raw_drafter(
        tmp_path / "dup",
        target_dir,
        hv_tensor=torch.from_numpy(dup_ids),
        hv_meta={"tensor": "hot_vocab", "count": K_HOT, "sha256": hashlib.sha256(dup_ids.tobytes()).hexdigest()},
    )
    with pytest.raises(fq_verify.VerifyError, match="duplicate"):
        fq_verify.verify_target(d_dup)

    # 2. K % 128 != 0
    bad_k = 100
    bad_k_ids = np.arange(bad_k, dtype=np.uint32)
    d_mod = _write_raw_drafter(
        tmp_path / "bad_mod",
        target_dir,
        hv_tensor=torch.from_numpy(bad_k_ids),
        hv_meta={"tensor": "hot_vocab", "count": bad_k, "sha256": hashlib.sha256(bad_k_ids.tobytes()).hexdigest()},
    )
    with pytest.raises(fq_verify.VerifyError, match="128"):
        fq_verify.verify_target(d_mod)

    # 3. Out-of-range ID (>= vocab_size)
    oor_ids = np.arange(K_HOT, dtype=np.uint32)
    oor_ids[-1] = V
    d_oor = _write_raw_drafter(
        tmp_path / "oor",
        target_dir,
        hv_tensor=torch.from_numpy(oor_ids),
        hv_meta={"tensor": "hot_vocab", "count": K_HOT, "sha256": hashlib.sha256(oor_ids.tobytes()).hexdigest()},
    )
    with pytest.raises(fq_verify.VerifyError, match="vocab_size"):
        fq_verify.verify_target(d_oor)

    # 4. Metadata count mismatch
    ok_ids = np.arange(K_HOT, dtype=np.uint32)
    ok_sha = hashlib.sha256(ok_ids.tobytes()).hexdigest()
    d_cnt = _write_raw_drafter(
        tmp_path / "cnt_mismatch",
        target_dir,
        hv_tensor=torch.from_numpy(ok_ids),
        hv_meta={"tensor": "hot_vocab", "count": K_HOT * 2, "sha256": ok_sha},
    )
    with pytest.raises(fq_verify.VerifyError, match="count"):
        fq_verify.verify_target(d_cnt)

    # 5. Metadata sha256 mismatch
    d_sha = _write_raw_drafter(
        tmp_path / "sha_mismatch",
        target_dir,
        hv_tensor=torch.from_numpy(ok_ids),
        hv_meta={"tensor": "hot_vocab", "count": K_HOT, "sha256": "0" * 64},
    )
    with pytest.raises(fq_verify.VerifyError, match="sha256 mismatch"):
        fq_verify.verify_target(d_sha)

    # 6. Wrong dtype (I32 instead of U32)
    d_dt = _write_raw_drafter(
        tmp_path / "bad_dtype",
        target_dir,
        hv_tensor=torch.arange(K_HOT, dtype=torch.int32),
        hv_meta={"tensor": "hot_vocab", "count": K_HOT, "sha256": ok_sha},
    )
    with pytest.raises(fq_verify.VerifyError, match="U32"):
        fq_verify.verify_target(d_dt)

    # 7. Missing tensor when metadata set
    d_miss_t = _write_raw_drafter(
        tmp_path / "missing_tensor",
        target_dir,
        hv_tensor=None,
        hv_meta={"tensor": "hot_vocab", "count": K_HOT, "sha256": ok_sha},
    )
    with pytest.raises(fq_verify.VerifyError, match="missing"):
        fq_verify.verify_target(d_miss_t)

    # 8. Missing metadata when tensor present
    d_miss_m = _write_raw_drafter(
        tmp_path / "missing_meta",
        target_dir,
        hv_tensor=torch.from_numpy(ok_ids),
        hv_meta=None,
        include_hv_meta=False,
    )
    with pytest.raises(fq_verify.VerifyError, match="missing"):
        fq_verify.verify_target(d_miss_m)

    # 9. codebooks_sliced_to_hot_vocab true without hot_vocab
    d_sliced_no_hv = _write_raw_drafter(
        tmp_path / "sliced_no_hv",
        target_dir,
        hv_tensor=None,
        hv_meta=None,
        include_hv_meta=False,
        codebooks_sliced=True,
    )
    with pytest.raises(fq_verify.VerifyError, match="hot_vocab is missing"):
        fq_verify.verify_target(d_sliced_no_hv)
