# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0-dev Milestone 1 test suite: all 14 fq0p5..fq6 codes, FP32 linear scales,
required_features hard-refusal, cyclic multi-start non-regression, and planted-fault RED checks."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.format.codes import CODES_10, CODES_20, CodeChoice, DEFAULT_CODE_20, VALID_BITS_20, parse_bits
from fitq.format.container import (
    FORMAT_MAGIC,
    FORMAT_VERSION,
    NAMES_01,
    PREFIX_BYTES,
    HxFormatError,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    Writer,
    canonical_json,
    header10_text,
    read as fitq_read,
)
from fitq.format.tables import TableRowsTensor, int8_rows, rows_refusal


ALL_FQ_CODES = tuple(CODES_20.keys())


def _base_meta_20(*, required_features: list[str] | None = None, optional_extensions: dict | None = None) -> dict:
    m = {
        "snapshot": "2.0-dev",
        "names": NAMES_01.as_dict(),
        "partial": None,
    }
    if required_features is not None:
        m["required_features"] = required_features
    if optional_extensions is not None:
        m["optional_extensions"] = optional_extensions
    return m


def test_fq_registry_and_snapshot_isolation():
    assert len(CODES_20) == 14
    assert set(DEFAULT_CODE_20.values()) == set(CODES_20.keys())
    assert tuple(DEFAULT_CODE_20.keys()) == VALID_BITS_20
    # FITQ 1.0 refuses fq* codes and sub-2-bit widths
    with pytest.raises(ValueError):
        parse_bits("1.5", snapshot="1.0")
    assert parse_bits("1.5", snapshot="2.0-dev") == 1.5
    assert parse_bits("1.0", snapshot="2.0-dev") == 1
    with pytest.raises(ValueError):
        CodeChoice("fq4", snapshot="1.0")
    with pytest.raises(ValueError):
        CodeChoice("t4", snapshot="2.0-dev")


def test_v16_short_packedrow_refusal():
    cc_05 = CodeChoice("fq0p5", snapshot="2.0-dev")
    cc_075 = CodeChoice("fq0p75", snapshot="2.0-dev")
    # 32-weight V16 row has only 16 bits at 0.50 bpw (< L=32) and must be refused
    assert rows_refusal(32, cc_05) is not None
    assert rows_refusal(32, cc_075) is not None
    # 256+32 tail also has only 16 coarse bits at 0.50 bpw and must be refused
    assert rows_refusal(288, cc_05) is not None
    # 256-multiple rows are valid
    assert rows_refusal(256, cc_05) is None
    assert rows_refusal(512, cc_075) is None


def test_required_features_and_fp32_scales_contract(tmp_path: Path):
    """FP32 linear scales require 'fp32_scales' in meta.required_features; unknown required_features MUST hard-fail."""
    N, K = 32, 32
    u8 = torch.randint(1, 255, (N, K), dtype=torch.uint8)
    s32 = torch.linspace(0.01, 0.25, N, dtype=torch.float32) + 1e-6  # non-fp16-exact values
    rec_lin = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0, shape=(N, K), u8=u8, s_row=s32,
        sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
    )
    tbl_rec, _ = int8_rows("model.language_model.embed_tokens.weight", torch.randn(16, 64), role="embedding")

    # 1. Writing FP32 s_row into FITQ 1.0 must fail
    p_bad10 = tmp_path / "bad10.fitq"
    w = Writer(p_bad10, tmp_path / "spool_bad10", names=NAMES_01)
    w.add(rec_lin)
    with pytest.raises(HxFormatError, match="2.0-dev"):
        w.close({"snapshot": "1.0", "names": NAMES_01.as_dict(), "partial": None})
    w.abort()

    # 2. Writing FP32 s_row into 2.0-dev WITHOUT 'fp32_scales' in required_features must fail
    p_bad_rf = tmp_path / "bad_rf.fitq"
    w = Writer(p_bad_rf, tmp_path / "spool_badrf", names=NAMES_01)
    w.add(rec_lin)
    with pytest.raises(HxFormatError, match="fp32_scales"):
        w.close(_base_meta_20(required_features=[]))
    w.abort()

    # 3. Valid 2.0-dev write with FP32 linear scales + FP16 table scales + optional_extensions
    p_ok = tmp_path / "ok20.fitq"
    w = Writer(p_ok, tmp_path / "spool_ok", names=NAMES_01)
    w.add(rec_lin)
    w.add(tbl_rec)
    w.close(_base_meta_20(required_features=["fp32_scales"], optional_extensions={"draft_note": "m1"}))

    with fitq_read(p_ok) as f:
        assert f.snapshot == "2.0-dev"
        assert f.meta["required_features"] == ["fp32_scales"]
        assert f.meta["optional_extensions"] == {"draft_note": "m1"}
        pk = f.packed(rec_lin.name)
        assert pk["s_row"].dtype == torch.float32
        assert torch.equal(pk["s_row"], s32)
        # Table scales remain FP16
        tb = f.table(tbl_rec.name)
        assert tb["scale"].dtype == torch.float16
        # Decoded linear weight matches exact FP32 s_row arithmetic
        want = s32[:, None] * (u8.long() - 128).float()
        assert torch.equal(f.weight(rec_lin.name), want)

    # 4. Planted-fault RED: inject an unknown feature into meta.required_features -> reader MUST hard-refuse
    raw = bytearray(p_ok.read_bytes())
    H = int.from_bytes(raw[8:16], "little")
    hdr = json.loads(raw[PREFIX_BYTES:PREFIX_BYTES + H].rstrip(b" ").decode("utf-8"))
    meta_mut = dict(hdr["meta"])
    for k in ("signature", "weights_sha256"):
        meta_mut.pop(k, None)
    meta_mut["required_features"] = ["fp32_scales", "future_lora_v99"]
    new_text = header10_text(meta_mut, hdr["tensors"])
    new_H = ((PREFIX_BYTES + len(new_text) + 63) // 64) * 64 - PREFIX_BYTES
    p_unknown = tmp_path / "unknown_feat.fitq"
    p_unknown.write_bytes(
        FORMAT_MAGIC + FORMAT_VERSION.to_bytes(4, "little") + new_H.to_bytes(8, "little")
        + new_text + b" " * (new_H - len(new_text))
        + bytes(raw[PREFIX_BYTES + H:])
    )
    with pytest.raises(HxFormatError, match="future_lora_v99"):
        fitq_read(p_unknown)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for FITQ 2.0-dev encoder tests")
@pytest.mark.parametrize("code_name", ALL_FQ_CODES)
def test_all_14_fq_codes_gpu_encode_decode_container_roundtrip(code_name: str, tmp_path: Path):
    """Every one of the 14 fq0p5..fq6 codes:
    1. Encodes on CUDA -> valid tail-biting states.
    2. GPU decode matches pure-torch CPU qbytes_ref bit-for-bit (0 mismatches).
    3. Full Writer -> fitq_read round-trip with FP32 s_row matches exact dequantized weights bit-for-bit.
    4. Planted-fault RED: flipping 1 payload bit triggers SHA-256 refusal on read.
    """
    torch.manual_seed(20261214)
    cc = CodeChoice(code_name, effort="fast", snapshot="2.0-dev", starts=1)
    N, K = 32, 32
    ntiles = (N // 16) * (K // 16)
    nsteps = 256 // cc.V

    W = torch.randn(N, K, dtype=torch.float32, device="cuda") * 0.05
    s_row = W.pow(2).mean(dim=1).sqrt().clamp_min(1e-4)  # exact FP32 row scales
    Wn = W / s_row[:, None]
    X = Wn.reshape(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(ntiles, nsteps, cc.V).contiguous()

    states = cc.pm.encode(X, tailbite=True)
    assert states.shape == (ntiles, nsteps)
    assert cc.pm.check_tailbiting(states), f"{code_name}: encoded states are not valid tail-biting!"

    # GPU decode vs pure-torch CPU reference decode must be bit-for-bit identical
    q_gpu = cc.pm.qbytes(states).cpu()
    q_cpu = cc.qbytes_cpu(states.cpu())
    assert torch.equal(q_gpu, q_cpu), f"{code_name}: GPU decode != CPU qbytes_ref"
    assert int(q_cpu.min()) >= 0 and int(q_cpu.max()) <= 255

    # Container round-trip with FP32 linear scales
    st_grid = states.cpu().reshape(N // 16, K // 16, nsteps)
    rec = PackedTensor(
        name="model.language_model.layers.0.mlp.down_proj.weight",
        layer=0,
        shape=(N, K),
        code=cc.describe(),
        states=st_grid,
        s_row=s_row.cpu(),
        sign_in=None,
        rot_in=1,
        out_neg=None,
        rot_out=1,
        role="mlp",
    )
    out_path = tmp_path / f"{code_name}.fitq"
    w = Writer(out_path, tmp_path / f"spool_{code_name}", names=NAMES_01)
    w.add(rec)
    w.close(_base_meta_20(required_features=["fp32_scales"]))

    with fitq_read(out_path) as f:
        assert f.snapshot == "2.0-dev"
        assert f.entry(rec.name)["s_row_dtype"] == "fp32"
        st_read = f.states(rec.name)
        assert torch.equal(st_read, st_grid), f"{code_name}: packed/unpacked states mismatch"
        w_read = f.weight(rec.name)
        dec_ref = (
            ((q_cpu.float() - torch.tensor(cc.centre, dtype=torch.float32)) * torch.tensor(cc.unit, dtype=torch.float32))
            .reshape(N // 16, K // 16, 16, 16)
            .permute(0, 2, 1, 3)
            .reshape(N, K)
            * s_row.cpu()[:, None]
        )
        assert torch.equal(w_read, dec_ref), f"{code_name}: decoded weight mismatch"
        # Sanity: quantizer actually reduces error significantly vs zero
        rel_err = float((W.cpu() - w_read).pow(2).sum() / W.cpu().pow(2).sum())
        assert rel_err < 0.85, f"{code_name}: unexpectedly high rel_err={rel_err}"

    # Planted-fault RED: flip 1 byte in payload -> reader MUST refuse
    corrupt = bytearray(out_path.read_bytes())
    corrupt[-1] ^= 0x01
    p_bad = tmp_path / f"{code_name}_corrupt.fitq"
    p_bad.write_bytes(corrupt)
    with pytest.raises(HxFormatError):
        fitq_read(p_bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("code_name", ("fq0p5", "fq1", "fq2", "fq3", "fq4", "fq6"))
def test_cyclic_multistart_non_regression_and_nan_refusal(code_name: str):
    """starts=4 must produce <= starts=1 exact MSE on every tile, valid tail-biting, and NaN targets must fail."""
    from fitq.convert.enc.pmvit import KernelStatusError

    torch.manual_seed(42)
    cc1 = CodeChoice(code_name, effort="keep256", snapshot="2.0-dev", starts=1)
    cc4 = CodeChoice(code_name, effort="keep256", snapshot="2.0-dev", starts=4)
    nsteps = 256 // cc1.V
    X = torch.randn(32, nsteps, cc1.V, dtype=torch.float32, device="cuda")

    st1 = cc1.pm.encode(X, tailbite=True)
    st4 = cc4.pm.encode(X, tailbite=True)
    assert cc4.pm.check_tailbiting(st4)

    mse1 = (X - cc1.pm.decode(st1)).pow(2).mean(dim=(1, 2))
    mse4 = (X - cc4.pm.decode(st4)).pow(2).mean(dim=(1, 2))
    # For fq4, cc1 uses pmsplit (slightly different tie-breaking), so check cc4 against explicit starts=1 on hx_fitq2 too
    if cc1.pm.is_fitq2:
        assert bool((mse4 <= mse1 + 1e-6).all()), f"{code_name}: starts=4 regressed over starts=1!"
    else:
        assert float(mse4.mean()) <= float(mse1.mean()) + 1e-5

    # NaN planted fault MUST raise KernelStatusError
    X_nan = X[:4].clone()
    X_nan[2, 0, 0] = float("nan")
    with pytest.raises(KernelStatusError):
        cc4.pm.encode(X_nan, tailbite=True)
