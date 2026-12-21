# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0-dev Milestone 1 test suite: all 15 fq0p5..fq6 codes, FP32 linear scales,
required_features hard-refusal, cyclic multi-start non-regression, and planted-fault RED checks."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.format.codes import CODES_20, CodeChoice, DEFAULT_CODE_20, LEGACY_FITQ10_CODES, VALID_BITS_20, parse_bits
from fitq.format.container import (
    FORMAT_VERSION,
    FORMAT_VERSION_20,
    NAMES_01,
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
    assert len(CODES_20) == 15
    assert set(DEFAULT_CODE_20.values()) == set(CODES_20.keys())
    assert tuple(DEFAULT_CODE_20.keys()) == VALID_BITS_20
    # FITQ 1.0 snapshot and legacy t2..t6 codes are refused loudly
    with pytest.raises(ValueError):
        parse_bits("1.5", snapshot="1.0")
    assert parse_bits("1.5", snapshot="2.0-dev") == 1.5
    assert parse_bits("5.5", snapshot="2.0-dev") == 5.5
    assert parse_bits("1.0", snapshot="2.0-dev") == 1
    with pytest.raises(ValueError):
        CodeChoice("fq4", snapshot="1.0")
    for legacy_code in sorted(LEGACY_FITQ10_CODES):
        with pytest.raises(ValueError):
            CodeChoice(legacy_code, snapshot="2.0-dev")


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
    """Container v2 mandates FP32 linear scales, rejects obsolete fp32_scales & unknown required_features, and keeps tables FP16."""
    N, K = 32, 32
    u8 = torch.randint(1, 255, (N, K), dtype=torch.uint8)
    s32 = torch.linspace(0.01, 0.25, N, dtype=torch.float32) + 1e-6  # non-fp16-exact values
    rec_lin = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0, shape=(N, K), u8=u8, s_row=s32,
        sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
    )
    rec_lin_fp16 = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.k_proj.weight",
        layer=0, shape=(N, K), u8=u8, s_row=s32.to(torch.float16),
        sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
    )
    tbl_rec, _ = int8_rows("model.language_model.embed_tokens.weight", torch.randn(16, 64), role="embedding")

    # 1. Legacy .fitq suffix and legacy snapshot='1.0' must fail
    p_bad10_file = tmp_path / "bad10.fitq"
    with pytest.raises(HxFormatError, match="safetensors"):
        Writer(p_bad10_file, tmp_path / "spool_bad10_file", names=NAMES_01)
    p_bad10 = tmp_path / "bad10"
    w = Writer(p_bad10, tmp_path / "spool_bad10", names=NAMES_01)
    w.add(rec_lin)
    with pytest.raises(HxFormatError, match="2.0"):
        w.close({"snapshot": "1.0", "names": NAMES_01.as_dict(), "partial": None})
    w.abort()

    # 2. Writing FP16 linear s_row into container v2 (2.0-dev) must fail
    p_bad_fp16 = tmp_path / "bad_fp16"
    w = Writer(p_bad_fp16, tmp_path / "spool_badfp16", names=NAMES_01)
    with pytest.raises(HxFormatError, match="fp32"):
        w.add(rec_lin_fp16)
    w.abort()

    # 2b. Obsolete 'fp32_scales' required_feature is refused on container v2
    p_bad_rf = tmp_path / "bad_rf"
    w = Writer(p_bad_rf, tmp_path / "spool_badrf", names=NAMES_01)
    w.add(rec_lin)
    with pytest.raises(HxFormatError, match="fp32_scales"):
        w.close(_base_meta_20(required_features=["fp32_scales"]))
    w.abort()

    # 3. Valid container v2 write with mandatory FP32 linear scales + FP16 table scales + optional_extensions
    p_ok = tmp_path / "ok20"
    w = Writer(p_ok, tmp_path / "spool_ok", names=NAMES_01)
    w.add(rec_lin)
    w.add(tbl_rec)
    w.close(_base_meta_20(optional_extensions={"draft_note": "m1"}))

    assert (p_ok / "fitq_manifest.json").is_file()
    assert (p_ok / "model.safetensors").is_file()
    assert (p_ok / "model.safetensors.index.json").is_file()
    with fitq_read(p_ok) as f:
        assert f.version == FORMAT_VERSION_20
        assert f.snapshot == "2.0-dev"
        assert f.tile_order == "input_major"
        assert "required_features" not in f.meta
        assert f.meta["optional_extensions"] == {"draft_note": "m1"}
        assert "s_row_dtype" not in f.entry(rec_lin.name)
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
    #    even if meta.snapshot is an unknown future string (bound to container version >= 2, not snapshot!)
    p_unknown = tmp_path / "unknown_feat"
    p_unknown.mkdir()
    for ch in p_ok.iterdir():
        (p_unknown / ch.name).write_bytes(ch.read_bytes())
    hdr = json.loads((p_unknown / "fitq_manifest.json").read_text(encoding="utf-8"))
    meta_mut = dict(hdr["meta"])
    for k in ("signature", "weights_sha256"):
        meta_mut.pop(k, None)
    meta_mut["snapshot"] = "2.9-future"
    meta_mut["required_features"] = ["future_lora_v99"]
    new_text = header10_text(meta_mut, hdr["tensors"], version=FORMAT_VERSION_20)
    (p_unknown / "fitq_manifest.json").write_bytes(new_text)
    with pytest.raises(HxFormatError, match="future_lora_v99"):
        fitq_read(p_unknown)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for FITQ 2.0-dev encoder tests")
@pytest.mark.parametrize("code_name", ALL_FQ_CODES)
def test_all_15_fq_codes_gpu_encode_decode_container_roundtrip(code_name: str, tmp_path: Path):
    """Every one of the 15 fq0p5..fq6 codes:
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
    out_path = tmp_path / f"dir_{code_name}"
    w = Writer(out_path, tmp_path / f"spool_{code_name}", names=NAMES_01)
    w.add(rec)
    w.close(_base_meta_20())

    with fitq_read(out_path) as f:
        assert f.version == FORMAT_VERSION_20
        assert f.snapshot == "2.0-dev"
        ent = f.entry(rec.name)
        for stripped_k in ("L", "kS", "V", "centre", "s_row_dtype"):
            assert stripped_k not in ent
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

    # Planted-fault RED: flip 1 byte in shard -> reader MUST refuse
    p_bad = tmp_path / f"{code_name}_corrupt"
    p_bad.mkdir()
    for ch in out_path.iterdir():
        (p_bad / ch.name).write_bytes(ch.read_bytes())
    corrupt = bytearray((p_bad / "model.safetensors").read_bytes())
    corrupt[-1] ^= 0x01
    (p_bad / "model.safetensors").write_bytes(corrupt)
    with pytest.raises(HxFormatError):
        fitq_read(p_bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("code_name", ("fq0p5", "fq1", "fq2", "fq3", "fq4", "fq5p5", "fq6"))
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
    assert cc1.pm.is_fitq2 and cc4.pm.is_fitq2
    assert bool((mse4 <= mse1 + 1e-6).all()), f"{code_name}: starts=4 regressed over starts=1!"

    # NaN planted fault MUST raise KernelStatusError
    X_nan = X[:4].clone()
    X_nan[2, 0, 0] = float("nan")
    with pytest.raises(KernelStatusError):
        cc4.pm.encode(X_nan, tailbite=True)

    # Inf planted fault MUST raise KernelStatusError
    X_inf = X[:4].clone()
    X_inf[1, 0, 0] = float("inf")
    with pytest.raises(KernelStatusError):
        cc4.pm.encode(X_inf, tailbite=True)


def test_short_ring_geometry_and_cross_snapshot_cli_refusals():
    """Unified short-ring geometry (V16 d=64/192 & V8 d=160 ok; V16 d=160 refused) + cross-snapshot CLI refusal."""
    from fitq.convert.cli_args import ends_choice, vision_record
    from fitq.format import codes as _codes
    from fitq.format.tables import rows_refusal

    cc_v16 = CodeChoice("fq0p5", snapshot="2.0-dev")
    cc_v8 = CodeChoice("fq1", snapshot="2.0-dev")
    assert rows_refusal(64, cc_v16) is None
    assert rows_refusal(192, cc_v16) is None
    assert rows_refusal(160, cc_v8) is None
    assert rows_refusal(160, cc_v16) is not None  # 10 steps not divisible by phase period 4

    old = _codes.SNAPSHOT
    try:
        _codes.set_snapshot("2.0-dev")
        with pytest.raises(SystemExit):
            ends_choice("head", "t4")
        W_vis = torch.randn(32, 32, dtype=torch.float32) * 1.234567
        rec = vision_record("vision.proj.weight", W_vis, "plain8")
        assert rec.s_row.dtype == torch.float32
        with pytest.raises(ValueError):
            _codes.set_snapshot("1.0")
    finally:
        _codes.set_snapshot(old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_concurrent_streams_determinism_verify_and_eval_batch_fp32(tmp_path):
    """Test concurrent CUDA streams, deterministic ties, fitq verify on 2.0-dev, and batched MoE FP32 eval."""
    from dataclasses import replace
    from fitq.eval_weights import _decode_packed_batch_tensors
    from fitq.format.container import HxFormatError
    from fitq.verify import verify_target

    cc = CodeChoice("fq3", effort="keep256", snapshot="2.0-dev", starts=1)
    # 1. Deterministic ties on all-zero input across repeated runs
    X_zero = torch.zeros(16, 64, 4, dtype=torch.float32, device="cuda")
    st_z1 = cc.pm.encode(X_zero, tailbite=True)
    st_z2 = cc.pm.encode(X_zero, tailbite=True)
    assert torch.equal(st_z1, st_z2), "All-zero deterministic tie-breaking failed!"

    # 2. Concurrent CUDA streams produce bit-identical results to serial execution
    torch.manual_seed(999)
    Xa = torch.randn(32, 64, 4, dtype=torch.float32, device="cuda")
    Xb = torch.randn(32, 64, 4, dtype=torch.float32, device="cuda")
    ref_a = cc.pm.encode(Xa, tailbite=True)
    ref_b = cc.pm.encode(Xb, tailbite=True)
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    with torch.cuda.stream(s1):
        out_a = cc.pm.encode(Xa, tailbite=True)
    with torch.cuda.stream(s2):
        out_b = cc.pm.encode(Xb, tailbite=True)
    torch.cuda.synchronize()
    assert torch.equal(out_a, ref_a), "Concurrent stream A diverged!"
    assert torch.equal(out_b, ref_b), "Concurrent stream B diverged!"

    # 3. Write a 2.0-dev checkpoint with 2 FP32-scale packed experts, verify via fitq verify & batched MoE eval
    N, K = 32, 32
    out_dir = tmp_path / "draft_ckpt"
    out_dir.mkdir()
    (out_dir / "config.json").write_text("{}\n")
    (out_dir / "tokenizer.json").write_text("{}\n")
    out_path = out_dir
    refs = []
    w = Writer(out_path, tmp_path / "spool_draft", names=NAMES_01)
    for eidx in range(2):
        torch.manual_seed(100 + eidx)
        W = torch.randn(N, K, dtype=torch.float32, device="cuda")
        s_row = (W.abs().amax(dim=1).clamp(min=1e-4) / 3.0).to(torch.float32)
        X_tile = (W / s_row[:, None]).reshape(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(-1, 64, 4)
        st = cc.pm.encode(X_tile, tailbite=True).reshape(N // 16, K // 16, 64).cpu()
        rec = PackedTensor(
            name=f"model.language_model.layers.0.mlp.experts.{eidx}.down_proj.weight",
            layer=0,
            shape=(N, K),
            code=cc.describe(),
            states=st,
            s_row=s_row.cpu(),
            sign_in=None,
            rot_in=1,
            out_neg=None,
            rot_out=1,
            role="moe_down",
        )
        # A valid non-gated expert has both projections. Keep the two down
        # tensors as the batch under test, and include a legal square up pair.
        w.add(replace(rec, name=rec.name.replace(".down_proj.", ".up_proj."), role="moe_up"))
        w.add(rec)
        refs.append(rec.name)
    w.close(_base_meta_20())

    # fitq verify MUST PASS on 2.0-dev checkpoint
    rep = verify_target(out_dir, check_payloads=True)
    assert rep["ok"], f"verify_target failed on 2.0-dev: {rep['errors']}"
    assert rep["version"] == FORMAT_VERSION_20

    # Batched MoE eval MUST match single-tensor f.weight() bit-for-bit with FP32 scales
    with fitq_read(out_path, device="cuda") as f:
        items = [(i, tn) for i, tn in enumerate(refs)]
        batches = list(_decode_packed_batch_tensors(f, items, device=torch.device("cuda")))
        assert len(batches) == 1
        _, Wr_batch = batches[0]
        for i, tn in enumerate(refs):
            assert torch.equal(Wr_batch[i].cpu(), f.weight(tn).cpu()), f"Batched MoE FP32 eval mismatch on {tn}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("code_name", ALL_FQ_CODES)
def test_all_15_fq_fused_matches_reference_bit_exact(code_name: str):
    """Fused family CUDA encoders (V16/V8/V4) MUST match reference fitq2_enc bit-for-bit across all 15 codes."""
    from fitq.convert.enc.pmvit import KernelStatusError

    torch.manual_seed(20261215)
    for starts in (1, 2, 4):
        cc = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=starts)
        assert cc.pm.pass_kernel() == "fitq2_fused"
        assert cc.pm._reference().pass_kernel() == "fitq2_ref"
        nsteps = 256 // cc.V
        X = torch.randn(32, nsteps, cc.V, dtype=torch.float32, device="cuda")
        st_fused = cc.pm.encode(X, tailbite=True)
        st_ref = cc.pm._reference().encode(X, tailbite=True)
        assert torch.equal(st_fused, st_ref), f"{code_name} starts={starts}: fused != reference fitq2_enc!"
        # All-zero tie stress
        X0 = torch.zeros(8, nsteps, cc.V, dtype=torch.float32, device="cuda")
        assert torch.equal(cc.pm.encode(X0, tailbite=True), cc.pm._reference().encode(X0, tailbite=True)), (
            f"{code_name} starts={starts}: all-zero tie mismatch!"
        )
    # Boundary keep (K=1, K=256), explicit keep=0 refusal, extreme finite inputs, short rings, Inf refusal
    cc = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=2)
    nsteps = 256 // cc.V
    X_b = torch.randn(16, nsteps, cc.V, dtype=torch.float32, device="cuda")
    for k_b in (1, 256):
        assert torch.equal(
            cc.pm.encode(X_b, tailbite=True, keep=k_b),
            cc.pm._reference().encode(X_b, tailbite=True, keep=k_b),
        ), f"{code_name} K={k_b}: fused != ref"
    with pytest.raises(ValueError):
        cc.pm.encode(X_b[:2], tailbite=True, keep=0)
    # Extreme finite inputs (> 1e15 fallback trigger + large finite scale)
    X_ext = X_b[:8].clone()
    X_ext[0] *= 1e16
    X_ext[1] *= 1e4
    assert torch.equal(cc.pm.encode(X_ext, tailbite=True), cc.pm._reference().encode(X_ext, tailbite=True)), (
        f"{code_name}: extreme finite input mismatch!"
    )
    # Short rings (d=64 for V16, d=160 for V8, d=128 for V4)
    short_steps = 4 if cc.V == 16 else (20 if cc.V == 8 else 32)
    X_sh = torch.randn(8, short_steps, cc.V, dtype=torch.float32, device="cuda")
    assert torch.equal(cc.pm.encode(X_sh, tailbite=True), cc.pm._reference().encode(X_sh, tailbite=True)), (
        f"{code_name}: short ring (nsteps={short_steps}) mismatch!"
    )
    # Inf refusal
    X_inf = X_b[:4].clone()
    X_inf[0, 0, 0] = float("-inf")
    with pytest.raises(KernelStatusError):
        cc.pm.encode(X_inf, tailbite=True)

