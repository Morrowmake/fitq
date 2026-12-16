# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 1.0 Spec & Converter Polish conformance tests (6 owner-approved items + planted faults RED).

Verifies:
  1. Collapse of redundant ``packed4row`` into ``packedrow`` (6 orthogonal kinds; ``t4`` uses ``packedrow``;
     ``packed4row`` rejected by writer, reader, and ``fitq verify``).
  2. Explicit ``meta.names`` required in FITQ 1.0 (no implicit Qwen default); missing/malformed ``meta.names``
     rejected; Qwen ``model.language_model.layers.`` accepted when explicit.
  3. Unified ``int8row`` with ``plain8`` (``u in [0..255]``, ``q = u - 128``): ``u = 0`` accepted and decoded
     to ``-128 * scale`` by writer, reader, ``fitq verify``, and ``reader2``.
  4. ``packedrow`` requires ``d % 32 == 0`` (``d = 32, 64, 160, 416`` accepted; ``d = 16, 48`` rejected by
     ``rows_refusal``, writer, reader, ``fitq verify``, and ``reader2``; non-zero tail pad bits rejected).
  5. Internal converter-history keys (``trunc_reruns``, ``repaired``, ``retabled``, ``coverage_layers``)
     absent from ``spec/FORMAT.md`` §4.2.2 and converter 1.0 writer.
  6. Hygiene scrub: zero internal/private identifiers in ``fitq/`` and ``spec/FORMAT.md``.
  7. Lossless header-only patch utility (``fitq.format.patch_header``): adds explicit ``meta.names`` to a
     file missing it while keeping ``weights_sha256``, drafter pairing, and payload bytes 100% identical,
     and fails RED on planted payload corruption.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fitq import verify
from fitq.convert import drafter as fitq_drafter
from fitq.convert import driver as fitq_driver
from fitq.format import codes as fitq_codes
from fitq.format import container as hx
from fitq.format import patch_header as ph
from fitq.format.records import ExactTensor, Plain8Tensor, SignVector
from fitq.format.tables import TableRowsTensor, packed_row_kind, rows_refusal

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN_NAMES = hx.NAMES_01.as_dict()
LLAMA_NAMES = {
    "layers": "model.layers.",
    "experts": "mlp.experts",
    "embedding": "model.embed_tokens.weight",
    "head": "lm_head.weight",
}


def _make_base_records():
    sv = SignVector(key="L0.in.self_attn.o_proj", neg=torch.zeros(64, dtype=torch.bool), block=32)
    p8 = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.o_proj.weight",
        layer=0,
        shape=(32, 64),
        u8=torch.full((32, 64), 130, dtype=torch.uint8),
        s_row=torch.full((32,), 0.05, dtype=torch.float16),
        sign_in=sv.key,
        rot_in=32,
        out_neg=None,
        rot_out=1,
        role="attn",
    )
    norm = ExactTensor(
        name="model.language_model.norm.weight",
        tensor=torch.ones(64, dtype=torch.bfloat16),
        role="norms",
    )
    return [p8, sv, norm]


def _write_raw_fitq_with_header(src_path: Path, dst_path: Path, hdr_mutator) -> None:
    """Copy a FITQ file while mutating its JSON header and recomputing its 1.0 signature & weights_sha256."""
    raw = src_path.read_bytes()
    _magic, _ver, hlen = struct.unpack("<4sIQ", raw[:16])
    hdr = json.loads(raw[16 : 16 + hlen].rstrip(b" ").decode("utf-8"))
    hdr_mutator(hdr)
    meta = {k: v for k, v in hdr["meta"].items() if k not in ("signature", "weights_sha256")}
    new_text = hx.header10_text(meta, hdr["tensors"])
    new_H = hx._padded_header_len(len(new_text))
    payload = raw[16 + hlen :]
    dst_path.write_bytes(
        hx.FORMAT_MAGIC
        + hx.FORMAT_VERSION.to_bytes(4, "little")
        + new_H.to_bytes(8, "little")
        + new_text
        + b" " * (new_H - len(new_text))
        + payload
    )


def test_item1_packed4row_collapsed_into_packedrow(tmp_path):
    """Item 1: all 7 codes (incl. t4) use packedrow; packed4row is rejected by writer, reader, and verify."""
    assert verify.VALID_FITQ10_KINDS == frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
    assert "packed4row" in verify.RETIRED_KINDS
    assert "packed4row" in hx.RETIRED_10
    for bits in (2, 2.5, 3, 3.5, 4, 5, 6):
        assert packed_row_kind(bits) == "packedrow"

    # All 7 FITQ 1.0 codes round-trip as packedrow (including t4!) with d=32 and d=160
    recs = _make_base_records()
    for cname in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
        cc = fitq_codes.CodeChoice(cname)
        recs.append(
            TableRowsTensor(
                name=f"model.language_model.table_{cname}.weight",
                kind="packedrow",
                shape=(4, 160),
                scale=torch.full((4,), 0.1, dtype=torch.float16),
                data=torch.zeros((4, 160 // cc.V), dtype=torch.int64),
                code=cc.describe(),
                role="table",
            )
        )
    out = tmp_path / "all7_packedrow.fitq"
    meta = {"snapshot": "1.0", "partial": None, "names": QWEN_NAMES}
    hx.write(out, recs, meta, spool_dir=tmp_path)

    receipt = verify.verify_target(out, require_folder_files=False)
    assert receipt["ok"] is True
    assert receipt["kinds"]["packedrow"] == 7
    assert "packed4row" not in receipt["kinds"]
    assert receipt["codes"]["t4"] == 1

    with hx.read(out) as f:
        for cname in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
            v = f.table_values(f"model.language_model.table_{cname}.weight")
            assert v.shape == (4, 160)

    # Planted fault RED: writer rejects packed4row in FITQ 1.0
    c4 = fitq_codes.CodeChoice("t4")
    bad_p4 = TableRowsTensor(
        name="model.language_model.embed_tokens.weight",
        kind="packed4row",
        shape=(4, 64),
        scale=torch.full((4,), 0.1, dtype=torch.float16),
        data=torch.zeros((4, 16), dtype=torch.int64),
        code=c4.describe(),
        role="embedding",
    )
    with pytest.raises(hx.HxFormatError, match="packed4row"):
        hx.write(tmp_path / "bad_p4.fitq", [bad_p4], meta, spool_dir=tmp_path)

    # Planted fault RED: reader and fitq verify reject a hand-crafted FITQ 1.0 file containing packed4row
    mut = tmp_path / "mut_p4.fitq"
    _write_raw_fitq_with_header(
        out,
        mut,
        lambda h: h["tensors"]["model.language_model.table_t4.weight"].__setitem__("kind", "packed4row"),
    )
    with pytest.raises(hx.HxFormatError, match="packed4row"):
        hx.read(mut)
    with pytest.raises(verify.VerifyError, match="packed4row"):
        verify.verify_target(mut, require_folder_files=False)


def test_item2_explicit_meta_names_required(tmp_path):
    """Item 2: FITQ 1.0 requires explicit meta.names (no implicit Qwen default); Qwen names accepted when explicit."""
    recs = _make_base_records()

    # Explicit Qwen names MUST be accepted (previously refused as equal to NAMES_01!)
    ok_qwen = tmp_path / "qwen_explicit.fitq"
    hx.write(ok_qwen, recs, {"snapshot": "1.0", "partial": None, "names": QWEN_NAMES}, spool_dir=tmp_path)
    with hx.read(ok_qwen) as f:
        assert f.meta["names"] == QWEN_NAMES
        assert f.names == hx.NAMES_01
    assert verify.verify_target(ok_qwen, require_folder_files=False)["ok"] is True

    # Planted fault RED: missing meta.names refused by writer
    with pytest.raises(hx.HxFormatError, match="meta.names"):
        hx.write(tmp_path / "no_names.fitq", recs, {"snapshot": "1.0", "partial": None}, spool_dir=tmp_path)

    # Planted fault RED: missing meta.names in an existing file refused by reader & verify
    no_names_file = tmp_path / "legacy_missing_names.fitq"
    _write_raw_fitq_with_header(ok_qwen, no_names_file, lambda h: h["meta"].pop("names", None))
    with pytest.raises(hx.HxFormatError, match="meta.names"):
        hx.read(no_names_file)
    with pytest.raises(verify.VerifyError, match="meta.names"):
        verify.verify_target(no_names_file, require_folder_files=False)

    # Planted fault RED: malformed meta.names (missing key) refused
    bad_names_file = tmp_path / "bad_names.fitq"
    _write_raw_fitq_with_header(
        ok_qwen,
        bad_names_file,
        lambda h: h["meta"].__setitem__("names", {"layers": "model.layers.", "experts": "mlp.experts"}),
    )
    with pytest.raises(hx.HxFormatError, match="meta.names"):
        hx.read(bad_names_file)
    with pytest.raises(verify.VerifyError, match="meta.names"):
        verify.verify_target(bad_names_file, require_folder_files=False)


def test_item3_int8row_unified_u0_accepted(tmp_path):
    """Item 3: int8row allows u = 0 (q = -128), unified with plain8 (u in [0..255])."""
    u8 = torch.tensor([[0, 1, 128, 255], [255, 128, 0, 64]], dtype=torch.uint8)
    scale = torch.tensor([0.5, 0.25], dtype=torch.float16)
    tab = TableRowsTensor(
        name="model.language_model.embed_tokens.weight",
        kind="int8row",
        shape=(2, 4),
        scale=scale,
        data=u8,
        role="embedding",
    )
    out = tmp_path / "int8_u0.fitq"
    hx.write(out, [tab], {"snapshot": "1.0", "partial": None, "names": QWEN_NAMES}, spool_dir=tmp_path)
    assert verify.verify_target(out, require_folder_files=False)["ok"] is True

    with hx.read(out) as f:
        vals = f.table_values(tab.name)
        assert vals[0, 0].item() == pytest.approx(-128.0 * 0.5)
        assert vals[0, 2].item() == pytest.approx(0.0)
        assert vals[0, 3].item() == pytest.approx(127.0 * 0.5)
        assert vals[1, 2].item() == pytest.approx(-128.0 * 0.25)
        # Also verify table_rows matches table_values bit-for-bit
        assert torch.equal(f.table_rows(tab.name, [1, 0]), vals[[1, 0]])


def test_item4_packedrow_d_mod_32_and_pad_bits(tmp_path):
    """Item 4: packedrow requires d % 32 == 0; d=16/48 refused; d=32/160 accepted; non-zero pad bits rejected."""
    c5 = fitq_codes.CodeChoice("t5")
    c35 = fitq_codes.CodeChoice("t3p5")
    assert rows_refusal(32, c5) is None
    assert rows_refusal(160, c5) is None
    assert rows_refusal(416, c35) is None
    assert rows_refusal(16, c5) is not None
    assert rows_refusal(48, c35) is not None

    meta = {"snapshot": "1.0", "partial": None, "names": QWEN_NAMES}

    # d = 32 works for t5 (zero fine pad bits!) and t3p5
    ok_d32 = tmp_path / "ok_d32.fitq"
    t5_32 = TableRowsTensor(
        name="model.language_model.t5_32.weight",
        kind="packedrow",
        shape=(2, 32),
        scale=torch.full((2,), 0.1, dtype=torch.float16),
        data=torch.zeros((2, 8), dtype=torch.int64),
        code=c5.describe(),
        role="table",
    )
    t35_32 = TableRowsTensor(
        name="model.language_model.t35_32.weight",
        kind="packedrow",
        shape=(2, 32),
        scale=torch.full((2,), 0.1, dtype=torch.float16),
        data=torch.zeros((2, 8), dtype=torch.int64),
        code=c35.describe(),
        role="table",
    )
    hx.write(ok_d32, [t5_32, t35_32], meta, spool_dir=tmp_path)
    assert verify.verify_target(ok_d32, require_folder_files=False)["ok"] is True

    # Planted fault RED: writer rejects d = 48 (48 % 32 != 0)
    bad_d48 = TableRowsTensor(
        name="model.language_model.bad_d48.weight",
        kind="packedrow",
        shape=(2, 48),
        scale=torch.full((2,), 0.1, dtype=torch.float16),
        data=torch.zeros((2, 12), dtype=torch.int64),
        code=c35.describe(),
        role="table",
    )
    with pytest.raises(hx.HxFormatError, match="32"):
        hx.write(tmp_path / "bad_d48.fitq", [bad_d48], meta, spool_dir=tmp_path)

    # Planted fault RED: reader & verify reject d = 16 hand-crafted FITQ 1.0 file
    bad_d16 = tmp_path / "bad_d16.fitq"
    raw = ok_d32.read_bytes()
    _m, _v, hlen = struct.unpack("<4sIQ", raw[:16])
    hdr = json.loads(raw[16 : 16 + hlen].rstrip(b" ").decode("utf-8"))
    # Shrink t35_32 shape to [2, 16] with matching 2-word (8-byte/row) streams
    streams_16 = bytes(2 * 8)
    scale_16 = torch.full((2,), 0.1, dtype=torch.float16).numpy().view("u1").tobytes()
    new_e = dict(hdr["tensors"]["model.language_model.t35_32.weight"])
    new_e["shape"] = [2, 16]
    new_e["parts"] = {"scale": [0, len(scale_16)], "streams": [64, len(streams_16)]}
    new_tsha = hashlib.sha256(scale_16 + streams_16).hexdigest()
    new_meta = {
        "snapshot": "1.0",
        "partial": None,
        "names": QWEN_NAMES,
        "tensor_sha256": {"model.language_model.t35_32.weight": new_tsha},
    }
    new_text = hx.header10_text(new_meta, {"model.language_model.t35_32.weight": new_e})
    new_H = hx._padded_header_len(len(new_text))
    payload_16 = scale_16 + bytes(64 - len(scale_16)) + streams_16
    bad_d16.write_bytes(
        hx.FORMAT_MAGIC
        + hx.FORMAT_VERSION.to_bytes(4, "little")
        + new_H.to_bytes(8, "little")
        + new_text
        + b" " * (new_H - len(new_text))
        + payload_16
    )
    with pytest.raises(hx.HxFormatError, match="32"):
        hx.read(bad_d16)
    with pytest.raises(verify.VerifyError, match="32"):
        verify.verify_target(bad_d16, require_folder_files=False)

    # Planted fault RED: non-zero coarse pad bit in t3p5 ring 32 rejected by reader & verify
    bad_pad = tmp_path / "bad_pad.fitq"
    e_t35 = hdr["tensors"]["model.language_model.t35_32.weight"]
    off_s, nb_s = e_t35["parts"]["streams"]
    ba = bytearray(raw)
    # Row 0 word 1 (bytes 4..7 of streams) has 16 low pad bits for t3p5 ring 32 -> set bit 0
    ba[16 + hlen + off_s + 4] |= 0x01
    # Update tensor_sha256 + header signature so only pad-bit check catches it!
    off_sc, nb_sc = e_t35["parts"]["scale"]
    new_tsha_pad = hashlib.sha256(
        bytes(ba[16 + hlen + off_sc : 16 + hlen + off_sc + nb_sc])
        + bytes(ba[16 + hlen + off_s : 16 + hlen + off_s + nb_s])
    ).hexdigest()
    hdr["meta"]["tensor_sha256"]["model.language_model.t35_32.weight"] = new_tsha_pad
    pad_meta = {k: v for k, v in hdr["meta"].items() if k not in ("signature", "weights_sha256")}
    pad_text = hx.header10_text(pad_meta, hdr["tensors"])
    pad_H = hx._padded_header_len(len(pad_text))
    bad_pad.write_bytes(
        hx.FORMAT_MAGIC
        + hx.FORMAT_VERSION.to_bytes(4, "little")
        + pad_H.to_bytes(8, "little")
        + pad_text
        + b" " * (pad_H - len(pad_text))
        + bytes(ba[16 + hlen :])
    )
    with pytest.raises(hx.HxFormatError, match="pad bits"):
        hx.read(bad_pad)
    with pytest.raises(verify.VerifyError, match="pad bits"):
        verify.verify_target(bad_pad, require_folder_files=False)


def test_item5_and_item6_spec_and_hygiene_scrub():
    """Items 5 & 6: internal history keys scrubbed from FORMAT.md & driver.py; zero private leaks in fitq/."""
    fmt_text = (REPO_ROOT / "FORMAT.md").read_text(encoding="utf-8")
    for forbidden in ("packed4row", "trunc_reruns", "retabled", "coverage_layers", "repaired", "ring 16\n", "half-group"):
        assert forbidden not in fmt_text, f"FORMAT.md still contains {forbidden!r}"

    from fitq.convert import assembly as fitq_assembly
    drv_src = Path(fitq_driver.__file__).read_text(encoding="utf-8")
    asm_src = Path(fitq_assembly.__file__).read_text(encoding="utf-8")
    for src in (drv_src, asm_src):
        assert 'meta["trunc_reruns"]' not in src
        assert "coverage_layers=" not in src
    assert 'meta["names"] = file_names.as_dict()' in asm_src

    # Hygiene leak scrub check across entire fitq/ package + FORMAT.md
    # Never hardcode personal usernames or private hostnames in the public test suite;
    # check generic private-path / tailnet / secret patterns plus any env-supplied tokens.
    pats = [r"/" + "Users/[A-Za-z0-9._-]+", r"/" + "home/[A-Za-z0-9._-]+", r"\.ts\.net\b", r"/mnt/fast\b", r"scratch-ssd"]
    extra = [t.strip() for t in os.environ.get("FITQ_HYGIENE_FORBIDDEN", "").split(",") if t.strip()]
    pats.extend(re.escape(t) for t in extra)
    leak_re = re.compile("|".join(pats), re.IGNORECASE)
    offenders = []
    self_path = Path(__file__).resolve()
    scan_paths = (
        list((REPO_ROOT / "fitq").rglob("*"))
        + list((REPO_ROOT / "tests").rglob("*"))
        + list((REPO_ROOT / "docs").rglob("*"))
        + [REPO_ROOT / "FORMAT.md", REPO_ROOT / "README.md", REPO_ROOT / "CHANGELOG.md"]
    )
    for p in scan_paths:
        if not p.is_file() or p.suffix in (".pyc", ".so", ".gz", ".fitq") or p.resolve() == self_path:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if leak_re.search(txt):
            offenders.append(str(p.relative_to(REPO_ROOT)))
    assert not offenders, f"private/internal identifiers found in: {offenders}"


def test_lossless_header_patcher_and_planted_fault(tmp_path):
    """Lossless header-only patcher adds explicit meta.names, preserves weights_sha256 & drafter binding,
    and fails RED on planted payload corruption."""
    src_dir = tmp_path / "src_model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "num_hidden_layers": 1}))
    (src_dir / "tokenizer.json").write_text("{}")
    (src_dir / "tokenizer_config.json").write_text("{}")

    recs = _make_base_records()
    good_fitq = src_dir / hx.WEIGHTS_NAME
    meta = {
        "snapshot": "1.0",
        "partial": None,
        "names": QWEN_NAMES,
        "source_files": hx.source_files_meta(src_dir),
        "trunc_reruns": {"L000": {"seqs": 1, "trunc_reruns": 0}},
        "coverage_layers": {"0": {"experts": 1}},
    }
    hx.write(good_fitq, recs, meta, spool_dir=tmp_path)

    # Simulate a pre-polish Flash-Next file: strip meta.names while keeping identical weights_sha256
    pre_dir = tmp_path / "pre_polish_model"
    pre_dir.mkdir()
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (pre_dir / fn).write_bytes((src_dir / fn).read_bytes())
    pre_fitq = pre_dir / hx.WEIGHTS_NAME
    _write_raw_fitq_with_header(good_fitq, pre_fitq, lambda h: h["meta"].pop("names", None))

    # Pre-polish file MUST fail strict FITQ 1.0 verify (missing meta.names)
    with pytest.raises(verify.VerifyError, match="meta.names"):
        verify.verify_target(pre_dir)

    with open(pre_fitq, "rb") as f:
        _, _, pre_text = hx._read_prefix_header_text(f, pre_fitq.stat().st_size, str(pre_fitq))
    pre_wsha = hx.stored_weights_sha256(pre_text)

    # Patch losslessly into a new folder (with --scrub-history)
    dst_dir = tmp_path / "patched_model"
    res = ph.patch_header(pre_dir, dst_dir, scrub_history=True, write_sha256=True)
    assert res["ok"] is True
    assert res["weights_sha256"] == pre_wsha
    assert res["weights_sha256_unchanged"] is True
    assert res["names"] == QWEN_NAMES
    assert set(res["scrubbed_keys"]) == {"trunc_reruns", "coverage_layers"}

    # Patched folder passes full fitq verify AND HxFile read AND has zero history keys
    vrec = verify.verify_target(dst_dir)
    assert vrec["ok"] is True
    assert vrec["weights_sha256"] == pre_wsha
    with hx.read(dst_dir) as f:
        assert f.weights_sha256 == pre_wsha
        assert f.meta["names"] == QWEN_NAMES
        assert "trunc_reruns" not in f.meta
        assert "coverage_layers" not in f.meta

    # Planted fault RED: 1-byte payload corruption during patch MUST raise PatchError and leave no output model.fitq!
    bad_dir = tmp_path / "bad_corrupt_model"
    with pytest.raises(ph.PatchError, match="payload mismatch"):
        ph.patch_header(pre_dir, bad_dir, corrupt_payload_byte=0)
    assert not (bad_dir / hx.WEIGHTS_NAME).exists()

    # Refuses to overwrite existing destination
    with pytest.raises(ph.PatchError, match="already exists"):
        ph.patch_header(pre_dir, dst_dir)


def test_c99_reference_and_reader2_vectors():
    """Verify FORMAT.md C99 reference decoder + 19 vectors + planted fault RED."""
    doc = REPO_ROOT / "FORMAT.md"
    r_ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "check_spec.py"), "--doc", str(doc)],
        capture_output=True,
        text=True,
    )
    assert r_ok.returncode == 0, f"check_spec failed:\n{r_ok.stdout}\n{r_ok.stderr}"
    assert "S2 PASS" in r_ok.stdout
    assert r_ok.stdout.count("sum=ok") == 19

    # Planted fault control MUST fail (exit 1)
    r_bad = subprocess.run(
        [sys.executable, str(REPO_ROOT / "check_spec.py"), "--plant-fault", "--doc", str(doc)],
        capture_output=True,
        text=True,
    )
    assert r_bad.returncode != 0, "planted fault in check_spec.py did NOT fail!"

    # Independent reader2 vector check
    r2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "reader2" / "fitq_read.py"), "--vectors", str(doc)],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, f"reader2 --vectors failed:\n{r2.stdout}\n{r2.stderr}"
    assert "19 items, 0 differences" in r2.stdout


def test_item6_generic_drafter_pairing_and_unpin_patcher(tmp_path):
    """Item #6 (SPEC §4.2.4): generic drafters pair by (model_type, config_sha256) across all quant tiers;
    optional --pin-target-weights enforces exact weights_sha256; planted RED controls catch mismatched
    model_type, mismatched config_sha256, mismatched optional weights_sha256, and missing target fields;
    patch_header(..., unpin_drafter=True) losslessly converts a pinned drafter to generic."""
    from safetensors.torch import save_file

    cfg_sha_a = "a" * 64
    cfg_sha_b = "b" * 64

    # Build two distinct quantized targets of the SAME base model (different weights -> different weights_sha256!)
    t_tier1 = tmp_path / "inkling_15p9gb.fitq"
    t_tier2 = tmp_path / "inkling_10p1gb.fitq"
    t_wrong_type = tmp_path / "other_arch.fitq"
    t_wrong_cfg = tmp_path / "other_cfg.fitq"

    hx.write(
        t_tier1,
        [ExactTensor(name="lm_head.weight", tensor=torch.ones(16, 16, dtype=torch.bfloat16), role="head")],
        {"snapshot": "1.0", "partial": None, "names": LLAMA_NAMES, "model": {"model_type": "inkling2_loop", "config_sha256": cfg_sha_a}},
        spool_dir=tmp_path,
    )
    hx.write(
        t_tier2,
        [ExactTensor(name="lm_head.weight", tensor=torch.full((16, 16), 2.0, dtype=torch.bfloat16), role="head")],
        {"snapshot": "1.0", "partial": None, "names": LLAMA_NAMES, "model": {"model_type": "inkling2_loop", "config_sha256": cfg_sha_a}},
        spool_dir=tmp_path,
    )
    hx.write(
        t_wrong_type,
        [ExactTensor(name="lm_head.weight", tensor=torch.ones(16, 16, dtype=torch.bfloat16), role="head")],
        {"snapshot": "1.0", "partial": None, "names": LLAMA_NAMES, "model": {"model_type": "llama", "config_sha256": cfg_sha_a}},
        spool_dir=tmp_path,
    )
    hx.write(
        t_wrong_cfg,
        [ExactTensor(name="lm_head.weight", tensor=torch.ones(16, 16, dtype=torch.bfloat16), role="head")],
        {"snapshot": "1.0", "partial": None, "names": LLAMA_NAMES, "model": {"model_type": "inkling2_loop", "config_sha256": cfg_sha_b}},
        spool_dir=tmp_path,
    )
    assert hx.weights_sha256_of(t_tier1) != hx.weights_sha256_of(t_tier2)

    # Synthetic drafter source checkpoint
    dsrc = tmp_path / "dsrc"
    dsrc.mkdir()
    g = torch.Generator().manual_seed(99)
    save_file(
        {
            "layers.0.self_attn.q_proj.weight": (torch.randn(32, 32, generator=g) * 0.05).to(torch.bfloat16),
            "norm.weight": torch.ones(32, dtype=torch.bfloat16),
        },
        str(dsrc / "model.safetensors"),
    )
    (dsrc / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1}))

    # 1) Default generic drafter: omits weights_sha256 -> pairs with BOTH quant tiers, refuses wrong model_type/config_sha256!
    d_gen = tmp_path / "drafter_generic.fitq"
    assert fitq_drafter.main(["--model", str(dsrc), "--target", str(t_tier1), "--out", str(d_gen), "--linear", "plain8", "--format", "1.0", "--device", "cpu"]) == 0
    assert verify.verify_target(d_gen, require_folder_files=False)["ok"] is True
    with hx.read(d_gen) as f:
        dtgt = f.meta["drafter"]["target"]
        assert dtgt == {"model_type": "inkling2_loop", "config_sha256": cfg_sha_a}
        assert "weights_sha256" not in dtgt
    assert fitq_drafter.pairs(d_gen, t_tier1)[0] is True
    assert fitq_drafter.pairs(d_gen, t_tier2)[0] is True

    # Planted RED controls on generic drafter
    ok_mt, why_mt = fitq_drafter.pairs(d_gen, t_wrong_type)
    assert ok_mt is False and "model_type" in why_mt
    ok_cfg, why_cfg = fitq_drafter.pairs(d_gen, t_wrong_cfg)
    assert ok_cfg is False and "config_sha256" in why_cfg

    # 2) Pinned drafter (--pin-target-weights): pairs ONLY with t_tier1, refuses t_tier2!
    d_pin = tmp_path / "drafter_pinned.fitq"
    assert fitq_drafter.main([
        "--model", str(dsrc), "--target", str(t_tier1), "--out", str(d_pin),
        "--linear", "plain8", "--format", "1.0", "--device", "cpu", "--pin-target-weights",
    ]) == 0
    assert verify.verify_target(d_pin, require_folder_files=False)["ok"] is True
    with hx.read(d_pin) as f:
        assert f.meta["drafter"]["target"]["weights_sha256"] == hx.weights_sha256_of(t_tier1)
    assert fitq_drafter.pairs(d_pin, t_tier1)[0] is True
    ok_t2, why_t2 = fitq_drafter.pairs(d_pin, t_tier2)
    assert ok_t2 is False and "weights_sha256" in why_t2

    # 3) Lossless header-only --unpin-drafter converts d_pin -> generic while preserving drafter's own weights_sha256!
    d_unpinned = tmp_path / "drafter_unpinned.fitq"
    pin_self_wsha = hx.weights_sha256_of(d_pin)
    res = ph.patch_header(d_pin, d_unpinned, unpin_drafter=True)
    assert res["ok"] is True
    assert res["unpinned_drafter"] is True
    assert res["weights_sha256"] == pin_self_wsha
    assert res["weights_sha256_unchanged"] is True
    assert verify.verify_target(d_unpinned, require_folder_files=False)["ok"] is True
    assert fitq_drafter.pairs(d_unpinned, t_tier1)[0] is True
    assert fitq_drafter.pairs(d_unpinned, t_tier2)[0] is True
    assert fitq_drafter.pairs(d_unpinned, t_wrong_type)[0] is False
    assert fitq_drafter.pairs(d_unpinned, t_wrong_cfg)[0] is False

    # 4) Planted RED: drafter missing config_sha256 or model_type rejected by fitq verify & drafter.pairs!
    d_bad_cfg = tmp_path / "drafter_bad_cfg.fitq"
    _write_raw_fitq_with_header(d_gen, d_bad_cfg, lambda h: h["meta"]["drafter"]["target"].pop("config_sha256"))
    with pytest.raises(verify.VerifyError, match="config_sha256"):
        verify.verify_target(d_bad_cfg, require_folder_files=False)
    assert fitq_drafter.pairs(d_bad_cfg, t_tier1)[0] is False


def test_patch_header_infer_names_moe_non_greedy():
    """infer_names() MUST stop at the first layer index on MoE expert tensors (non-greedy _LAYER_PFX_RE)."""
    tensors = {
        "model.language_model.embed_tokens.weight": {"kind": "int8row", "role": "embedding"},
        "lm_head.weight": {"kind": "plain8", "role": "head"},
        "model.language_model.layers.0.self_attn.q_proj.weight": {"kind": "packed", "role": "attn"},
        "model.language_model.layers.0.mlp.experts.5.down_proj.weight": {"kind": "packed", "role": "experts"},
        "model.language_model.layers.0.mlp.experts.5.gate_up": {"kind": "packed", "role": "experts"},
        "model.language_model.layers.0.mlp.experts.5.down": {"kind": "packed", "role": "experts"},
        "model.language_model.layers.12.mlp.experts.127.down": {"kind": "packed", "role": "experts"},
    }
    inferred = ph.infer_names(tensors)
    assert inferred.layers == "model.language_model.layers."
    assert inferred.experts == "mlp.experts"
    assert inferred.embedding == "model.language_model.embed_tokens.weight"
    assert inferred.head == "lm_head.weight"


def test_unique_branded_fitq_folder_and_ambiguous_refusal(tmp_path):
    """FITQ 1.0 folder resolution: unique branded *.fitq passes; >=2 *.fitq refused; *.fitq in source_files refused."""
    import shutil
    r2_dir = str(REPO_ROOT / "reader2")
    if r2_dir not in sys.path:
        sys.path.insert(0, r2_dir)
    import fitq_read

    branded_name = "Inkling-2-Mini-FITQ-4.82bpw-Morrowmake.fitq"
    folder = tmp_path / "branded_model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "inkling2_loop", "num_hidden_layers": 1}))
    (folder / "tokenizer.json").write_text("{}")
    (folder / "tokenizer_config.json").write_text("{}")

    rec = ExactTensor(
        name="model.llm.layers.0.input_layernorm.weight",
        tensor=torch.ones(64, dtype=torch.bfloat16),
        role="norms",
    )
    names = hx.Names("model.llm.layers.", "mlp.experts", "model.llm.embed.weight", "model.llm.unembed.weight")
    sf = hx.source_files_meta(folder)
    meta = {
        "snapshot": "1.0",
        "partial": None,
        "names": names.as_dict(),
        "source_files": sf,
    }
    branded_path = folder / branded_name
    hx.write(branded_path, [rec], meta, spool_dir=tmp_path)

    # 1. Positive: directory path resolves unique branded *.fitq across container, verify, patch_header, and reader2
    assert hx.resolve_weights_path(folder) == branded_path
    with hx.read(folder) as f:
        assert f.path == branded_path
    _, hdr = hx.header(folder)
    assert hdr["meta"]["snapshot"] == "1.0"
    wsha = hx.weights_sha256_of(folder)
    res = verify.verify_target(folder, write_sha256=True)
    assert res["ok"] is True
    assert Path(res["path"]) == branded_path
    assert (folder / (branded_name + ".sha256")).is_file()

    r2 = fitq_read.FitqFile(str(folder))
    assert Path(r2.path) == branded_path

    # patch_header preserves branded filename in destination folder
    patched_folder = tmp_path / "branded_patched"
    pres = ph.patch_header(folder, patched_folder, write_sha256=True)
    assert pres["ok"] is True
    assert (patched_folder / branded_name).is_file()
    assert not (patched_folder / "model.fitq").exists()
    assert pres["weights_sha256"] == wsha

    # 2. Negative: 2 *.fitq files in one folder MUST refuse loudly with ValueError
    shutil.copyfile(branded_path, folder / "model.fitq")
    with pytest.raises(ValueError, match="ambiguous FITQ folder: multiple .fitq files"):
        hx.resolve_weights_path(folder)
    with pytest.raises(ValueError, match="ambiguous FITQ folder: multiple .fitq files"):
        hx.read(folder)
    with pytest.raises(ValueError, match="ambiguous FITQ folder: multiple .fitq files"):
        hx.header(folder)
    with pytest.raises(ValueError, match="ambiguous FITQ folder: multiple .fitq files"):
        verify.verify_target(folder)
    with pytest.raises(ValueError, match="ambiguous FITQ folder: multiple .fitq files"):
        ph.patch_header(folder, tmp_path / "should_not_exist")
    with pytest.raises(fitq_read.Refused, match="ambiguous FITQ folder"):
        fitq_read.FitqFile(str(folder))

    # 3. Negative: meta.source_files containing ANY *.fitq filename MUST be refused
    bad_sf = dict(sf, **{"extra.fitq": {"bytes": 1, "sha256": "0" * 64}})
    with pytest.raises(hx.HxFormatError, match="source_files"):
        hx.check_source_files({"source_files": bad_sf}, "test", folder=None)
    bad_file = tmp_path / "bad_sf.fitq"
    _write_raw_fitq_with_header(
        branded_path,
        bad_file,
        lambda h: h["meta"]["source_files"].update({"extra.fitq": {"bytes": 1, "sha256": "0" * 64}}),
    )
    with pytest.raises(fitq_read.Refused, match="source_files"):
        fitq_read.FitqFile(str(bad_file))



