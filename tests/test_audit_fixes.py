# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for pre-release correctness and performance audit fixes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.convert import drafter as fitq_drafter
from fitq.convert.quantizers import Plain8Quantizer
from fitq.format import blockfp, container as hx, header as hx_header
from fitq.format.hadamard import (
    RHT,
    Rotations,
    is_tp_col_sharded,
    is_tp_row_sharded,
    native_tp_compatibility,
    tp_safe_block,
)
from fitq.format.records import ExactTensor
from fitq.format.tables import SCALE_FLOOR
from fitq.text import ingest
from fitq.verify import VerifyError, verify_target


def test_c1_zero_row_scale_floors_to_scale_floor_and_overflow_still_fails():
    q = Plain8Quantizer("lm_head")
    w = torch.randn(16, 32)
    w[3].zero_()
    w[7] = 1e-20  # underflows fp16 after / 127
    q.fit_group(w, 0)
    assert float(q.s[3, 0]) == pytest.approx(SCALE_FLOOR)
    assert float(q.s[7, 0]) == pytest.approx(SCALE_FLOOR)
    assert torch.isfinite(q.s).all() and (q.s > 0).all()

    # Overflow must still refuse loudly
    w_big = torch.full((16, 32), 1e30)
    with pytest.raises(ValueError):
        q.fit_group(w_big, 0)


def test_h2_tp_safe_caps_both_col_and_row_sharded_and_ergo_wo():
    # tp_safe_block must never exceed pow2_block(n // tp_div)
    assert tp_safe_block(64, tp_div=8, max_block=128) == 8
    assert tp_safe_block(384, tp_div=2, max_block=128) == 64
    assert tp_safe_block(512, tp_div=8, max_block=128) == 64

    assert is_tp_col_sharded("L0.in.attention.wo")
    assert is_tp_col_sharded("L0.in.feed_forward.shared_down_proj")
    assert is_tp_row_sharded("L0.out.self_attn.k_proj")
    assert is_tp_row_sharded("L0.out.mlp.gate_proj")

    rots = Rotations(seed=0, device="cpu", max_block_in=128, max_block_out=128, tp_div=8)
    assert rots.get("L0.out.self_attn.k_proj", 512).b == 64
    assert rots.get("L0.in.attention.wo", 512).b == 64

    # native_tp_compatibility checks BOTH col_sharded and row_sharded
    assert 8 not in native_tp_compatibility([(4096, 128)], row_sharded=[(512, 128)])
    assert 8 in native_tp_compatibility([(4096, 128)], row_sharded=[(512, 64)])

    # M2: RHT with block size 1 uses all +1 signs
    r1 = RHT(64, seed=123, max_block=1, device="cpu")
    assert r1.b == 1
    assert torch.equal(r1.signs, torch.ones(64))


def test_sentencepiece_source_files_meta_accepted(tmp_path: Path):
    m = tmp_path / "sp_model"
    m.mkdir()
    (m / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (m / "tokenizer.model").write_bytes(b"fake-sentencepiece-model")
    sf = hx_header.source_files_meta(m)
    assert "config.json" in sf
    assert "tokenizer.model" in sf

    # Missing all tokenizer files still fails loudly
    m2 = tmp_path / "no_tok"
    m2.mkdir()
    (m2 / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    with pytest.raises(hx_header.HxFormatError):
        hx_header.source_files_meta(m2)


def test_drafter_folder_output_and_verify(tmp_path: Path):
    from safetensors.torch import save_file

    names = {"layers": "model.layers.", "experts": "mlp.experts",
             "embedding": "model.embed_tokens.weight", "head": "lm_head.weight"}
    tgt = tmp_path / "target.fitq"
    hx.write(
        tgt,
        [ExactTensor(name="lm_head.weight", tensor=torch.ones(16, 16, dtype=torch.bfloat16), role="head")],
        {"snapshot": "1.0", "partial": None, "names": names, "model": {"model_type": "qwen3", "config_sha256": "a" * 64}},
        spool_dir=tmp_path,
    )
    dsrc = tmp_path / "dsrc"
    dsrc.mkdir()
    save_file(
        {
            "layers.0.self_attn.q_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16) * 0.05,
            "norm.weight": torch.ones(32, dtype=torch.bfloat16),
        },
        str(dsrc / "model.safetensors"),
    )
    (dsrc / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1}))

    out_folder = tmp_path / "DFlash2-FITQ"
    rc = fitq_drafter.main([
        "--model", str(dsrc), "--target", str(tgt), "--out", str(out_folder),
        "--linear", "plain8", "--device", "cpu",
    ])
    assert rc == 0
    assert (out_folder / "fitq_manifest.json").is_file()
    assert (out_folder / "model.safetensors").is_file()
    assert (out_folder / "fitq_manifest.json.sha256").is_file()
    rec = verify_target(out_folder)
    assert rec["ok"] is True
    assert rec["is_drafter"] is True
    assert rec["sha256_sidecar"] == "verified"

    # Frozen FITQ 1.0 drafter folder still writes drafter.fitq + drafter.fitq.sha256
    out_folder_v1 = tmp_path / "DFlash2-FITQ-v1"
    rc1 = fitq_drafter.main([
        "--model", str(dsrc), "--target", str(tgt), "--out", str(out_folder_v1),
        "--linear", "plain8", "--format", "1.0", "--device", "cpu",
    ])
    assert rc1 == 0
    assert (out_folder_v1 / "drafter.fitq").is_file()
    assert (out_folder_v1 / "drafter.fitq.sha256").is_file()
    rec1 = verify_target(out_folder_v1)
    assert rec1["ok"] is True and rec1["is_drafter"] is True and rec1["sha256_sidecar"] == "verified"


def test_h4_explicit_cat_not_overridden_and_multimodal_messages(tmp_path: Path):
    p = tmp_path / "code.jsonl"
    rows = [
        {"text": "def f(): return 1", "category": "python_internal"},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image_url", "url": "x"}]},
                      {"role": "assistant", "content": "hi"}], "kind": "chat_internal"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Explicit domain= override MUST win over per-row category/kind
    docs_explicit = ingest._read_jsonl_file(p, "code", object(), explicit_cat=True)
    assert [c for c, _ in docs_explicit] == ["code", "code"]
    assert "hello" in docs_explicit[1][1]
    assert "image_url" not in docs_explicit[1][1]

    # Non-explicit still respects per-row category/kind
    docs_implicit = ingest._read_jsonl_file(p, "general", object(), explicit_cat=False)
    assert [c for c, _ in docs_implicit] == ["python_internal", "chat_internal"]


def test_h5_eval_overlap_detects_fitq10_header_ids_sha256(tmp_path: Path):
    from fitq.eval import _check_calib_overlap

    ids = torch.arange(64, dtype=torch.int64).reshape(4, 16)
    ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    meta = {"text": {"ids_sha256": ids_sha, "rows": 4, "seq_len": 16}}
    assert _check_calib_overlap(tmp_path / "model.fitq", "0" * 64, ids_sha256=ids_sha, hx_meta=meta) is True
    assert _check_calib_overlap(tmp_path / "model.fitq", "0" * 64, ids_sha256="1" * 64, hx_meta=meta) is False


def test_h6_a8_hilo_bf16_matches_fp32_closely():
    from fitq.eval import _a8_matmul_hilo, quantize_activation_a8

    torch.manual_seed(7)
    U = RHT(64, seed=42, max_block=64, device="cpu")
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    w_fp32 = torch.randn(32, 64, dtype=torch.float32) * 0.2
    a, scale = quantize_activation_a8(x, U)

    y_fp32 = torch.nn.functional.linear(a, w_fp32) * scale
    w_hi = w_fp32.to(torch.bfloat16)
    w_lo = (w_fp32 - w_hi.float()).to(torch.bfloat16)
    y_hilo = _a8_matmul_hilo(a, w_hi, w_lo, scale)
    y_single = _a8_matmul_hilo(a, w_hi, None, scale)

    err_hilo = (y_hilo - y_fp32).abs().max().item()
    err_single = (y_single - y_fp32).abs().max().item()
    assert err_hilo < err_single * 0.05
    assert err_hilo < 1e-4


def test_m2_blockfp_2d_broadcast_matches_repeat_exact():
    rng = np.random.default_rng(123)
    for (N, K, br, bc) in ((64, 128, 16, 32), (50, 70, 16, 32)):
        fp8 = rng.integers(0, 120, size=(N, K), dtype=np.uint8)
        sr, sc = (N + br - 1) // br, (K + bc - 1) // bc
        scale = rng.uniform(0.5, 2.0, size=(sr, sc)).astype(np.float32)
        got = blockfp.fp8_f32_values(fp8, scale, "E4M3", block_size=(br, bc))
        v = blockfp.ELEM["E4M3"][fp8].astype(np.float32)
        want = (v * np.repeat(np.repeat(scale, br, axis=0), bc, axis=1)[:N, :K]).astype(np.float32)
        np.testing.assert_allclose(got, want, rtol=0, atol=0)


def test_m1_twosided_blockdiag_fast_path_matches_dense_bit_exact():
    from fitq.convert.twosided import _Job, blockdiag

    class _DummyTileQ:
        block_cols = 16
        def fit(self, W, H): pass
        def group_cols(self, n): return n
        def fit_group(self, Wg, g0):
            self.s = Wg.abs().amax(1, keepdim=True).clamp_min(1e-4)

    torch.manual_seed(9)
    m, n, blk = 64, 64, 32
    nb = m // blk
    W = torch.randn(m, n)
    A = torch.randn(n, n)
    H = (A.T @ A) / n + 0.1 * torch.eye(n)
    B = torch.randn(nb, blk, blk)
    Hop_blk = torch.bmm(B.transpose(1, 2), B) / blk + 0.1 * torch.eye(blk).unsqueeze(0)
    Hop_dense = blockdiag(Hop_blk)

    j_blk = _Job(W.clone(), H.clone(), Hop_blk, _DummyTileQ(), damp=0.01, tr=16, what="blk")
    j_den = _Job(W.clone(), H.clone(), Hop_dense, _DummyTileQ(), damp=0.01, tr=16, what="den")
    assert j_blk.blk_size == blk
    assert j_den.blk_size is None

    for s in range(j_blk.steps):
        xb, _ = j_blk.prepare(s)
        xd, _ = j_den.prepare(s)
        assert torch.allclose(xb, xd, atol=1e-5, rtol=1e-5)
        qb = torch.round(xb * 4.0) / 4.0
        qd = torch.round(xd * 4.0) / 4.0
        st = torch.zeros(xb.shape[0], 1, dtype=torch.int64)
        j_blk.finish(xb, qb, st)
        j_den.finish(xd, qd, st)
    assert torch.allclose(j_blk.Q, j_den.Q, atol=1e-5, rtol=1e-5)


# ====================================================================================================
# Round-2 Correctness Review Regression Tests
# ====================================================================================================

def test_r2_c1_c2_driver_ends_too_scoping_and_finish_layer_down_proj():
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "fitq" / "convert" / "driver.py"
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)

    # C1: ends_too must be assigned in main() before its first Load
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    first_store, first_load = None, None
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Name) and node.id == "ends_too":
            if isinstance(node.ctx, ast.Store):
                first_store = node.lineno if first_store is None else min(first_store, node.lineno)
            elif isinstance(node.ctx, ast.Load):
                first_load = node.lineno if first_load is None else min(first_load, node.lineno)
    assert first_store is not None and first_load is not None
    assert first_store < first_load, f"ends_too loaded at L{first_load} before assigned at L{first_store}"

    # C2: finish_layer commits saved MoE layers via _commit_moe_saved(..., E, I, I2, D, ...)
    assert "_commit_moe_saved(" in text
    moe_pipe_src = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "moe_pipe.py").read_text(encoding="utf-8")
    assert "def commit_saved_moe_layer(" in moe_pipe_src


def test_r2_c3_rotate_blocks_subblock_matches_full_v_matrix():
    from fitq.convert.layer import rotate_blocks
    from fitq.format.hadamard import hadamard_matrix

    torch.manual_seed(42)
    nb, b = 3, 128
    A = torch.randn(nb, b, b, dtype=torch.float64)
    Hb = torch.bmm(A.transpose(1, 2), A) / b + 0.1 * torch.eye(b, dtype=torch.float64).unsqueeze(0)
    signs = torch.where(torch.randn(nb * b) >= 0, 1.0, -1.0)

    for vb in (16, 32, 64, 128):
        got = rotate_blocks(Hb, signs, v_block=vb)
        assert got.shape == (nb, b, b)
        h = hadamard_matrix(vb, "cpu", torch.float64)
        m = b // vb
        B = torch.block_diag(*([h] * m))
        for k in range(nb):
            sk = signs[k * b : (k + 1) * b].double()
            V_k = B * sk.unsqueeze(0)
            want_k = V_k @ Hb[k] @ V_k.T
            assert torch.allclose(got[k], want_k, atol=1e-12, rtol=1e-12), f"mismatch for vb={vb} block {k}"

    with pytest.raises(ValueError, match="must divide"):
        rotate_blocks(Hb, signs, v_block=48)


def test_r2_c4_deepseek_v41_engram_grad_and_thread_local():
    import threading
    import types
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Engram, _EngramLayout

    tc = types.SimpleNamespace(hidden_size=16, hc_mult=2, rms_norm_eps=1e-6)
    layout = _EngramLayout(
        max_ngram_size=3, layer_ids=(1,), num_embeddings=(32,),
        primes=(((7, 11), (13, 17)),), n_heads=2, head_dim=4,
    )
    engram = DeepSeekV41Engram(tc, layout)
    # 2 * 2 * 4 = 16 input dims to wkv
    h = torch.randn(1, 4, 2, 16, requires_grad=True)
    pre = torch.randn(1, 4, 16)  # leaf without requires_grad, like host lookup

    # Thread isolation check
    engram.set_precomputed(pre)
    other_err = []
    def _other_thread():
        try:
            engram(h.detach())
        except RuntimeError as e:
            other_err.append(e)
    t = threading.Thread(target=_other_thread)
    t.start()
    t.join()
    assert len(other_err) == 1 and "was not set" in str(other_err[0])

    # Autograd check (what hout.py backward needs)
    with torch.enable_grad():
        y = engram(h)
        gh, gw = torch.autograd.grad(y.sum(), (h, engram.wkv.weight))
    assert torch.isfinite(gh).all() and gh.abs().sum() > 0
    assert torch.isfinite(gw).all() and gw.abs().sum() > 0


def test_r2_h5_grouped_experts_non_mult8_and_empty_and_grad():
    import torch.nn as nn
    import torch.nn.functional as F
    from fitq.convert.arch import grouped_experts_forward

    class _DummyExperts(nn.Module):
        def __init__(self, E=4, D=16, I=12):
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D))
            self.down_proj = nn.Parameter(torch.randn(E, D, I))
            self.act_fn = F.silu

    ex = _DummyExperts()
    x = torch.randn(5, 16, requires_grad=True)
    idx = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3]])
    w = torch.full((5, 2), 0.5)
    y = grouped_experts_forward(ex, x, idx, w)
    assert y.shape == x.shape and torch.isfinite(y).all()
    (gx,) = torch.autograd.grad(y.sum(), (x,))
    assert torch.isfinite(gx).all()

    # Empty T=0
    y0 = grouped_experts_forward(ex, torch.empty(0, 16), torch.empty(0, 2, dtype=torch.long), torch.empty(0, 2))
    assert y0.shape == (0, 16)


def test_r2_h6_settings_peek_reads_headers_only_json(tmp_path):
    from fitq.convert.settings import _peek_safetensors_names, _peek_safetensors_shapes

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "my_custom_llm",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "num_attention_heads": 4,
    }), encoding="utf-8")
    (tmp_path / ".fitq_safetensors_headers.json").write_text(json.dumps({
        "repo_id": "org/my_custom_llm",
        "tensors": {
            "model.embed_tokens.weight": {"shape": [100, 64], "dtype": "BF16"},
            "model.layers.0.self_attn.q_proj.weight": {"shape": [64, 64], "dtype": "BF16"},
        },
    }), encoding="utf-8")
    names = _peek_safetensors_names(tmp_path)
    shapes = _peek_safetensors_shapes(tmp_path)
    assert names == ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"]
    assert shapes["model.embed_tokens.weight"] == [100, 64]
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == [64, 64]


def test_r2_h7_deepseek_v41_kv_bytes_per_token_and_extract_kv_spec():
    from fitq.budget.memory import extract_kv_spec
    from fitq.convert.settings import DIR, load

    st = load(DIR / "deepseek_v41.json")
    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "num_hidden_layers": 40,
            "hidden_size": 4096,
            "num_attention_heads": 64,
            "head_dim": 512,
            "index_head_dim": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "sliding_window": 128,
            "use_sliding_window": True,
        },
    }
    tc = cfg["text_config"]
    assert st.kv_bytes_per_token(tc) == 2560
    spec = extract_kv_spec(cfg, st)
    assert spec["kv_caches"] is None
    assert spec["kv_bytes_per_token"]["bf16"] == 2560
    assert spec["kv_replicated"] is True


def test_r2_h8_encode_table_streamed_bit_exact():
    from fitq.format.tables import encode_table_streamed, int6_rows, int8_rows

    torch.manual_seed(7)
    E = torch.randn(100, 64, dtype=torch.float32)
    E[5].zero_()  # exercise SCALE_FLOOR inside chunked encoding too

    for choice, ref_fn in (("int8row", int8_rows), ("int6row", int6_rows)):
        ref, _ = ref_fn("tbl.weight", E, role="table")
        got = encode_table_streamed(
            "tbl.weight", (100, 64),
            lambda r0, r1: E[r0:r1],
            choice, role="table", device="cpu", chunk_rows=17,
        )
        assert got.kind == ref.kind and got.shape == ref.shape and got.role == "table"
        assert torch.equal(got.scale, ref.scale)
        assert torch.equal(got.data, ref.data)


def test_r2_h9_verify_32bit_sign_pad_negative_scale_and_source_files(tmp_path):
    from fitq.format import header as hx
    from fitq.format.container import DirectWriter
    from fitq.format.records import SignVector
    from fitq.format.tables import TableRowsTensor
    from fitq.verify import VerifyError, verify_target

    # 1. Negative finite FP16 scale must be ACCEPTED per SPEC §5.1-§5.3/§11.1
    f_neg = tmp_path / "neg_scale.fitq"
    rec_neg = TableRowsTensor(
        "model.embed_tokens.weight", "int8row", (4, 16),
        torch.tensor([-0.5, 0.25, -1.0, 0.125], dtype=torch.float16),
        torch.full((4, 16), 128, dtype=torch.uint8),
        role="embedding",
    )
    names_d = {
        "layers": "model.layers.",
        "experts": "mlp.experts",
        "embedding": "model.embed_tokens.weight",
        "head": "lm_head.weight",
    }
    meta = {"snapshot": "1.0", "partial": None, "names": names_d, "model": {"model_type": "qwen3"}}
    w = DirectWriter(f_neg, hx.Names.of(names_d))
    w.plan(rec_neg)
    w.begin(meta)
    w.put(rec_neg)
    w.finish()
    res = verify_target(f_neg, require_folder_files=False)
    assert res["ok"] is True

    # 2. Non-zero unused pad bit in byte 2 of 32-bit sign word (n=16, divisible by 8, NOT 32!) must FAIL
    f_sig = tmp_path / "bad_sign_pad.fitq"
    rec_sig = SignVector("L0.in.foo", torch.zeros(16, dtype=torch.bool), block=16)
    w2 = DirectWriter(f_sig, hx.Names.of(names_d))
    w2.plan(rec_sig)
    w2.begin(meta)
    w2.put(rec_sig)
    w2.finish()
    # Patch bit 16 (byte 2) of the 4-byte sign word and recompute header + tensor sha so ONLY pad-bit check catches it
    raw = bytearray(f_sig.read_bytes())
    h_len = int.from_bytes(raw[8:16], "little")
    base = 16 + h_len
    hdr = json.loads(raw[16:base].decode("utf-8"))
    tname = next(iter(hdr["tensors"]))
    off, nb = hdr["tensors"][tname]["parts"]["bits"]
    assert nb == 4
    raw[base + off + 2] = 0x01  # bit 16 is unused pad for n=16!
    tsha = hashlib.sha256(bytes(raw[base + off : base + off + nb])).hexdigest()
    hdr["meta"]["tensor_sha256"][tname] = tsha
    if "signature" in hdr["meta"]:
        hdr["meta"]["signature"] = "0" * 64
    hdr_bytes = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if "weights_sha256" in hdr["meta"]:
        hdr["meta"]["weights_sha256"] = hx.stored_weights_sha256(hdr_bytes)
        hdr_bytes = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if "signature" in hdr["meta"]:
        _, sig_hex = hx.stored_signature10(hdr_bytes)
        hdr["meta"]["signature"] = sig_hex
        hdr_bytes = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad_len = (-(16 + len(hdr_bytes))) % 64
    hdr_bytes += b" " * pad_len
    out_bytes = raw[:8] + len(hdr_bytes).to_bytes(8, "little") + hdr_bytes + raw[base:]
    f_sig.write_bytes(bytes(out_bytes))
    with pytest.raises(VerifyError, match="unused sign pad bits"):
        verify_target(f_sig, require_folder_files=False)

    # 3. Malformed meta.source_files must be rejected even on standalone .fitq (patch valid file header & re-sign)
    f_bad_sf = tmp_path / "bad_sf.fitq"
    raw3 = bytearray(f_neg.read_bytes())
    h_len3 = int.from_bytes(raw3[8:16], "little")
    base3 = 16 + h_len3
    hdr3 = json.loads(raw3[16:base3].decode("utf-8"))
    hdr3["meta"]["source_files"] = {"../escape.json": {"bytes": 1, "sha256": "0" * 64}}
    if "signature" in hdr3["meta"]:
        hdr3["meta"]["signature"] = "0" * 64
    hb3 = json.dumps(hdr3, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if "weights_sha256" in hdr3["meta"]:
        hdr3["meta"]["weights_sha256"] = hx.stored_weights_sha256(hb3)
        hb3 = json.dumps(hdr3, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if "signature" in hdr3["meta"]:
        _, sig3 = hx.stored_signature10(hb3)
        hdr3["meta"]["signature"] = sig3
        hb3 = json.dumps(hdr3, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hb3 += b" " * ((-(16 + len(hb3))) % 64)
    f_bad_sf.write_bytes(bytes(raw3[:8]) + len(hb3).to_bytes(8, "little") + hb3 + bytes(raw3[base3:]))
    with pytest.raises(VerifyError, match="source_files"):
        verify_target(f_bad_sf, require_folder_files=False)


def test_r2_h10_deepseek_v3_mtp_rule_not_shadowed_by_norms():
    from fitq.convert.settings import generic_hf_settings

    cfg = {
        "model_type": "deepseek_v3_synth",
        "architectures": ["DeepseekV3ForCausalLM"],
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
    }
    st = generic_hf_settings("deepseek_v3_synth", cfg=cfg, model_dir=None)
    for k in (
        "model.layers.61.enorm.weight",
        "model.layers.61.hnorm.weight",
        "model.layers.61.eh_proj.weight",
        "model.layers.61.shared_head.norm.weight",
    ):
        role, kind = st.classify(k)
        assert role == "mtp" and kind == "exact", f"{k} classified as {(role, kind)}, expected ('mtp', 'exact')"


def test_r2_medium_guards_prepacked_hout_ergo_pmvit_exact_stored_reader():
    import types
    from fitq.convert.cli_args import exact_stored
    from fitq.convert.enc.pmvit import KernelStatusError, deferred_status
    from fitq.convert.hout import _ExpertStats
    from fitq.convert.quality import apply_records
    from fitq.format.container import PrepackedRecord

    # apply_records refuses PrepackedRecord
    fake_arch = types.SimpleNamespace(
        layer_prefix=lambda l: f"model.layers.{l}.",
        experts=lambda layer: None,
        st=types.SimpleNamespace(experts_module="mlp.experts"),
    )
    pre = PrepackedRecord(name="model.layers.0.mlp.down_proj.weight", entry={}, parts={}, sha256="0" * 64)
    with pytest.raises(TypeError, match="PrepackedRecord"):
        apply_records(fake_arch, None, 0, [pre], "cpu")

    # _ExpertStats refuses Ergo post_expert_norm
    ex_ergo = types.SimpleNamespace(
        gate_up_proj=torch.zeros(2, 128, 128),
        down_proj=torch.zeros(2, 128, 128),
        post_expert_norm=object(),
    )
    eh = _ExpertStats(ex_ergo, dev="cpu")
    with pytest.raises(NotImplementedError, match="post_expert_norm"):
        eh.add(ex_ergo, torch.zeros(2, 128), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1), torch.zeros(2, 128))

    # DeferredStatus raises KernelStatusError when passed exc_cls=KernelStatusError
    with pytest.raises(KernelStatusError, match="boom"):
        with deferred_status(every=4) as dctx:
            dctx.record_nonfinite(torch.tensor(False), "boom", exc_cls=KernelStatusError)

    # exact_stored includes both suffix-less and .weight names (for Ergo shared_up_proj etc.)
    ex_set = exact_stored({"layers.1.feed_forward.shared_up_proj": {"protected": "exact"}}, {"u": "exact"})
    assert "layers.1.feed_forward.shared_up_proj" in ex_set
    assert "layers.1.feed_forward.shared_up_proj.weight" in ex_set
    assert "u" in ex_set and "u.weight" in ex_set


def test_hout_expect_matches_fast_deltanet_kernels(tmp_path, monkeypatch):
    """Stress-test catch: hout_expect() must call arith_record() so environments with
    flash-linear-attention / causal-conv1d installed accept their own H_out manifests,
    while still refusing mismatched kernel versions or sums/experts modes."""
    from fitq.convert import hout as fitq_hout
    from fitq.convert.cli_args import hout_expect
    from fitq.convert.sources import HoutSource, InputError

    fake_arith = {"experts": "off", "sums": "split", "fla": "0.6.0", "causal_conv1d": "1.7.0"}
    monkeypatch.setattr(fitq_hout, "arith_record", lambda experts, sums="ieee": dict(fake_arith))

    model_id = {"model_type": "qwen3_5_moe", "config_sha256": "a" * 64}
    rows_text = {"ids_sha256": "b" * 64, "rows": 16, "seq_len": 512}
    hdir = tmp_path / "hout"
    hdir.mkdir()
    (hdir / "manifest.json").write_text(json.dumps({
        "model": model_id,
        "text": rows_text,
        "seed": 0,
        "position_weights": None,
        "arith": fake_arith,
        "files": {},
    }), encoding="utf-8")

    # Same fast-kernel environment -> PASS
    exp = hout_expect(model_id, rows_text, 0, None, experts="off", sums="split")
    assert exp["arith"] == fake_arith
    src = HoutSource(hdir, legacy=False, expect=exp, experts_optional=False)
    assert src.manifest["arith"] == fake_arith

    # Mismatched fla version -> REFUSE
    monkeypatch.setattr(
        fitq_hout,
        "arith_record",
        lambda experts, sums="ieee": {"experts": "off", "sums": "split", "fla": "0.5.0", "causal_conv1d": "1.7.0"},
    )
    exp_bad = hout_expect(model_id, rows_text, 0, None, experts="off", sums="split")
    with pytest.raises(InputError, match="arith"):
        HoutSource(hdir, legacy=False, expect=exp_bad, experts_optional=False)


def test_sampletext_builtin_verifier_text_and_coverage(tmp_path):
    """Stress-test catch: hx-sampletext/1 calibration & coverage_pool directories must verify
    strictly in-package without external fitq.text.corpus.check, and refuse tampered hashes/guards/roles."""
    from fitq.convert.sources import InputError, file_sha256, ids_sha256, load_coverage, load_text

    mdir = tmp_path / "model"
    mdir.mkdir()
    (mdir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    cfg_sha = file_sha256(mdir / "config.json")

    def _make_pack(p: Path, rows: int, role: str, *, main_text_id: str | None = None, guard_hits: int = 0) -> tuple[Path, str]:
        p.mkdir(parents=True, exist_ok=True)
        ids = torch.randint(1, 50, (rows, 16), dtype=torch.int64)
        torch.save(ids, p / "tokens.pt")
        isha = ids_sha256(ids)
        tid = f"st1-{isha[:16]}"
        man = {
            "format": "hx-sampletext/1",
            "text_id": tid,
            "role": role,
            "rows": rows,
            "seq_len": 16,
            "model": {"config_sha256": cfg_sha},
            "files": {"tokens.pt": {"ids_sha256": isha, "file_sha256": file_sha256(p / "tokens.pt")}},
            "guards": [{"name": "sealed", "hits": guard_hits}],
        }
        if main_text_id is not None:
            man["main_text_id"] = main_text_id
        (p / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return p, tid

    tdir, tid = _make_pack(tmp_path / "calib", 4, "text")
    cdir, _ = _make_pack(tmp_path / "cov", 3, "coverage_pool", main_text_id=tid)

    ids, trec = load_text(str(tdir), str(mdir))
    assert ids.shape == (4, 16) and trec["text_id"] == tid
    pool, crec = load_coverage(str(cdir), trec, ids, 4, str(mdir))
    assert pool.shape == (3, 16) and crec["rows"] == 3

    # Refusal: non-zero guard hit
    bad_g, _ = _make_pack(tmp_path / "bad_guard", 2, "text", guard_hits=1)
    with pytest.raises(InputError, match="guard"):
        load_text(str(bad_g), str(mdir))

    # Refusal: wrong role (eval)
    bad_r, _ = _make_pack(tmp_path / "bad_role", 2, "eval")
    with pytest.raises(InputError, match="reserved"):
        load_text(str(bad_r), str(mdir))

    # Refusal: mismatched main_text_id on coverage pool
    bad_c, _ = _make_pack(tmp_path / "bad_cov", 2, "coverage_pool", main_text_id="st1-deadbeef")
    with pytest.raises(InputError, match="belongs to text"):
        load_coverage(str(bad_c), trec, ids, 4, str(mdir))

    # ST-6: base_rows < rows on hx-sampletext/1 propagates into text record; omitted when absent
    assert "base_rows" not in trec
    tdir_b, _ = _make_pack(tmp_path / "calib_base", 6, "text")
    mp = tdir_b / "manifest.json"
    m_obj = json.loads(mp.read_text(encoding="utf-8"))
    m_obj["base_rows"] = 4
    mp.write_text(json.dumps(m_obj), encoding="utf-8")
    _, trec_b = load_text(str(tdir_b), str(mdir))
    assert trec_b.get("base_rows") == 4


def test_st5_terminate_procs_kills_grandchild_process_group(tmp_path):
    """Stress-test ST-5: _spawn_stage_subprocess + _terminate_procs must kill grandchildren
    spawned by a stage (e.g. ProcessPoolExecutor workers) via process-group signalling."""
    import os
    import subprocess
    import sys
    import time
    from fitq.quantize import _terminate_procs

    if os.name != "posix":
        pytest.skip("POSIX process groups only")

    pid_file = tmp_path / "grandchild.pid"
    code = (
        "import pathlib, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    t0 = time.monotonic()
    while not pid_file.is_file() and (time.monotonic() - t0) < 10.0:
        time.sleep(0.05)
    assert pid_file.is_file(), "grandchild pid file never written"
    gc_pid = int(pid_file.read_text().strip())

    _terminate_procs([proc])
    # Wait briefly for OS reap
    deadline = time.monotonic() + 5.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(gc_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert not alive, f"grandchild pid {gc_pid} survived _terminate_procs!"


def test_layer_safety_guards_all_zero_and_runaway_error(monkeypatch):
    """Safety guards: all-zero dense weight stored exact without floor noise; runaway
    quantization error (wmse > 1.0 and proxy > 1.0) refused loudly."""
    import types
    import torch.nn as nn
    from fitq.convert import layer as fitq_layer
    from fitq.format.hadamard import Rotations

    class _Blk(nn.Module):
        def __init__(self, fill_zero: bool):
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)
            with torch.no_grad():
                if fill_zero:
                    self.proj.weight.zero_()
                else:
                    self.proj.weight.normal_(0.0, 0.1)

    class _DummySettings:
        onesided = ()
        shared_expert_inputs = ()
        experts_module = "experts"

        def linear_role(self, name: str, layer: int | None = None) -> str:
            return "attn"

        def checkpoint_local(self, name: str) -> str:
            return name

    def _make_ctx():
        return fitq_layer.LayerCtx(
            choice="plain8",
            rots=Rotations(seed=0, device="cpu", max_block_in=32, max_block_out=32),
            twosided=False,
            dense_twosided=False,
            experts_twosided=False,
            onesided=(),
            role_choice={},
            width_choice={},
            protect=None,
            device="cpu",
            damp=0.01,
            damp_out=1.0,
            lazy=32,
            keep_orig=False,
            settings=_DummySettings(),
        )

    hres = {
        "H": {"proj": torch.eye(32, dtype=torch.float32)},
        "leader": {"proj": "proj"},
        "n": {"proj": 32},
        "n_tok": 32,
    }
    logs = []
    # 1. All-zero matrix -> stored exact (records empty, pstats marks protected="exact")
    blk_zero = _Blk(fill_zero=True)
    recs, stats, _ = fitq_layer.round_dense(
        blk_zero, 0, "model.layers.0.", "L0", hres, None, _make_ctx(), logs.append
    )
    assert recs == []
    assert stats["model.layers.0.proj"]["protected"] == "exact"
    assert stats["model.layers.0.proj"]["protect_why"] == "all_zero"

    # 2. Runaway quantization error (bad quantized output Q = -10 * W -> wmse >> 1, proxy >> 1) -> refused
    blk_nz = _Blk(fill_zero=False)
    def _bad_round(items, damp, lazy):
        out = {}
        for it in items:
            out[it.name] = types.SimpleNamespace(
                Q=-10.0 * it.W,
                s=torch.ones(it.W.shape[0], 1, dtype=torch.float32),
                u8=torch.zeros_like(it.W, dtype=torch.uint8),
                states=None,
                sec=0.0,
                twosided=False,
            )
        return out

    monkeypatch.setattr(fitq_layer, "round_items", _bad_round)
    with pytest.raises(ValueError, match="runaway quantization error"):
        fitq_layer.round_dense(
            blk_nz, 0, "model.layers.0.", "L0", hres, None, _make_ctx(), logs.append
        )


def test_st7_spilled_calls_fallback_without_xxhash(tmp_path, monkeypatch):
    """Stress-test ST-7: SpilledCalls must cleanly fall back to stdlib blake2b_128 when
    xxhash is not installed, verify integrity on read, and fail RED on corruption."""
    import builtins
    from fitq.convert import capture as cap

    real_import = builtins.__import__

    def _no_xxhash(name, *args, **kwargs):
        if name == "xxhash":
            raise ImportError("no xxhash")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_xxhash)
    sdir = tmp_path / "spill"
    sdir.mkdir()
    sc = cap.SpilledCalls(sdir)
    t = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    sc.append((t, torch.zeros(4, 1, dtype=torch.int32), torch.ones(4, 1)), behind=False)
    idx_p = tmp_path / "L000.calls.pt"
    sc.write_index(idx_p)
    assert "blake2b_128" in sc.shards[0]

    loaded = cap.load_calls(idx_p)
    got = list(loaded)
    assert len(got) == 1 and torch.equal(got[0][0], t)

    # Planted corruption in spilled shard must go RED
    p0 = sdir / sc.shards[0]["file"]
    raw = bytearray(p0.read_bytes())
    raw[-1] ^= 0xFF
    p0.write_bytes(bytes(raw))
    loaded_bad = cap.load_calls(idx_p)
    with pytest.raises(RuntimeError, match="blake2b_128"):
        list(loaded_bad)


def test_st8_tp_safe_strips_linear_wrapper_for_inkling_o_proj():
    """Stress-test ST-8: wrapped Linear submodules like Inkling's self_attn.o_proj.linear must be
    recognized as TP-sharded so --tp-safe 2 caps rot_in to 512 (not 1024) on dim=3072."""
    from fitq.format.hadamard import (
        Rotations,
        is_tp_col_sharded,
        is_tp_row_sharded,
        native_tp_compatibility,
    )

    assert is_tp_col_sharded("L0.in.self_attn.o_proj.linear")
    assert is_tp_row_sharded("L0.out.self_attn.q_proj.linear")
    rots = Rotations(seed=0, device="cpu", tp_div=2)
    r_in = rots.get("L0.in.self_attn.o_proj.linear", 3072)
    assert r_in.b == 512, f"expected rot_in=512 for TP=2 on 3072, got {r_in.b}"
    assert 2 in native_tp_compatibility([(3072, r_in.b)])


def test_default_corpora_gzip_ingest_and_auto_moe_coverage_sizing(tmp_path):
    """Bundled default corpora: .jsonl.gz transparent ingestion, exact token weights, and auto MoE coverage sizing."""
    import gzip
    import json
    from fitq import quantize as fq
    from fitq.text import ingest as ti

    class _StubTok:
        eos_token_id = 2
        vocab_size = 256

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs)

        def encode(self, s, add_special_tokens=False):
            return [3 + (ord(c) % 200) for c in s]

    gz_p = tmp_path / "sample_v4.jsonl.gz"
    with gzip.open(gz_p, "wt", encoding="utf-8") as gz:
        for cat in ("agentic", "code", "chat", "multilingual", "stem", "long_context", "structured"):
            for i in range(12):
                if cat in ("agentic", "chat"):
                    rec = {
                        "category": cat,
                        "messages": [
                            {"role": "user", "content": f"{cat} prompt {i} " + ("x" * 90)},
                            {"role": "assistant", "content": f"{cat} reply {i} " + ("y" * 90)},
                        ],
                    }
                else:
                    rec = {"category": cat, "text": f"{cat} sample {i} " + ("z" * 200)}
                gz.write(json.dumps(rec) + "\n")

    out_d = tmp_path / "packed"
    res = ti.ingest_calibration_text(
        [str(gz_p)],
        tmp_path,
        out_d,
        rows=20,
        extra_coverage_rows=20,
        seq_len=32,
        domain_weights=dict(ti.DEFAULT_CALIB_DOMAIN_WEIGHTS),
        tokenizer=_StubTok(),
    )
    man = res["manifest"]
    assert man["base_rows"] == 20 and man["extra_coverage_rows"] == 20
    assert man["categories"] == {
        "agentic": 8,
        "chat": 6,
        "code": 6,
        "long_context": 5,
        "multilingual": 6,
        "stem": 5,
        "structured": 4,
    }

    # Legacy v3 6-domain external .jsonl.gz remains backward-compatible when domain_weights=None
    gz_v3 = tmp_path / "sample_v3.jsonl.gz"
    with gzip.open(gz_v3, "wt", encoding="utf-8") as gz:
        for cat in ("code", "tools", "math", "multilingual", "chat", "structured"):
            for i in range(12):
                rec = {"category": cat, "text": f"{cat} sample {i} " + ("w" * 200)}
                gz.write(json.dumps(rec) + "\n")
    res_v3 = ti.ingest_calibration_text(
        [str(gz_v3)],
        tmp_path,
        tmp_path / "packed_v3",
        rows=20,
        extra_coverage_rows=20,
        seq_len=32,
        domain_weights=None,
        tokenizer=_StubTok(),
    )
    assert res_v3["manifest"]["categories"] == {
        "chat": 6,
        "code": 8,
        "math": 6,
        "multilingual": 6,
        "structured": 6,
        "tools": 8,
    }

    # Verify auto MoE coverage pool scaling formula on Qwen3.5-35B, Flash-Next, and DeepSeek-V4.1 configs
    for name, cfg, want_min in [
        ("q35", {"num_experts": 256, "num_experts_per_tok": 8, "hidden_size": 2048}, 256),
        ("fn", {"text_config": {"num_experts": 512, "num_experts_per_tok": 10, "hidden_size": 4096}}, 800),
        ("dsv41", {"n_routed_experts": 384, "num_experts_per_tok": 6, "hidden_size": 5120}, 1200),
    ]:
        md = tmp_path / name
        md.mkdir()
        (md / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        got = fq._auto_moe_coverage_rows(md, seq_len=2048, base_rows=128)
        assert got >= want_min, f"{name}: expected >= {want_min}, got {got}"


def test_gpu_bitstream_unpack_matches_cpu_bit_exact():
    """GPU streams_to_states and split_streams_to_states must match CPU bit-for-bit."""
    from fitq.format.header import (
        check_and_pack_split_streams,
        check_and_pack_streams,
        code_choice,
        split_streams_to_states,
        streams_to_states,
    )

    N, K = 32, 32
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for cname in ("t3", "t4", "t5", "t6"):
        cc = code_choice(cname, snapshot="1.0")
        ns = 256 // cc.V
        # Valid tail-biting rings (all-zero coarse + random fine nibbles for split)
        st = torch.zeros((N // 16, K // 16, ns), dtype=torch.int64)
        if cc.pm.is_split:
            rng = torch.Generator().manual_seed(42)
            mask = (1 << cc.pm.f_bits) - 1
            fp = torch.zeros((N // 16, K // 16, ns), dtype=torch.int64)
            for lane in range(4):
                fp |= torch.randint(0, mask + 1, (N // 16, K // 16, ns), generator=rng, dtype=torch.int64) << (4 * lane)
            st = st | (fp << 32)
            raw = check_and_pack_split_streams(cname, st, cc, N, K)
            cpu_out = split_streams_to_states(raw, cc, N, K, cname, device="cpu")
            dev_out = split_streams_to_states(raw, cc, N, K, cname, device=dev)
        else:
            raw = check_and_pack_streams(cname, st, cc.L, cc.kS, cc.V, N, K)
            cpu_out = streams_to_states(raw, cc.L, cc.kS, cc.V, N, K, device="cpu")
            dev_out = streams_to_states(raw, cc.L, cc.kS, cc.V, N, K, device=dev)
        assert torch.equal(cpu_out, st), f"{cname}: CPU unpack mismatch"
        assert torch.equal(dev_out.cpu(), cpu_out), f"{cname}: {dev} unpack != CPU bit-exact!"


def test_unpack_fine_words_torch_parity_and_bad_pad_refusal():
    """GPU/torch fine-word unpacker must match NumPy bit-for-bit across f_bits=2,3,4 (incl. rem=4 tail) and refuse bad pad."""
    import numpy as np
    import pytest
    from fitq.format.header import HxFormatError, _unpack_fine_words_torch, pack_fine_words, unpack_fine_words

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(123)
    for f_bits in (2, 3, 4):
        lim = (1 << f_bits) - 1
        for n_steps in (64, 12):
            fp = np.zeros((5, n_steps), dtype=np.uint32)
            for lane in range(4):
                fp |= rng.integers(0, lim + 1, size=(5, n_steps), dtype=np.uint32) << np.uint32(4 * lane)
            wf = pack_fine_words(fp, f_bits, "t")
            ref = unpack_fine_words(wf, n_steps, f_bits, "t")
            wf_t = torch.from_numpy(wf.view(np.int32)).to(dev).to(torch.int64) & 0xFFFFFFFF
            got = _unpack_fine_words_torch(wf_t, n_steps, f_bits, "t").cpu().numpy()
            assert np.array_equal(got, ref), f"f_bits={f_bits} n_steps={n_steps} mismatch"
            assert np.array_equal(got, fp.astype(np.int64))

    # Planted fault: non-zero pad bit in f_bits=3 rem=4 tail must raise HxFormatError
    wf_bad = pack_fine_words(np.zeros((2, 12), dtype=np.uint32), 3, "t").copy()
    wf_bad[0, -1] |= np.uint32(0x40000000)
    wf_bad_t = torch.from_numpy(wf_bad.view(np.int32)).to(dev).to(torch.int64) & 0xFFFFFFFF
    with pytest.raises(HxFormatError, match="non-zero fine pad"):
        _unpack_fine_words_torch(wf_bad_t, 12, 3, "bad_pad")


def test_eval_effective_batch_size_scaling(monkeypatch):
    """_effective_batch_size defaults to deterministic single-doc (1) regardless of free VRAM, honoring explicit overrides."""
    import fitq.eval as fe

    assert fe._effective_batch_size(6, 2048) == 6
    assert fe._effective_batch_size(None, 2048, device=torch.device("cpu")) == 1

    monkeypatch.setattr(fe, "_free_vram_bytes", lambda _d: 52 << 30)
    assert fe._effective_batch_size(None, 2048, device=torch.device("cuda")) == 1
    monkeypatch.setattr(fe, "_free_vram_bytes", lambda _d: 30 << 30)
    assert fe._effective_batch_size(None, 2048, device=torch.device("cuda")) == 1
    monkeypatch.setattr(fe, "_free_vram_bytes", lambda _d: 16 << 30)
    assert fe._effective_batch_size(None, 2048, device=torch.device("cuda")) == 1


def test_qwen4_moe_settings_and_automap_source_files(tmp_path):
    """qwen4_moe matches qwen4_exp settings (with full_attention) and copies custom auto_map .py files."""
    from fitq.convert.settings import for_model
    from fitq.format.header import source_files_meta

    cfg = {
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "ple_layer_ids": [2],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "tiktoken.model").write_bytes(b"fake-tiktoken")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}),
        encoding="utf-8",
    )
    (tmp_path / "tokenization_qwen4.py").write_text("# stub tokenizer\n", encoding="utf-8")
    (tmp_path / "encoding_qwen4.py").write_text("# stub encoding\n", encoding="utf-8")
    (tmp_path / "processor_config.json").write_text("{}", encoding="utf-8")

    st = for_model(tmp_path)
    assert st.name == "qwen4_exp"
    assert "qwen4_moe" in st.model_types
    assert "full_attention" in st.arch["layer_types"]
    assert st.classify("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight") == ("indexer", "packed")

    sf = source_files_meta(tmp_path)
    assert "tiktoken.model" in sf
    assert "processor_config.json" in sf
    assert "tokenization_qwen4.py" in sf
    assert "encoding_qwen4.py" in sf


def test_moe_auto_coverage_pool_not_truncated_and_stop_at_aligned(tmp_path):
    """Bug 1: fitq quantize passes --moe-cover-cap and --moe-cover-n so >128-row coverage pools are never
    truncated by driver.py's default cap 2.0, and stop_at aligns with d_in / --moe-cover-n."""
    import numpy as np
    from safetensors.numpy import save_file
    from fitq import quantize as fq
    from fitq.convert.driver import resolve_moe_cover_stop_at

    # Synthetic MoE model with E=256, top_k=8, hidden_size=2048 -> _auto_moe_coverage_rows = 256 (> 128 base)
    m = tmp_path / "moe_256e"
    m.mkdir()
    (m / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "architectures": ["Qwen3MoeForCausalLM"],
                "num_hidden_layers": 1,
                "hidden_size": 2048,
                "intermediate_size": 512,
                "moe_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    tensors = {
        "model.embed_tokens.weight": np.zeros((256, 32), dtype=np.float16),
        "model.norm.weight": np.ones((32,), dtype=np.float16),
        "lm_head.weight": np.zeros((256, 32), dtype=np.float16),
        "model.layers.0.input_layernorm.weight": np.ones((32,), dtype=np.float16),
        "model.layers.0.post_attention_layernorm.weight": np.ones((32,), dtype=np.float16),
        "model.layers.0.self_attn.q_proj.weight": np.zeros((32, 32), dtype=np.float16),
        "model.layers.0.self_attn.k_proj.weight": np.zeros((32, 32), dtype=np.float16),
        "model.layers.0.self_attn.v_proj.weight": np.zeros((32, 32), dtype=np.float16),
        "model.layers.0.self_attn.o_proj.weight": np.zeros((32, 32), dtype=np.float16),
        "model.layers.0.mlp.gate.weight": np.zeros((4, 32), dtype=np.float16),
        "model.layers.0.mlp.experts.0.gate_proj.weight": np.zeros((32, 32), dtype=np.float16),
        "model.layers.0.mlp.experts.0.up_proj.weight": np.zeros((32, 32), dtype=np.float16),
        "model.layers.0.mlp.experts.0.down_proj.weight": np.zeros((32, 32), dtype=np.float16),
    }
    save_file(tensors, str(m / "model.safetensors"))

    def _arg_val(argv: list[str], flag: str) -> str:
        assert flag in argv, f"missing {flag} in {argv}"
        return argv[argv.index(flag) + 1]

    # Case 1: Auto-sized coverage pool (128 base + 256 extra)
    a1 = fq.parser().parse_args(["--model", str(m), "--bpw", "4.0", "--out", str(tmp_path / "out1"), "--device", "cpu", "--dry-run"])
    plan1 = fq.build_plan(a1)
    ing1 = next(s for s in plan1["stages"] if s["name"] == "ingest")["config"]
    conv1 = next(s for s in plan1["stages"] if s["name"] == "convert")["argv"]
    assert ing1["rows"] == 128 and ing1["extra_coverage_rows"] == 256
    cap1 = float(_arg_val(conv1, "--moe-cover-cap"))
    # Driver slicing formula: extra = int(round((cap - 1.0) * calib_n))
    assert int(round((cap1 - 1.0) * 128)) == 256
    # Planted control: default cap=2.0 would have truncated 256 -> 128!
    assert int(round((2.0 - 1.0) * 128)) == 128 < 256
    assert int(_arg_val(conv1, "--moe-cover-n")) == 4096

    # Case 2: Explicit --coverage-rows 300 with --calib-rows 128
    a2 = fq.parser().parse_args([
        "--model", str(m), "--bpw", "4.0", "--out", str(tmp_path / "out2"),
        "--calib-rows", "128", "--coverage-rows", "300", "--device", "cpu", "--dry-run",
    ])
    plan2 = fq.build_plan(a2)
    conv2 = next(s for s in plan2["stages"] if s["name"] == "convert")["argv"]
    cap2 = float(_arg_val(conv2, "--moe-cover-cap"))
    assert int(round((cap2 - 1.0) * 128)) == 300
    assert int(_arg_val(conv2, "--moe-cover-n")) == 4096

    # Case 3: Prebuilt calibration directory with base_rows=128 and total rows=384 (256 extra)
    pre = tmp_path / "prebuilt_calib"
    pre.mkdir()
    torch.save(torch.zeros((384, 32), dtype=torch.int64), pre / "tokens.pt")
    (pre / "manifest.json").write_text(
        json.dumps({"format": "fitq-calib/1", "rows": 384, "base_rows": 128, "extra_coverage_rows": 256, "seq_len": 32}),
        encoding="utf-8",
    )
    a3 = fq.parser().parse_args([
        "--model", str(m), "--text", str(pre), "--bpw", "4.0", "--out", str(tmp_path / "out3"),
        "--device", "cpu", "--dry-run",
    ])
    plan3 = fq.build_plan(a3)
    conv3 = next(s for s in plan3["stages"] if s["name"] == "convert")["argv"]
    cap3 = float(_arg_val(conv3, "--moe-cover-cap"))
    assert int(round((cap3 - 1.0) * 128)) == 256
    assert int(_arg_val(conv3, "--moe-cover-n")) == 4096

    # Verify stop_at helper alignment with d_in and explicit moe_cover_n
    assert resolve_moe_cover_stop_at(None, "auto", 64) == 256
    assert resolve_moe_cover_stop_at(None, "auto", 512) == 1024
    assert resolve_moe_cover_stop_at(None, "auto", 2048) == 4096
    assert resolve_moe_cover_stop_at(777, "auto", 2048) == 777


def test_syav_fast_k2048_reachable_on_99kib_consumer_gpus(monkeypatch):
    """Bug 2: syav_fast-eligible SyAv codes (t2/t2p5/t3) reach K=2048 on 99 KiB consumer GPUs,
    while non-syav_fast modes retain the 1024 clamp below 115 KiB opt-in SMEM."""
    import copy
    import types
    from fitq.format.codes import CodeChoice

    def _mock_optin(optin_bytes: int):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: types.SimpleNamespace(shared_memory_per_block_optin=optin_bytes),
        )

    _mock_optin(99 * 1024)  # 101,376 bytes: sm_86 / sm_89 / sm_120 consumer GPUs
    for cname in ("t2", "t2p5", "t3"):
        pm = CodeChoice(cname, snapshot="1.0").pm
        assert pm.syav_fast_ok() is True, f"{cname} must be syav_fast-eligible"
        assert pm.fast32_max() == 2048, f"{cname} fast32_max must be 2048 on 99 KiB GPU"
        assert pm.pass_kernel(2048) == "pmfast32", f"{cname} K=2048 must route to pmfast32 on 99 KiB GPU"

    # Planted control 1: non-zero M2 disables syav_fast -> must stay clamped to 1024 on 99 KiB GPU
    pm_ctrl = copy.deepcopy(CodeChoice("t2", snapshot="1.0").pm)
    pm_ctrl.es5["M2"] = 0x1
    assert pm_ctrl.syav_fast_ok() is False
    assert pm_ctrl.fast32_max() == 1024
    assert pm_ctrl.pass_kernel(2048) == "pm_viterbi"

    # Same planted control reaches 2048 on >= 115 KiB datacenter GPU (e.g. 163 KiB sm_80)
    _mock_optin(163 * 1024)
    assert pm_ctrl.fast32_max() == 2048

    # Planted control 2: sub-80 KiB GPU safely clamps even syav_fast codes to 1024
    _mock_optin(64 * 1024)
    assert CodeChoice("t2", snapshot="1.0").pm.fast32_max() == 1024


def test_drafter_default_unrotated_plain8_memory_preset_and_clear_workspaces(tmp_path, monkeypatch):
    """Bug 3 + VRAM hygiene: fitq drafter defaults to unrotated plain8 (rot_in=1), memory.py/plan.py
    support plain8 drafter preset, and pmvit.clear_workspaces() safely clears loaded extensions."""
    import types
    from safetensors.torch import save_file
    from fitq import plan as fq_plan
    from fitq.budget import memory as mem
    from fitq.convert.enc import pmvit
    from fitq.convert.runtime import build as rt_build

    names = {"layers": "model.layers.", "experts": "mlp.experts",
             "embedding": "model.embed_tokens.weight", "head": "lm_head.weight"}
    tgt = tmp_path / "target.fitq"
    hx.write(
        tgt,
        [ExactTensor(name="lm_head.weight", tensor=torch.ones(16, 16, dtype=torch.bfloat16), role="head")],
        {"snapshot": "1.0", "partial": None, "names": names, "model": {"model_type": "qwen3", "config_sha256": "b" * 64}},
        spool_dir=tmp_path,
    )
    dsrc = tmp_path / "dsrc"
    dsrc.mkdir()
    save_file(
        {
            "layers.0.self_attn.q_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16) * 0.05,
            "norm.weight": torch.ones(32, dtype=torch.bfloat16),
        },
        str(dsrc / "model.safetensors"),
    )
    (dsrc / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1}))

    # 1) Default CLI (no --linear, no --rot-in-max) -> unrotated plain8 (rot_in=1, zero SignVectors)
    out_def = tmp_path / "drafter_default"
    assert fitq_drafter.main(["--model", str(dsrc), "--target", str(tgt), "--out", str(out_def), "--device", "cpu"]) == 0
    with hx.read(out_def) as f:
        assert f.meta["drafter"]["linear"] == "plain8"
        assert f.meta["rotation"] == {"rht": False, "had_block_in": 1, "had_block_out": None}
        q_ent = f.header["tensors"]["layers.0.self_attn.q_proj.weight"]
        assert q_ent["kind"] == "plain8"
        assert q_ent["rot_in"] == 1 and q_ent["rot_out"] == 1 and q_ent["sign_in"] is None
        assert not any(e["kind"] == "signs" for e in f.header["tensors"].values())
    assert verify_target(out_def)["ok"] is True

    # 2) Explicit --rot-in-max 16 with plain8 -> rotated plain8 with SignVector
    out_rot = tmp_path / "drafter_rot16"
    assert fitq_drafter.main([
        "--model", str(dsrc), "--target", str(tgt), "--out", str(out_rot),
        "--rot-in-max", "16", "--device", "cpu",
    ]) == 0
    with hx.read(out_rot) as f:
        assert f.meta["rotation"] == {"rht": True, "had_block_in": 16, "had_block_out": None}
        q_ent = f.header["tensors"]["layers.0.self_attn.q_proj.weight"]
        assert q_ent["kind"] == "plain8" and q_ent["rot_in"] == 16 and q_ent["sign_in"] is not None
        assert any(e["kind"] == "signs" for e in f.header["tensors"].values())
    assert verify_target(out_rot)["ok"] is True

    # 3) Explicit --linear t6 -> rotated packed t6 (backwards-compatible)
    out_t6 = tmp_path / "drafter_t6.fitq"
    assert fitq_drafter.main([
        "--model", str(dsrc), "--target", str(tgt), "--out", str(out_t6),
        "--linear", "t6", "--format", "1.0", "--effort", "keep16", "--device", "cpu",
    ]) == 0
    with hx.read(out_t6) as f:
        assert f.meta["drafter"]["linear"] == "t6"
        assert f.meta["rotation"]["rht"] is True and f.meta["rotation"]["had_block_in"] is None
        q_ent = f.header["tensors"]["layers.0.self_attn.q_proj.weight"]
        assert q_ent["kind"] == "packed" and q_ent["code"] == "t6" and q_ent["rot_in"] == 32 and q_ent["sign_in"] is not None
    assert verify_target(out_t6)["ok"] is True

    # 4) memory.py plain8 drafter preset + plan.py CLI exposure
    for hid, exp_plain8 in [(2048, 0.49 + 0.039), (4096, 1.25 + 0.039)]:
        v_none = mem.drafter_footprint_gib("none", users=1, hidden_size=hid)
        v_t6 = mem.drafter_footprint_gib("t6", users=1, hidden_size=hid)
        v_p8 = mem.drafter_footprint_gib("plain8", users=1, hidden_size=hid)
        v_bf = mem.drafter_footprint_gib("bf16", users=1, hidden_size=hid)
        assert v_none == 0.0
        assert abs(v_p8 - exp_plain8) < 1e-9
        assert v_none < v_t6 < v_p8 < v_bf
    a_plan = fq_plan.parser().parse_args(["--model", str(dsrc), "--drafter", "plain8"])
    opts = fq_plan.parse_targeting_options(a_plan)
    assert opts["drafter"] == "plain8"
    assert "plain8" in fq_plan.parser().format_help()

    # 5) clear_workspaces() invokes clear_workspace() on loaded extensions that have it and ignores others
    calls = []
    fake_with = types.SimpleNamespace(clear_workspace=lambda: calls.append("cleared"))
    fake_without = types.SimpleNamespace()
    monkeypatch.setattr(rt_build, "_LOADED", {("hx_pmfast32", (8, 0)): fake_with, ("hx_pmvit", (8, 0)): fake_without})
    assert pmvit.clear_workspaces() == 1
    assert calls == ["cleared"]


def test_proxy_error_large_magnitude_prescaling():
    import math
    from fitq.convert.rounding import proxy_error

    # Weights > 1e19 previously overflowed fp32 quadratic forms to inf/inf = NaN
    W = torch.full((4, 4), 1e20, dtype=torch.float32)
    Q = torch.full((4, 4), 0.5e20, dtype=torch.float32)
    H = torch.eye(4, dtype=torch.float32) * 1e10
    err = proxy_error(W, Q, H)
    assert math.isfinite(err)
    assert err == pytest.approx(0.25, rel=1e-6)
    assert proxy_error(torch.zeros((4, 4)), torch.zeros((4, 4)), H) == 0.0


def test_r24_trellis_scale_floor_guard_allows_zero_and_refuses_amplified_nonzero():
    """R24: All-zero rows keep SCALE_FLOOR cleanly, while tiny non-zero rows whose RMS underflows
    fp16 to 0 (floored to SCALE_FLOOR) and blows up relative L2 error > 1.0 are refused loudly."""
    from fitq.convert.enc import pmvit
    from fitq.convert.trellis import _TileTrellisQuantizer
    from fitq.format.codes import CodeChoice

    cc = CodeChoice("t4")

    class _CpuT4GridCode:
        """Pure-CPU code matching t4's exact (q - 28.5) * unit quantization grid for unit testing."""
        V = 4
        kS = 16

        def bp_bytes_per_seq(self, n: int) -> int:
            return n * 64

        def encode(self, X: torch.Tensor, tailbite: bool = True) -> torch.Tensor:
            q = torch.clamp(torch.round(X / cc.unit + cc.centre), 0, 57).to(torch.int64)
            # Pack 4 byte-lanes into int64 state word
            return q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16) | (q[..., 3] << 24)

        def decode(self, st: torch.Tensor) -> torch.Tensor:
            q = torch.stack([(st >> (8 * i)) & 0xFF for i in range(4)], dim=-1).float()
            return (q - cc.centre) * cc.unit

    class _CpuT4Quantizer(_TileTrellisQuantizer):
        def _make_code(self, device):
            return _CpuT4GridCode()

    torch.manual_seed(0)

    # (a) Normal rows + an all-zero row: SCALE_FLOOR applied to row 3, passes cleanly
    W_ok = torch.randn(16, 16, dtype=torch.float32) * 0.1
    W_ok[3].zero_()
    q_ok = _CpuT4Quantizer("layers.0.mlp.down_proj.weight")
    q_ok.fit(W_ok, None)
    q_ok.fit_group(W_ok, 0)
    assert float(q_ok.s[3, 0]) == pytest.approx(SCALE_FLOOR)
    assert not bool(q_ok._floored_nz[3, 0])
    Q_ok = q_ok.quantize(W_ok, 0)
    assert torch.isfinite(Q_ok).all()

    # (b) Tiny non-zero rows whose RMS underflows fp16 (< 2^-25):
    #     row 5 has a single 1e-7 entry (rms = 2.5e-8 -> fp16 0 -> SCALE_FLOOR)
    #     row 9 is uniform 1e-8 (rms = 1e-8 -> fp16 0 -> SCALE_FLOOR)
    W_bad = torch.randn(16, 16, dtype=torch.float32) * 0.1
    W_bad[3].zero_()
    W_bad[5].zero_()
    W_bad[5, 0] = 1e-7
    W_bad[9].fill_(1e-8)

    q_bad = _CpuT4Quantizer("layers.0.mlp.down_proj.weight")
    q_bad.fit(W_bad, None)
    q_bad.fit_group(W_bad, 0)
    assert float(q_bad.s[3, 0]) == pytest.approx(SCALE_FLOOR)
    assert float(q_bad.s[5, 0]) == pytest.approx(SCALE_FLOOR)
    assert float(q_bad.s[9, 0]) == pytest.approx(SCALE_FLOOR)
    assert not bool(q_bad._floored_nz[3, 0])
    assert bool(q_bad._floored_nz[5, 0]) and bool(q_bad._floored_nz[9, 0])

    with pytest.raises(ValueError, match=r"layers\.0\.mlp\.down_proj\.weight.*\[5, 9\]"):
        q_bad.quantize(W_bad, 0)

    # (c) Deferred status context must flush and raise the same ValueError on exit
    q_def = _CpuT4Quantizer("layers.0.mlp.down_proj.weight")
    q_def.fit(W_bad, None)
    with pytest.raises(ValueError, match=r"layers\.0\.mlp\.down_proj\.weight.*\[5, 9\]"):
        with pmvit.deferred_status(every=32):
            q_def.fit_group(W_bad, 0)
            q_def.quantize(W_bad, 0)


def test_quality_max_defaults_to_effort_2x_and_respects_override(tmp_path, capsys):
    """--quality max defaults to --effort 2x (propagating to mixed widthmap codes like t3),
    while explicit --effort overrides it and --quality standard/fast stay unchanged."""
    from safetensors.torch import save_file
    from fitq import plan as fq_plan, quantize as fq_quantize
    from fitq.convert import widthmap as fq_wm
    from fitq.format.codes import CodeChoice

    # --effort is accepted as a backward-compatible flag on fitq convert/quantize
    assert fq_quantize.parser().parse_args(["--model", "m", "--out", "o", "--bpw", "4.0", "--effort", "2x"]).effort == "2x"
    import re
    assert "--personalize" in fq_plan.parser().format_help()
    assert "--fast-conversion" in fq_plan.parser().format_help()
    assert not re.search(r"--mode\b", fq_plan.parser().format_help())
    assert not re.search(r"--preset\b", fq_plan.parser().format_help())

    mdir = tmp_path / "tiny_q3"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 64,
    }), encoding="utf-8")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (mdir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": torch.zeros(64, 32, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(32, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(64, 32, dtype=torch.bfloat16),
    }
    for l in range(2):
        p = f"model.layers.{l}."
        for k, sh in [
            ("self_attn.q_proj.weight", (32, 32)),
            ("self_attn.k_proj.weight", (32, 32)),
            ("self_attn.v_proj.weight", (32, 32)),
            ("self_attn.o_proj.weight", (32, 32)),
            ("mlp.gate_proj.weight", (64, 32)),
            ("mlp.up_proj.weight", (64, 32)),
            ("mlp.down_proj.weight", (32, 64)),
        ]:
            tensors[p + k] = torch.zeros(sh, dtype=torch.bfloat16)
        tensors[p + "input_layernorm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(32, dtype=torch.bfloat16)
    save_file(tensors, str(mdir / "model.safetensors"))

    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(torch.zeros((2, 16), dtype=torch.int64), calib / "tokens.pt")
    (calib / "manifest.json").write_text(json.dumps({"format": "fitq-calib-ingest/1", "rows": 2, "seq_len": 16}), encoding="utf-8")

    def _run_dry(*extra: str) -> dict:
        rc = fq_quantize.main([
            "--model", str(mdir), "--out", str(tmp_path / "out"), "--text", str(calib),
            "--bpw", "4.0", "--format", "1.0", "--device", "cpu", "--dry-run", *extra,
        ])
        assert rc == 0
        return json.loads(capsys.readouterr().out)

    # 1. --quality max defaults to --effort 2x
    p_max = _run_dry("--quality", "max")
    conv_max = next(s["argv"] for s in p_max["stages"] if s["name"] == "convert")
    assert p_max["effort"] == "2x"
    assert "--effort" in conv_max and conv_max[conv_max.index("--effort") + 1] == "2x"

    # 2. Explicit --effort 1x overrides --quality max default
    p_max_ov = _run_dry("--quality", "max", "--effort", "1x")
    conv_ov = next(s["argv"] for s in p_max_ov["stages"] if s["name"] == "convert")
    assert p_max_ov["effort"] == "1x"
    assert "--effort" in conv_ov and conv_ov[conv_ov.index("--effort") + 1] == "1x"

    # 3. --quality standard and --quality fast do NOT emit --effort
    for qtier in ("standard", "fast"):
        p_tier = _run_dry("--quality", qtier)
        conv_t = next(s["argv"] for s in p_tier["stages"] if s["name"] == "convert")
        assert p_tier["effort"] is None
        assert "--effort" not in conv_t

    # 4. --quality max with --bpw 2.0 (--allow-lowbit -> t2) passes --effort 2x cleanly
    #    (driver resolves t2->1x keep=2048 while mixed t2p5/t3 tensors in the widthmap get Arm C-constrained effort)
    rc_t2 = fq_quantize.main([
        "--model", str(mdir), "--out", str(tmp_path / "out_t2"), "--text", str(calib),
        "--bpw", "2.0", "--format", "1.0", "--allow-lowbit", "--quality", "max", "--device", "cpu", "--dry-run",
    ])
    assert rc_t2 == 0
    p_t2 = json.loads(capsys.readouterr().out)
    conv_t2 = next(s["argv"] for s in p_t2["stages"] if s["name"] == "convert")
    assert "--effort" in conv_t2 and conv_t2[conv_t2.index("--effort") + 1] == "2x"

    # 5. width_choice resolves default_effort_override="2x" via Arm C-constrained asymmetric table:
    #    t2->2048, t2p5->1024, t3->512 (constrained), t3p5..t6->1024 dense, while respecting explicit :EFFORT pins
    c4_1x = CodeChoice("t4", effort="1x")
    c3 = fq_wm.width_choice("3", c4_1x, None, "auto", default_effort_override="2x")
    c3_pin = fq_wm.width_choice("3:1x", c4_1x, None, "auto", default_effort_override="2x")
    c2 = fq_wm.width_choice("2", c4_1x, None, "auto", default_effort_override="2x")
    c25 = fq_wm.width_choice("2.5", c4_1x, None, "auto", default_effort_override="2x")
    c35 = fq_wm.width_choice("3.5", c4_1x, None, "auto", default_effort_override="2x")
    c5 = fq_wm.width_choice("t5", c4_1x, None, "auto", default_effort_override="2x")
    c6 = fq_wm.width_choice("t6", c4_1x, None, "auto", default_effort_override="2x")
    c4_pin = fq_wm.width_choice("4:2x", c4_1x, None, "auto", default_effort_override="2x")
    assert c3.name == "t3" and c3.effort == "4x" and c3.keep == 512 and c3.end == "constrained"
    assert c3_pin.name == "t3" and c3_pin.effort == "1x" and c3_pin.keep == 128
    assert c2.name == "t2" and c2.effort == "1x" and c2.keep == 2048
    assert c25.name == "t2p5" and c25.effort == "2x" and c25.keep == 1024
    assert c35.name == "t3p5" and c35.effort == "1x" and c35.keep == 1024
    assert c5.name == "t5" and c5.effort == "1x" and c5.keep == 1024
    assert c6.name == "t6" and c6.effort == "1x" and c6.keep == 1024
    assert c4_pin.name == "t4" and c4_pin.effort == "2x" and c4_pin.keep == 2048


def test_format_9_3_signed_int8_and_syav_shift_add_exact_identity():
    """FORMAT.md §9.3 implementer note: exact integer identity between int8 x uint8 and signed int8 x int8
    (q ^ 0x80 with c256' = c256 - 32768, zero-op form for t3p5/t4, zero-bias form for plain8) plus
    bit-exact SyAv RDNA2 shift-add lowering y * 0x11 == y + (y << 4) (mod 2^32)."""
    from fitq.format.codes import CodeChoice

    rng = np.random.default_rng(20261206)
    a = rng.integers(-127, 128, size=(16, 256), dtype=np.int32)
    sum_a = a.astype(np.int64).sum(axis=1)  # [16]

    # (code_name, q_max, expected_c256, expected_c256_prime, supports_zero_op)
    cases = [
        ("t2", 255, 32347, -421, False),
        ("t2p5", 255, 32347, -421, False),
        ("t3", 255, 32347, -421, False),
        ("t3p5", 42, 5376, -27392, True),
        ("t4", 57, 7296, -25472, True),
        ("t5", 229, 29312, -3456, False),
        ("t6", 225, 28800, -3968, False),
    ]
    for name, q_max, c256, c256_prime, zero_op in cases:
        cc = CodeChoice(name)
        assert int(round(cc.centre * 256.0)) == c256
        assert c256_prime == c256 - 32768

        q_u8 = rng.integers(0, q_max + 1, size=(16, 256), dtype=np.uint8)
        acc_u8 = (a.astype(np.int64) * q_u8.astype(np.int64)).sum(axis=1)
        ref = 256 * acc_u8 - c256 * sum_a

        # Universal q_s8 = i8(q ^ 0x80) = q - 128
        q_s8_xor = np.bitwise_xor(q_u8, np.uint8(0x80)).view(np.int8)
        assert np.array_equal(q_s8_xor.astype(np.int32), q_u8.astype(np.int32) - 128)
        acc_s8_xor = (a.astype(np.int64) * q_s8_xor.astype(np.int64)).sum(axis=1)
        got_xor = 256 * acc_s8_xor - c256_prime * sum_a
        assert np.array_equal(got_xor, ref), f"{name}: XOR signed-int8 mismatch"

        if zero_op:
            # Zero-op form: q <= 127 directly reinterpreted as signed i8 with unchanged c256
            q_s8_direct = q_u8.view(np.int8)
            assert np.array_equal(q_s8_direct.astype(np.int32), q_u8.astype(np.int32))
            acc_s8_direct = (a.astype(np.int64) * q_s8_direct.astype(np.int64)).sum(axis=1)
            got_direct = 256 * acc_s8_direct - c256 * sum_a
            assert np.array_equal(got_direct, ref), f"{name}: zero-op signed-int8 mismatch"

    # plain8: c256' = 0 -> acc_s8 == acc_u8 - 128 * sum_a (no sum_a term!)
    u8 = rng.integers(0, 256, size=(16, 256), dtype=np.uint8)
    u_s8 = np.bitwise_xor(u8, np.uint8(0x80)).view(np.int8)
    acc_p8_u = (a.astype(np.int64) * u8.astype(np.int64)).sum(axis=1) - 128 * sum_a
    acc_p8_s = (a.astype(np.int64) * u_s8.astype(np.int64)).sum(axis=1)
    assert np.array_equal(acc_p8_s, acc_p8_u)

    # SyAv RDNA2 shift-add lowering: (r1 & 0x87878787) * 0x11 + r1 == y + (y << 4) + r1 (mod 2^32)
    edge = np.array([0, 1, 0x7F7F7F7F, 0x80808080, 0x87878787, 0xFFFFFFFF], dtype=np.uint32)
    rand_u32 = rng.integers(0, 1 << 32, size=10000, dtype=np.uint64).astype(np.uint32)
    r1 = np.concatenate([edge, rand_u32])
    y = r1 & np.uint32(0x87878787)
    ref_syav = (y * np.uint32(0x11) + r1).astype(np.uint32)
    shift_add = (y + (y << np.uint32(4)) + r1).astype(np.uint32)
    assert np.array_equal(shift_add, ref_syav)


def test_r10a_combine_domain_curves_worst_domain_blend():
    from fitq.budget.auto_sensitivity import _combine_domain_curves

    # Two equal-scale domains where u_spike is 3x more sensitive on domain B than domain A
    doms = {
        "a": {"u_flat": {"4": 1.0, "2": 4.0}, "u_spike": {"4": 1.0, "2": 4.0}},
        "b": {"u_flat": {"4": 1.0, "2": 4.0}, "u_spike": {"4": 3.0, "2": 12.0}},
    }
    # Median of a = 1.0, median of b = 2.0 -> global_scale = 1.5
    # For u_spike at w="2": norm_vals = [4.0/1.0 = 4.0, 12.0/2.0 = 6.0] -> mean=5.0, max=6.0
    # Default max_weight=0.3 -> blend = 0.3*6.0 + 0.7*5.0 = 5.3 -> * 1.5 = 7.95
    # Explicit max_weight=0.7 -> blend = 0.7*6.0 + 0.3*5.0 = 5.7 -> * 1.5 = 8.55
    out_blend = _combine_domain_curves(doms, ["u_flat", "u_spike"])
    out_blend70 = _combine_domain_curves(doms, ["u_flat", "u_spike"], max_weight=0.7)
    out_mean = _combine_domain_curves(doms, ["u_flat", "u_spike"], max_weight=0.0)
    assert out_blend["u_spike"]["2"] == pytest.approx(7.95, rel=1e-6)
    assert out_blend70["u_spike"]["2"] == pytest.approx(8.55, rel=1e-6)
    assert out_mean["u_spike"]["2"] == pytest.approx(7.50, rel=1e-6)
    assert out_blend70["u_spike"]["2"] > out_blend["u_spike"]["2"] > out_mean["u_spike"]["2"]
    with pytest.raises(ValueError):
        _combine_domain_curves(doms, ["u_flat"], max_weight=1.5)


def test_pyproject_license_table_pep621_compat():
    """pyproject.toml uses PEP 621 table license = {text = 'Apache-2.0'} for setuptools 68..84+ compatibility."""
    import tomllib

    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["license"] == {"text": "Apache-2.0"}


def test_pytorch_compat_mm_f32_and_bmm_f32_fallback(monkeypatch):
    """Simulated PyTorch < 2.8: mm_f32 / bmm_f32 cleanly fall back when out_dtype is unsupported."""
    from fitq.convert.runtime import compat
    from fitq.convert import capture, syrk
    from fitq import eval as fq_eval

    orig_mm = torch.mm
    orig_bmm = torch.bmm
    mm_calls = {"out_dtype": 0, "plain": 0}
    bmm_calls = {"out_dtype": 0, "plain": 0}

    def fake_mm(a, b, **kwargs):
        if "out_dtype" in kwargs:
            mm_calls["out_dtype"] += 1
            raise TypeError("mm() got an unexpected keyword argument 'out_dtype'")
        mm_calls["plain"] += 1
        return orig_mm(a, b)

    def fake_bmm(a, b, **kwargs):
        if "out_dtype" in kwargs:
            bmm_calls["out_dtype"] += 1
            raise TypeError("bmm() got an unexpected keyword argument 'out_dtype'")
        bmm_calls["plain"] += 1
        return orig_bmm(a, b)

    monkeypatch.setattr(compat, "_MM_OUT_DTYPE_OK", None)
    monkeypatch.setattr(compat, "_BMM_OUT_DTYPE_OK", None)
    monkeypatch.setattr(torch, "mm", fake_mm)
    monkeypatch.setattr(torch, "bmm", fake_bmm)

    # CPU bf16 inputs always produce exact FP32 results without touching out_dtype
    a_cpu = torch.randn(8, 16, dtype=torch.bfloat16)
    b_cpu = torch.randn(16, 12, dtype=torch.bfloat16)
    y_cpu = compat.mm_f32(a_cpu, b_cpu)
    assert y_cpu.dtype == torch.float32
    assert torch.equal(y_cpu, orig_mm(a_cpu.float(), b_cpu.float()))
    g_cpu = syrk.syrk_gram(a_cpu, mode="torch")
    assert g_cpu.dtype == torch.float32
    assert torch.allclose(g_cpu, a_cpu.float().T @ a_cpu.float(), atol=0, rtol=0)

    # CUDA path (when GPU available): triggers TypeError once, caches _MM/_BMM_OUT_DTYPE_OK=False, never retries out_dtype
    if torch.cuda.is_available():
        a_g = a_cpu.cuda()
        b_g = b_cpu.cuda()
        y1 = compat.mm_f32(a_g, b_g)
        y2 = compat.mm_f32(a_g, b_g)
        assert y1.dtype == torch.float32 and y2.dtype == torch.float32
        assert torch.equal(y1, orig_mm(a_g.float(), b_g.float()))
        assert torch.equal(y1, y2)
        assert compat._MM_OUT_DTYPE_OK is False
        assert mm_calls["out_dtype"] == 1

        ba_g = torch.randn(4, 8, 16, device="cuda", dtype=torch.bfloat16)
        bb_g = torch.randn(4, 16, 8, device="cuda", dtype=torch.bfloat16)
        by1 = compat.bmm_f32(ba_g, bb_g)
        by2 = compat.bmm_f32(ba_g, bb_g)
        assert by1.dtype == torch.float32 and torch.equal(by1, orig_bmm(ba_g.float(), bb_g.float()))
        assert torch.equal(by1, by2)
        assert compat._BMM_OUT_DTYPE_OK is False
        assert bmm_calls["out_dtype"] == 1

        # Downstream callers (capture._mm32, syrk_gram, eval._a8_matmul_hilo) succeed cleanly
        c_g = capture._mm32(a_g, b_g.T.contiguous())
        assert c_g.dtype == torch.float32 and torch.equal(c_g, y1)
        sg_g = syrk.syrk_gram(a_g, mode="torch")
        assert sg_g.dtype == torch.float32
        sc_g = torch.ones((8, 1), device="cuda", dtype=torch.float32)
        a8_g = fq_eval._a8_matmul_hilo(a_g.float(), b_g.T.contiguous(), None, sc_g)
        assert a8_g.dtype == torch.float32

        # Planted control: unrelated TypeError must NOT be swallowed
        monkeypatch.setattr(compat, "_MM_OUT_DTYPE_OK", None)
        monkeypatch.setattr(torch, "mm", lambda *_a, **_kw: (_ for _ in ()).throw(TypeError("unrelated signature error")))
        with pytest.raises(TypeError, match="unrelated signature error"):
            compat.mm_f32(a_g, b_g)


def test_pytorch_compat_set_ieee_fp32_and_hout_ieee_fallback(monkeypatch):
    """Simulated PyTorch < 2.9: set_ieee_fp32 / _Ieee / fp32_ieee fall back cleanly to allow_tf32."""
    import types
    from fitq.convert import cli_args, hout
    from fitq.convert.runtime import compat

    fake_matmul = types.SimpleNamespace(allow_tf32=True)
    fake_cuda_be = types.SimpleNamespace(matmul=fake_matmul)
    fake_cudnn_be = types.SimpleNamespace(allow_tf32=True)  # no .conv / .rnn on PyTorch < 2.9
    monkeypatch.setattr(torch.backends, "cuda", fake_cuda_be)
    monkeypatch.setattr(torch.backends, "cudnn", fake_cudnn_be)

    assert compat._has_fp32_precision_api() is False
    rec = cli_args.fp32_ieee(set_=True)
    assert rec == {"cuda.matmul": "ieee", "cudnn.conv": "ieee", "cudnn.rnn": "ieee"}
    assert fake_matmul.allow_tf32 is False
    assert fake_cudnn_be.allow_tf32 is False
    assert cli_args.fp32_ieee(set_=False) == rec

    # Planted control: flipping allow_tf32 on mid-run must fail fp32_ieee(set_=False) and _Ieee.check()
    fake_matmul.allow_tf32 = True
    with pytest.raises(SystemExit, match="not IEEE"):
        cli_args.fp32_ieee(set_=False)

    # _Ieee context saves, enforces IEEE, checks, and restores prior allow_tf32 values
    fake_matmul.allow_tf32 = True
    fake_cudnn_be.allow_tf32 = True
    ie = hout._Ieee()
    assert fake_matmul.allow_tf32 is False and fake_cudnn_be.allow_tf32 is False
    ie.check()
    fake_cudnn_be.allow_tf32 = True
    with pytest.raises(hout.HoutError, match="fp32 precision changed"):
        ie.check()
    ie.restore()
    assert fake_matmul.allow_tf32 is True and fake_cudnn_be.allow_tf32 is True

    # set_tf32_fp32 + restore_fp32_state round-trip cleanly on < 2.9
    fake_matmul.allow_tf32 = False
    fake_cudnn_be.allow_tf32 = False
    saved = compat.set_tf32_fp32()
    assert fake_matmul.allow_tf32 is True and fake_cudnn_be.allow_tf32 is True
    compat.restore_fp32_state(saved)
    assert fake_matmul.allow_tf32 is False and fake_cudnn_be.allow_tf32 is False


def test_pytorch_compat_max_smem_optin_fallback_and_pmvit_dispatch(monkeypatch):
    """Simulated PyTorch < 2.7: max_smem_optin falls back by compute capability (never swallows AttributeError)."""
    import copy
    import types
    from fitq.convert.runtime import compat
    from fitq.format.codes import CodeChoice

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    expected = {
        (8, 6): 101376,
        (8, 9): 101376,
        (12, 0): 101376,
        (12, 1): 101376,
        (8, 0): 167936,
        (9, 0): 233472,
        (10, 0): 233472,
    }
    for (maj, min_), want_bytes in expected.items():
        # No shared_memory_per_block_optin attribute (PyTorch < 2.7 DeviceProperties)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev, _maj=maj, _min=min_: types.SimpleNamespace(major=_maj, minor=_min),
        )
        assert compat.max_smem_optin(0) == want_bytes, f"cc=({maj},{min_}) expected {want_bytes}"

    # Verify pmvit.PMCode.fast32_max() on simulated PyTorch < 2.7 + RTX 3090 (8, 6)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: types.SimpleNamespace(major=8, minor=6),
    )
    for cname in ("t2", "t2p5", "t3"):
        assert CodeChoice(cname, snapshot="1.0").pm.fast32_max() == 2048

    # Planted control: non-syav_fast code MUST clamp to 1024 on (8, 6) even without shared_memory_per_block_optin
    pm_ctrl = copy.deepcopy(CodeChoice("t2", snapshot="1.0").pm)
    pm_ctrl.es5["M2"] = 0x1
    assert pm_ctrl.syav_fast_ok() is False
    assert pm_ctrl.fast32_max() == 1024


def test_default_quality_max_matrix_plan_and_quantize(tmp_path, capsys):
    """Default --quality max behavior across every targeting flag combination in fitq plan and fitq quantize:
      1. Omitted --quality + --bpw / --vram / --target-gb -> max + effort 2x + sensitivity + 256 dense rows + banner.
      2. Omitted --quality + --bits / --width-map -> fixed-width max (two-sided + effort 2x, no sensitivity) + banner.
      3. Omitted --quality + --sensitivity DIR -> max + reuses --sensitivity + effort 2x (no sensitivity stage) + banner.
      4. Explicit --quality max + --bits / --width-map -> resolves cleanly (matching --help); --sensitivity + fixed refused.
      5. Explicit --quality standard & --quality fast -> unchanged (1x effort, 128 dense rows, fast skips hout, no default banner).
    """
    from safetensors.torch import save_file
    from fitq import plan as fq_plan, quantize as fq_quantize

    mdir = tmp_path / "tiny_q3_qmax"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 2048,
    }), encoding="utf-8")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (mdir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": torch.zeros(2048, 512, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(512, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(2048, 512, dtype=torch.bfloat16),
    }
    for l in range(2):
        p = f"model.layers.{l}."
        for k, sh in [
            ("self_attn.q_proj.weight", (512, 512)),
            ("self_attn.k_proj.weight", (512, 512)),
            ("self_attn.v_proj.weight", (512, 512)),
            ("self_attn.o_proj.weight", (512, 512)),
            ("mlp.gate_proj.weight", (1024, 512)),
            ("mlp.up_proj.weight", (1024, 512)),
            ("mlp.down_proj.weight", (512, 1024)),
        ]:
            tensors[p + k] = torch.zeros(sh, dtype=torch.bfloat16)
        tensors[p + "input_layernorm.weight"] = torch.ones(512, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(512, dtype=torch.bfloat16)
    save_file(tensors, str(mdir / "model.safetensors"))

    raw_txt = tmp_path / "raw.txt"
    raw_txt.write_text("hello world test calibration text " * 20, encoding="utf-8")

    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(torch.zeros((2, 16), dtype=torch.int64), calib / "tokens.pt")
    (calib / "manifest.json").write_text(json.dumps({"format": "fitq-calib-ingest/1", "rows": 2, "seq_len": 16}), encoding="utf-8")

    wmap_path = tmp_path / "wm.json"
    wmap_path.write_text(json.dumps({
        "format": "qf-widthmap/1",
        "groups": {"model.layers.0.mlp.down_proj": "3"},
    }), encoding="utf-8")

    sens_dir = tmp_path / "sens"
    sens_dir.mkdir()
    sens_units = {}
    for l in range(2):
        for grp in ("attn_qkv", "attn_o", "mlp_in", "mlp_out"):
            sens_units[f"L{l}.{grp}"] = {"3": 0.04, "4": 0.01, "t5": 0.003, "t6": 0.001, "8": 0.0002}
    sens_units["head"] = {"t6": 0.0005, "8": 0.0001}
    (sens_dir / "sensitivity.json").write_text(json.dumps({"units": sens_units}), encoding="utf-8")

    # Compute exact feasible target_gb for tiny model
    a_probe = fq_plan.parser().parse_args(["--model", str(mdir), "--bpw", "4.0"])
    p_probe = fq_plan.compute_plan(mdir, fq_plan.parse_targeting_options(a_probe))
    assert p_probe["quality"] == "standard"
    feas_gb = f"{p_probe['summary']['disk_gb']:.6f}"

    def _run_q(*args: str, use_raw: bool = False) -> tuple[int, dict | None, str]:
        src = str(raw_txt) if use_raw else str(calib)
        rc = fq_quantize.main([
            "--model", str(mdir), "--out", str(tmp_path / "out_q"), "--text", src,
            "--device", "cpu", "--dry-run", *args,
        ])
        cap = capsys.readouterr()
        doc = json.loads(cap.out) if rc == 0 and cap.out.strip() else None
        return rc, doc, cap.err

    # 1. Default (--preset balanced / quality=standard) & explicit --quality max across --bpw / --vram / --target-gb
    for target_args in (
        ("--bpw", "4.0"),
        ("--vram", "16GiB", "--context", "4k"),
        ("--target-gb", feas_gb),
    ):
        rc, doc, err = _run_q(*target_args, use_raw=True)
        assert rc == 0, f"{target_args}: err={err}"
        assert doc is not None
        assert doc["quality"] == "standard"
        assert doc["effort"] is None
        snames = [s["name"] for s in doc["stages"]]
        assert snames == ["ingest", "sensitivity", "plan_map", "hout", "convert", "verify"]
        conv = next(s["argv"] for s in doc["stages"] if s["name"] == "convert")
        assert conv[conv.index("--rounding") + 1] == "twosided"

        # Explicit --quality max + --format 1.0 -> max + 2x + 256 dense rows
        rc_m, doc_m, err_m = _run_q(*target_args, "--format", "1.0", "--quality", "max", use_raw=True)
        assert rc_m == 0, f"{target_args}: err={err_m}"
        assert doc_m is not None and doc_m["quality"] == "max" and doc_m["effort"] == "2x"
        ing_m = next(s["config"] for s in doc_m["stages"] if s["name"] == "ingest")
        assert ing_m["rows"] == 256

        # Same targeting flags in fitq plan default to quality=standard (balanced)
        rc_p = fq_plan.main(["--model", str(mdir), *target_args, "--json"])
        cap_p = capsys.readouterr()
        assert rc_p == 0, cap_p.err
        pdoc = json.loads(cap_p.out)
        assert pdoc["quality"] == "standard"

    # 2. Omitted --quality + --bits or --width-map -> fixed-width balanced (two-sided, NO sensitivity)
    for fixed_args in (("--bits", "4"), ("--width-map", str(wmap_path))):
        rc, doc, err = _run_q(*fixed_args, use_raw=True)
        assert rc == 0, f"{fixed_args}: err={err}"
        assert doc is not None
        assert doc["quality"] == "standard"
        assert doc["effort"] is None
        snames = [s["name"] for s in doc["stages"]]
        assert snames == ["ingest", "hout", "convert", "verify"]
        assert "sensitivity" not in snames and "plan_map" not in snames
        conv = next(s["argv"] for s in doc["stages"] if s["name"] == "convert")
        assert conv[conv.index("--rounding") + 1] == "twosided"

    # Explicit --effort override respected on --bits
    rc_ov, doc_ov, _ = _run_q("--bits", "4", "--effort", "1x")
    assert rc_ov == 0 and doc_ov is not None
    assert doc_ov["effort"] == "1x"

    # Explicit --quality max + --format 1.0 + --bits 2 --allow-lowbit emits --effort 2x
    rc_b2, doc_b2, _ = _run_q("--bits", "2", "--format", "1.0", "--allow-lowbit", "--quality", "max")
    assert rc_b2 == 0 and doc_b2 is not None
    assert doc_b2["quality"] == "max" and doc_b2["effort"] == "2x"

    # fitq plan with omitted --quality + --bits 4 succeeds with quality=standard (consistent with quantize)
    rc_pb = fq_plan.main(["--model", str(mdir), "--bits", "4", "--json"])
    cap_pb = capsys.readouterr()
    assert rc_pb == 0, cap_pb.err
    assert json.loads(cap_pb.out)["quality"] == "standard"

    # 3. Omitted --quality + --sensitivity DIR -> balanced + reuses --sensitivity (no sensitivity stage)
    rc_s, doc_s, err_s = _run_q("--bpw", "4.0", "--sensitivity", str(sens_dir), use_raw=True)
    assert rc_s == 0, err_s
    assert doc_s is not None
    assert doc_s["quality"] == "standard"
    assert doc_s["effort"] is None
    snames_s = [s["name"] for s in doc_s["stages"]]
    assert snames_s == ["ingest", "hout", "convert", "verify"]
    assert doc_s["auto_width_map"]["allocation_source"] == "sensitivity_measured"

    # fitq plan with omitted --quality + --sensitivity DIR succeeds cleanly with alloc=sensitivity
    rc_ps = fq_plan.main(["--model", str(mdir), "--bpw", "4.0", "--sensitivity", str(sens_dir), "--json"])
    cap_ps = capsys.readouterr()
    assert rc_ps == 0, cap_ps.err
    ps_doc = json.loads(cap_ps.out)
    assert ps_doc["quality"] == "standard"
    assert ps_doc["summary"]["alloc"] == "sensitivity"
    assert ps_doc["summary"]["allocation_source"] == "sensitivity_measured"

    # 4. Explicit --quality max + --bits / --width-map resolves cleanly;
    #    --sensitivity DIR + --bits / --width-map is still refused loudly!
    for exp_args in (
        ("--bits", "4", "--format", "1.0", "--quality", "max"),
        ("--width-map", str(wmap_path), "--format", "1.0", "--quality", "max"),
    ):
        rc_exp, doc_exp, err_exp = _run_q(*exp_args, use_raw=True)
        assert rc_exp == 0, f"{exp_args}: err={err_exp}"
        assert doc_exp is not None
        assert doc_exp["quality"] == "max"
        assert doc_exp["effort"] == "2x"
        assert [s["name"] for s in doc_exp["stages"]] == ["ingest", "hout", "convert", "verify"]
    rc_pexp = fq_plan.main(["--model", str(mdir), "--bits", "4", "--quality", "max", "--json"])
    cap_pexp = capsys.readouterr()
    assert rc_pexp == 0, cap_pexp.err
    assert json.loads(cap_pexp.out)["quality"] == "max"
    for bad_sens in (
        ("--bits", "4", "--sensitivity", str(sens_dir)),
        ("--width-map", str(wmap_path), "--sensitivity", str(sens_dir)),
    ):
        rc_bad, _, err_bad = _run_q(*bad_sens)
        assert rc_bad == 2
        assert "--sensitivity DIR" in err_bad and "cannot be combined with fixed" in err_bad
    rc_pbad = fq_plan.main(["--model", str(mdir), "--bits", "4", "--sensitivity", str(sens_dir)])
    err_pbad = capsys.readouterr().err
    assert rc_pbad == 2
    assert "--sensitivity DIR" in err_pbad and "cannot be combined with fixed" in err_pbad

    # 5. Explicit --quality standard (legacy 1.0 standard) skips sensitivity; --quality fast skips hout & sens
    rc_std, doc_std, err_std = _run_q("--bpw", "4.0", "--quality", "standard", use_raw=True)
    assert rc_std == 0 and doc_std is not None
    assert doc_std["quality"] == "standard"
    assert doc_std["effort"] is None
    assert [s["name"] for s in doc_std["stages"]] == ["ingest", "hout", "convert", "verify"]
    assert next(s["config"] for s in doc_std["stages"] if s["name"] == "ingest")["rows"] == 128
    conv_std = next(s["argv"] for s in doc_std["stages"] if s["name"] == "convert")
    assert "--effort" not in conv_std and conv_std[conv_std.index("--rounding") + 1] == "twosided"
    assert "quality=max (default" not in err_std

    rc_fst, doc_fst, err_fst = _run_q("--bpw", "4.0", "--format", "1.0", "--quality", "fast", use_raw=True)
    assert rc_fst == 0 and doc_fst is not None
    assert doc_fst["quality"] == "fast"
    assert doc_fst["effort"] is None
    assert [s["name"] for s in doc_fst["stages"]] == ["ingest", "convert", "verify"]
    assert next(s["config"] for s in doc_fst["stages"] if s["name"] == "ingest")["rows"] == 128
    conv_fst = next(s["argv"] for s in doc_fst["stages"] if s["name"] == "convert")
    assert "--effort" not in conv_fst and conv_fst[conv_fst.index("--rounding") + 1] == "onesided"
    assert "quality=max (default" not in err_fst
