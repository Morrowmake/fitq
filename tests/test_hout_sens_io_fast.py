# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive unit tests & planted-fault RED controls for Tier 1-2 bit-exact converter speedups:
  - T2.2: fitq/convert/hout.py _Rows backed by streamio.RowReader / RowWriter (no memmap/msync)
  - T1.4b: fitq/convert/hout.py single-forward VRAM-bounded seg_bwd (bit-exact torch.equal)
  - T1.3a: fitq/format/container.py PrepackedRecord / pack_packed_matrix_u32 / metadata-only WritePool.plan()
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert import hout
from fitq.format import container as hx
from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector
from fitq.format.tables import TableRowsTensor


# ------------------------------------------------------------------------------------------------- T2.2: hout._Rows
def test_t22_hout_rows_streamio_bit_exact_and_controls(tmp_path):
    """T2.2: _Rows uses streamio.RowReader/RowWriter (no memmap/msync), preserves bit-exact rows for
    bf16/fp16/fp32, and refuses invalid dtype / missing / truncated files."""
    src = inspect.getsource(hout._Rows)
    assert "RowReader" in src and "RowWriter" in src
    assert "np.memmap" not in src and "_mmap.flush" not in src

    rng = torch.Generator().manual_seed(42)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        N, S, D = 5, 24, 32
        data = torch.randn(N, S, D, generator=rng).to(dt)
        fp = tmp_path / f"rows_{str(dt).split('.')[-1]}.bin"

        w = hout._Rows(fp, (N, S, D), dt, create=True, dev="cpu")
        for i in range(N):
            w.put(i, data[i : i + 1])
        w.close()

        want_bytes = N * S * D * torch.empty((), dtype=dt).element_size()
        assert fp.stat().st_size == want_bytes

        r = hout._Rows(fp, (N, S, D), dt, create=False)
        got = list(r.rows("cpu"))
        r.close()
        assert len(got) == N
        for i in range(N):
            assert got[i].dtype == dt and tuple(got[i].shape) == (1, S, D)
            assert torch.equal(got[i], data[i : i + 1])

    # Early generator exit + abort() cleans up cleanly without hang
    fp_early = tmp_path / "rows_early.bin"
    w = hout._Rows(fp_early, (4, 8, 16), torch.float32, create=True, dev="cpu")
    for i in range(4):
        w.put(i, torch.ones(1, 8, 16, dtype=torch.float32) * float(i))
    w.close()
    r = hout._Rows(fp_early, (4, 8, 16), torch.float32, create=False)
    gen = r.rows("cpu")
    first = next(gen)
    assert torch.equal(first, torch.zeros(1, 8, 16))
    gen.close()
    r.abort()

    # Planted-fault RED controls
    with pytest.raises(hout.HoutError, match="not storable"):
        hout._Rows(tmp_path / "bad_dt.bin", (2, 4, 8), torch.float64, create=True)
    with pytest.raises(hout.HoutError, match="work file missing"):
        hout._Rows(tmp_path / "does_not_exist.bin", (2, 4, 8), torch.float32, create=False)
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(b"\x00" * 10)
    with pytest.raises(hout.HoutError, match="expected"):
        hout._Rows(trunc, (2, 4, 8), torch.float32, create=False)


# ------------------------------------------------------------------------------------------------- T1.4b: seg_bwd
def _make_tiny_qwen35(d: Path, *, moe: bool, nan: bool = False) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    tc = dict(
        hidden_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attn_output_gate=True,
        max_position_embeddings=256,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            partial_rotary_factor=0.25,
            mrope_section=[3, 3, 2],
            mrope_interleaved=True,
        ),
    )
    if moe:
        from transformers.models.qwen3_5_moe import Qwen3_5MoeConfig as C
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel as TM
        tc.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128, shared_expert_intermediate_size=128)
    else:
        from transformers.models.qwen3_5 import Qwen3_5Config as C
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel as TM
        tc.update(intermediate_size=128)
    cfg = C(text_config=tc, tie_word_embeddings=not moe)
    cfg.save_pretrained(d)
    torch.manual_seed(11 if moe else 7)
    model = TM(cfg.text_config)
    pfx = "model.language_model."
    sd = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            v = torch.randn(v.shape) * 0.05
        sd[pfx + k] = v.contiguous()
    if moe:
        sd["lm_head.weight"] = torch.randn(128, 128) * 0.05
    if nan:
        sd[pfx + "layers.2.mlp.down_proj.weight"][0, 0] = float("nan")
    from safetensors.torch import save_file
    save_file(sd, str(d / "model.safetensors"))
    (d / "tokenizer.json").write_text('{"test": "tokenizer"}')
    (d / "chat_template.jinja").write_text("{{ messages }}")
    return d


def _hout_files_bit_equal(out_a: Path, out_b: Path) -> None:
    ma = json.loads((out_a / "manifest.json").read_text())
    mb = json.loads((out_b / "manifest.json").read_text())
    assert sorted(ma["files"]) == sorted(mb["files"])
    assert ma["ce_sampled"] == mb["ce_sampled"]
    for fname in sorted(ma["files"]):
        da = torch.load(out_a / fname, map_location="cpu", weights_only=False)
        db = torch.load(out_b / fname, map_location="cpu", weights_only=False)
        assert sorted(da["dense"]) == sorted(db["dense"])
        for k in da["dense"]:
            assert torch.equal(da["dense"][k], db["dense"][k]), f"{fname} dense.{k} differs"
        if "experts" in da:
            for k in da["experts"]:
                va, vb = da["experts"][k], db["experts"][k]
                if torch.is_tensor(va):
                    assert torch.equal(va, vb), f"{fname} experts.{k} differs"
                else:
                    assert va == vb, f"{fname} experts.{k} differs"


def test_t14b_hout_single_forward_seg_bwd_bit_exact_and_controls(tmp_path, monkeypatch):
    """T1.4b: Single-forward seg_bwd eliminates redundant no_grad forwards, stays 100% bit-exact (torch.equal)
    across dense & MoE and across grad_win = 1 / 2 / 4, sizes grad_win deterministically under tight VRAM,
    and fails RED on planted NaN."""
    from fitq.convert.families import Qwen35Arch

    ids = torch.randint(0, 128, (3, 16), generator=torch.Generator().manual_seed(19))
    sha = hout.ids_sha256(ids)
    text = {"text_id": "t14b-" + sha[:8], "ids_sha256": sha, "rows": 3, "base_ids_sha256": sha}

    for name, moe in (("dense", False), ("moe", True)):
        mdir = _make_tiny_qwen35(tmp_path / f"m_{name}", moe=moe)
        out_ref = tmp_path / f"out_{name}_seg1"
        hout.build(Qwen35Arch(mdir, "cpu", torch.float32), ids, out_ref, seed=0, text=text, log=lambda *_: None,
                   experts="loop" if moe else "off", segment=1)

        # Count run_layer calls during segment=4 with single-forward (win=4) vs legacy-equivalent (win=1)
        counts: dict[int, int] = {}
        for win in (4, 2, 1):
            arch = Qwen35Arch(mdir, "cpu", torch.float32)
            n_calls = [0]
            orig_run = arch.run_layer

            def _counted(layer, l, x, r_ids, _orig=orig_run, _c=n_calls):
                _c[0] += 1
                return _orig(layer, l, x, r_ids)

            arch.run_layer = _counted
            with monkeypatch.context() as mp:
                mp.setattr(hout, "_seg_grad_window", lambda _a, m, _s, _d, _w=win: min(m, _w))
                out_s = tmp_path / f"out_{name}_seg4_w{win}"
                hout.build(arch, ids, out_s, seed=0, text=text, log=lambda *_: None,
                           experts="loop" if moe else "off", segment=4)
            counts[win] = n_calls[0]
            _hout_files_bit_equal(out_s, out_ref)

        # 3 rows x 4 layers fwd (=12) + 3 rows x 4 layers single-fwd bwd (=12) = 24 total calls for win=4!
        # Legacy win=1 runs 3 rows x (3 no_grad + 4 grad) = 21 bwd calls -> 33 total calls!
        assert counts[4] == 24, f"{name}: expected 24 run_layer calls for win=4, got {counts[4]}"
        assert counts[2] == 30, f"{name}: expected 30 run_layer calls for win=2, got {counts[2]}"
        assert counts[1] == 33, f"{name}: expected 33 run_layer calls for win=1, got {counts[1]}"

    # VRAM sizing helper test (plenty of VRAM -> full segment; tight VRAM -> shrunk window >= 1)
    fake_arch = types.SimpleNamespace(
        dtype=torch.bfloat16, W=4096, D=4096,
        tc=types.SimpleNamespace(intermediate_size=12288, moe_intermediate_size=0, num_experts_per_tok=1),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)
    # 60 GiB free, S=2048 -> plenty of headroom -> full window = 8
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (60 << 30, 64 << 30))
    assert hout._seg_grad_window(fake_arch, 8, 2048, "cuda:0") == 8
    # 5 GiB free, S=16384 -> tight VRAM -> deterministically shrinks to 1!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (5 << 30, 64 << 30))
    assert hout._seg_grad_window(fake_arch, 8, 16384, "cuda:0") == 1

    # Planted-fault RED control: NaN weight in layer 2 must raise HoutError in seg_bwd
    mdir_nan = _make_tiny_qwen35(tmp_path / "m_nan", moe=False, nan=True)
    with pytest.raises(hout.HoutError, match="non-finite"):
        hout.build(Qwen35Arch(mdir_nan, "cpu", torch.float32), ids, tmp_path / "out_nan", seed=0, text=text,
                   log=lambda *_: None, experts="off", segment=2)


# ------------------------------------------------------------------------------------------------- T1.3a: container.py
def _build_mixed_records(seed: int = 31):
    """Build a realistic mix of FITQ records (packed non-split, packed split, plain8, exact, signs, table)."""
    from fitq.format.codes import CodeChoice

    g = torch.Generator().manual_seed(seed)
    P = "model.language_model.layers."
    cc_cache: dict[str, CodeChoice] = {}

    def _cc(code: str) -> CodeChoice:
        if code not in cc_cache:
            cc_cache[code] = CodeChoice(code)
        return cc_cache[code]

    def _rand_states(cc: CodeChoice, N: int, K: int):
        ns = 256 // cc.V
        if cc.pm.is_split:
            sym_c = torch.randint(0, 1 << cc.pm.kS_c, (N // 16, K // 16, ns), generator=g)
            coarse = hx.states_from_symbols(sym_c, cc.pm.kS_c, cc.L)
            fine = torch.randint(0, 1 << cc.pm.f_bits, (N // 16, K // 16, ns, 4), generator=g, dtype=torch.int64)
            fp = fine[..., 0] | (fine[..., 1] << 4) | (fine[..., 2] << 8) | (fine[..., 3] << 12)
            return coarse | (fp << 32)
        sym = torch.randint(0, 1 << cc.kS, (N // 16, K // 16, ns), generator=g)
        return hx.states_from_symbols(sym, cc.kS, cc.L)

    def _rand_s_row_f32(n: int):
        return (0.01 + 0.02 * torch.rand(n, generator=g)).float()

    def _rand_s_row_f16(n: int):
        return (0.01 + 0.02 * torch.rand(n, generator=g)).half()

    def _rand_neg(n: int):
        return torch.randint(0, 2, (n,), generator=g).bool()

    def _packed(name, layer, code, N, K, sign_in=None, rot_in=1, rot_out=1, role="mlp"):
        cc = _cc(code)
        return PackedTensor(
            name=name, layer=layer, shape=(N, K), code=cc.describe(), states=_rand_states(cc, N, K),
            s_row=_rand_s_row_f32(N), sign_in=sign_in, rot_in=rot_in,
            out_neg=_rand_neg(N) if rot_out > 1 else None, rot_out=rot_out, role=role,
        )

    def _plain(name, layer, N, K, sign_in=None, rot_in=1, rot_out=1, role="head"):
        return Plain8Tensor(
            name=name, layer=layer, shape=(N, K), u8=torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8),
            s_row=_rand_s_row_f32(N), sign_in=sign_in, rot_in=rot_in,
            out_neg=_rand_neg(N) if rot_out > 1 else None, rot_out=rot_out, role=role,
        )

    def _rand_rows(code, R, d):
        cc = _cc(code)
        out = []
        for a in range(0, d, 256):
            n = min(256, d - a) // cc.V
            if cc.pm.is_split:
                sym_c = torch.randint(0, 1 << cc.pm.kS_c, (R, n), generator=g)
                coarse = hx.states_from_symbols(sym_c, cc.pm.kS_c, cc.L)
                fine = torch.randint(0, 1 << cc.pm.f_bits, (R, n, 4), generator=g, dtype=torch.int64)
                fp = fine[..., 0] | (fine[..., 1] << 4) | (fine[..., 2] << 8) | (fine[..., 3] << 12)
                out.append(coarse | (fp << 32))
            else:
                out.append(hx.states_from_symbols(torch.randint(0, 1 << cc.kS, (R, n), generator=g), cc.kS, cc.L))
        return torch.cat(out, 1)

    def _table(name, kind, R, d, code=None):
        s = _rand_s_row_f16(R)
        if kind == "int8row":
            return TableRowsTensor(name, kind, (R, d), s, torch.randint(1, 256, (R, d), generator=g, dtype=torch.uint8))
        return TableRowsTensor(name, kind, (R, d), s, _rand_rows(code, R, d), code=_cc(code).describe(), role="table")

    D, I = 64, 32
    recs = [
        SignVector("L0.in.self_attn.q_proj", _rand_neg(D), 64),
        SignVector("L0.in.mlp.gate_proj", _rand_neg(D), 32),
        SignVector("L0.in.mlp.down_proj", _rand_neg(I), 32),
        SignVector("L1.in.mlp.experts.gate_up", _rand_neg(D), 64),
        SignVector("L1.in.mlp.experts.0.down", _rand_neg(I), 16),
        SignVector("L1.in.mlp.experts.1.down", _rand_neg(I), 32),
        SignVector("HEAD.in.lm_head", _rand_neg(D), 64),
        _packed(P + "0.self_attn.q_proj.weight", 0, "fq3", 48, D, "L0.in.self_attn.q_proj", 64, 16, "attn"),
        _packed(P + "0.self_attn.k_proj.weight", 0, "fq3", 32, D, "L0.in.self_attn.q_proj", 64, 32, "attn"),
        _packed(P + "0.self_attn.v_proj.weight", 0, "fq4", 32, D, "L0.in.self_attn.q_proj", 64, 1, "attn"),
        _packed(P + "0.mlp.gate_proj.weight", 0, "fq4", I, D, "L0.in.mlp.gate_proj", 32, 32),
        _packed(P + "0.mlp.up_proj.weight", 0, "fq3", I, D, "L0.in.mlp.gate_proj", 32, 16),
        _packed(P + "0.mlp.down_proj.weight", 0, "fq4", D, I, "L0.in.mlp.down_proj", 32, 64),
        _packed(P + "0.linear_attn.in_proj_qkv.weight", 0, "fq3", 32, D, None, 1, 1, "deltanet"),
        _packed(P + "1.mlp.experts.0.gate_up", 1, "fq3", 2 * I, D, "L1.in.mlp.experts.gate_up", 64, 64, "expert"),
        _packed(P + "1.mlp.experts.1.gate_up", 1, "fq3", 2 * I, D, "L1.in.mlp.experts.gate_up", 64, 32, "expert"),
        _packed(P + "1.mlp.experts.0.down", 1, "fq3", D, I, "L1.in.mlp.experts.0.down", 16, 64, "expert"),
        _packed(P + "1.mlp.experts.1.down", 1, "fq3", D, I, "L1.in.mlp.experts.1.down", 32, 16, "expert"),
        _plain("lm_head.weight", -1, 80, D, "HEAD.in.lm_head", 64, 1),
        _plain(P + "1.self_attn.o_proj.weight", 1, 32, D, None, 1, 16, "attn"),
        _table("model.language_model.embed_tokens.weight", "int8row", 40, 24),
        _table(P + "1.ple.ngram.shard_0.weight", "int8row", 24, 48),
        _table(P + "1.ple.ngram.shard_1.weight", "packedrow", 8, 416, "fq4"),
        _table(P + "1.ple.ngram.shard_2.weight", "packedrow", 8, 160, "fq4"),
        _table(P + "1.ple.ngram.shard_3.weight", "packedrow", 4, 256, "fq4"),
        _table(P + "1.ple.ngram.shard_4.weight", "packedrow", 6, 512, "fq4"),
        SignVector("MTP.in.mlp.experts.gate_up", _rand_neg(D), 64),
        SignVector("MTP.in.mlp.experts.0.down", _rand_neg(I), 32),
        SignVector("MTP.in.mlp.experts.1.down", _rand_neg(I), 32),
        _packed("mtp.layers.0.mlp.experts.0.gate_up", -1, "fq3", 2 * I, D, "MTP.in.mlp.experts.gate_up", 64, 64, "expert"),
        _packed("mtp.layers.0.mlp.experts.1.gate_up", -1, "fq3", 2 * I, D, "MTP.in.mlp.experts.gate_up", 64, 64, "expert"),
        _packed("mtp.layers.0.mlp.experts.0.down", -1, "fq3", D, I, "MTP.in.mlp.experts.0.down", 32, 64, "expert"),
        _packed("mtp.layers.0.mlp.experts.1.down", -1, "fq3", D, I, "MTP.in.mlp.experts.1.down", 32, 64, "expert"),
        _plain("mtp.fc.weight", -1, 32, D, None, 1, 1, "mtp"),
        ExactTensor(P + "0.input_layernorm.weight", torch.randn(D, generator=g).bfloat16(), "norm"),
        ExactTensor(P + "1.mlp.gate.weight", torch.randn(2, D, generator=g).bfloat16(), "router"),
        ExactTensor(P + "0.linear_attn.A_log", torch.randn(3, generator=g), "exact"),
        ExactTensor("mtp.hash", torch.tensor([3, -5, 1 << 40]), "exact"),
        ExactTensor("flag", torch.tensor(True), "exact"),
    ]
    c3 = _cc("fq3")
    meta = dict(
        snapshot="2.0-dev", names=hx.NAMES_01.as_dict(), code="fq3", bits=3, keep=int(c3.keep), unit=float(c3.unit),
        centre=float(c3.centre), end_rule="constrained", kernel="auto", seeds={"rotation": 7}, rotation={"rht": True},
        recipe="test", text_id="none", converter_commit="test", model="synthetic", experts_per_token=1,
        num_experts=2, activation_route="a8", partial=None,
    )
    return recs, meta


def test_t13a_prepacked_writepool_byte_exact_zero_double_pack_and_controls(tmp_path, monkeypatch):
    """T1.3a: PrepackedRecord + pack_packed_matrix_u32 + metadata-only WritePool.plan() produces 100%
    byte-identical model.fitq & SHA-256 with ZERO payload reads in plan(), ZERO bit-packing in plan()/put(),
    and fails RED on every planted corruption."""
    recs, meta = _build_mixed_records(seed=41)

    # Split into file sources + main records like a real work directory
    def rname(r) -> str:
        return r.key if isinstance(r, SignVector) else r.name

    groups = {"L000": [], "L001": [], "MTP": []}
    tparts, main_recs = [], []
    for r in recs:
        n = rname(r)
        if isinstance(r, TableRowsTensor) and ".ngram." in n:
            tparts.append(r)
        elif n.startswith(("L0.", "model.language_model.layers.0.")) and not isinstance(r, ExactTensor):
            groups["L000"].append(r)
        elif n.startswith(("L1.", "model.language_model.layers.1.")) and not isinstance(r, ExactTensor):
            groups["L001"].append(r)
        elif n.startswith(("MTP.", "mtp.layers.", "mtp.fc")):
            groups["MTP"].append(r)
        else:
            main_recs.append(r)

    # 1) Reference unpacked DirectWriter + WritePool file
    unpacked_dir = tmp_path / "unpacked"
    unpacked_dir.mkdir()
    u_sources = []
    for k, rs in groups.items():
        p = unpacked_dir / f"{k}.pt"
        torch.save({"records": rs, "stats": {}}, p)
        u_sources.append(p)
    for idx, r in enumerate(tparts):
        p = unpacked_dir / f"table_{idx}.pt"
        torch.save(r, p)
        u_sources.append(p)

    def _ckpt_sha(d: Path) -> str:
        h = hashlib.sha256()
        for fn in ("fitq_manifest.json", "model.safetensors"):
            h.update((d / fn).read_bytes())
        return h.hexdigest()

    ref_path = tmp_path / "ref_ckpt"
    ref_path.mkdir()
    w_ref = hx.DirectWriter(ref_path)
    with hx.WritePool(w_ref, u_sources, procs=2, threads=1) as pool:
        pool.plan(lambda _names: main_recs)
        w_ref.begin(dict(meta))
        pool.put(lambda _names: main_recs)
    info_ref = w_ref.finish()
    ref_sha = _ckpt_sha(ref_path)

    # 2) Prepacked sources (with plan sidecars!) + pack_packed_matrix_u32 round-trip check
    pre_dir = tmp_path / "prepacked"
    pre_dir.mkdir()
    p_sources = []
    for k, rs in groups.items():
        # Convert one PackedTensor via pack_packed_matrix_u32 directly from uint32 words to prove zero-int64 API!
        conv_rs = []
        for r in rs:
            if isinstance(r, PackedTensor):
                name_e, _, parts_e = hx.encode_record(r)
                u32_words = np.frombuffer(parts_e["streams"].tobytes(), dtype="<u4")
                pr = hx.pack_packed_matrix_u32(
                    r.name, r.layer, r.shape, r.code, u32_words, r.s_row,
                    r.sign_in, r.rot_in, r.out_neg, r.rot_out, role=r.role, stats=r.stats,
                    tile_order=hx.TILE_ORDER_V2,
                )
                assert pr.name == name_e and pr.tensor_sha256 == pr.sha256
                conv_rs.append(pr)
            else:
                conv_rs.append(r)
        p = pre_dir / f"{k}.pt"
        hx.save_prepacked_source(p, conv_rs, stats={}, write_sidecar=True)
        assert hx.plan_sidecar_path(p).is_file()
        p_sources.append(p)
    for idx, r in enumerate(tparts):
        p = pre_dir / f"table_{idx}.pt"
        hx.save_prepacked_source(p, r, write_sidecar=True)
        assert hx.plan_sidecar_path(p).is_file()
        p_sources.append(p)

    pre_main = [hx.pack_record(r) for r in main_recs]

    # 3) WritePool with procs=1: PROVE zero torch.load in plan() AND zero bit-packing in plan() & put()!
    load_calls = [0]
    orig_load_source = hx.load_source

    def _track_load(path):
        load_calls[0] += 1
        return orig_load_source(path)

    def _forbid_pack(*a, **k):
        raise AssertionError("CPU bit-packing MUST NOT run on PrepackedRecord!")

    from fitq.format import header as hx_header, writer as hx_writer
    p1_path = tmp_path / "pre_pool1_ckpt"
    p1_path.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(hx, "load_source", _track_load)
        mp.setattr(hx_writer, "load_source", _track_load)
        mp.setattr(hx, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_streams", _forbid_pack)
        mp.setattr(hx, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_split_streams", _forbid_pack)
        w1 = hx.DirectWriter(p1_path)
        with hx.WritePool(w1, p_sources, procs=1, threads=1) as pool:
            pool.plan(lambda _names: pre_main)
            assert load_calls[0] == 0, f"plan() touched payload files {load_calls[0]} times (expected 0)!"
            assert all(s["meta_only"] for s in pool.stats["plan"]), pool.stats["plan"]
            w1.begin(dict(meta))
            pool.put(lambda _names: pre_main)
            assert load_calls[0] == len(p_sources), f"put() should load each source once, got {load_calls[0]}"
        info1 = w1.finish()
    assert _ckpt_sha(p1_path) == ref_sha
    assert info1["signature"] == info_ref["signature"]

    # 4) WritePool with procs=2 (spawned workers), verify_prepacked=True AND verify_prepacked=False, and Writer spool!
    for procs, vpre in ((2, True), (2, False)):
        pp = tmp_path / f"pre_pool{procs}_v{int(vpre)}_ckpt"
        pp.mkdir()
        wp = hx.DirectWriter(pp, verify_prepacked=vpre)
        with hx.WritePool(wp, p_sources, procs=procs, threads=1) as pool:
            pool.plan(lambda _names: pre_main)
            assert all(s["meta_only"] for s in pool.stats["plan"])
            wp.begin(dict(meta))
            pool.put(lambda _names: pre_main)
        wp.finish()
        assert _ckpt_sha(pp) == ref_sha

    # Also prove PrepackedRecord without sidecar still works with zero bit-packing and byte-identical output!
    noside_dir = tmp_path / "pre_noside"
    noside_dir.mkdir()
    ns_sources = []
    for k, rs in groups.items():
        p = noside_dir / f"{k}.pt"
        hx.save_prepacked_source(p, rs, stats={}, write_sidecar=False)
        assert not hx.plan_sidecar_path(p).exists()
        ns_sources.append(p)
    for idx, r in enumerate(tparts):
        p = noside_dir / f"table_{idx}.pt"
        hx.save_prepacked_source(p, r, write_sidecar=False)
        ns_sources.append(p)
    ns_path = tmp_path / "pre_noside_ckpt"
    ns_path.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(hx, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_streams", _forbid_pack)
        mp.setattr(hx, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_split_streams", _forbid_pack)
        wns = hx.DirectWriter(ns_path)
        with hx.WritePool(wns, ns_sources, procs=1, threads=1) as pool:
            pool.plan(lambda _names: pre_main)
            wns.begin(dict(meta))
            pool.put(lambda _names: pre_main)
        wns.finish()
    assert _ckpt_sha(ns_path) == ref_sha

    # Writer (spool) equivalence on PrepackedRecords
    sp_path = tmp_path / "pre_spool_ckpt"
    sp_path.mkdir()
    all_pre = [hx.pack_record(r) for r in recs]
    hx.write(sp_path, all_pre, dict(meta), spool_dir=tmp_path)
    assert _ckpt_sha(sp_path) == ref_sha

    # 5) Planted-fault RED controls
    # (a) Flip 1 byte in a PrepackedRecord payload between plan() and put() -> MUST fail with planned sha256!
    bad_dir = tmp_path / "bad_flip"
    import shutil
    shutil.copytree(pre_dir, bad_dir)
    bad_sources = [bad_dir / p.name for p in p_sources]
    bad_out = tmp_path / "bad_flip_ckpt"
    bad_out.mkdir()
    wb = hx.DirectWriter(bad_out)
    with pytest.raises(hx.HxFormatError, match="planned sha256"):
        try:
            with hx.WritePool(wb, bad_sources, procs=1, threads=1) as pool:
                pool.plan(lambda _names: pre_main)
                # Flip 1 byte inside L000.pt's first prepacked record without updating its sha256
                d0 = torch.load(bad_sources[0], weights_only=False)
                pr0 = d0["records"][0]
                first_k = sorted(pr0.parts)[0]
                pr0.parts[first_k][0] ^= 0x01
                torch.save(d0, bad_sources[0])
                wb.begin(dict(meta))
                pool.put(lambda _names: pre_main)
        finally:
            wb.abort()
    assert not (bad_out / "fitq_manifest.json").exists()

    # (b) Corrupt sidecar format -> HxFormatError
    bad_sc = tmp_path / "bad_sc"
    shutil.copytree(pre_dir, bad_sc)
    sc_file = hx.plan_sidecar_path(bad_sc / "L000.pt")
    sc_obj = json.loads(sc_file.read_text())
    sc_obj["format"] = "corrupt-format/99"
    sc_file.write_text(json.dumps(sc_obj))
    with pytest.raises(hx.HxFormatError, match="unexpected plan sidecar format"):
        hx._try_plan_sidecar(bad_sc / "L000.pt", hx.NAMES_01)

    # (c) Truncated part in PrepackedRecord -> HxFormatError
    pr_sample = hx.pack_record(recs[0])
    bad_parts = dict(pr_sample.parts)
    k0 = sorted(bad_parts)[0]
    bad_parts[k0] = bad_parts[k0][:-1]
    pr_trunc = hx.PrepackedRecord(
        name=pr_sample.name, entry=pr_sample.entry, parts=bad_parts,
        sha256=pr_sample.sha256, record_name=pr_sample.record_name, names_meta=pr_sample.names_meta,
    )
    with pytest.raises(hx.HxFormatError, match="part sizes"):
        hx.encode_record(pr_trunc)

    # (d) Wrong names_meta -> HxFormatError
    pr_bad_names = hx.PrepackedRecord(
        name=pr_sample.name, entry=pr_sample.entry, parts=pr_sample.parts,
        sha256=pr_sample.sha256, record_name=pr_sample.record_name,
        names_meta={"layers": "other.layers.", "experts": "mlp.experts"},
    )
    with pytest.raises(hx.HxFormatError, match="writer names"):
        hx.encode_record(pr_bad_names)

    # (e) Wrong byte length passed to pack_packed_matrix_u32 -> HxFormatError
    pt_rec = next(r for r in recs if isinstance(r, PackedTensor))
    with pytest.raises(hx.HxFormatError, match="prepacked streams has"):
        hx.pack_packed_matrix_u32(
            pt_rec.name, pt_rec.layer, pt_rec.shape, pt_rec.code,
            np.zeros(1, dtype="<u4"), pt_rec.s_row,
            pt_rec.sign_in, pt_rec.rot_in, pt_rec.out_neg, pt_rec.rot_out,
        )


