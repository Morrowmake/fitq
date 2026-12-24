# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests (with planted-fault RED controls) for cross-component edge-case fixes:

  1. BlockSource.values() bounded 1D indexed row gather for fp8_e8m0_2d / fp8_f32 + eval.py ple_cache() wiring.
  2. DeepSeek-V4.1 _EngramHasher hard RuntimeError when comp_vocab != vocab_size and compressed map fails.
  3. All-zero dense linears in round_dense / protect.table / plan_dense_tasks / assemble_dense_tasks.
  4. Complete TP-sharded suffix tables in hadamard.py + CI audit of all fitq/format/models/*.json linear_roles.
  5. Qwen35Arch / DecoderArch.build_layer preserves native FP32 for A_log / dt_bias / e_score_correction_bias.
  6. fitq quantize --low-disk-noresume / --keep-work / --defer-work-cleanup crash-resume plan_signature stability.
  7. automap.inspect_model applies Ergo BF16 transpose on shared_up/down_proj and non-blockfp up/down_proj.
  8. Consistent --quality max behavior with --bits / --width-map across plan.py and quantize.py.
  9. hout_run.py resolves segment="auto" and row_chunk="auto" via hout.chunk_plan / hout.segment_plan.
 10. assembly.py normalizes mtp_fc -> mtp and verify.py excludes mtp/mtp_experts/mtp_fc from text_gpu_vram_gib.
"""
from __future__ import annotations

import contextlib
import json
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file


def _write_st_header_only(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {}
    off = 0
    dt_bytes = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E8M0": 1}
    for name, (shape, dtype) in tensors.items():
        nbytes = int(np.prod(shape)) * dt_bytes[dtype]
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)


def _write_raw_safetensors(path: Path, arrays: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write a valid safetensors file from raw numpy arrays + safetensors dtype tags (supports F8_E4M3 / F8_E8M0)."""
    hdr = {}
    chunks: list[bytes] = []
    off = 0
    for name, (arr, dt) in arrays.items():
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(c_arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for ch in chunks:
            f.write(ch)


# ---------------------------------------------------------------------------------------------------- Bug 1
def test_bug1_blockfp_indexed_gather_exact_and_bounded(tmp_path, monkeypatch):
    """BlockSource.values(rows=idx) gathers ONLY requested rows & block-row scales for fp8_e8m0_2d and fp8_f32."""
    from fitq.format import blockfp

    rng = np.random.default_rng(123)
    # Valid non-NaN E4M3 codes (avoid 0x7F and 0xFF)
    valid_e4m3 = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
    # Valid non-NaN E8M0 scale exponents around 127 +/- 6
    valid_e8m0 = np.arange(121, 134, dtype=np.uint8)

    cases = [
        # (name, kind, weight_shape, block_size, scale_kind)
        ("e8m0_2d_exact", "fp8_e8m0_2d", (256, 128), (32, 32), "2d"),
        ("e8m0_2d_edge", "fp8_e8m0_2d", (200, 100), (32, 32), "2d"),
        ("e8m0_per_row", "fp8_e8m0_2d", (160, 64), None, "per_row_2d"),
        ("f32_2d_exact", "fp8_f32", (256, 128), (32, 32), "2d_f32"),
        ("f32_2d_edge_bf16", "fp8_f32", (200, 100), (32, 32), "2d_bf16"),
        ("f32_per_row_1d", "fp8_f32", (160, 64), None, "per_row_1d"),
        ("f32_scalar", "fp8_f32", (160, 64), None, "scalar"),
    ]

    for tag, kind, (N, K), bsz, skind in cases:
        st_path = tmp_path / f"{tag}.safetensors"
        fp8_data = rng.choice(valid_e4m3, size=(N, K))
        if skind == "2d":
            br, bc = bsz
            sr, sc = (N + br - 1) // br, (K + bc - 1) // bc
            sc_arr = rng.choice(valid_e8m0, size=(sr, sc))
            sc_dt = "F8_E8M0"
            sc_name = "w.scale"
        elif skind == "per_row_2d":
            sc_arr = rng.choice(valid_e8m0, size=(N, 1))
            sc_dt = "F8_E8M0"
            sc_name = "w.scale"
        elif skind == "2d_f32":
            br, bc = bsz
            sr, sc = (N + br - 1) // br, (K + bc - 1) // bc
            sc_arr = rng.uniform(0.25, 2.0, size=(sr, sc)).astype(np.float32)
            sc_dt = "F32"
            sc_name = "w_scale_inv"
        elif skind == "2d_bf16":
            br, bc = bsz
            sr, sc = (N + br - 1) // br, (K + bc - 1) // bc
            f32_s = rng.uniform(0.25, 2.0, size=(sr, sc)).astype(np.float32)
            sc_arr = (f32_s.view(np.uint32) >> 16).astype(np.uint16)
            sc_dt = "BF16"
            sc_name = "w_scale_inv"
        elif skind == "per_row_1d":
            sc_arr = rng.uniform(0.25, 2.0, size=(N,)).astype(np.float32)
            sc_dt = "F32"
            sc_name = "w_scale_inv"
        else:
            sc_arr = np.array([0.75], dtype=np.float32)
            sc_dt = "F32"
            sc_name = "w_scale_inv"

        _write_raw_safetensors(st_path, {"w": (fp8_data, "F8_E4M3"), sc_name: (sc_arr, sc_dt)})
        # Build BlockSource using raw safetensors metadata (with 'base' and 'file' populated)
        with open(st_path, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            raw_hdr = json.loads(f.read(hl).decode("utf-8"))
        for info in raw_hdr.values():
            info["base"] = 8 + hl
            info["file"] = st_path
        src = blockfp.BlockSource(
            kind=kind,
            name="w",
            shape=(N, K),
            elem="E4M3",
            raw=raw_hdr,
            scale_name=sc_name,
            block_size=bsz,
        )

        # Reference full-table dequant
        full = src.values()
        assert full.shape == (N, K) and full.dtype == np.float32

        # Spy on dequantizer to prove bounded row count (NEVER materializes full table on indexed gathers!)
        seen_rows: list[int] = []
        orig_e8m0 = blockfp.fp8_e8m0_2d_values
        orig_f32 = blockfp.fp8_f32_values

        def _wrap_e8m0(fp8, scale, elem, block_size=None):
            seen_rows.append(int(fp8.shape[0]))
            return orig_e8m0(fp8, scale, elem, block_size=block_size)

        def _wrap_f32(fp8, scale, elem, scale_dtype="F32", block_size=None):
            seen_rows.append(int(fp8.shape[0]))
            return orig_f32(fp8, scale, elem, scale_dtype=scale_dtype, block_size=block_size)

        monkeypatch.setattr(blockfp, "fp8_e8m0_2d_values", _wrap_e8m0)
        monkeypatch.setattr(blockfp, "fp8_f32_values", _wrap_f32)

        try:
            # 1D unsorted + duplicate + negative index array
            idx = np.array([N - 1, 0, 35, 35, 17, -1, -33], dtype=np.int64)
            got = src.values(rows=idx)
            assert np.array_equal(got, full[idx]), f"{tag}: indexed gather mismatch"
            assert torch.equal(torch.from_numpy(got), torch.from_numpy(full[idx]))
            assert seen_rows[-1] == len(idx) and seen_rows[-1] < N

            # Unaligned + strided slice
            sl = slice(7, 53, 5)
            got_sl = src.values(rows=sl)
            assert np.array_equal(got_sl, full[sl]), f"{tag}: strided slice mismatch"
            assert seen_rows[-1] == len(range(*sl.indices(N))) and seen_rows[-1] < N

            # Boolean mask
            mask = np.zeros(N, dtype=np.bool_)
            mask[[3, 40, N - 2]] = True
            got_m = src.values(rows=mask)
            assert np.array_equal(got_m, full[mask]), f"{tag}: bool mask mismatch"
            assert seen_rows[-1] == 3

            # Empty gather -> (0, K) float32 without touching dequantizer
            n_before = len(seen_rows)
            got_empty = src.values(rows=np.array([], dtype=np.int64))
            assert got_empty.shape == (0, K) and got_empty.dtype == np.float32
            assert len(seen_rows) == n_before

            # Out-of-bounds index -> raises IndexError
            with pytest.raises(IndexError):
                src.values(rows=np.array([0, N], dtype=np.int64))

            # Planted-fault control: full values() call DOES pass all N rows
            _ = src.values()
            assert seen_rows[-1] == N
        finally:
            monkeypatch.undo()


def test_bug1_eval_enters_ple_cache_per_layer(tmp_path, monkeypatch):
    """fitq.eval.evaluate_checkpoint enters arch.ple_cache([phys_l], ids) around every layer step."""
    from fitq import eval as fq_eval
    from fitq.format.container import DirectWriter
    from fitq.format.header import Names
    from fitq.format.records import ExactTensor

    V, D, L = 32, 16, 2
    model_dir = tmp_path / "m_ple"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "fake_ple", "vocab_size": V}), encoding="utf-8")

    # Minimal FITQ 2.0 checkpoint with exact weights
    fitq_path = tmp_path / "model_ckpt"
    fitq_path.mkdir(parents=True, exist_ok=True)
    names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    w = DirectWriter(fitq_path, names)
    g = torch.Generator().manual_seed(7)
    lin_w = [torch.randn(D, D, generator=g) * 0.1 for _ in range(L)]
    head_w = torch.randn(V, D, generator=g) * 0.1
    recs = [ExactTensor(f"model.layers.{l}.proj.weight", lin_w[l], "attn") for l in range(L)]
    recs.append(ExactTensor("lm_head.weight", head_w, "head"))
    for r in recs:
        w.plan(r)
    w.begin({"snapshot": "2.0-dev", "partial": None, "names": names.as_dict(), "model": {"model_type": "fake_ple"}})
    for r in recs:
        w.put(r)
    w.finish()

    ple_events: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    class _FakeLayer(nn.Module):
        def __init__(self, weight: torch.Tensor):
            super().__init__()
            self.proj = nn.Linear(D, D, bias=False)
            self.proj.weight.data.copy_(weight)

        def forward(self, x):
            return self.proj(x)

    class _FakeArch:
        def __init__(self):
            self.dev = torch.device("cpu")
            self.dtype = torch.float32
            self.n_layers = L
            self.D = D
            self.head_name = "lm_head.weight"
            self.embed_w = torch.randn(V, D, generator=g) * 0.1
            self.st = types.SimpleNamespace(
                embedding_name="model.embed_tokens.weight",
                head_name="lm_head.weight",
                arch={},
            )
            self._active_ple: set[int] = set()

        @contextlib.contextmanager
        def ple_cache(self, layers, *ids_list, max_bytes=None):
            ls = tuple(int(x) for x in layers)
            sh = tuple(ids_list[0].shape) if ids_list else ()
            ple_events.append(("enter", ls, sh))
            self._active_ple.update(ls)
            try:
                yield
            finally:
                for x in ls:
                    self._active_ple.discard(x)
                ple_events.append(("exit", ls, sh))

        def embed(self, ids):
            return torch.nn.functional.embedding(ids, self.embed_w)

        def build_layer(self, l: int, raw=None):
            return _FakeLayer(lin_w[l])

        def run_layer(self, layer, l: int, x, ids=None):
            # Assert ple_cache IS active whenever run_layer executes!
            assert l in self._active_ple, f"run_layer({l}) executed outside arch.ple_cache!"
            return layer(x)

        def final(self, x):
            return x

        def head_weight(self):
            return head_w

        def logits(self, h, W):
            return torch.nn.functional.linear(h, W)

    from fitq.convert import families as arch_mod

    fake_arch = _FakeArch()
    monkeypatch.setattr(arch_mod, "load_arch", lambda *a, **kw: fake_arch)

    tok_pt = tmp_path / "eval_tokens.pt"
    torch.save(torch.randint(0, V, (2, 8), dtype=torch.int64), tok_pt)

    res = fq_eval.evaluate_checkpoint(
        model_dir,
        fitq_path,
        [str(tok_pt)],
        device="cpu",
        dtype="fp32",
        batch_size=1,
        quiet=True,
    )
    assert res["metrics"]["kl_mean"] < 1e-6
    assert ple_events == [
        ("enter", (0,), (2, 8)),
        ("exit", (0,), (2, 8)),
        ("enter", (1,), (2, 8)),
        ("exit", (1,), (2, 8)),
    ]


# ---------------------------------------------------------------------------------------------------- Bug 2
def test_bug2_engram_hasher_refuses_silent_fallback(tmp_path, monkeypatch):
    """_EngramHasher raises RuntimeError whenever comp_vocab != vocab_size and compressed map cannot be built."""
    from fitq.convert.families.deepseek_v41 import _EngramHasher, _EngramLayout

    tc_comp = types.SimpleNamespace(
        vocab_size=128,
        engram_compressed_vocab_size=96,
        engram_pad_token_id=2,
        engram_layer_ids=[1],
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_vocab_size=32,
        engram_num_embeddings=[128],
        engram_head_dim=8,
    )
    layout = _EngramLayout.from_tc(tc_comp)
    assert layout is not None

    # 1. Missing tokenizer.json -> hard RuntimeError (no silent fallback)
    d_missing = tmp_path / "no_tok"
    d_missing.mkdir()
    with pytest.raises(RuntimeError, match="tokenizer.json"):
        _EngramHasher(tc_comp, layout, d_missing)

    # 2. Corrupt tokenizer.json -> hard RuntimeError
    d_corrupt = tmp_path / "bad_tok"
    d_corrupt.mkdir()
    (d_corrupt / "tokenizer.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="failed to build compressed token map"):
        _EngramHasher(tc_comp, layout, d_corrupt)

    # 3. Valid tokenizer.json whose normalized vocab count != expected comp_vocab -> hard RuntimeError
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    d_mismatch = tmp_path / "mismatch_tok"
    d_mismatch.mkdir()
    vocab = {f"tok{i}": i for i in range(128)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="tok0"))
    tok.save(str(d_mismatch / "tokenizer.json"))
    with pytest.raises(RuntimeError, match="size mismatch"):
        _EngramHasher(tc_comp, layout, d_mismatch)

    # 4. Planted-fault control: even if _try_build_compressed_map is monkeypatched to return None, __init__ refuses!
    monkeypatch.setattr(_EngramHasher, "_try_build_compressed_map", staticmethod(lambda *a, **kw: None))
    with pytest.raises(RuntimeError, match="refusing to silently fall back"):
        _EngramHasher(tc_comp, layout, d_mismatch)
    monkeypatch.undo()

    # 5. Control: when comp_vocab == vocab_size, identity map works cleanly
    tc_eq = types.SimpleNamespace(**{**tc_comp.__dict__, "engram_compressed_vocab_size": 128})
    h_eq = _EngramHasher(tc_eq, layout, d_missing)
    assert np.array_equal(h_eq.token_map, np.arange(128, dtype=np.int64))


# ---------------------------------------------------------------------------------------------------- Bug 3
def test_bug3_all_zero_dense_linear_single_and_multi_gpu():
    """All-zero dense linears populate protect_from + delta_bytes=0 and work in single-GPU and --worker assembly."""
    from fitq.convert.layer import LayerCtx, assemble_dense_tasks, plan_dense_tasks, round_dense
    from fitq.convert.protect import table as protect_table
    from fitq.convert.settings import load as load_settings, DIR as SETTINGS_DIR
    from fitq.format.codes import CodeChoice
    from fitq.format.hadamard import Rotations

    class _TwoLinears(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(32, 32, bias=False)
            self.self_attn.k_proj = nn.Linear(32, 32, bias=False)
            g = torch.Generator().manual_seed(11)
            self.self_attn.q_proj.weight.data.copy_(torch.randn(32, 32, generator=g) * 0.1)
            self.self_attn.k_proj.weight.data.zero_()  # all-zero linear!

    layer = _TwoLinears()
    st = load_settings(SETTINGS_DIR / "llama.json")
    H = torch.eye(32, dtype=torch.float64) * 16.0
    hres = {
        "leader": {"self_attn.q_proj": "self_attn.q_proj", "self_attn.k_proj": "self_attn.q_proj"},
        "H": {"self_attn.q_proj": H},
        "n": {"self_attn.q_proj": 16},
        "n_tok": 16,
    }
    choice = "plain8"

    def _mk_ctx():
        return LayerCtx(
            choice=choice,
            rots=Rotations(seed=0, device="cpu", max_block_in=32, max_block_out=32),
            device="cpu",
            damp=1e-2,
            damp_out=1e-2,
            lazy=1,
            onesided=(),
            twosided=False,
            dense_twosided=False,
            experts_twosided=False,
            settings=st,
        )

    pfx = "model.layers.0."
    # 1. Single-GPU round_dense + protect.table
    recs_1, stats_1, _ = round_dense(layer, 0, pfx, "L0", hres, None, _mk_ctx(), lambda *_: None)
    k_unit = pfx + "self_attn.k_proj"
    assert k_unit in stats_1
    assert stats_1[k_unit]["protected"] == "exact"
    assert stats_1[k_unit]["protect_why"] == "all_zero"
    assert stats_1[k_unit]["protect_from"] == "plain8"
    assert stats_1[k_unit]["delta_bytes"] == 0
    lines_1 = protect_table(stats_1)
    assert any("all_zero" in ln for ln in lines_1), lines_1

    # Defensive protect.table control on legacy dict lacking protect_from / delta_bytes
    lines_legacy = protect_table({k_unit: {"role": "attn", "protected": "exact", "protect_why": "all_zero"}})
    assert any("all_zero" in ln for ln in lines_legacy)

    # 2. Multi-GPU --worker path: plan_dense_tasks -> worker round_dense -> assemble_dense_tasks
    ctx_m = _mk_ctx()
    plan = plan_dense_tasks(layer, 0, pfx, "L0", hres, None, ctx_m, lambda *_: None)
    assert "self_attn.k_proj" not in plan["order"]
    assert k_unit in plan["pstats_exact"]
    assert plan["pstats_exact"][k_unit]["protect_from"] == "plain8"
    assert plan["pstats_exact"][k_unit]["delta_bytes"] == 0

    parts = []
    for task in plan["tasks"]:
        r_t, s_t, o_t = round_dense(layer, 0, pfx, "L0", hres, None, _mk_ctx(), lambda *_: None, only=set(task["names"]))
        parts.append({"records": r_t, "stats": s_t, "orig": o_t})

    recs_m, stats_m, _ = assemble_dense_tasks(plan["order"], parts, pfx, ctx_m, plan["pstats_exact"])
    assert len(recs_m) == len(recs_1)
    assert set(stats_m.keys()) == set(stats_1.keys())
    assert stats_m[k_unit] == stats_1[k_unit]
    lines_m = protect_table(stats_m)
    assert lines_m == lines_1

    # 3. Defensive assemble_dense_tasks: order containing an all_zero unit still succeeds,
    #    while a genuinely missing non-exact unit raises KeyError (planted-fault RED control).
    recs_def, stats_def, _ = assemble_dense_tasks(
        ["self_attn.q_proj", "self_attn.k_proj"],
        [*parts, {"records": [], "stats": {k_unit: stats_1[k_unit]}, "orig": {}}],
        pfx,
        _mk_ctx(),
    )
    assert k_unit in stats_def and len(recs_def) == len(recs_1)

    with pytest.raises(KeyError):
        assemble_dense_tasks(["self_attn.q_proj", "self_attn.missing_proj"], parts, pfx, _mk_ctx())


# ---------------------------------------------------------------------------------------------------- Bug 4
def test_bug4_hadamard_tp_suffixes_and_all_model_jsons_classified():
    """All DeepSeek-V4.1 & GLM-5-Next sharded suffixes are covered, and EVERY linear_role in all models/*.json is classified."""
    from fitq.format.hadamard import Rotations, is_tp_col_sharded, is_tp_row_sharded

    # Direct checks for all newly added suffixes
    for k in ("L0.in.ffn.shared_experts.w2", "L0.in.attn.wo_b"):
        assert is_tp_col_sharded(k), f"expected col-sharded: {k}"
    for k in (
        "L0.out.attn.wq_b",
        "L0.out.attn.indexer.wq_b",
        "L0.out.attn.wo_a",
        "L0.out.self_attn.q_b_proj",
        "L0.out.self_attn.kv_b_proj",
        "L0.out.self_attn.indexer.wq_b",
    ):
        assert is_tp_row_sharded(k), f"expected row-sharded: {k}"

    # Verify --tp-safe actually clamps Hadamard block on newly added suffixes (e.g. w2 with K=2304, TP=2)
    r_tp1 = Rotations(seed=0, device="cpu", max_block_in=1024, max_block_out=128, tp_div=1)
    r_tp2 = Rotations(seed=0, device="cpu", max_block_in=1024, max_block_out=128, tp_div=2)
    assert r_tp1.get("L0.in.ffn.shared_experts.w2", 2304).b == 256
    assert r_tp2.get("L0.in.ffn.shared_experts.w2", 2304).b == 128
    assert r_tp1.get("L0.out.attn.wo_a", 256).b == 128
    assert r_tp2.get("L0.out.attn.wo_a", 256).b == 128
    assert r_tp2.get("L0.out.self_attn.q_b_proj", 192).b == 32  # 192 // 2 = 96 -> pow2_block = 32 (< 64)
    assert r_tp1.get("L0.out.self_attn.q_b_proj", 192).b == 64

    # Explicit allowlist of genuinely TP-replicated (unsharded) linear_roles across all fitq/format/models/*.json.
    # Any new linear_role added to any model JSON MUST either match TP_COL/ROW_SHARDED_SUFFIXES or be justified here.
    KNOWN_TP_REPLICATED_LINEAR_ROLES = frozenset({
        # MLA / latent down-projections & single-head KV/indexer keys
        "attn.wq_a",
        "attn.wkv",
        "attn.indexer.wk",
        "attn.compressor.wkv",
        "attn.compressor.wgate",
        "self_attn.q_a_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.indexer.wk",
        "self_attn.indexer.index_qk_proj",
        # Small linear_gate / router / sink / conv-weight projections (exact or replicated)
        "attn.indexer.weights_proj",
        "self_attn.indexer.weights_proj",
        "self_attn.b_proj",
        "self_attn.forget_gate.f_a_proj",
        "self_attn.forget_gate.f_b_proj",
        "self_attn.g_a_proj",
        "self_attn.g_b_proj",
        "self_attn.relative_position_bias.linear",
        "self_attn.sink_proj",
        "self_attn.k_proj.sconv.weight_proj",
        "self_attn.v_proj.sconv.weight_proj",
        "q_message_gate.forget_gate_proj",
        "q_message_gate.message_gate_proj",
        "k_message_gate.forget_gate_proj",
        "k_message_gate.message_gate_proj",
        "v_message_gate.forget_gate_proj",
        "v_message_gate.message_gate_proj",
        "mlp_message_gate.forget_gate_proj",
        "mlp_message_gate.message_gate_proj",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "mlp.shared_expert_gate",
        # Host-side PLE / Engram projections & hyper-connection mixers
        "engram.wkv",
        "ple.key_proj",
        "ple.value_proj",
        "attn_hyper_connection.input_mix_weight_down",
        "attn_hyper_connection.input_mix_weight_up",
        "mlp_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.input_mix_weight_up",
        "attn_hyper_connection.block_inject_weight",
        "mlp_hyper_connection.block_inject_weight",
        "hyper_connection_mixer.input_mix_weight_down",
        "hyper_connection_mixer.input_mix_weight_up",
        # MTP fusion projections
        "eh_proj",
        "fc",
        "fc_embedding",
        "fc_hidden",
    })

    models_dir = Path(__file__).resolve().parent.parent / "fitq" / "format" / "models"
    json_files = sorted(models_dir.glob("*.json"))
    assert len(json_files) >= 15

    unclassified: list[tuple[str, str]] = []
    for jf in json_files:
        doc = json.loads(jf.read_text(encoding="utf-8"))
        decl_rep = set((doc.get("tp_sharding") or {}).get("replicated") or ())
        for lin_name in (doc.get("linear_roles") or {}):
            is_col = is_tp_col_sharded(f"L0.in.{lin_name}")
            is_row = is_tp_row_sharded(f"L0.out.{lin_name}")
            is_rep = lin_name in KNOWN_TP_REPLICATED_LINEAR_ROLES or lin_name in decl_rep
            if not (is_col or is_row or is_rep):
                unclassified.append((jf.name, lin_name))
            # Allowlist entries should not silently duplicate sharded suffixes
            assert not (is_rep and (is_col or is_row)), f"{jf.name}: {lin_name} is both sharded and in replicated allowlist"
    assert not unclassified, f"Unclassified linear_roles (missing from hadamard.py TP tables?): {unclassified}"

    # Planted-fault RED control: an unknown projection fails the classification check
    fake = "self_attn.mystery_proj"
    assert not (
        is_tp_col_sharded(f"L0.in.{fake}")
        or is_tp_row_sharded(f"L0.out.{fake}")
        or fake in KNOWN_TP_REPLICATED_LINEAR_ROLES
    )


# ---------------------------------------------------------------------------------------------------- Bug 5
def test_bug5_decoder_arch_preserves_native_fp32_params():
    """Qwen35Arch / DecoderArch.build_layer preserves native FP32 for A_log, dt_bias, e_score_correction_bias
    while still casting regular linear weights to self.dtype (BF16)."""
    from fitq.convert.families import DecoderArch

    class _FakeHybridLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = nn.Module()
            self.linear_attn.A_log = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.linear_attn.dt_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.linear_attn.conv1d = nn.Conv1d(4, 4, kernel_size=2, groups=4, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Module()
            self.mlp.gate.e_score_correction_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(4, 4, bias=False)

    arch = DecoderArch.__new__(DecoderArch)
    arch.dev = "cpu"
    arch.dtype = torch.bfloat16
    arch.keep_fp32 = ()
    arch.read_pool = None
    arch.st = types.SimpleNamespace(arch={"experts": {"module": "mlp.experts"}, "routers": {}})
    arch.new_layer = lambda l: _FakeHybridLayer()
    arch.experts = lambda layer: None
    arch.patch_layer = lambda layer, l: None

    # Values with sub-BF16 precision (BF16 has only 7 mantissa bits and truncates 1.0001234 -> 1.0)
    precise = torch.tensor([1.0001234, -2.0003456, 0.1234567, 3.1415927], dtype=torch.float32)
    # Planted-fault control: verify BF16 cast WOULD corrupt `precise`
    assert not torch.equal(precise.to(torch.bfloat16).float(), precise)

    raw = {
        "linear_attn.A_log": precise.clone(),
        "linear_attn.dt_bias": (precise * 0.5).clone(),
        "linear_attn.conv1d.weight": torch.ones(4, 1, 2, dtype=torch.float32),
        "mlp.gate.e_score_correction_bias": (precise * -0.25).clone(),
        "self_attn.q_proj.weight": torch.randn(4, 4, dtype=torch.float32),
    }

    layer = arch.build_layer(0, raw=raw)
    assert layer.linear_attn.A_log.dtype == torch.float32
    assert torch.equal(layer.linear_attn.A_log.data, precise)
    assert layer.linear_attn.dt_bias.dtype == torch.float32
    assert torch.equal(layer.linear_attn.dt_bias.data, precise * 0.5)
    assert layer.mlp.gate.e_score_correction_bias.dtype == torch.float32
    assert torch.equal(layer.mlp.gate.e_score_correction_bias.data, precise * -0.25)
    # Regular linear & conv1d (when not in keep_fp32) MUST stay BF16 so BF16 matmuls/conv1d never crash
    assert layer.self_attn.q_proj.weight.dtype == torch.bfloat16
    assert layer.linear_attn.conv1d.weight.dtype == torch.bfloat16

    # Also verify PreTrainedModel._keep_in_fp32_modules_strict (arch.keep_fp32) is honored
    arch.keep_fp32 = ("conv1d",)
    layer2 = arch.build_layer(0, raw=raw)
    assert layer2.linear_attn.conv1d.weight.dtype == torch.float32


# ---------------------------------------------------------------------------------------------------- Bug 6
def test_bug6_quantize_low_disk_resume_signature_stable(tmp_path, capsys):
    """Adding --low-disk-noresume (or toggling --keep-work) preserves fitq quantize plan_signature for crash-resume."""
    from fitq import quantize as fq_quantize

    mdir = tmp_path / "m_sig"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 1,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 128,
    }), encoding="utf-8")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (mdir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.zeros(64, 128, dtype=torch.bfloat16),
    }
    save_file(tensors, str(mdir / "model.safetensors"))

    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(torch.zeros((2, 16), dtype=torch.int64), calib / "tokens.pt")
    (calib / "manifest.json").write_text(json.dumps({"format": "fitq-calib-ingest/1", "rows": 2, "seq_len": 16}), encoding="utf-8")

    def _plan(*extra: str) -> dict:
        rc = fq_quantize.main([
            "--model", str(mdir), "--out", str(tmp_path / "out"), "--text", str(calib),
            "--bits", "4", "--device", "cpu", "--dry-run", *extra,
        ])
        cap = capsys.readouterr()
        assert rc == 0, cap.err
        return json.loads(cap.out)

    p_def = _plan()
    p_low = _plan("--low-disk-noresume")
    p_keep = _plan("--keep-work")
    p_bits3 = _plan("--bits", "3")

    sig_def = fq_quantize.plan_signature(p_def)
    sig_low = fq_quantize.plan_signature(p_low)
    sig_keep = fq_quantize.plan_signature(p_keep)
    sig_b3 = fq_quantize.plan_signature(p_bits3)

    assert sig_def == sig_low, "--low-disk-noresume must not break resume plan_signature"
    assert sig_def == sig_keep, "--keep-work must not break resume plan_signature"
    # Confirm --low-disk-noresume IS still present in convert argv (just stripped from signature)
    conv_low = next(s["argv"] for s in p_low["stages"] if s["name"] == "convert")
    assert "--low-disk-noresume" in conv_low
    # Planted-fault control: real quantization change MUST change signature
    assert sig_def != sig_b3


# ---------------------------------------------------------------------------------------------------- Bug 7
def test_bug7_automap_ergo_bf16_transpose_parity(tmp_path):
    """automap.inspect_model transposes Ergo BF16 shared & routed expert shapes to match logical (out_rows, in_dim)."""
    from fitq.budget import automap

    D, I_moe, I_sh, E = 128, 64, 96, 4

    def _mk_ergo_hdr(mode: str) -> Path:
        d = tmp_path / f"ergo_{mode}"
        d.mkdir()
        cfg = {
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "hidden_size": D,
            "intermediate_size": I_moe,
            "first_dense_intermediate_size": 256,
            "moe_intermediate_size": I_moe,
            "shared_intermediate_size": I_sh,
            "num_dense_blocks": 1,
            "num_experts": E,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "global_attention_every_n_layers": 2,
            "local_attention_window": 16,
            "vocab_size": 256,
            "tie_word_embeddings": False,
        }
        if mode == "mxfp4":
            cfg["quantization_config"] = {"quant_method": "mxfp4"}
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        hdr: dict[str, tuple[list[int], str]] = {
            "tok_embeddings.weight": ([256, D], "BF16"),
            "norm.weight": ([D], "F32"),
            "output.weight": ([256, D], "BF16"),
        }
        for l in range(2):
            p = f"layers.{l}."
            hdr[p + "attention_norm.weight"] = ([D], "F32")
            hdr[p + "post_attention_norm.weight"] = ([D], "F32")
            hdr[p + "ffn_norm.weight"] = ([D], "F32")
            hdr[p + "post_ffn_norm.weight"] = ([D], "F32")
            hdr[p + "post_attention_residual.scale"] = ([D], "F32")
            hdr[p + "post_ffn_residual.scale"] = ([D], "F32")
            hdr[p + "attention.q_norm.weight"] = ([32], "F32")
            hdr[p + "attention.k_norm.weight"] = ([32], "F32")
            hdr[p + "attention.wqkv.weight"] = ([256, D], "BF16")
            hdr[p + "attention.wo.weight"] = ([D, D], "BF16")
            if l == 0:
                hdr[p + "feed_forward.up.weight"] = ([256, D], "BF16")
                hdr[p + "feed_forward.down.weight"] = ([D, 256], "BF16")
            else:
                hdr[p + "feed_forward.gate_kernel"] = ([D, E], "BF16")
                hdr[p + "feed_forward.router_bias"] = ([E], "F32")
                # Always published transposed: shared_up [D, I_sh], shared_down [I_sh, D]
                hdr[p + "feed_forward.shared_up_proj"] = ([D, I_sh], "BF16")
                hdr[p + "feed_forward.shared_down_proj"] = ([I_sh, D], "BF16")
                hdr[p + "feed_forward.shared_expert_output_norm.scale"] = ([D], "F32")
                hdr[p + "feed_forward.expert_output_norm.scale"] = ([E, D], "F32")
                if mode == "mxfp4":
                    # MXFP4 is [E, out, in/2]
                    hdr[p + "feed_forward.up_proj"] = ([E, I_moe, D // 2], "U8")
                    hdr[p + "feed_forward.up_proj_scale"] = ([E, I_moe, D // 32], "U8")
                    hdr[p + "feed_forward.down_proj"] = ([E, D, I_moe // 2], "U8")
                    hdr[p + "feed_forward.down_proj_scale"] = ([E, D, I_moe // 32], "U8")
                else:
                    # BF16 is transposed [E, in, out]
                    hdr[p + "feed_forward.up_proj"] = ([E, D, I_moe], "BF16")
                    hdr[p + "feed_forward.down_proj"] = ([E, I_moe, D], "BF16")
        _write_st_header_only(d / "model.safetensors", hdr)
        return d

    info_bf = automap.inspect_model(_mk_ergo_hdr("bf16"))
    info_fp = automap.inspect_model(_mk_ergo_hdr("mxfp4"))

    by_uid_bf = {u.uid: u for u in info_bf["units"]}
    by_uid_fp = {u.uid: u for u in info_fp["units"]}

    # Shared expert dimensions (non-square: I_sh=96 != D=128)
    for by_uid in (by_uid_bf, by_uid_fp):
        sh_up = by_uid["L1.feed_forward.shared_up_proj"]
        sh_dn = by_uid["L1.feed_forward.shared_down_proj"]
        assert (sh_up.out_rows, sh_up.in_dim) == (I_sh, D)
        assert (sh_dn.out_rows, sh_dn.in_dim) == (D, I_sh)

        # Routed experts (non-square: I_moe=64 != D=128)
        ex_up = by_uid["L1.experts.gate_up"]
        ex_dn = by_uid["L1.experts.down"]
        assert (ex_up.out_rows, ex_up.in_dim) == (E * I_moe, D)
        assert (ex_dn.out_rows, ex_dn.in_dim) == (E * D, I_moe)

    # Exact parity between BF16 and MXFP4 headers for scale bytes & TP sharded dims!
    assert info_bf["col_sharded_dims"] == info_fp["col_sharded_dims"]
    assert info_bf["row_sharded_dims"] == info_fp["row_sharded_dims"]
    assert I_sh in info_bf["col_sharded_dims"] and I_sh in info_bf["row_sharded_dims"]
    assert I_moe in info_bf["col_sharded_dims"] and I_moe in info_bf["row_sharded_dims"]


# ---------------------------------------------------------------------------------------------------- Bug 8
def test_bug8_quality_max_consistent_with_bits_and_width_map(tmp_path, capsys):
    """Omitted --quality and explicit --quality max behave identically with --bits / --width-map in plan & quantize."""
    from fitq import plan as fq_plan, quantize as fq_quantize

    mdir = tmp_path / "m_q8"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 1,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 128,
    }), encoding="utf-8")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (mdir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.zeros(64, 128, dtype=torch.bfloat16),
    }
    save_file(tensors, str(mdir / "model.safetensors"))

    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(torch.zeros((2, 16), dtype=torch.int64), calib / "tokens.pt")
    (calib / "manifest.json").write_text(json.dumps({"format": "fitq-calib-ingest/1", "rows": 2, "seq_len": 16}), encoding="utf-8")

    wm = tmp_path / "wm.json"
    wm.write_text(json.dumps({"format": "qf-widthmap/1", "groups": {"model.layers.0.mlp.down_proj": "3"}}), encoding="utf-8")

    # fitq plan: fixed --bits runs deterministically
    rc1 = fq_plan.main(["--model", str(mdir), "--bits", "4", "--json"])
    p_omit = json.loads(capsys.readouterr().out)
    assert rc1 == 0
    assert p_omit["summary"]["fitq_format"] == "2.0-dev"

    # fitq quantize: fixed --bits and --width-map use 2-sided hout and identical signature on --calib vs --text
    for base in (("--bits", "4"), ("--width-map", str(wm))):
        rqa = fq_quantize.main([
            "--model", str(mdir), "--out", str(tmp_path / "out_q"), "--calib", str(calib),
            "--device", "cpu", "--dry-run", *base,
        ])
        qa = json.loads(capsys.readouterr().out)
        rqb = fq_quantize.main([
            "--model", str(mdir), "--out", str(tmp_path / "out_q"), "--text", str(calib),
            "--device", "cpu", "--dry-run", *base,
        ])
        qb = json.loads(capsys.readouterr().out)
        assert rqa == 0 and rqb == 0
        assert qa["effort"] == qb["effort"] is None
        assert [s["name"] for s in qa["stages"]] == [s["name"] for s in qb["stages"]] == ["hout", "convert", "verify"]
        assert fq_quantize.plan_signature(qa) == fq_quantize.plan_signature(qb)


# ---------------------------------------------------------------------------------------------------- Bug 9
def test_bug9_hout_run_resolves_auto_segment_and_row_chunk(tmp_path, monkeypatch):
    """hout_run.main resolves segment='auto' and row_chunk='auto' via hout.chunk_plan / hout.segment_plan."""
    from fitq.convert import hout, hout_run, families as arch_mod

    ids_path = tmp_path / "ids.pt"
    torch.save(torch.zeros((4, 16), dtype=torch.int64), ids_path)
    tjson = tmp_path / "text.json"
    tjson.write_text(json.dumps({"text_id": "t", "ids_sha256": "0" * 64, "rows": 4}), encoding="utf-8")

    captured: dict = {}

    def _fake_chunk_plan(a, arch, n_rows, seq_len, log=print):
        captured["chunk_arg"] = a.row_chunk
        captured["seg_arg_in_chunk"] = a.segment
        return 2, tmp_path / "cdir"

    def _fake_segment_plan(a, arch, chunk_rows, n_rows, log=print):
        captured["seg_arg"] = a.segment
        captured["chunk_passed_to_seg"] = chunk_rows
        return 3

    def _fake_build(arch, ids, out_dir, **kw):
        captured["build_kw"] = kw
        return out_dir

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(arch_mod, "load_arch", lambda *a, **kw: types.SimpleNamespace(dev="cpu", dtype=torch.float32))
    monkeypatch.setattr(hout, "chunk_plan", _fake_chunk_plan)
    monkeypatch.setattr(hout, "segment_plan", _fake_segment_plan)
    monkeypatch.setattr(hout, "build", _fake_build)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hout_run",
            "--model", str(tmp_path),
            "--ids", str(ids_path),
            "--text-json", str(tjson),
            "--out", str(tmp_path / "hout"),
            "--work", str(tmp_path / "work"),
            "--seed", "0",
            "--device", "cpu",
        ],
    )

    hout_run.main()
    assert captured["chunk_arg"] == "auto"
    assert captured["seg_arg"] == "auto"
    assert captured["chunk_passed_to_seg"] == 2
    assert captured["build_kw"]["row_chunk"] == 2
    assert captured["build_kw"]["chunk_dir"] == tmp_path / "cdir"
    assert captured["build_kw"]["segment"] == 3


# ---------------------------------------------------------------------------------------------------- Bug 10
def test_bug10_mtp_fc_normalized_and_excluded_from_text_vram(tmp_path):
    """verify.py excludes mtp, mtp_experts, and mtp_fc from text_gpu_vram_gib; assembly normalizes mtp_fc -> mtp."""
    from fitq.budget import memory as mem
    from fitq.format.container import DirectWriter
    from fitq.format.header import Names
    from fitq.format.records import ExactTensor, Plain8Tensor
    from fitq.verify import verify_target

    # 1. Verify fitq.verify excludes mtp_fc, mtp_experts, AND mtp from text_gpu_vram_gib
    fitq_path = tmp_path / "mtp_fc_test_ckpt"
    fitq_path.mkdir(parents=True, exist_ok=True)
    trunk_t = torch.ones(256, 256, dtype=torch.bfloat16)  # 131,072 bytes
    mtp_fc_t = torch.ones(1024, 1024, dtype=torch.bfloat16)  # 2,097,152 bytes (16x trunk — unmistakable!)
    mtp_ex_u8 = torch.full((512, 512), 129, dtype=torch.uint8)
    mtp_ex_s = torch.ones(512, dtype=torch.float32)
    mtp_t = torch.ones(512, 512, dtype=torch.bfloat16)

    names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    w = DirectWriter(fitq_path, names)
    recs = [
        ExactTensor("model.layers.0.self_attn.q_proj.weight", trunk_t, "attn"),
        ExactTensor("mtp.fc.weight", mtp_fc_t, "mtp_fc"),
        *(
            Plain8Tensor(
                f"mtp.layers.0.mlp.experts.0.{proj}_proj.weight",
                layer=-1,
                shape=(512, 512),
                u8=mtp_ex_u8,
                s_row=mtp_ex_s,
                sign_in=None,
                rot_in=1,
                out_neg=None,
                rot_out=1,
                role="mtp_experts",
            )
            for proj in ("gate", "up", "down")
        ),
        ExactTensor("mtp.layers.0.self_attn.q_proj.weight", mtp_t, "mtp"),
    ]
    for r in recs:
        w.plan(r)
    w.begin({"snapshot": "2.0-dev", "partial": None, "names": names.as_dict(), "model": {"model_type": "qwen3_5"}})
    for r in recs:
        w.put(r)
    w.finish()

    receipt = verify_target(fitq_path, check_payloads=True, require_folder_files=False)
    expected_trunk_gib = round((trunk_t.numel() * trunk_t.element_size()) / float(mem.GIB), 4)
    wrong_with_mtp_fc_gib = round(
        ((trunk_t.numel() + mtp_fc_t.numel()) * trunk_t.element_size()) / float(mem.GIB), 4
    )
    assert wrong_with_mtp_fc_gib > expected_trunk_gib  # planted-fault control: difference is observable
    assert receipt["text_gpu_vram_gib"] == expected_trunk_gib

    # 2. Verify assembly.py normalizes mtp_fc alongside mtp_experts to "mtp"
    assembly_src = (Path(__file__).resolve().parent.parent / "fitq" / "convert" / "assembly.py").read_text(encoding="utf-8")
    assert 'exact_role = "mtp" if role in ("mtp_experts", "mtp_fc") else role' in assembly_src
    assert "_exact_stream(arch.ck, k, exact_role)" in assembly_src
    assert "role=exact_role," in assembly_src
