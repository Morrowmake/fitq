# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive unit tests & planted-fault RED controls for Tier 1-2 bit-exact converter speedups:
  - T2.2: fitq/convert/hout.py _Rows backed by streamio.RowReader / RowWriter (no memmap/msync)
  - T1.4b: fitq/convert/hout.py single-forward VRAM-bounded seg_bwd (bit-exact torch.equal)
  - T1.6: fitq/budget/auto_sensitivity.py zero-duplicate stand-in, attention-skip, prefetch, shared clean cache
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

from fitq.budget import auto_sensitivity, automap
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
    from fitq.convert.arch import Qwen35Arch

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


# ------------------------------------------------------------------------------------------------- T1.6: auto_sensitivity
def _make_dense_safetensors_headers(mdir: Path, n_layers: int = 4, D: int = 32, I: int = 64, V: int = 64,
                                    loop: tuple[int, int, int] | None = None) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "hidden_size": D,
        "intermediate_size": I,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": V,
        "tie_word_embeddings": False,
    }
    if loop is not None:
        cfg["loop_start"], cfg["loop_end"], cfg["loop_passes"] = loop
    (mdir / "config.json").write_text(json.dumps(cfg))
    sd = {
        "model.embed_tokens.weight": torch.zeros(V, D, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(V, D, dtype=torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        sd[p + "self_attn.q_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "self_attn.k_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "self_attn.v_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "self_attn.o_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "mlp.gate_proj.weight"] = torch.zeros(I, D, dtype=torch.bfloat16)
        sd[p + "mlp.up_proj.weight"] = torch.zeros(I, D, dtype=torch.bfloat16)
        sd[p + "mlp.down_proj.weight"] = torch.zeros(D, I, dtype=torch.bfloat16)
    from safetensors.torch import save_file
    save_file(sd, str(mdir / "model.safetensors"))


class _RealAttnMod(nn.Module):
    def __init__(self, D: int, counter: list[int]):
        super().__init__()
        self.q_proj = nn.Linear(D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)
        self.v_proj = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)
        self._counter = counter

    def forward(self, x: torch.Tensor):
        self._counter[0] += 1
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x)) * 0.05, None


class _RealMlpMod(nn.Module):
    def __init__(self, D: int, I: int):
        super().__init__()
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, x: torch.Tensor):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)) * 0.05


class _RealDecoderLayer(nn.Module):
    def __init__(self, l_idx: int, D: int, I: int, attn_counter: list[int], *, swap_order: bool = False):
        super().__init__()
        torch.manual_seed(200 + l_idx)
        self.self_attn = _RealAttnMod(D, attn_counter)
        self.mlp = _RealMlpMod(D, I)
        self.swap_order = swap_order

    def forward(self, x: torch.Tensor):
        if self.swap_order:
            m = self.mlp(x)
            a, _ = self.self_attn(x + m)
            return x + m + a
        a, _ = self.self_attn(x)
        h = x + a
        return h + self.mlp(h)


def _make_fake_arch(n_layers: int = 4, D: int = 32, I: int = 64, V: int = 64,
                    sched: list[tuple[int, int]] | None = None, swap_order: bool = False):
    attn_calls = [0]
    read_calls = []
    build_calls = []
    raw_hits = [0]

    class _Arch:
        def __init__(self):
            torch.manual_seed(17)
            self._emb = nn.Embedding(V, D)
            self._head = torch.randn(V, D) * 0.2
            self._templates = [_RealDecoderLayer(l, D, I, attn_calls, swap_order=swap_order) for l in range(n_layers)]
            self.schedule = sched if sched is not None else [(l, 0) for l in range(n_layers)]
            self.layer_types = ["full_attention"] * n_layers
            self.read_pool = None

        def embed(self, ids):
            return self._emb(ids)

        def read_layer(self, l: int, pool=None):
            read_calls.append(l)
            return {k: v.detach().clone() for k, v in self._templates[l].state_dict().items()}

        def build_layer(self, l: int, raw: dict | None = None):
            build_calls.append(l)
            mod = _RealDecoderLayer(l, D, I, attn_calls, swap_order=swap_order)
            if raw is not None:
                raw_hits[0] += 1
                mod.load_state_dict(raw)
            else:
                mod.load_state_dict(self._templates[l].state_dict())
            return mod

        def layer_prefix(self, l: int):
            return f"model.layers.{l}."

        def run_layer(self, mod, l, x, ids, app: int | None = None):
            return mod(x)

        def final(self, x):
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def head_weight(self):
            return self._head

        def logits(self, h, W):
            return h @ W.T

    return _Arch, attn_calls, read_calls, build_calls, raw_hits


def test_t16_auto_sensitivity_zero_dup_attn_skip_prefetch_and_clean_cache(tmp_path, monkeypatch):
    """T1.6: Proves (1) zero duplicate _rotated_standin_detail per layer, (2) 100% bit-exact attention-skip
    for MLP probes + planted order-swap control, (3) background prefetch via read_layer/build_layer(l, raw),
    and (4) 100% identical multi-shard merge with shared clean_cache_dir + planted signature-mismatch RED control."""
    import fitq.convert.arch as conv_arch

    mdir = tmp_path / "m_t16"
    _make_dense_safetensors_headers(mdir, n_layers=4, D=32, I=64, V=64)
    tdir = tmp_path / "t_t16"
    tdir.mkdir()
    torch.save(torch.randint(0, 64, (4, 8), dtype=torch.long), tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 8, "row_domains": ["code", "code", "chat", "chat"]}))

    # 1) Measure optimized run (with zero-dup standin + attn-skip + prefetch)
    ArchCls, attn_fast, read_fast, build_fast, raw_fast = _make_fake_arch(4)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls())

    standin_calls = [0]
    orig_standin = auto_sensitivity._rotated_standin_detail

    def _count_standin(*a, **k):
        standin_calls[0] += 1
        return orig_standin(*a, **k)

    monkeypatch.setattr(auto_sensitivity, "_rotated_standin_detail", _count_standin)
    res_fast = auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "out_fast", device="cpu", max_rows=4, max_tokens=8)
    doc_fast = res_fast["document"]

    # Default 2pt-fp32: 4 layers x 7 params x 2 probe points (lo+hi, 1x each, NEVER 2x!) + 2 lm_head = 58 exact calls!
    assert standin_calls[0] == 58, f"expected 58 standin calls (2pt 1x/param/pt + 2 head), got {standin_calls[0]}"
    # Prefetcher called read_layer and fed raw to build_layer for layers 1, 2, 3!
    assert raw_fast[0] >= 3 and len(read_fast) >= 3, (raw_fast, read_fast)
    assert build_fast == [0, 1, 2, 3]

    # 2) Compare against attention-skip DISABLED: must be 100% IDENTICAL, and attn calls strictly fewer with skip!
    ArchCls2, attn_noskip, _, _, _ = _make_fake_arch(4)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchCls2())
    orig_memo_init = auto_sensitivity._AttnMemo.__init__

    def _disabled_memo(self, *a, **k):
        orig_memo_init(self, *a, **k)
        self.eligible = False

    monkeypatch.setattr(auto_sensitivity._AttnMemo, "__init__", _disabled_memo)
    res_noskip = auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "out_noskip", device="cpu", max_rows=4, max_tokens=8)
    monkeypatch.setattr(auto_sensitivity._AttnMemo, "__init__", orig_memo_init)
    assert res_noskip["document"] == doc_fast, "attention-skip changed sensitivity.json!"
    # 4 layers x 2 probe points x (2 pure-MLP unit probes + 1 MLP sublayer anchor probe) = 24 attention forward passes skipped!
    assert attn_noskip[0] - attn_fast[0] == 24, f"expected 24 skipped attn passes, got {attn_noskip[0]} - {attn_fast[0]}"

    # 3) Planted control for _AttnMemo: swapped MLP->Attn order must NOT skip (eligible=True, but trace rejects!)
    ArchSwap, attn_swap, _, _, _ = _make_fake_arch(4, swap_order=True)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchSwap())
    res_swap = auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "out_swap", device="cpu", max_rows=4, max_tokens=8)
    assert len(res_swap["document"]["units"]) == 17  # 4*4 units + head (q/k/v grouped? no: 4*4=16+1)
    assert attn_swap[0] == attn_noskip[0], f"swapped layer should skip 0 attn passes, got {attn_swap[0]} vs {attn_noskip[0]}"

    # 4) Multi-shard shared clean_cache_dir (non-looped): 100% identical to 1-shard baseline & skips layers!
    cc_dir = tmp_path / "clean_cache_nonloop"
    ArchS0, _, _, build_s0, _ = _make_fake_arch(4)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchS0())
    auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "sh0", device="cpu", max_rows=4, max_tokens=8, shard="0/2", clean_cache_dir=cc_dir)
    assert (cc_dir / "clean_meta.json").is_file()

    ArchS1, attn_s1, _, build_s1, _ = _make_fake_arch(4)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchS1())
    auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "sh1", device="cpu", max_rows=4, max_tokens=8, shard="1/2", clean_cache_dir=cc_dir)
    res_merged = auto_sensitivity.merge_shards([tmp_path / "sh0", tmp_path / "sh1"], tmp_path / "merged_nl")
    assert res_merged["document"] == doc_fast, "clean_cache sharded merge differs from 1-shard baseline!"

    # Planted-fault RED controls for clean_cache_dir:
    # (a) mismatched max_tokens -> AutoSensitivityError
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="signature mismatch"):
        auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "sh_bad_tok", device="cpu", max_rows=4, max_tokens=4, shard="1/2", clean_cache_dir=cc_dir)
    # (b) truncated activation file -> AutoSensitivityError
    cc_bad = tmp_path / "clean_cache_trunc"
    import shutil
    shutil.copytree(cc_dir, cc_bad)
    (cc_bad / "h001.bin").write_bytes(b"\x00" * 4)
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="size"):
        auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "sh_bad_bin", device="cpu", max_rows=4, max_tokens=8, shard="1/2", clean_cache_dir=cc_bad)

    # 5) Looped model: zero-dup standin + attention-skip + looped raw-layer cache (read_layer <= 1x per unique layer!)
    #    + shared clean_cache_dir skips ENTIRE clean pass on shard 1!
    loop_sched = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0)]
    ArchLRef, _, read_lref, build_lref, _ = _make_fake_arch(4, sched=loop_sched)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchLRef())
    res_lref = auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "l_ref", device="cpu", max_rows=4, max_tokens=8)
    assert len(build_lref) >= 10, f"expected >= 10 looped layer builds, got {build_lref}"
    assert sorted(read_lref) == [0, 1, 2, 3], f"expected read_layer called ONCE per unique layer, got {read_lref}"

    cc_loop = tmp_path / "clean_cache_loop"
    ArchLS0, _, _, build_ls0, _ = _make_fake_arch(4, sched=loop_sched)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchLS0())
    auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "l_s0", device="cpu", max_rows=4, max_tokens=8, shard="0/2", clean_cache_dir=cc_loop)

    ArchLS1, _, _, build_ls1, _ = _make_fake_arch(4, sched=loop_sched)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchLS1())
    auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp_path / "l_s1", device="cpu", max_rows=4, max_tokens=8, shard="1/2", clean_cache_dir=cc_loop)
    res_lmerged = auto_sensitivity.merge_shards([tmp_path / "l_s0", tmp_path / "l_s1"], tmp_path / "l_merged")
    assert res_lmerged["document"] == res_lref["document"], "looped clean_cache merge differs from baseline!"
    # Shard 1 skipped all 6 clean-pass builds (vs shard 0 which ran them to populate the cache)
    assert len(build_ls1) <= len(build_ls0) - 4, f"looped shard 1 did not skip clean pass: s1={build_ls1} vs s0={build_ls0}"

    # 6) Regression check for _same_device("cuda", "cuda:0") so VRAM caches always match & clone without aliasing!
    assert auto_sensitivity._same_device(torch.device("cuda"), torch.device("cuda:0"))
    assert auto_sensitivity._same_device(torch.device("cuda:0"), torch.device("cuda"))
    assert not auto_sensitivity._same_device(torch.device("cuda:0"), torch.device("cuda:1"))
    assert not auto_sensitivity._same_device(torch.device("cpu"), torch.device("cuda:0"))


def test_auto_sensitivity_sublayer_isolation_and_direct_kl_cap():
    """Verify sublayer-separated anchor map KL eliminates cross-sublayer RMS dilution (e.g. 33x GDN spike
    starving experts), caps chaotic non-additive L0/L1 direct_kl saturation, and closes hybrid anchor gaps."""
    # 1) Hybrid 40-layer 3:1 GDN:full_attention regime anchor max-gap guard
    regimes = [f"trunk:{'full_attention' if (l % 4 == 3) else 'linear_attention'}" for l in range(40)]
    anchors = auto_sensitivity._select_anchor_layers(40, regimes=regimes)
    fa_anc = sorted(l for l in anchors if l % 4 == 3)
    assert fa_anc[0] == 3 and fa_anc[-1] == 39
    max_fa_gap = max(b - a for a, b in zip(fa_anc, fa_anc[1:]))
    assert max_fa_gap <= 8, f"full_attention anchors have >8 layer blind spot: {fa_anc}"

    # 2) Cross-sublayer 33x RMS dilution immunity + chaotic direct_kl saturation cap
    n_layers = 6
    units_meta = []
    unit_iso = {}
    layer_iso = {}
    for l in range(n_layers):
        units_meta.append({"uid": f"L{l}.linear_attn.in_proj_qkv", "layer": l, "role": "linear_attn"})
        units_meta.append({"uid": f"L{l}.experts.down", "layer": l, "role": "experts"})
        units_meta.append({"uid": f"L{l}.experts.gate_up", "layer": l, "role": "experts"})
        # Plant a 33x linear_attn RMS spike ONLY at L3 while experts have identical iso_sq across L2/L3/L4!
        la_iso = 3.3e-3 if l == 3 else 1.0e-4
        ex_iso = 5.0e-5
        unit_iso[f"L{l}.linear_attn.in_proj_qkv"] = [la_iso, 0.00115]
        unit_iso[f"L{l}.experts.down"] = [ex_iso, 0.00115]
        unit_iso[f"L{l}.experts.gate_up"] = [ex_iso, 0.00115]
        layer_iso[l] = la_iso + 2 * ex_iso

    map_kl = {0: 0.06, 1: 0.05, 5: 0.02}
    sub_map_kl = {
        "attn": {0: 0.04, 1: 0.03, 5: 0.01},
        "mlp": {0: 0.02, 1: 0.02, 5: 0.01},
    }
    # Chaotic saturation at L0: every single unit's direct_kl hits 0.05 (sum=0.10 > mlp map_kl 0.02)
    # Linear regime at L1: direct_kl sums to 0.015 <= mlp map_kl 0.02 (must stay untouched!)
    direct_kl = {
        "L0.linear_attn.in_proj_qkv": 0.05,
        "L0.experts.down": 0.05,
        "L0.experts.gate_up": 0.05,
        "L1.linear_attn.in_proj_qkv": 0.025,
        "L1.experts.down": 0.008,
        "L1.experts.gate_up": 0.007,
    }

    from fitq.budget import probe_math

    # Control (OLD single-gain without sublayer maps): L3 experts get crushed >10x vs L2/L4!
    res_old, _ = probe_math._resolve_probe_kls_for_domain(
        units_meta=units_meta, n_layers=n_layers, layer_regimes=None,
        d_iso=unit_iso, d_l_iso=layer_iso, d_map_kl=map_kl,
        d_sub_raw={}, d_direct_raw=direct_kl,
        group_names=("attn", "mlp"), group_fn=probe_math._sublayer_of_uid, default_mse=0.00115,
    )
    assert res_old["L3.experts.down"][0] < 0.15 * res_old["L2.experts.down"][0]

    # Fixed (with sublayer_map_kl): L3 experts stay smoothly between L2 and L4 (zero 33x dilution)!
    res_new, _ = probe_math._resolve_probe_kls_for_domain(
        units_meta=units_meta, n_layers=n_layers, layer_regimes=None,
        d_iso=unit_iso, d_l_iso=layer_iso, d_map_kl=map_kl,
        d_sub_raw=sub_map_kl, d_direct_raw=direct_kl,
        group_names=("attn", "mlp"), group_fn=probe_math._sublayer_of_uid, default_mse=0.00115,
    )
    l2_e = res_new["L2.experts.down"][0]
    l3_e = res_new["L3.experts.down"][0]
    l4_e = res_new["L4.experts.down"][0]
    assert l4_e <= l3_e <= l2_e, f"L3 expert should interpolate smoothly between L2 and L4: {l2_e}, {l3_e}, {l4_e}"
    # Chaotic L0 direct_kl capped to mlp sublayer map_kl (0.02 total -> 0.01 each), while linear L1 stays exact!
    assert abs(res_new["L0.experts.down"][0] + res_new["L0.experts.gate_up"][0] - 0.02) < 1e-6
    assert abs(res_new["L1.experts.down"][0] - 0.008) < 1e-6
    assert abs(res_new["L1.experts.gate_up"][0] - 0.007) < 1e-6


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

    def _rand_s_row(n: int):
        return (0.01 + 0.02 * torch.rand(n, generator=g)).half()

    def _rand_neg(n: int):
        return torch.randint(0, 2, (n,), generator=g).bool()

    def _packed(name, layer, code, N, K, sign_in=None, rot_in=1, rot_out=1, role="mlp"):
        cc = _cc(code)
        return PackedTensor(
            name=name, layer=layer, shape=(N, K), code=cc.describe(), states=_rand_states(cc, N, K),
            s_row=_rand_s_row(N), sign_in=sign_in, rot_in=rot_in,
            out_neg=_rand_neg(N) if rot_out > 1 else None, rot_out=rot_out, role=role,
        )

    def _plain(name, layer, N, K, sign_in=None, rot_in=1, rot_out=1, role="head"):
        return Plain8Tensor(
            name=name, layer=layer, shape=(N, K), u8=torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8),
            s_row=_rand_s_row(N), sign_in=sign_in, rot_in=rot_in,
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
        s = _rand_s_row(R)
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
        _packed(P + "0.self_attn.q_proj.weight", 0, "t3", 48, D, "L0.in.self_attn.q_proj", 64, 16, "attn"),
        _packed(P + "0.self_attn.k_proj.weight", 0, "t3", 32, D, "L0.in.self_attn.q_proj", 64, 32, "attn"),
        _packed(P + "0.self_attn.v_proj.weight", 0, "t4", 32, D, "L0.in.self_attn.q_proj", 64, 1, "attn"),
        _packed(P + "0.mlp.gate_proj.weight", 0, "t4", I, D, "L0.in.mlp.gate_proj", 32, 32),
        _packed(P + "0.mlp.up_proj.weight", 0, "t3", I, D, "L0.in.mlp.gate_proj", 32, 16),
        _packed(P + "0.mlp.down_proj.weight", 0, "t4", D, I, "L0.in.mlp.down_proj", 32, 64),
        _packed(P + "0.linear_attn.in_proj_qkv.weight", 0, "t3", 32, D, None, 1, 1, "deltanet"),
        _packed(P + "1.mlp.experts.0.gate_up", 1, "t3", 2 * I, D, "L1.in.mlp.experts.gate_up", 64, 64, "expert"),
        _packed(P + "1.mlp.experts.1.gate_up", 1, "t3", 2 * I, D, "L1.in.mlp.experts.gate_up", 64, 32, "expert"),
        _packed(P + "1.mlp.experts.0.down", 1, "t3", D, I, "L1.in.mlp.experts.0.down", 16, 64, "expert"),
        _packed(P + "1.mlp.experts.1.down", 1, "t3", D, I, "L1.in.mlp.experts.1.down", 32, 16, "expert"),
        _plain("lm_head.weight", -1, 80, D, "HEAD.in.lm_head", 64, 1),
        _plain(P + "1.self_attn.o_proj.weight", 1, 32, D, None, 1, 16, "attn"),
        _table("model.language_model.embed_tokens.weight", "int8row", 40, 24),
        _table(P + "1.ple.ngram.shard_0.weight", "int8row", 24, 48),
        _table(P + "1.ple.ngram.shard_1.weight", "packedrow", 8, 416, "t4"),
        _table(P + "1.ple.ngram.shard_2.weight", "packedrow", 8, 160, "t4"),
        _table(P + "1.ple.ngram.shard_3.weight", "packedrow", 4, 256, "t4"),
        _table(P + "1.ple.ngram.shard_4.weight", "packedrow", 6, 512, "t4"),
        SignVector("MTP.in.mlp.experts.gate_up", _rand_neg(D), 64),
        SignVector("MTP.in.mlp.experts.0.down", _rand_neg(I), 32),
        SignVector("MTP.in.mlp.experts.1.down", _rand_neg(I), 32),
        _packed("mtp.layers.0.mlp.experts.0.gate_up", -1, "t3", 2 * I, D, "MTP.in.mlp.experts.gate_up", 64, 64, "expert"),
        _packed("mtp.layers.0.mlp.experts.1.gate_up", -1, "t3", 2 * I, D, "MTP.in.mlp.experts.gate_up", 64, 64, "expert"),
        _packed("mtp.layers.0.mlp.experts.0.down", -1, "t3", D, I, "MTP.in.mlp.experts.0.down", 32, 64, "expert"),
        _packed("mtp.layers.0.mlp.experts.1.down", -1, "t3", D, I, "MTP.in.mlp.experts.1.down", 32, 64, "expert"),
        _plain("mtp.fc.weight", -1, 32, D, None, 1, 1, "mtp"),
        ExactTensor(P + "0.input_layernorm.weight", torch.randn(D, generator=g).bfloat16(), "norm"),
        ExactTensor(P + "1.mlp.gate.weight", torch.randn(2, D, generator=g).bfloat16(), "router"),
        ExactTensor(P + "0.linear_attn.A_log", torch.randn(3, generator=g), "exact"),
        ExactTensor("mtp.hash", torch.tensor([3, -5, 1 << 40]), "exact"),
        ExactTensor("flag", torch.tensor(True), "exact"),
    ]
    meta = dict(
        snapshot="1.0", names=hx.NAMES_01.as_dict(), code="t3", bits=3, keep=128, unit=0.02089974470436573,
        centre=32347 / 256, end_rule="constrained", kernel="auto", seeds={"rotation": 7}, rotation={"rht": True},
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

    ref_path = tmp_path / "ref.fitq"
    w_ref = hx.DirectWriter(ref_path)
    with hx.WritePool(w_ref, u_sources, procs=2, threads=1) as pool:
        pool.plan(lambda _names: main_recs)
        w_ref.begin(dict(meta))
        pool.put(lambda _names: main_recs)
    info_ref = w_ref.finish()
    ref_bytes = ref_path.read_bytes()
    ref_sha = hashlib.sha256(ref_bytes).hexdigest()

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
    p1_path = tmp_path / "pre_pool1.fitq"
    with monkeypatch.context() as mp:
        mp.setattr(hx, "load_source", _track_load)
        mp.setattr(hx_writer, "load_source", _track_load)
        mp.setattr(hx, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_split_rings", _forbid_pack)
        w1 = hx.DirectWriter(p1_path)
        with hx.WritePool(w1, p_sources, procs=1, threads=1) as pool:
            pool.plan(lambda _names: pre_main)
            assert load_calls[0] == 0, f"plan() touched payload files {load_calls[0]} times (expected 0)!"
            assert all(s["meta_only"] for s in pool.stats["plan"]), pool.stats["plan"]
            w1.begin(dict(meta))
            pool.put(lambda _names: pre_main)
            assert load_calls[0] == len(p_sources), f"put() should load each source once, got {load_calls[0]}"
        info1 = w1.finish()
    assert hashlib.sha256(p1_path.read_bytes()).hexdigest() == ref_sha
    assert info1["signature"] == info_ref["signature"]

    # 4) WritePool with procs=2 (spawned workers), verify_prepacked=True AND verify_prepacked=False, and Writer spool!
    for procs, vpre in ((2, True), (2, False)):
        pp = tmp_path / f"pre_pool{procs}_v{int(vpre)}.fitq"
        wp = hx.DirectWriter(pp, verify_prepacked=vpre)
        with hx.WritePool(wp, p_sources, procs=procs, threads=1) as pool:
            pool.plan(lambda _names: pre_main)
            assert all(s["meta_only"] for s in pool.stats["plan"])
            wp.begin(dict(meta))
            pool.put(lambda _names: pre_main)
        wp.finish()
        assert hashlib.sha256(pp.read_bytes()).hexdigest() == ref_sha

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
    ns_path = tmp_path / "pre_noside.fitq"
    with monkeypatch.context() as mp:
        mp.setattr(hx, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_rings", _forbid_pack)
        mp.setattr(hx, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_header, "check_and_pack_split_rings", _forbid_pack)
        mp.setattr(hx_writer, "check_and_pack_split_rings", _forbid_pack)
        wns = hx.DirectWriter(ns_path)
        with hx.WritePool(wns, ns_sources, procs=1, threads=1) as pool:
            pool.plan(lambda _names: pre_main)
            wns.begin(dict(meta))
            pool.put(lambda _names: pre_main)
        wns.finish()
    assert hashlib.sha256(ns_path.read_bytes()).hexdigest() == ref_sha

    # Writer (spool) equivalence on PrepackedRecords
    sp_path = tmp_path / "pre_spool.fitq"
    all_pre = [hx.pack_record(r) for r in recs]
    hx.write(sp_path, all_pre, dict(meta), spool_dir=tmp_path)
    assert hashlib.sha256(sp_path.read_bytes()).hexdigest() == ref_sha

    # 5) Planted-fault RED controls
    # (a) Flip 1 byte in a PrepackedRecord payload between plan() and put() -> MUST fail with planned sha256!
    bad_dir = tmp_path / "bad_flip"
    import shutil
    shutil.copytree(pre_dir, bad_dir)
    bad_sources = [bad_dir / p.name for p in p_sources]
    wb = hx.DirectWriter(tmp_path / "bad_flip.fitq")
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
    assert not (tmp_path / "bad_flip.fitq").exists()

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


# ------------------------------------------------------------------------------------------------- Split MoE routing, warnings, RAM/VRAM guards
def test_auto_route_rows_scaling_and_resolve():
    """auto_route_rows scales cleanly across dense & MoE configs and _resolve_route_rows refuses bad values."""
    # Dense (0 or 1 expert) -> base_rows
    assert auto_sensitivity.auto_route_rows(0, 0) == 32
    assert auto_sensitivity.auto_route_rows(1, 1) == 32
    # Small/medium MoE -> stays at base_rows=32
    assert auto_sensitivity.auto_route_rows(8, 2) == 32
    assert auto_sensitivity.auto_route_rows(128, 8) == 32
    # Large MoE -> scales to target >= 2048 mean routed tokens/expert at 1024 seq_len, capped at 256
    assert auto_sensitivity.auto_route_rows(256, 8) == 64
    assert auto_sensitivity.auto_route_rows(512, 10) == 103
    assert auto_sensitivity.auto_route_rows(2048, 4) == 256
    # Custom base_rows / cap
    assert auto_sensitivity.auto_route_rows(256, 8, base_rows=16, cap=48) == 48

    # _resolve_route_rows
    assert auto_sensitivity._resolve_route_rows("auto", base_rows=32, n_experts=256, top_k=8) == 64
    assert auto_sensitivity._resolve_route_rows(None, base_rows=32, n_experts=512, top_k=10) == 103
    assert auto_sensitivity._resolve_route_rows("auto", base_rows=32, n_experts=0, top_k=0) == 32
    assert auto_sensitivity._resolve_route_rows(48, base_rows=32, n_experts=128, top_k=8) == 48
    assert auto_sensitivity._resolve_route_rows("96", base_rows=32, n_experts=128, top_k=8) == 96

    # Planted RED controls: non-positive / non-integer / bool
    for bad in (0, -4, "0", "-1", "bogus", True):
        with pytest.raises(auto_sensitivity.AutoSensitivityError):
            auto_sensitivity._resolve_route_rows(bad, base_rows=32, n_experts=64, top_k=8)


def _make_moe_safetensors_headers(
    mdir: Path, n_layers: int = 3, D: int = 32, I: int = 32, V: int = 64, n_experts: int = 4, top_k: int = 2,
) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": D,
        "intermediate_size": I,
        "moe_intermediate_size": I,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": V,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "tie_word_embeddings": False,
    }
    (mdir / "config.json").write_text(json.dumps(cfg))
    sd = {
        "model.embed_tokens.weight": torch.zeros(V, D, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(V, D, dtype=torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        sd[p + "self_attn.q_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "self_attn.k_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "self_attn.v_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "self_attn.o_proj.weight"] = torch.zeros(D, D, dtype=torch.bfloat16)
        sd[p + "mlp.gate.weight"] = torch.zeros(n_experts, D, dtype=torch.bfloat16)
        sd[p + "mlp.experts.gate_up_proj"] = torch.zeros(n_experts, 2 * I, D, dtype=torch.bfloat16)
        sd[p + "mlp.experts.down_proj"] = torch.zeros(n_experts, D, I, dtype=torch.bfloat16)
    from safetensors.torch import save_file
    save_file(sd, str(mdir / "model.safetensors"))


class _RealMoEExpertsMod(nn.Module):
    def __init__(self, E: int, D: int, I: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(E, D, I) * 0.05)

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        # x: [B, S, D], top_k_index: [B, S, K], top_k_weights: [B, S, K]
        B, S, D = x.shape
        E, two_I, _ = self.gate_up_proj.shape
        I = two_I // 2
        out = torch.zeros_like(x)
        flat_x = x.reshape(-1, D)
        flat_idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        flat_w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        flat_out = out.reshape(-1, D)
        for e in range(E):
            mask = flat_idx == e
            if not bool(mask.any()):
                continue
            tok_pos, k_pos = torch.where(mask)
            xe = flat_x[tok_pos]
            gu = xe @ self.gate_up_proj[e].T
            g, u = gu[:, :I], gu[:, I:]
            ye = (F.silu(g) * u) @ self.down_proj[e].T
            flat_out.index_add_(0, tok_pos, ye * flat_w[tok_pos, k_pos].unsqueeze(-1))
        return out * 0.05


class _RealMoEMlpMod(nn.Module):
    def __init__(self, E: int, D: int, I: int, top_k: int):
        super().__init__()
        self.gate = nn.Linear(D, E, bias=False)
        self.experts = _RealMoEExpertsMod(E, D, I)
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gate(x)
        vals, idx = torch.topk(logits, k=self.top_k, dim=-1)
        w = F.softmax(vals, dim=-1)
        return self.experts(x, idx, w)


class _RealMoEDecoderLayer(nn.Module):
    def __init__(self, l_idx: int, E: int, D: int, I: int, top_k: int, attn_counter: list[int]):
        super().__init__()
        torch.manual_seed(400 + l_idx)
        self.self_attn = _RealAttnMod(D, attn_counter)
        self.mlp = _RealMoEMlpMod(E, D, I, top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.self_attn(x)
        h = x + a
        return h + self.mlp(h)


def _make_fake_moe_arch(
    n_layers: int = 3, E: int = 4, D: int = 32, I: int = 32, V: int = 64, top_k: int = 2,
    sched: list[tuple[int, int]] | None = None, use_history: bool = False,
):
    attn_calls = [0]
    build_calls: list[int] = []
    hist_max_keys = [0]

    class _MoEArch:
        def __init__(self):
            torch.manual_seed(31)
            self._emb = nn.Embedding(V, D)
            self._head = torch.randn(V, D) * 0.2
            self._templates = [_RealMoEDecoderLayer(l, E, D, I, top_k, attn_calls) for l in range(n_layers)]
            self.schedule = sched if sched is not None else [(l, 0) for l in range(n_layers)]
            self.layer_types = ["full_attention"] * n_layers
            self.read_pool = None

        def embed(self, ids):
            return self._emb(ids)

        def read_layer(self, l: int, pool=None):
            return {k: v.detach().clone() for k, v in self._templates[l].state_dict().items()}

        def build_layer(self, l: int, raw: dict | None = None):
            build_calls.append(l)
            mod = _RealMoEDecoderLayer(l, E, D, I, top_k, attn_calls)
            mod.load_state_dict(raw if raw is not None else self._templates[l].state_dict())
            return mod

        def layer_prefix(self, l: int):
            return f"model.layers.{l}."

        def experts(self, mod):
            return mod.mlp.experts

        def router(self, mod):
            return mod.mlp.gate

        def run_layer(self, mod, l, x, ids, app: int | None = None):
            return mod(x)

        def final(self, x):
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def head_weight(self):
            return self._head

        def logits(self, h, W):
            return h @ W.T

    if use_history:
        class _HistMoEArch(_MoEArch):
            def history_refs(self, app_idx: int):
                refs = [app_idx]
                if app_idx >= 2:
                    refs.append(app_idx - 2)
                return {"h": refs}

            def history_pack(self, app_idx: int, sub: dict[int, torch.Tensor]):
                hist_max_keys[0] = max(hist_max_keys[0], len(sub))
                cur = sub[app_idx]
                if app_idx >= 2 and (app_idx - 2) in sub:
                    return cur + 0.05 * sub[app_idx - 2]
                return cur

            def history_out(self, y: torch.Tensor):
                return y

        return _HistMoEArch, build_calls, hist_max_keys

    return _MoEArch, build_calls, hist_max_keys


def test_split_moe_routing_pass_bit_exact_kl_exact_routes_and_zero_extra_spill(tmp_path, monkeypatch):
    """Split MoE routing (max_rows=4, route_rows=8) produces:
    (1) 100% bit-exact KL curves vs (max_rows=4, route_rows=4),
    (2) 100% exact route_counts match vs single 8-row clean pass (with planted double-count / missing-row guards),
    (3) zero extra hNNN.bin files written in clean_cache,
    (4) works on looped has_history MoE too, and refuses mismatched route_rows clean_cache signature."""
    import fitq.convert.arch as conv_arch

    mdir = tmp_path / "m_moe"
    _make_moe_safetensors_headers(mdir, n_layers=3, D=32, I=32, V=64, n_experts=4, top_k=2)
    tdir = tmp_path / "t_moe"
    tdir.mkdir()
    g = torch.Generator().manual_seed(77)
    torch.save(torch.randint(0, 64, (8, 8), generator=g, dtype=torch.long), tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(json.dumps({
        "rows": 8,
        "seq_len": 8,
        "row_categories": ["code", "code", "code", "code", "chat", "chat", "chat", "chat"],
    }))

    # 1) Baseline KL (max_rows=4, route_rows=4)
    ArchBase, _, _ = _make_fake_moe_arch(n_layers=3, E=4, D=32, I=32, V=64, top_k=2)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchBase())
    res_4_4 = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_4_4", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
    )
    doc_4_4 = res_4_4["document"]

    # 2) Full 8-row clean reference (max_rows=8, route_rows=8)
    Arch8, _, _ = _make_fake_moe_arch(n_layers=3, E=4, D=32, I=32, V=64, top_k=2)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: Arch8())
    res_8_8 = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_8_8", device="cpu", max_rows=8, max_tokens=8, route_rows=8,
    )
    doc_8_8 = res_8_8["document"]

    # 3) Split pass (max_rows=4, route_rows=8) WITH clean_cache_dir to verify zero extra hNNN.bin files!
    cc_dir = tmp_path / "cc_split"
    ArchSplit, build_split, _ = _make_fake_moe_arch(n_layers=3, E=4, D=32, I=32, V=64, top_k=2)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchSplit())
    res_4_8 = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_4_8", device="cpu", max_rows=4, max_tokens=8, route_rows=8,
        clean_cache_dir=cc_dir,
    )
    doc_4_8 = res_4_8["document"]

    # (a) KL curves, layer_gains, domain_units, expert_errors are 100% BIT-IDENTICAL to (4, 4)!
    assert doc_4_8["units"] == doc_4_4["units"]
    assert doc_4_8["layer_gains"] == doc_4_4["layer_gains"]
    assert doc_4_8["domain_units"] == doc_4_4["domain_units"]
    assert doc_4_8["expert_errors"] == doc_4_4["expert_errors"]
    assert doc_4_8["rows"] == 4 and doc_4_8["route_rows"] == 8
    assert doc_4_4["rows"] == 4 and doc_4_4["route_rows"] == 4

    # (b) route_counts match single 8-row pass EXACTLY (no double-counted or missing rows!)
    assert doc_4_8["route_counts"] == doc_8_8["route_counts"]
    # Exact token accounting guard: 8 rows x 8 tokens x top_k=2 = 128 routed hits per layer (64 code + 64 chat)
    for l_key in ("0", "1", "2"):
        assert sum(doc_4_8["route_counts"]["code"][l_key]) == 64
        assert sum(doc_4_8["route_counts"]["chat"][l_key]) == 64
        assert sum(doc_4_4["route_counts"]["code"][l_key]) == 32
        assert sum(doc_4_4["route_counts"]["chat"][l_key]) == 32

    # (c) Zero extra hNNN.bin files written in clean_cache (exact 4 files: h000..h003 + h_final_norm.bin, all 4 rows!)
    h_bins = sorted(p.name for p in cc_dir.glob("h*.bin"))
    assert h_bins == ["h000.bin", "h001.bin", "h002.bin", "h003.bin", "h_final_norm.bin"], h_bins
    cmeta = json.loads((cc_dir / "clean_meta.json").read_text())
    assert cmeta["signature"]["rows"] == 4 and cmeta["signature"]["route_rows"] == 8
    for idx_k in ("0", "1", "2", "3"):
        assert cmeta["entries"][idx_k]["shape"][0] == 4
    # Fused non-looped pass built each layer ONCE (no 2x reload!)
    assert build_split == [0, 1, 2], build_split

    # (d) Planted-fault RED control: clean_cache signature mismatch when route_rows differs!
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="signature mismatch"):
        auto_sensitivity.run_auto_sensitivity(
            mdir, tdir, tmp_path / "out_bad_rr", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
            shard="1/2", clean_cache_dir=cc_dir,
        )

    # (e) Planted-fault RED control: double-count / overlapping extra indices guard in _load_calib_tokens_stratified_plan!
    _, _, kl_i, _, _, ex_i = auto_sensitivity._load_calib_tokens_stratified_plan(tdir, max_rows=4, max_tokens=8, route_rows=8)
    assert len(kl_i) == 4 and len(ex_i) == 4 and set(kl_i).isdisjoint(ex_i) and sorted(kl_i + ex_i) == list(range(8))

    # (f) Looped + has_history MoE: split routing pass matches 8-row clean pass and keeps KL bit-exact!
    loop_sched = [(0, 0), (1, 0), (1, 1), (2, 0)]
    ArchH4, _, _ = _make_fake_moe_arch(n_layers=3, E=4, D=32, I=32, V=64, top_k=2, sched=loop_sched, use_history=True)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchH4())
    res_h44 = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_h44", device="cpu", max_rows=4, max_tokens=8, route_rows=4,
    )
    ArchH8, _, _ = _make_fake_moe_arch(n_layers=3, E=4, D=32, I=32, V=64, top_k=2, sched=loop_sched, use_history=True)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchH8())
    res_h88 = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_h88", device="cpu", max_rows=8, max_tokens=8, route_rows=8,
    )
    cc_loop = tmp_path / "cc_loop_split"
    ArchHS, _, _ = _make_fake_moe_arch(n_layers=3, E=4, D=32, I=32, V=64, top_k=2, sched=loop_sched, use_history=True)
    monkeypatch.setattr(conv_arch, "load_arch", lambda *a, **k: ArchHS())
    res_h48 = auto_sensitivity.run_auto_sensitivity(
        mdir, tdir, tmp_path / "out_h48", device="cpu", max_rows=4, max_tokens=8, route_rows=8,
        clean_cache_dir=cc_loop,
    )
    assert res_h48["document"]["units"] == res_h44["document"]["units"]
    assert res_h48["document"]["route_counts"] == res_h88["document"]["route_counts"]
    assert sorted(p.name for p in cc_loop.glob("h*.bin")) == ["h000.bin", "h001.bin", "h002.bin", "h003.bin", "h004.bin", "h_final_norm.bin"]


def test_cold_expert_coverage_warning_thresholds(capsys):
    """Cold-expert coverage check warns loudly when >5% dead or >15% low-hit, and stays silent when healthy."""
    # 1) Healthy: 2 layers x 20 experts = 40 slots, all >= 20 hits -> silent
    healthy = {
        "code": {"0": [15] * 20, "1": [12] * 20},
        "chat": {"0": [10] * 20, "1": [10] * 20},
    }
    st_ok = auto_sensitivity._check_cold_expert_coverage(healthy, n_layers=2, n_experts=20)
    err_ok = capsys.readouterr().err
    assert st_ok is not None and not st_ok["warned"]
    assert st_ok["zero_hit_count"] == 0 and st_ok["low_hit_count"] == 0
    assert err_ok == ""

    # 2) Dead experts > 5%: 3/40 = 7.5% have 0 hits -> WARNING to stderr with exact counts
    dead_counts = {
        "code": {"0": [0, 0, 0] + [20] * 17, "1": [20] * 20},
        "chat": {"0": [0, 0, 0] + [20] * 17, "1": [20] * 20},
    }
    st_dead = auto_sensitivity._check_cold_expert_coverage(dead_counts, n_layers=2, n_experts=20)
    err_dead = capsys.readouterr().err
    assert st_dead is not None and st_dead["warned"]
    assert st_dead["zero_hit_count"] == 3 and st_dead["low_hit_count"] == 3
    assert "[fitq auto_sensitivity] WARNING:" in err_dead
    assert "3/40" in err_dead and "7.5%" in err_dead

    # 3) Zero dead experts, but >15% low-hit (<16 hits): 7/40 = 17.5% -> WARNING to stderr
    low_counts = {
        "code": {"0": [5] * 7 + [20] * 13, "1": [20] * 20},
        "chat": {"0": [5] * 7 + [20] * 13, "1": [20] * 20},
    }
    st_low = auto_sensitivity._check_cold_expert_coverage(low_counts, n_layers=2, n_experts=20)
    err_low = capsys.readouterr().err
    assert st_low is not None and st_low["warned"]
    assert st_low["zero_hit_count"] == 0 and st_low["low_hit_count"] == 7
    assert "[fitq auto_sensitivity] WARNING:" in err_low
    assert "7/40" in err_low and "17.5%" in err_low


def test_available_host_ram_bytes_cgroup_and_looped_vram_reserve(tmp_path, monkeypatch):
    """_available_host_ram_bytes takes conservative min(MemAvailable, cgroup v2, cgroup v1) and falls back to 8 GiB;
    _looped_vram_reserve_gib returns 24 GiB on >=48 GiB cards and min(18, 0.40 * total) on smaller cards."""
    gib = 1 << 30
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal:       262144000 kB\nMemFree:        100000000 kB\nMemAvailable:   134217728 kB\n")  # 128 GiB
    v2_max = tmp_path / "v2_max"
    v2_cur = tmp_path / "v2_cur"
    v1_lim = tmp_path / "v1_lim"
    v1_use = tmp_path / "v1_use"

    # 1) MemAvailable only (cgroup v2 = "max", no v1) -> 128 GiB
    v2_max.write_text("max\n")
    v2_cur.write_text("1048576\n")
    got_mi = auto_sensitivity._available_host_ram_bytes(
        meminfo_path=mi, cgroup_v2_max=v2_max, cgroup_v2_cur=v2_cur,
        cgroup_v1_lim=v1_lim, cgroup_v1_use=v1_use,
    )
    assert got_mi == 128 * gib

    # 2) cgroup v2 tighter than MemAvailable (20 GiB max - 4 GiB current = 16 GiB < 128 GiB) -> 16 GiB!
    v2_max.write_text(str(20 * gib) + "\n")
    v2_cur.write_text(str(4 * gib) + "\n")
    got_v2 = auto_sensitivity._available_host_ram_bytes(
        meminfo_path=mi, cgroup_v2_max=v2_max, cgroup_v2_cur=v2_cur,
        cgroup_v1_lim=v1_lim, cgroup_v1_use=v1_use,
    )
    assert got_v2 == 16 * gib

    # 3) cgroup v1 tighter still (12 GiB limit - 2 GiB usage = 10 GiB) -> 10 GiB!
    v1_lim.write_text(str(12 * gib) + "\n")
    v1_use.write_text(str(2 * gib) + "\n")
    got_v1 = auto_sensitivity._available_host_ram_bytes(
        meminfo_path=mi, cgroup_v2_max=v2_max, cgroup_v2_cur=v2_cur,
        cgroup_v1_lim=v1_lim, cgroup_v1_use=v1_use,
    )
    assert got_v1 == 10 * gib

    # 4) All unavailable (non-Linux fallback) -> 8 GiB
    got_fb = auto_sensitivity._available_host_ram_bytes(
        meminfo_path=tmp_path / "none1", cgroup_v2_max=tmp_path / "none2", cgroup_v2_cur=tmp_path / "none3",
        cgroup_v1_lim=tmp_path / "none4", cgroup_v1_use=tmp_path / "none5",
    )
    assert got_fb == 8 * gib

    # 5) _looped_vram_reserve_gib across 64 GiB / 48 GiB / 24 GiB / 40 GiB cards
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (50 * gib, 64 * gib))
    assert auto_sensitivity._looped_vram_reserve_gib(torch.device("cuda:0")) == 24.0
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (40 * gib, 48 * gib))
    assert auto_sensitivity._looped_vram_reserve_gib(torch.device("cuda:0")) == 24.0
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (20 * gib, 24 * gib))
    assert abs(auto_sensitivity._looped_vram_reserve_gib(torch.device("cuda:0")) - 9.6) < 1e-6
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (35 * gib, 40 * gib))
    assert abs(auto_sensitivity._looped_vram_reserve_gib(torch.device("cuda:0")) - 16.0) < 1e-6


def test_quantize_quality_max_moe_uses_route_rows_auto_not_rows_64(tmp_path, capsys):
    """fitq quantize --quality max on 128-expert MoE emits --route-rows auto (no legacy --rows 64 hack)."""
    from fitq import quantize

    mdir = tmp_path / "m_moe128"
    _make_moe_safetensors_headers(mdir, n_layers=2, D=32, I=32, V=64, n_experts=128, top_k=8)
    tdir = tmp_path / "calib_pre"
    tdir.mkdir()
    torch.save(torch.randint(0, 64, (8, 16), dtype=torch.long), tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(json.dumps({"rows": 8, "base_rows": 8, "seq_len": 16}))

    rc = quantize.main([
        "--model", str(mdir), "--out", str(tmp_path / "out_moe"), "--text", str(tdir),
        "--bpw", "4.0", "--quality", "max", "--device", "cpu", "--dry-run",
    ])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    sens = next(s for s in plan["stages"] if s["name"] == "sensitivity")
    assert "--rows" not in sens["argv"]
    assert "--route-rows" in sens["argv"]
    assert sens["argv"][sens["argv"].index("--route-rows") + 1] == "auto"

