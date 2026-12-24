# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for per-layer chunked dense ``hout`` carry-file unlinking, 0-bit parity, and mid-chunk crash-resume."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch
from safetensors.torch import save_file

from fitq.convert import hout as fq_hout
from fitq.convert.families import load_arch
from fitq.convert.sources import ids_sha256


def _make_tiny_dense_model(
    root: Path,
    *,
    n_layers: int = 4,
    hidden: int = 32,
    inter: int = 64,
    vocab: int = 128,
    seed: int = 31,
) -> Path:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    mdir = root / f"tiny_qwen3_{n_layers}l_hout"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
    )
    cfg.save_pretrained(mdir)

    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            if v.ndim == 1 and "norm" in k.lower():
                sd[k] = torch.ones(v.shape, dtype=torch.bfloat16).contiguous()
            elif "bias" in k.lower():
                sd[k] = torch.zeros(v.shape, dtype=torch.bfloat16).contiguous()
            else:
                sd[k] = (torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
        else:
            sd[k] = torch.zeros(v.shape, dtype=v.dtype).contiguous()
    save_file(sd, str(mdir / "model.safetensors"))
    return mdir


def _assert_hout_bit_exact(out_a: Path, out_b: Path, n_layers: int) -> None:
    man_a = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    man_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert man_a["files"].keys() == man_b["files"].keys()
    for l in range(n_layers):
        fn = f"layer{l:03d}.pt"
        da = torch.load(out_a / fn, map_location="cpu", weights_only=False)
        db = torch.load(out_b / fn, map_location="cpu", weights_only=False)
        assert set(da["dense"].keys()) == set(db["dense"].keys())
        for k in sorted(da["dense"]):
            assert torch.equal(da["dense"][k], db["dense"][k]), f"H_out mismatch on {fn}:{k}"


def test_chunked_hout_per_layer_carry_unlink_bounds_peak_files_and_mid_chunk_resume(tmp_path: Path, monkeypatch):
    """Per-layer carry unlink keeps peak carry files <= L+1 (vs 2*L), matches unchunked 0-bit, and survives mid-chunk crash."""
    L = 4
    N, S = 6, 16
    mdir = _make_tiny_dense_model(tmp_path, n_layers=L)
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(4, 120, (N, S), generator=g, dtype=torch.int64)
    text_meta = {"text_id": "test_carry_unlink", "ids_sha256": ids_sha256(ids), "rows": N}
    device = (
        "cuda:0"
        if (torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"))
        else "cpu"
    )

    # 1. Unchunked baseline (row_chunk=None -> 1 chunk)
    arch_ref = load_arch(mdir, device=device)
    out_ref = tmp_path / "hout_unchunked"
    fq_hout.build(
        arch_ref, ids, out_ref, seed=11, text=text_meta, work_dir=tmp_path / "work_unchunked",
        experts="off", sums="ieee", log=lambda *_: None,
    )

    # 2. Chunked run (row_chunk=2 -> 3 chunks: k=0, 1, 2) monitoring peak carry files on disk on every save/state write
    out_chunked = tmp_path / "hout_chunked"
    work_chunked = tmp_path / "work_chunked"
    carry_dir = work_chunked / "carry"
    peak_carry = [0]
    seen_chunk1_carry = [False]
    orig_save = fq_hout.atomic_hash_torch_save
    orig_json = fq_hout._atomic_json

    def _record_peak() -> None:
        if carry_dir.is_dir():
            files = list(carry_dir.glob("*.pt"))
            peak_carry[0] = max(peak_carry[0], len(files))
            if any(f.name.startswith("c1_") for f in files):
                seen_chunk1_carry[0] = True

    def _spy_save(obj, path, *a, **kw):
        res = orig_save(obj, path, *a, **kw)
        _record_peak()
        return res

    def _spy_json(path, doc, *a, **kw):
        res = orig_json(path, doc, *a, **kw)
        _record_peak()
        return res

    monkeypatch.setattr(fq_hout, "atomic_hash_torch_save", _spy_save)
    monkeypatch.setattr(fq_hout, "_atomic_json", _spy_json)

    arch_ch = load_arch(mdir, device=device)
    fq_hout.build(
        arch_ch, ids, out_chunked, seed=11, text=text_meta, work_dir=work_chunked,
        experts="off", row_chunk=2, sums="ieee", log=lambda *_: None,
    )

    # Peak simultaneous carry files MUST stay <= L + 1 (never 2 * L = 8!) while exercising multi-chunk carries!
    assert seen_chunk1_carry[0] is True, "expected chunk 1 carry files to be written"
    assert L <= peak_carry[0] <= L + 1, f"expected L ({L}) <= peak carry files <= L+1 ({L + 1}), got {peak_carry[0]}"
    assert not carry_dir.exists() or len(list(carry_dir.glob("*.pt"))) == 0
    _assert_hout_bit_exact(out_ref, out_chunked, L)

    # 3. Mid-chunk crash-resume: interrupt chunk 1 right after half the layers (L=3, 2) commit & unlink c0, then resume!
    monkeypatch.setattr(fq_hout, "atomic_hash_torch_save", orig_save)
    out_res = tmp_path / "hout_resumed"
    work_res = tmp_path / "work_resumed"
    carry_res = work_res / "carry"
    crashed = [False]

    class _MidChunkCrash(RuntimeError):
        pass

    def _crash_halfway_chunk1(path, doc, *a, **kw):
        res = orig_json(path, doc, *a, **kw)
        if (
            not crashed[0]
            and Path(path) == (work_res / "state.json")
            and isinstance(doc, dict)
            and doc.get("chunk") == 1
            and doc.get("phase") == "bwd"
            and doc.get("next") == 1
            and "c0_k0_layer002.pt" not in (doc.get("carry") or {})
        ):
            crashed[0] = True
            raise _MidChunkCrash("injected crash halfway through chunk 1 backward")
        return res

    monkeypatch.setattr(fq_hout, "_atomic_json", _crash_halfway_chunk1)
    arch_c1 = load_arch(mdir, device=device)
    with pytest.raises(_MidChunkCrash):
        fq_hout.build(
            arch_c1, ids, out_res, seed=11, text=text_meta, work_dir=work_res,
            experts="off", row_chunk=2, sums="ieee", log=lambda *_: None,
        )
    assert crashed[0] is True

    # Verify exact mid-chunk disk state: c1_{3,2} present, c0_{3,2} ALREADY unlinked, c0_{1,0} STILL intact!
    on_disk = sorted(p.name for p in carry_res.glob("*.pt"))
    assert on_disk == ["c0_k0_layer000.pt", "c0_k0_layer001.pt", "c1_k0_layer002.pt", "c1_k0_layer003.pt"]
    assert len(on_disk) == L

    # Resume with the exact same arguments -> completes with 0 missing carry files and 0-bit exact H_out!
    monkeypatch.setattr(fq_hout, "_atomic_json", orig_json)
    arch_c2 = load_arch(mdir, device=device)
    fq_hout.build(
        arch_c2, ids, out_res, seed=11, text=text_meta, work_dir=work_res,
        experts="off", row_chunk=2, sums="ieee", log=lambda *_: None,
    )
    _assert_hout_bit_exact(out_ref, out_res, L)


def test_dense_row_threads_ignore_optional_packages(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    arch = load_arch(_make_tiny_dense_model(tmp_path, n_layers=1), device="cpu")
    ids = torch.arange(32).reshape(2, 16)
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule", SimpleNamespace(chunk_gated_delta_rule=pytest.fail))
    fq_hout.build(arch, ids, tmp_path / "rows", row_threads=2, experts="off",
                  text={"text_id": "rows", "ids_sha256": ids_sha256(ids), "rows": 2})
    assert (tmp_path / "rows/layer000.pt").is_file()


def test_backward_segment_released_before_next_load(tmp_path, monkeypatch):
    import weakref

    arch = load_arch(_make_tiny_dense_model(tmp_path), device="cpu")
    ids = torch.arange(32).reshape(2, 16)
    build, release = arch.build_layer, fq_hout.free_cuda_mem
    refs, released = [], []

    def track(layer, *args, **kwargs):
        if len(refs) == 6:
            assert 6 in released
        mod = build(layer, *args, **kwargs)
        refs.append(weakref.ref(mod))
        return mod

    def check(dev, **kwargs):
        release(dev, **kwargs)
        if len(refs) in (6, 8) and len(refs) not in released:
            assert kwargs["min_free_gib"] is None and kwargs["collect_gc"]
            assert all(ref() is None for ref in refs[-2:])
            released.append(len(refs))

    monkeypatch.setattr(arch, "build_layer", track)
    monkeypatch.setattr(fq_hout, "free_cuda_mem", check)
    fq_hout.build(arch, ids, tmp_path / "seg", segment=2, experts="off",
                  text={"text_id": "seg", "ids_sha256": ids_sha256(ids), "rows": 2})
    assert {6, 8} <= set(released)
