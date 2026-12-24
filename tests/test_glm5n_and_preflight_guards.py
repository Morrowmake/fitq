# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & GPU preflight tests for:
  - Issue #3 / fitq #52: ``glm5n`` ``indexed_attention`` mask contract across ``transformers <= 5.25.1``
    (boolean padding mask) and ``>= 5.26.0`` (``create_compression_mask`` integer cumulative counts).
  - Issue #1 Part A: Plan/preflight + ``DirectWriter.begin()`` + ``Writer.close()`` ``--out`` overwrite guard
    (existing ``model.fitq``, orphan ``*.fitq.shard``, single-file target, crash-resume, post-convert resume).
  - Issue #1 Part B: Fast CUDA dev-header preflight probe (``cuda_runtime.h`` + ``cusparse.h``) and
    portable toolchain metadata recording in plans & receipts.
"""
from __future__ import annotations

import json
import os
import struct
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fitq import quantize as fq_quantize
from fitq.convert.families.glm5n import Glm5NextArch
from fitq.convert.runtime import build as cuda_build
from fitq.convert.runtime import preflight as fq_preflight
from fitq.format.container import (
    NAMES_01,
    DirectWriter,
    ExactTensor,
    HxFormatError,
    Writer,
)
from fitq.format.writer import check_no_checkpoint_overwrite, find_existing_checkpoint_files


# ----------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------
def _write_header_safetensors(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {}
    off = 0
    for k, (sh, dt) in tensors.items():
        n = 1
        for d in sh:
            n *= d
        nb = n * (2 if dt in ("BF16", "F16") else 4)
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + nb]}
        off += nb
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_stub_dense(mdir: Path, *, hidden: int = 64, inter: int = 128, vocab: int = 256, n_layers: int = 2) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
    }), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": ([vocab, hidden], "BF16"),
        "model.norm.weight": ([hidden], "BF16"),
        "lm_head.weight": ([vocab, hidden], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = ([hidden], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([hidden], "BF16")
        tensors[p + "self_attn.q_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([hidden // 2, hidden], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([hidden // 2, hidden], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([inter, hidden], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([inter, hidden], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([hidden, inter], "BF16")
    _write_header_safetensors(mdir / "model.safetensors", tensors)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_prebuilt_calib(cdir: Path) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.zeros((4, 32), dtype=torch.long), cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")
    return cdir


def _make_mock_glm5n_arch(mod, layer_cls, *, D: int = 16, hc: int = 4) -> Glm5NextArch:
    arch = object.__new__(Glm5NextArch)
    arch.M = mod
    arch.Layer = layer_cls
    arch.tc = types.SimpleNamespace(
        hidden_size=D,
        hc_mult=hc,
        layer_types=["linear_attention", "indexed_attention"],
    )
    arch.st = types.SimpleNamespace(
        arch={
            "layer_types": {
                "linear_attention": "create_recurrent_attention_mask",
                "indexed_attention": "create_recurrent_attention_mask",
            }
        }
    )
    arch.D = D
    arch.hc = hc
    arch.W = hc * D
    arch.dtype = torch.bfloat16
    arch.dev = "cpu"
    arch.embed_w = torch.zeros(32, D, dtype=torch.bfloat16)
    arch._kw = {}
    return arch


# Exact upstream transformers >= 5.26.0 create_compression_mask + prepare_compression_groups contract
def _upstream_create_compression_mask(config, inputs_embeds, attention_mask, cache=None, **kwargs):
    batch_size, query_length = inputs_embeds.shape[:2]
    positions = torch.arange(-query_length, 1, device=inputs_embeds.device) + query_length
    if attention_mask is None:
        return positions.expand(batch_size, -1).contiguous()
    prefix = F.pad(attention_mask.to(device=inputs_embeds.device).cumsum(-1, dtype=torch.long), (1, 0))
    return torch.where(positions < 0, positions, prefix.index_select(1, positions.clamp_min(0)))


def _upstream_prepare_compression_groups(states: torch.Tensor, attention_mask: torch.Tensor, group_size: int, tail=None):
    batch_size, seq_length, dim = states.shape
    device = states.device
    candidate_length = attention_mask.shape[-1] - 1 if attention_mask.ndim == 1 else seq_length
    num_candidates = (candidate_length + group_size - 1) // group_size
    counts = torch.atleast_2d(attention_mask[..., -(seq_length + 1) :])
    past_groups = counts[:, :1] // group_size
    new_groups = counts[:, -1:] // group_size - past_groups
    window = (
        states.new_zeros(batch_size, (num_candidates + 1) * group_size, dim)
        if tail is None
        else F.pad(tail, (0, 0, 0, num_candidates * group_size))
    )
    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0)
    valid = counts.diff(dim=1) > 0
    window.scatter_add_(1, slots[..., None].expand_as(states), states.masked_fill(~valid[..., None], 0))
    groups = window.unflatten(1, (-1, group_size))
    batch_indices = torch.arange(batch_size, device=device)
    new_tail = groups[batch_indices, new_groups.squeeze(1)]
    return groups[:, :-1], new_tail


# ----------------------------------------------------------------------------------------------------
# 1. Issue #3 / #52: glm5n mask contract on transformers <= 5.25.1 AND >= 5.26.0
# ----------------------------------------------------------------------------------------------------
def test_glm5n_mask_contract_legacy_bool_and_526_compression_counts(monkeypatch):
    B, S, D = 2, 8, 16
    states = torch.arange(B * S * D, dtype=torch.float32).reshape(B, S, D)
    ids = torch.arange(B * S, dtype=torch.long).reshape(B, S) % 32
    h_final = torch.zeros(B, S, D, dtype=torch.bfloat16)

    # --- Path A: transformers <= 5.25.1 (only create_recurrent_attention_mask returning None -> bool mask) ---
    class _LegacyLayer:
        def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None,
                    past_key_values=None, prev_topk_indices=None):
            pass

    mod_legacy = types.SimpleNamespace(
        create_recurrent_attention_mask=lambda config, inputs_embeds, attention_mask=None, past_key_values=None: None,
    )
    arch_old = _make_mock_glm5n_arch(mod_legacy, _LegacyLayer, D=D)
    assert arch_old._uses_compression_mask() is False

    kw_old = arch_old.layer_kwargs(B, S)
    m_idx_old = kw_old["indexed_attention"]["attention_mask"]
    m_lin_old = kw_old["linear_attention"]["attention_mask"]
    assert m_idx_old.dtype == torch.bool and tuple(m_idx_old.shape) == (B, S) and bool(m_idx_old.all())
    assert m_lin_old.dtype == torch.bool and tuple(m_lin_old.shape) == (B, S) and bool(m_lin_old.all())
    assert "past_key_values" in kw_old["indexed_attention"]

    seen_mtp_old = []
    arch_old.run_mtp(lambda emb, h, mask: seen_mtp_old.append(mask) or h, h_final, ids)
    assert len(seen_mtp_old) == 1
    assert seen_mtp_old[0].dtype == torch.bool and tuple(seen_mtp_old[0].shape) == (B, S - 1)

    # --- Planted-fault RED control: feeding the legacy bool mask to transformers >= 5.26 prepare_compression_groups ---
    with pytest.raises(NotImplementedError):
        _upstream_prepare_compression_groups(states, m_idx_old, group_size=4)

    # --- Path B: transformers >= 5.26.0 (create_compression_mask + prepare_compression_groups -> int counts) ---
    class _NewLayer:
        def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None,
                    cache=None, prev_topk_indices=None):
            pass

    mod_new = types.SimpleNamespace(
        create_recurrent_attention_mask=lambda config, inputs_embeds, attention_mask=None, cache=None: None,
        create_compression_mask=_upstream_create_compression_mask,
        prepare_compression_groups=_upstream_prepare_compression_groups,
    )
    arch_new = _make_mock_glm5n_arch(mod_new, _NewLayer, D=D)
    assert arch_new._uses_compression_mask() is True

    kw_new = arch_new.layer_kwargs(B, S)
    m_idx_new = kw_new["indexed_attention"]["attention_mask"]
    m_lin_new = kw_new["linear_attention"]["attention_mask"]
    want_counts = torch.arange(0, S + 1, dtype=torch.long).unsqueeze(0).expand(B, -1)
    assert m_idx_new.dtype == torch.long and torch.equal(m_idx_new, want_counts)
    assert m_lin_new.dtype == torch.bool and tuple(m_lin_new.shape) == (B, S) and bool(m_lin_new.all())
    assert "cache" in kw_new["indexed_attention"] and "past_key_values" not in kw_new["indexed_attention"]

    groups, tail = _upstream_prepare_compression_groups(states, m_idx_new, group_size=4)
    assert tuple(groups.shape) == (B, 2, 4, D)
    assert torch.equal(groups.reshape(B, S, D), states)
    assert torch.equal(tail, torch.zeros(B, 4, D))

    # MTP drafting layer on transformers >= 5.26 must ALSO receive integer cumulative counts for S-1 shifted tokens!
    seen_mtp_new = []
    arch_new.run_mtp(lambda emb, h, mask: seen_mtp_new.append(mask) or h, h_final, ids)
    assert len(seen_mtp_new) == 1
    mtp_mask = seen_mtp_new[0]
    want_mtp_counts = torch.arange(0, S, dtype=torch.long).unsqueeze(0).expand(B, -1)
    assert mtp_mask.dtype == torch.long and torch.equal(mtp_mask, want_mtp_counts)
    g_mtp, t_mtp = _upstream_prepare_compression_groups(states[:, :-1], mtp_mask, group_size=4)
    assert tuple(g_mtp.shape) == (B, 2, 4, D)
    assert torch.equal(g_mtp[:, 0], states[:, :4])
    assert torch.equal(t_mtp[:, :3], states[:, 4:7])

    # --- Path C: module defines prepare_compression_groups even if create_compression_mask is absent ---
    mod_fallback = types.SimpleNamespace(
        create_recurrent_attention_mask=lambda config, inputs_embeds, attention_mask=None, cache=None: None,
        prepare_compression_groups=_upstream_prepare_compression_groups,
    )
    arch_fb = _make_mock_glm5n_arch(mod_fallback, _NewLayer, D=D)
    monkeypatch.setattr(arch_fb, "_resolve_compression_mask_fn", lambda: None)
    m_fb = arch_fb.layer_kwargs(B, S)["indexed_attention"]["attention_mask"]
    assert m_fb.dtype == torch.long and torch.equal(m_fb, want_counts)


# ----------------------------------------------------------------------------------------------------
# 2. Issue #1 Part A: --out overwrite guard (preflight, dry-run, crash-resume, DirectWriter, Writer)
# ----------------------------------------------------------------------------------------------------
def test_out_overwrite_guard_preflight_dry_run_resume_and_writers(tmp_path: Path, capsys):
    mdir = _make_stub_dense(tmp_path / "m")
    cdir = _make_prebuilt_calib(tmp_path / "c")

    def _make_args(out_p: Path, work_p: Path, *, dry_run: bool = False):
        argv = [
            str(mdir), str(out_p), "--bpw", "4.0", "--fast-conversion",
            "--calib", str(cdir), "--work", str(work_p), "--device", "cpu", "--yes",
        ]
        if dry_run:
            argv.append("--dry-run")
        return argv

    # Case 1: Existing out/model.fitq -> refused at preflight, dry-run, AND main BEFORE creating work/pipeline_state.json
    out1 = tmp_path / "out_existing_model"
    work1 = tmp_path / "work1"
    out1.mkdir()
    (out1 / "model.fitq").write_bytes(b"existing-checkpoint")
    a1 = fq_quantize.parser().parse_args(_make_args(out1, work1))
    p1 = fq_quantize.build_plan(a1)
    with pytest.raises(fq_quantize.QuantizeError, match=r"model\.fitq.*Pick a new --out"):
        fq_quantize._preflight_checks(p1, a1)
    capsys.readouterr()
    assert fq_quantize.main(_make_args(out1, work1, dry_run=True)) == 2
    assert "model.fitq" in capsys.readouterr().err
    assert fq_quantize.main(_make_args(out1, work1, dry_run=False)) == 2
    assert not (work1 / "pipeline_state.json").exists(), "preflight must refuse before touching --work"

    # Case 2: Orphan *.fitq.shard (no model.fitq) -> refused at preflight & dry-run
    out2 = tmp_path / "out_orphan_shard"
    work2 = tmp_path / "work2"
    out2.mkdir()
    (out2 / "model.0002-of-0004.fitq.shard").write_bytes(b"orphan-shard")
    a2 = fq_quantize.parser().parse_args(_make_args(out2, work2))
    p2 = fq_quantize.build_plan(a2)
    with pytest.raises(fq_quantize.QuantizeError, match=r"model\.0002-of-0004\.fitq\.shard"):
        fq_quantize._preflight_checks(p2, a2)
    assert fq_quantize.main(_make_args(out2, work2, dry_run=True)) == 2

    # Case 3: Single-file target out/custom.fitq (plus sibling unrelated shard ignored)
    sf_dir = tmp_path / "single_dir"
    sf_dir.mkdir()
    target_sf = sf_dir / "custom.fitq"
    (sf_dir / "other.0001-of-0002.fitq.shard").write_bytes(b"unrelated")
    assert find_existing_checkpoint_files(target_sf) == []
    target_sf.write_bytes(b"existing-single-file")
    assert find_existing_checkpoint_files(target_sf) == [target_sf]
    with pytest.raises(HxFormatError, match=r"refusing to overwrite.*custom\.fitq"):
        check_no_checkpoint_overwrite(target_sf)

    # Case 4: Legitimate crash-resume (matching --work + only unfinished .partial files in --out) -> PASSES!
    out4 = tmp_path / "out_resume"
    work4 = tmp_path / "work4"
    out4.mkdir()
    work4.mkdir()
    (out4 / "model.fitq.partial").write_bytes(b"partial-header")
    (out4 / "model.0001-of-0002.fitq.shard.partial").write_bytes(b"partial-shard")
    a4 = fq_quantize.parser().parse_args(_make_args(out4, work4))
    p4 = fq_quantize.build_plan(a4)
    (work4 / "pipeline_state.json").write_text(json.dumps({
        "format": fq_quantize.PIPELINE_STATE_FORMAT,
        "signature": fq_quantize.plan_signature(p4),
        "stages": {"convert": {"state": "running", "rc": None}, "verify": {"state": "pending", "rc": None}},
    }), encoding="utf-8")
    fq_quantize._preflight_checks(p4, a4)
    capsys.readouterr()
    assert fq_quantize.main(_make_args(out4, work4, dry_run=True)) == 0
    dry_doc = json.loads(capsys.readouterr().out)
    assert "toolchain" in dry_doc

    # Case 5: Post-convert resume (matching signature & convert=done) -> PASSES even when model.fitq exists;
    # mismatched signature -> REFUSED!
    (out4 / "model.fitq").write_bytes(b"finished-model")
    (work4 / "pipeline_state.json").write_text(json.dumps({
        "format": fq_quantize.PIPELINE_STATE_FORMAT,
        "signature": fq_quantize.plan_signature(p4),
        "stages": {"convert": {"state": "done", "rc": 0}, "verify": {"state": "failed", "rc": 2}},
    }), encoding="utf-8")
    fq_quantize._preflight_checks(p4, a4)
    (work4 / "pipeline_state.json").write_text(json.dumps({
        "format": fq_quantize.PIPELINE_STATE_FORMAT,
        "signature": "0" * 64,
        "stages": {"convert": {"state": "done", "rc": 0}},
    }), encoding="utf-8")
    with pytest.raises(fq_quantize.QuantizeError, match="refusing to overwrite"):
        fq_quantize._preflight_checks(p4, a4)

    # Case 6: DirectWriter.begin() refuses BEFORE opening/creating any .partial files (both existing manifest & orphan shard)
    rec = ExactTensor(name="model.norm.weight", tensor=torch.ones(16, dtype=torch.bfloat16), role="norms")
    meta_v2 = {"snapshot": "2.0-dev", "partial": None, "names": NAMES_01.as_dict()}

    dw_dir = tmp_path / "dw_clash"
    dw_dir.mkdir()
    (dw_dir / "model-00003-of-00005.safetensors").write_bytes(b"old-orphan")
    dw = DirectWriter(dw_dir, NAMES_01, shard_bytes=4096)
    dw.plan(rec)
    with pytest.raises(HxFormatError, match=r"refusing to overwrite.*model-00003-of-00005\.safetensors"):
        dw.begin(meta_v2)
    assert not (dw_dir / "fitq_manifest.json.partial").exists(), "DirectWriter.begin() must refuse before creating .partial"
    assert not list(dw_dir.glob("*.partial"))
    dw.abort()

    # Case 7: Writer.close() refuses BEFORE writing .partial files and leaves existing files intact
    wr_dir = tmp_path / "wr_clash"
    wr_dir.mkdir()
    orig_bytes = b"do-not-touch"
    (wr_dir / "fitq_manifest.json").write_bytes(orig_bytes)
    wr = Writer(wr_dir, tmp_path / "sp_wr", names=NAMES_01)
    wr.add(rec)
    with pytest.raises(HxFormatError, match=r"refusing to overwrite.*fitq_manifest\.json"):
        wr.close(meta_v2)
    assert (wr_dir / "fitq_manifest.json").read_bytes() == orig_bytes
    assert not (wr_dir / "fitq_manifest.json.partial").exists()
    wr.abort()


# ----------------------------------------------------------------------------------------------------
# 3. Issue #1 Part B: Fast CUDA dev-header preflight probe + toolchain metadata
# ----------------------------------------------------------------------------------------------------
def test_cuda_dev_header_preflight_probe_and_toolchain_metadata(tmp_path: Path, monkeypatch):
    # Ensure clean env for deterministic header scanning
    monkeypatch.delenv("CPATH", raising=False)
    monkeypatch.delenv("CPLUS_INCLUDE_PATH", raising=False)
    monkeypatch.setattr(cuda_build, "is_hip", lambda: False)
    monkeypatch.setattr(fq_preflight, "_torch_cuda_include_paths", lambda: [])

    # 1. Empty include dirs -> RED missing cuda_runtime.h & cusparse.h
    empty_cuda = tmp_path / "cuda_empty"
    (empty_cuda / "bin").mkdir(parents=True)
    (empty_cuda / "include").mkdir(parents=True)
    nvcc_stub = empty_cuda / "bin" / "nvcc"
    nvcc_stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setattr(cuda_build, "cuda_home", lambda: str(empty_cuda))
    with pytest.raises(RuntimeError, match=r"missing CUDA development header.*cusparse\.h"):
        fq_preflight.check_cuda_dev_headers(cuda_home_path=str(empty_cuda))
    with pytest.raises(RuntimeError, match=r"cusparse\.h"):
        fq_preflight.check_cuda_preflight(run_nvcc_probe=False)

    # 2. Partial CUDA install (cuda_runtime.h present, cusparse.h missing — exact Issue #1 production crash!) -> RED
    (empty_cuda / "include" / "cuda_runtime.h").write_text("/* stub */\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"missing CUDA development header\(s\): cusparse\.h"):
        fq_preflight.check_cuda_dev_headers(cuda_home_path=str(empty_cuda))

    # Also verify _preflight_checks surfaces missing cusparse.h as QuantizeError
    mdir = _make_stub_dense(tmp_path / "m")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out_cuda = tmp_path / "out_cuda"
    a_cuda = fq_quantize.parser().parse_args([
        str(mdir), str(out_cuda), "--bpw", "4.0", "--fast-conversion",
        "--calib", str(cdir), "--device", "cuda", "--gpus", "0", "--dry-run",
    ])
    monkeypatch.setattr(fq_quantize, "parse_gpus", lambda _spec: ["0"])
    monkeypatch.setattr(fq_quantize, "_query_nvidia_smi_gpus", lambda: {"0": ("Mock GPU", (8, 0))})
    p_cuda = fq_quantize.build_plan(a_cuda)
    with pytest.raises(fq_quantize.QuantizeError, match=r"preflight failed:.*cusparse\.h"):
        fq_quantize._preflight_checks(p_cuda, a_cuda)

    # 3. CPATH supplying cusparse.h -> PASS
    extra_inc = tmp_path / "extra_inc"
    extra_inc.mkdir()
    (extra_inc / "cusparse.h").write_text("/* stub */\n", encoding="utf-8")
    monkeypatch.setenv("CPATH", str(extra_inc))
    found = fq_preflight.check_cuda_dev_headers(cuda_home_path=str(empty_cuda))
    assert Path(found["cuda_runtime.h"]).is_file()
    assert Path(found["cusparse.h"]).resolve() == (extra_inc / "cusparse.h").resolve()
    tc = fq_preflight.check_cuda_preflight(plan=p_cuda, run_nvcc_probe=False)
    assert tc["torch"] == torch.__version__
    assert tc["torch_cuda"] == torch.version.cuda
    assert tc["numpy"] == np.__version__
    assert tc["nvcc"] is not None

    # 4. Plan carries toolchain metadata cleanly
    assert p_cuda["toolchain"]["torch"] == torch.__version__
    assert p_cuda["toolchain"]["torch_cuda"] == torch.version.cuda
    assert p_cuda["toolchain"]["numpy"] == np.__version__


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_real_cuda_dev_header_and_nvcc_preflight_under_2s():
    t0 = time.monotonic()
    found = fq_preflight.check_cuda_dev_headers()
    tc = fq_preflight.check_cuda_preflight(plan={"fitq_format": "2.0-dev"}, selected_arch=None, run_nvcc_probe=True)
    dt = time.monotonic() - t0
    assert Path(found["cuda_runtime.h"]).is_file()
    assert Path(found["cusparse.h"]).is_file()
    assert tc["torch"] == torch.__version__
    assert tc["torch_cuda"] == torch.version.cuda
    assert tc["numpy"] == np.__version__
    assert tc["nvcc"] is not None
    assert dt < 2.0, f"CUDA preflight probe took {dt:.2f}s (expected < 2.0s)"
