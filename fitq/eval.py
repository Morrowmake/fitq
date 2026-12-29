# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Held-out quality evaluation for FITQ checkpoints (``fitq eval``).

Compares a quantized FITQ 2.0 model folder (``fitq_manifest.json`` + ``.safetensors``) against its
original Hugging Face checkpoint on held-out text, streaming one decoder layer at a
time so arbitrarily large dense or MoE models can be evaluated on a single GPU.

Reported metrics (exact fp32 logits over next-token predictions):
  - Forward KL divergence D_KL(P_orig || P_quant): token-weighted mean, equal-row macro mean, p95, p99, max (nats/token)
  - Reverse KL divergence D_KL(P_quant || P_orig): token-weighted mean, equal-row macro mean, p95, p99, max (nats/token)
  - Top-1 and top-5 argmax agreement vs. the original model
  - High-confidence flip rate (original top-1 probability >= 0.90 and argmax changed)
  - Next-token perplexity (original, quantized, and delta)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.a8 import (
    a8_block_size_for as _a8_block_size_for,
    a8_matmul_hilo as _a8_matmul_hilo,
    clear_a8_memo as _clear_a8_memo,
    quantize_activation_a8,
    rescale_a8_activation as _rescale_a8_activation,
)
from fitq.convert.runtime.compat import disable_matmul_tf32
from fitq.convert.runner import (
    LayerPrefetcher,
    arch_schedule_info,
    free_cuda_mem,
    free_vram_bytes as _free_vram_bytes,
    loop_cache_budget_bytes as _loop_cache_budget_bytes,
    module_bytes as _module_bytes,
    parse_byte_size as _parse_byte_size,
    ple_ctx as _ple_ctx,
)
from fitq.eval_multisuite import (
    HiddenStateSpillStore as _HiddenStateSpillStore,
    MULTISUITE_REPORT_FORMAT,
    MULTISUITE_SHARD_PLAN_FORMAT,
    compute_hidden_ram_budget_bytes as _compute_hidden_ram_budget_bytes,
    evaluate_suites,
    format_multisuite_report,
    parse_suite_specs,
    prepare_eval_suite as _prepare_eval_suite,
    run_multisuite_shard_worker as _run_multisuite_shard_worker,
)
from fitq.format.container import HxFile, resolve_weights_path
from fitq.format.hadamard import RHT
from fitq.eval_ref_cache import (
    EvalRefCache,
    prepare_pass_ref_cache as _prepare_pass_ref_cache,
    resolve_ref_cache as _resolve_ref_cache,
    save_pass_ref_cache as _save_pass_ref_cache,
)
from fitq.eval_shards import (
    OOM_PASS2_WARNING,
    arch_has_history as _arch_has_history,
    extract_flip_records as _extract_flip_records,
    parse_eval_gpus,
    resolve_single_gpu_device as _resolve_single_gpu_device,
    run_eval_shard_worker as _run_eval_shard_worker,
    run_sharded_eval as _run_sharded_eval,
    write_flips_jsonl as _write_flips_jsonl,
)
from fitq.eval_text import (
    KL_MASK_MODES,
    LOW_DOMAIN_TOKENS,
    SCORE_TOKEN_MODES,
    EvalError,
    _attach_tag_summaries,
    _check_calib_overlap,
    _combined_trimmed_sha256,
    _load_eval_tokens,
    _trim_tokens,
    build_eval_parser,
    build_kl_mask_summary,
    check_calib_doc_overlap as _check_calib_doc_overlap,
    compute_token_diagnostics,
    format_eval_report,
    resolve_eval_mask_modes,
    split_mixed_length_eval_tensors,
)
from fitq.eval_weights import (
    _hidden_buffer, _write_hidden, _teacher_head, _original_tables,
    _apply_hx_layer, _collect_hx_embed_norm_overrides, _collect_hx_final_overrides,
    _decode_packed_batch_tensors, _hx_host_tables_ctx, _input_rht, _layer_quant_table_names,
    _unrotate_weight_batch, _weight_in_rotated, _with_module_overrides,
    build_eval_layer as _build_eval_layer,
    configure_eval_offload_budget as _configure_eval_offload_budget,
    make_eval_layer_skip_fn as _make_eval_layer_skip_fn,
    resolve_eval_orig_head as _resolve_eval_orig_head,
    restore_eval_offload_budget as _restore_eval_offload_budget,
    run_offloaded_moe_superbatched_layer as _run_offloaded_moe_superbatched_layer,
)
from fitq.plan import PlanError, resolve_model_dir
from fitq.text.ingest import (
    DEFAULT_EVAL_DOMAIN_WEIGHTS,
    IngestError,
    StructuredDoc,
    _fingerprint_sources,
    _load_plan_structured_documents,
    _load_tokenizer,
    default_eval_source,
    parse_text_specs,
)
from fitq.text.schema import (
    DEFAULT_HC_THRESHOLD,
    hc_threshold_for_sub_domain,
    stratified_row_indices,
)

ACTIVATION_ROUTES = ("a8", "a16")
DEFAULT_EVAL_SEQ_LEN = 4096
DEFAULT_LONG_EVAL_SEQ_LEN = 16384
DEFAULT_EVAL_ROWS = 72
DEFAULT_LONG_EVAL_ROWS = 12
FULL_EVAL_PER_SUB_DOMAIN = 20
LONG_EVAL_SUB_DOMAINS: tuple[str, ...] = (
    "long_agentic_swe",
    "long_code_trees",
    "long_papers_qa",
    "long_papers",
    "long_qa_synthesis",
)
STANDARD_EVAL_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "multilingual",
    "stem",
    "structured",
    "raw_anchor",
)
EVAL_PRESETS: dict[str, int] = {
    "full": 288,  # All bundled v5 default_eval docs (266 @ 4K + 22 @ 16K)
}
_POSITION_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-2K", 0, 2048),
    ("2K-8K", 2048, 8192),
    ("8K-16K", 8192, 16384),
    ("16K-32K", 16384, 32768),
    ("32K-64K", 32768, 65536),
    ("64K+", 65536, 1 << 60),
)


def _is_bundled_default_eval(text_specs: list[str]) -> bool:
    """Return True iff ``text_specs`` resolves to the bundled default evaluation corpus."""
    if len(text_specs) != 1:
        return False
    def_ev = default_eval_source()
    if def_ev is None:
        return False
    spec = str(text_specs[0]).strip()
    if "=" in spec and not Path(spec).exists():
        return False
    try:
        return Path(spec).resolve() == Path(def_ev).resolve()
    except OSError:
        return False


def resolve_eval_rows(rows: int | None, preset: str | None) -> int:
    """Resolve evaluation row count from explicit ``--rows`` or ``--full`` / preset (mutually exclusive)."""
    if preset is not None:
        p_key = str(preset).strip().lower()
        if p_key not in EVAL_PRESETS:
            raise EvalError(
                f"Unsupported eval preset {preset!r}: expected one of {tuple(EVAL_PRESETS.keys())}"
            )
        if rows is not None:
            raise EvalError(
                f"Cannot combine --full with explicit --rows {rows}; specify one or the other."
            )
        return int(EVAL_PRESETS[p_key])
    eff_rows = DEFAULT_EVAL_ROWS if rows is None else int(rows)
    if eff_rows < 1:
        raise EvalError(f"--rows must be >= 1, got {eff_rows}")
    return eff_rows


def _kish_eff_n(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum(w^2)`` over positive row token counts."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[w > 0]
    if w.size == 0:
        return 0.0
    s = float(w.sum())
    sq = float(np.dot(w, w))
    return (s * s) / sq if sq > 0.0 else 0.0


def _effective_batch_size(
    batch_size: int | None,
    seq_len: int,
    *,
    device: torch.device | None = None,
    arch=None,
) -> int:
    """Resolve layer forward batch size: explicit positive int, or deterministic single-document (1)."""
    _ = (seq_len, device, arch)
    if batch_size is not None and int(batch_size) > 0:
        return int(batch_size)
    return 1


def _run_final(arch, h_slice: torch.Tensor, *, chunk_tokens: int = 4096) -> torch.Tensor:
    """Run ``arch.final(h_slice)``, chunking along tokens for long sequences on history-carrying models."""
    s = int(h_slice.shape[1])
    if _arch_has_history(arch) and s >= 8192 and chunk_tokens > 0:
        parts = [arch.final(h_slice[:, t0 : min(s, t0 + chunk_tokens)]) for t0 in range(0, s, chunk_tokens)]
        return torch.cat(parts, dim=1)
    return arch.final(h_slice)


def _maybe_clear_cuda(dev: torch.device, *, min_free_gib: float = 8.0) -> None:
    free_cuda_mem(dev, min_free_gib=min_free_gib)


def _run_batched_embed(
    arch,
    ids: torch.Tensor,
    batch_size: int,
    *,
    row_lens: list[int] | None = None,
    store_dev: torch.device | str = "cpu",
) -> torch.Tensor:
    out: torch.Tensor | None = None
    n, s_max = int(ids.shape[0]), int(ids.shape[1])
    dst = torch.device(store_dev)
    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        b_len = min(s_max, max(row_lens[i:j])) if row_lens is not None else s_max
        yb = arch.embed(ids[i:j, :b_len])
        if yb.device != dst:
            yb = yb.to(dst)
        if out is None:
            out = _hidden_buffer(n, s_max, yb, dst, row_lens)
        out[i:j, :b_len].copy_(yb)
        del yb
    assert out is not None
    return out


def _run_batched_layer(
    arch,
    layer,
    layer_idx: int,
    h_buf: torch.Tensor,
    ids: torch.Tensor,
    batch_size: int,
    *,
    app: int | None,
    takes_app: bool,
    row_lens: list[int] | None = None,
    on_bs_reduce: Callable[[int], None] | None = None,
) -> torch.Tensor:
    """Run ``layer`` over hidden states (GPU-resident when VRAM allows, else CPU) in batches, trimming
    each batch to its max valid row length, updating in-place when shape/dtype match, and automatically
    halving batch size or spilling storage to CPU on CUDA OOM."""
    n, s_max = int(h_buf.shape[0]), int(h_buf.shape[1])
    store_dev = h_buf.device
    out: torch.Tensor | None = None
    cur_bs = max(1, int(batch_size))
    sb_out = _run_offloaded_moe_superbatched_layer(
        arch, layer, layer_idx, h_buf, ids, cur_bs,
        app=app, takes_app=takes_app, row_lens=row_lens,
    )
    if sb_out is not None:
        return sb_out
    i = 0
    while i < n:
        j = min(n, i + cur_bs)
        b_len = min(s_max, max(row_lens[i:j])) if row_lens is not None else s_max
        xb = h_buf[i:j, :b_len] if store_dev == arch.dev else h_buf[i:j, :b_len].to(arch.dev)
        ib = ids[i:j, :b_len]
        try:
            if takes_app:
                yb = arch.run_layer(layer, layer_idx, xb, ib, app=app)
            else:
                yb = arch.run_layer(layer, layer_idx, xb, ib)
        except torch.cuda.OutOfMemoryError:
            del xb
            if cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                if on_bs_reduce is not None:
                    on_bs_reduce(cur_bs)
                torch.cuda.empty_cache()
                continue
            if store_dev.type != "cpu":
                same_buf = out is h_buf
                h_buf = h_buf.to("cpu")
                if out is not None:
                    out = h_buf if same_buf else out.to("cpu")
                store_dev = torch.device("cpu")
                torch.cuda.empty_cache()
                continue
            raise
        del xb
        if out is None:
            if yb.shape[2:] == h_buf.shape[2:] and yb.dtype == h_buf.dtype:
                out = h_buf
            else:
                try:
                    out = _hidden_buffer(n, s_max, yb, store_dev, row_lens)
                except torch.cuda.OutOfMemoryError:
                    store_dev = torch.device("cpu")
                    torch.cuda.empty_cache()
                    out = _hidden_buffer(n, s_max, yb, store_dev, row_lens)
        _write_hidden(arch, layer_idx, app, out[i:j, :b_len], yb, out is h_buf and batch_size == 1)
        del yb
        i = j
    assert out is not None
    return out


def _finite_logits(logits: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    # CPU aminmax propagates NaNs and checks both infinities without a full-size mask.
    if (logits.device.type == "cpu" and logits.is_contiguous() and logits.numel() >= 16384
            and logits.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
        low, high = torch.aminmax(logits.detach(), dim=dim)
        return torch.isfinite(low) & torch.isfinite(high)
    return torch.isfinite(logits).all(dim=dim)


def _compute_logit_tensors(
    orig_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    hc_threshold: float = DEFAULT_HC_THRESHOLD,
    return_top1_prob: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute per-token metric tensors on-device (zero per-chunk GPU->CPU syncs).

    Computes both forward KL ``D_KL(P || Q)`` and exact full-vocab reverse KL
    ``D_KL(Q || P)`` from the same ``log_p`` / ``log_q`` tensors with zero extra forward passes.
    When ``mask`` (1D bool ``[T]``) is provided, masked-out positions (``False``) are zeroed and
    excluded from finiteness/non-negativity checks so padded or non-scored tokens cannot corrupt metrics.
    When ``return_top1_prob=True``, appends the original top-1 probability tensor as a 10th element.
    """
    if orig_logits.shape != quant_logits.shape:
        raise EvalError(f"Logit shape mismatch: orig {tuple(orig_logits.shape)} != quant {tuple(quant_logits.shape)}")
    if orig_logits.dim() != 2 or orig_logits.shape[0] == 0:
        raise EvalError(f"Expected non-empty 2D logits [T, V], got {tuple(orig_logits.shape)}")

    m_dev: torch.Tensor | None = None
    if mask is not None:
        m_dev = mask.to(device=orig_logits.device, dtype=torch.bool).reshape(-1)
        if m_dev.shape[0] != orig_logits.shape[0]:
            raise EvalError(f"Mask length {m_dev.shape[0]} != logit rows {orig_logits.shape[0]}")

    if m_dev is not None:
        fin_row = _finite_logits(orig_logits, dim=-1) & _finite_logits(quant_logits, dim=-1)
        fin_ok = torch.where(m_dev, fin_row, torch.ones_like(fin_row)).all()
    else:
        fin_ok = _finite_logits(orig_logits) & _finite_logits(quant_logits)
    log_p = F.log_softmax(orig_logits.float(), dim=-1)
    log_q = F.log_softmax(quant_logits.float(), dim=-1)
    p = log_p.exp()
    orig_top1_val, orig_top1_idx = p.max(dim=-1)
    if (log_p.requires_grad or log_q.requires_grad or
            not (log_p.is_contiguous() and log_q.is_contiguous())):
        kl_raw = (p * (log_p - log_q)).sum(dim=-1)
        rev_kl_raw = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    else:
        kl_raw = p.mul_(log_p - log_q).sum(dim=-1)
        del p
        rev_kl_raw = log_q.exp().mul_(log_q - log_p).sum(dim=-1)
    if m_dev is not None:
        val_ok = (
            torch.isfinite(kl_raw)
            & torch.isfinite(rev_kl_raw)
            & (kl_raw >= -1e-3)
            & (rev_kl_raw >= -1e-3)
        )
        neg_ok = torch.where(m_dev, val_ok, torch.ones_like(m_dev)).all()
    else:
        neg_ok = (
            torch.isfinite(kl_raw).all()
            & torch.isfinite(rev_kl_raw).all()
            & (kl_raw.min() >= -1e-3)
            & (rev_kl_raw.min() >= -1e-3)
        )
    kl_tok = kl_raw.clamp_min(0.0)
    rev_kl_tok = rev_kl_raw.clamp_min(0.0)

    k5 = min(5, log_q.shape[-1])
    top_values, quant_top5_idx = log_q.topk(k5, dim=-1)
    # Only a unique winner preserves argmax's first-index tie rule.
    # Keep the scalar check off accelerators and amortize it over large CPU chunks.
    if (log_q.device.type == "cpu" and log_q.numel() >= 65536 and k5 >= 2
            and (top_values[:, 0] > top_values[:, 1]).all()):
        quant_top1_idx = quant_top5_idx[:, 0]
    else:
        quant_top1_idx = log_q.argmax(dim=-1)
    top1_hit_tok = orig_top1_idx == quant_top1_idx
    top5_hit_tok = (quant_top5_idx == orig_top1_idx.unsqueeze(-1)).any(dim=-1)

    hc_mask = orig_top1_val >= hc_threshold
    hc_flip_tok = hc_mask & (~top1_hit_tok)

    targets = target_ids.to(device=log_p.device, dtype=torch.long)
    nll_orig_tok = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll_quant_tok = -log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    if m_dev is not None:
        z_f = torch.zeros_like(kl_tok)
        kl_tok = torch.where(m_dev, kl_tok, z_f)
        rev_kl_tok = torch.where(m_dev, rev_kl_tok, z_f)
        top1_hit_tok = top1_hit_tok & m_dev
        top5_hit_tok = top5_hit_tok & m_dev
        hc_mask = hc_mask & m_dev
        hc_flip_tok = hc_flip_tok & m_dev
        nll_orig_tok = torch.where(m_dev, nll_orig_tok, z_f)
        nll_quant_tok = torch.where(m_dev, nll_quant_tok, z_f)
        orig_top1_val = torch.where(m_dev, orig_top1_val, z_f)

    metrics = (kl_tok, rev_kl_tok, top1_hit_tok, top5_hit_tok, hc_mask, hc_flip_tok,
               nll_orig_tok, nll_quant_tok, fin_ok & neg_ok)
    return metrics + (orig_top1_val,) if return_top1_prob else metrics


def compute_logit_metrics(
    orig_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    hc_threshold: float = 0.90,
) -> dict:
    """Compute exact fp32 next-token forward/reverse KL, top-1/top-5 match, high-confidence flips, and NLL sums."""
    if orig_logits.shape != quant_logits.shape:
        raise EvalError(f"Logit shape mismatch: orig {tuple(orig_logits.shape)} != quant {tuple(quant_logits.shape)}")
    if orig_logits.dim() != 2 or orig_logits.shape[0] == 0:
        raise EvalError(f"Expected non-empty 2D logits [T, V], got {tuple(orig_logits.shape)}")
    if not bool(_finite_logits(orig_logits)):
        raise EvalError("Non-finite (NaN/Inf) logits produced by original model")
    if not bool(_finite_logits(quant_logits)):
        raise EvalError("Non-finite (NaN/Inf) logits produced by quantized model")

    kl_t, rkl_t, t1_t, t5_t, hcm_t, hcf_t, no_t, nq_t, ok = _compute_logit_tensors(
        orig_logits, quant_logits, target_ids, hc_threshold=hc_threshold
    )
    if not bool(ok.item()):
        raise EvalError("Unexpected negative or non-finite KL divergence")

    kl_np, rev_kl_np = kl_t.detach().cpu().numpy().astype(np.float64), rkl_t.detach().cpu().numpy().astype(np.float64)
    top1_np, top5_np = t1_t.detach().cpu().numpy().astype(np.bool_), t5_t.detach().cpu().numpy().astype(np.bool_)
    hc_mask_np, hc_flip_np = hcm_t.detach().cpu().numpy().astype(np.bool_), hcf_t.detach().cpu().numpy().astype(np.bool_)
    nll_o_np, nll_q_np = no_t.detach().cpu().numpy().astype(np.float64), nq_t.detach().cpu().numpy().astype(np.float64)
    return {
        "kl_per_token": kl_np, "rev_kl_per_token": rev_kl_np,
        "top1_per_token": top1_np, "top5_per_token": top5_np,
        "hc_mask_per_token": hc_mask_np, "hc_flip_per_token": hc_flip_np,
        "nll_orig_per_token": nll_o_np, "nll_quant_per_token": nll_q_np,
        "n_tokens": int(orig_logits.shape[0]),
        "top1_hits": int(top1_np.sum()), "top5_hits": int(top5_np.sum()),
        "hc_total": int(hc_mask_np.sum()), "hc_flips": int(hc_flip_np.sum()),
        "nll_orig_sum": float(nll_o_np.sum()), "nll_quant_sum": float(nll_q_np.sum()),
    }


def _summarize_token_slice(
    kl: np.ndarray,
    top1: np.ndarray,
    top5: np.ndarray,
    hc_mask: np.ndarray,
    hc_flip: np.ndarray,
    nll_orig: np.ndarray,
    nll_quant: np.ndarray,
    *,
    rev_kl: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    hc_threshold: float = 0.90,
) -> dict:
    """Summarize exact distribution metrics over any 1D or 2D slice of per-token arrays."""
    def _flat(arr: np.ndarray) -> np.ndarray:
        f = arr.reshape(-1)
        return f[m_flat] if m_flat is not None else f

    m_flat = mask.reshape(-1).astype(np.bool_, copy=False) if mask is not None else None
    kl_flat = _flat(kl)
    rev_kl_flat = _flat(rev_kl) if rev_kl is not None else None
    top1_flat, top5_flat = _flat(top1), _flat(top5)
    hc_mask_flat, hc_flip_flat = _flat(hc_mask), _flat(hc_flip)
    nll_o_flat, nll_q_flat = _flat(nll_orig), _flat(nll_quant)
    n_tokens = int(kl_flat.size)
    if n_tokens <= 0:
        raise EvalError("Zero tokens evaluated in metric slice")
    kl_mean, kl_p95, kl_p99, kl_max = float(kl_flat.mean()), float(np.percentile(kl_flat, 95)), float(np.percentile(kl_flat, 99)), float(kl_flat.max())
    top1_hits, top5_hits = int(top1_flat.sum()), int(top5_flat.sum())
    hc_total, hc_flips = int(hc_mask_flat.sum()), int(hc_flip_flat.sum())
    ppl_orig = float(math.exp(min(float(nll_o_flat.sum()) / n_tokens, 80.0)))
    ppl_quant = float(math.exp(min(float(nll_q_flat.sum()) / n_tokens, 80.0)))
    checks: list[tuple[str, float]] = [
        ("kl_mean", kl_mean), ("kl_p95", kl_p95), ("kl_p99", kl_p99), ("kl_max", kl_max),
        ("ppl_orig", ppl_orig), ("ppl_quant", ppl_quant),
    ]
    rev_extra: dict[str, float] = {}
    if rev_kl_flat is not None:
        rev_extra = {
            "rev_kl_mean": float(rev_kl_flat.mean()),
            "rev_kl_p95": float(np.percentile(rev_kl_flat, 95)),
            "rev_kl_p99": float(np.percentile(rev_kl_flat, 99)),
            "rev_kl_max": float(rev_kl_flat.max()),
        }
        checks.extend(rev_extra.items())
    for name, val in checks:
        if not math.isfinite(val):
            raise EvalError(f"Non-finite evaluation metric {name}={val!r}")
    return {
        "tokens_evaluated": n_tokens, "kl_mean": kl_mean, "kl_p95": kl_p95, "kl_p99": kl_p99, "kl_max": kl_max,
        **rev_extra,
        "top1_match": top1_hits / n_tokens, "top5_match": top5_hits / n_tokens,
        "hc_threshold": hc_threshold, "hc_total": hc_total, "hc_flips": hc_flips,
        "hc_flip_rate": (hc_flips / hc_total) if hc_total > 0 else 0.0,
        "ppl_orig": ppl_orig, "ppl_quant": ppl_quant, "delta_ppl": ppl_quant - ppl_orig,
        "rel_delta_ppl_pct": (100.0 * (ppl_quant - ppl_orig) / ppl_orig) if ppl_orig > 0 else 0.0,
    }


def _position_buckets(pred_len: int) -> list[tuple[str, int, int]]:
    """Return active long-context position buckets when pred_len exceeds 2,048 tokens."""
    if pred_len <= 2048:
        return []
    out: list[tuple[str, int, int]] = []
    for label, lo, hi in _POSITION_BUCKETS:
        if lo >= pred_len:
            break
        out.append((label, lo, min(hi, pred_len)))
    return out


def _summarize_domain_macro(dom_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Equal-weight arithmetic and geometric macro average across domains in ``dom_map``."""
    keys = sorted(dom_map.keys())
    vals = [dom_map[k] for k in keys]
    n = float(len(vals))
    kl_vals = [float(v["kl_mean"]) for v in vals]
    kl_geom = float(math.exp(sum(math.log(max(x, 1e-12)) for x in kl_vals) / n)) if all(x > 0.0 for x in kl_vals) else 0.0
    out: dict[str, Any] = {
        "domains": keys,
        "domain_count": len(keys),
        "kl_mean": float(sum(kl_vals) / n),
        "kl_geom_mean": kl_geom,
        "kl_macro_mean": float(sum(float(v["kl_macro_mean"]) for v in vals) / n),
        "top1_match": float(sum(float(v["top1_match"]) for v in vals) / n),
    }
    if all(isinstance(v.get("rev_kl_mean"), (int, float)) for v in vals):
        out["rev_kl_mean"] = float(sum(float(v["rev_kl_mean"]) for v in vals) / n)
    if all(isinstance(v.get("rev_kl_macro_mean"), (int, float)) for v in vals):
        out["rev_kl_macro_mean"] = float(sum(float(v["rev_kl_macro_mean"]) for v in vals) / n)
    return out


def _score_logit_pair(
    arch,
    h_ref: torch.Tensor | None,
    h_cmp: torch.Tensor,
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    score_mask_np: np.ndarray,
    ref_head: torch.Tensor,
    cmp_head: torch.Tensor,
    *,
    eff_bs: int,
    logit_chunk: int,
    dev: torch.device,
    row_lens: list[int] | None = None,
    cmp_head_u: RHT | None = None,
    cmp_head_a8_block: int | None = None,
    cmp_final_overrides: list[tuple[nn.Module, str, torch.Tensor]] | None = None,
    return_top1_prob: bool = False,
    flips_out: list[dict[str, Any]] | None = None,
    cached_ref_act: torch.Tensor | None = None,
    collect_ref_act: list[torch.Tensor] | None = None,
    err_label: str = "logit evaluation",
) -> dict[str, np.ndarray]:
    """Stream final-norm + head logits and return 2D per-token metric arrays for a ``(ref, cmp)`` hidden pair."""
    n_rows, s_len = int(ids.shape[0]), int(ids.shape[1])
    pred_len = s_len - 1
    out: dict[str, np.ndarray] = {
        "kl": np.zeros((n_rows, pred_len), dtype=np.float64),
        "rev_kl": np.zeros((n_rows, pred_len), dtype=np.float64),
        "top1": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "top5": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "hc_mask": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "hc_flip": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "nll_o": np.zeros((n_rows, pred_len), dtype=np.float64),
        "nll_q": np.zeros((n_rows, pred_len), dtype=np.float64),
    }
    if return_top1_prob:
        out["top1_prob"] = np.zeros((n_rows, pred_len), dtype=np.float32)

    ref_offset = 0
    for r0 in range(0, n_rows, eff_bs):
        r1 = min(n_rows, r0 + eff_bs)
        b_len = min(s_len, max(row_lens[r0:r1])) if row_lens is not None else s_len
        b_pred = b_len - 1
        active_idx = torch.nonzero(score_mask[r0:r1, :b_pred].reshape(-1), as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            continue
        with _with_module_overrides(cmp_final_overrides):
            cmp_f = _run_final(arch, h_cmp[r0:r1, :b_len])[:, :b_pred, :]
        cmp_flat = cmp_f.reshape(-1, cmp_f.shape[-1])
        tgt_flat = ids[r0:r1, 1:b_len].reshape(-1)
        cmp_act = cmp_flat.index_select(0, active_idx.to(device=cmp_flat.device))
        tgt_act = tgt_flat.index_select(0, active_idx.to(device=tgt_flat.device))
        total_b = int(cmp_act.shape[0])
        if cached_ref_act is not None:
            ref_act = cached_ref_act[ref_offset : ref_offset + total_b].to(device=dev)
            ref_offset += total_b
        else:
            assert h_ref is not None
            ref_f = _run_final(arch, h_ref[r0:r1, :b_len])[:, :b_pred, :]
            ref_flat = ref_f.reshape(-1, ref_f.shape[-1])
            ref_act = ref_flat.index_select(0, active_idx.to(device=ref_flat.device))
            if collect_ref_act is not None:
                collect_ref_act.append(ref_act.detach().cpu())
        cols: dict[str, list[torch.Tensor]] = {k: [] for k in out}
        b_ok = torch.tensor(True, device=dev)
        for c0 in range(0, total_b, logit_chunk):
            c1 = min(total_b, c0 + logit_chunk)
            ol = arch.logits(ref_act[c0:c1], ref_head).float()
            if cmp_head_u is not None:
                a_h, sc_h = quantize_activation_a8(cmp_act[c0:c1], cmp_head_u, block_size=cmp_head_a8_block)
                ql = arch.logits(_rescale_a8_activation(a_h, sc_h), cmp_head).float()
            else:
                ql = arch.logits(cmp_act[c0:c1], cmp_head).float()
            res = _compute_logit_tensors(ol, ql, tgt_act[c0:c1], return_top1_prob=return_top1_prob)
            kt, rkt, t1, t5, hm, hf, no, nq, cok = res[:9]
            if flips_out is not None:
                flips_out.extend(_extract_flip_records(ol, ql, kt, hf, active_idx[c0:c1], r0=r0, b_pred=b_pred))
            for k_arr, ten in (
                ("kl", kt), ("rev_kl", rkt), ("top1", t1), ("top5", t5),
                ("hc_mask", hm), ("hc_flip", hf), ("nll_o", no), ("nll_q", nq),
            ):
                cols[k_arr].append(ten)
            if return_top1_prob:
                cols["top1_prob"].append(res[9])
            b_ok = b_ok & cok
        if not bool(b_ok.item()):
            raise EvalError(f"Non-finite or invalid negative KL divergence encountered in {err_label}")
        bm_2d = score_mask_np[r0:r1, :b_pred]
        for k_arr, buf in out.items():
            buf[r0:r1, :b_pred][bm_2d] = torch.cat(cols[k_arr]).detach().cpu().numpy().astype(buf.dtype)
    if cached_ref_act is not None and ref_offset != int(cached_ref_act.shape[0]):
        raise EvalError(
            f"Cached teacher activation count mismatch: consumed {ref_offset} != {int(cached_ref_act.shape[0])}"
        )
    return out


def _summarize_row_group(
    idx: np.ndarray,
    scored: dict[str, np.ndarray],
    score_mask_np: np.ndarray,
    row_counts: np.ndarray,
    *,
    hc_thr: float = DEFAULT_HC_THRESHOLD,
) -> dict[str, Any]:
    if abs(hc_thr - DEFAULT_HC_THRESHOLD) < 1e-9:
        hcm, hcf = scored["hc_mask"][idx], scored["hc_flip"][idx]
    else:
        hcm = (scored["top1_prob"][idx] >= hc_thr) & score_mask_np[idx]
        hcf = hcm & (~scored["top1"][idx])
    res = _summarize_token_slice(
        scored["kl"][idx], scored["top1"][idx], scored["top5"][idx], hcm, hcf,
        scored["nll_o"][idx], scored["nll_q"][idx],
        rev_kl=scored["rev_kl"][idx], mask=score_mask_np[idx], hc_threshold=hc_thr,
    )
    act = idx[row_counts[idx] > 0]
    row_kl = (scored["kl"][act] * score_mask_np[act]).sum(axis=1) / row_counts[act]
    row_rkl = (scored["rev_kl"][act] * score_mask_np[act]).sum(axis=1) / row_counts[act]
    res["kl_macro_mean"] = float(row_kl.mean())
    res["rev_kl_macro_mean"] = float(row_rkl.mean())
    res["rows"] = int(idx.size)
    res["doc_count"] = int(act.size)
    res["eff_n"] = float(_kish_eff_n(row_counts[act]))
    res["low_sample_warning"] = bool(res["tokens_evaluated"] < LOW_DOMAIN_TOKENS)
    return res


def _concat_pass_arrays(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Concatenate two 2D pass arrays ``[n1, p1]`` and ``[n2, p2]`` with zero/False right-padding."""
    n1, p1 = int(a1.shape[0]), int(a1.shape[1])
    n2, p2 = int(a2.shape[0]), int(a2.shape[1])
    out = np.zeros((n1 + n2, max(p1, p2)), dtype=a1.dtype)
    out[:n1, :p1] = a1
    out[n1:, :p2] = a2
    return out


def _extract_row_lens(ids: torch.Tensor, text_info: dict) -> list[int]:
    raw_row_lens = text_info.get("row_lengths")
    if isinstance(raw_row_lens, list) and len(raw_row_lens) == int(ids.shape[0]):
        return [int(x) for x in raw_row_lens]
    return [int(ids.shape[1])] * int(ids.shape[0])


def _run_eval_passes(
    arch,
    hx: HxFile,
    lin_names: dict,
    *,
    pass_specs: list[dict[str, Any]],
    takes_app: bool,
    schedule: list[tuple[int, int]],
    logit_chunk: int,
    activation: str,
    sim_tp: int = 1,
    dev: torch.device,
    dt: torch.dtype,
    dtype: str,
    orig_name: str = "",
    quant_name: str = "",
    dev_str: str = "",
    quiet: bool = False,
    release_untied_embed: bool = False,
    num_shards: int = 1,
    collect_flips: bool = False,
    table_row_permute: bool = False,
    table_row_hook: Callable[[str, np.ndarray, int], np.ndarray] | None = None,
    table_cache_bytes: int | None = None,
    max_host_ram_bytes: int | None = None,
    spill_tmp_dir: str | Path | None = None,
    spill_stats_out: dict[str, int] | None = None,
    ref_cache_store: EvalRefCache | None = None,
    orig_dir: Path | None = None,
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
) -> list[dict[str, Any] | None]:
    """Run one or more streaming evaluation passes (e.g. 4K + 16K) in a single fused layer loop.

    Each pass keeps its exact ``eff_bs``, batch boundaries, row order, and teacher-noise indices,
    while sharing BF16 layer reads, ``_apply_hx_layer`` decoding, embeddings, and lm_head loads.
    Passes with ``allow_oom=True`` (e.g. Pass 2 16K) gracefully drop to ``None`` on CUDA OOM
    without affecting Pass 1.
    """
    if not pass_specs:
        return []

    states: list[dict[str, Any]] = []
    for spec in pass_specs:
        ids_p = spec["ids"]
        ti_p = spec["text_info"]
        eff_bs_p = _effective_batch_size(spec.get("batch_size"), int(ids_p.shape[1]), device=dev, arch=arch)
        row_lens_p = _extract_row_lens(ids_p, ti_p)
        pass_name_p = spec.get("pass_name")
        if not quiet:
            doc_tag = "unpacked-single-doc" if ti_p.get("unpacked_single_doc") else "prepacked"
            pass_tag = f" pass={pass_name_p}" if pass_name_p else ""
            print(
                f"[fitq eval]{pass_tag} orig={orig_name} quant={quant_name} "
                f"rows={ti_p['rows']} seq_len={ti_p['seq_len']} batch_size={eff_bs_p} "
                f"scored={ti_p['scored_tokens']:,}/{ti_p['total_valid_tokens']:,} "
                f"score_tokens={ti_p['score_tokens_mode']} ({doc_tag}) "
                f"activation={activation}" + (f" sim_tp={sim_tp}" if int(sim_tp) > 1 else "") + f" device={dev_str} dtype={dtype}",
                flush=True,
            )
        states.append({
            "spec": spec,
            "ids": ids_p,
            "score_mask": spec["score_mask"],
            "text_info": ti_p,
            "eff_bs": eff_bs_p,
            "row_lens": row_lens_p,
            "allow_oom": bool(spec.get("allow_oom", False)),
            "active": True,
            "oom": False,
            "spilled": False,
            "orig_h": None,
            "quant_h": None,
        })

    _prepare_pass_ref_cache(
        states,
        ref_cache_store=ref_cache_store,
        orig_dir=orig_dir,
        dtype=dtype,
        dev=dev,
        model_settings=model_settings,
        trust_remote_code=trust_remote_code,
        quiet=quiet,
    )
    spill_store = _HiddenStateSpillStore(base_dir=spill_tmp_dir)
    hidden_ram_budget = _compute_hidden_ram_budget_bytes(
        num_shards=num_shards, max_host_ram_bytes=max_host_ram_bytes,
    )

    def _drop_pass_oom(ps: dict[str, Any], ps_idx: int) -> None:
        ps["active"] = False
        ps["oom"] = True
        ps["orig_h"] = ps["quant_h"] = ps["cached_ref_act"] = None
        if ps.get("spilled"):
            spill_store.drop(f"p{ps_idx}_orig")
            spill_store.drop(f"p{ps_idx}_quant")
        if dev.type == "cuda":
            free_cuda_mem(dev)

    tensors_applied = a8_matrices = 0
    skipped_tables: list[str] = []
    orig_head = quant_head = q_embed_w = None
    embed_norm_overrides: list[tuple[nn.Module, str, torch.Tensor]] = []
    final_overrides: list[tuple[nn.Module, str, torch.Tensor]] = []
    quant_cache: dict[int, nn.Module] = {}
    prefetcher: LayerPrefetcher | None = None
    max_seq_len = max((int(ps["ids"].shape[1]) for ps in states), default=0)
    saved_offload_budget = _configure_eval_offload_budget(arch, activation=activation, dt=dt, dev=dev, max_seq_len=max_seq_len)

    try:
        # 1. Embeddings (original vs. quantized, including exact embeddings) — load q_embed_w ONCE across all passes
        embed_tname = lin_names.get((-1, "embed_tokens"))
        if embed_tname is None:
            for cand_emb in (
                getattr(getattr(arch, "st", None), "embedding_name", None),
                getattr(arch, "embed_name", None),
                getattr(getattr(hx, "names", None), "embedding", None),
            ):
                if cand_emb and cand_emb in hx.tensors and cand_emb not in getattr(hx, "skipped", ()):
                    embed_tname = cand_emb
                    break
        if embed_tname is not None:
            q_embed_w = hx.weight(embed_tname).to(device=arch.dev, dtype=arch.dtype)
            if hx.entry(embed_tname)["kind"] != "exact":
                tensors_applied += 1
        embed_norm_overrides = _collect_hx_embed_norm_overrides(arch, hx)

        # Pin hidden states directly on GPU during embedding when they fit in pin_budget,
        # avoiding a transient 2x CPU RAM spike before moving them to GPU; excess CPU passes
        # spill cleanly to disk under hidden_ram_budget.
        pin_budget = 0
        pin_used = 0
        ram_used = 0
        arch_w = int(getattr(arch, "W", 0) or 0)
        arch_d = int(getattr(arch, "D", 0) or 0)
        est_w = arch_w or arch_d
        item_sz = int(torch.empty((), dtype=getattr(arch, "dtype", dt)).element_size())
        if dev.type == "cuda":
            free_v = _free_vram_bytes(dev)
            pin_budget = (
                max(0, min(int(free_v * 0.40), free_v - (24 << 30)))
                if free_v >= (40 << 30)
                else int(free_v * 0.15)
            )

        def _state_mult(h_last: int) -> int:
            if arch_w > 0 and h_last >= arch_w:
                return 1
            if arch_w > arch_d > 0 and h_last == arch_d:
                return max(1, (arch_w + arch_d - 1) // arch_d)
            if hasattr(arch, "final_blocks"):
                return max(1, int(getattr(arch, "final_blocks", 1)) + 4)
            return 1

        def _embed_quant_into(ps: dict[str, Any], dst: torch.device | str) -> torch.Tensor:
            orig_embed_w = arch.embed_w
            try:
                if q_embed_w is not None:
                    arch.embed_w = q_embed_w
                with _with_module_overrides(embed_norm_overrides):
                    return _run_batched_embed(
                        arch, ps["ids"], ps["eff_bs"], row_lens=ps["row_lens"], store_dev=dst,
                    )
            finally:
                arch.embed_w = orig_embed_w
                del orig_embed_w

        has_q_embed = bool(q_embed_w is not None or embed_norm_overrides)

        def _init_pass_embed(ps: dict[str, Any], ps_idx: int, dst: torch.device | str) -> None:
            nonlocal ram_used
            need_orig = bool(ps.get("needs_orig", True))
            if not need_orig:
                qh = (
                    _embed_quant_into(ps, dst)
                    if has_q_embed
                    else _run_batched_embed(arch, ps["ids"], ps["eff_bs"], row_lens=ps["row_lens"], store_dev=dst)
                )
                if dst == "cpu":
                    h_bytes = int(qh.numel()) * int(qh.element_size()) * _state_mult(int(qh.shape[-1]))
                    if ram_used + h_bytes <= hidden_ram_budget:
                        ps["quant_h"] = qh
                        ram_used += h_bytes
                    else:
                        ps["spilled"] = True
                        spill_store.save(f"p{ps_idx}_quant", qh, row_lens=ps["row_lens"], eff_bs=ps["eff_bs"])
                        del qh
                else:
                    ps["quant_h"] = qh
                return
            orig_h = _run_batched_embed(arch, ps["ids"], ps["eff_bs"], row_lens=ps["row_lens"], store_dev=dst)
            if dst == "cpu":
                h_bytes = int(orig_h.numel()) * int(orig_h.element_size()) * _state_mult(int(orig_h.shape[-1]))
                if ram_used + 2 * h_bytes <= hidden_ram_budget:
                    ps["orig_h"] = orig_h
                    ps["quant_h"] = _embed_quant_into(ps, "cpu") if has_q_embed else orig_h.clone()
                    ram_used += 2 * h_bytes
                else:
                    ps["spilled"] = True
                    spill_store.save(f"p{ps_idx}_orig", orig_h, row_lens=ps["row_lens"], eff_bs=ps["eff_bs"])
                    if not has_q_embed:
                        spill_store.save(f"p{ps_idx}_quant", orig_h, row_lens=ps["row_lens"], eff_bs=ps["eff_bs"])
                        del orig_h
                    else:
                        del orig_h
                        qh = _embed_quant_into(ps, "cpu")
                        spill_store.save(f"p{ps_idx}_quant", qh, row_lens=ps["row_lens"], eff_bs=ps["eff_bs"])
                        del qh
            else:
                ps["orig_h"] = orig_h
                ps["quant_h"] = _embed_quant_into(ps, dst) if has_q_embed else orig_h.clone()

        for ps_idx, ps in enumerate(states):
            n_p, s_p = int(ps["ids"].shape[0]), int(ps["ids"].shape[1])
            n_streams = 2 if ps.get("needs_orig", True) else 1
            est_h_bytes = n_p * s_p * est_w * item_sz if est_w > 0 else 0
            want_gpu = bool(dev.type == "cuda" and est_h_bytes > 0 and (pin_used + n_streams * est_h_bytes <= pin_budget))
            emb_dst: torch.device | str = dev if want_gpu else "cpu"
            try:
                try:
                    _init_pass_embed(ps, ps_idx, emb_dst)
                except torch.cuda.OutOfMemoryError:
                    if not want_gpu:
                        raise
                    ps["orig_h"] = ps["quant_h"] = None
                    free_cuda_mem(dev)
                    emb_dst = "cpu"
                    _init_pass_embed(ps, ps_idx, "cpu")
            except torch.cuda.OutOfMemoryError:
                if not ps["allow_oom"]:
                    raise
                _drop_pass_oom(ps, ps_idx)
                continue
            ref_pin = ps["orig_h"] if ps.get("needs_orig", True) else ps["quant_h"]
            if emb_dst == dev and ref_pin is not None:
                pin_used += n_streams * int(ref_pin.numel()) * int(ref_pin.element_size())

        is_tied = bool(getattr(arch, "tied", False))
        if not is_tied:
            q_embed_w = None
            if release_untied_embed and hasattr(arch, "embed_w"):
                arch.embed_w = None

        if dev.type == "cuda":
            for ps in states:
                if not ps["active"] or ps["spilled"]:
                    continue
                need_orig = bool(ps.get("needs_orig", True))
                ref_t = ps["orig_h"] if need_orig else ps["quant_h"]
                if ref_t is None or ref_t.device == dev:
                    continue
                n_streams = 2 if need_orig else 1
                h_bytes = int(ref_t.numel()) * int(ref_t.element_size()) * _state_mult(int(ref_t.shape[-1]))
                if pin_used + n_streams * h_bytes <= pin_budget:
                    if need_orig:
                        ps["orig_h"] = ps["orig_h"].to(dev)
                    ps["quant_h"] = ps["quant_h"].to(dev)
                    pin_used += n_streams * h_bytes
                    ram_used = max(0, ram_used - n_streams * h_bytes)

        # 2. Fused decoder trunk (layer-by-layer; reads BF16 layer & applies FITQ weights ONCE for all active passes)
        seen_phys: set[int] = set()
        rem_uses = Counter(phys_l for phys_l, _ in schedule)
        max_cache_bytes = (
            _loop_cache_budget_bytes(num_shards=num_shards)
            if any(v > 1 for v in rem_uses.values())
            else 0
        )
        cached_bytes = 0
        can_prefetch = hasattr(arch, "read_layer") and "raw" in inspect.signature(arch.build_layer).parameters
        layer_skip_fn = _make_eval_layer_skip_fn(arch, hx, lin_names, states)
        prefetcher = LayerPrefetcher(arch, read_threads=4, thread_prefix="eval-prefetch", skip_fn=layer_skip_fn) if can_prefetch else None

        def _persist_reduced_bs(ps: dict[str, Any], new_bs: int) -> None:
            ps["eff_bs"] = max(1, min(int(ps["eff_bs"]), int(new_bs)))

        def _run_orig_and_noise_all(mod_l: nn.Module, phys_l: int, step_idx: int) -> None:
            for ps_idx, ps in enumerate(states):
                if not ps["active"] or not ps.get("needs_orig", True):
                    continue
                h_in = (
                    spill_store.load(f"p{ps_idx}_orig", row_lens=ps["row_lens"])
                    if ps["spilled"]
                    else ps.pop("orig_h")
                )
                try:
                    h_out = _run_batched_layer(
                        arch, mod_l, phys_l, h_in, ps["ids"], ps["eff_bs"],
                        app=step_idx, takes_app=takes_app, row_lens=ps["row_lens"],
                        on_bs_reduce=lambda nb, _ps=ps: _persist_reduced_bs(_ps, nb),
                    )
                    del h_in
                    if ps["spilled"]:
                        spill_store.save(f"p{ps_idx}_orig", h_out, row_lens=ps["row_lens"], eff_bs=ps["eff_bs"])
                        del h_out
                        ps["orig_h"] = None
                    else:
                        ps["orig_h"] = h_out
                except torch.cuda.OutOfMemoryError:
                    h_in = None
                    if not ps["allow_oom"]:
                        raise
                    _drop_pass_oom(ps, ps_idx)

        def _run_quant_all(mod_l: nn.Module, phys_l: int, step_idx: int) -> None:
            for ps_idx, ps in enumerate(states):
                if not ps["active"]:
                    continue
                h_in = (
                    spill_store.load(f"p{ps_idx}_quant", row_lens=ps["row_lens"])
                    if ps["spilled"]
                    else ps.pop("quant_h")
                )
                try:
                    h_out = _run_batched_layer(
                        arch, mod_l, phys_l, h_in, ps["ids"], ps["eff_bs"],
                        app=step_idx, takes_app=takes_app, row_lens=ps["row_lens"],
                        on_bs_reduce=lambda nb, _ps=ps: _persist_reduced_bs(_ps, nb),
                    )
                    del h_in
                    if ps["spilled"]:
                        spill_store.save(f"p{ps_idx}_quant", h_out, row_lens=ps["row_lens"], eff_bs=ps["eff_bs"])
                        del h_out
                        ps["quant_h"] = None
                    else:
                        ps["quant_h"] = h_out
                except torch.cuda.OutOfMemoryError:
                    h_in = None
                    if not ps["allow_oom"]:
                        raise
                    _drop_pass_oom(ps, ps_idx)
                finally:
                    _clear_a8_memo()

        if prefetcher is not None and schedule:
            prefetcher.prefetch(schedule[0][0])
        for step_idx, (phys_l, _pass_idx) in enumerate(schedule):
            rem_uses[phys_l] -= 1
            keep_after = rem_uses[phys_l] > 0
            active_ids = tuple(ps["ids"] for ps in states if ps["active"])
            need_orig_layer = any(ps["active"] and ps.get("needs_orig", True) for ps in states)
            nxt_l = schedule[step_idx + 1][0] if step_idx + 1 < len(schedule) else None
            nxt_pref = None if (not need_orig_layer and nxt_l in quant_cache) else nxt_l
            skip_build_cached = bool(not need_orig_layer and phys_l in quant_cache)
            has_q_tables = bool(_layer_quant_table_names(arch, hx, phys_l))
            if has_q_tables:
                if need_orig_layer:
                    orig_ids = tuple(ps["ids"] for ps in states if ps["active"] and ps.get("needs_orig", True))
                    with _original_tables(arch, phys_l, orig_ids, _ple_ctx):
                        layer = _build_eval_layer(arch, prefetcher, phys_l, nxt_pref, layer_skip_fn)
                        _run_orig_and_noise_all(layer, phys_l, step_idx)
                else:
                    layer = _build_eval_layer(arch, prefetcher, phys_l, nxt_pref, layer_skip_fn, skip_build=skip_build_cached)
                q_ctx = _hx_host_tables_ctx(
                    arch, hx, phys_l, active_ids, dtype=getattr(arch, "dtype", dt),
                    max_bytes=table_cache_bytes, permute_rows=table_row_permute, row_index_transform=table_row_hook,
                )
            else:
                q_ctx = contextlib.nullcontext(([], None))
            outer_ctx = contextlib.nullcontext() if has_q_tables else _original_tables(arch, phys_l, active_ids, _ple_ctx)
            with outer_ctx:
                if not has_q_tables:
                    layer = _build_eval_layer(arch, prefetcher, phys_l, nxt_pref, layer_skip_fn, skip_build=skip_build_cached)
                    if need_orig_layer:
                        _run_orig_and_noise_all(layer, phys_l, step_idx)
                with q_ctx as (handled_tbls, _tcache):
                    if phys_l in quant_cache:
                        del layer
                        quant_layer = quant_cache[phys_l].to(dev)
                        _run_quant_all(quant_layer, phys_l, step_idx)
                        if keep_after:
                            quant_layer.to("cpu")
                        else:
                            cached_bytes = max(0, cached_bytes - _module_bytes(quant_layer))
                            del quant_cache[phys_l], quant_layer
                        _maybe_clear_cuda(dev)
                        continue

                    n_swapped, n_a8 = _apply_hx_layer(
                        arch, layer, phys_l, hx, lin_names,
                        activation=activation, sim_tp=sim_tp, skipped_tables=skipped_tables,
                        handled_tables=set(handled_tbls) if handled_tbls else None,
                    )
                    ex_mod_l = arch.experts(layer) if hasattr(arch, "experts") else None
                    has_offload = bool(ex_mod_l is not None and getattr(ex_mod_l, "_offload_experts", False))
                    del ex_mod_l
                    if phys_l not in seen_phys:
                        tensors_applied += n_swapped
                        a8_matrices += n_a8
                        seen_phys.add(phys_l)
                    _run_quant_all(layer, phys_l, step_idx)
                    # Size quant_cache AFTER _apply_hx_layer so A8 split buffers (_fitq_*_lo) are accurately accounted for.
                    qbytes = _module_bytes(layer) if (keep_after and max_cache_bytes > 0 and not has_offload) else 0
                    if keep_after and not has_offload and max_cache_bytes > 0 and (cached_bytes + qbytes <= max_cache_bytes):
                        layer.to("cpu")
                        quant_cache[phys_l] = layer
                        cached_bytes += qbytes
                    else:
                        if has_offload:
                            from fitq.budget.sens_fast import release_layer_mod

                            release_layer_mod(arch, layer)
                        del layer
                    _maybe_clear_cuda(dev)

        # 3. Final norm + output head + chunked fp32 logit metrics (head & final overrides loaded ONCE for all passes)
        final_overrides = _collect_hx_final_overrides(arch, hx)
        orig_head = _resolve_eval_orig_head(arch, dev, dt, is_tied=is_tied)
        head_tname = lin_names.get((-1, "lm_head"))
        if head_tname is None and hasattr(arch, "st") and arch.st.head_name in hx.tensors:
            head_tname = arch.st.head_name
        if head_tname is None and arch.head_name in hx.tensors:
            head_tname = arch.head_name
        head_u: RHT | None = None
        a8_block_size = _a8_block_size_for(getattr(hx, "snapshot", "2.0"), meta=getattr(hx, "meta", None)) if activation == "a8" else None
        if head_tname is not None:
            head_u = _input_rht(hx, head_tname, dev) if activation == "a8" else None
            if head_u is not None:
                quant_head = _weight_in_rotated(hx, head_tname).to(device=dev, dtype=torch.float32)
                a8_matrices += 1
            else:
                quant_head = hx.weight(head_tname).to(device=dev, dtype=dt)
            if hx.entry(head_tname)["kind"] != "exact":
                tensors_applied += 1
        elif is_tied and q_embed_w is not None:
            quant_head = q_embed_w.to(device=dev, dtype=dt)
        else:
            quant_head = orig_head

        if not is_tied:
            orig_head = _teacher_head(arch, orig_head, quant_head, logit_chunk)
        if tensors_applied == 0 and any(
            e["kind"] not in ("exact", "signs") for e in hx.tensors.values()
        ):
            raise EvalError(
                "Zero quantized tensors were applied from the FITQ file despite non-exact tensors being present "
                "(likely checkpoint / architecture mismatch)."
            )

        results: list[dict[str, Any] | None] = []
        for ps_idx, ps in enumerate(states):
            if not ps["active"]:
                results.append(None)
                continue
            orig_h_s = quant_h_s = None
            try:
                score_mask_np = ps["score_mask"].cpu().numpy().astype(np.bool_)
                if not bool(score_mask_np.any()):
                    raise EvalError("Zero scored tokens evaluated")
                cached_ref_act = ps.get("cached_ref_act")
                want_save_ref = bool(
                    cached_ref_act is None
                    and ref_cache_store is not None
                    and ps.get("ref_cache_key") is not None
                    and int(ps["eff_bs"]) == int(ps.get("init_eff_bs", ps["eff_bs"]))
                )
                collect_ref_act: list[torch.Tensor] | None = [] if want_save_ref else None
                if ps["spilled"]:
                    orig_h_s = None if cached_ref_act is not None else spill_store.load(f"p{ps_idx}_orig", row_lens=ps["row_lens"])
                    quant_h_s = spill_store.load(f"p{ps_idx}_quant", row_lens=ps["row_lens"])
                else:
                    orig_h_s, quant_h_s = (None if cached_ref_act is not None else ps["orig_h"]), ps["quant_h"]
                flips_p: list[dict[str, Any]] | None = [] if collect_flips else None
                scored = _score_logit_pair(
                    arch, orig_h_s, quant_h_s, ps["ids"], ps["score_mask"], score_mask_np,
                    orig_head, quant_head,
                    eff_bs=ps["eff_bs"], logit_chunk=logit_chunk, dev=dev, row_lens=ps["row_lens"],
                    cmp_head_u=head_u, cmp_head_a8_block=a8_block_size, cmp_final_overrides=final_overrides,
                    return_top1_prob=True, flips_out=flips_p,
                    cached_ref_act=cached_ref_act, collect_ref_act=collect_ref_act,
                    err_label="logit evaluation",
                )
                if want_save_ref and collect_ref_act:
                    _save_pass_ref_cache(ps, collect_ref_act, ref_cache_store=ref_cache_store, quiet=quiet)
                    del collect_ref_act
                pass_out: dict[str, Any] = {
                    "scored": scored,
                    "score_mask_np": score_mask_np,
                    "eff_bs": ps["eff_bs"],
                    "tensors_applied": tensors_applied,
                    "a8_matrices": a8_matrices,
                    **({"a8_block_size": int(a8_block_size)} if a8_block_size is not None else {}),
                    "skipped_tables": list(skipped_tables),
                    "row_lens": ps["row_lens"],
                }
                if flips_p is not None:
                    pass_out["flips"] = flips_p
                results.append(pass_out)
            except torch.cuda.OutOfMemoryError:
                if not ps["allow_oom"]:
                    raise
                _drop_pass_oom(ps, ps_idx)
                results.append(None)
            finally:
                del orig_h_s, quant_h_s
                ps["orig_h"] = ps["quant_h"] = ps["cached_ref_act"] = None
                if ps["spilled"]:
                    spill_store.drop(f"p{ps_idx}_orig")
                    spill_store.drop(f"p{ps_idx}_quant")
        return results
    finally:
        _restore_eval_offload_budget(arch, saved_offload_budget)
        _clear_a8_memo()
        if prefetcher is not None:
            prefetcher.close()
        quant_cache.clear()
        for ps in states:
            ps["orig_h"] = ps["quant_h"] = ps["cached_ref_act"] = None
        if spill_stats_out is not None:
            spill_stats_out.update(spill_store.stats())
            spill_stats_out["hidden_ram_budget"] = int(hidden_ram_budget)
            spill_stats_out["spilled_passes"] = sum(1 for ps in states if ps.get("spilled"))
        spill_store.close()
        del orig_head, quant_head, q_embed_w, embed_norm_overrides, final_overrides
        if dev.type == "cuda":
            free_cuda_mem(dev)


def _run_eval_pass(
    arch,
    hx: HxFile,
    lin_names: dict,
    *,
    takes_app: bool,
    schedule: list[tuple[int, int]],
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    text_info: dict,
    batch_size: int | None,
    logit_chunk: int,
    activation: str,
    sim_tp: int = 1,
    dev: torch.device,
    dt: torch.dtype,
    dtype: str,
    pass_name: str | None = None,
    orig_name: str = "",
    quant_name: str = "",
    dev_str: str = "",
    quiet: bool = False,
    release_untied_embed: bool = False,
    num_shards: int = 1,
    collect_flips: bool = False,
    table_row_permute: bool = False,
    table_row_hook: Callable[[str, np.ndarray, int], np.ndarray] | None = None,
    table_cache_bytes: int | None = None,
) -> dict[str, Any]:
    """Run one full streaming evaluation pass (embeddings -> decoder trunk -> logits) on ``ids``."""
    out = _run_eval_passes(
        arch, hx, lin_names,
        pass_specs=[{
            "ids": ids,
            "score_mask": score_mask,
            "text_info": text_info,
            "batch_size": batch_size,
            "pass_name": pass_name,
            "allow_oom": False,
        }],
        takes_app=takes_app, schedule=schedule, logit_chunk=logit_chunk,
        activation=activation, sim_tp=sim_tp, dev=dev, dt=dt, dtype=dtype,
        orig_name=orig_name, quant_name=quant_name, dev_str=dev_str, quiet=quiet,
        release_untied_embed=release_untied_embed,
        num_shards=num_shards,
        collect_flips=collect_flips,
        table_row_permute=table_row_permute,
        table_row_hook=table_row_hook,
        table_cache_bytes=table_cache_bytes,
    )[0]
    assert out is not None
    return out


_DEFAULT_RUN_EVAL_PASS = _run_eval_pass


def _build_eval_report(
    *,
    r1: dict[str, Any],
    r2: dict[str, Any] | None,
    ids_1: torch.Tensor,
    ids_2: torch.Tensor | None,
    text_info_1: dict[str, Any],
    text_info_2: dict[str, Any] | None,
    orig_dir: Path,
    quant_path: Path,
    dev_str: str,
    dtype: str,
    activation: str,
    sim_tp: int = 1,
    preset_key: str | None,
    in_sample_warning: bool,
    layers_evaluated: int,
    eval_warnings: list[str],
    warn_fn,
    t0: float,
    gpus: list[str] | None = None,
    dump_flips: str | Path | None = None,
) -> dict:
    """Assemble a ``fitq-eval/1`` report from Pass 1 (and optional Pass 2) metric arrays."""
    tensors_applied = int(r1["tensors_applied"])
    a8_matrices = int(r1["a8_matrices"])
    a8_block_size = r1.get("a8_block_size")
    eff_bs = int(r1["eff_bs"])
    skipped_tables = list(r1["skipped_tables"])
    if r2 is not None:
        for st_name in r2["skipped_tables"]:
            if st_name not in skipped_tables:
                skipped_tables.append(st_name)
    if skipped_tables:
        warn_fn(
            f"{len(skipped_tables)} quantized host-side table tensor(s) ({skipped_tables[0]}"
            + (", ..." if len(skipped_tables) > 1 else "")
            + ") are evaluated via original host lookup; table quantization error is not included in these logits."
        )

    if r2 is not None and ids_2 is not None and text_info_2 is not None:
        n1 = int(r1["score_mask_np"].shape[0])
        score_mask_np = _concat_pass_arrays(r1["score_mask_np"], r2["score_mask_np"])
        scored = {k: _concat_pass_arrays(r1["scored"][k], r2["scored"][k]) for k in r1["scored"]}
        row_lens = [*r1["row_lens"], *r2["row_lens"]]
        combined_sha = _combined_trimmed_sha256([(ids_1, r1["row_lens"]), (ids_2, r2["row_lens"])])
        row_cats_c = [*(text_info_1.get("row_categories") or []), *(text_info_2.get("row_categories") or [])]
        row_sds_c = [*(text_info_1.get("row_sub_domains") or [None] * n1), *(text_info_2.get("row_sub_domains") or [None] * int(r2["score_mask_np"].shape[0]))]
        row_sls_c = [*(text_info_1.get("row_sub_langs") or [None] * n1), *(text_info_2.get("row_sub_langs") or [None] * int(r2["score_mask_np"].shape[0]))]
        row_dhs_c = [*(text_info_1.get("row_doc_hashes") or [None] * n1), *(text_info_2.get("row_doc_hashes") or [None] * int(r2["score_mask_np"].shape[0]))]
        scored_tot = int(text_info_1["scored_tokens"]) + int(text_info_2["scored_tokens"])
        valid_tot = int(text_info_1["total_valid_tokens"]) + int(text_info_2["total_valid_tokens"])
        fb_tot = int(text_info_1.get("fallback_unmasked_rows", 0)) + int(text_info_2.get("fallback_unmasked_rows", 0))
        empty_tot = int(text_info_1.get("empty_masked_rows", 0)) + int(text_info_2.get("empty_masked_rows", 0))
        km_mode_c = str(text_info_1.get("kl_mask_mode", "off" if text_info_1["score_tokens_mode"] == "all" else "auto"))
        text_info: dict[str, Any] = {
            "source": text_info_1["source"],
            "rows": int(text_info_1["rows"]) + int(text_info_2["rows"]),
            "seq_len": max(int(text_info_1["seq_len"]), int(text_info_2["seq_len"])),
            "passes": [
                {"name": "standard_4k", "rows": int(text_info_1["rows"]), "seq_len": int(text_info_1["seq_len"])},
                {"name": "long_16k", "rows": int(text_info_2["rows"]), "seq_len": int(text_info_2["seq_len"])},
            ],
            "tokens_evaluated": scored_tot,
            "scored_tokens": scored_tot,
            "total_valid_tokens": valid_tot,
            "score_tokens_mode": text_info_1["score_tokens_mode"],
            "kl_mask_mode": km_mode_c,
            "empty_masked_rows": empty_tot,
            "fallback_unmasked_rows": fb_tot,
            "kl_mask_summary": build_kl_mask_summary(scored_tot, valid_tot, fb_tot, empty_masked_rows=empty_tot),
            "unpacked_single_doc": True,
            "chat_rows": int(text_info_1.get("chat_rows", 0)) + int(text_info_2.get("chat_rows", 0)),
            "assistant_masked_rows": int(text_info_1.get("assistant_masked_rows", 0)) + int(text_info_2.get("assistant_masked_rows", 0)),
            "skipped_no_asst_docs": int(text_info_1.get("skipped_no_asst_docs", 0)) + int(text_info_2.get("skipped_no_asst_docs", 0)),
            "truncated_long_context_docs": int(text_info_1.get("truncated_long_context_docs", 0)) + int(text_info_2.get("truncated_long_context_docs", 0)),
            "sha256": text_info_1["sha256"],
            "ids_sha256": combined_sha,
            "trimmed_ids_sha256": combined_sha,
            "row_lengths": row_lens,
            "row_doc_hashes": row_dhs_c,
        }
        _attach_tag_summaries(
            text_info,
            row_categories=row_cats_c if len(row_cats_c) == text_info["rows"] else None,
            row_sub_domains=row_sds_c if len(row_sds_c) == text_info["rows"] else None,
            row_sub_langs=row_sls_c if len(row_sls_c) == text_info["rows"] else None,
        )
    else:
        scored = r1["scored"]
        score_mask_np = r1["score_mask_np"]
        row_lens = list(r1["row_lens"])
        text_info = text_info_1

    if dump_flips is not None:
        _write_flips_jsonl(
            dump_flips, r1.get("flips"), r2.get("flips") if r2 is not None else None,
            n1=int(r1["score_mask_np"].shape[0]), text_info=text_info,
        )

    n_rows, pred_len = int(score_mask_np.shape[0]), int(score_mask_np.shape[1])
    kl_2d, rev_kl_2d = scored["kl"], scored["rev_kl"]
    overall = _summarize_token_slice(
        kl_2d, scored["top1"], scored["top5"], scored["hc_mask"], scored["hc_flip"],
        scored["nll_o"], scored["nll_q"], rev_kl=rev_kl_2d, mask=score_mask_np,
    )
    n_tokens = overall.pop("tokens_evaluated")
    row_counts = score_mask_np.sum(axis=1)
    active_rows = row_counts > 0
    row_means = (kl_2d * score_mask_np).sum(axis=1)[active_rows] / row_counts[active_rows]
    row_rev_means = (rev_kl_2d * score_mask_np).sum(axis=1)[active_rows] / row_counts[active_rows]
    overall.update({
        "kl_macro_mean": float(row_means.mean()),
        "rev_kl_macro_mean": float(row_rev_means.mean()),
        "doc_count": int(active_rows.sum()),
        "eff_n": float(_kish_eff_n(row_counts[active_rows])),
        "row_kl_min": float(row_means.min()),
        "row_kl_median": float(np.median(row_means)),
        "row_kl_p90": float(np.percentile(row_means, 90)),
        "row_kl_max": float(row_means.max()),
    })

    by_domain: dict[str, dict] | None = None
    domain_macro: dict[str, dict] | None = None
    by_sub_domain: dict[str, dict] | None = None
    row_cats = text_info.get("row_categories")
    has_row_cats = isinstance(row_cats, list) and len(row_cats) == n_rows
    row_sub_doms = text_info.get("row_sub_domains")
    has_row_sub_doms = isinstance(row_sub_doms, list) and len(row_sub_doms) == n_rows and any(isinstance(sd, str) and sd for sd in row_sub_doms)
    row_sub_langs = text_info.get("row_sub_langs")
    has_row_sub_langs = isinstance(row_sub_langs, list) and len(row_sub_langs) == n_rows and any(isinstance(sl, str) and sl for sl in row_sub_langs)
    per_row: list[dict] = []
    for r_pos, r_idx in enumerate(np.flatnonzero(active_rows).tolist()):
        entry: dict[str, Any] = {
            "row": int(r_idx), "tokens": int(row_counts[r_idx]),
            "seq_len": int(row_lens[r_idx]),
            "kl_mean": float(row_means[r_pos]), "rev_kl": float(row_rev_means[r_pos]),
        }
        if has_row_cats:
            entry["domain"] = str(row_cats[r_idx])
        if has_row_sub_doms and row_sub_doms[r_idx] is not None:
            entry["sub_domain"] = str(row_sub_doms[r_idx])
        if has_row_sub_langs and row_sub_langs[r_idx] is not None:
            entry["sub_lang"] = str(row_sub_langs[r_idx])
        per_row.append(entry)
    if has_row_cats:
        unique_cats = sorted(set(row_cats))
        if len(unique_cats) >= 2:
            by_domain = {}
            for cat in unique_cats:
                idx = np.array([i for i, c in enumerate(row_cats) if c == cat], dtype=np.int64)
                if bool(score_mask_np[idx].any()):
                    by_domain[cat] = _summarize_row_group(idx, scored, score_mask_np, row_counts)
            if len(by_domain) >= 2:
                all_dm = _summarize_domain_macro(by_domain)
                domain_macro = {"all_domains": all_dm}
                overall["domain_macro_kl_mean"] = all_dm["kl_mean"]
                overall["domain_geom_kl_mean"] = all_dm["kl_geom_mean"]
                overall["domain_macro_count"] = all_dm["domain_count"]
                if "multilingual" in by_domain:
                    core_doms = {k: v for k, v in by_domain.items() if k not in ("multilingual", "long_context")}
                    if len(core_doms) >= 2:
                        core_dm = _summarize_domain_macro(core_doms)
                        domain_macro["core_domains"] = core_dm
                        overall["core_geom_kl_mean"] = core_dm["kl_geom_mean"]
                        overall["multilingual_kl_mean"] = float(by_domain["multilingual"]["kl_mean"])
                if "long_context" in by_domain:
                    doms_2k = {k: v for k, v in by_domain.items() if k != "long_context"}
                    if doms_2k:
                        dm_2k = _summarize_domain_macro(doms_2k)
                        domain_macro["domains_2k"] = dm_2k
                        overall["domain_macro_2k_kl_mean"] = dm_2k["kl_mean"]
                        overall["domain_geom_2k_kl_mean"] = dm_2k["kl_geom_mean"]
                        overall["domain_macro_2k_count"] = dm_2k["domain_count"]

    if has_row_sub_doms:
        unique_sds = sorted({str(sd) for sd in row_sub_doms if isinstance(sd, str) and sd})
        if unique_sds:
            by_sub_domain = {}
            for sd in unique_sds:
                idx = np.array([i for i, s in enumerate(row_sub_doms) if s == sd], dtype=np.int64)
                if not bool(score_mask_np[idx].any()):
                    continue
                sdm = _summarize_row_group(idx, scored, score_mask_np, row_counts, hc_thr=hc_threshold_for_sub_domain(sd))
                if has_row_cats:
                    parent_doms = sorted({str(row_cats[i]) for i in idx.tolist()})
                    sdm["domain"] = parent_doms[0] if len(parent_doms) == 1 else ",".join(parent_doms)
                sdm["scored_tokens"] = int(sdm["tokens_evaluated"])
                by_sub_domain[sd] = sdm

    def _sum_dict(d: dict[str, np.ndarray], mask_a: np.ndarray, *, sel=None, slc=None) -> dict:
        def _g(k: str) -> np.ndarray:
            arr = d[k]
            if sel is not None:
                return arr[sel]
            if slc is not None:
                return arr[:, slc[0]:slc[1]]
            return arr
        return _summarize_token_slice(
            _g("kl"), _g("top1"), _g("top5"), _g("hc_mask"), _g("hc_flip"), _g("nll_o"), _g("nll_q"),
            rev_kl=_g("rev_kl"), mask=mask_a,
        )

    by_position: dict[str, dict] | None = None
    buckets = _position_buckets(pred_len)
    if buckets:
        by_position = {}
        for label, lo, hi in buckets:
            sub_mask = score_mask_np[:, lo:hi]
            if not bool(sub_mask.any()):
                continue
            pm = _sum_dict(scored, sub_mask, slc=(lo, hi))
            pm["pos_start"], pm["pos_end"] = lo, hi
            by_position[label] = pm

    _STRIP_TEXT_KEYS = frozenset({"row_categories", "row_sub_domains", "row_sub_langs", "row_lengths", "kl_mask_summary", "row_doc_hashes"})
    doc_overlap_count, doc_overlap_domains = _check_calib_doc_overlap(
        quant_path, text_info.get("row_doc_hashes"), row_categories=row_cats if has_row_cats else None,
    )
    if doc_overlap_count > 0:
        in_sample_warning = True
        warn_fn(
            f"{doc_overlap_count} of {n_rows} eval documents exactly match calibration documents — "
            "eval scores may be artificially optimistic!"
        )
    kl_mask_mode = str(text_info.get("kl_mask_mode", "off" if text_info["score_tokens_mode"] == "all" else "auto"))
    kl_mask_summary = build_kl_mask_summary(
        int(n_tokens),
        int(text_info["total_valid_tokens"]),
        int(text_info.get("fallback_unmasked_rows", 0)),
        empty_masked_rows=int(text_info.get("empty_masked_rows", 0)),
    )
    def _redact_report_model_id(raw: Path | str) -> str:
        from fitq.convert.model_card import _clean_repo_or_name

        cleaned = _clean_repo_or_name(raw)
        return cleaned if cleaned else Path(str(raw)).name

    def _redact_text_source(raw: object) -> object:
        if not isinstance(raw, str) or not raw.strip():
            return raw
        parts_out: list[str] = []
        for tok in raw.split(","):
            t = tok.strip()
            if not t:
                continue
            if t.startswith("hf:"):
                parts_out.append(t)
            elif "=" in t and not t.startswith((".", "/", "~")):
                cat, val = t.split("=", 1)
                v = val.strip()
                if v.startswith("hf:"):
                    parts_out.append(f"{cat.strip()}={v}")
                elif "/" in v or "\\" in v:
                    parts_out.append(f"{cat.strip()}={Path(v.replace(chr(92), '/')).name}")
                else:
                    parts_out.append(f"{cat.strip()}={v}")
            elif "/" in t or "\\" in t:
                parts_out.append(Path(t.replace("\\", "/")).name)
            else:
                parts_out.append(t)
        return ", ".join(parts_out)

    clean_text_info = {k: v for k, v in text_info.items() if k not in _STRIP_TEXT_KEYS}
    if "source" in clean_text_info:
        clean_text_info["source"] = _redact_text_source(clean_text_info["source"])

    report: dict = {
        "format": "fitq-eval/1",
        "orig_model": _redact_report_model_id(orig_dir),
        "quant_model": _redact_report_model_id(quant_path),
        "device": dev_str, "dtype": dtype, "activation_route": activation, "a8_matrices": a8_matrices,
        **({"a8_block_size": int(a8_block_size)} if a8_block_size is not None else {}),
        **({"sim_tp": int(sim_tp)} if int(sim_tp) > 1 else {}),
        "batch_size": eff_bs, "score_tokens_mode": str(text_info["score_tokens_mode"]),
        "kl_mask_mode": kl_mask_mode, "kl_mask_summary": kl_mask_summary,
        "unpacked_single_doc": bool(text_info["unpacked_single_doc"]),
        "scored_tokens": int(n_tokens), "total_valid_tokens": int(text_info["total_valid_tokens"]),
        "text": clean_text_info,
        "in_sample_warning": in_sample_warning, "layers_evaluated": int(layers_evaluated),
        "tensors_applied": tensors_applied, "tokens_evaluated": n_tokens,
        "metrics": overall, "elapsed_s": round(time.time() - t0, 2),
    }
    for rk, rv in (
        ("gpus", gpus if gpus and len(gpus) > 1 else None),
        ("preset", preset_key),
        ("warnings", eval_warnings or None),
        ("calib_doc_overlap_count", int(doc_overlap_count) if doc_overlap_count > 0 else None),
        ("calib_doc_overlap_domains", doc_overlap_domains if (doc_overlap_count > 0 and doc_overlap_domains) else None),
        ("by_domain", by_domain), ("domain_macro", domain_macro),
        ("by_sub_domain", by_sub_domain), ("by_position", by_position),
        ("diagnostics", compute_token_diagnostics(scored, score_mask_np, by_domain=by_domain, by_sub_domain=by_sub_domain)),
        ("per_row", per_row or None),
    ):
        if rv is not None:
            report[rk] = rv
    return report


@torch.no_grad()
def evaluate_checkpoint(
    orig_model: str | Path,
    quant_model: str | Path,
    text_specs: list[str],
    *,
    rows: int | None = None,
    preset: str | None = None,
    seq_len: int | None = None,
    no_long: bool = False,
    batch_size: int | None = None,
    logit_chunk: int = 256,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    kl_mask: str = "auto",
    activation: str = "a8",
    sim_tp: int = 1,
    device: str = "auto",
    gpus: str | None = None,
    dtype: str = "bf16",
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
    tokenizer: Any = None,
    quiet: bool = False,
    shard_tmp_dir: str | Path | None = None,
    dump_flips: str | Path | None = None,
    table_row_permute: bool = False,
    table_row_hook: Callable[[str, np.ndarray, int], np.ndarray] | None = None,
    table_cache_bytes: int | None = None,
    max_host_ram_bytes: int | None = None,
    ref_cache: str | Path | EvalRefCache | None = "auto",
) -> dict:
    """Run layer-by-layer streaming evaluation of ``quant_model`` vs. ``orig_model``."""
    disable_matmul_tf32()
    t0 = time.time()
    eff_rows = resolve_eval_rows(rows, preset)
    preset_key = str(preset).strip().lower() if preset is not None else None
    activation = str(activation).strip().lower()
    if activation not in ACTIVATION_ROUTES:
        raise EvalError(f"Unsupported activation route {activation!r}: expected one of {ACTIVATION_ROUTES}")
    sim_tp = int(sim_tp)
    if sim_tp < 1:
        raise EvalError(f"--sim-tp must be >= 1, got {sim_tp}")
    if sim_tp > 1 and activation != "a8":
        raise EvalError(f"--sim-tp {sim_tp} requires --activation a8 (got {activation!r})")
    score_mode, kl_mask_mode = resolve_eval_mask_modes(score_tokens, kl_mask)
    if batch_size is not None and int(batch_size) < 1:
        raise EvalError(f"--batch-size must be >= 1, got {batch_size}")
    ref_cache_store = _resolve_ref_cache(ref_cache, quiet=quiet)
    gpu_ids = parse_eval_gpus(gpus, device=device)
    if trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"

    try:
        orig_dir = resolve_model_dir(orig_model)
    except PlanError as e:
        raise EvalError(str(e)) from None

    quant_path = resolve_weights_path(quant_model)
    if not quant_path.is_file():
        raise EvalError(f"FITQ weights file not found: {quant_path}")

    dt = torch.bfloat16 if dtype == "bf16" else torch.float32

    prep = _prepare_eval_suite(
        text_specs,
        orig_dir,
        rows=rows,
        eff_rows=eff_rows,
        preset_key=preset_key,
        seq_len=seq_len,
        no_long=no_long,
        domain_weights=domain_weights,
        score_mode=score_mode,
        kl_mask_mode=kl_mask_mode,
        trust_remote_code=trust_remote_code,
        tokenizer_box=[tokenizer],
        quiet=quiet,
    )
    ids_1, score_mask_1, text_info_1 = prep["ids_1"], prep["score_mask_1"], prep["text_info_1"]
    ids_2, score_mask_2, text_info_2 = prep["ids_2"], prep["score_mask_2"], prep["text_info_2"]
    dual_pass = prep["dual_pass"]
    eval_warnings = prep["eval_warnings"]
    _warn = prep["warn_fn"]

    if len(gpu_ids) >= 2:
        sharded = _run_sharded_eval(
            gpu_ids=gpu_ids,
            orig_dir=orig_dir,
            quant_path=quant_path,
            ids_1=ids_1,
            score_mask_1=score_mask_1,
            text_info_1=text_info_1,
            ids_2=ids_2,
            score_mask_2=score_mask_2,
            text_info_2=text_info_2,
            dual_pass=dual_pass,
            batch_size=batch_size,
            logit_chunk=logit_chunk,
            activation=activation,
            sim_tp=sim_tp,
            dtype=dtype,
            model_settings=model_settings,
            trust_remote_code=trust_remote_code,
            extract_row_lens_fn=_extract_row_lens,
            quiet=quiet,
            shard_tmp_dir=shard_tmp_dir,
            collect_flips=(dump_flips is not None),
            ref_cache=ref_cache,
        )
        if sharded is not None:
            r1_s, r2_s, merge_warns, in_sample_s, layers_eval_s, eff_shards = sharded
            for w_m in merge_warns:
                _warn(w_m)
            if in_sample_s and not quiet:
                print(
                    "WARNING: evaluation text hash matches the checkpoint's calibration text (results are in-sample, not held-out).",
                    file=sys.stderr,
                )
            used_gpus = list(gpu_ids[:eff_shards])
            return _build_eval_report(
                r1=r1_s,
                r2=r2_s,
                ids_1=ids_1,
                ids_2=ids_2,
                text_info_1=text_info_1,
                text_info_2=text_info_2,
                orig_dir=orig_dir,
                quant_path=quant_path,
                dev_str=f"cuda:{','.join(used_gpus)}",
                dtype=dtype,
                activation=activation,
                sim_tp=sim_tp,
                preset_key=preset_key,
                in_sample_warning=in_sample_s,
                layers_evaluated=layers_eval_s,
                eval_warnings=eval_warnings,
                warn_fn=_warn,
                t0=t0,
                gpus=used_gpus,
                dump_flips=dump_flips,
            )

    if gpu_ids:
        if not torch.cuda.is_available():
            raise EvalError(
                f"--gpus {gpus!r} requested CUDA execution, but torch.cuda.is_available() is False"
            )
        dev_str = _resolve_single_gpu_device(gpu_ids[0])
    else:
        if device == "auto":
            from fitq.probe import detect_best_device
            dev_str = detect_best_device()
        else:
            dev_str = device
    dev = torch.device(dev_str)

    from fitq.convert.families import load_arch

    arch = load_arch(orig_dir, device=dev, dtype=dt, settings=model_settings)
    arch.expert_taps_alloc = False
    if quiet:
        arch.offload_log = lambda _m: None
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    schedule = list(getattr(arch, "schedule", [(l, 0) for l in range(arch.n_layers)]))

    with HxFile(quant_path, device=dev) as hx:
        in_sample_warning = _check_calib_overlap(
            quant_path, text_info_1["sha256"], ids_sha256=text_info_1.get("ids_sha256"),
            trimmed_ids_sha256=text_info_1.get("trimmed_ids_sha256"), hx_meta=hx.header.get("meta"),
        )
        if in_sample_warning and not quiet:
            print(
                "WARNING: evaluation text hash matches the checkpoint's calibration text (results are in-sample, not held-out).",
                file=sys.stderr,
            )
        lin_names = hx.linear_names()

        has_p2 = bool(dual_pass and ids_2 is not None and score_mask_2 is not None and text_info_2 is not None)
        if _run_eval_pass is _DEFAULT_RUN_EVAL_PASS:
            pass_specs: list[dict[str, Any]] = [{
                "ids": ids_1,
                "score_mask": score_mask_1,
                "text_info": text_info_1,
                "batch_size": batch_size,
                "pass_name": ("standard_4k" if dual_pass else None),
                "allow_oom": False,
            }]
            if has_p2:
                pass_specs.append({
                    "ids": ids_2,
                    "score_mask": score_mask_2,
                    "text_info": text_info_2,
                    "batch_size": batch_size,
                    "pass_name": "long_16k",
                    "allow_oom": True,
                })
            pass_results = _run_eval_passes(
                arch, hx, lin_names,
                pass_specs=pass_specs,
                takes_app=takes_app, schedule=schedule,
                logit_chunk=logit_chunk, activation=activation, sim_tp=sim_tp,
                dev=dev, dt=dt, dtype=dtype,
                orig_name=orig_dir.name, quant_name=quant_path.name, dev_str=dev_str, quiet=quiet,
                release_untied_embed=True,
                collect_flips=(dump_flips is not None),
                table_row_permute=table_row_permute,
                table_row_hook=table_row_hook,
                table_cache_bytes=table_cache_bytes,
                max_host_ram_bytes=max_host_ram_bytes,
                spill_tmp_dir=shard_tmp_dir,
                ref_cache_store=ref_cache_store,
                orig_dir=orig_dir,
                model_settings=model_settings,
                trust_remote_code=trust_remote_code,
            )
            r1 = pass_results[0]
            assert r1 is not None
            r2: dict[str, Any] | None = pass_results[1] if has_p2 else None
            if has_p2 and r2 is None:
                _warn(OOM_PASS2_WARNING)
        else:
            _rp_extra = {"collect_flips": True} if (dump_flips is not None and "collect_flips" in inspect.signature(_run_eval_pass).parameters) else {}
            r1 = _run_eval_pass(
                arch, hx, lin_names,
                takes_app=takes_app, schedule=schedule,
                ids=ids_1, score_mask=score_mask_1, text_info=text_info_1,
                batch_size=batch_size, logit_chunk=logit_chunk, activation=activation, sim_tp=sim_tp,
                dev=dev, dt=dt, dtype=dtype,
                pass_name=("standard_4k" if dual_pass else None),
                orig_name=orig_dir.name, quant_name=quant_path.name, dev_str=dev_str, quiet=quiet,
                **_rp_extra,
            )
            r2 = None
            if has_p2 and ids_2 is not None and score_mask_2 is not None and text_info_2 is not None:
                try:
                    r2 = _run_eval_pass(
                        arch, hx, lin_names,
                        takes_app=takes_app, schedule=schedule,
                        ids=ids_2, score_mask=score_mask_2, text_info=text_info_2,
                        batch_size=batch_size, logit_chunk=logit_chunk, activation=activation, sim_tp=sim_tp,
                        dev=dev, dt=dt, dtype=dtype,
                        pass_name="long_16k",
                        orig_name=orig_dir.name, quant_name=quant_path.name, dev_str=dev_str, quiet=quiet,
                        **_rp_extra,
                    )
                except torch.cuda.OutOfMemoryError:
                    free_cuda_mem(dev)
                    _warn(OOM_PASS2_WARNING)
                    r2 = None

    return _build_eval_report(
        r1=r1,
        r2=r2,
        ids_1=ids_1,
        ids_2=ids_2,
        text_info_1=text_info_1,
        text_info_2=text_info_2,
        orig_dir=orig_dir,
        quant_path=quant_path,
        dev_str=dev_str,
        dtype=dtype,
        activation=activation,
        sim_tp=sim_tp,
        preset_key=preset_key,
        in_sample_warning=in_sample_warning,
        layers_evaluated=len(schedule),
        eval_warnings=eval_warnings,
        warn_fn=_warn,
        t0=t0,
        dump_flips=dump_flips,
    )


def build_parser() -> argparse.ArgumentParser:
    return build_eval_parser(
        default_eval_rows=DEFAULT_EVAL_ROWS,
        default_long_eval_rows=DEFAULT_LONG_EVAL_ROWS,
        default_eval_seq_len=DEFAULT_EVAL_SEQ_LEN,
        default_long_eval_seq_len=DEFAULT_LONG_EVAL_SEQ_LEN,
        activation_routes=ACTIVATION_ROUTES,
    )


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a._shard is not None:
        try:
            if not a._shard_out:
                raise EvalError("--_shard requires --_shard-out PATH")
            if not a._shard_plan:
                raise EvalError("--_shard requires --_shard-plan PATH")
            if a.trust_remote_code:
                os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"
            try:
                orig_dir = resolve_model_dir(a.orig)
            except PlanError as e:
                raise EvalError(str(e)) from None
            quant_path = resolve_weights_path(a.quant)
            if not quant_path.is_file():
                raise EvalError(f"FITQ weights file not found: {quant_path}")
            dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
            dev = torch.device(dev_str)
            dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
            with torch.no_grad():
                plan_path = Path(a._shard_plan)
                plan_fmt = None
                if plan_path.is_file():
                    try:
                        plan_fmt = json.loads(plan_path.read_text(encoding="utf-8")).get("format")
                    except (OSError, json.JSONDecodeError):
                        plan_fmt = None
                worker_fn = (
                    _run_multisuite_shard_worker
                    if plan_fmt == MULTISUITE_SHARD_PLAN_FORMAT
                    else _run_eval_shard_worker
                )
                worker_fn(
                    shard_spec=a._shard,
                    shard_out=Path(a._shard_out),
                    shard_plan=plan_path,
                    orig_dir=orig_dir,
                    quant_path=quant_path,
                    activation=str(a.activation).strip().lower(),
                    sim_tp=int(a.sim_tp),
                    dtype=a.dtype,
                    dev=dev,
                    dt=dt,
                    dev_str=dev_str,
                    logit_chunk=a.logit_chunk,
                    model_settings=a.model_settings,
                    trust_remote_code=bool(a.trust_remote_code),
                    ref_cache=a.ref_cache,
                    quiet=bool(a._quiet or a.json),
                    run_passes_fn=_run_eval_passes,
                    check_overlap_fn=_check_calib_overlap,
                )
            return 0
        except (EvalError, FileNotFoundError, KeyError, ValueError) as e:
            print(f"fitq eval: error: {e}", file=sys.stderr)
            return 2

    max_host_ram_bytes: int | None = None
    if getattr(a, "max_host_ram", None) is not None and str(a.max_host_ram).strip() != "":
        try:
            max_host_ram_bytes = _parse_byte_size(a.max_host_ram)
        except ValueError as e:
            print(f"fitq eval: error: --max-host-ram: {e}", file=sys.stderr)
            return 2

    gpus_explicit = bool(getattr(a, "_gpus_explicit", False))
    eff_gpus = a.gpus
    if not gpus_explicit:
        if str(a.device).strip().lower() not in ("auto", "cuda"):
            eff_gpus = None
        else:
            try:
                detected = parse_eval_gpus("auto", device=a.device)
                eff_gpus = "auto" if len(detected) > 1 else None
            except EvalError:
                eff_gpus = None

    if getattr(a, "suites", None):
        if a.text:
            print(
                "fitq eval: error: Cannot combine --suite with --eval-set/--text; pass all datasets via --suite NAME=SRC",
                file=sys.stderr,
            )
            return 2
        try:
            ms_report = evaluate_suites(
                a.orig, a.quant, a.suites, rows=a.rows, preset=("full" if a.full else None), seq_len=a.seq_len,
                no_long=bool(a.no_long),
                batch_size=1, logit_chunk=a.logit_chunk, domain_weights=a.domain_weights,
                score_tokens=a.score_tokens, activation=a.activation, sim_tp=int(a.sim_tp), device=a.device, gpus=eff_gpus, dtype=a.dtype,
                model_settings=a.model_settings, trust_remote_code=a.trust_remote_code,
                quiet=a.json,
                shard_tmp_dir=(Path(a.out_dir) if a.out_dir else (Path(a.out).parent if a.out else None)),
                dump_flips=a.dump_flips,
                max_host_ram_bytes=max_host_ram_bytes,
                ref_cache=a.ref_cache,
            )
        except (EvalError, FileNotFoundError, KeyError, ValueError) as e:
            print(f"fitq eval: error: {e}", file=sys.stderr)
            return 2

        if a.out_dir or a.out:
            from fitq.convert.runtime.atomic import atomic_write_json

            if a.out_dir:
                out_dir_p = Path(a.out_dir)
                out_dir_p.mkdir(parents=True, exist_ok=True)
                for s_name, s_rep in ms_report["suites"].items():
                    atomic_write_json(out_dir_p / f"{s_name}.json", s_rep, indent=2, trailing_newline=True)
            if a.out:
                atomic_write_json(a.out, ms_report, indent=2, trailing_newline=True)

        if a.json:
            print(json.dumps(ms_report, indent=2))
        else:
            print(format_multisuite_report(ms_report))
        return 0

    if getattr(a, "out_dir", None):
        print("fitq eval: error: --out-dir can only be used together with --suite NAME=SRC", file=sys.stderr)
        return 2

    text_specs = a.text
    eff_domain_weights = a.domain_weights
    if not text_specs:
        def_ev = default_eval_source()
        if def_ev is not None:
            text_specs = [def_ev]
            if not a.json:
                print(
                    "[fitq eval] no --eval-set supplied; using bundled held-out default eval set "
                    "(pass --eval-set for your own benchmark)",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            text_specs = []
    try:
        report = evaluate_checkpoint(
            a.orig, a.quant, text_specs, rows=a.rows, preset=("full" if a.full else None), seq_len=a.seq_len,
            no_long=bool(a.no_long),
            batch_size=1, logit_chunk=a.logit_chunk, domain_weights=eff_domain_weights,
            score_tokens=a.score_tokens, activation=a.activation, sim_tp=int(a.sim_tp), device=a.device, gpus=eff_gpus, dtype=a.dtype,
            model_settings=a.model_settings, trust_remote_code=a.trust_remote_code,
            quiet=a.json, shard_tmp_dir=(Path(a.out).parent if a.out else None),
            dump_flips=a.dump_flips,
            max_host_ram_bytes=max_host_ram_bytes,
            ref_cache=a.ref_cache,
        )
    except (EvalError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"fitq eval: error: {e}", file=sys.stderr)
        return 2

    if a.out:
        from fitq.convert.runtime.atomic import atomic_write_json

        atomic_write_json(a.out, report, indent=2, trailing_newline=True)

    if a.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_eval_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
