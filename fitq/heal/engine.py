# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Core FITQ 2.0 native FP32 ``s_row`` healing engine (Dense + MoE, 64 GB & 24 GB auto-fit).

Trains ONLY native FITQ 2.0 FP32 ``s_row`` row scales (``+0 B`` on disk, zero format change,
zero norm/router/plain8 edits) using pure forward KL distillation against a cached BF16 teacher,
with adaptive VRAM planning (resident ``uint8`` on 64 GB GPUs with selective checkpointing;
pinned-CPU ``offload_q`` streaming on 24 GB GPUs at ``<= 20 GiB`` peak VRAM).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
import types
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from fitq.convert.a8 import a8_block_size_for
from fitq.convert.families import load_arch
from fitq.convert.runner import arch_schedule_info, available_host_ram_bytes
from fitq.convert.runtime.compat import disable_matmul_tf32, is_unified_memory_device, mem_get_info
from fitq.eval_weights import (
    HxTableRowCache,
    _collect_hx_embed_norm_overrides,
    _collect_hx_final_overrides,
    _hx_host_tables_ctx,
    _input_rht,
    _layer_quant_table_names,
    _weight_in_rotated,
)
from fitq.format import block_float
from fitq.format.container import HxFile, refuse_ragged_decoder_layers
from fitq.format.hadamard import RHT
from fitq.format.header import FORMAT_VERSION_20
from fitq.heal.kernels import (
    DEFAULT_STREAM_EXPERT_CHUNK_BYTES,
    _Plain8MatmulSTEFn,
    chunked_vocab_kl_grad,
    clear_a8_ste_memo,
    compute_head_logits,
    quantize_activation_a8_ste,
)
from fitq.heal.modules import (
    DELTA_CLAMP,
    Fitq2PackedLinear,
    GroupedFitq2PackedExperts,
    _replace_submodule,
    assert_tensor_finite,
)
from fitq.heal.patcher import patch_fitq2_srow
from fitq.heal.teacher import (
    assemble_teacher_cache,
    build_teacher_cache,
    compute_exact_streaming_val_b0,
    compute_teacher_ref_activations_shard,
    load_teacher_cache,
    load_train_val_tokens,
    prepare_train_val_splits,
)

VALID_WEIGHT_MODES: tuple[str, ...] = ("auto", "resident", "offload", "stream")
DEFAULT_ALPHA_CANDIDATES: tuple[float, ...] = (1.0, 0.75, 0.5)


@dataclass
class HealConfig:
    """Configuration for native FITQ 2.0 FP32 ``s_row`` healing."""

    steps: int = 60
    batch_rows: int = 4
    lr_max: float = 6e-4
    lr_min: float = 6e-5
    warmup_steps: int = 6
    weight_decay: float = 2e-2
    seq_len: int = 2048
    train_rows: int = 256
    val_rows: int = 42
    eval_every: int = 20
    early_stop_patience: int = 0
    alpha_candidates: tuple[float, ...] = DEFAULT_ALPHA_CANDIDATES
    alpha_candidates_explicit: bool = False
    seed: int = 123
    weight_mode: str = "auto"
    offload_q: bool | None = None
    micro_bs: int | None = None
    ckpt_every: int | None = None
    logit_chunk: int | None = None
    eval_bs: int | None = None
    run_controls: bool = False
    trust_remote_code: bool = False
    guard_rows: int = 28
    guard_max_regress_pct: float = 0.5

    def __post_init__(self) -> None:
        wm = str(self.weight_mode or "auto").strip().lower()
        if wm not in VALID_WEIGHT_MODES:
            raise ValueError(f"HealConfig.weight_mode must be one of {VALID_WEIGHT_MODES}, got {self.weight_mode!r}")
        self.weight_mode = wm
        if tuple(self.alpha_candidates) != DEFAULT_ALPHA_CANDIDATES:
            self.alpha_candidates_explicit = True
        if self.offload_q is not None and wm != "auto":
            if (wm == "resident" and self.offload_q) or (wm == "offload" and not self.offload_q) or (wm == "stream" and self.offload_q):
                raise ValueError(
                    f"Conflicting HealConfig options: weight_mode={wm!r} and offload_q={self.offload_q!r}"
                )


@dataclass
class HealResult:
    """Structured result summary from ``heal_checkpoint``."""

    ok: bool
    b0_val_kl: float
    best_val_kl: float
    best_val_kl_delta_pct: float
    best_step: int
    best_alpha: float
    steps_run: int
    n_gpus: int
    sec_per_step: float
    train_elapsed_s: float
    total_elapsed_s: float
    peak_vram_gib: float
    vram_plan: dict[str, Any]
    alpha_sweep: dict[str, dict[str, Any]]
    trace: list[dict[str, Any]]
    patch_receipt: dict[str, Any] | None = None
    controls: dict[str, Any] | None = None
    guard_b0_kl: float | None = None
    guard_best_kl: float | None = None
    guard_rejected: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)



def _read_vm_hwm_gib() -> float | None:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return round(int(ln.split()[1]) / (1024.0 * 1024.0), 3)
    except OSError:
        return None
    return None




# =============================================================================
def estimate_checkpoint_q_bytes(quant_path: Path) -> tuple[int, int, bool]:
    """Return ``(resident_weight_bytes, n_layers, is_moe)`` from FITQ 2.0 header (zero GPU alloc)."""
    with HxFile(quant_path, device="cpu") as hx:
        q_bytes = 0
        layers: set[int] = set()
        expert_tnames: set[str] = {
            tn for ex_map in hx._experts.values() for ex in ex_map.values() for tn in ex.values()
        }
        for tn, ent in hx.tensors.items():
            role = str(ent.get("role", ""))
            if role in ("table", "table_const", "vision", "mtp"):
                continue
            li = int(ent.get("layer", -1))
            if li >= 0:
                layers.add(li)
            kind = ent.get("kind")
            sh = ent.get("shape") or []
            if kind == "packed":
                if len(sh) == 2:
                    q_bytes += int(sh[0]) * int(sh[1])
            elif kind == "plain8" and li >= 0:
                if len(sh) == 2:
                    elem_b = 1 if tn in expert_tnames else 2
                    q_bytes += int(sh[0]) * int(sh[1]) * elem_b
            elif kind == "exact" and li >= 0:
                n_el = 1
                for dim in block_float.shape_of(ent):
                    n_el *= int(dim)
                elem_b = 4 if str(ent.get("dtype", "")).lower() in ("f32", "fp32", "float32") else 2
                q_bytes += n_el * elem_b
        is_moe = bool(hx._experts)
        return q_bytes, max(layers, default=0) + 1, is_moe   # a layer without tensors of its own counts too


def plan_vram_config(
    orig_dir: Path,
    quant_path: Path,
    *,
    device: torch.device,
    local_batch_rows: int,
    seq_len: int,
    cfg: HealConfig,
    world_size: int = 1,
    q_bytes_override: tuple[int, int, bool] | None = None,
) -> dict[str, Any]:
    """Auto-select ``weight_mode`` (``resident|offload|stream``), ``micro_bs``, ``ckpt_mask``, ``eval_bs``, ``logit_chunk``."""
    wm_req = str(getattr(cfg, "weight_mode", "auto") or "auto").strip().lower()
    if wm_req not in VALID_WEIGHT_MODES:
        raise ValueError(f"Invalid weight_mode {wm_req!r}; expected one of {VALID_WEIGHT_MODES}")
    eff_world = max(1, int(world_size))

    if q_bytes_override is not None:
        q_bytes, n_layers, is_moe = int(q_bytes_override[0]), max(1, int(q_bytes_override[1])), bool(q_bytes_override[2])
    else:
        q_bytes, n_layers, is_moe = estimate_checkpoint_q_bytes(quant_path)
    cfg_raw = json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg_raw.get("text_config") or cfg_raw.get("llm_config") or cfg_raw
    D = int(tc.get("hidden_size") or tc.get("d_model") or 4096)
    I_dense = int(tc.get("intermediate_size") or tc.get("ffn_hidden_size") or (3 * D))
    top_k = int(tc.get("num_experts_per_tok") or tc.get("top_k") or 8)
    I_moe = int(tc.get("moe_intermediate_size") or 512)
    vocab = int(tc.get("vocab_size") or 151936)

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        free_b, total_b = mem_get_info(device)
        is_unified = bool(is_unified_memory_device(device))
    else:
        free_b, total_b = 64 << 30, 64 << 30
        is_unified = False

    host_avail_raw = available_host_ram_bytes(fallback=64 << 30, use_sysconf_fallback=True)
    host_avail_b = int(host_avail_raw) if host_avail_raw is not None else (64 << 30)

    # Heads (orig + q_head BF16) + norms/scales/AdamW + cuBLAS workspace
    heads_b = 2 * vocab * D * 2
    static_non_q_b = heads_b + (3 << 30)
    need_resident_b = q_bytes + static_non_q_b + (5 << 30)
    offload_host_budget_b = int(0.40 * host_avail_b)

    if wm_req != "auto":
        weight_mode = wm_req
    elif cfg.offload_q is not None:
        weight_mode = "offload" if bool(cfg.offload_q) else "resident"
    else:
        # Priority: (1) resident when GPU VRAM comfortably fits, (2) offload ONLY on discrete GPUs when
        # shared q_bytes <= 40% available host RAM, (3) stream (on-the-fly mmap decode, 0 unpacked q_u8).
        if device.type == "cuda":
            if free_b >= need_resident_b:
                weight_mode = "resident"
            elif (not is_unified) and (q_bytes <= offload_host_budget_b):
                weight_mode = "offload"
            else:
                weight_mode = "stream"
        else:
            weight_mode = "resident" if (q_bytes <= offload_host_budget_b) else "stream"

    offload_q = weight_mode == "offload"
    stream_packed = weight_mode == "stream"
    # Only pin CPU offload_q on single-GPU discrete hosts with generous RAM headroom (never pin on unified or multi-GPU shared mmap).
    pin_offload_q = bool(
        offload_q
        and (device.type == "cuda")
        and (not is_unified)
        and (eff_world <= 1)
        and (q_bytes <= int(0.25 * host_avail_b))
    )

    # Estimate per-layer saved activation bytes per row (attention/GDN states, shared+routed MLP, FP32 norms/softmax)
    if is_moe:
        act_elems_per_tok = (10 * D) + top_k * (2 * I_moe + I_moe + D) + (3 * I_dense)
        fwd_act_per_layer_per_row = int(act_elems_per_tok * seq_len * 2 * 3.0)
    else:
        act_elems_per_tok = (8 * D) + (2 * I_dense + I_dense + D)
        fwd_act_per_layer_per_row = int(act_elems_per_tok * seq_len * 2 * 1.8)

    # Recurrent-state autograd retention for KDA (Ling-3) and asymmetric PyTorch-fallback GDN layers
    recurrent_per_layer_per_row = 0
    if tc.get("kda_lower_bound") is not None:
        n_h_kda = int(tc.get("num_attention_heads") or 0)
        hd_kda = int(tc.get("head_dim") or (D // max(1, n_h_kda)))
        if n_h_kda > 0 and hd_kda > 0:
            # Chunk-checkpointed KDA saves (seq_len / 64) boundary states + 64 active chunk steps (~2x autograd)
            recurrent_per_layer_per_row += (
                (max(1, seq_len // 64) + min(seq_len, 64)) * n_h_kda * hd_kda * hd_kda * 4 * 2
            )
    n_kh_gdn = tc.get("linear_num_key_heads")
    n_vh_gdn = tc.get("linear_num_value_heads")
    if (
        n_kh_gdn is not None
        and n_vh_gdn is not None
        and not isinstance(n_kh_gdn, bool)
        and not isinstance(n_vh_gdn, bool)
    ):
        try:
            kh_i, vh_i = int(n_kh_gdn), int(n_vh_gdn)
        except (TypeError, ValueError):
            kh_i, vh_i = 0, 0
        if kh_i > 0 and vh_i > 0 and kh_i != vh_i:
            dk_gdn = int(tc.get("linear_key_head_dim") or 128)
            dv_gdn = int(tc.get("linear_value_head_dim") or dk_gdn)
            recurrent_per_layer_per_row += (
                max(1, seq_len // 64) * max(kh_i, vh_i) * (dk_gdn * dv_gdn + 64 * 64 * 8) * 4 * 2
            )
    act_per_layer_per_row = fwd_act_per_layer_per_row + recurrent_per_layer_per_row

    if offload_q or stream_packed:
        micro_bs = max(1, min(int(cfg.micro_bs), int(local_batch_rows))) if cfg.micro_bs is not None else 1
        if cfg.eval_bs is not None:
            eval_bs = max(1, int(cfg.eval_bs))
        elif stream_packed and device.type == "cuda":
            # Inference-only eval_val only holds one active layer's activations + streaming chunk (no autograd state);
            # batching eval rows cuts full-model disk streaming passes proportionally on high-VRAM GPUs.
            per_eval_row_b = max(1 << 30, int(fwd_act_per_layer_per_row * 2))
            eval_headroom_b = max(0, int(free_b) - (20 << 30))
            eval_bs = max(1, min(6, eval_headroom_b // per_eval_row_b))
        else:
            eval_bs = 1
        logit_chunk = max(1, int(cfg.logit_chunk)) if cfg.logit_chunk is not None else 256
        ckpt_every = int(cfg.ckpt_every) if cfg.ckpt_every is not None else 1
        ckpt_mask = _build_ckpt_mask(n_layers, ckpt_every)
        headroom_b = max(0, free_b - (8 << 30))
    else:
        headroom_b = max(0, free_b - q_bytes - static_non_q_b - (4 << 30))
        if cfg.micro_bs is not None:
            micro_bs = max(1, min(int(cfg.micro_bs), int(local_batch_rows)))
        else:
            # Prefer micro_bs=2 (or up to local_batch_rows) if headroom >= 10 GiB; else 1
            if local_batch_rows >= 4 and headroom_b >= (22 << 30):
                micro_bs = 4
            elif local_batch_rows >= 2 and headroom_b >= (10 << 30):
                micro_bs = 2
            else:
                micro_bs = 1
            # Step micro_bs down if even a single active layer exceeds single-layer activation headroom (e.g. heavy KDA/GDN)
            min_act_budget = max(1, headroom_b - (6 << 30))
            while micro_bs > 1 and (act_per_layer_per_row * micro_bs) > min_act_budget:
                micro_bs = max(1, micro_bs // 2)

        if cfg.ckpt_every is not None:
            ckpt_every = int(cfg.ckpt_every)
            ckpt_mask = _build_ckpt_mask(n_layers, ckpt_every)
        else:
            # Compute how many layers fit uncheckpointed with generous safety margin
            per_layer_b = max(1, act_per_layer_per_row * micro_bs)
            # Reserve 14 GiB for peak expert BF16 dequant buffer (~1-2 GiB), backward workspace, vocab chunk & fragmentation
            act_budget = max(0, headroom_b - (14 << 30))
            n_unckpt = min(n_layers, int(act_budget // per_layer_b))
            if n_unckpt >= n_layers:
                ckpt_every = 0
                ckpt_mask = [False] * n_layers
            elif n_unckpt <= 0:
                ckpt_every = 1
                ckpt_mask = [True] * n_layers
            else:
                # Evenly distribute checkpointed layers across the stack
                n_ckpt = n_layers - n_unckpt
                ckpt_mask = [False] * n_layers
                for i in range(n_ckpt):
                    idx = int(round((i + 0.5) * n_layers / n_ckpt))
                    idx = min(n_layers - 1, max(0, idx))
                    ckpt_mask[idx] = True
                ckpt_every = max(2, int(round(n_layers / max(1, n_ckpt))))

        if cfg.eval_bs is not None:
            eval_bs = max(1, int(cfg.eval_bs))
        else:
            eval_bs = 4 if headroom_b >= (12 << 30) else 2
        if cfg.logit_chunk is not None:
            logit_chunk = max(64, int(cfg.logit_chunk))
        else:
            logit_chunk = 512 if headroom_b >= (10 << 30) else 256

    n_unckpt_eff = sum(1 for c in ckpt_mask if not c)
    act_est_b = max(act_per_layer_per_row * micro_bs, n_unckpt_eff * act_per_layer_per_row * micro_bs)
    one_head_b = vocab * D * 2
    if weight_mode == "resident":
        est_vram_b = q_bytes + static_non_q_b + act_est_b
        est_host_ram_b = one_head_b + (1 << 30)
    elif weight_mode == "offload":
        est_vram_b = one_head_b + (3 << 30) + min(q_bytes, DEFAULT_STREAM_EXPERT_CHUNK_BYTES) + act_est_b
        # Shared across multi-GPU ranks via SharedExpertStore (1x q_bytes total host RAM)
        est_host_ram_b = q_bytes + one_head_b + (2 << 30)
    else:
        # stream: 0 unpacked q_u8 in VRAM or host RAM; only active chunk + lightweight metadata + heads
        est_vram_b = one_head_b + (3 << 30) + min(q_bytes, DEFAULT_STREAM_EXPERT_CHUNK_BYTES) + act_est_b
        est_host_ram_b = one_head_b + (2 << 30)

    return {
        "device": str(device),
        "world_size": eff_world,
        "unified_memory": is_unified,
        "total_vram_gib": round(total_b / float(1 << 30), 2),
        "free_vram_gib": round(free_b / float(1 << 30), 2),
        "host_ram_avail_gib": round(host_avail_b / float(1 << 30), 2),
        "q_bytes_gib": round(q_bytes / float(1 << 30), 2),
        "weight_mode": weight_mode,
        "offload_q": offload_q,
        "stream_packed": stream_packed,
        "pin_offload_q": pin_offload_q,
        "est_vram_gib": round(est_vram_b / float(1 << 30), 2),
        "est_host_ram_gib": round(est_host_ram_b / float(1 << 30), 2),
        "micro_bs": micro_bs,
        "eval_bs": eval_bs,
        "logit_chunk": logit_chunk,
        "ckpt_every": ckpt_every,
        "n_layers": n_layers,
        "n_checkpointed_layers": sum(1 for c in ckpt_mask if c),
        "n_uncheckpointed_layers": n_unckpt_eff,
        "ckpt_mask": ckpt_mask,
    }


def _build_ckpt_mask(n_layers: int, ckpt_every: int) -> list[bool]:
    if ckpt_every <= 0:
        return [False] * n_layers
    if ckpt_every == 1:
        return [True] * n_layers
    # Checkpoint 1 out of every `ckpt_every` layers
    return [(l % ckpt_every) == 0 for l in range(n_layers)]


# =============================================================================
# 4. Fast Packed Linear & Grouped MoE Modules


class Fitq2SRowHealer:
    """Fast FITQ 2.0 FP32 ``s_row``-only healer supporting Dense and MoE checkpoints (resident, offload, stream)."""

    def __init__(
        self,
        orig_dir: Path,
        quant_path: Path,
        *,
        device: torch.device,
        offload_q: bool = False,
        stream_packed: bool = False,
        pin_offload_q: bool = True,
        shared_q_store: Any | None = None,
        stream_chunk_bytes: int = DEFAULT_STREAM_EXPERT_CHUNK_BYTES,
        ckpt_mask: list[bool] | None = None,
        teacher_cache: dict[str, Any] | None = None,
        quiet: bool = False,
    ):
        del teacher_cache  # Host tables are decoded on demand per microbatch; never pre-materialized across rows.
        if offload_q and stream_packed:
            raise ValueError("Fitq2SRowHealer: offload_q and stream_packed are mutually exclusive")
        t0 = time.time()
        self.device = device
        self.dtype = torch.bfloat16
        self.offload_q = bool(offload_q)
        self.stream_packed = bool(stream_packed)
        self.pin_offload_q = bool(pin_offload_q)
        self.weight_mode = "stream" if self.stream_packed else ("offload" if self.offload_q else "resident")
        self._hx: HxFile | None = None
        self._table_row_cache: HxTableRowCache | None = None
        self._layer_has_hx_tables: set[int] = set()
        self._layer_sync_barrier: Any = None
        self._layer_sync_active: bool = False
        self._drop_read_cache: bool = bool(
            self.stream_packed
            and os.environ.get("FITQ_HEAL_DROP_READ_CACHE", "").strip().lower() in ("1", "true", "yes", "on")
        )
        self._touched_stream_layers: set[int] = set()
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)

        self.arch = load_arch(orig_dir, device=device, dtype=self.dtype)
        self._sched_info = arch_schedule_info(self.arch)
        self.n_layers = int(self.arch.n_layers)
        self.D = int(self.arch.D)
        self.is_moe = bool(getattr(self.arch.st, "moe", False))
        self.has_hc = hasattr(self.arch, "hc")
        self.hc = int(getattr(self.arch, "hc", 1))
        self.arch.embed_w = self.arch.embed_w.cpu()
        if (self.offload_q or self.stream_packed) and device.type == "cuda":
            torch.cuda.empty_cache()
        self.ckpt_mask = list(ckpt_mask or ())
        pad = bool(self.ckpt_mask[-1]) if self.ckpt_mask else True
        self.ckpt_mask += [pad] * (self.n_layers - len(self.ckpt_mask))   # the plan ends at the last layer with tensors

        self.layers: list[nn.Module] = []
        self.dense_packed: dict[str, Fitq2PackedLinear] = {}
        self.expert_mods: list[GroupedFitq2PackedExperts] = []

        renames = (self.arch.st.arch.get("checkpoint_renames") or {}) if hasattr(self.arch, "st") else {}
        ckpt_local = (self.arch.st.arch.get("checkpoint_local") or {}) if hasattr(self.arch, "st") else {}
        ckpt_local_inv = {v: k for k, v in ckpt_local.items()}
        supports_skip_experts = "skip_routed_experts" in inspect.signature(self.arch.build_layer).parameters

        read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="f2heal-load")
        self.arch.read_pool = read_pool
        hx = HxFile(quant_path, device=device)
        self._hx = hx
        keep_hx_open = False
        try:
            refuse_ragged_decoder_layers(hx, "fitq heal")
            self.container_version = int(hx.version)
            if self.container_version != FORMAT_VERSION_20:
                raise RuntimeError(
                    f"{quant_path}: fitq heal requires FITQ 2.0 container version {FORMAT_VERSION_20}, "
                    f"got v{self.container_version}"
                )
            self.a8_block_size = a8_block_size_for(hx.meta.get("snapshot", "2.0"), hx.meta)
            lin_names = hx.linear_names()

            emb_tn = lin_names.get((-1, "embed_tokens"))
            if emb_tn is None:
                for cand_emb in (
                    getattr(getattr(self.arch, "st", None), "embedding_name", None),
                    getattr(self.arch, "embed_name", None),
                    getattr(getattr(hx, "names", None), "embedding", None),
                ):
                    if cand_emb and cand_emb in hx.tensors and cand_emb not in getattr(hx, "skipped", ()):
                        emb_tn = cand_emb
                        break
            if emb_tn is not None and emb_tn in hx.tensors:
                with HxFile(quant_path, device="cpu") as hx_cpu:
                    self.q_embed_w_cpu = hx_cpu.weight(emb_tn).to(device="cpu", dtype=self.dtype).contiguous()
            else:
                self.q_embed_w_cpu = self.arch.embed_w.to(device="cpu", dtype=self.dtype).contiguous()
            self.arch.embed_w = self.q_embed_w_cpu

            for mod, pname, val in _collect_hx_embed_norm_overrides(self.arch, hx):
                sub = mod
                parts = pname.split(".")
                for pt in parts[:-1]:
                    sub = getattr(sub, pt)
                leaf = parts[-1]
                if leaf in sub._parameters:
                    sub._parameters[leaf].data.copy_(val.to(sub._parameters[leaf].device, sub._parameters[leaf].dtype))
                elif leaf in sub._buffers:
                    sub._buffers[leaf].copy_(val.to(sub._buffers[leaf].device, sub._buffers[leaf].dtype))
            embed_norm = getattr(self.arch, "embed_norm", None)
            if isinstance(embed_norm, nn.Module):
                for p in embed_norm.parameters():
                    p.requires_grad_(False)
                embed_norm.eval()

            # Detect quantized host tables (Qwen4 PLE / DeepSeekV41 Engram / HyV4Flash Engram) for bounded on-demand lookup
            self._layer_has_hx_tables = {
                l for l in range(self.n_layers) if _layer_quant_table_names(self.arch, hx, l)
            }
            if self._layer_has_hx_tables:
                _n_tbls = sum(len(_layer_quant_table_names(self.arch, hx, _tl)) for _tl in self._layer_has_hx_tables)
                _raw_tbl_b = os.environ.get("FITQ_HEAL_TABLE_CACHE_BYTES", "").strip()
                _heal_tbl_b = max(0, int(_raw_tbl_b)) if _raw_tbl_b else (256 << 20)
                self._table_row_cache = HxTableRowCache(
                    hx,
                    dtype=self.dtype,
                    max_bytes=_heal_tbl_b,
                    per_shard_cap_bytes=(_heal_tbl_b // max(1, _n_tbls)),
                )

            for l in range(self.n_layers):
                # Never read/dequantize original routed expert tensors from disk when layer l's experts live in hx!
                if (l in hx._experts) and supports_skip_experts:
                    layer = self.arch.build_layer(l, skip_routed_experts=True)
                else:
                    raw = self.arch.read_layer(l, read_pool)
                    layer = self.arch.build_layer(l, raw=raw)
                    del raw

                params = dict(layer.named_parameters())
                modules = dict(layer.named_modules())

                # When offloading dense q_u8 across multi-GPU ranks, share ONE read-only blob per layer.
                shared_dense_q: dict[str, torch.Tensor] = {}
                if self.offload_q and shared_q_store is not None:
                    from fitq.convert.shared_experts import SharedTensorSpec

                    dense_specs: list[SharedTensorSpec] = []
                    dense_tname_list: list[str] = []
                    for (li, _sn), tn in sorted(lin_names.items()):
                        if li != l:
                            continue
                        ent_d = hx.entry(tn)
                        if str(ent_d.get("role", "")) == "table" or ent_d["kind"] != "packed":
                            continue
                        sh_d = tuple(int(x) for x in ent_d["shape"])
                        if len(sh_d) == 2:
                            dense_specs.append(SharedTensorSpec(tn, sh_d, torch.uint8))
                            dense_tname_list.append(tn)
                    if dense_specs:
                        def _pop_dense(dst_map: dict[str, torch.Tensor], _tns=dense_tname_list) -> None:
                            for tn_d in _tns:
                                q_d = hx.qvalues(tn_d, device=device).to(torch.uint8).cpu()
                                dst_map[tn_d].copy_(q_d)
                                del q_d

                        shared_dense_q, _ = shared_q_store.get_or_create(
                            f"heal_q_L{l:03d}_dense", dense_specs, _pop_dense
                        )

                for (li, short_name), tname in sorted(lin_names.items()):
                    if li != l:
                        continue
                    ent = hx.entry(tname)
                    if str(ent.get("role", "")) == "table":
                        continue
                    candidates = [f"{short_name}.weight", short_name]
                    if short_name in ckpt_local_inv:
                        m_nm = ckpt_local_inv[short_name]
                        candidates.extend([f"{m_nm}.weight", m_nm])
                    for a, b in renames.items():
                        if a in f"{short_name}.weight":
                            rw = f"{short_name}.weight".replace(a, b)
                            candidates.append(rw)
                            if rw.endswith(".weight"):
                                candidates.append(rw[: -len(".weight")])
                        if a in short_name:
                            r = short_name.replace(a, b)
                            candidates.extend([f"{r}.weight", r])
                    target_key = next((c for c in candidates if c in params), None)
                    if target_key is None:
                        raise RuntimeError(f"L{l}: tensor {tname!r} has no param on layer")
                    p = params[target_key]
                    mod_path = target_key[: -len(".weight")] if target_key.endswith(".weight") else target_key
                    mod = modules.get(mod_path)
                    if ent["kind"] == "packed" and type(mod) is nn.Linear:
                        rep = Fitq2PackedLinear(
                            hx,
                            tname,
                            a8_block_size=self.a8_block_size,
                            bias=mod.bias,
                            device=device,
                            offload_q=self.offload_q,
                            stream_packed=self.stream_packed,
                            pin_offload_q=self.pin_offload_q,
                            preloaded_q_u8_cpu=shared_dense_q.get(tname),
                        )
                        _replace_submodule(layer, mod_path, rep)
                        self.dense_packed[tname] = rep
                    else:
                        u_in = _input_rht(hx, tname, device)
                        if u_in is not None and type(mod) is nn.Linear:
                            w = _weight_in_rotated(hx, tname)
                            w_hi = w.to(device=device, dtype=p.dtype)
                            p.data.copy_(w_hi)
                            blk_sz = self.a8_block_size

                            def _make_p8_fwd(u_obj: RHT, bsz: int | None):
                                def _fwd(self_m, x_in: torch.Tensor) -> torch.Tensor:
                                    a_sc = quantize_activation_a8_ste(x_in, u_obj, bsz, out_dtype=torch.bfloat16)
                                    y = _Plain8MatmulSTEFn.apply(a_sc, self_m.weight)
                                    if self_m.bias is not None:
                                        y = y + self_m.bias.float()
                                    return y.to(x_in.dtype)

                                return _fwd

                            mod.forward = types.MethodType(_make_p8_fwd(u_in, blk_sz), mod)
                        else:
                            w = hx.weight(tname)
                            p.data.copy_(w.to(device=device, dtype=p.dtype))

                if l in hx._experts:
                    ex_mod = self.arch.experts(layer)
                    if ex_mod is None:
                        raise RuntimeError(f"L{l}: missing experts module")
                    ex_path = getattr(self.arch.st, "experts_module", "mlp.experts")
                    rep_ex = GroupedFitq2PackedExperts(
                        hx,
                        l,
                        ex_mod,
                        a8_block_size=self.a8_block_size,
                        device=device,
                        offload_q=self.offload_q,
                        stream_packed=self.stream_packed,
                        pin_offload_q=self.pin_offload_q,
                        stream_chunk_bytes=stream_chunk_bytes,
                        shared_q_store=(shared_q_store if self.offload_q else None),
                    )
                    _replace_submodule(layer, ex_path, rep_ex)
                    self.expert_mods.append(rep_ex)
                    ex_mod.__dict__.pop("forward", None)
                    del ex_mod

                l_src = getattr(self.arch, "layer_src", {}).get(l, {})
                for local_name, p in layer.named_parameters():
                    src_list = l_src.get(local_name)
                    tn = src_list[0] if (src_list and len(src_list) == 1) else f"{self.arch.layer_prefix(l)}{local_name}"
                    if tn in hx.tensors and hx.tensors[tn].get("kind") == "exact":
                        p.data.copy_(hx.weight(tn).to(device=device, dtype=p.dtype))
                    p.requires_grad_(False)
                layer.eval()
                self.layers.append(layer)
                del params, modules, shared_dense_q
                if l in hx._experts and device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()

            for mod, pname, val in _collect_hx_final_overrides(self.arch, hx):
                sub = mod
                parts = pname.split(".")
                for pt in parts[:-1]:
                    sub = getattr(sub, pt)
                leaf = parts[-1]
                if leaf in sub._parameters:
                    sub._parameters[leaf].data.copy_(val.to(sub._parameters[leaf].device, sub._parameters[leaf].dtype))
                elif leaf in sub._buffers:
                    sub._buffers[leaf].copy_(val.to(sub._buffers[leaf].device, sub._buffers[leaf].dtype))
            for p in self.arch.norm.parameters():
                p.requires_grad_(False)
            self.arch.norm.eval()

            low_vram_heads = self.offload_q or self.stream_packed
            head_dev = torch.device("cpu") if low_vram_heads else device
            self.orig_head = self.arch.head_weight().to(device=head_dev, dtype=self.dtype).contiguous()
            if low_vram_heads and device.type == "cuda":
                torch.cuda.empty_cache()
            is_tied = bool(getattr(self.arch, "tied", False))
            head_tn = lin_names.get((-1, "lm_head"))
            if head_tn is None and hasattr(self.arch, "st") and self.arch.st.head_name in hx.tensors:
                head_tn = self.arch.st.head_name
            if head_tn is None and getattr(self.arch, "head_name", None) in hx.tensors:
                head_tn = self.arch.head_name
            if head_tn is not None and head_tn not in hx.tensors:
                head_tn = None

            if head_tn is not None:
                self.head_u = _input_rht(hx, head_tn, device)
                if low_vram_heads and device.type == "cuda":
                    # Decode large lm_head on CPU to avoid a multi-GiB FP32/FP64 unrotate spike on tight GPUs.
                    with HxFile(quant_path, device="cpu") as hx_head:
                        if self.head_u is not None:
                            q_hi_cpu = _weight_in_rotated(hx_head, head_tn).to(dtype=torch.bfloat16).contiguous()
                            self.q_head_hi = q_hi_cpu.to(device=device, non_blocking=False)
                            del q_hi_cpu
                        else:
                            self.q_head_hi = (
                                hx_head.weight(head_tn).to(dtype=self.dtype).contiguous().to(device=device)
                            )
                elif self.head_u is not None:
                    self.q_head_hi = _weight_in_rotated(hx, head_tn).to(device=device, dtype=torch.bfloat16).contiguous()
                else:
                    self.q_head_hi = hx.weight(head_tn).to(device=device, dtype=self.dtype).contiguous()
            elif is_tied:
                self.head_u = None
                self.q_head_hi = self.q_embed_w_cpu.to(device=device, dtype=self.dtype).contiguous()
            else:
                self.head_u = None
                self.q_head_hi = self.orig_head.to(device=device, dtype=self.dtype).contiguous()

            keep_hx_open = self.stream_packed or bool(self._layer_has_hx_tables)
        except BaseException:
            self.close()
            raise
        finally:
            read_pool.shutdown(wait=True)
            self.arch.read_pool = None
            if not keep_hx_open:
                self.close()

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        self.load_elapsed_s = round(time.time() - t0, 2)
        self.n_srow_params = sum(m.delta.numel() for m in self.dense_packed.values()) + sum(
            int(ex.delta_gu.numel() + ex.delta_dn.numel()) for ex in self.expert_mods
        )
        if not quiet:
            vram_now = (
                torch.cuda.memory_allocated(device) / float(1 << 30)
                if device.type == "cuda"
                else 0.0
            )
            n_ckpt = sum(1 for c in self.ckpt_mask if c)
            print(
                f"[Healer Ready] {orig_dir.name} (v{self.container_version}, a8_blk={self.a8_block_size}, "
                f"mode={self.weight_mode}, ckpt={n_ckpt}/{self.n_layers}L): "
                f"dense={len(self.dense_packed)} moe_L={len(self.expert_mods)} s_row={self.n_srow_params:,} | "
                f"load={self.load_elapsed_s:.1f}s vram={vram_now:.2f} GiB",
                flush=True,
            )

    def resident_q_u8_bytes(self) -> int:
        """Total resident unpacked ``uint8`` weight bytes held across all packed linears & MoE experts."""
        return sum(m.resident_q_u8_bytes() for m in self.dense_packed.values()) + sum(
            ex.resident_q_u8_bytes() for ex in self.expert_mods
        )

    def close(self) -> None:
        """Release open mmap'd ``HxFile`` handles and bounded host-table LRU cache."""
        cache = getattr(self, "_table_row_cache", None)
        if cache is not None:
            try:
                cache.clear()
            except Exception:
                pass
            self._table_row_cache = None
        hx = getattr(self, "_hx", None)
        if hx is not None:
            try:
                hx.close()
            except Exception:
                pass
            self._hx = None

    def __enter__(self) -> "Fitq2SRowHealer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset_to_b0(self) -> None:
        for m in self.dense_packed.values():
            m.reset_delta()
        for ex in self.expert_mods:
            ex.reset_deltas()

    def srow_parameters(self) -> list[nn.Parameter]:
        ps: list[nn.Parameter] = []
        for tn in sorted(self.dense_packed.keys()):
            m = self.dense_packed[tn]
            m.delta.requires_grad_(True)
            ps.append(m.delta)
        for ex in self.expert_mods:
            ex.delta_gu.requires_grad_(True)
            ex.delta_dn.requires_grad_(True)
            ps.extend([ex.delta_gu, ex.delta_dn])
        return ps

    @torch.no_grad()
    def clamp_scales(self) -> None:
        for m in self.dense_packed.values():
            m.delta.clamp_(-DELTA_CLAMP, DELTA_CLAMP)
        for ex in self.expert_mods:
            ex.delta_gu.clamp_(-DELTA_CLAMP, DELTA_CLAMP)
            ex.delta_dn.clamp_(-DELTA_CLAMP, DELTA_CLAMP)

    @torch.no_grad()
    def flat_srow_grads_cpu(self, ps: list[nn.Parameter]) -> torch.Tensor:
        """Pack all FP32 ``s_row`` gradients into one contiguous CPU tensor (CPU-staged DP, 0 P2P)."""
        parts = [
            (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float32, device=self.device))
            for p in ps
        ]
        if not parts:
            return torch.empty(0, dtype=torch.float32)
        return torch.cat(parts, dim=0).to("cpu", non_blocking=False).contiguous()

    @torch.no_grad()
    def load_flat_srow_grads(self, ps: list[nn.Parameter], flat_cpu: torch.Tensor) -> None:
        """Load reduced CPU FP32 gradient vector back into ``p.grad`` in a single H2D copy."""
        if not ps:
            return
        flat_dev = flat_cpu.to(device=self.device, dtype=torch.float32, non_blocking=False)
        off = 0
        for p in ps:
            n = int(p.numel())
            sl = flat_dev[off : off + n].reshape_as(p)
            if p.grad is None:
                p.grad = sl.clone()
            else:
                p.grad.copy_(sl)
            off += n

    @torch.no_grad()
    def srow_param_checksum(self, ps: list[nn.Parameter]) -> str:
        """Exact SHA-256 digest of all trainable FP32 ``delta`` parameters for multi-GPU sync verification."""
        h = hashlib.sha256()
        for p in ps:
            h.update(p.detach().cpu().float().contiguous().numpy().tobytes())
        return h.hexdigest()

    @torch.no_grad()
    def snapshot_state(self) -> dict[str, Any]:
        return {
            "dense_delta": {tn: m.delta.detach().cpu().clone() for tn, m in self.dense_packed.items()},
            "ex_delta_gu": [ex.delta_gu.detach().cpu().clone() for ex in self.expert_mods],
            "ex_delta_dn": [ex.delta_dn.detach().cpu().clone() for ex in self.expert_mods],
        }

    @torch.no_grad()
    def load_snapshot(self, snap: dict[str, Any], *, alpha: float = 1.0) -> None:
        for tn, m in self.dense_packed.items():
            m.delta.copy_((snap["dense_delta"][tn].float() * float(alpha)).clamp(-DELTA_CLAMP, DELTA_CLAMP).to(self.device))
        for ex, d_gu, d_dn in zip(self.expert_mods, snap["ex_delta_gu"], snap["ex_delta_dn"]):
            ex.delta_gu.copy_((d_gu.float() * float(alpha)).clamp(-DELTA_CLAMP, DELTA_CLAMP).to(self.device))
            ex.delta_dn.copy_((d_dn.float() * float(alpha)).clamp(-DELTA_CLAMP, DELTA_CLAMP).to(self.device))

    @torch.no_grad()
    def audit_delta(self) -> dict[str, Any]:
        sq, n_tot, mx = 0.0, 0, 0.0
        for m in self.dense_packed.values():
            d = m.delta.detach().float().clamp(-DELTA_CLAMP, DELTA_CLAMP)
            sq += float(d.pow(2).sum().item())
            n_tot += int(d.numel())
            mx = max(mx, float(d.abs().max().item()))
        for ex in self.expert_mods:
            for d, mk in ((ex.delta_gu, ex.train_mask_gu), (ex.delta_dn, ex.train_mask_dn)):
                dc = d.detach().float().clamp(-DELTA_CLAMP, DELTA_CLAMP) * mk
                sq += float(dc.pow(2).sum().item())
                n_tot += int(mk.sum().item() * d.shape[1])
                mx = max(mx, float(dc.abs().max().item()))
        return {
            "n_params": n_tot,
            "rms_rel_delta": round(math.sqrt(sq / max(1, n_tot)), 6),
            "max_rel_delta": round(mx, 6),
        }

    def export_all_scales_fp32(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for tn, m in self.dense_packed.items():
            out[tn] = m.export_s_row_fp32()
        for ex in self.expert_mods:
            out.update(ex.export_scales_fp32())
        return out

    @torch.no_grad()
    def _embed_rows(self, ids_cpu: torch.Tensor) -> torch.Tensor:
        ids_c = ids_cpu.detach().cpu().long()
        uniq, inv = torch.unique(ids_c.reshape(-1), return_inverse=True)
        sub_w = self.q_embed_w_cpu.index_select(0, uniq).to(device=self.device, dtype=self.dtype)
        sub_ids = inv.reshape_as(ids_c)
        prev_w = self.arch.embed_w
        self.arch.embed_w = sub_w
        try:
            out = self.arch.embed(sub_ids)
        finally:
            self.arch.embed_w = prev_w
        return out.to(device=self.device, dtype=self.dtype)

    def attach_layer_sync_barrier(self, barrier: Any) -> None:
        """Attach a multi-GPU barrier so stream-mode ranks step through layers in lockstep (shared page cache)."""
        self._layer_sync_barrier = barrier

    def drop_all_stream_read_cache(self) -> int:
        """Advise ``MADV_DONTNEED`` + ``POSIX_FADV_DONTNEED`` on all previously streamed layer shards."""
        touched = getattr(self, "_touched_stream_layers", None)
        if not getattr(self, "_drop_read_cache", False) or self._hx is None or not hasattr(self._hx, "drop_layer_streams_cache") or not touched:
            if touched is not None:
                touched.clear()
            return 0
        total = 0
        for old_l in sorted(touched):
            total += int(self._hx.drop_layer_streams_cache(old_l))
        touched.clear()
        return total

    def _run_layer_forward(
        self,
        l: int,
        x: torch.Tensor,
        ids_b: torch.Tensor,
        *,
        app_idx: int | None = None,
    ) -> torch.Tensor:
        if self._layer_sync_active and self._layer_sync_barrier is not None:
            self._layer_sync_barrier.wait()
        if getattr(self, "_drop_read_cache", False) and self._hx is not None and hasattr(self._hx, "drop_layer_streams_cache"):
            touched = getattr(self, "_touched_stream_layers", None)
            if touched is None:
                touched = set()
                self._touched_stream_layers = touched
            # Keep a +/-1 layer window hot for checkpoint recompute + uncheckpointed backward neighbors,
            # while evicting older layers (after peer barrier when synced) so UMA page cache stays bounded.
            evict = [old_l for old_l in touched if abs(old_l - int(l)) > 1]
            for old_l in evict:
                self._hx.drop_layer_streams_cache(old_l)
                touched.discard(old_l)
            touched.add(int(l))
        layer = self.layers[l]
        if l in self._layer_has_hx_tables and self._hx is not None:
            with _hx_host_tables_ctx(
                self.arch, self._hx, l, (), dtype=self.dtype, row_cache=self._table_row_cache
            ):
                if self._sched_info.is_looped and app_idx is not None:
                    return self.arch.run_layer(layer, l, x, ids=ids_b, app=app_idx)
                return self.arch.run_layer(layer, l, x, ids=ids_b)
        if self._sched_info.is_looped and app_idx is not None:
            return self.arch.run_layer(layer, l, x, ids=ids_b, app=app_idx)
        return self.arch.run_layer(layer, l, x, ids=ids_b)

    @torch.no_grad()
    def eval_val(
        self,
        val_cache: dict[str, Any],
        *,
        row_indices: list[int] | None = None,
        eval_bs: int = 4,
        logit_chunk: int = 512,
    ) -> dict[str, Any]:
        """Evaluate KL / rev_KL / top-1 on ``val_cache`` (full set or a multi-GPU shard ``row_indices``)."""
        t0 = time.time()
        clear_a8_ste_memo()
        ids = val_cache["ids"]
        sm = val_cache["score_mask"]
        row_cats = val_cache["row_cats"]
        ref_act = val_cache["ref_final_act"]
        offs = val_cache["row_tok_offs"]
        N_all, S = int(ids.shape[0]), int(ids.shape[1])
        pred_len = S - 1
        rows = list(range(N_all)) if row_indices is None else list(row_indices)
        if not rows:
            return {
                "overall_kl": 0.0,
                "overall_rev_kl": 0.0,
                "domain_macro_kl": 0.0,
                "top1_match_pct": 0.0,
                "hc_flips": 0,
                "n_tokens": 0,
                "kl_sum": 0.0,
                "rev_kl_sum": 0.0,
                "t1_sum": 0.0,
                "by_domain_sums": {},
                "elapsed_s": 0.0,
            }

        q_parts: list[torch.Tensor] = []
        ref_parts: list[torch.Tensor] = []
        row_local_offs = [0]
        for r0 in range(0, len(rows), eval_bs):
            sub = rows[r0 : r0 + eval_bs]
            x = self._embed_rows(ids[sub])
            for app_idx, (l, _pass_idx) in enumerate(self._sched_info.sched):
                x = self._run_layer_forward(l, x, ids[sub], app_idx=app_idx)
            hf = self.arch.final(x)[:, :pred_len, :].reshape(-1, self.D)
            mb = sm[sub].reshape(-1).to(self.device)
            q_parts.append(hf[mb].cpu())
            for r in sub:
                ref_parts.append(ref_act[offs[r] : offs[r + 1]])
                row_local_offs.append(row_local_offs[-1] + (offs[r + 1] - offs[r]))
            del x, hf
        q_act = torch.cat(q_parts, dim=0)
        ref_sub = torch.cat(ref_parts, dim=0)
        del q_parts, ref_parts

        n_tot = int(q_act.shape[0])
        kl_all = torch.empty(n_tot, dtype=torch.float32)
        rkl_all = torch.empty(n_tot, dtype=torch.float32)
        t1_all = torch.empty(n_tot, dtype=torch.float32)
        hc_all = torch.empty(n_tot, dtype=torch.float32)

        oh_dev = self.orig_head.to(self.device, non_blocking=True) if self.orig_head.device != self.device else self.orig_head
        try:
            for c0 in range(0, n_tot, logit_chunk):
                c1 = min(n_tot, c0 + logit_chunk)
                ra = ref_sub[c0:c1].to(self.device, self.dtype)
                qa = q_act[c0:c1].to(self.device, self.dtype)
                ol = self.arch.logits(ra, oh_dev).float()
                ql = compute_head_logits(
                    qa,
                    arch=self.arch,
                    q_head_hi=self.q_head_hi,
                    head_u=self.head_u,
                    a8_block_size=self.a8_block_size,
                )
                lp_o = F.log_softmax(ol, dim=-1)
                lp_q = F.log_softmax(ql, dim=-1)
                p_o = lp_o.exp()
                p_q = lp_q.exp()
                fkl_c = (p_o * (lp_o - lp_q)).sum(dim=-1)
                rkl_c = (p_q * (lp_q - lp_o)).sum(dim=-1)
                if not bool(torch.isfinite(fkl_c).all().item()) or not bool(torch.isfinite(rkl_c).all().item()):
                    raise RuntimeError(
                        f"Non-finite KL in eval_val (tokens {c0}..{c1}/{n_tot}): "
                        f"fwd_bad={int((~torch.isfinite(fkl_c)).sum().item())}, "
                        f"rev_bad={int((~torch.isfinite(rkl_c)).sum().item())}"
                    )
                kl_all[c0:c1] = fkl_c.clamp_min(0.0).cpu()
                rkl_all[c0:c1] = rkl_c.clamp_min(0.0).cpu()
                o_p, o_i = p_o.max(dim=-1)
                q_i = ql.argmax(dim=-1)
                t1_all[c0:c1] = (o_i == q_i).float().cpu()
                hc_all[c0:c1] = ((o_p >= 0.90) & (o_i != q_i)).float().cpu()
        finally:
            if self.orig_head.device != self.device:
                del oh_dev

        by_dom_sums: dict[str, dict[str, float]] = {}
        for idx_local, r in enumerate(rows):
            d = str(row_cats[r]) if r < len(row_cats) else "default"
            a0, a1 = row_local_offs[idx_local], row_local_offs[idx_local + 1]
            if a1 <= a0:
                continue
            cur = by_dom_sums.setdefault(d, {"n_tokens": 0.0, "kl_sum": 0.0, "rev_kl_sum": 0.0, "t1_sum": 0.0, "hc_sum": 0.0})
            cur["n_tokens"] += float(a1 - a0)
            cur["kl_sum"] += float(kl_all[a0:a1].sum().item())
            cur["rev_kl_sum"] += float(rkl_all[a0:a1].sum().item())
            cur["t1_sum"] += float(t1_all[a0:a1].sum().item())
            cur["hc_sum"] += float(hc_all[a0:a1].sum().item())

        return aggregate_val_shards([
            {
                "n_tokens": n_tot,
                "kl_sum": float(kl_all.sum().item()),
                "rev_kl_sum": float(rkl_all.sum().item()),
                "t1_sum": float(t1_all.sum().item()),
                "hc_flips": int(hc_all.sum().item()),
                "by_domain_sums": by_dom_sums,
                "elapsed_s": round(time.time() - t0, 2),
            }
        ])

    def forward_backward_microbatch(
        self,
        rows: list[int],
        train_cache: dict[str, Any],
        *,
        total_step_tokens: int,
        sign: float = 1.0,
        logit_chunk: int = 512,
    ) -> tuple[float, int]:
        """Run one forward + analytic-vocab-KL + selective-checkpoint backward microbatch."""
        clear_a8_ste_memo()
        ids_b = train_cache["ids"][rows]
        sm_b = train_cache["score_mask"][rows]
        offs = train_cache["row_tok_offs"]
        S = int(ids_b.shape[1])
        pred_len = S - 1

        active = torch.nonzero(sm_b.reshape(-1), as_tuple=False).squeeze(-1)
        n_tok = int(active.numel())
        if n_tok == 0:
            return 0.0, 0
        ref_act_b = torch.cat(
            [train_cache["ref_final_act"][offs[r] : offs[r + 1]] for r in rows], dim=0
        ).to(self.device, self.dtype)

        x = self._embed_rows(ids_b).detach().requires_grad_(True)
        for app_idx, (l, _pass_idx) in enumerate(self._sched_info.sched):
            if self.ckpt_mask[l]:
                def _make_fn(layer_idx: int, ids_arg: torch.Tensor, a_idx: int):
                    def _fn(x_in: torch.Tensor) -> torch.Tensor:
                        return self._run_layer_forward(layer_idx, x_in, ids_arg, app_idx=a_idx)
                    return _fn
                x = ckpt_utils.checkpoint(_make_fn(l, ids_b, app_idx), x, use_reentrant=False)
            else:
                x = self._run_layer_forward(l, x, ids_b, app_idx=app_idx)

        hf = self.arch.final(x)[:, :pred_len, :].reshape(-1, self.D)
        act = hf.index_select(0, active.to(self.device))

        act_grad, fwd_sum, _ = chunked_vocab_kl_grad(
            act,
            ref_act_b,
            arch=self.arch,
            orig_head=self.orig_head,
            q_head_hi=self.q_head_hi,
            head_u=self.head_u,
            a8_block_size=self.a8_block_size,
            total_step_tokens=total_step_tokens,
            sign=sign,
            logit_chunk=logit_chunk,
        )
        act.backward(act_grad)
        return fwd_sum, n_tok


def aggregate_val_shards(shards: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-rank sharded validation sums into exact pooled & domain-macro metrics."""
    n_tot = sum(int(s.get("n_tokens", 0)) for s in shards)
    kl_sum = sum(float(s.get("kl_sum", 0.0)) for s in shards)
    rkl_sum = sum(float(s.get("rev_kl_sum", 0.0)) for s in shards)
    t1_sum = sum(float(s.get("t1_sum", 0.0)) for s in shards)
    hc_tot = sum(int(s.get("hc_flips", 0)) for s in shards)
    max_el = max((float(s.get("elapsed_s", 0.0)) for s in shards), default=0.0)

    merged_dom: dict[str, dict[str, float]] = {}
    for s in shards:
        for d, v in (s.get("by_domain_sums") or {}).items():
            cur = merged_dom.setdefault(d, {"n_tokens": 0.0, "kl_sum": 0.0, "rev_kl_sum": 0.0, "t1_sum": 0.0, "hc_sum": 0.0})
            for k in cur:
                cur[k] += float(v.get(k, 0.0))

    by_dom: dict[str, dict[str, Any]] = {}
    for d, v in sorted(merged_dom.items()):
        nt = max(1.0, v["n_tokens"])
        by_dom[d] = {
            "n_tokens": int(v["n_tokens"]),
            "kl_mean": float(v["kl_sum"] / nt),
            "rev_kl_mean": float(v["rev_kl_sum"] / nt),
            "top1_match": float(v["t1_sum"] / nt),
            "hc_flips": int(v["hc_sum"]),
        }
    dom_macro = float(sum(v["kl_mean"] for v in by_dom.values()) / max(1, len(by_dom)))
    return {
        "overall_kl": float(kl_sum / max(1, n_tot)),
        "overall_rev_kl": float(rkl_sum / max(1, n_tot)),
        "domain_macro_kl": dom_macro,
        "top1_match_pct": round(100.0 * float(t1_sum / max(1, n_tot)), 4),
        "hc_flips": hc_tot,
        "n_tokens": n_tot,
        "kl_sum": kl_sum,
        "rev_kl_sum": rkl_sum,
        "t1_sum": t1_sum,
        "by_domain": by_dom,
        "by_domain_sums": merged_dom,
        "elapsed_s": round(max_el, 2),
    }




def run_controls_abc(
    healer: Fitq2SRowHealer,
    train_cache: dict[str, Any],
    val_cache: dict[str, Any],
    b0_val: dict[str, Any],
    b0_exact: dict[str, Any] | None = None,
    *,
    eval_bs: int = 4,
    logit_chunk: int = 512,
) -> dict[str, Any]:
    """Run planted Controls A (lr=0 zero drift), B (ascent -> RED KL blowup), and C (forward match)."""
    b0_kl = float(b0_val["overall_kl"])
    res: dict[str, Any] = {}

    if b0_exact is not None:
        ex_kl = float(b0_exact["overall_kl"])
        diff_c = abs(b0_kl - ex_kl)
        rel_c = diff_c / max(1e-12, abs(ex_kl))
        ctrl_c = {
            "healer_b0_kl": round(b0_kl, 6),
            "exact_stream_b0_kl": round(ex_kl, 6),
            "abs_diff": round(diff_c, 6),
            "rel_diff_pct": round(100.0 * rel_c, 3),
            "status": "PASS" if (diff_c < 0.005 or rel_c < 0.02) else "FAIL",
        }
        res["control_C"] = ctrl_c
        if ctrl_c["status"] != "PASS":
            raise RuntimeError(f"Control C FAILED: {ctrl_c}")

    # Control A: lr=0 -> exact 0 drift, live grad_norm > 0
    healer.reset_to_b0()
    ps = healer.srow_parameters()
    opt_a = torch.optim.AdamW(ps, lr=0.0, weight_decay=0.0)
    sm = train_cache["score_mask"]
    opt_a.zero_grad(set_to_none=True)
    healer.forward_backward_microbatch(
        [0], train_cache, total_step_tokens=int(sm[[0]].sum().item()), logit_chunk=logit_chunk
    )
    gn = math.sqrt(sum(float(p.grad.float().pow(2).sum().item()) for p in ps if p.grad is not None))
    opt_a.step()
    drift_a = healer.audit_delta()
    ev_a = healer.eval_val(val_cache, eval_bs=eval_bs, logit_chunk=logit_chunk)
    dkl_a = abs(float(ev_a["overall_kl"]) - b0_kl)
    ctrl_a = {
        "max_rel_delta": drift_a["max_rel_delta"],
        "delta_kl": round(dkl_a, 8),
        "grad_norm": round(gn, 6),
        "status": "PASS" if (drift_a["max_rel_delta"] == 0.0 and dkl_a < 1e-6 and gn > 0.0) else "FAIL",
    }
    res["control_A"] = ctrl_a
    del opt_a
    if ctrl_a["status"] != "PASS":
        raise RuntimeError(f"Control A FAILED: {ctrl_a}")

    # Control B: Planted ascent (sign=-1) -> RED KL blowup detected
    healer.reset_to_b0()
    ps = healer.srow_parameters()
    opt_b = torch.optim.Adam(ps, lr=1e-2)
    n_tr = int(sm.shape[0])
    for s in range(min(5, max(2, n_tr))):
        b_rows = [s % n_tr]
        opt_b.zero_grad(set_to_none=True)
        healer.forward_backward_microbatch(
            b_rows,
            train_cache,
            total_step_tokens=int(sm[b_rows].sum().item()),
            sign=-1.0,
            logit_chunk=logit_chunk,
        )
        opt_b.step()
    ev_b = healer.eval_val(val_cache, eval_bs=eval_bs, logit_chunk=logit_chunk)
    dkl_b = float(ev_b["overall_kl"]) - b0_kl
    ctrl_b = {
        "b0_kl": round(b0_kl, 6),
        "after_ascent_kl": round(float(ev_b["overall_kl"]), 6),
        "delta_kl": round(dkl_b, 6),
        "status": "RED_DETECTED_PASS" if dkl_b > 1e-4 else "FAIL",
    }
    res["control_B"] = ctrl_b
    del opt_b
    healer.reset_to_b0()
    return res


def train_srow_healing(
    healer: Fitq2SRowHealer,
    train_cache: dict[str, Any],
    val_cache: dict[str, Any],
    b0_val: dict[str, Any],
    *,
    cfg: HealConfig,
    micro_bs: int,
    eval_bs: int,
    logit_chunk: int,
    rank: int = 0,
    world_size: int = 1,
    grad_sync_fn: Callable[[list[nn.Parameter]], None] | None = None,
    val_eval_fn: Callable[[], dict[str, Any]] | None = None,
    guard_val_cache: dict[str, Any] | None = None,
    guard_val_eval_fn: Callable[[], dict[str, Any]] | None = None,
    guard_max_regress_pct: float = 0.5,
    eval_ckpt_dir: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unified 1-GPU / Multi-GPU FP32 ``s_row`` training loop with smart early-stop and fast alpha sweep."""
    t0 = time.time()
    if healer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(healer.device)
    healer.reset_to_b0()
    ps = healer.srow_parameters()
    opt = torch.optim.AdamW(ps, lr=cfg.lr_max, weight_decay=cfg.weight_decay)

    rng = random.Random(cfg.seed)
    n_tr = int(train_cache["ids"].shape[0])
    sm_tr = train_cache["score_mask"]
    order_pool: list[int] = []

    def _do_val() -> dict[str, Any]:
        if val_eval_fn is not None:
            return val_eval_fn()
        return healer.eval_val(val_cache, eval_bs=eval_bs, logit_chunk=logit_chunk)

    has_guard = (guard_val_eval_fn is not None) or (guard_val_cache is not None)

    def _do_guard_val() -> dict[str, Any] | None:
        if not has_guard:
            return None
        if guard_val_eval_fn is not None:
            return guard_val_eval_fn()
        assert guard_val_cache is not None
        return healer.eval_val(guard_val_cache, eval_bs=eval_bs, logit_chunk=logit_chunk)

    b0_guard = _do_guard_val()
    b0_guard_kl = float(b0_guard["overall_kl"]) if b0_guard is not None else None
    guard_limit = (
        b0_guard_kl * (1.0 + max(0.0, float(guard_max_regress_pct)) / 100.0)
        if b0_guard_kl is not None
        else None
    )
    best_guard_kl = b0_guard_kl
    guard_rejected_steps = 0

    b0_kl = float(b0_val["overall_kl"])
    best_kl = b0_kl
    best_step = 0
    best_snap = healer.snapshot_state()
    best_val = dict(b0_val)
    best_unguarded_kl = b0_kl
    best_unguarded_step = 0
    best_unguarded_snap: dict[str, Any] | None = None
    eval_ckpt_p = Path(eval_ckpt_dir) if eval_ckpt_dir is not None else None
    trace: list[dict[str, Any]] = []
    no_improve_evals = 0
    steps_run = 0
    train_only_s = 0.0

    for step in range(1, cfg.steps + 1):
        t_step0 = time.time()
        if cfg.warmup_steps > 0 and step <= cfg.warmup_steps:
            cur_lr = cfg.lr_max * float(step) / float(cfg.warmup_steps)
        else:
            rem = max(1, cfg.steps - cfg.warmup_steps)
            frac = float(step - cfg.warmup_steps) / float(rem)
            cur_lr = cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if len(order_pool) < cfg.batch_rows:
            fresh = list(range(n_tr))
            rng.shuffle(fresh)
            order_pool.extend(fresh)
        step_rows = order_pool[: cfg.batch_rows]
        order_pool = order_pool[cfg.batch_rows :]
        step_toks = int(sm_tr[step_rows].sum().item())

        # Data-parallel contiguous row slice for this rank (matches 1-GPU microbatch pairing!)
        base_r = len(step_rows) // world_size
        rem_r = len(step_rows) % world_size
        s0 = rank * base_r + min(rank, rem_r)
        s1 = s0 + base_r + (1 if rank < rem_r else 0)
        local_rows = step_rows[s0:s1]

        opt.zero_grad(set_to_none=True)
        fwd_s, tok_s = 0.0, 0
        for mb0 in range(0, len(local_rows), micro_bs):
            mb_rows = local_rows[mb0 : mb0 + micro_bs]
            f_s, t_n = healer.forward_backward_microbatch(
                mb_rows,
                train_cache,
                total_step_tokens=step_toks,
                sign=1.0,
                logit_chunk=logit_chunk,
            )
            fwd_s += f_s
            tok_s += t_n

        if grad_sync_fn is not None:
            grad_sync_fn(ps)
        if hasattr(healer, "drop_all_stream_read_cache"):
            healer.drop_all_stream_read_cache()

        for idx_p, p in enumerate(ps):
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                n_bad = int((~torch.isfinite(p.grad)).sum().item())
                raise RuntimeError(
                    f"Non-finite s_row gradient at step {step} (param_idx={idx_p}, shape={tuple(p.shape)}, "
                    f"n_bad={n_bad}); aborting before optimizer step to prevent NaN poisoning"
                )
        grad_norm = torch.nn.utils.clip_grad_norm_(ps, max_norm=1.0)
        if not bool(torch.isfinite(grad_norm).all().item()):
            raise RuntimeError(
                f"Non-finite global s_row gradient norm ({grad_norm}) at step {step}; "
                "aborting before optimizer step to prevent NaN poisoning"
            )
        opt.step()
        healer.clamp_scales()
        steps_run = step
        step_dt = time.time() - t_step0
        train_only_s += step_dt

        if rank == 0 and step in (1, 2):
            print(
                f"  [fitq heal s={step:03d}/{cfg.steps}] train_fwd_kl={fwd_s / max(1, tok_s):.5f} "
                f"step_s={step_dt:.2f}s (ranks={world_size}, micro_bs={micro_bs})",
                flush=True,
            )

        do_eval = (cfg.eval_every > 0 and (step % cfg.eval_every == 0)) or (step == cfg.steps)
        if do_eval:
            ev = _do_val()
            v_kl = float(ev["overall_kl"])
            if not math.isfinite(v_kl):
                raise RuntimeError(f"Non-finite validation KL ({v_kl}) at step {step}")
            d_pct = 100.0 * (v_kl - b0_kl) / max(1e-12, b0_kl)
            dm_pct = 100.0 * (float(ev["domain_macro_kl"]) - float(b0_val["domain_macro_kl"])) / max(1e-12, float(b0_val["domain_macro_kl"]))
            g_ev = _do_guard_val()
            g_kl = float(g_ev["overall_kl"]) if g_ev is not None else None
            if g_kl is not None and not math.isfinite(g_kl):
                raise RuntimeError(f"Non-finite guard validation KL ({g_kl}) at step {step}")
            g_ok = True if (g_kl is None or guard_limit is None) else (g_kl <= guard_limit + 1e-12)
            drift = healer.audit_delta()
            rec = {
                "step": step,
                "lr": round(cur_lr, 6),
                "train_fwd_kl": round(fwd_s / max(1, tok_s), 5),
                "val_kl": round(v_kl, 6),
                "val_kl_delta_pct": round(d_pct, 3),
                "val_macro_delta_pct": round(dm_pct, 3),
                "rms_delta": drift["rms_rel_delta"],
                "max_delta": drift["max_rel_delta"],
                "elapsed_s": round(time.time() - t0, 1),
                "avg_step_s": round(train_only_s / max(1, steps_run), 3),
            }
            if g_kl is not None and b0_guard_kl is not None:
                rec["guard_val_kl"] = round(g_kl, 6)
                rec["guard_val_delta_pct"] = round(100.0 * (g_kl - b0_guard_kl) / max(1e-12, b0_guard_kl), 3)
                rec["guard_ok"] = bool(g_ok)
            trace.append(rec)
            if rank == 0:
                g_msg = ""
                if g_kl is not None and b0_guard_kl is not None:
                    gd = 100.0 * (g_kl - b0_guard_kl) / max(1e-12, b0_guard_kl)
                    g_msg = f" guard={g_kl:.5f} ({gd:+.2f}%, {'OK' if g_ok else 'REJECT'})"
                print(
                    f"  [fitq heal s={step:03d}/{cfg.steps}] lr={cur_lr:.2e} val_kl={v_kl:.5f} "
                    f"({d_pct:+.2f}%, macro {dm_pct:+.2f}%){g_msg} rms_d={drift['rms_rel_delta']:.5f} "
                    f"avg_step={rec['avg_step_s']:.2f}s t={rec['elapsed_s']:.1f}s",
                    flush=True,
                )
            if rank == 0 and eval_ckpt_p is not None and hasattr(healer, "export_all_scales_fp32"):
                try:
                    from safetensors.torch import save_file as _save_st_file

                    eval_ckpt_p.mkdir(parents=True, exist_ok=True)
                    scales_out = healer.export_all_scales_fp32()
                    if scales_out:
                        ck_p = eval_ckpt_p / f"eval_step_{step:03d}.safetensors"
                        tmp_ck = ck_p.with_name(ck_p.name + ".tmp")
                        ck_meta = {
                            "format": "fitq2-srow-eval-ckpt/1",
                            "step": str(step),
                            "lr": f"{cur_lr:.8g}",
                            "val_kl": f"{v_kl:.8f}",
                            "val_kl_delta_pct": f"{d_pct:.4f}",
                            "guard_ok": "1" if g_ok else "0",
                        }
                        if g_kl is not None:
                            ck_meta["guard_val_kl"] = f"{g_kl:.8f}"
                        _save_st_file(scales_out, str(tmp_ck), metadata=ck_meta)
                        os.replace(tmp_ck, ck_p)
                        del scales_out
                        print(f"  [fitq heal s={step:03d}/{cfg.steps}] saved eval snapshot -> {ck_p}", flush=True)
                except Exception as exc:
                    print(f"  [fitq heal s={step:03d}/{cfg.steps}] warn: failed to save eval snapshot: {exc}", flush=True)
            if v_kl < best_unguarded_kl - 1e-6:
                best_unguarded_kl = v_kl
                best_unguarded_step = step
                best_unguarded_snap = healer.snapshot_state()
            if v_kl < best_kl - 1e-6 and g_ok:
                best_kl = v_kl
                best_step = step
                best_snap = healer.snapshot_state()
                best_val = ev
                best_guard_kl = g_kl
                no_improve_evals = 0
            else:
                if v_kl < best_kl - 1e-6 and not g_ok:
                    guard_rejected_steps += 1
                no_improve_evals += 1
                if cfg.early_stop_patience > 0 and no_improve_evals >= cfg.early_stop_patience:
                    if rank == 0:
                        print(
                            f"  [fitq heal] Early stop at step {step} (best_step={best_step}, best_val_kl={best_kl:.5f})",
                            flush=True,
                        )
                    break

    # Fast alpha damping sweep:
    # - Normal path (best_step > 0): skip re-evaluating alpha=1.0 when 1.0 is in cfg.alpha_candidates.
    #   If 1.0 is explicitly omitted (e.g. --alpha 0.75), select strictly among cfg.alpha_candidates.
    # - Guard fallback path (best_step == 0 but best_unguarded_step > 0): sweep damped alphas (< 1.0,
    #   including 0.5 and 0.25) on best_unguarded_snap to find a damped blend that satisfies the guard.
    allow_full_alpha = any(abs(float(a) - 1.0) < 1e-9 for a in cfg.alpha_candidates)
    best_alpha = 1.0 if (best_step > 0 and allow_full_alpha) else 0.0
    alpha_sweep: dict[str, dict[str, Any]] = {}
    if best_step > 0:
        cand_step = best_step
        cand_snap = best_snap
        if not allow_full_alpha:
            best_kl = b0_kl
            best_step = 0
            best_alpha = 0.0
            best_val = dict(b0_val)
            best_guard_kl = b0_guard_kl
        for alpha in cfg.alpha_candidates:
            if abs(float(alpha) - 1.0) < 1e-9:
                d_pct = 100.0 * (float(best_val["overall_kl"]) - b0_kl) / max(1e-12, b0_kl)
                a_entry: dict[str, Any] = {
                    "val_kl": round(float(best_val["overall_kl"]), 6),
                    "val_kl_delta_pct": round(d_pct, 3),
                    "reused_best_eval": True,
                }
                if best_guard_kl is not None and b0_guard_kl is not None:
                    a_entry["guard_val_kl"] = round(best_guard_kl, 6)
                    a_entry["guard_ok"] = True
                alpha_sweep["1.0"] = a_entry
                continue
            healer.load_snapshot(cand_snap, alpha=float(alpha))
            ev_a = _do_val()
            a_kl = float(ev_a["overall_kl"])
            d_pct = 100.0 * (a_kl - b0_kl) / max(1e-12, b0_kl)
            g_a_ev = _do_guard_val()
            g_a_kl = float(g_a_ev["overall_kl"]) if g_a_ev is not None else None
            g_a_ok = True if (g_a_kl is None or guard_limit is None) else (g_a_kl <= guard_limit + 1e-12)
            a_entry = {"val_kl": round(a_kl, 6), "val_kl_delta_pct": round(d_pct, 3)}
            if g_a_kl is not None:
                a_entry["guard_val_kl"] = round(g_a_kl, 6)
                a_entry["guard_ok"] = bool(g_a_ok)
            alpha_sweep[str(alpha)] = a_entry
            if rank == 0:
                g_txt = ""
                if g_a_kl is not None and b0_guard_kl is not None:
                    gd = 100.0 * (g_a_kl - b0_guard_kl) / max(1e-12, b0_guard_kl)
                    g_txt = f" guard={g_a_kl:.5f} ({gd:+.2f}%, {'OK' if g_a_ok else 'REJECT'})"
                print(
                    f"  [fitq heal alpha={alpha}] val_kl={a_kl:.5f} ({d_pct:+.2f}%){g_txt}",
                    flush=True,
                )
            if a_kl < best_kl - 1e-6 and g_a_ok:
                best_kl = a_kl
                best_step = cand_step
                best_alpha = float(alpha)
                best_snap = cand_snap
                best_val = ev_a
                best_guard_kl = g_a_kl
    if best_step == 0 and best_unguarded_step > 0 and best_unguarded_snap is not None and has_guard:
        fallback_alphas = [float(a) for a in cfg.alpha_candidates if abs(float(a) - 1.0) >= 1e-9]
        if not getattr(cfg, "alpha_candidates_explicit", False):
            for extra_a in (0.5, 0.25):
                if all(abs(a - extra_a) >= 1e-9 for a in fallback_alphas):
                    fallback_alphas.append(extra_a)
        fallback_alphas = [a for a in fallback_alphas if str(a) not in alpha_sweep]
        if rank == 0 and fallback_alphas:
            print(
                f"  [fitq heal] Guard rejected primary candidates; running damped fallback sweep "
                f"(step={best_unguarded_step}, alphas={fallback_alphas})...",
                flush=True,
            )
        for alpha in fallback_alphas:
            healer.load_snapshot(best_unguarded_snap, alpha=float(alpha))
            ev_a = _do_val()
            a_kl = float(ev_a["overall_kl"])
            d_pct = 100.0 * (a_kl - b0_kl) / max(1e-12, b0_kl)
            g_a_ev = _do_guard_val()
            g_a_kl = float(g_a_ev["overall_kl"]) if g_a_ev is not None else None
            g_a_ok = True if (g_a_kl is None or guard_limit is None) else (g_a_kl <= guard_limit + 1e-12)
            a_entry = {
                "val_kl": round(a_kl, 6),
                "val_kl_delta_pct": round(d_pct, 3),
                "fallback_from_step": int(best_unguarded_step),
            }
            if g_a_kl is not None:
                a_entry["guard_val_kl"] = round(g_a_kl, 6)
                a_entry["guard_ok"] = bool(g_a_ok)
            alpha_sweep[str(alpha)] = a_entry
            if rank == 0:
                g_txt = ""
                if g_a_kl is not None and b0_guard_kl is not None:
                    gd = 100.0 * (g_a_kl - b0_guard_kl) / max(1e-12, b0_guard_kl)
                    g_txt = f" guard={g_a_kl:.5f} ({gd:+.2f}%, {'OK' if g_a_ok else 'REJECT'})"
                print(
                    f"  [fitq heal fallback alpha={alpha}] val_kl={a_kl:.5f} ({d_pct:+.2f}%){g_txt}",
                    flush=True,
                )
            if a_kl < best_kl - 1e-6 and g_a_ok:
                best_kl = a_kl
                best_step = best_unguarded_step
                best_alpha = float(alpha)
                best_snap = best_unguarded_snap
                best_val = ev_a
                best_guard_kl = g_a_kl

    healer.load_snapshot(best_snap, alpha=best_alpha)
    final_snap = healer.snapshot_state()
    elapsed_s = round(time.time() - t0, 2)
    peak_vram = (
        round(torch.cuda.max_memory_allocated(healer.device) / float(1 << 30), 3)
        if healer.device.type == "cuda"
        else 0.0
    )
    del opt
    gc.collect()
    if healer.device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "steps_run": steps_run,
        "best_step": best_step,
        "best_alpha": best_alpha,
        "b0_val_kl": round(b0_kl, 6),
        "best_val_kl": round(best_kl, 6),
        "best_val_kl_delta_pct": round(100.0 * (best_kl - b0_kl) / max(1e-12, b0_kl), 3),
        "best_val_macro_delta_pct": round(
            100.0 * (float(best_val["domain_macro_kl"]) - float(b0_val["domain_macro_kl"])) / max(1e-12, float(b0_val["domain_macro_kl"])),
            3,
        ),
        "alpha_sweep": alpha_sweep,
        "drift": healer.audit_delta(),
        "train_only_s": round(train_only_s, 2),
        "sec_per_step": round(train_only_s / max(1, steps_run), 3),
        "elapsed_s": elapsed_s,
        "peak_vram_gib": peak_vram,
        "peak_host_ram_gib": _read_vm_hwm_gib(),
        "trace": trace,
    }
    if has_guard and b0_guard_kl is not None:
        summary["guard_b0_kl"] = round(b0_guard_kl, 6)
        summary["guard_best_kl"] = round(float(best_guard_kl if best_guard_kl is not None else b0_guard_kl), 6)
        summary["guard_max_regress_pct"] = float(guard_max_regress_pct)
        summary["guard_rejected_steps"] = int(guard_rejected_steps)
        summary["guard_rejected"] = bool(best_step == 0 and guard_rejected_steps > 0)
    return summary, final_snap


def heal_checkpoint(
    orig_dir: Path | str,
    quant_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    in_place: bool = False,
    text_path: Path | str | None = None,
    val_path: Path | str | None = None,
    guard_text_path: Path | str | None = None,
    teacher_cache_path: Path | str | None = None,
    work_dir: Path | str | None = None,
    gpus: list[str] | None = None,
    device: str = "auto",
    cfg: HealConfig | None = None,
) -> HealResult:
    """End-to-end FITQ 2.0 FP32 ``s_row`` healing (auto-dispatches 1-GPU or CPU-staged multi-GPU)."""
    disable_matmul_tf32()
    t_total0 = time.time()
    eff_cfg = cfg or HealConfig()
    orig_p = Path(orig_dir)
    if not orig_p.is_dir():
        from fitq.plan import resolve_model_dir
        orig_p = resolve_model_dir(orig_dir)
    quant_p = Path(quant_dir)
    refuse_ragged_decoder_layers(quant_p, "fitq heal")
    work_p = Path(work_dir) if work_dir is not None else (
        (Path(out_dir).with_suffix(".heal_work") if out_dir is not None else quant_p.with_suffix(".heal_work"))
    )
    work_p.mkdir(parents=True, exist_ok=True)

    if gpus and len(gpus) > 1:
        from fitq.heal.multi_gpu import heal_checkpoint_multi_gpu
        return heal_checkpoint_multi_gpu(
            orig_p,
            quant_p,
            out_dir=Path(out_dir) if out_dir is not None else None,
            in_place=in_place,
            text_path=text_path,
            val_path=val_path,
            guard_text_path=guard_text_path,
            teacher_cache_path=teacher_cache_path,
            work_dir=work_p,
            gpus=list(gpus),
            cfg=eff_cfg,
        )

    # Single-GPU (or CPU) path
    if device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    from fitq.heal.teacher import teacher_cache_is_current

    tcache_p = Path(teacher_cache_path) if teacher_cache_path is not None else (work_p / f"teacher_cache_{orig_p.name}.pt")
    if (
        teacher_cache_path is not None
        and text_path is None
        and val_path is None
        and guard_text_path is None
        and teacher_cache_is_current(
            tcache_p,
            expected_orig_dir=orig_p,
            expected_seq_len=eff_cfg.seq_len,
            expected_train_rows=eff_cfg.train_rows,
            expected_val_rows=eff_cfg.val_rows,
        )
    ):
        tcache = load_teacher_cache(tcache_p)
    else:
        tr_src, va_src = prepare_train_val_splits(
            text_path, val_path, work_p,
            train_rows=eff_cfg.train_rows, val_rows=eff_cfg.val_rows, seed=42,
        )
        tcache = build_teacher_cache(
            orig_p, tr_src, va_src, tcache_p,
            device=dev, train_rows=eff_cfg.train_rows, val_rows=eff_cfg.val_rows,
            seq_len=eff_cfg.seq_len,
            eval_bs=max(1, int(eff_cfg.eval_bs)) if eff_cfg.eval_bs is not None else 4,
            trust_remote_code=eff_cfg.trust_remote_code,
            guard_src=Path(guard_text_path) if guard_text_path is not None else None,
            guard_rows=eff_cfg.guard_rows,
        )

    vplan = plan_vram_config(
        orig_p,
        quant_p,
        device=dev,
        local_batch_rows=eff_cfg.batch_rows,
        seq_len=eff_cfg.seq_len,
        cfg=eff_cfg,
        world_size=1,
    )
    print(
        f"[fitq heal] plan: mode={vplan['weight_mode']} "
        f"(free_vram={vplan['free_vram_gib']:.1f}/{vplan['total_vram_gib']:.1f} GiB, "
        f"host_ram_avail={vplan['host_ram_avail_gib']:.1f} GiB, q={vplan['q_bytes_gib']:.1f} GiB, "
        f"unified={vplan['unified_memory']}) -> est_vram={vplan['est_vram_gib']:.1f} GiB, "
        f"est_host_ram={vplan['est_host_ram_gib']:.1f} GiB, micro_bs={vplan['micro_bs']}, "
        f"ckpt={vplan['n_checkpointed_layers']}/{vplan['n_layers']}L, eval_bs={vplan['eval_bs']}, "
        f"logit_chunk={vplan['logit_chunk']}",
        flush=True,
    )

    healer = Fitq2SRowHealer(
        orig_p,
        quant_p,
        device=dev,
        offload_q=vplan["offload_q"],
        stream_packed=vplan["stream_packed"],
        pin_offload_q=vplan["pin_offload_q"],
        ckpt_mask=vplan["ckpt_mask"],
    )
    try:
        b0_val = healer.eval_val(tcache["val"], eval_bs=vplan["eval_bs"], logit_chunk=vplan["logit_chunk"])
        print(
            f"[fitq heal] B0 val_kl={b0_val['overall_kl']:.6f} macro={b0_val['domain_macro_kl']:.6f} "
            f"top1={b0_val['top1_match_pct']:.2f}% ({b0_val['elapsed_s']:.1f}s)",
            flush=True,
        )

        controls = None
        if eff_cfg.run_controls:
            controls = run_controls_abc(
                healer, tcache["train"], tcache["val"], b0_val,
                eval_bs=vplan["eval_bs"], logit_chunk=vplan["logit_chunk"],
            )

        summary, best_snap = train_srow_healing(
            healer,
            tcache["train"],
            tcache["val"],
            b0_val,
            cfg=eff_cfg,
            micro_bs=vplan["micro_bs"],
            eval_bs=vplan["eval_bs"],
            logit_chunk=vplan["logit_chunk"],
            guard_val_cache=tcache.get("guard_val"),
            guard_max_regress_pct=eff_cfg.guard_max_regress_pct,
            eval_ckpt_dir=work_p / "eval_ckpts",
        )
        healer.load_snapshot(best_snap, alpha=1.0)
        healed_scales = healer.export_all_scales_fp32()
    finally:
        healer.close()
    del healer
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    patch_rcpt = None
    if out_dir is not None or in_place:
        patch_rcpt = patch_fitq2_srow(
            quant_p,
            Path(out_dir) if out_dir is not None else None,
            healed_scales,
            in_place=in_place,
            write_sha256=True,
        )
        print(
            f"[fitq heal] Patched +0 B FP32 s_row ({patch_rcpt['patched_packed_scales']} tensors, "
            f"sharded={patch_rcpt['sharded']}, verify_errors=0) -> {patch_rcpt['out_path']} ({patch_rcpt['elapsed_s']:.1f}s)",
            flush=True,
        )

    return HealResult(
        ok=True,
        b0_val_kl=summary["b0_val_kl"],
        best_val_kl=summary["best_val_kl"],
        best_val_kl_delta_pct=summary["best_val_kl_delta_pct"],
        best_step=summary["best_step"],
        best_alpha=summary["best_alpha"],
        steps_run=summary["steps_run"],
        n_gpus=1,
        sec_per_step=summary["sec_per_step"],
        train_elapsed_s=summary["elapsed_s"],
        total_elapsed_s=round(time.time() - t_total0, 2),
        peak_vram_gib=summary["peak_vram_gib"],
        vram_plan={k: v for k, v in vplan.items() if k != "ckpt_mask"},
        alpha_sweep=summary["alpha_sweep"],
        trace=summary["trace"],
        patch_receipt=patch_rcpt,
        controls=controls,
        guard_b0_kl=summary.get("guard_b0_kl"),
        guard_best_kl=summary.get("guard_best_kl"),
        guard_rejected=summary.get("guard_rejected"),
    )
