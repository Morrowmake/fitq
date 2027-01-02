# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical ``FamilyAdapter`` ABC for every FITQ model family (both HF ``DecoderArch`` and custom adapters)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import contextlib
import gc
import importlib
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any

import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.ckpt import Checkpoint
from fitq.convert.families._common import (
    DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES,
    DEFAULT_OFFLOAD_HEADROOM_BYTES,
    DEFAULT_OFFLOAD_TAP_CHUNK,
    EXPERT_SOURCE_MODES,
    OFFLOAD_EXPERTS_MODES,
    _attr,
    dispatch_grouped_experts,
    estimate_moe_working_bytes,
    fill_module,
    grouped_experts_forward,
    offloaded_experts_batch_forward,
    pin_router,
    read_layer_tensors,
    refuse_empty_buffers,
    set_module_tensor,
)
from fitq.convert.settings import DEFAULT_FP32_LEAVES, SettingsError, discover_hf_classes, for_model

_EXPERT_MMAP_LOGGED_KEYS: set[tuple[int, int]] = set()


class FamilyAdapter(ABC):
    """Canonical lifecycle contract for every FITQ model family."""

    CODE_PATH: str = ""
    FP32_PARAMS: frozenset[str] = frozenset()
    _KEEP_FP32_LEAVES: frozenset[str] = DEFAULT_FP32_LEAVES
    read_pool = None
    offload_experts: str = "auto"
    offload_expert_chunk: int | None = None
    expert_source: str = "copy"
    # Families whose read_layer serves checkpoint routed experts directly (or as strided views of the
    # checkpoint's own pages without renaming/restacking/concatenating) opt in by setting this True.
    expert_source_mmap_ok: bool = False
    offload_tap_chunk: int | None = None
    # False = this run never allocates ExpertTap/expert_hessians buffers (e.g. hout --experts off):
    # _plan_layer_offload then plans without the tap term; None/True = unknown or present (conservative default).
    expert_taps_alloc: bool | None = None
    # Multiplier applied to routed-expert VRAM footprint in _plan_layer_offload (e.g. 2.0 for BF16 A8 eval hi+lo).
    expert_vram_mult: float = 1.0
    offload_vram_headroom_bytes: int = DEFAULT_OFFLOAD_HEADROOM_BYTES
    offload_chunk_budget_bytes: int = DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES
    offload_log = None
    offload_phase: str = "full"
    _offload_free_vram_override: int | None = None
    shared_expert_store = None

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        self.cfg, self.model_type, self.tc = self._load_config()
        self._validate_code_path()
        self.M = self._import_transformers_module()
        if str(self.dev).startswith("cuda"):
            from fitq.convert.runtime.gdn_fast import install_fast_gdn

            install_fast_gdn(self.M)
        self._resolve_classes()
        self._configure_text_config()
        self.check_layer_types()
        self.n_layers = int(st.value(self.tc, "layers"))
        self.D = int(st.value(self.tc, "hidden_size"))
        self.W = self.D
        self.moe = st.moe
        self.tied = self._detect_tied_embeddings()
        self.head_name = self._resolve_head_name()
        self.keep_fp32 = self._discover_keep_fp32()
        self._init_carry()
        self._load_ends()
        self._init_rotary()
        self._kw: dict = {}

    # ---- Overridable init hooks ---------------------------------------------------------------------------------------
    def _load_config(self) -> tuple[Any, str, Any]:
        from transformers import AutoConfig

        trust_rc = os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
        cfg = AutoConfig.from_pretrained(self.path, trust_remote_code=trust_rc)
        tc_key = self.st.arch.get("text_config")
        tc = getattr(cfg, tc_key) if tc_key else cfg
        return cfg, cfg.model_type, tc

    def _validate_code_path(self) -> None:
        if self.model_type not in self.st.model_types or self.st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(
                f"{self.path}: model_type {self.model_type!r} with settings {self.st.name} "
                f"(code path {self.st.arch['code_path']}) is not a {type(self).__name__} model"
            )

    def _import_transformers_module(self):
        mod_name = self.st.arch.get("transformers_module")
        if not mod_name:
            return None
        if mod_name == "auto":
            mod_name, _, _ = discover_hf_classes(self.model_type, self.config_json())
        try:
            return importlib.import_module(mod_name)
        except ImportError as e:
            raise SettingsError(
                f"{self.path}: cannot import transformers module {mod_name!r} for model_type={self.model_type!r} ({e}); "
                f"upgrade transformers or pass --model-settings FILE"
            ) from None

    def _resolve_classes(self) -> None:
        if self.M is None:
            self.Layer = self.Norm = self.Rot = None
            return
        M = self.M
        c = dict(self.st.arch.get("classes") or {})
        if self.st.arch.get("transformers_module") == "auto":
            _, disc_c, _ = discover_hf_classes(self.model_type, self.config_json())
            for rk, rv in disc_c.items():
                c.setdefault(rk, rv)

        def _resolve(role_key: str, suffixes: tuple[str, ...]):
            cname = c.get(role_key)
            if isinstance(cname, str) and hasattr(M, cname):
                return getattr(M, cname)
            cands = [k for k in dir(M) if isinstance(getattr(M, k, None), type) and k.endswith(suffixes)]
            if cands:
                return getattr(M, sorted(cands, key=len)[0])
            raise SettingsError(
                f"{self.path}: class {cname!r} ({role_key}) not found in {M.__name__} for model_type={self.model_type!r}; "
                f"pass --model-settings FILE"
            )

        self.Layer = _resolve("layer", ("DecoderLayer",))
        self.Norm = _resolve("norm", ("RMSNorm", "LayerNorm"))
        self.Rot = _resolve("rotary", ("RotaryEmbedding",))

    def _configure_text_config(self) -> None:
        if self.tc is not None and not isinstance(self.tc, dict):
            self.tc._attn_implementation = "sdpa"
            self.tc.use_cache = False

    def _detect_tied_embeddings(self) -> bool:
        if isinstance(self.cfg, dict):
            return bool(self.cfg.get("tie_word_embeddings", False) or (self.tc.get("tie_word_embeddings", False) if isinstance(self.tc, dict) else False))
        return bool(getattr(self.cfg, "tie_word_embeddings", False) or getattr(self.tc, "tie_word_embeddings", False))

    def _resolve_head_name(self) -> str:
        st = self.st
        if self.ck.has(st.head_name):
            return st.head_name
        if not self.tied:
            raise KeyError(f"{self.path}: no {st.head_name} and the config does not tie the embeddings")
        return st.embedding_name

    def _discover_keep_fp32(self) -> tuple[str, ...]:
        if self.M is None:
            return ()
        keep: list[str] = []
        for obj in vars(self.M).values():
            if isinstance(obj, type) and obj.__name__.endswith("PreTrainedModel"):
                strict = getattr(obj, "_keep_in_fp32_modules_strict", None)
                if strict:
                    keep.extend(str(k) for k in strict)
        return tuple(dict.fromkeys(keep))

    def _init_carry(self) -> None:
        pass

    def _load_ends(self) -> None:
        st = self.st
        self.embed_w = self.ck.get(st.embedding_name).to(self.dev, self.dtype)
        norm_eps = (
            self.tc.get("rms_norm_eps") if isinstance(self.tc, dict) else getattr(self.tc, "rms_norm_eps", None)
        )
        if norm_eps is None:
            norm_eps = (
                self.tc.get("layer_norm_eps", 1e-5) if isinstance(self.tc, dict) else getattr(self.tc, "layer_norm_eps", 1e-5)
            )
        with torch.device("meta"):
            norm = self.Norm(self.D, eps=norm_eps)
        norm = norm.to(self.dtype)
        norm_params = dict(norm.named_parameters())
        norm_filled: set[str] = set()
        if "weight" in norm_params:
            set_module_tensor(norm, "weight", self.ck.get(st.final_norm_name).to(self.dev, self.dtype))
            norm_filled.add("weight")
        if "bias" in norm_params and st.final_norm_name.endswith(".weight"):
            bias_k = st.final_norm_name[: -len(".weight")] + ".bias"
            if self.ck.has(bias_k):
                set_module_tensor(norm, "bias", self.ck.get(bias_k).to(self.dev, self.dtype))
                norm_filled.add("bias")
        norm_missing = [n for n in norm_params if n not in norm_filled]
        if norm_missing:
            raise KeyError(f"{self.path}: final norm parameters without a checkpoint tensor: {norm_missing}")
        refuse_empty_buffers(norm, "final norm", norm_filled)
        self.norm = norm.eval().requires_grad_(False)

    def _init_rotary(self) -> None:
        self.rotary = self.Rot(self.tc).to(self.dev) if self.Rot is not None else None

    # ---- Typed capability properties ----------------------------------------------------------------------------------
    @property
    def schedule(self) -> list[tuple[int, int]]:
        return [(l, 0) for l in range(self.n_layers)]

    @property
    def is_looped(self) -> bool:
        return [l for l, _ in self.schedule] != list(range(self.n_layers))

    @property
    def has_history(self) -> bool:
        cls = type(self)
        return (
            cls.history_refs is not FamilyAdapter.history_refs
            and cls.history_pack is not FamilyAdapter.history_pack
            and cls.history_out is not FamilyAdapter.history_out
        )

    @property
    def history_width(self) -> int:
        """Width of one stored history entry (``history_out``)."""
        return self.D

    def configure_sequence_length(self, length: int) -> None:
        """The longest row a run will carry, given before anything is sized by ``W`` or ``history_width``."""

    @property
    def carry_width_mult(self) -> int:
        return max(1, (self.W + self.D - 1) // max(1, self.D))

    @property
    def trim(self) -> dict | None:
        return None

    # ---- Expert offload planning --------------------------------------------------------------------------------------
    def configure_expert_offload(
        self,
        mode: str = "auto",
        chunk_size: int | None = None,
        *,
        source: str = "auto",
        vram_headroom_bytes: int | None = None,
        chunk_budget_bytes: int | None = None,
        tap_chunk: int | None = None,
        log=None,
    ) -> None:
        if mode not in OFFLOAD_EXPERTS_MODES:
            raise ValueError(f"offload_experts must be one of {OFFLOAD_EXPERTS_MODES}, got {mode!r}")
        if chunk_size is not None:
            if isinstance(chunk_size, bool) or int(chunk_size) < 1:
                raise ValueError(f"offload_expert_chunk must be a positive integer >= 1, got {chunk_size!r}")
            chunk_size = int(chunk_size)
        if source not in EXPERT_SOURCE_MODES:
            raise ValueError(f"expert_source must be one of {EXPERT_SOURCE_MODES}, got {source!r}")
        is_auto = (source == "auto")
        if is_auto:
            eff_source = (
                "mmap"
                if (os.name == "posix" and getattr(self, "expert_source_mmap_ok", False) and mode != "never")
                else "copy"
            )
        else:
            if source == "mmap" and not getattr(self, "expert_source_mmap_ok", False):
                raise ValueError(
                    f"expert source 'mmap' is not supported for code path {self.CODE_PATH!r}: its read path does not "
                    f"preserve the checkpoint's routed-expert layout directly, so there is nothing to share; "
                    f"use --expert-source copy"
                )
            eff_source = source
        if tap_chunk is not None:
            if isinstance(tap_chunk, bool) or int(tap_chunk) < 0:
                raise ValueError(f"tap_chunk must be a non-negative integer >= 0, got {tap_chunk!r}")
            self.offload_tap_chunk = int(tap_chunk)
        self.offload_experts = mode
        self.offload_expert_chunk = chunk_size
        self.expert_source = eff_source
        self._expert_source_auto = is_auto
        if vram_headroom_bytes is not None:
            self.offload_vram_headroom_bytes = max(0, int(vram_headroom_bytes))
        if chunk_budget_bytes is not None:
            self.offload_chunk_budget_bytes = max(1 << 20, int(chunk_budget_bytes))
        if log is not None:
            self.offload_log = log

    def _free_vram_bytes(self) -> int | None:
        override = getattr(self, "_offload_free_vram_override", None)
        if override is not None:
            return int(override)
        d = torch.device(self.dev)
        if d.type != "cuda" or not torch.cuda.is_available():
            return None
        try:
            free_b, _ = _cap_mem_get_info(d)
            cached = max(0, int(torch.cuda.memory_reserved(d)) - int(torch.cuda.memory_allocated(d)))
            return int(free_b) + cached
        except Exception:
            return None

    def _current_offload_phase(self, phase: str | None = None) -> str:
        if phase is not None:
            return str(phase)
        tls = getattr(self, "_offload_phase_tls", None)
        if tls is not None:
            p_tls = getattr(tls, "phase", None)
            if p_tls is not None:
                return str(p_tls)
        return str(getattr(self, "offload_phase", "full") or "full")

    @contextlib.contextmanager
    def offload_phase_scope(self, phase: str):
        """Temporarily override offload VRAM planning phase (``'capture'`` vs ``'full'``) on this thread."""
        tls = getattr(self, "_offload_phase_tls", None)
        if tls is None:
            tls = threading.local()
            self._offload_phase_tls = tls
        prev = getattr(tls, "phase", None)
        tls.phase = str(phase)
        try:
            yield
        finally:
            tls.phase = prev

    def _plan_layer_offload(
        self, raw: dict, where: str, *, prefix: str = "", phase: str | None = None,
    ) -> tuple[set[str], int | None]:
        mode = getattr(self, "offload_experts", "auto")
        if mode == "never" or not getattr(self, "moe", True):
            return set(), None
        ex_cfg = (self.st.arch.get("experts") or {}) if hasattr(self, "st") else {}
        ex_mod = ex_cfg.get("module")
        if not ex_mod:
            return set(), None
        full_mod = (prefix + ex_mod) if prefix else ex_mod
        exp_names = [k for k in (full_mod + ".gate_up_proj", full_mod + ".down_proj") if k in raw]
        if len(exp_names) != 2:
            return set(), None
        gu, dn = raw[exp_names[0]], raw[exp_names[1]]
        if len(gu.shape) != 3 or len(dn.shape) != 3 or gu.shape[0] != dn.shape[0] or gu.shape[0] <= 0:
            return set(), None
        E = int(gu.shape[0])
        I2 = int(gu.shape[1])
        D = int(gu.shape[2])
        I = int(dn.shape[2])
        elem_b = torch.empty((), dtype=self.dtype).element_size()

        def _bytes(t) -> int:
            n = 1
            for s in t.shape:
                n *= int(s)
            return n * elem_b

        exp_bytes = _bytes(gu) + _bytes(dn)
        per_exp_bytes = max(1, exp_bytes // E)
        dense_bytes = sum(_bytes(t) for k, t in raw.items() if k not in exp_names)
        tap_cfg = getattr(self, "offload_tap_chunk", None)
        if tap_cfg is None:
            # The tap/round working set below only exists when this run actually captures or uses expert tap buffers;
            # runners set expert_taps_alloc=False when they cannot (e.g. hout --experts off). None keeps conservative default.
            tap_c = 0 if (getattr(self, "expert_taps_alloc", None) is False) else min(E, DEFAULT_OFFLOAD_TAP_CHUNK)
        else:
            tap_c = min(E, int(tap_cfg))
        # Peak MoE GPU working set for C = tap_c experts across the two sequential phases:
        # 1) ExpertTap FP64 accumulation + FP32 materialization (tap_bytes), and
        # 2) round_experts: live FP32 tap outputs (eres) + batched LDLQ/trellis scratch (round_bytes).
        # During capture-only loading (`phase == "capture"`), exclude round_bytes so experts remain
        # GPU-resident whenever capture fits cleanly, offloading before rounding only if needed.
        tap_bytes, round_bytes = estimate_moe_working_bytes(tap_c, D, I, I2=I2)
        eff_phase = self._current_offload_phase(phase)
        work_bytes = tap_bytes if eff_phase == "capture" else max(tap_bytes, round_bytes)
        exp_vram_mult = max(1.0, float(getattr(self, "expert_vram_mult", 1.0) or 1.0))
        eff_exp_bytes = int(round(exp_bytes * exp_vram_mult))
        need_bytes = eff_exp_bytes + dense_bytes + work_bytes
        avail_vram = self._free_vram_bytes()
        trigger = False
        usable = 0
        if mode == "always":
            trigger = True
        elif avail_vram is not None:
            headroom = int(getattr(self, "offload_vram_headroom_bytes", DEFAULT_OFFLOAD_HEADROOM_BYTES))
            usable = max(0, avail_vram - headroom)
            trigger = need_bytes > usable
            if trigger:
                # Reclaim cyclic Python refs, persistent C++ encoder workspaces (raw cudaMalloc outside
                # PyTorch's caching allocator), and cached CUDA blocks before committing to CPU expert offload.
                from fitq.convert.enc.pmvit import clear_workspaces
                clear_workspaces()
                gc.collect()
                if torch.device(self.dev).type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                rechecked = self._free_vram_bytes()
                if rechecked is not None:
                    avail_vram = rechecked
                    usable = max(0, avail_vram - headroom)
                    trigger = need_bytes > usable
        if not trigger:
            if not hasattr(self, "_ever_offloaded_experts"):
                self._ever_offloaded_experts = False
            return set(), None
        explicit = getattr(self, "offload_expert_chunk", None)
        if explicit is not None:
            chunk_size = max(1, min(E, int(explicit)))
        else:
            budget = int(getattr(self, "offload_chunk_budget_bytes", DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES))
            if avail_vram is not None:
                budget = min(budget, max(per_exp_bytes, int(0.25 * avail_vram)))
            raw_chunk = max(1, min(E, budget // per_exp_bytes))
            chunk_size = (raw_chunk // 16) * 16 if (raw_chunk >= 16 and raw_chunk < E) else raw_chunk
        log_fn = getattr(self, "offload_log", None) or (lambda msg: print(msg, file=sys.stderr, flush=True))
        phase_sfx = f" [phase={eff_phase}]" if eff_phase == "capture" else ""
        exp_desc = (
            f"experts {eff_exp_bytes / (1 << 30):.2f} ({exp_bytes / (1 << 30):.2f}x{exp_vram_mult:.1f})"
            if exp_vram_mult > 1.0
            else f"experts {exp_bytes / (1 << 30):.2f}"
        )
        reason = (
            "forced (--offload-experts always)" if mode == "always" else
            f"auto{phase_sfx}: experts+dense+work {need_bytes / (1 << 30):.2f} GiB "
            f"({exp_desc} + dense {dense_bytes / (1 << 30):.2f} + "
            f"tap[{tap_c}] {tap_bytes / (1 << 30):.2f} / round[{tap_c}] {round_bytes / (1 << 30):.2f}) > "
            f"usable VRAM {usable / (1 << 30):.2f} GiB (free {avail_vram / (1 << 30):.2f} GiB)"
        )
        log_fn(
            f"[offload-experts] {where}: keeping {E} routed experts on CPU RAM "
            f"({exp_bytes / (1 << 30):.2f} GiB), streaming chunks of {chunk_size} experts "
            f"({(chunk_size * per_exp_bytes) / (1 << 30):.2f} GiB/chunk) [{reason}]"
        )
        return set(exp_names), int(chunk_size)

    def maybe_offload_experts_for_rounding(self, layer: nn.Module | None, l: int, *, where: str | None = None) -> bool:
        """Move capture-resident GPU experts to CPU before rounding when ``round[C]`` exceeds live VRAM headroom."""
        if layer is None or getattr(self, "offload_experts", "auto") == "never" or not getattr(self, "moe", True):
            return False
        ex = self.experts(layer)
        if ex is None or getattr(ex, "_offload_experts", False):
            return False
        if ex.gate_up_proj.device.type == "cpu" and ex.down_proj.device.type == "cpu":
            return False
        E = int(ex.gate_up_proj.shape[0])
        I2 = int(ex.gate_up_proj.shape[1])
        D = int(ex.gate_up_proj.shape[2])
        I = int(ex.down_proj.shape[2])
        if E <= 0:
            return False
        tap_cfg = getattr(self, "offload_tap_chunk", None)
        tap_c = min(E, int(tap_cfg)) if tap_cfg is not None else min(E, DEFAULT_OFFLOAD_TAP_CHUNK)
        tap_bytes, round_bytes = estimate_moe_working_bytes(tap_c, D, I, I2=I2)
        work_bytes = max(tap_bytes, round_bytes)
        avail_vram = self._free_vram_bytes()
        mode = getattr(self, "offload_experts", "auto")
        if mode != "always":
            if avail_vram is None:
                return False
            headroom = int(getattr(self, "offload_vram_headroom_bytes", DEFAULT_OFFLOAD_HEADROOM_BYTES))
            usable = max(0, avail_vram - headroom)
            if work_bytes <= usable:
                return False
            from fitq.convert.enc.pmvit import clear_workspaces
            clear_workspaces()
            gc.collect()
            if torch.device(self.dev).type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            rechecked = self._free_vram_bytes()
            if rechecked is not None:
                avail_vram = rechecked
                usable = max(0, avail_vram - headroom)
                if work_bytes <= usable:
                    return False
        exp_bytes = int(ex.gate_up_proj.numel() * ex.gate_up_proj.element_size()
                        + ex.down_proj.numel() * ex.down_proj.element_size())
        per_exp_bytes = max(1, exp_bytes // E)
        explicit = getattr(self, "offload_expert_chunk", None)
        if explicit is not None:
            chunk_size = max(1, min(E, int(explicit)))
        else:
            budget = int(getattr(self, "offload_chunk_budget_bytes", DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES))
            if avail_vram is not None:
                budget = min(budget, max(per_exp_bytes, int(0.25 * (avail_vram + exp_bytes))))
            raw_chunk = max(1, min(E, budget // per_exp_bytes))
            chunk_size = (raw_chunk // 16) * 16 if (raw_chunk >= 16 and raw_chunk < E) else raw_chunk
        shared_ex = self._try_open_shared_experts(l)
        ex_names = self.expert_tensor_names("")
        if shared_ex is not None and len(ex_names) == 2 and all(k in shared_ex for k in ex_names):
            gu_cpu = shared_ex[ex_names[0]]
            dn_cpu = shared_ex[ex_names[1]]
        else:
            gu_cpu = ex.gate_up_proj.detach().cpu()
            dn_cpu = ex.down_proj.detach().cpu()
        set_module_tensor(ex, "gate_up_proj", gu_cpu)
        set_module_tensor(ex, "down_proj", dn_cpu)
        self._mark_offloaded_experts(ex, int(chunk_size))
        if torch.device(self.dev).type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_fn = getattr(self, "offload_log", None) or (lambda msg: print(msg, file=sys.stderr, flush=True))
        loc = where or f"layer {l}"
        log_fn(
            f"[offload-experts] {loc} (pre-rounding): released {E} capture-resident experts to CPU RAM "
            f"({exp_bytes / (1 << 30):.2f} GiB; round[{tap_c}] {round_bytes / (1 << 30):.2f} GiB > "
            f"live headroom, chunk={chunk_size})"
        )
        return True

    def _mark_offloaded_experts(self, ex, chunk_size: int | None) -> None:
        if ex is None or chunk_size is None:
            return
        self._ever_offloaded_experts = True
        ex._offload_experts = True
        ex._offload_expert_chunk = int(chunk_size)
        ex._offload_chunk_budget_bytes = int(
            getattr(self, "offload_chunk_budget_bytes", DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES)
        )

    # ---- Layer types & identity ---------------------------------------------------------------------------------------
    @property
    def layer_types(self) -> list:
        lt = (self.tc.get("layer_types") if isinstance(self.tc, dict) else getattr(self.tc, "layer_types", None))
        n_l = int(self.st.value(self.tc, "layers"))
        return list(lt) if lt else [self.st.arch["default_layer_type"]] * n_l

    def check_layer_types(self) -> None:
        bad = sorted(set(self.layer_types) - set(self.st.arch["layer_types"]))
        if bad:
            raise ValueError(
                f"{self.path}: layer types {bad} are not covered by the model settings {self.st.name} "
                f"(architecture.layer_types {sorted(self.st.arch['layer_types'])})"
            )

    def identity(self) -> dict:
        d = self.ck.identity()
        d.update(model_type=self.model_type, layers=self.n_layers, hidden=self.D, moe=self.moe, tied=self.tied,
                 mtp=self.has_mtp, config=self.config_json())
        return d

    @property
    def tok(self):
        from transformers import AutoTokenizer

        trust_rc = os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
        try:
            return AutoTokenizer.from_pretrained(self.path, trust_remote_code=trust_rc)
        except Exception:
            compat = Path(self.path) / "tokenizer-compat"
            if compat.is_dir():
                return AutoTokenizer.from_pretrained(str(compat), trust_remote_code=False, local_files_only=True)
            raise

    def config_json(self) -> dict:
        return json.loads((self.path / "config.json").read_text())

    # ---- Layer lifecycle ----------------------------------------------------------------------------------------------
    def layer_prefix(self, l: int) -> str:
        return self.st.layer_prefix(l)

    def layer_names(self, l: int) -> list[str]:
        return self.ck.names(self.layer_prefix(l))

    def expert_tensor_names(self, prefix: str = "") -> tuple[str, ...]:
        """Module-space routed-expert tensor names under ``prefix`` (fallback source names for ``--expert-source mmap``)."""
        ex_cfg = (self.st.arch.get("experts") or {}) if hasattr(self, "st") and self.st is not None else {}
        ex_mod = ex_cfg.get("module")
        if not ex_mod:
            return ()
        full_mod = (prefix + ex_mod) if prefix else ex_mod
        return (f"{full_mod}.gate_up_proj", f"{full_mod}.down_proj")

    def configure_shared_experts(self, store) -> None:
        """Attach a multi-process ``SharedExpertStore`` (or ``None`` to disable)."""
        self.shared_expert_store = store

    def _prepopulate_plain_per_expert_shared(
        self,
        l: int,
        store,
    ) -> dict[str, torch.Tensor] | None:
        """Stream plain (non-blockfp) per-expert checkpoint tensors directly into ``SharedExpertStore``.

        Supports any ``per_expert_checkpoint`` MoE family using standard ``gate_proj``/``up_proj``/``down_proj``
        or ``w1``/``w3``/``w2`` naming without allocating a private stacking buffer per worker process.
        Returns the opened shared tensor mapping on success, or ``None`` when the layer is ineligible
        (e.g. GPU-resident under ``offload_experts='auto'``, ``offload_experts='never'``, block-scaled
        FP4/FP8 experts, fused checkpoints, or custom expert transforms).
        """
        mode = getattr(self, "offload_experts", "auto")
        if store is None or mode == "never":
            return None
        if mode == "auto" and getattr(self, "_ever_offloaded_experts", None) is False:
            return None
        st = getattr(self, "st", None)
        ex_cfg = (st.arch.get("experts") or {}) if st is not None else {}
        ex_mod = ex_cfg.get("module")
        if not ex_mod or ex_cfg.get("layout") != "per_expert_checkpoint":
            return None
        if ex_cfg.get("gate_up_rows", "stacked") != "stacked":
            return None
        gu_name, dn_name = f"{ex_mod}.gate_up_proj", f"{ex_mod}.down_proj"
        if tuple(self.expert_tensor_names("")) != (gu_name, dn_name):
            return None
        renames = st.arch.get("checkpoint_renames") or {}
        if any(
            str(a) in gu_name or str(a) in dn_name or str(b) in gu_name or str(b) in dn_name
            for a, b in renames.items()
        ):
            return None
        caps = getattr(st, "caps", None)
        tx_names = {str(m) for m, _ in (caps.checkpoint_transposes if caps is not None else ())}
        if gu_name in tx_names or dn_name in tx_names:
            return None
        concat_cfg = st.arch.get("checkpoint_concat") or {}
        concat_srcs = {str(s) for srcs in concat_cfg.values() for s in (srcs or ())}
        if gu_name in concat_cfg or dn_name in concat_cfg or gu_name in concat_srcs or dn_name in concat_srcs:
            return None

        p = self.layer_prefix(l)
        pmap = {
            "gate_proj": "gate", "up_proj": "up", "down_proj": "down",
            "w1": "gate", "w3": "up", "w2": "down",
        }
        rx = re.compile("^" + re.escape(ex_mod) + r"\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$")
        keys: dict[str, dict[int, str]] = {}
        layer_ks = self.layer_names(l)
        expert_ks: set[str] = set()
        for k in layer_ks:
            loc = k[len(p) :]
            m = rx.match(loc)
            if m is None:
                continue
            if (
                any(str(a) in loc for a in renames)
                or loc in tx_names
                or loc in concat_srcs
                or self.ck.blockfp(k) is not None
            ):
                return None
            keys.setdefault(pmap[m.group(2)], {})[int(m.group(1))] = k
            expert_ks.add(k)
        if not {"gate", "up", "down"}.issubset(keys):
            return None
        E = len(keys["down"])
        if E <= 0 or any(sorted(d) != list(range(E)) for d in keys.values()):
            return None

        g0_shape = tuple(int(x) for x in self.ck.shape(keys["gate"][0]))
        u0_shape = tuple(int(x) for x in self.ck.shape(keys["up"][0]))
        d0_shape = tuple(int(x) for x in self.ck.shape(keys["down"][0]))
        if len(g0_shape) != 2 or len(u0_shape) != 2 or len(d0_shape) != 2:
            return None
        if g0_shape[1] != u0_shape[1]:
            return None
        for e in range(1, E):
            if (
                tuple(int(x) for x in self.ck.shape(keys["gate"][e])) != g0_shape
                or tuple(int(x) for x in self.ck.shape(keys["up"][e])) != u0_shape
                or tuple(int(x) for x in self.ck.shape(keys["down"][e])) != d0_shape
            ):
                return None

        I_g, D_in = g0_shape
        I_u = u0_shape[0]
        D_out, I_d = d0_shape
        if mode == "auto":
            avail_vram = self._free_vram_bytes()
            if avail_vram is None:
                return None
            headroom = int(getattr(self, "offload_vram_headroom_bytes", DEFAULT_OFFLOAD_HEADROOM_BYTES))
            usable = max(0, avail_vram - headroom)
            elem_b = torch.empty((), dtype=self.dtype).element_size()
            exp_bytes = (E * (I_g + I_u) * D_in + E * D_out * I_d) * elem_b
            dense_bytes = 0
            for k in layer_ks:
                if k in expert_ks:
                    continue
                sh = self.ck.shape(k)
                n_el = 1
                for s in sh:
                    n_el *= int(s)
                dense_bytes += n_el * elem_b
            exp_vram_mult = max(1.0, float(getattr(self, "expert_vram_mult", 1.0) or 1.0))
            eff_exp_bytes = int(round(exp_bytes * exp_vram_mult))
            tap_cfg = getattr(self, "offload_tap_chunk", None)
            if tap_cfg is None:
                tap_c = 0 if (getattr(self, "expert_taps_alloc", None) is False) else min(E, DEFAULT_OFFLOAD_TAP_CHUNK)
            else:
                tap_c = min(E, int(tap_cfg))
            tap_bytes, round_bytes = estimate_moe_working_bytes(tap_c, D_in, I_d, I2=I_g + I_u)
            eff_phase = self._current_offload_phase(None)
            work_bytes = tap_bytes if eff_phase == "capture" else max(tap_bytes, round_bytes)
            if eff_exp_bytes + dense_bytes + work_bytes <= usable:
                return None

        from concurrent.futures import ThreadPoolExecutor
        from fitq.convert.capture_accel import get_affinity_cpu_count
        from fitq.convert.shared_experts import SharedTensorSpec

        fp32_exact = (caps.fp32_params if caps is not None else frozenset()) | getattr(self, "FP32_PARAMS", frozenset())
        _ck_dt_map = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "F64": torch.float64}

        def _target_dt(name: str, ck_keys: list[str]) -> torch.dtype:
            if name in fp32_exact:
                return torch.float32
            src_dt = (
                torch.float32
                if any(_ck_dt_map.get(str(self.ck.dtype(ck_k) or "").upper()) == torch.float32 for ck_k in ck_keys)
                else self.dtype
            )
            return self._param_dtype(name, torch.empty((), dtype=self.dtype), torch.empty((), dtype=src_dt))

        gu_dt = _target_dt(gu_name, list(keys["gate"].values()) + list(keys["up"].values()))
        dn_dt = _target_dt(dn_name, list(keys["down"].values()))
        specs = [
            SharedTensorSpec(gu_name, (E, I_g + I_u, D_in), gu_dt),
            SharedTensorSpec(dn_name, (E, D_out, I_d), dn_dt),
        ]
        n_workers = max(1, min(8, get_affinity_cpu_count() // 4, E))

        def _populate_cpu(dst: dict[str, torch.Tensor]) -> None:
            gu_dst, dn_dst = dst[gu_name], dst[dn_name]

            def _do_expert(e: int) -> None:
                g = self.ck.get(keys["gate"][e])
                u = self.ck.get(keys["up"][e])
                d = self.ck.get(keys["down"][e])
                gu_dst[e, :I_g].copy_(g)
                gu_dst[e, I_g:].copy_(u)
                dn_dst[e].copy_(d)
                del g, u, d

            if n_workers <= 1:
                for e in range(E):
                    _do_expert(e)
            else:
                with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="fitq-shx-stream") as pool:
                    list(pool.map(_do_expert, range(E)))
            if bool(getattr(self.ck, "drop_read_cache", False)):
                try:
                    self.ck.evict_shards()
                except OSError:
                    pass

        tag = f"L{int(l):03d}"
        shared, _ = store.get_or_create(tag, specs, _populate_cpu)
        return shared

    def prepopulate_shared_experts(self, l: int, store, *, compute_device: str = "cpu") -> bool:
        """Stream plain per-expert weights into ``SharedExpertStore`` (enables background prefetching)."""
        if store is None or getattr(self, "offload_experts", "auto") == "never":
            return False
        tag = f"L{int(l):03d}"
        if store.has_layer(tag):
            return True
        shared = self._prepopulate_plain_per_expert_shared(l, store)
        return shared is not None and bool(store.has_layer(tag))

    def _try_open_shared_experts(self, l: int) -> dict[str, torch.Tensor] | None:
        """If a shared read-only expert blob for layer ``l`` is ready (or streamable), validate and map it."""
        store = getattr(self, "shared_expert_store", None)
        if store is None or getattr(self, "offload_experts", "auto") == "never":
            return None
        tag = f"L{int(l):03d}"
        shared = None
        if store.has_layer(tag):
            try:
                shared = store.open_readonly(tag)
            except FileNotFoundError:
                shared = None
        if shared is None:
            shared = self._prepopulate_plain_per_expert_shared(l, store)
            if shared is None:
                return None
        want = set(self.expert_tensor_names(""))
        return shared if (want and want <= set(shared)) else None

    def _routed_expert_checkpoint_keys(self, l: int, names: list[str]) -> set[str]:
        """Return checkpoint keys in ``names`` belonging exclusively to routed experts of layer ``l``."""
        p = self.layer_prefix(l)
        skip = set(getattr(self, "expert_source_names", self.expert_tensor_names)(p))
        ex_cfg = (self.st.arch.get("experts") or {}) if hasattr(self, "st") and self.st is not None else {}
        ex_mod = ex_cfg.get("module")
        if ex_mod:
            fused = ex_cfg.get("fused")
            if isinstance(fused, dict):
                for v in fused.values():
                    if isinstance(v, str):
                        skip.add(p + v)
                        skip.add(f"{p}{ex_mod}.{v}")
            rx = re.compile("^" + re.escape(ex_mod) + r"\.\d+\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$")
            for k in names:
                if rx.match(k[len(p) :]):
                    skip.add(k)
        return skip & set(names)

    def read_layer(
        self,
        l: int,
        pool=None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
    ) -> dict:
        p = self.layer_prefix(l)
        names = self.layer_names(l)
        if skip_names:
            names = [k for k in names if k not in skip_names]
        if skip_routed_experts:
            skip_k = self._routed_expert_checkpoint_keys(l, names)
            names = [k for k in names if k not in skip_k]
            return read_layer_tensors(self.ck, p, names, pool=pool)
        shared_ex = self._try_open_shared_experts(l)
        if shared_ex is not None:
            skip_k = self._routed_expert_checkpoint_keys(l, names)
            names = [k for k in names if k not in skip_k]
            raw = read_layer_tensors(self.ck, p, names, pool=pool)
            raw["_shared_experts"] = shared_ex
            return raw
        use_mmap = getattr(self, "expert_source", "copy") == "mmap"
        mm_sel = set(getattr(self, "expert_source_names", self.expert_tensor_names)(p)) if use_mmap else ()
        if use_mmap and getattr(self, "_expert_source_auto", False):
            ck_blocks = getattr(self.ck, "blocks", ())
            if any(k in ck_blocks for k in mm_sel if k in names):
                use_mmap = False
                mm_sel = ()
        raw = read_layer_tensors(self.ck, p, names, pool=pool, mmap_names=mm_sel)
        if use_mmap:
            mm_hit = [
                k[len(p) :]
                for k in names
                if k in mm_sel and k[len(p) :] in raw and torch.is_tensor(raw[k[len(p) :]])
            ]
            if mm_hit:
                custom_log = getattr(self, "offload_log", None)
                log_key = (os.getpid(), id(custom_log) if custom_log is not None else 0)
                if log_key not in _EXPERT_MMAP_LOGGED_KEYS:
                    _EXPERT_MMAP_LOGGED_KEYS.add(log_key)
                    mapped_b = sum(raw[r].numel() * raw[r].element_size() for r in mm_hit)
                    log_fn = custom_log or (lambda m: print(m, file=sys.stderr, flush=True))
                    log_fn(
                        f"expert-source mmap: active ({len(mm_hit)} expert tensors, "
                        f"{mapped_b / 2**30:.2f} GiB/layer shared via OS page cache)"
                    )
        return raw

    @abstractmethod
    def new_layer(self, l: int) -> nn.Module:
        raise NotImplementedError

    def patch_layer(self, layer: nn.Module, l: int) -> None:
        pass

    def _param_dtype(self, name: str, p: torch.Tensor, t) -> torch.dtype:
        if not p.is_floating_point():
            return p.dtype
        if self.dtype in (torch.float16, torch.bfloat16):
            if any(k in name for k in getattr(self, "keep_fp32", ())):
                return torch.float32
            st_obj = getattr(self, "st", None)
            leaves = st_obj.caps.fp32_leaves if (st_obj is not None and hasattr(st_obj, "caps")) else self._KEEP_FP32_LEAVES
            if getattr(t, "dtype", None) == torch.float32 and name.rsplit(".", 1)[-1] in leaves:
                return torch.float32
        return self.dtype

    def _bind_experts(self, layer: nn.Module, l: int, offload_names: set[str], chunk_size: int | None) -> None:
        ex = self.experts(layer)
        if ex is None:
            return
        st_obj = getattr(self, "st", None)
        caps = getattr(st_obj, "caps", None)
        ex._experts_gated = caps.experts_gated if caps is not None else True
        if not getattr(ex, "_custom_forward", False):
            dispatch = caps.expert_dispatch if caps is not None else "auto"
            if dispatch == "f32_loop":
                ex.forward = (lambda _s, hs, idx, wts: dispatch_grouped_experts(_s, hs, idx, wts, accum_dtype=torch.float32)).__get__(ex)
                ex._fitq_eval_batch_fn = (
                    lambda _s, calls, *, dev: offloaded_experts_batch_forward(_s, calls, dev=dev, variant="f32", accum_dtype=torch.float32)
                )
            elif dispatch == "post_norm_f32":
                ex.forward = (lambda _s, hs, idx, wts: dispatch_grouped_experts(
                    _s, hs, idx, wts, accum_dtype=torch.float32, post_expert_fn=getattr(_s, "post_expert_norm", None),
                )).__get__(ex)
                ex._fitq_eval_batch_fn = (
                    lambda _s, calls, *, dev: offloaded_experts_batch_forward(
                        _s, calls, dev=dev, variant="post_norm_f32", accum_dtype=torch.float32,
                        post_expert_fn=getattr(_s, "post_expert_norm", None),
                    )
                )
            else:
                ex.forward = grouped_experts_forward.__get__(ex)
                ex._fitq_eval_batch_fn = (
                    lambda _s, calls, *, dev: offloaded_experts_batch_forward(_s, calls, dev=dev, variant="auto")
                )
            _base_fwd = ex.forward

            def _sb_dispatch(_s, hs, idx, wts, *_a, _f=_base_fwd, **_kw):
                ov = getattr(_s, "_fitq_superbatch_override", None)
                if ov is not None:
                    return ov(hs, idx, wts, *_a, **_kw)
                return _f(hs, idx, wts, *_a, **_kw)

            ex.forward = _sb_dispatch.__get__(ex)
            ex._fitq_superbatch_proxied = True
        if offload_names:
            self._mark_offloaded_experts(ex, chunk_size)
        if st_obj is not None and st_obj.arch.get("routers"):
            pin_router(self.router(layer), st_obj.arch["routers"])
        ex.fitq_blocks = self.expert_blocks(l)

    def _plan_and_fill_skipped_layer(
        self,
        layer: nn.Module,
        l: int,
        raw: dict,
        skip_params: set[str] | frozenset[str],
        *,
        extra_fp32: frozenset[str] = frozenset(),
        optional_zeros: tuple[str, ...] = (),
        layer_tag: str | None = None,
    ) -> tuple[nn.Module, set[str], int | None]:
        """Materialize ``layer`` skipping disk-omitted ``skip_params`` while preserving exact offload planning & dtypes."""
        meta_params = dict(layer.named_parameters())
        shared_pre = raw.get("_shared_experts") if isinstance(raw.get("_shared_experts"), dict) else None
        raw_keys = {k for k in raw if k != "_shared_experts"}
        if shared_pre:
            raw_keys |= set(shared_pre)
        uninit = {n for n in skip_params if n in meta_params and n not in raw_keys}
        plan_raw = {k: v for k, v in raw.items() if k != "_shared_experts"}
        if shared_pre:
            plan_raw.update(shared_pre)
        for n in uninit:
            plan_raw[n] = meta_params[n]
        offload_names, chunk_size = self._plan_layer_offload(plan_raw, f"layer {l}")
        layer, _, _ = fill_module(
            self,
            layer,
            raw,
            f"layer {l}",
            extra_fp32=extra_fp32,
            optional_zeros=optional_zeros,
            plan_offload=False,
            pre_filled=uninit,
            offload_override=(offload_names, chunk_size),
            layer_tag=layer_tag,
        )
        if uninit:
            caps = getattr(getattr(self, "st", None), "caps", None)
            fp32_exact = (
                (caps.fp32_params if caps is not None else frozenset())
                | getattr(self, "FP32_PARAMS", frozenset())
                | extra_fp32
            )
            cur_params = dict(layer.named_parameters())
            for n in sorted(uninit):
                p = cur_params[n]
                dst_dt = torch.float32 if n in fp32_exact else self._param_dtype(n, p, None)
                target_dev = torch.device("cpu") if n in offload_names else self.dev
                set_module_tensor(layer, n, torch.empty(p.shape, dtype=dst_dt, device=target_dev))
            layer._fitq_uninit_params = set(uninit)
        return layer, offload_names, chunk_size

    def build_layer(
        self,
        l: int,
        raw: dict | None = None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
        skip_params: set[str] | frozenset[str] | None = None,
    ) -> nn.Module:
        if skip_params:
            raw = (
                self.read_layer(l, self.read_pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
                if raw is None
                else raw
            )
            with torch.device("meta"):
                layer = self.new_layer(l)
            layer, offload_names, chunk_size = self._plan_and_fill_skipped_layer(layer, l, raw, skip_params)
            self._bind_experts(layer, l, offload_names, chunk_size)
            self.patch_layer(layer, l)
            return layer
        if skip_routed_experts:
            raw = self.read_layer(l, self.read_pool, skip_routed_experts=True) if raw is None else raw
            with torch.device("meta"):
                layer = self.new_layer(l)
            pre_filled = set(self.expert_tensor_names(""))
            layer, _, _ = fill_module(self, layer, raw, f"layer {l}", plan_offload=False, pre_filled=pre_filled)
            self._bind_experts(layer, l, set(), None)
            self.patch_layer(layer, l)
            return layer
        raw = self.read_layer(l, self.read_pool) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        layer, offload_names, chunk_size = fill_module(self, layer, raw, f"layer {l}")
        self._bind_experts(layer, l, offload_names, chunk_size)
        self.patch_layer(layer, l)
        return layer

    def layer_kwargs_for(self, l: int, B: int, S: int) -> dict:
        return self.layer_kwargs(B, S)[self.layer_types[l]]

    def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                  ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        y = layer(x, **self.layer_kwargs_for(l, B, S))
        return y[0] if isinstance(y, (tuple, list)) else y

    # ---- Optional history / host-table hooks --------------------------------------------------------------------------
    def history_refs(self, a: int) -> dict[str, list[int]]:
        raise NotImplementedError

    def history_pack(self, a: int, hist: dict[int, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def history_out(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes: int | None = None):
        yield

    # ---- Ends & MoE hooks ---------------------------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.to(self.dev))

    def head_weight(self) -> torch.Tensor:
        return self.ck.get(self.head_name)

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return F.linear(h, W)

    def experts(self, layer: nn.Module):
        ex = _attr(layer, self.st.arch["experts"]["module"])
        gu = getattr(ex, "gate_up_proj", None)
        return ex if isinstance(gu, torch.Tensor) and gu.dim() == 3 else None

    def expert_blocks(self, l: int) -> dict:
        from fitq.format.blockfp import gate_up_order

        p, xm = self.layer_prefix(l), self.st.arch["experts"]["module"]
        out = {}
        for k in self.layer_names(l):
            src = self.ck.blockfp(k)
            if src is None:
                continue
            r = k[len(p) :]
            for a, b in (self.st.arch.get("checkpoint_renames") or {}).items():
                r = r.replace(a, b)
            if r == xm + ".gate_up_proj" and src.experts:
                out["gate_up"] = (src, gate_up_order(src.shape[1], self.st.arch["experts"].get("gate_up_rows", "stacked")))
            elif r == xm + ".down_proj" and src.experts:
                out["down"] = (src, None)
        return out

    def router(self, layer: nn.Module):
        return _attr(layer, self.st.arch["experts"]["router"])

    def moe_block(self, layer: nn.Module):
        return _attr(layer, self.st.arch["experts"]["module"].rpartition(".")[0])

    @property
    def no_grad_linears(self) -> tuple:
        return tuple(self.st.arch.get("no_grad_linears", ()))

    # ---- Drafting / MTP hooks -----------------------------------------------------------------------------------------
    def mtp_layer(self, m) -> nn.Module:
        return m.layers[0]

    @property
    def mtp_records(self) -> tuple[int, str]:
        return -1, "layers.0."

    @property
    def has_mtp(self) -> bool:
        d = self.st.drafting
        return d is not None and self.ck.has(d["marker"])

    def check_mtp(self) -> str:
        d = self.st.drafting
        if not self.has_mtp:
            raise KeyError(f"{self.path}: no MTP block ({d['marker'] if d else 'the settings name none'})")
        n = getattr(self.tc, d["layers_key"], 1)
        if n not in d["layers"]:
            raise ValueError(f"MTP with {n} layers is not supported (settings {self.st.name}: {d['layers']})")
        return d["prefix"]

    def mtp_input(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.final(h_last)
