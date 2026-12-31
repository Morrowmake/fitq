# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ weight decoding, batched GPU unrotation, and layer weight/A8 hook binding for ``fitq.eval``."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import inspect
import os
import re
import sys
import threading
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from fitq.convert.a8 import (
    a8_block_size_for as _a8_block_size_for,
    attach_a8_input_hook as _attach_a8_input_hook,
    bind_a8_experts as _bind_a8_experts,
    bind_a8_linear as _bind_a8_linear,
)
from fitq.convert.families._common import (
    DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES,
    DEFAULT_OFFLOAD_HEADROOM_BYTES,
)
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info
from fitq.convert.runner import (
    LayerSkipSpec,
    build_ckpt_local_inv,
    candidate_param_keys,
)
from fitq.eval_text import EvalError
from fitq.format import block_float
from fitq.format.container import HxFile
from fitq.format.hadamard import RHT, hadamard_matrix, is_tp_col_sharded, unrotate_weight
from fitq.format.header import (
    MATRIX_KINDS,
    ROW_CHUNK,
    ROW_CHUNK_ABOVE,
    rht_from_signs,
    split_streams_to_states,
    streams_to_states,
    unpack_signs,
    untile,
)
from fitq.format.tables import TABLE_KINDS

DEFAULT_EVAL_TABLE_CACHE_BYTES = int(os.environ.get("FITQ_EVAL_TABLE_CACHE_BYTES", str(256 << 20)))
_TABLE_DECODE_CHUNK_ROWS = 16384
_TABLE_GATHER_THREADS = 6
_ATTR_MISSING = object()


def configure_eval_offload_budget(
    arch,
    *,
    activation: str,
    dt: torch.dtype,
    dev: torch.device,
    max_seq_len: int,
    total_vram_override: int | None = None,
) -> dict[str, Any]:
    """Configure MoE expert VRAM budget on ``arch`` for evaluation (BF16 A8 ``hi+lo`` & long-ctx headroom).

    Returns a saved-state dict to pass to :func:`restore_eval_offload_budget` on exit.
    """
    saved: dict[str, Any] = {
        "expert_vram_mult": getattr(arch, "expert_vram_mult", _ATTR_MISSING),
        "offload_vram_headroom_bytes": getattr(arch, "offload_vram_headroom_bytes", _ATTR_MISSING),
    }
    if activation != "a8" or not getattr(arch, "moe", False):
        return saved
    if dt == torch.bfloat16:
        cur_mult = float(getattr(arch, "expert_vram_mult", 1.0) or 1.0)
        arch.expert_vram_mult = max(cur_mult, 2.0)
    total_vram: int | None = total_vram_override
    if total_vram is None and dev.type == "cuda" and torch.cuda.is_available():
        try:
            _, total_vram = _cap_mem_get_info(dev)
        except Exception:
            total_vram = None
    if total_vram is not None and total_vram > 0:
        long_ctx = int(max_seq_len) >= 8192
        target_cap = (14 << 30) if long_ctx else (12 << 30)
        target_frac = 0.22 if long_ctx else 0.19
        a8_headroom = max(DEFAULT_OFFLOAD_HEADROOM_BYTES, min(target_cap, int(total_vram * target_frac)))
        cur_hr = int(getattr(arch, "offload_vram_headroom_bytes", DEFAULT_OFFLOAD_HEADROOM_BYTES))
        arch.offload_vram_headroom_bytes = max(cur_hr, a8_headroom)
    return saved


def restore_eval_offload_budget(arch, saved: dict[str, Any] | None) -> None:
    """Restore ``arch`` offload-budget attributes saved by :func:`configure_eval_offload_budget`."""
    if not saved:
        return
    for key, val in saved.items():
        if val is _ATTR_MISSING:
            if hasattr(arch, key):
                try:
                    delattr(arch, key)
                except Exception:
                    pass
        else:
            setattr(arch, key, val)


def _a8_lo_extra_vram_bytes(
    p_gu: torch.Tensor,
    p_dn: torch.Tensor,
    want_gu_lo: bool,
    want_dn_lo: bool,
) -> int:
    """Extra GPU VRAM required to allocate BF16 ``hi/lo`` split buffers on currently GPU-resident experts."""
    total = 0
    if want_gu_lo and p_gu.device.type == "cuda":
        total += int(p_gu.numel()) * 2
    if want_dn_lo and p_dn.device.type == "cuda":
        total += int(p_dn.numel()) * 2
    return total


def _free_vram_for_eval_offload(arch, dev: torch.device) -> int | None:
    if hasattr(arch, "_free_vram_bytes"):
        try:
            v = arch._free_vram_bytes()
            if v is not None:
                return int(v)
        except Exception:
            pass
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, _ = _cap_mem_get_info(dev)
            return int(free_b)
        except Exception:
            return None
    return None


def _maybe_offload_experts_before_a8_lo(
    arch,
    ex_mod: nn.Module,
    layer_idx: int,
    p_gu: torch.Tensor,
    p_dn: torch.Tensor,
    gu_shape: tuple[int, ...],
    gu_dtype: torch.dtype,
    dn_shape: tuple[int, ...],
    dn_dtype: torch.dtype,
    *,
    num_quant_experts: int,
    want_gu_lo: bool,
    want_dn_lo: bool,
) -> bool:
    """Defensively migrate GPU-resident experts to CPU before allocating A8 ``hi/lo`` buffers if VRAM is tight."""
    if getattr(arch, "offload_experts", "auto") == "never":
        return False
    extra_lo = _a8_lo_extra_vram_bytes(p_gu, p_dn, want_gu_lo, want_dn_lo)
    if extra_lo <= 0:
        return False
    headroom = int(getattr(arch, "offload_vram_headroom_bytes", DEFAULT_OFFLOAD_HEADROOM_BYTES))
    free_v = _free_vram_for_eval_offload(arch, p_gu.device)
    if free_v is None or (extra_lo + headroom <= free_v):
        return False
    gc.collect()
    if p_gu.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    free_v = _free_vram_for_eval_offload(arch, p_gu.device)
    if free_v is None or (extra_lo + headroom <= free_v):
        return False

    E = int(gu_shape[0])
    exp_bytes = int(p_gu.numel()) * int(p_gu.element_size()) + int(p_dn.numel()) * int(p_dn.element_size())
    per_exp_bytes = max(1, exp_bytes // max(1, E))
    explicit = getattr(arch, "offload_expert_chunk", None)
    if explicit is not None:
        chunk_size = max(1, min(E, int(explicit)))
    else:
        budget = int(getattr(arch, "offload_chunk_budget_bytes", DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES))
        budget = min(budget, max(per_exp_bytes, int(0.25 * (free_v + exp_bytes))))
        raw_chunk = max(1, min(E, budget // per_exp_bytes))
        chunk_size = (raw_chunk // 16) * 16 if (raw_chunk >= 16 and raw_chunk < E) else raw_chunk

    was_cuda = p_gu.device.type == "cuda" or p_dn.device.type == "cuda"
    full_replace = num_quant_experts == int(gu_shape[0]) and num_quant_experts == int(dn_shape[0])
    if full_replace:
        # Release GPU weights immediately with zero host copy; SharedExpertStore or the CPU branch below fills them.
        p_gu.data = torch.empty(0, dtype=gu_dtype, device="cpu")
        p_dn.data = torch.empty(0, dtype=dn_dtype, device="cpu")
    else:
        p_gu.data = p_gu.data.detach().cpu().contiguous()
        p_dn.data = p_dn.data.detach().cpu().contiguous()
    if was_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(arch, "_mark_offloaded_experts"):
        arch._mark_offloaded_experts(ex_mod, int(chunk_size))
    else:
        ex_mod._offload_experts = True
        ex_mod._offload_expert_chunk = int(chunk_size)
    log_fn = getattr(arch, "offload_log", None) or (lambda msg: print(msg, file=sys.stderr, flush=True))
    log_fn(
        f"[offload-experts] layer {layer_idx} (pre-a8): migrated {E} routed experts to CPU RAM "
        f"(A8 lo {extra_lo / (1 << 30):.2f} + headroom {headroom / (1 << 30):.2f} GiB > "
        f"free {free_v / (1 << 30):.2f} GiB, chunk={chunk_size})"
    )
    return True


def reader_device(dev: torch.device) -> torch.device:
    """Device that decodes the FITQ weights for a model on ``dev``: the CPU for ``mps``, because MPS has no float64."""
    if dev.type != "mps":
        return dev
    print("[fitq eval] --device mps: MPS has no float64, so the FITQ weights are decoded on the CPU; the model runs on "
          "the Metal GPU", file=sys.stderr, flush=True)
    return torch.device("cpu")


def _input_rht(hx: HxFile, tname: str, device) -> RHT | None:
    """Return input RHT ``U`` for a packed/plain8 record with ``rot_in > 1``, else None (A16 route)."""
    e = hx.entry(tname)
    if e["kind"] not in MATRIX_KINDS or int(e.get("rot_in", 1)) <= 1:
        return None
    return RHT.from_signs(hx.signs(e["sign_in"]), int(e["rot_in"]), device=device)


def _weight_in_rotated(hx: HxFile, tname: str) -> torch.Tensor:
    """FITQ A8 weight unrotation (FORMAT.md): ``W_c = V^T W~ = W U^T`` (input-rotated basis, fp32 on ``hx.device``)."""
    e = hx.entry(tname)
    N, K = e["shape"]
    if e["kind"] == "plain8" and int(e["rot_out"]) == 1 and N * K > ROW_CHUNK_ABOVE:
        return _plain_head(hx, tname, N, K)
    U_id = rht_from_signs(K, 1, None, hx.device)
    neg = unpack_signs(hx._raw(tname, "out_signs"), N, tname) if int(e["rot_out"]) > 1 else None
    if N * K <= ROW_CHUNK_ABOVE:
        Wr = hx.rotated(tname, device=hx.device)
        V = rht_from_signs(N, int(e["rot_out"]), neg, hx.device)
        return unrotate_weight(Wr, U_id, V)
    try:
        Wr = hx.rotated(tname, device=hx.device)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if hx.device.type != "cuda" or "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        Wr = hx.rotated(tname)
    out = torch.empty(N, K, dtype=torch.float32, device=hx.device)
    step = max(ROW_CHUNK, int(e["rot_out"]))
    for a in range(0, N, step):
        b = min(N, a + step)
        V = rht_from_signs(b - a, int(e["rot_out"]), neg[a:b] if neg is not None else None, hx.device)
        out[a:b] = unrotate_weight(Wr[a:b].to(hx.device), U_id, V)
    del Wr
    return out


def _packed_decode_chunk_size(
    n_rows: int,
    k_cols: int,
    decode_dev: torch.device,
    *,
    free_vram_override: int | None = None,
) -> int:
    """VRAM-safe expert batch size for GPU-batched packed decode + FP64 unrotation."""
    if decode_dev.type != "cuda":
        return 1
    free_v = 0
    if free_vram_override is not None:
        free_v = max(0, int(free_vram_override))
    else:
        try:
            free_v = int(torch.cuda.mem_get_info(decode_dev)[0])
        except Exception:
            free_v = 8 << 30
    cap_b = (1024 << 20) if free_v >= (32 << 30) else (512 << 20)
    floor_b = (128 << 20) if free_v >= (32 << 30) else (64 << 20)
    budget = min(cap_b, max(floor_b, free_v // 8))
    # Peak per expert in _unrotate_weight_batch: Wr fp32 (4B) + X fp64 (8B) + transpose Xt fp64 (8B) ~= 20 * N * K.
    per_ex = max(1, int(n_rows) * int(k_cols) * 20)
    return max(1, min(32, int(budget // per_ex)))


def _decode_tiles(states, cc, decoder):
    if decoder is None:
        return cc.qbytes_cpu(states)
    pm = cc.pm
    return decoder.decode(states.contiguous(), 0, int(pm.fitq2["mode_id"]), int(cc.V),
                          int(pm.f_bits), int(pm.sc), int(pm.delta))


def _decode_packed_batch_tensors(
    hx: HxFile,
    items: list[tuple[int, str]],
    *,
    device: torch.device,
    chunk: int = 32,
):
    """Yield ``(sub_items, Wr_batch[M, N, K])`` for packed experts sharing ``(code, N, K, V, centre, unit)``."""
    if not items:
        return
    e0 = hx.entry(items[0][1])
    N, K = int(e0["shape"][0]), int(e0["shape"][1])
    cc, L, kS, V, centre = hx.code_params(e0)
    unit = float(e0["unit"])
    c32 = torch.tensor(centre, dtype=torch.float32, device=device)
    u32 = torch.tensor(unit, dtype=torch.float32, device=device)
    from fitq.convert.runtime.build import prebuilt_decoder
    decoder = prebuilt_decoder(torch.device(device))
    for start in range(0, len(items), chunk):
        sub = items[start : start + chunk]
        M = len(sub)
        raw_all = np.concatenate([hx._streams_u32_rowmajor(tn) for _, tn in sub])
        s_all = torch.stack([hx._s_row(tn) for _, tn in sub], dim=0).to(device).float().unsqueeze(-1)
        if cc.pm.is_split:
            st = split_streams_to_states(raw_all, cc, M * N, K, sub[0][1], device=device)
        else:
            st = streams_to_states(raw_all, L, kS, V, M * N, K, device=device)
        q = untile(_decode_tiles(st, cc, decoder)).reshape(M, N, K)
        del st
        Wr = ((q.float() - c32) * u32) * s_all
        del q, s_all
        yield sub, Wr
        del Wr


def _unrotate_weight_batch(
    Wr_batch: torch.Tensor,
    *,
    rot_in: int,
    signs_in: torch.Tensor | None,
    rot_out: int,
    signs_out: torch.Tensor | None,
) -> torch.Tensor:
    """Batched FP64 ``V^T Wr U`` for ``[M, N, K]`` experts sharing ``(rot_in, rot_out)``."""
    M, N, K = int(Wr_batch.shape[0]), int(Wr_batch.shape[1]), int(Wr_batch.shape[2])
    dev = Wr_batch.device
    X = Wr_batch.double()
    if rot_in > 1 and signs_in is not None:
        H_in = hadamard_matrix(rot_in, dev, torch.float64)
        X = (X.reshape(M, N, K // rot_in, rot_in) @ H_in).reshape(M, N, K) * signs_in.to(dtype=torch.float64).unsqueeze(1)
    if rot_out > 1 and signs_out is not None:
        H_out = hadamard_matrix(rot_out, dev, torch.float64)
        Xt = X.transpose(-2, -1)
        Xt = (Xt.reshape(M, K, N // rot_out, rot_out) @ H_out).reshape(M, K, N) * signs_out.to(dtype=torch.float64).unsqueeze(1)
        X = Xt.transpose(-2, -1)
    return X.to(Wr_batch.dtype)


_EXACT_SKIP_ROLES = frozenset({"table_const", "vision", "mtp", "embedding", "head"})


def _assign_param_tensor(p: torch.Tensor, val: torch.Tensor) -> None:
    """Assign ``val`` onto ``p``, detaching CPU storage so read-only PROT_READ mmaps never SIGSEGV."""
    dst = val.to(device=p.device, dtype=p.dtype)
    if p.device.type == "cpu":
        p.data = dst.contiguous()
    else:
        p.data.copy_(dst)


@contextlib.contextmanager
def _with_module_overrides(overrides: list[tuple[nn.Module, str, torch.Tensor]] | None):
    """Temporarily replace module parameters/buffers (e.g. quantized final norm / hc_head) without modifying originals."""
    if not overrides:
        yield
        return
    saved: list[tuple[nn.Module, str, bool, Any]] = []
    try:
        for mod, pname, val in overrides:
            sub = mod
            parts = pname.split(".")
            for part in parts[:-1]:
                sub = getattr(sub, part)
            leaf = parts[-1]
            if leaf in sub._parameters:
                saved.append((sub, leaf, True, sub._parameters[leaf]))
                sub._parameters[leaf] = nn.Parameter(val, requires_grad=False)
            elif leaf in sub._buffers:
                saved.append((sub, leaf, False, sub._buffers[leaf]))
                sub._buffers[leaf] = val
        yield
    finally:
        for sub, leaf, is_param, orig in reversed(saved):
            if is_param:
                sub._parameters[leaf] = orig
            else:
                sub._buffers[leaf] = orig


def _collect_module_hx_overrides(
    mod: nn.Module | None,
    hx: HxFile,
    *,
    name_candidates_fn,
    label: str,
) -> list[tuple[nn.Module, str, torch.Tensor]]:
    """Collect ``(mod, param_name, tensor)`` overrides from ``hx`` for every matching tensor on ``mod``."""
    if not isinstance(mod, nn.Module):
        return []
    skipped = getattr(hx, "skipped", ())
    all_t = {**dict(mod.named_buffers()), **dict(mod.named_parameters())}
    overrides: list[tuple[nn.Module, str, torch.Tensor]] = []
    for pname, p in all_t.items():
        tname = next((c for c in name_candidates_fn(pname) if c in hx.tensors and c not in skipped), None)
        if tname is None:
            continue
        w = hx.weight(tname)
        if tuple(w.shape) != tuple(p.shape):
            raise EvalError(
                f"{label}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
            )
        overrides.append((mod, pname, w.to(device=p.device, dtype=p.dtype)))
    return overrides


def _collect_hx_final_overrides(arch, hx: HxFile) -> list[tuple[nn.Module, str, torch.Tensor]]:
    """Collect ``exact`` (or stored) overrides for ``arch.norm`` and ``arch.hc_head`` from ``hx``."""
    st_obj = getattr(arch, "st", None)
    st_prefix = str(getattr(st_obj, "prefix", "") or "")
    final_norm_name = str(getattr(st_obj, "final_norm_name", "") or f"{st_prefix}norm.weight")
    norm_stem = (
        final_norm_name[: -len(".weight")] if final_norm_name.endswith(".weight") else final_norm_name
    ).rstrip(".")

    def _norm_cands(pname: str) -> list[str]:
        if pname == "weight":
            cands = [final_norm_name, f"{st_prefix}norm.weight", "model.norm.weight", "norm.weight"]
        else:
            cands = [f"{norm_stem}.{pname}", f"{st_prefix}norm.{pname}", f"model.norm.{pname}", f"norm.{pname}"]
        return list(dict.fromkeys(cands))

    overrides = _collect_module_hx_overrides(
        getattr(arch, "norm", None), hx, name_candidates_fn=_norm_cands, label="Final norm",
    )

    hc_head = getattr(arch, "hc_head", None)
    if isinstance(hc_head, nn.Module):
        def _hc_cands(pname: str) -> list[str]:
            cands = [f"{st_prefix}hc_head.{pname}", f"hc_head.{pname}"]
            return list(dict.fromkeys(cands))

        overrides.extend(
            _collect_module_hx_overrides(hc_head, hx, name_candidates_fn=_hc_cands, label="Final hc_head")
        )
    return overrides


def _collect_hx_embed_norm_overrides(arch, hx: HxFile) -> list[tuple[nn.Module, str, torch.Tensor]]:
    """Collect ``exact`` overrides for ``arch.embed_norm`` (when present) from ``hx``."""
    embed_norm = getattr(arch, "embed_norm", None)
    if not isinstance(embed_norm, nn.Module):
        return []
    st_obj = getattr(arch, "st", None)
    st_prefix = str(getattr(st_obj, "prefix", "") or "")

    def _en_cands(pname: str) -> list[str]:
        return list(dict.fromkeys([f"{st_prefix}embed_norm.{pname}", f"embed_norm.{pname}"]))

    return _collect_module_hx_overrides(embed_norm, hx, name_candidates_fn=_en_cands, label="Embed norm")


def _apply_hx_layer(
    arch,
    layer,
    layer_idx: int,
    hx: HxFile,
    lin_names: dict,
    *,
    activation: str = "a8",
    sim_tp: int = 1,
    skipped_tables: list[str] | None = None,
    handled_tables: set[str] | frozenset[str] | None = None,
) -> tuple[int, int]:
    """Overwrite quantized AND exact weights in decoder ``layer`` from ``hx``.

    Under ``activation="a8"`` (FORMAT.md), rotated packed/plain8 matrices (``rot_in > 1``)
    are loaded in their input-rotated basis ``W_c`` (with exact BF16 ``hi/lo`` split when running
    in BF16) and paired with per-block rotated INT8 activation quantization.
    All ``kind == "exact"`` layer tensors (norms, MoE routers, biases, SSM parameters, protected
    linears) are also copied from ``hx`` so evaluation matches serving weights bit-for-bit.
    When ``sim_tp > 1``, K-sharded (row-parallel) linears and MoE ``down`` projections simulate
    per-rank TP=N activation amax/quantization and BF16 partial-sum reduction.
    Returns ``(quantized_tensors_applied, a8_matrices_bound)``.
    """
    params = dict(layer.named_parameters())
    buffers = dict(layer.named_buffers())
    all_tensors = {**buffers, **params}
    modules = dict(layer.named_modules())
    st_obj = arch.st if hasattr(arch, "st") else None
    inv_local, renames = build_ckpt_local_inv(st_obj)
    tp_spec = getattr(st_obj, "tp_sharding", None)
    eff_sim_tp = max(1, int(sim_tp))
    use_a8 = activation == "a8"
    a8_block = _a8_block_size_for(getattr(hx, "snapshot", "2.0"), meta=getattr(hx, "meta", None)) if use_a8 else None
    applied = 0
    a8_bound = 0
    u_dense_cache: dict[tuple[str, int, str], RHT] = {}
    applied_tnames: set[str] = set()
    written_params: set[str] = set()
    handled_tbl_set = frozenset(handled_tables) if handled_tables else frozenset()

    for (li, short_name), tname in sorted(lin_names.items()):
        if li != layer_idx:
            continue
        if hx.entry(tname).get("role") == "table":
            # Host-side n-gram tables (PLE / Engram) are evaluated on-demand via _hx_host_tables_ctx when bound.
            if tname in handled_tbl_set:
                applied_tnames.add(tname)
                applied += 1
            elif skipped_tables is not None and tname not in skipped_tables:
                skipped_tables.append(tname)
            continue
        candidates = candidate_param_keys(short_name, inv_local, renames)
        target_key = next((c for c in candidates if c in all_tensors), None)
        if target_key is None:
            raise EvalError(
                f"Layer {layer_idx}: quantized tensor {tname!r} (short={short_name!r}) "
                f"does not match any parameter on {type(layer).__name__}"
            )
        p = all_tensors[target_key]
        mod_path = target_key[: -len(".weight")] if target_key.endswith(".weight") else target_key
        mod = modules.get(mod_path)
        u_in: RHT | None = None
        if use_a8:
            ent_lin = hx.entry(tname)
            if ent_lin["kind"] in MATRIX_KINDS and int(ent_lin.get("rot_in", 1)) > 1:
                rot_in_lin = int(ent_lin["rot_in"])
                dkey = (str(ent_lin["sign_in"]), rot_in_lin, str(p.device))
                u_in = u_dense_cache.get(dkey)
                if u_in is None:
                    u_in = RHT.from_signs(hx.signs(ent_lin["sign_in"]), rot_in_lin, device=p.device)
                    u_dense_cache[dkey] = u_in
        lin_tp = 1
        if u_in is not None and eff_sim_tp > 1 and is_tp_col_sharded(f"L{layer_idx}.in.{short_name}", tp_spec=tp_spec):
            k_lin = int(p.shape[-1])
            if k_lin % eff_sim_tp != 0 or (k_lin // eff_sim_tp) % int(u_in.b) != 0:
                raise EvalError(
                    f"Layer {layer_idx}: --sim-tp {eff_sim_tp} incompatible with {tname!r} "
                    f"(K={k_lin}, rot_in={u_in.b}; K/{eff_sim_tp} must divide by rot_in — "
                    f"re-convert with default FITQ 2.0 universal TP or cap input blocks via --rot-in-max)"
                )
            lin_tp = eff_sim_tp
        if u_in is not None and isinstance(mod, nn.Linear) and type(mod).forward is nn.Linear.forward:
            w = _weight_in_rotated(hx, tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            w_hi = w.to(device=p.device, dtype=p.dtype)
            w_lo = (w.to(device=p.device, dtype=torch.float32) - w_hi.float()).to(torch.bfloat16) if p.dtype == torch.bfloat16 else None
            _assign_param_tensor(p, w_hi)
            _bind_a8_linear(mod, u_in, w_lo=w_lo, tp_ranks=lin_tp, block_size=a8_block)
            a8_bound += 1
        else:
            w = hx.weight(tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            _assign_param_tensor(p, w)
            if u_in is not None and isinstance(mod, nn.Module):
                _attach_a8_input_hook(mod, u_in, tp_ranks=lin_tp, block_size=a8_block)
                a8_bound += 1
        applied_tnames.add(tname)
        written_params.add(target_key)
        applied += 1

    # Load ALL kind == "exact" layer tensors from the FITQ checkpoint (norms, routers, biases, SSM params, protected linears)
    layer_pfx = (
        arch.layer_prefix(layer_idx)
        if hasattr(arch, "layer_prefix")
        else (st_obj.layer_prefix(layer_idx) if (st_obj is not None and hasattr(st_obj, "layer_prefix")) else None)
    )
    skipped_set = getattr(hx, "skipped", ())
    tx_rules = getattr(getattr(st_obj, "caps", None), "checkpoint_transposes", ()) or ()
    tx_names = {str(m) for m, _ in tx_rules}
    layer_re = re.compile(rf"(?:^|\.)layers\.{int(layer_idx)}\.(.+)$") if layer_pfx is None else None
    scales = block_float.scales(getattr(hx, "tensors", None) or {}, skipped_set)   # hx.weight() has them applied
    if isinstance(hx, HxFile):
        ex_idx = getattr(hx, "_eval_exact_by_layer", None)
        if ex_idx is None:
            ex_idx = {}
            for tn_all in sorted(hx.tensors):
                ent_all = hx.tensors[tn_all]
                if ent_all.get("kind") != "exact":
                    continue
                if str(ent_all.get("role", "")) in _EXACT_SKIP_ROLES:
                    continue
                raw_layer = ent_all.get("layer")
                key_layer = (
                    raw_layer
                    if (isinstance(raw_layer, int) and not isinstance(raw_layer, bool) and raw_layer >= 0)
                    else None
                )
                ex_idx.setdefault(key_layer, []).append(tn_all)
            hx._eval_exact_by_layer = ex_idx
        cand_exact_names = ex_idx.get(layer_idx, ())
        if layer_pfx is not None and None in ex_idx:
            cand_exact_names = sorted((*cand_exact_names, *ex_idx[None]))
    else:
        cand_exact_names = sorted(getattr(hx, "tensors", ()) or ())
    for tname in cand_exact_names:
        if tname in applied_tnames or tname in skipped_set or tname in scales:
            continue
        ent_ex = hx.tensors[tname]
        if ent_ex.get("kind") != "exact":
            continue
        role_ex = str(ent_ex.get("role", ""))
        if role_ex in _EXACT_SKIP_ROLES:
            continue
        if layer_pfx is not None:
            if not tname.startswith(layer_pfx):
                continue
            short_ex = tname[len(layer_pfx) :]
        else:
            if ent_ex.get("layer") != layer_idx:
                continue
            assert layer_re is not None
            m_ex = layer_re.search(tname)
            if not m_ex:
                continue
            short_ex = m_ex.group(1)
        if role_ex == "table":
            # "Exact" describes storage. The file can contain different values from the teacher.
            if tname in handled_tbl_set:
                applied += 1
            elif skipped_tables is not None and tname not in skipped_tables:
                skipped_tables.append(tname)
            continue
        cands_ex = [short_ex] + [c for c in candidate_param_keys(short_ex, inv_local, renames) if c != short_ex]
        target_key = next((c for c in cands_ex if c in all_tensors), None)
        if target_key is None:
            continue
        p_ex = all_tensors[target_key]
        w_ex = hx.weight(tname)
        if tuple(w_ex.shape) != tuple(p_ex.shape):
            if (
                w_ex.dim() >= 2
                and (short_ex in tx_names or target_key in tx_names)
                and tuple(w_ex.transpose(-2, -1).shape) == tuple(p_ex.shape)
            ):
                w_ex = w_ex.transpose(-2, -1).contiguous()
            else:
                raise EvalError(
                    f"Layer {layer_idx}: exact tensor shape mismatch for {tname!r}: "
                    f"FITQ {tuple(w_ex.shape)} != model {tuple(p_ex.shape)}"
                )
        _assign_param_tensor(p_ex, w_ex)
        applied_tnames.add(tname)
        written_params.add(target_key)

    ex_map = hx._experts.get(layer_idx)
    if ex_map is not None:
        ex_mod = arch.experts(layer)
        if ex_mod is None:
            raise EvalError(f"Layer {layer_idx}: FITQ file contains routed experts but model layer has none")
        E = len(ex_map)
        p_gu = ex_mod.gate_up_proj
        p_dn = ex_mod.down_proj
        gu_shape, gu_dtype, gu_dev = tuple(p_gu.shape), p_gu.dtype, p_gu.device
        dn_shape, dn_dtype, dn_dev = tuple(p_dn.shape), p_dn.dtype, p_dn.device
        # When experts are CPU-offloaded (--offload-experts), p_gu/p_dn live on CPU while hidden_states run on arch.dev.
        # Keep A8 input RHTs (shared_u_gu / u_gu_list / u_dn_list) and GPU packed decoding on the execution device!
        raw_exec_dev = getattr(arch, "dev", None)
        exec_dev = torch.device(raw_exec_dev) if raw_exec_dev is not None else gu_dev
        decode_dev = exec_dev if exec_dev.type == "cuda" else gu_dev
        u_gu_list: list[RHT | None] = [None] * E
        u_dn_list: list[RHT | None] = [None] * E
        u_cache: dict[tuple[str, int, str], RHT] = {}
        gu_keys: set[tuple[str, int, str] | None] = set()
        any_ex_a8 = False

        def _get_u_in(ent_: dict, dev_: torch.device) -> tuple[tuple[str, int, str], RHT]:
            rot_in_ = int(ent_["rot_in"])
            ckey_ = (str(ent_["sign_in"]), rot_in_, str(dev_))
            u_obj_ = u_cache.get(ckey_)
            if u_obj_ is None:
                u_obj_ = RHT.from_signs(hx.signs(ent_["sign_in"]), rot_in_, device=dev_)
                u_cache[ckey_] = u_obj_
            return ckey_, u_obj_

        # Build projection specs: fused ('gate_up' or non-gated 'up') OR unfused ('gate' + 'up' stacked into p_gu)
        ex0 = ex_map[0]
        if "gate_up" in ex0:
            proj_meta = [
                ("gate_up", "gu", u_gu_list, True, None, True),
                ("down", "dn", u_dn_list, False, None, True),
            ]
        elif "gate" in ex0 and "up" in ex0:
            if int(gu_shape[1]) % 2 != 0:
                raise EvalError(
                    f"Layer {layer_idx}: unfused gate+up experts require even gate_up_proj rows, got {gu_shape}"
                )
            half_n = int(gu_shape[1]) // 2
            if use_a8:
                for e_chk in range(E):
                    eg = hx.entry(ex_map[e_chk]["gate"])
                    eu = hx.entry(ex_map[e_chk]["up"])
                    rg, ru = int(eg.get("rot_in", 1)), int(eu.get("rot_in", 1))
                    if (rg, eg.get("sign_in")) != (ru, eu.get("sign_in")):
                        raise EvalError(
                            f"Layer {layer_idx}: unfused expert {e_chk} gate/up have mismatched input rotation "
                            f"(gate rot_in={rg} sign_in={eg.get('sign_in')!r} vs up rot_in={ru} sign_in={eu.get('sign_in')!r}); "
                            "shared input rotation is required for fused A8 evaluation (or pass --activation a16)"
                        )
            proj_meta = [
                ("gate", "gu", u_gu_list, True, slice(0, half_n), True),
                ("up", "gu", u_gu_list, True, slice(half_n, 2 * half_n), False),
                ("down", "dn", u_dn_list, False, None, True),
            ]
        else:
            proj_meta = [
                ("up", "gu", u_gu_list, True, None, True),
                ("down", "dn", u_dn_list, False, None, True),
            ]

        # Pre-scan lightweight header metadata across all experts (shape validation + A8 RHT binding + TP check)
        # so multi-GPU eval peers validate identically and know exact SharedExpertStore specs before decoding.
        for kind, target_tag, u_list, is_gu, row_sl, bind_u in proj_meta:
            t_shape = gu_shape if target_tag == "gu" else dn_shape
            want_slice_shape = (
                (int(row_sl.stop - row_sl.start), int(t_shape[2]))
                if row_sl is not None
                else tuple(t_shape[1:])
            )
            for e in range(E):
                tn = ex_map[e][kind]
                ent = hx.entry(tn)
                N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                if (N_e, K_e) != want_slice_shape:
                    raise EvalError(
                        f"Layer {layer_idx}: expert {e} {kind} shape mismatch: "
                        f"FITQ {(N_e, K_e)} != model {want_slice_shape}"
                    )
                if bind_u:
                    is_a8_e = bool(use_a8 and ent["kind"] in MATRIX_KINDS and int(ent.get("rot_in", 1)) > 1)
                    if is_a8_e:
                        ckey, u_obj = _get_u_in(ent, exec_dev)
                        u_list[e] = u_obj
                        if is_gu:
                            gu_keys.add(ckey)
                        any_ex_a8 = True
                        a8_bound += 1
                    elif is_gu:
                        gu_keys.add(None)

        if use_a8 and any_ex_a8 and eff_sim_tp > 1:
            dn_k = int(dn_shape[-1])
            for e_chk, u_chk in enumerate(u_dn_list):
                if u_chk is not None and (dn_k % eff_sim_tp != 0 or (dn_k // eff_sim_tp) % int(u_chk.b) != 0):
                    raise EvalError(
                        f"Layer {layer_idx}: --sim-tp {eff_sim_tp} incompatible with expert {e_chk} down "
                        f"(K={dn_k}, rot_in={u_chk.b}; K/{eff_sim_tp} must divide by rot_in — "
                        f"re-convert with default FITQ 2.0 universal TP or cap input blocks via --rot-in-max)"
                    )

        want_gu_lo = bool(use_a8 and gu_dtype == torch.bfloat16 and any(u is not None for u in u_gu_list))
        want_dn_lo = bool(use_a8 and dn_dtype == torch.bfloat16 and any(u is not None for u in u_dn_list))

        def _fill_expert_buffers(
            dst_gu: torch.Tensor,
            dst_dn: torch.Tensor,
            dst_gu_lo: torch.Tensor | None,
            dst_dn_lo: torch.Tensor | None,
            *,
            expert_range: tuple[int, int] | None = None,
        ) -> int:
            e_lo, e_hi = (0, E) if expert_range is None else (max(0, int(expert_range[0])), min(E, int(expert_range[1])))
            if e_lo >= e_hi:
                return 0
            n_written = 0
            for kind, target_tag, _u_list, _is_gu, row_sl, _bind_u in proj_meta:
                dst_all = dst_gu if target_tag == "gu" else dst_dn
                lo_all = dst_gu_lo if target_tag == "gu" else dst_dn_lo
                dst_dev = dst_all.device
                dst_dt = dst_all.dtype
                packed_groups: dict[tuple, list[tuple[int, str]]] = {}
                other_items: list[tuple[int, str]] = []
                for e in range(e_lo, e_hi):
                    tn = ex_map[e][kind]
                    ent = hx.entry(tn)
                    N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                    if decode_dev.type == "cuda" and ent["kind"] == "packed" and N_e * K_e <= ROW_CHUNK_ABOVE:
                        _, _, _, V_e, centre_e = hx.code_params(ent)
                        gkey = (
                            str(ent["code"]), N_e, K_e, int(V_e), float(centre_e), float(ent["unit"]),
                            int(ent.get("rot_in", 1)), int(ent.get("rot_out", 1)),
                        )
                        packed_groups.setdefault(gkey, []).append((e, tn))
                    else:
                        other_items.append((e, tn))

                for gkey, items in packed_groups.items():
                    N_g, K_g, rot_in_g, rot_out_g = gkey[1], gkey[2], gkey[6], gkey[7]
                    is_a8_g = bool(use_a8 and rot_in_g > 1)
                    b_chunk = _packed_decode_chunk_size(N_g, K_g, decode_dev)
                    for sub, Wr_b in _decode_packed_batch_tensors(hx, items, device=decode_dev, chunk=b_chunk):
                        if rot_out_g > 1:
                            neg_out_b = torch.stack([unpack_signs(hx._raw(tn, "out_signs"), N_g, tn) for _, tn in sub], dim=0)
                            signs_out_b = (1.0 - 2.0 * neg_out_b.to(torch.float32)).to(decode_dev)
                        else:
                            signs_out_b = None
                        if not is_a8_g and rot_in_g > 1:
                            signs_in_b = torch.stack([_get_u_in(hx.entry(tn), decode_dev)[1].signs for _, tn in sub], dim=0)
                        else:
                            signs_in_b = None
                        W_b = _unrotate_weight_batch(
                            Wr_b, rot_in=rot_in_g, signs_in=signs_in_b, rot_out=rot_out_g, signs_out=signs_out_b,
                        )
                        # Compute BF16 hi/lo split on decode_dev BEFORE any D2H copy (2x less PCIe traffic, bit-exact).
                        w_hi_b = W_b.to(dtype=dst_dt)
                        w_lo_b = (
                            (W_b.to(dtype=torch.float32) - w_hi_b.float()).to(torch.bfloat16)
                            if (lo_all is not None and is_a8_g) else None
                        )
                        if w_hi_b.device != dst_dev:
                            w_hi_b = w_hi_b.to(device=dst_dev)
                        if w_lo_b is not None and w_lo_b.device != dst_dev:
                            w_lo_b = w_lo_b.to(device=dst_dev)
                        e_idxs = [e for e, _ in sub]
                        contiguous_e = len(e_idxs) > 0 and e_idxs == list(range(e_idxs[0], e_idxs[0] + len(e_idxs)))
                        if contiguous_e:
                            e0_c, e1_c = e_idxs[0], e_idxs[0] + len(e_idxs)
                            if row_sl is None:
                                dst_all[e0_c:e1_c].copy_(w_hi_b)
                                if w_lo_b is not None and lo_all is not None:
                                    lo_all[e0_c:e1_c].copy_(w_lo_b)
                            else:
                                dst_all[e0_c:e1_c, row_sl].copy_(w_hi_b)
                                if w_lo_b is not None and lo_all is not None:
                                    lo_all[e0_c:e1_c, row_sl].copy_(w_lo_b)
                        else:
                            for b_i, e_i in enumerate(e_idxs):
                                if row_sl is None:
                                    dst_all[e_i].copy_(w_hi_b[b_i])
                                    if w_lo_b is not None and lo_all is not None:
                                        lo_all[e_i].copy_(w_lo_b[b_i])
                                else:
                                    dst_all[e_i, row_sl].copy_(w_hi_b[b_i])
                                    if w_lo_b is not None and lo_all is not None:
                                        lo_all[e_i, row_sl].copy_(w_lo_b[b_i])
                        n_written += len(sub)
                        del W_b, w_hi_b, w_lo_b, signs_in_b, signs_out_b

                for e_i, tn in other_items:
                    ent = hx.entry(tn)
                    is_a8_ex = bool(use_a8 and ent["kind"] in MATRIX_KINDS and int(ent.get("rot_in", 1)) > 1)
                    w_e = _weight_in_rotated(hx, tn) if is_a8_ex else hx.weight(tn)
                    w_hi_e = w_e.to(dtype=dst_dt)
                    w_lo_e = (
                        (w_e.to(dtype=torch.float32) - w_hi_e.float()).to(torch.bfloat16)
                        if (lo_all is not None and is_a8_ex) else None
                    )
                    if w_hi_e.device != dst_dev:
                        w_hi_e = w_hi_e.to(device=dst_dev)
                    if w_lo_e is not None and w_lo_e.device != dst_dev:
                        w_lo_e = w_lo_e.to(device=dst_dev)
                    if row_sl is None:
                        dst_all[e_i].copy_(w_hi_e)
                        if w_lo_e is not None and lo_all is not None:
                            lo_all[e_i].copy_(w_lo_e)
                    else:
                        dst_all[e_i, row_sl].copy_(w_hi_e)
                        if w_lo_e is not None and lo_all is not None:
                            lo_all[e_i, row_sl].copy_(w_lo_e)
                    n_written += 1
                    del w_e, w_hi_e, w_lo_e
            return n_written

        if _maybe_offload_experts_before_a8_lo(
            arch, ex_mod, layer_idx, p_gu, p_dn, gu_shape, gu_dtype, dn_shape, dn_dtype,
            num_quant_experts=E, want_gu_lo=want_gu_lo, want_dn_lo=want_dn_lo,
        ):
            gu_dev = p_gu.device
            dn_dev = p_dn.device

        shx_store = getattr(arch, "shared_expert_store", None)
        use_shared_q = bool(
            shx_store is not None
            and gu_dev.type == "cpu"
            and dn_dev.type == "cpu"
            and E == int(gu_shape[0])
            and E == int(dn_shape[0])
        )
        if use_shared_q:
            from fitq.convert.shared_experts import SharedTensorSpec

            # Release read-only original expert mappings first so evicted orig pages reclaim immediately.
            p_gu.data = torch.empty(0, dtype=gu_dtype, device="cpu")
            p_dn.data = torch.empty(0, dtype=dn_dtype, device="cpu")
            q_specs = [
                SharedTensorSpec("gate_up_proj", gu_shape, gu_dtype),
                SharedTensorSpec("down_proj", dn_shape, dn_dtype),
            ]
            if want_gu_lo:
                q_specs.append(SharedTensorSpec("gu_lo", gu_shape, torch.bfloat16))
            if want_dn_lo:
                q_specs.append(SharedTensorSpec("dn_lo", dn_shape, torch.bfloat16))
            q_tag = f"L{int(layer_idx):03d}_q_{activation}"

            sh_pair = getattr(arch, "shared_expert_shard", None)
            use_striped_q = (
                isinstance(sh_pair, (tuple, list))
                and len(sh_pair) == 2
                and int(sh_pair[1]) > 1
                and 0 <= int(sh_pair[0]) < int(sh_pair[1])
                and E >= 2
                and hasattr(shx_store, "get_or_create_striped")
            )
            if use_striped_q:
                sh_idx_q, sh_num_q = int(sh_pair[0]), int(sh_pair[1])
                spans_q = [((E * r) // sh_num_q, (E * (r + 1)) // sh_num_q) for r in range(sh_num_q)]
                ranges_q = {s.name: spans_q for s in q_specs}

                def _populate_shared_q_slice(dst: dict[str, torch.Tensor], s_idx: int, _s_num: int) -> None:
                    lo_e, hi_e = spans_q[s_idx]
                    if lo_e >= hi_e:
                        return
                    if "gu_lo" in dst:
                        dst["gu_lo"][lo_e:hi_e].zero_()
                    if "dn_lo" in dst:
                        dst["dn_lo"][lo_e:hi_e].zero_()
                    _fill_expert_buffers(
                        dst["gate_up_proj"], dst["down_proj"], dst.get("gu_lo"), dst.get("dn_lo"),
                        expert_range=(lo_e, hi_e),
                    )

                ro_q, _ = shx_store.get_or_create_striped(
                    q_tag, q_specs, _populate_shared_q_slice,
                    sh_idx=sh_idx_q, sh_num=sh_num_q, ranges=ranges_q,
                )
            else:
                def _populate_shared_q(dst: dict[str, torch.Tensor]) -> None:
                    if "gu_lo" in dst:
                        dst["gu_lo"].zero_()
                    if "dn_lo" in dst:
                        dst["dn_lo"].zero_()
                    _fill_expert_buffers(dst["gate_up_proj"], dst["down_proj"], dst.get("gu_lo"), dst.get("dn_lo"))

                ro_q, _ = shx_store.get_or_create(q_tag, q_specs, _populate_shared_q)
            p_gu.data = ro_q["gate_up_proj"]
            p_dn.data = ro_q["down_proj"]
            p_gu._fitq_ro_mmap = True
            p_gu._fitq_shared_expert = True
            p_dn._fitq_ro_mmap = True
            p_dn._fitq_shared_expert = True
            gu_lo = ro_q.get("gu_lo")
            dn_lo = ro_q.get("dn_lo")
            applied += E * len(proj_meta)
        else:
            # When experts are CPU-offloaded under --expert-source mmap, p_gu/p_dn alias read-only (PROT_READ)
            # safetensors mmap pages (and may be non-contiguous transposed views). Release the old full buffer
            # BEFORE allocating the fresh writable buffer so single-GPU offloaded eval avoids a 2x RAM spike.
            for p_ex, want_sh in ((p_gu, gu_shape), (p_dn, dn_shape)):
                if p_ex.device.type == "cpu":
                    if E == int(want_sh[0]):
                        dt_ex = p_ex.dtype
                        p_ex.data = torch.empty(0, dtype=dt_ex, device="cpu")
                        p_ex.data = torch.empty(want_sh, dtype=dt_ex, device="cpu")
                    else:
                        p_ex.data = p_ex.data.clone().contiguous()
                    if hasattr(p_ex, "_fitq_ro_mmap"):
                        p_ex._fitq_ro_mmap = False
                    if hasattr(p_ex, "_fitq_shared_expert"):
                        p_ex._fitq_shared_expert = False
            gu_lo = torch.zeros_like(p_gu.data) if want_gu_lo else None
            dn_lo = torch.zeros_like(p_dn.data) if want_dn_lo else None
            applied += _fill_expert_buffers(p_gu.data, p_dn.data, gu_lo, dn_lo)

        if E == int(gu_shape[0]) and E == int(dn_shape[0]):
            for pn, pv in params.items():
                if pv is p_gu or pv is p_dn:
                    written_params.add(pn)

        if use_a8 and any_ex_a8:
            only_key = next(iter(gu_keys)) if len(gu_keys) == 1 else None
            shared_u_gu = u_cache[only_key] if only_key is not None else None
            _bind_a8_experts(
                ex_mod, u_gu_list, u_dn_list, shared_u_gu,
                gu_lo=gu_lo, dn_lo=dn_lo, dn_tp_ranks=eff_sim_tp, block_size=a8_block,
            )

    uninit = getattr(layer, "_fitq_uninit_params", None)
    if uninit:
        remaining = sorted(set(uninit) - written_params)
        if remaining:
            raise EvalError(
                f"Layer {layer_idx}: fast-load skipped original parameter(s) {remaining[:8]} "
                f"that were not overwritten by FITQ checkpoint"
            )
        delattr(layer, "_fitq_uninit_params")

    return applied, a8_bound


class _MoECaptureAbort(BaseException):
    """Lightweight control-flow sentinel aborting pre-MoE capture right at ``ex_mod.forward``."""


def _batch_active_widths(n: int, s_max: int, row_lens: list[int] | None, eff_bs: int) -> list[int]:
    if row_lens is None or len(row_lens) != n:
        return [s_max] * n
    bs = max(1, int(eff_bs))
    widths: list[int] = [s_max] * n
    for b0 in range(0, n, bs):
        b1 = min(n, b0 + bs)
        b_len = min(s_max, max(int(row_lens[r]) for r in range(b0, b1)))
        for r in range(b0, b1):
            widths[r] = b_len
    return widths


def _should_compact_hidden(n: int, s_max: int, widths: list[int]) -> bool:
    """True when active-token storage saves >= 10% over a dense ``[n, s_max]`` rectangle."""
    padded = int(n) * int(s_max)
    if padded <= 0 or len(widths) != int(n):
        return False
    active = sum(int(w) for w in widths)
    return active > 0 and active * 10 <= padded * 9


class _CompactHiddenBuffer:
    """Ragged active-token hidden-state container with zero-copy ``h[r0:r1, :b_len]`` views.

    Packs only ``sum(widths)`` active tokens into one contiguous ``[sum(widths), *tail]`` tensor
    while preserving ``.shape == (n, s_max, *tail)``, ``.device``, ``.dtype``, ``.to()``,
    ``.clone()``, ``.detach()``, ``.cpu()``, and accurate ``.numel()`` / ``.nbytes`` storage sizing.
    """

    def __init__(
        self,
        n: int,
        s_max: int,
        tail_shape: tuple[int, ...],
        data: torch.Tensor,
        widths: list[int] | tuple[int, ...],
        *,
        batch_size: int = 1,
    ) -> None:
        self._n = int(n)
        self._s_max = int(s_max)
        self._tail = tuple(int(d) for d in tail_shape)
        self.shape = (self._n, self._s_max, *self._tail)
        self._data = data
        self._widths = tuple(int(w) for w in widths)
        offs = [0] * (self._n + 1)
        acc = 0
        for r, w in enumerate(self._widths):
            acc += w
            offs[r + 1] = acc
        self._offsets = tuple(offs)
        self._batch_size = max(1, int(batch_size))

    @classmethod
    def zeros(
        cls,
        n: int,
        s_max: int,
        sample: torch.Tensor,
        device: torch.device | str,
        widths: list[int] | tuple[int, ...],
        *,
        batch_size: int = 1,
    ) -> "_CompactHiddenBuffer":
        tail = tuple(int(d) for d in sample.shape[2:])
        total_toks = sum(int(w) for w in widths)
        data = torch.zeros((total_toks, *tail), dtype=sample.dtype, device=device)
        return cls(n, s_max, tail, data, widths, batch_size=batch_size)

    @property
    def device(self) -> torch.device:
        return self._data.device

    @property
    def dtype(self) -> torch.dtype:
        return self._data.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def nbytes(self) -> int:
        return int(self._data.numel()) * int(self._data.element_size())

    def element_size(self) -> int:
        return int(self._data.element_size())

    def numel(self) -> int:
        return int(self._data.numel())

    def __len__(self) -> int:
        return self._n

    def clone(self) -> "_CompactHiddenBuffer":
        return _CompactHiddenBuffer(
            self._n, self._s_max, self._tail, self._data.clone(), self._widths, batch_size=self._batch_size,
        )

    def detach(self) -> "_CompactHiddenBuffer":
        return _CompactHiddenBuffer(
            self._n, self._s_max, self._tail, self._data.detach(), self._widths, batch_size=self._batch_size,
        )

    def cpu(self) -> "_CompactHiddenBuffer":
        return self.to("cpu")

    def to(self, *args, **kwargs) -> "_CompactHiddenBuffer":
        moved = self._data.to(*args, **kwargs)
        if moved is self._data:
            return self
        return _CompactHiddenBuffer(
            self._n, self._s_max, self._tail, moved, self._widths, batch_size=self._batch_size,
        )

    def _is_uniform_span(self, r0: int, r1: int, c1: int) -> bool:
        if r0 >= r1:
            return True
        if r1 - r0 == 1:
            return c1 <= self._widths[r0]
        w = self._widths[r0]
        if c1 > w or (self._offsets[r1] - self._offsets[r0]) != (r1 - r0) * w:
            return False
        return all(self._widths[r] == w for r in range(r0 + 1, r1))

    def write_slice_(self, r0: int, r1: int, b_len: int, src: torch.Tensor) -> None:
        if r0 >= r1 or b_len <= 0:
            return
        if self._is_uniform_span(r0, r1, b_len):
            self[r0:r1, :b_len].copy_(src)
            return
        for k, r in enumerate(range(r0, r1)):
            w = min(b_len, self._widths[r])
            if w > 0:
                off = self._offsets[r]
                self._data[off : off + w].copy_(src[k, :w])

    def __getitem__(self, key) -> torch.Tensor:
        if isinstance(key, tuple):
            if len(key) > 2:
                return self[key[:2]][(slice(None), slice(None), *key[2:])]
            r_key, c_key = key[0], key[1]
        else:
            r_key, c_key = key, slice(None)

        if isinstance(r_key, int):
            r = r_key if r_key >= 0 else self._n + r_key
            if not (0 <= r < self._n):
                raise IndexError(f"row index {r_key} out of range for {self._n}")
            w = self._widths[r]
            off = self._offsets[r]
            if isinstance(c_key, slice):
                c0, c1, cstep = c_key.indices(self._s_max)
                if cstep == 1 and c1 <= w:
                    return self._data[off + c0 : off + c1]
                row_full = torch.zeros((self._s_max, *self._tail), dtype=self.dtype, device=self.device)
                if w > 0:
                    row_full[:w].copy_(self._data[off : off + w])
                return row_full[c_key]
            row_full = torch.zeros((self._s_max, *self._tail), dtype=self.dtype, device=self.device)
            if w > 0:
                row_full[:w].copy_(self._data[off : off + w])
            return row_full[c_key]

        if isinstance(r_key, slice) and isinstance(c_key, slice):
            r0, r1, rstep = r_key.indices(self._n)
            c0, c1, cstep = c_key.indices(self._s_max)
            if rstep == 1 and cstep == 1:
                if r0 >= r1 or c0 >= c1:
                    return torch.empty((max(0, r1 - r0), max(0, c1 - c0), *self._tail), dtype=self.dtype, device=self.device)
                if r1 - r0 == 1 and c1 <= self._widths[r0]:
                    off = self._offsets[r0]
                    return self._data[off + c0 : off + c1].unsqueeze(0)
                if self._is_uniform_span(r0, r1, c1):
                    w = self._widths[r0]
                    blk = self._data[self._offsets[r0] : self._offsets[r1]].view(r1 - r0, w, *self._tail)
                    return blk if (c0 == 0 and c1 == w) else blk[:, c0:c1]
                out = torch.zeros((r1 - r0, c1 - c0, *self._tail), dtype=self.dtype, device=self.device)
                for k, r in enumerate(range(r0, r1)):
                    w = self._widths[r]
                    hi = min(c1, w)
                    if hi > c0:
                        off = self._offsets[r]
                        out[k, : hi - c0].copy_(self._data[off + c0 : off + hi])
                return out

        dense = torch.zeros(self.shape, dtype=self.dtype, device=self.device)
        for r, w in enumerate(self._widths):
            if w > 0:
                off = self._offsets[r]
                dense[r, :w].copy_(self._data[off : off + w])
        return dense[key]


def _hidden_buffer(n, width, sample, device, lengths, *, batch_size: int | None = None, compact: bool = False):
    """Allocate eval hidden storage: compact ragged active-token storage when ``compact=True`` saves >=10%,
    else demand-zero anonymous pages for large host rectangles or dense ``torch.zeros``."""
    import mmap
    import sys

    if compact and lengths is not None and len(lengths) == int(n) and int(n) > 0 and int(width) > 0:
        eff_bs = 1 if batch_size is None else max(1, int(batch_size))
        widths = _batch_active_widths(int(n), int(width), lengths, eff_bs)
        if _should_compact_hidden(int(n), int(width), widths):
            return _CompactHiddenBuffer.zeros(int(n), int(width), sample, device, widths, batch_size=eff_bs)

    shape = (n, width, *sample.shape[2:])
    if torch.device(device).type == "cpu" and lengths is not None and sys.platform == "linux":
        import math
        size = math.prod(shape) * sample.element_size()
        if size >= 16 << 20 and any(length < width for length in lengths):
            # frombuffer keeps the mapping alive, including through tensor views.
            pages = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            return torch.frombuffer(pages, dtype=sample.dtype).view(shape)
    return torch.zeros(shape, dtype=sample.dtype, device=device)


def _write_hidden_slice(arch, layer_idx, app, out, r0: int, r1: int, b_len: int, yb: torch.Tensor, in_place: bool) -> None:
    """Write ``yb`` into ``out[r0:r1, :b_len]``, preserving compact history fast path and non-uniform ragged writes."""
    if isinstance(out, _CompactHiddenBuffer) and not out._is_uniform_span(r0, r1, b_len):
        for k, r in enumerate(range(r0, r1)):
            w = min(b_len, out._widths[r])
            if w > 0:
                _write_hidden(arch, layer_idx, app, out[r : r + 1, :w], yb[k : k + 1, :w], False)
        return
    _write_hidden(arch, layer_idx, app, out[r0:r1, :b_len], yb, in_place)


def _superbatch_vram_budget_bytes(dev: torch.device, *, free_vram_override: int | None = None) -> int:
    """VRAM budget for super-batched offloaded-MoE eval (keeps inputs + FP32 outputs safely bounded)."""
    if dev.type != "cuda":
        return 256 << 20
    if free_vram_override is not None:
        free_v = max(0, int(free_vram_override))
    else:
        try:
            free_v = int(torch.cuda.mem_get_info(dev)[0])
        except Exception:
            free_v = 8 << 30
    if free_v >= (32 << 30):
        return min(2048 << 20, max(256 << 20, free_v // 8))
    return min(512 << 20, max(96 << 20, free_v // 10))


def _eval_batch_calls_with_oom_split(
    batch_fn: Callable[..., list[torch.Tensor]],
    ex_mod: nn.Module,
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dev: torch.device,
) -> list[torch.Tensor]:
    """Run ``batch_fn(ex_mod, calls, dev=dev)``, recursively halving on CUDA OOM down to single-call safety."""
    try:
        return batch_fn(ex_mod, calls, dev=dev)
    except torch.cuda.OutOfMemoryError:
        if len(calls) <= 1:
            raise
    # Drop the failed frame and its prepared buffers before allocating either half.
    torch.cuda.empty_cache()
    mid = len(calls) // 2
    return (_eval_batch_calls_with_oom_split(batch_fn, ex_mod, calls[:mid], dev)
            + _eval_batch_calls_with_oom_split(batch_fn, ex_mod, calls[mid:], dev))


def run_offloaded_moe_superbatched_layer(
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
) -> torch.Tensor | None:
    """Super-batch routed-expert PCIe sweeps across multiple ``batch_size`` calls for CPU-offloaded MoE layers.

    Preserves exact ``batch_size`` attention/SSM/norm/router/post-MLP execution per row while streaming
    CPU-offloaded expert chunks over PCIe once per super-batch instead of once per row. Returns ``None``
    when not applicable so caller falls back seamlessly to the standard per-batch loop.
    """
    env_flag = os.environ.get("FITQ_EVAL_SUPERBATCH_MOE", "auto").strip().lower()
    if env_flag in ("0", "off", "false", "no"):
        return None
    if not hasattr(arch, "experts"):
        return None
    ex_mod = arch.experts(layer)
    if ex_mod is None or not hasattr(ex_mod, "gate_up_proj") or not hasattr(ex_mod, "down_proj"):
        return None
    batch_fn = getattr(ex_mod, "_fitq_eval_batch_fn", None)
    if not callable(batch_fn):
        return None
    exec_dev = torch.device(arch.dev)
    is_offloaded = bool(
        ex_mod.gate_up_proj.device.type == "cpu"
        and (exec_dev.type == "cuda" or env_flag in ("1", "on", "true", "yes"))
    )
    if not is_offloaded:
        return None
    n, s_max = int(h_buf.shape[0]), int(h_buf.shape[1])
    cur_bs = max(1, int(batch_size))
    if n <= cur_bs:
        return None

    def _call_layer(xb: torch.Tensor, ib: torch.Tensor) -> torch.Tensor:
        if takes_app:
            return arch.run_layer(layer, layer_idx, xb, ib, app=app)
        return arch.run_layer(layer, layer_idx, xb, ib)

    vram_budget = _superbatch_vram_budget_bytes(exec_dev)
    store_dev = h_buf.device
    out: torch.Tensor | None = None
    orig_ex_fwd = ex_mod.forward
    i = 0
    try:
        while i < n:
            slices: list[tuple[int, int, int]] = []
            calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            acc_vram = 0
            # Phase A: run exact pre-MoE layer prefix per batch and capture routed-expert inputs on CPU.
            captured_box: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

            def _capture_fwd(hs: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor):
                captured_box.append((hs.detach().cpu(), idx.detach().cpu(), wts.detach().cpu()))
                raise _MoECaptureAbort()

            ex_mod.forward = _capture_fwd
            j_cur = i
            while j_cur < n:
                j_nxt = min(n, j_cur + cur_bs)
                b_len = min(s_max, max(row_lens[j_cur:j_nxt])) if row_lens is not None else s_max
                xb = h_buf[j_cur:j_nxt, :b_len] if store_dev == exec_dev else h_buf[j_cur:j_nxt, :b_len].to(exec_dev)
                ib = ids[j_cur:j_nxt, :b_len]
                captured_box.clear()
                aborted = False
                try:
                    _ = _call_layer(xb, ib)
                except _MoECaptureAbort:
                    aborted = True
                finally:
                    del xb
                if not aborted or len(captured_box) != 1:
                    # Layer did not invoke ex_mod.forward as a single routed-MoE step: abort safely to standard path.
                    if i == 0 and not calls:
                        return None
                    raise RuntimeError("offloaded MoE super-batch encountered unexpected non-MoE call mid-layer")
                rec = captured_box[0]
                # Hidden states and staging plus one FP32 result per routed
                # slot until the deterministic reduction at the end of the sweep.
                row_vram = int(rec[0].numel()) * (4 + 4 * int(rec[1].shape[-1]))
                slices.append((j_cur, j_nxt, b_len))
                calls.append(rec)
                acc_vram += row_vram
                j_cur = j_nxt
                if acc_vram >= vram_budget and len(calls) >= 2:
                    break

            # Phase B: ONE PCIe sweep over CPU-offloaded expert chunks for all captured rows in this super-batch.
            ex_mod.forward = orig_ex_fwd
            routed_outs = _eval_batch_calls_with_oom_split(batch_fn, ex_mod, calls, exec_dev)
            del calls

            # Phase C: replay exact layer with cached routed-expert outputs (0 expert PCIe traffic).
            for (r0, r1, b_len), r_out_cpu in zip(slices, routed_outs):
                used = [False]

                def _replay_fwd(_hs: torch.Tensor, _idx: torch.Tensor, _wts: torch.Tensor, _ro=r_out_cpu, _u=used):
                    if _u[0]:
                        raise RuntimeError("offloaded MoE super-batch replay invoked ex_mod.forward more than once")
                    _u[0] = True
                    return _ro.to(device=_hs.device, dtype=_hs.dtype)

                ex_mod.forward = _replay_fwd
                xb = h_buf[r0:r1, :b_len] if store_dev == exec_dev else h_buf[r0:r1, :b_len].to(exec_dev)
                ib = ids[r0:r1, :b_len]
                yb = _call_layer(xb, ib)
                del xb
                if out is None:
                    if yb.shape[2:] == h_buf.shape[2:] and yb.dtype == h_buf.dtype:
                        out = h_buf
                    else:
                        try:
                            out = _hidden_buffer(n, s_max, yb, store_dev, row_lens, batch_size=cur_bs, compact=True)
                        except torch.cuda.OutOfMemoryError:
                            store_dev = torch.device("cpu")
                            torch.cuda.empty_cache()
                            out = _hidden_buffer(n, s_max, yb, store_dev, row_lens, batch_size=cur_bs, compact=True)
                _write_hidden_slice(arch, layer_idx, app, out, r0, r1, b_len, yb, out is h_buf and batch_size == 1)
                del yb
            del routed_outs
            i = j_cur
    finally:
        ex_mod.forward = orig_ex_fwd
    return out


# ----------------------------------------------------------------------------------------------------------------------
# On-demand quantized host lookup-table evaluation (PLE / Engram) with bounded LRU cache
# ----------------------------------------------------------------------------------------------------------------------
class HxTableRowCache:
    """Bounded-RAM on-demand decoder & LRU cache for quantized host tables (``int8row`` / ``packedrow``).

    Decodes ONLY touched row IDs via ``hx.table_rows(tname, unique_ids)`` in bounded chunks and keeps total
    cached decoded row bytes strictly ``<= max_bytes``. Supports optional planted-fault row-index permutation
    (``permute_rows=True``) or custom ``row_index_transform(tname, local_ids, num_rows)`` for RED proofs.
    """

    def __init__(
        self,
        hx: HxFile,
        *,
        dtype: torch.dtype = torch.bfloat16,
        max_bytes: int | None = None,
        per_shard_cap_bytes: int | None = None,
        decode_chunk_rows: int = _TABLE_DECODE_CHUNK_ROWS,
        permute_rows: bool = False,
        row_index_transform: Callable[[str, np.ndarray, int], np.ndarray] | None = None,
    ):
        self.hx = hx
        self.dtype = dtype
        self.max_bytes = int(DEFAULT_EVAL_TABLE_CACHE_BYTES if max_bytes is None else max(0, int(max_bytes)))
        self._per_shard_cap_bytes = None if per_shard_cap_bytes is None else max(0, int(per_shard_cap_bytes))
        self._decode_chunk_rows = max(1, int(decode_chunk_rows))
        self.permute_rows = bool(permute_rows)
        self._row_index_transform = row_index_transform
        self._elem_bytes = int(torch.empty((), dtype=self.dtype).element_size())
        self._lock = threading.Lock()
        # tname -> (sorted_keys_np[M], vals_tensor[M, d], nbytes, pinned_hot)
        self._entries: OrderedDict[str, tuple[np.ndarray, torch.Tensor, int, bool]] = OrderedDict()
        self._total_bytes = 0
        self.peak_bytes = 0
        self.rows_requested = 0
        self.rows_decoded = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.evictions = 0

    def _transform_indices(self, tname: str, local_ids: np.ndarray, num_rows: int) -> np.ndarray:
        if self._row_index_transform is not None:
            return np.asarray(self._row_index_transform(tname, local_ids, num_rows), dtype=np.int64)
        if self.permute_rows and num_rows > 1:
            return (local_ids + 1) % int(num_rows)
        return local_ids

    def _decode_unique(self, tname: str, uniq_ids: np.ndarray) -> torch.Tensor:
        ent = self.hx.entry(tname)
        num_rows, dim = block_float.shape_of(ent)
        n = int(uniq_ids.size)
        if n == 0:
            return torch.empty((0, dim), dtype=self.dtype)
        fetch_ids = self._transform_indices(tname, uniq_ids, num_rows)
        if n <= self._decode_chunk_rows:
            return self.hx.table_rows(tname, fetch_ids).to(dtype=self.dtype)
        out = torch.empty((n, dim), dtype=self.dtype)
        for a in range(0, n, self._decode_chunk_rows):
            b = min(n, a + self._decode_chunk_rows)
            out[a:b] = self.hx.table_rows(tname, fetch_ids[a:b]).to(dtype=self.dtype)
        return out

    def _shard_row_cap(self, dim: int) -> int:
        if self.max_bytes <= 0:
            return 0
        row_b = max(1, int(dim) * self._elem_bytes)
        cap_b = self.max_bytes if self._per_shard_cap_bytes is None else min(self.max_bytes, self._per_shard_cap_bytes)
        return cap_b // row_b

    def _evict_locked(self, keep_tname: str | None = None) -> None:
        while self._total_bytes > self.max_bytes and self._entries:
            victim = next(iter(self._entries))
            if victim == keep_tname and len(self._entries) == 1:
                break
            if victim == keep_tname:
                self._entries.move_to_end(victim)
                victim = next(iter(self._entries))
            _, _, nb, _ = self._entries.pop(victim)
            self._total_bytes -= nb
            self.evictions += 1

    def preload(self, tname: str, raw_local_ids: np.ndarray, *, max_shard_bytes: int | None = None) -> int:
        """Preload frequency-sorted hottest touched rows for ``tname`` strictly within budget."""
        if self.max_bytes <= 0:
            return 0
        flat = np.asarray(raw_local_ids, dtype=np.int64).reshape(-1)
        if flat.size == 0:
            return 0
        ent = self.hx.entry(tname)
        dim = block_float.shape_of(ent)[1]
        row_b = max(1, dim * self._elem_bytes)
        cap_b = self.max_bytes if max_shard_bytes is None else min(self.max_bytes, max(0, int(max_shard_bytes)))
        if self._per_shard_cap_bytes is not None:
            cap_b = min(cap_b, self._per_shard_cap_bytes)
        cap_rows = cap_b // row_b
        if cap_rows <= 0:
            return 0
        uniq, counts = np.unique(flat, return_counts=True)
        if uniq.size > cap_rows:
            top_i = np.argpartition(-counts, cap_rows - 1)[:cap_rows]
            uniq = np.sort(uniq[top_i])
        vals = self._decode_unique(tname, uniq)
        nb = int(vals.numel()) * self._elem_bytes
        with self._lock:
            self.rows_decoded += int(uniq.size)
            old = self._entries.pop(tname, None)
            if old is not None:
                self._total_bytes -= old[2]
            if nb <= self.max_bytes:
                self._entries[tname] = (uniq, vals, nb, True)
                self._total_bytes += nb
                self._evict_locked(keep_tname=tname)
                if self._total_bytes > self.peak_bytes:
                    self.peak_bytes = self._total_bytes
        return int(uniq.size)

    def fetch(self, tname: str, local_ids: np.ndarray) -> torch.Tensor:
        """Fetch decoded rows ``[len(local_ids), d]`` in ``self.dtype``, decoding only cache misses."""
        flat = np.asarray(local_ids, dtype=np.int64).reshape(-1)
        ent = self.hx.entry(tname)
        dim = block_float.shape_of(ent)[1]
        if flat.size == 0:
            return torch.empty((0, dim), dtype=self.dtype)
        uniq, inv = np.unique(flat, return_inverse=True)

        hit_mask: np.ndarray | None = None
        hit_vals: torch.Tensor | None = None
        miss_u = uniq
        with self._lock:
            self.rows_requested += int(flat.size)
            cached = self._entries.get(tname)
            if cached is not None:
                c_keys, c_vals, _, _ = cached
                self._entries.move_to_end(tname)
                pos = np.searchsorted(c_keys, uniq)
                in_b = pos < c_keys.size
                spos = np.where(in_b, pos, 0)
                hit = in_b & (c_keys[spos] == uniq)
                if bool(hit.all()):
                    self.cache_hits += int(uniq.size)
                    out_u = c_vals.index_select(0, torch.from_numpy(spos.astype(np.int64)))
                    return out_u.index_select(0, torch.from_numpy(inv))
                n_hit = int(hit.sum())
                if n_hit > 0:
                    hit_mask = hit
                    hit_vals = c_vals.index_select(0, torch.from_numpy(spos[hit].astype(np.int64)))
                    miss_u = uniq[~hit]

        miss_vals = self._decode_unique(tname, miss_u)
        if hit_mask is not None and hit_vals is not None:
            out_u = torch.empty((uniq.size, dim), dtype=self.dtype)
            out_u[torch.from_numpy(np.nonzero(hit_mask)[0])] = hit_vals
            out_u[torch.from_numpy(np.nonzero(~hit_mask)[0])] = miss_vals
            n_hit_u = int(hit_mask.sum())
        else:
            out_u = miss_vals
            n_hit_u = 0

        cap_rows = self._shard_row_cap(dim)
        with self._lock:
            self.cache_hits += n_hit_u
            self.cache_misses += int(miss_u.size)
            self.rows_decoded += int(miss_u.size)
            if cap_rows > 0:
                existing = self._entries.get(tname)
                if existing is not None:
                    old_k, old_v, old_nb, pinned_hot = existing
                    if pinned_hot and old_k.size >= cap_rows:
                        # Keep frequency-selected hot set intact; do not thrash for cold 1-hit misses.
                        self._entries.move_to_end(tname)
                    else:
                        new_k = np.concatenate([old_k, miss_u])
                        new_v = torch.cat([old_v, miss_vals], dim=0)
                        if new_k.size > cap_rows:
                            # Retain most recently used (current request) + newest residual up to cap_rows.
                            if uniq.size >= cap_rows:
                                keep_k = uniq[:cap_rows]
                                keep_v = out_u[:cap_rows]
                            else:
                                rem_cap = cap_rows - int(uniq.size)
                                keep_old = ~np.isin(old_k, uniq)
                                ok_rem = old_k[keep_old][-rem_cap:]
                                ov_rem = old_v[torch.from_numpy(np.nonzero(keep_old)[0][-rem_cap:])]
                                comb_k = np.concatenate([ok_rem, uniq])
                                comb_v = torch.cat([ov_rem, out_u], dim=0)
                                ord_i = np.argsort(comb_k, kind="mergesort")
                                keep_k = comb_k[ord_i]
                                keep_v = comb_v.index_select(0, torch.from_numpy(ord_i))
                        else:
                            ord_i = np.argsort(new_k, kind="mergesort")
                            keep_k = new_k[ord_i]
                            keep_v = new_v.index_select(0, torch.from_numpy(ord_i))
                        new_nb = int(keep_v.numel()) * self._elem_bytes
                        self._total_bytes -= old_nb
                        self._entries[tname] = (keep_k, keep_v, new_nb, pinned_hot)
                        self._entries.move_to_end(tname)
                        self._total_bytes += new_nb
                        self._evict_locked(keep_tname=tname)
                else:
                    if uniq.size > cap_rows:
                        keep_k = uniq[:cap_rows].copy()
                        keep_v = out_u[:cap_rows].clone()
                    else:
                        keep_k = uniq
                        keep_v = out_u
                    new_nb = int(keep_v.numel()) * self._elem_bytes
                    if new_nb <= self.max_bytes:
                        self._entries[tname] = (keep_k, keep_v, new_nb, False)
                        self._total_bytes += new_nb
                        self._evict_locked(keep_tname=tname)
                if self._total_bytes > self.peak_bytes:
                    self.peak_bytes = self._total_bytes
        return out_u.index_select(0, torch.from_numpy(inv))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "rows_requested": int(self.rows_requested),
                "rows_decoded": int(self.rows_decoded),
                "cache_hits": int(self.cache_hits),
                "cache_misses": int(self.cache_misses),
                "evictions": int(self.evictions),
                "peak_bytes": int(self.peak_bytes),
            }


def _layer_quant_table_names(arch, hx: HxFile, layer_idx: int) -> list[str]:
    """All stored lookup tables in the evaluated layer, including exact records."""
    st_obj = arch.st if hasattr(arch, "st") else None
    layer_pfx = (
        arch.layer_prefix(layer_idx)
        if hasattr(arch, "layer_prefix")
        else (st_obj.layer_prefix(layer_idx) if (st_obj is not None and hasattr(st_obj, "layer_prefix")) else None)
    )
    skipped = getattr(hx, "skipped", ())
    scales = block_float.scales(getattr(hx, "tensors", None) or {}, skipped)   # part of their table
    out: list[str] = []
    for tname in sorted(getattr(hx, "tensors", ()) or ()):
        if tname in skipped or tname in scales:
            continue
        ent = hx.tensors[tname]
        if ent.get("role") != "table" or ent.get("kind") not in (*TABLE_KINDS, "exact"):
            continue
        if layer_pfx is not None:
            if not tname.startswith(layer_pfx):
                continue
        elif ent.get("layer") != layer_idx:
            continue
        out.append(tname)
    return out


def _warm_table_code_params(hx: HxFile, tnames: list[str]) -> None:
    """Resolve code_params on the main thread before multi-threaded ``hx.table_rows`` fetches."""
    for tn in tnames:
        ent = hx.entry(tn)
        if ent["kind"] == "packedrow":
            hx.code_params(ent)


@contextlib.contextmanager
def _hx_host_tables_ctx(
    arch,
    hx: HxFile,
    layer_idx: int,
    active_ids: tuple[torch.Tensor, ...],
    *,
    dtype: torch.dtype = torch.bfloat16,
    max_bytes: int | None = None,
    permute_rows: bool = False,
    row_index_transform: Callable[[str, np.ndarray, int], np.ndarray] | None = None,
    row_cache: HxTableRowCache | None = None,
):
    """Bind on-demand ``hx.table_rows`` lookup for stored host tables on ``layer_idx``.

    Yields ``(handled_table_names, cache_or_None)``. Layers without tables yield ``([], None)``.
    When ``row_cache`` is supplied, it is reused without clearing on exit (caller owns lifecycle).
    """
    quant_tnames = _layer_quant_table_names(arch, hx, layer_idx)
    if not quant_tnames:
        yield [], None
        return

    quant_set = set(quant_tnames)
    _warm_table_code_params(hx, quant_tnames)
    owns_cache = row_cache is None
    eff_max_b = int(DEFAULT_EVAL_TABLE_CACHE_BYTES if max_bytes is None else max(0, int(max_bytes)))
    per_shard_b = max(0, eff_max_b // max(1, len(quant_tnames))) if eff_max_b > 0 else 0
    cache = (
        row_cache
        if row_cache is not None
        else HxTableRowCache(
            hx,
            dtype=dtype,
            max_bytes=eff_max_b,
            per_shard_cap_bytes=per_shard_b,
            permute_rows=permute_rows,
            row_index_transform=row_index_transform,
        )
    )

    # 1. Custom / generic architecture hook (e.g. lightweight test harnesses)
    if hasattr(arch, "bind_hx_table_fetcher"):
        with arch.bind_hx_table_fetcher(layer_idx, quant_tnames, cache) as handled:
            try:
                yield list(handled), cache
            finally:
                if owns_cache:
                    cache.clear()
        return

    # 2. Qwen4 / Flash-Next PLE n-gram sharded tables (arch.ngram(layer_idx))
    if hasattr(arch, "ngram") and layer_idx in getattr(arch, "ple_layers", ()):
        ng = arch.ngram(layer_idx)
        bound = [tn for tn in ng.names if tn in quant_set]
        if bound:
            orig_cache = ng._cache
            orig_fetch = ng._fetch_tensor
            n_shards = len(ng.names)
            n_workers = min(_TABLE_GATHER_THREADS, max(1, n_shards))

            def _hx_fetch_tensor(r: np.ndarray) -> torch.Tensor:
                if r.size == 0:
                    return torch.empty((0, ng.dim), dtype=dtype)
                sh, lo = np.divmod(r, ng.rows)
                order = np.argsort(r, kind="stable")
                sh_o, lo_o = sh[order], lo[order]
                bounds = np.searchsorted(sh_o, np.arange(n_shards + 1))
                out = torch.empty((r.size, ng.dim), dtype=dtype)

                def _one(s: int) -> None:
                    a, b = int(bounds[s]), int(bounds[s + 1])
                    if a >= b:
                        return
                    tn_s = ng.names[s]
                    idx_s = lo_o[a:b]
                    if tn_s in quant_set:
                        vals_s = cache.fetch(tn_s, idx_s)
                    else:
                        raw_s = np.array(ng.tables[s][idx_s], copy=True)
                        t_s = torch.from_numpy(raw_s)
                        vals_s = (t_s.view(torch.bfloat16) if raw_s.dtype == np.uint16 else t_s).to(dtype=dtype)
                    out[torch.from_numpy(order[a:b])] = vals_s

                if n_workers > 1:
                    with ThreadPoolExecutor(n_workers) as ex:
                        list(ex.map(_one, range(n_shards)))
                else:
                    for s in range(n_shards):
                        _one(s)
                return out

            try:
                ng._cache = None
                ng._fetch_tensor = _hx_fetch_tensor
                if eff_max_b > 0 and active_ids:
                    parts = [ng.ids(x).reshape(-1).numpy() for x in active_ids if x is not None and x.numel()]
                    if parts:
                        all_r = parts[0] if len(parts) == 1 else np.concatenate(parts)
                        sh_all, lo_all = np.divmod(all_r, ng.rows)
                        ord_all = np.argsort(sh_all, kind="stable")
                        sh_s, lo_s = sh_all[ord_all], lo_all[ord_all]
                        b_all = np.searchsorted(sh_s, np.arange(n_shards + 1))

                        def _pre_one(s: int) -> None:
                            tn_s = ng.names[s]
                            if tn_s not in quant_set:
                                return
                            a, b = int(b_all[s]), int(b_all[s + 1])
                            if a < b:
                                cache.preload(tn_s, lo_s[a:b], max_shard_bytes=per_shard_b)

                        if n_workers > 1:
                            with ThreadPoolExecutor(n_workers) as ex:
                                list(ex.map(_pre_one, range(n_shards)))
                        else:
                            for s in range(n_shards):
                                _pre_one(s)
                yield bound, cache
            finally:
                ng._cache = orig_cache
                ng._fetch_tensor = orig_fetch
                if owns_cache:
                    cache.clear()
            return

    # 3. HyV4Flash / DeepSeekV41 Engram single-table per layer
    engram_layout = getattr(arch, "engram_layout", None)
    if engram_layout is not None and hasattr(arch, "_engram_row_cache"):
        pfx = arch.layer_prefix(layer_idx)
        hy_name = f"{pfx}engram_layer.multi_head_embedding.embedding.weight"
        ds_name = f"{pfx}engram.embed.weight"
        if hy_name in quant_set and hasattr(arch, "_read_engram_rows_np"):
            orig_entry = arch._engram_row_cache.pop(layer_idx, None)
            orig_read = arch._read_engram_rows_np

            def _hx_read_hy(lid: int, uniq: np.ndarray) -> np.ndarray:
                if int(lid) == int(layer_idx):
                    return cache.fetch(hy_name, uniq).float().numpy()
                return orig_read(lid, uniq)

            try:
                arch._read_engram_rows_np = _hx_read_hy
                if eff_max_b > 0 and active_ids and getattr(arch, "engram_hasher", None) is not None:
                    parts = [arch.engram_hasher.hash_layer(x, layer_idx)[0].reshape(-1) for x in active_ids if x is not None and x.numel()]
                    if parts:
                        cache.preload(hy_name, np.concatenate(parts), max_shard_bytes=eff_max_b)
                yield [hy_name], cache
            finally:
                arch._read_engram_rows_np = orig_read
                if orig_entry is not None:
                    arch._engram_row_cache[layer_idx] = orig_entry
                if owns_cache:
                    cache.clear()
            return

        if ds_name in quant_set and hasattr(arch, "_fetch_engram_rows_np"):
            orig_entry = arch._engram_row_cache.pop(layer_idx, None)
            orig_fetch_ds = arch._fetch_engram_rows_np

            def _hx_fetch_ds(lid: int, uniq: np.ndarray) -> np.ndarray:
                if int(lid) == int(layer_idx):
                    return cache.fetch(ds_name, uniq).float().numpy()
                return orig_fetch_ds(lid, uniq)

            try:
                arch._fetch_engram_rows_np = _hx_fetch_ds
                if getattr(arch, "eval_engram_lookup", False):
                    arch._engram_row_cache[layer_idx] = _BatchLookup(lambda ids: cache.fetch(ds_name, ids),
                                                                   engram_layout.head_dim, dtype)
                elif eff_max_b > 0 and active_ids and getattr(arch, "engram_hasher", None) is not None:
                    lhi = engram_layout.layer_ids.index(layer_idx)
                    parts = [arch.engram_hasher.hash_layer(x, lhi).reshape(-1) for x in active_ids if x is not None and x.numel()]
                    if parts:
                        cache.preload(ds_name, np.concatenate(parts), max_shard_bytes=eff_max_b)
                yield [ds_name], cache
            finally:
                arch._fetch_engram_rows_np = orig_fetch_ds
                arch._engram_row_cache.pop(layer_idx, None)
                if orig_entry is not None:
                    arch._engram_row_cache[layer_idx] = orig_entry
                if owns_cache:
                    cache.clear()
            return

    # Fallback: architecture has quantized table tensor(s) we do not know how to bind -> leave unhandled so warning fires.
    if owns_cache:
        cache.clear()
    yield [], None


@torch.no_grad()
def _plain_head(hx, name, n, k):
    """Expand checked byte stripes directly into the final input-rotated matrix."""
    from fitq.convert.runtime.compat import mem_get_info

    mm, base = hx._part_buf(name)
    off, size = hx._part_loc(name, "u8")
    if size != n*k:
        raise EvalError(f"{name}: invalid plain8 byte count")
    scales = hx._s_row(name).to(hx.device)
    out = torch.empty(n, k, device=hx.device, dtype=torch.float32)
    budget = 16 << 20
    if out.is_cuda:
        budget = min(budget, mem_get_info(out.device)[0] // 8)
    step = max(1, min(ROW_CHUNK, budget // k))
    for a in range(0, n, step):
        b = min(n, a + step)
        raw = np.frombuffer(mm, np.uint8, (b-a)*k, base+off+a*k).copy()
        dst = out[a:b]
        dst.copy_(torch.from_numpy(raw).view(b-a, k).to(hx.device))
        dst.sub_(128.)
        torch.mul(scales[a:b, None], dst, out=dst)
        del raw
    return out


def _teacher_head(arch, teacher, quant, chunk, *, available=None):
    from fitq.convert.runtime.compat import mem_get_info

    if (teacher.dtype != torch.bfloat16 or quant.dtype != torch.float32 or not teacher.is_contiguous()
            or getattr(arch, "fp32_eval_logits", None) != getattr(arch, "logits", False)
            or teacher.untyped_storage().data_ptr() == quant.untyped_storage().data_ptr()):
        return teacher
    if available is None:
        if not teacher.is_cuda:
            return teacher
        available = mem_get_info(teacher.device)[0]
    if available < 2*teacher.nbytes + chunk*teacher.shape[0]*48 + (2 << 30):
        return teacher
    try:
        return teacher.float()
    except torch.cuda.OutOfMemoryError:
        return teacher


def _write_hidden(arch, layer, app, dst, src, in_place):
    if (in_place and dst.device.type == "cpu" and dst.shape == src.shape and dst.dtype == src.dtype
            and len(dst) == 1 and getattr(arch, "compact_history_slots", False)):
        step = layer if app is None else app
        if (arch.schedule[step][0] == layer and layer % arch.block and layer != getattr(arch, "loop", (-1,))[0]):
            before, after = arch.history_refs(step), arch.history_refs(step+1)
            before.pop("h")
            after.pop("h")
            if before == after:
                arch.history_out(dst).copy_(arch.history_out(src))
                return
    dst.copy_(src)


class _BatchLookup:
    """Only the output spans the full call. Decode, round and gather in bounded CPU stripes."""
    def __init__(self, fetch, dim, dtype):
        self.fetch, self.dim, self.dtype = fetch, dim, dtype

    def lookup(self, hash_ids, fetch_miss=None):
        flat = np.asarray(hash_ids).reshape(-1)
        out = torch.empty((len(flat), self.dim), dtype=self.dtype)
        for a in range(0, len(flat), _TABLE_DECODE_CHUNK_ROWS):
            ids, inv = np.unique(flat[a:a+_TABLE_DECODE_CHUNK_ROWS], return_inverse=True)
            rows = torch.as_tensor(self.fetch(ids)).to(self.dtype)
            out[a:a+len(inv)] = rows.index_select(0, torch.from_numpy(inv))
        return out


@contextlib.contextmanager
def _original_tables(arch, layer, ids, default):
    layout = getattr(arch, "engram_layout", None)
    if (not getattr(arch, "eval_engram_lookup", False) or layout is None
            or layer not in layout.layer_ids or layer in arch._engram_row_cache):
        with default(arch, [layer], *ids):
            yield
        return
    arch._engram_row_cache[layer] = _BatchLookup(lambda keys: arch._fetch_engram_rows_np(layer, keys),
                                                layout.head_dim, arch.dtype)
    try:
        yield
    finally:
        arch._engram_row_cache.pop(layer, None)


def build_eval_layer_skip_plan(
    arch,
    hx: HxFile,
    lin_names: dict,
    layer_idx: int,
) -> LayerSkipSpec | None:
    """Compute original-checkpoint tensors/params guaranteed overwritten by ``_apply_hx_layer`` for ``layer_idx``.

    Used when ``need_orig_layer == False`` (100% teacher ref-cache hit) to skip reading/copying
    quantized BF16/block-FP linear and routed-expert tensors while keeping every unquantized parameter
    (norms, routers, biases, SSM/conv1d params, and any unquantized/skipped linears) loaded bit-for-bit.
    """
    if not hasattr(arch, "build_layer") or "skip_params" not in inspect.signature(arch.build_layer).parameters:
        return None
    if not (hasattr(arch, "layer_prefix") and hasattr(arch, "layer_names")):
        return None

    st_obj = getattr(arch, "st", None)
    inv_local, renames = build_ckpt_local_inv(st_obj)
    layer_pfx = arch.layer_prefix(layer_idx)
    layer_ckpt_set = set(arch.layer_names(layer_idx))

    concat_srcs: set[str] = set()
    if st_obj is not None and isinstance(getattr(st_obj, "arch", None), dict):
        for srcs in (st_obj.arch.get("checkpoint_concat") or {}).values():
            concat_srcs.update(str(s) for s in srcs)
    caps = getattr(st_obj, "caps", None)
    if caps is not None and hasattr(caps, "fp32_leaves"):
        fp32_leaves = caps.fp32_leaves
    else:
        fp32_leaves = getattr(arch, "_KEEP_FP32_LEAVES", frozenset({"A_log", "dt_bias", "e_score_correction_bias"}))

    skip_routed_experts = False
    skip_params: set[str] = set()
    ex_map = getattr(hx, "_experts", {}).get(layer_idx)
    if ex_map and hasattr(arch, "expert_tensor_names"):
        exp_e: int | None = None
        tc = getattr(arch, "tc", None)
        if st_obj is not None and tc is not None:
            try:
                exp_e = int(st_obj.value(tc, "num_experts"))
            except Exception:
                exp_e = None
        if exp_e is None and tc is not None:
            for k_e in ("num_experts", "num_local_experts", "n_routed_experts"):
                v_e = tc.get(k_e) if isinstance(tc, dict) else getattr(tc, k_e, None)
                if v_e is not None:
                    exp_e = int(v_e)
                    break
        if exp_e is not None and len(ex_map) == exp_e:
            skip_routed_experts = True
            skip_params.update(arch.expert_tensor_names(""))

    skipped_hx = getattr(hx, "skipped", ())
    skip_ckpt_names: set[str] = set()
    for (li, short_name), tname in lin_names.items():
        if li != layer_idx or tname in skipped_hx:
            continue
        if hx.entry(tname).get("role") == "table":
            continue
        if tname in layer_ckpt_set:
            ckpt_key = tname
        elif tname.endswith(".weight") and tname[:-7] in layer_ckpt_set:
            ckpt_key = tname[:-7]
        else:
            continue
        if not ckpt_key.startswith(layer_pfx):
            continue
        rel = ckpt_key[len(layer_pfx) :]
        if rel in concat_srcs or rel.rsplit(".", 1)[-1] in fp32_leaves:
            continue
        cands = candidate_param_keys(short_name, inv_local, renames)
        if any(c.rsplit(".", 1)[-1] in fp32_leaves for c in cands):
            continue
        skip_ckpt_names.add(ckpt_key)
        skip_params.update(cands)

    if not skip_routed_experts and not skip_ckpt_names:
        return None
    return LayerSkipSpec(
        skip_routed_experts=skip_routed_experts,
        skip_names=frozenset(skip_ckpt_names),
        skip_params=frozenset(skip_params),
    )


def make_eval_layer_skip_fn(
    arch,
    hx: HxFile,
    lin_names: dict,
    states: list[dict[str, Any]],
) -> Callable[[int], LayerSkipSpec | None]:
    """Return a cached per-layer skip resolver active whenever no active pass requires original weights."""
    cache: dict[int, LayerSkipSpec | None] = {}

    def _skip_for(layer_idx: int) -> LayerSkipSpec | None:
        if any(ps["active"] and ps.get("needs_orig", True) for ps in states):
            return None
        l_i = int(layer_idx)
        if l_i not in cache:
            cache[l_i] = build_eval_layer_skip_plan(arch, hx, lin_names, l_i)
        return cache[l_i]

    return _skip_for


def build_eval_layer(
    arch,
    prefetcher,
    phys_l: int,
    nxt_l: int | None,
    skip_fn: Callable[[int], LayerSkipSpec | None],
    *,
    skip_build: bool = False,
):
    """Build layer ``phys_l`` (via ``prefetcher`` when available), honoring ``skip_fn`` and cached-layer skip."""
    if skip_build:
        if prefetcher is not None and nxt_l is not None:
            prefetcher.prefetch(nxt_l)
        return None
    if prefetcher is not None:
        return prefetcher.build(phys_l, nxt_l)
    spec = skip_fn(phys_l)
    if spec is not None and spec.active and "skip_params" in inspect.signature(arch.build_layer).parameters:
        return arch.build_layer(
            phys_l,
            skip_routed_experts=spec.skip_routed_experts,
            skip_names=spec.skip_names,
            skip_params=spec.skip_params,
        )
    return arch.build_layer(phys_l)


def resolve_eval_orig_head(arch, dev: torch.device, dt: torch.dtype, *, is_tied: bool) -> torch.Tensor:
    """Load teacher ``lm_head`` weight, reusing already-resident ``arch.embed_w`` on tied FamilyAdapter models."""
    from fitq.convert.families.base import FamilyAdapter

    embed_w = getattr(arch, "embed_w", None)
    st_obj = getattr(arch, "st", None)
    if (
        is_tied
        and isinstance(arch, FamilyAdapter)
        and type(arch).head_weight is FamilyAdapter.head_weight
        and isinstance(embed_w, torch.Tensor)
        and getattr(arch, "head_name", None) == getattr(st_obj, "embedding_name", None)
    ):
        return embed_w.to(device=dev, dtype=dt)
    return arch.head_weight().to(device=dev, dtype=dt)
