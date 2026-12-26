# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Layer module cleanup helper for sensitivity measurement and streaming evaluation."""
from __future__ import annotations

import contextlib
import os
import types

import torch

_UNIFIED_TIGHT_RAM_BYTES = 140 << 30


def _resolve_unified_pool_bytes(
    dev: torch.device | None,
    *,
    vram_total_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    max_host_ram_bytes: int | None = None,
    sh_num: int = 1,
    unified_override: bool | None = None,
    use_sysconf_fallback: bool = False,
) -> tuple[bool, int | None, int | None]:
    """Return ``(is_unified, vram_total_bytes, unified_pool_bytes_per_shard)``."""
    vram_tot = vram_total_bytes
    if vram_tot is None and dev is not None and dev.type == "cuda" and torch.cuda.is_available():
        try:
            vram_tot = int(torch.cuda.get_device_properties(dev).total_memory)
        except Exception:
            vram_tot = None
    is_uni = unified_override
    if is_uni is None:
        if dev is not None and dev.type == "cuda":
            try:
                from fitq.convert.runtime.compat import is_unified_memory_device

                is_uni = bool(is_unified_memory_device(dev))
            except Exception:
                is_uni = False
        else:
            is_uni = False
    if not is_uni:
        return False, vram_tot, None
    host_avail = avail_host_ram_bytes
    if host_avail is None:
        from fitq.convert.runtime.compat import unified_available_bytes

        host_avail = unified_available_bytes()
    if host_avail is None:
        from fitq.convert.runner import available_host_ram_bytes

        host_avail = available_host_ram_bytes(fallback=None, use_sysconf_fallback=use_sysconf_fallback)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        cap_b = int(max_host_ram_bytes)
        host_avail = cap_b if host_avail is None else min(int(host_avail), cap_b)
    per_sh_host = (int(host_avail) // max(1, int(sh_num))) if (host_avail is not None and int(host_avail) > 0) else None
    if vram_tot is not None and vram_tot > 0 and per_sh_host is not None:
        pool_b: int | None = min(int(vram_tot), per_sh_host)
    elif per_sh_host is not None:
        pool_b = per_sh_host
    elif vram_tot is not None and vram_tot > 0:
        pool_b = int(vram_tot)
    else:
        pool_b = None
    return True, vram_tot, pool_b


def release_layer_mod(arch, layer_mod) -> None:
    """Break bound-method reference cycles and drop shared-expert mmap storage so OS/VRAM reclaim immediately."""
    if layer_mod is None:
        return
    if hasattr(layer_mod, "_fitq_sens_packed_meta"):
        try:
            delattr(layer_mod, "_fitq_sens_packed_meta")
        except Exception:
            pass
    if not hasattr(arch, "experts"):
        return
    try:
        ex = arch.experts(layer_mod)
    except Exception:
        return
    if ex is None:
        return
    # Break EVERY bound-method reference cycle on ex (e.g. forward, patched hooks) so del layer_mod frees immediately.
    ex_dict = getattr(ex, "__dict__", None)
    if isinstance(ex_dict, dict):
        for attr in [k for k, v in list(ex_dict.items()) if isinstance(v, types.MethodType) or k == "forward"]:
            ex_dict.pop(attr, None)
    # Explicitly detach read-only shared-expert mmap storage so unlinked /dev/shm blobs reclaim synchronously.
    for p in list(ex.parameters(recurse=False)):
        if getattr(p, "_fitq_shared_expert", False) or getattr(p, "_fitq_ro_mmap", False):
            p.data = torch.empty(0, dtype=p.dtype, device="cpu")
    for bname, buf in list(ex.named_buffers(recurse=False)):
        if buf is not None and (
            bname in ("_fitq_gu_lo", "_fitq_dn_lo")
            or getattr(buf, "_fitq_shared_expert", False)
            or getattr(buf, "_fitq_ro_mmap", False)
        ):
            ex._buffers[bname] = None


def standin_expert_batch(W: torch.Tensor, max_batch: int = 32, target_fp32_bytes: int = 256 << 20) -> int:
    """Choose VRAM-safe expert batch size for rotated stand-in quantization (prevents 28+ GiB spikes on huge MoEs)."""
    if W.ndim < 3 or int(W.shape[0]) <= 1:
        return 1
    per_e_fp32 = max(1, int(W[0].numel()) * 4)
    return max(1, min(int(max_batch), int(W.shape[0]), int(target_fp32_bytes) // per_e_fp32))


def striped_expert_range(n_experts: int, s_i: int, s_n: int, batch: int) -> tuple[int, int]:
    """Partition ``[0, n_experts)`` across ``s_n`` ranks on ``batch`` boundaries for 0-bit identical batched stand-ins."""
    E = max(0, int(n_experts))
    bs = max(1, int(batch))
    sn = max(1, int(s_n))
    si = max(0, min(sn, int(s_i)))
    n_b = (E + bs - 1) // bs
    b0 = (si * n_b) // sn
    b1 = ((si + 1) * n_b) // sn
    return min(E, b0 * bs), min(E, b1 * bs)


@torch.no_grad()
def pack_buffered_expert_captures(
    bufs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    dom_of_row: torch.Tensor,
    n_experts: int,
    dev: torch.device,
    *,
    materialize_x_sorted: bool = True,
):
    """Concatenate micro-batch expert captures across a full chunk so ``_score_fused_experts_chunked`` sweeps experts ONCE."""
    x_flat = torch.cat([b[0] for b in bufs], dim=0).to(dev)
    idx_flat = torch.cat([b[1] for b in bufs], dim=0).to(dev)
    wts_flat = torch.cat([b[2] for b in bufs], dim=0).to(dev)
    g_flat = torch.cat([b[3] for b in bufs], dim=1).to(dev)
    row_of_tok = torch.cat([b[4] for b in bufs], dim=0).to(dev)
    vm_flat = torch.cat([b[5] for b in bufs], dim=0).to(dev)

    K_top = int(idx_flat.shape[-1])
    flat_e = idx_flat.reshape(-1).long()
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e, minlength=n_experts)[:n_experts]
    offs = torch.cumsum(counts, 0).to(torch.int32)
    tok_sorted = order // K_top
    wts_sorted = wts_flat.reshape(-1).index_select(0, order)
    exp_sorted = flat_e.index_select(0, order)
    x_out = x_flat.index_select(0, tok_sorted) if materialize_x_sorted else x_flat
    row_sorted = row_of_tok.index_select(0, tok_sorted)
    vm_sorted = vm_flat.index_select(0, tok_sorted)
    dom_sorted = dom_of_row.index_select(0, row_sorted)
    return x_out, wts_sorted, tok_sorted, exp_sorted, row_sorted, dom_sorted, vm_sorted, counts, offs, g_flat


def fused_experts_module(arch, lmod, is_moe: bool) -> tuple[object | None, bool]:
    """Return ``(ex_mod, has_fused_3d_experts)`` for ``lmod``."""
    ex_mod = arch.experts(lmod) if (is_moe and hasattr(arch, "experts")) else None
    has_fused = (
        ex_mod is not None
        and isinstance(getattr(ex_mod, "gate_up_proj", None), torch.Tensor)
        and ex_mod.gate_up_proj.ndim == 3
        and isinstance(getattr(ex_mod, "down_proj", None), torch.Tensor)
        and ex_mod.down_proj.ndim == 3
    )
    return ex_mod, has_fused


def iter_expert_chunk_standins(
    w_clean_c: torch.Tensor | None,
    wq_by_sp: dict[str, torch.Tensor] | None,
    specs: list[str],
    e0: int,
    e1: int,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    stream_seed: int | None = None,
    rot_in_max: int | None = 128,
):
    """Yield ``(spec, w_q_chunk_on_dev)`` by slicing ``wq_by_sp`` or streaming quantization on ``dev``."""
    if wq_by_sp:
        for sp in specs:
            wq = wq_by_sp[sp]
            yield sp, (wq[e0:e1] if (wq.device == dev and wq.dtype == dtype) else wq[e0:e1].to(dev, dtype))
        return
    assert w_clean_c is not None and stream_seed is not None
    from fitq.budget.probe_math import PROBE_SPECS_20, _expert_weights

    pair_specs = [PROBE_SPECS_20[sp] for sp in specs]
    q_list = _expert_weights(
        w_clean_c, pair_specs, seed=int(stream_seed) + int(e0) * 31,
        rot_out=True, rot_in_max=rot_in_max, expert_batch=32, compute_dev=dev,
    )
    del w_clean_c
    for sp, q in zip(specs, q_list):
        yield sp, (q if (q.device == dev and q.dtype == dtype) else q.to(dev, dtype))


def choose_fisher_bwd_bs(
    *,
    dev: torch.device,
    S: int,
    huge_layer_vram: bool,
    carry_w: int = 0,
    max_layer_bytes: int = 0,
    sh_num: int = 1,
    vram_total_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    unified_override: bool | None = None,
) -> int:
    """Choose hardware-aware backward micro-batch size across 16/24/32/48/64/80/96 GB discrete GPUs & GB10 unified RAM.

    Respects ``FITQ_FISHER_BWD_BS`` env override. On unified-memory devices (e.g. GB10 / DGX Spark), sizes strictly
    from ``min(vram, available_host_ram) / sh_num`` minus one layer's expert footprint so host+GPU memory is never
    double-counted.
    """
    raw = os.environ.get("FITQ_FISHER_BWD_BS")
    if raw is not None and raw.strip() != "":
        try:
            return max(1, int(raw.strip()))
        except ValueError:
            pass
    if dev.type != "cuda":
        return 2
    is_uni, vram_tot, uni_pool_b = _resolve_unified_pool_bytes(
        dev,
        vram_total_bytes=vram_total_bytes,
        avail_host_ram_bytes=avail_host_ram_bytes,
        sh_num=sh_num,
        unified_override=unified_override,
    )
    eff_mem_b = vram_tot
    if is_uni and uni_pool_b is not None:
        # Huge layers hold clean offloaded experts and quantized stand-ins simultaneously (2x max_layer_bytes).
        layer_mult = 2 if huge_layer_vram else 1
        eff_mem_b = max(0, int(uni_pool_b) - layer_mult * int(max_layer_bytes))
    wide_or_huge = bool(huge_layer_vram or int(carry_w) > 16384)
    if eff_mem_b is None:
        return 2 if wide_or_huge else (4 if int(S) >= 1024 else 2)
    if eff_mem_b <= 0:
        return 1
    if is_uni and huge_layer_vram and int(max_layer_bytes) > (16 << 30):
        # Shared unified pool must also hold GPU G_cur, expert captures, hout_acc, and allocator headroom.
        if eff_mem_b >= (140 << 30):
            return 8
        if eff_mem_b >= (80 << 30):
            return 4
        if eff_mem_b >= (30 << 30):
            return 2
        return 1
    if wide_or_huge:
        if eff_mem_b >= (92 << 30):
            return 8
        if eff_mem_b >= (46 << 30):
            return 4
        if eff_mem_b >= (30 << 30):
            return 2
        return 1
    if eff_mem_b >= (46 << 30):
        return 4 if int(S) >= 1024 else 2
    if eff_mem_b >= (22 << 30):
        return 4 if (int(S) >= 1024 and not is_uni) else 2
    return 1 if int(S) >= 2048 else 2


def choose_offload_expert_chunk(
    *,
    explicit_chunk: int | None = None,
    dev: torch.device,
    huge_layer_vram: bool,
    n_experts: int,
    max_layer_bytes: int = 0,
    sh_num: int = 1,
    vram_total_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    unified_override: bool | None = None,
) -> int | None:
    """Choose a unified-memory-safe expert streaming chunk size for huge-layer MoE sensitivity.

    Returns ``explicit_chunk`` unchanged when provided, and ``None`` (preserving adapter/default 48-expert
    streaming) on discrete GPUs, non-huge models, or roomy (> 140 GiB) unified-memory hosts. On <= 140 GiB
    unified-memory devices (e.g. 128 GiB GB10) with huge layers, accounts for clean + stand-in expert
    residency in the shared pool and caps streamed chunks (e.g. 24 experts on 384-expert 25 GiB layers).
    """
    if explicit_chunk is not None:
        return max(1, int(explicit_chunk))
    if not huge_layer_vram or dev.type != "cuda" or int(n_experts) <= 0:
        return None
    is_uni, _vram_tot, uni_pool_b = _resolve_unified_pool_bytes(
        dev,
        vram_total_bytes=vram_total_bytes,
        avail_host_ram_bytes=avail_host_ram_bytes,
        sh_num=sh_num,
        unified_override=unified_override,
    )
    if not is_uni:
        return None
    if uni_pool_b is not None and int(uni_pool_b) > _UNIFIED_TIGHT_RAM_BYTES:
        return None
    E = int(n_experts)
    if uni_pool_b is None or int(max_layer_bytes) <= 0:
        return min(E, 24)
    usable_uni = max(0, int(uni_pool_b) - 2 * int(max_layer_bytes))
    per_exp_b = max(1, int(max_layer_bytes) // E)
    chunk_budget_b = min(2 << 30, int(usable_uni * 0.03))
    raw = max(1, min(E, 24, int(chunk_budget_b // per_exp_b)))
    if raw >= 8 and raw < E:
        raw = (raw // 8) * 8
    return max(1, raw)


@contextlib.contextmanager
def stage_clean_experts_on_gpu(
    ex_mod,
    dev: torch.device,
    *,
    bwd_bs: int = 2,
    chunk_size: int = 48,
    free_vram_override: int | None = None,
    unified_override: bool | None = None,
):
    """Temporarily stage CPU-offloaded clean routed experts in GPU HBM when ample free VRAM exists.

    Eliminates repeated unpinned PCIe H2D sweeps across micro-batches and Fisher probes (e.g. 20-40x less
    PCIe traffic on 64-96 GB datacenter GPUs). Automatically skips on CPU/MPS, unified memory (GB10, avoids
    duplicating weights in shared RAM), and 16-48 GB GPUs where clean experts + activation headroom do not fit.
    Always restores original CPU tensors in ``finally:``.
    """
    raw = os.environ.get("FITQ_FISHER_STAGE_EXPERTS", "1").strip().lower()
    if (
        raw in ("0", "false", "no", "off")
        or ex_mod is None
        or dev.type != "cuda"
        or not isinstance(getattr(ex_mod, "gate_up_proj", None), torch.Tensor)
        or not isinstance(getattr(ex_mod, "down_proj", None), torch.Tensor)
        or ex_mod.gate_up_proj.device.type != "cpu"
        or ex_mod.down_proj.device.type != "cpu"
    ):
        yield False
        return
    is_uni = unified_override
    if is_uni is None:
        try:
            from fitq.convert.runtime.compat import is_unified_memory_device

            is_uni = bool(is_unified_memory_device(dev))
        except Exception:
            is_uni = False
    if is_uni:
        yield False
        return
    orig_gu = ex_mod.gate_up_proj.data
    orig_dn = ex_mod.down_proj.data
    clean_b = int(orig_gu.numel()) * int(orig_gu.element_size()) + int(orig_dn.numel()) * int(orig_dn.element_size())
    # Dynamic backward scratch is measured ~9.6 GiB at bwd_bs=4 on 384-expert MLA (base G_cur/x_app_all/lmod are
    # already resident in VRAM before mem_get_info); 14 GiB floor leaves >4 GiB cushion + OOM fallback.
    reserve_b = max(14 << 30, int(bwd_bs) * (3584 << 20))
    free_b = free_vram_override
    if free_b is None:
        if not torch.cuda.is_available():
            yield False
            return
        try:
            free_b = int(torch.cuda.mem_get_info(dev)[0])
            if free_b < clean_b + reserve_b:
                torch.cuda.empty_cache()
                free_b = int(torch.cuda.mem_get_info(dev)[0])
        except Exception:
            yield False
            return
    if free_b < clean_b + reserve_b:
        yield False
        return

    gu_gpu = dn_gpu = None
    had_offload_attr = hasattr(ex_mod, "_offload_experts")
    orig_offload = getattr(ex_mod, "_offload_experts", False)
    try:
        gu_gpu = torch.empty(orig_gu.shape, dtype=orig_gu.dtype, device=dev)
        dn_gpu = torch.empty(orig_dn.shape, dtype=orig_dn.dtype, device=dev)
        E = int(orig_gu.shape[0])
        step = max(1, int(chunk_size))
        for e0 in range(0, E, step):
            e1 = min(E, e0 + step)
            gu_gpu[e0:e1].copy_(orig_gu[e0:e1], non_blocking=False)
            dn_gpu[e0:e1].copy_(orig_dn[e0:e1], non_blocking=False)
        ex_mod.gate_up_proj.data = gu_gpu
        ex_mod.down_proj.data = dn_gpu
        if had_offload_attr:
            ex_mod._offload_experts = False
    except torch.cuda.OutOfMemoryError:
        ex_mod.gate_up_proj.data = orig_gu
        ex_mod.down_proj.data = orig_dn
        if had_offload_attr:
            ex_mod._offload_experts = orig_offload
        del gu_gpu, dn_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        yield False
        return
    try:
        yield True
    finally:
        ex_mod.gate_up_proj.data = orig_gu
        ex_mod.down_proj.data = orig_dn
        if had_offload_attr:
            ex_mod._offload_experts = orig_offload
        del gu_gpu, dn_gpu


def choose_fisher_ple_hoist(
    arch,
    sched_layers: list[int],
    *,
    n_rem_rows: int,
    seq_len: int,
    elem_b: int,
    dev: torch.device,
    sh_num: int = 1,
    max_host_ram_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    unified_override: bool | None = None,
    huge_layer_vram: bool = False,
    vram_total_bytes: int | None = None,
) -> tuple[str, int | None]:
    """Choose host-table PLE/Engram preload scope for ``fisher_sens`` (``'none'|'shard'|'chunk'|'off'``).

    Hoisting ``ple_ctx`` from per-layer (called twice per chunk in ``fwd`` and ``bwd``) to once per shard
    (or once per chunk when host RAM is tight) eliminates ``2 * n_chunks`` redundant random NVMe gathers
    from multi-GB host tables while preserving 0-bit exact lookups and bounding RAM on low-RAM & GB10 hosts.
    """
    if not hasattr(arch, "ple_cache") or n_rem_rows <= 0 or not sched_layers:
        return "none", None
    raw_env = os.environ.get("FITQ_FISHER_PLE_HOIST", "auto").strip().lower()
    if raw_env in ("0", "false", "no", "off", "layer"):
        return "off", max_host_ram_bytes

    sched_set = set(int(l) for l in sched_layers)
    ple_layers: list[int] | None = None
    est_bytes_per_row: int | None = None
    el = getattr(arch, "engram_layout", None)
    if el is not None and getattr(el, "layer_ids", None):
        ple_layers = [int(l) for l in el.layer_ids if int(l) in sched_set]
        n_cols = int(getattr(el, "n_cols", 0) or (max(1, int(getattr(el, "max_ngram_size", 3)) - 1) * int(getattr(el, "n_heads", 8))))
        h_dim = int(getattr(el, "head_dim", 128) or 128)
        est_bytes_per_row = len(ple_layers) * int(seq_len) * max(1, n_cols) * max(1, h_dim) * max(1, int(elem_b))
    elif getattr(arch, "ple_layers", None):
        ple_layers = [int(l) for l in arch.ple_layers if int(l) in sched_set]
        tc = getattr(arch, "tc", None)
        n_gram = int(getattr(tc, "ngram_size", 3) or 3)
        hpn = int(getattr(tc, "heads_per_ngram", 8) or 8)
        heads = max(1, (n_gram - 1) * hpn)
        h_dim = int(getattr(tc, "ngram_head_dim", 0) or getattr(tc, "ple_dim", 0) or 128)
        est_bytes_per_row = len(ple_layers) * int(seq_len) * heads * max(1, h_dim) * max(1, int(elem_b))

    if ple_layers is not None and len(ple_layers) == 0:
        return "none", None

    is_uni = unified_override
    if is_uni is None:
        try:
            from fitq.convert.runtime.compat import is_unified_memory_device

            is_uni = bool(is_unified_memory_device(dev))
        except Exception:
            is_uni = False

    cap_b = int(max_host_ram_bytes) if (max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0) else None
    if cap_b is None:
        avail = avail_host_ram_bytes
        if avail is None:
            from fitq.convert.runner import available_host_ram_bytes

            avail = available_host_ram_bytes(fallback=None)
        if avail is not None and int(avail) > 0:
            cap_b = int(avail)

    if cap_b is not None and cap_b > 0:
        per_sh = max(1, cap_b // max(1, int(sh_num)))
        budget_b: int | None = min(4 << 30, per_sh // 10) if is_uni else min(8 << 30, per_sh // 6)
        budget_b = max(64 << 20, budget_b)
    else:
        budget_b = (2 << 30) if is_uni else (4 << 30)

    if raw_env == "shard":
        return "shard", budget_b
    if raw_env == "chunk":
        return "chunk", budget_b
    if is_uni and huge_layer_vram:
        vram_tot = vram_total_bytes
        if vram_tot is None and dev.type == "cuda" and torch.cuda.is_available():
            try:
                vram_tot = int(torch.cuda.get_device_properties(dev).total_memory)
            except Exception:
                vram_tot = None
        uni_ram_b = (
            min(int(vram_tot), int(cap_b))
            if (vram_tot is not None and vram_tot > 0 and cap_b is not None and cap_b > 0)
            else (int(cap_b) if (cap_b is not None and cap_b > 0) else (int(vram_tot) if (vram_tot is not None and vram_tot > 0) else None))
        )
        if uni_ram_b is None or uni_ram_b <= _UNIFIED_TIGHT_RAM_BYTES:
            return "off", max_host_ram_bytes
    if est_bytes_per_row is not None and (est_bytes_per_row * int(n_rem_rows)) <= int(budget_b):
        return "shard", budget_b
    return "chunk", budget_b


def allow_fisher_next_prefetch(
    arch,
    *,
    huge_layer_vram: bool,
    dev: torch.device,
    max_host_ram_bytes: int | None = None,
    free_vram_bytes_override: int | None = None,
    total_vram_bytes_override: int | None = None,
    avail_host_ram_bytes_override: int | None = None,
    unified_override: bool | None = None,
    allow_mock_device: bool = False,
) -> bool:
    """Return True when ``fisher_sens`` may safely prefetch the next layer ahead during forward/backward.

    Non-huge layers always preserve existing next-layer prefetch. Huge-layer models (``> 16 GiB/layer`` BF16)
    enable next-layer block-FP async decode prefetch only when experts are offloaded/shared and hardware
    VRAM/RAM/unified-memory guards in ``fitq.convert.blockfp_prefetch`` pass.
    """
    if not huge_layer_vram:
        return True
    from fitq.convert.blockfp_prefetch import (
        arch_has_blockfp,
        blockfp_prefetch_env_enabled,
        can_async_gpu_prefetch,
        estimate_layer_device_bytes,
    )

    if not blockfp_prefetch_env_enabled() or not arch_has_blockfp(arch):
        return False
    has_offload_or_shared = (
        getattr(arch, "offload_experts", "auto") == "always"
        or getattr(arch, "shared_expert_store", None) is not None
    )
    if not has_offload_or_shared:
        return False
    gpu_b, cpu_b = estimate_layer_device_bytes(arch, 0)
    avail_ram = avail_host_ram_bytes_override
    if avail_ram is None and max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        from fitq.convert.runner import available_host_ram_bytes

        avail_ram = available_host_ram_bytes(
            fallback=None, use_sysconf_fallback=True, max_host_ram_bytes=int(max_host_ram_bytes),
        )
    ok, _reason = can_async_gpu_prefetch(
        dev,
        layer_gpu_bytes=gpu_b,
        layer_cpu_bytes=cpu_b,
        free_vram_bytes_override=free_vram_bytes_override,
        total_vram_bytes_override=total_vram_bytes_override,
        avail_host_ram_bytes_override=avail_ram,
        unified_override=unified_override,
        allow_mock_device=allow_mock_device,
    )
    return bool(ok)


def choose_fisher_shard_block(
    *,
    B_all: int,
    hw_bwd_bs: int,
    huge_layer_vram: bool,
    is_moe: bool,
    sh_num: int,
    offload_experts: str,
    dev: torch.device,
    fwd_bs_fn,
    vram_total_bytes: int | None = None,
) -> int:
    """Whole-block shard unit ``max(hw_bwd_bs, hw_fwd_bs)`` so multi-GPU shards run identical fwd AND bwd batches."""
    eff_offload = "always" if (huge_layer_vram and str(offload_experts) == "auto") else str(offload_experts)
    will_offload = bool(
        (is_moe and int(sh_num) > 1 and eff_offload != "never") or eff_offload == "always" or huge_layer_vram
    )
    hw_fwd_bs = int(fwd_bs_fn(
        chunk_rows=max(int(B_all), int(hw_bwd_bs)),
        bwd_bs=int(hw_bwd_bs),
        huge_layer_vram=huge_layer_vram,
        is_offloaded=will_offload,
        dev=dev,
        vram_total_bytes=vram_total_bytes,
    ))
    return max(int(hw_bwd_bs), hw_fwd_bs)


def align_chunk_and_fwd_bs(
    chunk_rows: int, bwd_bs: int, fwd_bs: int, shard_block: int
) -> tuple[int, int]:
    """Ensure ``fwd_bs`` divides ``shard_block`` and ``chunk_rows`` is a multiple of ``fwd_bs`` (no split fwd batches)."""
    b = max(1, int(bwd_bs))
    sb = max(b, int(shard_block))
    f = max(b, min(int(fwd_bs), sb, max(1, int(chunk_rows))))
    if sb % b == 0:
        while f > b and (sb % f != 0 or f % b != 0):
            f -= b
        f = max(b, f)
    c = max(1, int(chunk_rows))
    if c > f:
        c = max(f, (c // f) * f)
    return c, f


def should_drop_fisher_read_cache(
    arch,
    *,
    max_host_ram_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    dev: torch.device | None = None,
    huge_layer_vram: bool = False,
    vram_total_bytes: int | None = None,
    unified_override: bool | None = None,
) -> bool:
    """Decide whether ``fisher_sens`` should issue ``POSIX_FADV_DONTNEED`` after safetensors reads.

    Evicting whole safetensors shards from the OS page cache is counterproductive whenever:
      - ``--expert-source mmap`` shares routed experts through the OS page cache across GPUs/chunks;
      - host-side memmapped tables (PLE / Engram) reside inside the same checkpoint shards (except on
        tight ``<= 140 GiB`` unified-memory GPUs with ``huge_layer_vram=True``, where keeping multi-100 GiB
        decoder shards cached starves shared CUDA unified memory while mmapped shards remain exempt); or
      - the checkpoint fits comfortably inside available host RAM (``<= 50%``), since multi-chunk
        forward+backward sweeps re-read every layer ``2 * n_chunks`` times across all shards.
    Tight-RAM runs on massive non-mmap checkpoints (``> 50%`` of available RAM) keep eviction enabled.
    """
    raw = os.environ.get("FITQ_FISHER_DROP_READ_CACHE", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if getattr(arch, "expert_source", "copy") == "mmap":
        return False
    if huge_layer_vram and (dev is not None or unified_override is not None):
        is_uni, _vt, uni_pool_b = _resolve_unified_pool_bytes(
            dev,
            vram_total_bytes=vram_total_bytes,
            avail_host_ram_bytes=avail_host_ram_bytes,
            max_host_ram_bytes=max_host_ram_bytes,
            unified_override=unified_override,
            use_sysconf_fallback=True,
        )
        if is_uni and (uni_pool_b is None or int(uni_pool_b) <= _UNIFIED_TIGHT_RAM_BYTES):
            return True
    if getattr(arch, "ple_layers", None) or getattr(arch, "engram_layout", None) is not None:
        return False
    ck = getattr(arch, "ck", None)
    if ck is None or not hasattr(ck, "total_weight_bytes"):
        return True
    ckpt_b = int(ck.total_weight_bytes())
    if ckpt_b <= 0:
        return False
    avail_ram = avail_host_ram_bytes
    if avail_ram is None:
        from fitq.convert.runner import available_host_ram_bytes

        avail_ram = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        avail_ram = int(max_host_ram_bytes) if avail_ram is None else min(int(avail_ram), int(max_host_ram_bytes))
    if avail_ram is not None and int(avail_ram) > 0:
        return ckpt_b > int(avail_ram * 0.50)
    return True


def accum_dense_dot_gpu(
    dense_dot_gpu: dict[tuple[str, str], torch.Tensor],
    sp: str,
    uid_k: str,
    p_i: int,
    n_probes: int,
    bs_cur: int,
    gf: torch.Tensor,
    dy: torch.Tensor,
) -> None:
    """Accumulate per-row FP64 probe dot product on-device (eliminates per-linear D2H sync)."""
    row_sum = (gf * dy).sum(dim=-1, dtype=torch.float64).reshape(bs_cur, -1).sum(dim=1)
    key = (sp, uid_k)
    buf = dense_dot_gpu.get(key)
    if buf is None:
        buf = dense_dot_gpu[key] = torch.zeros((n_probes, bs_cur), dtype=torch.float64, device=row_sum.device)
    buf[p_i].add_(row_sum)


def flush_dense_dot_gpu(
    dense_dot_gpu: dict[tuple[str, str], torch.Tensor],
    a_unit_by_spec: dict[str, dict[str, "np.ndarray"]],
    col0: int,
    col1: int,
) -> None:
    """Copy accumulated per-unit FP64 probe inner products to host in a single batched D2H transfer."""
    if not dense_dot_gpu:
        return
    keys = list(dense_dot_gpu.keys())
    vals = [dense_dot_gpu[k] for k in keys]
    if len(vals) == 1:
        host_arr = vals[0].detach().cpu().numpy()
        sp, uid_k = keys[0]
        a_unit_by_spec[sp][uid_k][:, col0:col1] += host_arr
    else:
        stacked = torch.stack(vals, dim=0).detach().cpu().numpy()
        for idx, (sp, uid_k) in enumerate(keys):
            a_unit_by_spec[sp][uid_k][:, col0:col1] += stacked[idx]
    dense_dot_gpu.clear()


@torch.no_grad()
def populate_deferred_expert_standins(
    spec_w_by_pid: dict[int, dict[str, torch.Tensor]],
    expert_units: dict[str, tuple[object, int, str]],
    params_by_uid: dict[str, list[torch.nn.Parameter]],
    uids: tuple[str | None, ...],
    specs: list[str],
    *,
    seed: int,
    rot_in_max: int | None,
    dev: torch.device,
    out_dev: torch.device | None = None,
) -> None:
    """Build deferred 3D expert stand-ins after backward frees ``x_app_all`` and dense ``H_out`` accumulators."""
    from fitq.budget.probe_math import PROBE_SPECS_20, _expert_weights
    from fitq.budget.sens_clean import _unit_seed

    pair_specs = [PROBE_SPECS_20[sp] for sp in specs]
    target_dev = torch.device(out_dev) if out_dev is not None else None
    for ex_uid in uids:
        if ex_uid is None or ex_uid not in expert_units:
            continue
        ex_pid = expert_units[ex_uid][1]
        if spec_w_by_pid.get(ex_pid):
            continue
        ex_W = params_by_uid[ex_uid][0].data
        ex_seed = _unit_seed(ex_uid, seed)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        kw = dict(seed=ex_seed, rot_out=True, rot_in_max=rot_in_max, expert_batch=32, compute_dev=dev)
        if target_dev is not None:
            kw["out_dev"] = target_dev
        ex_qs = _expert_weights(ex_W, pair_specs, **kw)
        entry = spec_w_by_pid.setdefault(ex_pid, {})
        for sp_k, q_t in zip(specs, ex_qs):
            dst_dev = target_dev if target_dev is not None else q_t.device
            entry[sp_k] = q_t if (q_t.dtype == ex_W.dtype and q_t.device == dst_dev) else q_t.to(device=dst_dev, dtype=ex_W.dtype)
        del ex_qs


def fisher_forward_groups(lengths, batch_rows, dev):
    """Split a skewed forward batch without changing shard membership or backward batches.

    A second launch and gathers are worthwhile candidates only for substantial padding.
    Choose the cut removing the most slots, requiring at least 25% and a 64-token gap.
    """
    from fitq.convert.length_batches import trim_enabled

    groups = []
    enabled = trim_enabled()
    for i in range(0, len(lengths), batch_rows):
        j = min(i + batch_rows, len(lengths))
        width = max(lengths[i:j])
        if enabled and width - min(lengths[i:j]) >= 64:
            rows = sorted(range(i, j), key=lengths.__getitem__)
            saved, cut = max((k * (width - lengths[rows[k - 1]]), k) for k in range(1, len(rows)))
            if 4 * saved >= (j - i) * width:
                for part in (rows[:cut], rows[cut:]):
                    idx = torch.tensor(part, dtype=torch.long)
                    groups.append((idx, idx.to(dev), lengths[part[-1]]))
                continue
        groups.append((slice(i, j), slice(i, j), width))
    return groups


def fisher_forward(x, ids, groups, run):
    """Return chunk-width states in logical order for history, probes, spill and backward replay."""
    if len(groups) == 1:
        return run(x, ids)
    out = None
    for rows, device_rows, width in groups:
        y = run(x[device_rows, :width], ids[rows, :width])
        if out is None:
            out = y.new_zeros((*ids.shape, *y.shape[2:]))
        out[device_rows, :width] = y
    return out
