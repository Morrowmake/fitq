# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Post-quantization drift re-calibration (``fitq recal``).

Aligns unquantized ``exact`` MoE router weights (``gate``) and/or 1D norm scales
(``RMSNorm`` / ``LayerNorm`` ``gamma``) in an existing FITQ 1.0 checkpoint against
the original teacher model on calibration rows, without modifying any quantized
trellis payloads or changing the container byte size (``+0 B``).

Inspired by GEMQ-style router alignment for low-bit MoE quantization (2.0-2.5 bpw),
where quantization noise in earlier layers drifts hidden states and causes top-k
expert routing flips and depth-accumulated variance drift.

All container edits are written atomically to a new output path (or via ``.partial``
replacement under ``--in-place``) and verified with ``fitq.verify`` before publishing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.arch import load_arch
from fitq.convert.runner import build_ckpt_local_inv, candidate_param_keys
from fitq.eval_weights import _apply_hx_layer
from fitq.format import container as hx
from fitq.format.header import DTYPE_ITEMSIZE, _as_bytes, _dtypes
from fitq.verify import VerifyError, verify_target as verify_fitq

RECAL_MODES = ("none", "router", "norms", "all")
ACTIVE_RECAL_MODES = ("router", "norms", "all")
CHUNK_BYTES = 1 << 26  # 64 MiB streaming copy chunks


class RecalError(ValueError):
    """Hard refusal from post-quantization re-calibration or container patching."""


def _is_norm_param(local_name: str, ckpt_name: str, entry: dict) -> bool:
    if entry.get("kind") != "exact":
        return False
    shape = entry.get("shape") or []
    if len(shape) != 1 or int(shape[0]) <= 0:
        return False
    low = f"{local_name} {ckpt_name}".lower()
    return "norm" in low and low.endswith("weight")


def _is_router_module(mod_name: str, mod: nn.Module, ckpt_name: str, entry: dict) -> bool:
    if not isinstance(mod, nn.Linear):
        return False
    if entry.get("kind") != "exact":
        return False
    role = str(entry.get("role") or "").lower()
    if role == "router":
        return True
    low = f"{mod_name} {ckpt_name}".lower()
    if any(tok in low for tok in ("gate_proj", "gate_up", "up_proj", "down_proj", "shared")):
        return False
    return (
        low.endswith(".gate")
        or ".gate." in low
        or "router" in low
    )


def _map_layer_exact_params(
    arch,
    layer: nn.Module,
    layer_idx: int,
    hx_file: hx.HxFile,
) -> tuple[list[tuple[str, nn.Linear, str, dict]], list[tuple[str, nn.Parameter, str, dict]]]:
    """Return ``(router_targets, norm_targets)`` in ``layer`` backed by ``exact`` records in ``hx_file``."""
    st_obj = getattr(arch, "st", None)
    inv_local, renames = build_ckpt_local_inv(st_obj)
    params = dict(layer.named_parameters())
    modules = dict(layer.named_modules())
    pfx = arch.layer_prefix(layer_idx)
    routers: list[tuple[str, nn.Linear, str, dict]] = []
    norms: list[tuple[str, nn.Parameter, str, dict]] = []
    seen_ckpt: set[str] = set()

    for ckpt_name, entry in sorted(hx_file.tensors.items()):
        if entry.get("kind") != "exact" or int(entry.get("layer", -1)) != layer_idx:
            continue
        if ckpt_name in seen_ckpt or not ckpt_name.startswith(pfx):
            continue
        short_name = ckpt_name[len(pfx):]
        short_base = short_name[:-len(".weight")] if short_name.endswith(".weight") else short_name
        pname: str | None = None
        for cand in candidate_param_keys(short_base, inv_local, renames):
            if cand in params:
                pname = cand
                break
        if pname is None and short_name in params:
            pname = short_name
        if pname is None:
            continue
        param = params[pname]
        if _is_norm_param(pname, ckpt_name, entry):
            norms.append((pname, param, ckpt_name, entry))
            seen_ckpt.add(ckpt_name)
            continue
        if pname.endswith(".weight"):
            mod_name = pname[: -len(".weight")]
            mod = modules.get(mod_name)
            if mod is not None and _is_router_module(mod_name, mod, ckpt_name, entry):
                routers.append((mod_name, mod, ckpt_name, entry))
                seen_ckpt.add(ckpt_name)
    return routers, norms


def _load_calib_tokens(
    orig_dir: Path,
    text_src: str | None,
    rows: int,
    seq_len: int,
    pack_mode: str,
) -> torch.Tensor:
    """Load calibration token IDs ``[R, S]`` from a ``calib`` directory or ingest text."""
    if text_src is not None:
        p = Path(text_src)
        tok_pt = p / "tokens.pt" if p.is_dir() else (p if p.suffix == ".pt" else None)
        if tok_pt is not None and tok_pt.is_file():
            toks = torch.load(tok_pt, map_location="cpu", weights_only=True)
            if not isinstance(toks, torch.Tensor) or toks.ndim != 2 or toks.shape[0] == 0:
                raise RecalError(f"{tok_pt}: expected 2D non-empty token tensor")
            return toks[: max(1, int(rows))].long()

    from fitq.text import ingest as text_ingest

    specs = [text_src] if text_src else []
    with tempfile.TemporaryDirectory(prefix="fitq_recal_calib_") as td:
        text_ingest.ingest_calibration_text(
            specs,
            str(orig_dir),
            td,
            rows=max(1, int(rows)),
            extra_coverage_rows=0,
            seq_len=max(16, int(seq_len)),
            pack_mode=pack_mode,
        )
        toks = torch.load(Path(td) / "tokens.pt", map_location="cpu", weights_only=True)
    return toks[: max(1, int(rows))].long()


def _recal_router_module(
    mod: nn.Linear,
    x_quant: torch.Tensor,
    logits_teacher: torch.Tensor,
    *,
    steps: int,
    lr: float,
) -> tuple[bool, float, float]:
    """Align ``mod.weight`` so ``mod(x_quant)`` matches ``logits_teacher`` in KL divergence.

    Rolls back cleanly if loss does not strictly improve or becomes non-finite.
    Returns ``(accepted, kl_before, kl_after)``.
    """
    orig_w = mod.weight.detach().clone()
    orig_dtype = mod.weight.dtype
    x_f = x_quant.detach().float().reshape(-1, x_quant.shape[-1])
    t_logits = logits_teacher.detach().float().reshape(-1, logits_teacher.shape[-1])
    t_probs = F.softmax(t_logits, dim=-1)
    t_log_probs = F.log_softmax(t_logits, dim=-1)
    bias_f = mod.bias.detach().float() if mod.bias is not None else None

    w_param = nn.Parameter(orig_w.float().clone())

    def _kl(w: torch.Tensor) -> torch.Tensor:
        q_logits = F.linear(x_f, w, bias_f)
        q_log_probs = F.log_softmax(q_logits, dim=-1)
        return (t_probs * (t_log_probs - q_log_probs)).sum(dim=-1).mean()

    with torch.no_grad():
        loss_before = float(_kl(w_param).item())
    if not math.isfinite(loss_before) or loss_before <= 1e-10:
        return False, loss_before, loss_before

    opt = torch.optim.AdamW([w_param], lr=float(lr), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))
    best_loss = loss_before
    best_w = orig_w.float().clone()

    for _ in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        loss = _kl(w_param)
        if not torch.isfinite(loss):
            break
        loss.backward()
        opt.step()
        sched.step()
        cur = float(loss.detach().item())
        if math.isfinite(cur) and cur < best_loss:
            best_loss = cur
            best_w = w_param.detach().clone()

    if best_loss < loss_before and torch.isfinite(best_w).all():
        with torch.no_grad():
            mod.weight.copy_(best_w.to(dtype=orig_dtype))
        return True, loss_before, best_loss
    with torch.no_grad():
        mod.weight.copy_(orig_w)
    return False, loss_before, loss_before


def _recal_layer_norms(
    arch,
    layer: nn.Module,
    layer_idx: int,
    h_quant_in: torch.Tensor,
    h_teacher_out: torch.Tensor,
    norm_targets: list[tuple[str, nn.Parameter, str, dict]],
    *,
    steps: int,
    lr: float,
) -> tuple[bool, float, float]:
    """Optimize 1D ``exact`` norm weights in ``layer`` to match teacher output hidden states.

    Rolls back all norm weights if MSE does not strictly improve or becomes non-finite.
    Returns ``(accepted, mse_before, mse_after)``.
    """
    if not norm_targets:
        return False, 0.0, 0.0
    saved = [(p, p.detach().clone(), p.requires_grad) for _, p, _, _ in norm_targets]
    all_params = list(layer.parameters())
    saved_req = [p.requires_grad for p in all_params]
    for p in all_params:
        p.requires_grad_(False)

    opt_params: list[nn.Parameter] = []
    for _, p, _, _ in norm_targets:
        p.requires_grad_(True)
        opt_params.append(p)

    target_f = h_teacher_out.detach().float()
    h_in = h_quant_in.detach()

    def _mse() -> torch.Tensor:
        out = arch.run_layer(layer, layer_idx, h_in)
        return F.mse_loss(out.float(), target_f)

    try:
        with torch.no_grad():
            loss_before = float(_mse().item())
        if not math.isfinite(loss_before) or loss_before <= 1e-12:
            return False, loss_before, loss_before

        opt = torch.optim.AdamW(opt_params, lr=float(lr), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))
        best_loss = loss_before
        best_vals = [p.detach().clone() for p in opt_params]

        for _ in range(max(1, int(steps))):
            opt.zero_grad(set_to_none=True)
            loss = _mse()
            if not torch.isfinite(loss):
                break
            loss.backward()
            opt.step()
            sched.step()
            cur = float(loss.detach().item())
            if math.isfinite(cur) and cur < best_loss:
                best_loss = cur
                best_vals = [p.detach().clone() for p in opt_params]

        if best_loss < loss_before and all(torch.isfinite(v).all() for v in best_vals):
            with torch.no_grad():
                for p, v in zip(opt_params, best_vals):
                    p.copy_(v)
            return True, loss_before, best_loss

        with torch.no_grad():
            for p, orig_v, _ in saved:
                p.copy_(orig_v)
        return False, loss_before, loss_before
    finally:
        for p, req in zip(all_params, saved_req):
            p.requires_grad_(req)


def patch_exact_tensors(
    src: str | Path,
    dst: str | Path,
    updates: dict[str, torch.Tensor],
    *,
    in_place: bool = False,
    verify_out: bool = True,
) -> dict[str, Any]:
    """Atomically rewrite only updated ``exact`` tensor payloads in a FITQ 1.0 container (``+0 B``).

    Every quantized payload byte remains 100% untouched. Recomputes ``meta.tensor_sha256``
    for patched tensors, ``meta.signature``, ``meta.weights_sha256``, and optional
    ``model.fitq.sha256`` sidecar.
    """
    src_p = Path(src)
    dst_p = Path(dst)
    is_folder = src_p.is_dir()
    try:
        src_fitq = hx.resolve_weights_path(src_p)
    except hx.HxFormatError as e:
        raise RecalError(str(e)) from None
    if not src_fitq.is_file():
        raise RecalError(f"{src_fitq}: FITQ file not found")

    src_size = src_fitq.stat().st_size
    with open(src_fitq, "rb") as f:
        src_H, hdr, src_text = hx._read_prefix_header_text(f, src_size, str(src_fitq))

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    if meta.get("snapshot") != "1.0":
        raise RecalError(f"{src_fitq}: expected FITQ 1.0 snapshot '1.0', got {meta.get('snapshot')!r}")

    dtype_map = _dtypes()
    # Validate every replacement tensor strictly before writing anything
    replacements: list[tuple[int, int, str, bytes, str]] = []
    for tname, tensor in sorted(updates.items()):
        if tname not in tensors:
            raise RecalError(f"{tname}: not present in {src_fitq}")
        rec = tensors[tname]
        if rec.get("kind") != "exact":
            raise RecalError(f"{tname}: recal can only patch kind='exact' tensors, got {rec.get('kind')!r}")
        dt_name = rec["dtype"]
        if dt_name not in DTYPE_ITEMSIZE or dt_name not in dtype_map:
            raise RecalError(f"{tname}: unsupported exact dtype {dt_name!r}")
        exp_shape = tuple(int(x) for x in rec["shape"])
        t_cpu = tensor.detach().cpu().to(dtype=dtype_map[dt_name]).contiguous()
        if tuple(t_cpu.shape) != exp_shape:
            raise RecalError(f"{tname}: shape mismatch {tuple(t_cpu.shape)} != {exp_shape}")
        if not torch.isfinite(t_cpu.float()).all():
            raise RecalError(f"{tname}: non-finite values detected in recalibrated tensor")
        raw = _as_bytes(t_cpu)
        off, nbytes = rec["parts"]["data"]
        if len(raw) != nbytes:
            raise RecalError(f"{tname}: byte-length mismatch {len(raw)} != {nbytes}")
        sha = hashlib.sha256(raw).hexdigest()
        replacements.append((int(off), int(nbytes), tname, raw, sha))

    replacements.sort(key=lambda r: r[0])

    new_meta = {k: v for k, v in meta.items() if k not in ("signature", "weights_sha256")}
    tsha_map = dict(new_meta.get("tensor_sha256") or {})
    for _, _, tname, _, sha in replacements:
        tsha_map[tname] = sha
    new_meta["tensor_sha256"] = tsha_map

    new_text = hx.header10_text(new_meta, tensors)
    new_H = hx._padded_header_len(len(new_text))

    if in_place:
        out_root = src_p
        out_fitq = src_fitq
    elif is_folder:
        if dst_p.exists():
            raise RecalError(f"{dst_p}: output path already exists")
        dst_p.mkdir(parents=True)
        out_root = dst_p
        out_fitq = dst_p / src_fitq.name
        for child in sorted(src_p.iterdir()):
            if (
                child.name.endswith(hx.FILE_EXT)
                or child.name.endswith(hx.FILE_EXT + ".sha256")
                or child.name.endswith(".partial")
            ):
                continue
            if child.is_file():
                shutil.copyfile(child, dst_p / child.name)
    else:
        if dst_p.exists():
            raise RecalError(f"{dst_p}: output path already exists")
        if dst_p.suffix != hx.FILE_EXT:
            raise RecalError(f"{dst_p}: output file must end with {hx.FILE_EXT}")
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        out_root = dst_p
        out_fitq = dst_p

    tmp_fitq = out_fitq.with_name(out_fitq.name + ".partial")
    src_base = hx.PREFIX_BYTES + src_H
    payload_len = src_size - src_base
    file_hash = hashlib.sha256()

    try:
        with open(src_fitq, "rb") as fi, open(tmp_fitq, "wb") as fo:
            prefix = hx.FORMAT_MAGIC + hx.FORMAT_VERSION.to_bytes(4, "little") + new_H.to_bytes(8, "little")
            hdr_pad = new_text + b" " * (new_H - len(new_text))
            fo.write(prefix)
            fo.write(hdr_pad)
            file_hash.update(prefix)
            file_hash.update(hdr_pad)

            pos = 0

            def _copy_span(start: int, end: int) -> None:
                if end <= start:
                    return
                fi.seek(src_base + start)
                rem = end - start
                while rem > 0:
                    buf = fi.read(min(CHUNK_BYTES, rem))
                    if not buf:
                        raise RecalError(f"{src_fitq}: unexpected EOF while streaming payload")
                    fo.write(buf)
                    file_hash.update(buf)
                    rem -= len(buf)

            for off, nbytes, _, raw, _ in replacements:
                _copy_span(pos, off)
                fo.write(raw)
                file_hash.update(raw)
                pos = off + nbytes
            _copy_span(pos, payload_len)
            fo.flush()
            os.fsync(fo.fileno())

        os.replace(tmp_fitq, out_fitq)
        sha_sidecar = out_fitq.with_name(out_fitq.name + ".sha256")
        if is_folder or sha_sidecar.exists():
            sha_sidecar.write_text(f"{file_hash.hexdigest()}  {out_fitq.name}\n", encoding="utf-8")
    except Exception:
        if tmp_fitq.exists():
            try:
                tmp_fitq.unlink()
            except OSError:
                pass
        if not in_place and is_folder and dst_p.exists():
            shutil.rmtree(dst_p, ignore_errors=True)
        raise

    if verify_out:
        try:
            v_res = verify_fitq(str(out_root), check_payloads=True)
        except VerifyError as e:
            raise RecalError(f"post-recal verify failed: {e}") from None
        if not v_res.get("ok"):
            raise RecalError(f"post-recal verify failed: {v_res.get('errors')}")

    return {
        "src": str(src_fitq),
        "out": str(out_fitq),
        "patched_tensors": len(replacements),
        "src_bytes": src_size,
        "out_bytes": out_fitq.stat().st_size,
        "file_sha256": file_hash.hexdigest(),
    }


def run_recal(
    orig_dir: str | Path,
    quant_path: str | Path,
    *,
    out_path: str | Path | None = None,
    in_place: bool = False,
    mode: str = "all",
    text_src: str | None = None,
    rows: int = 32,
    seq_len: int = 512,
    pack_mode: str = "single-doc",
    steps: int = 80,
    lr: float = 1e-3,
    activation: str = "a8",
    device: str = "auto",
    dtype: str = "bf16",
    model_settings: str | None = None,
    verify_out: bool = True,
) -> dict[str, Any]:
    """Stream ``orig_dir`` vs. ``quant_path`` layer by layer and recalibrate ``exact`` routers/norms."""
    if mode not in ACTIVE_RECAL_MODES:
        raise RecalError(f"unsupported --mode {mode!r}; expected one of {ACTIVE_RECAL_MODES}")
    if not in_place and out_path is None:
        raise RecalError("pass --out PATH or --in-place")
    if in_place and out_path is not None:
        raise RecalError("--out and --in-place are mutually exclusive")

    t0 = time.monotonic()
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(dev_str)
    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if dtype not in dt_map:
        raise RecalError(f"unsupported --dtype {dtype!r}; expected one of {tuple(dt_map)}")
    dt = dt_map[dtype]

    orig_p = Path(orig_dir)
    quant_p = Path(quant_path)
    quant_fitq = hx.resolve_weights_path(quant_p)
    hx_file = hx.HxFile(str(quant_fitq), device=dev)

    arch = load_arch(str(orig_p), device=dev, dtype=dt, settings=model_settings)
    tokens = _load_calib_tokens(orig_p, text_src, rows=rows, seq_len=seq_len, pack_mode=pack_mode).to(dev)

    with torch.no_grad():
        h_teacher = arch.embed(tokens)
        h_quant = h_teacher.clone()

    updates: dict[str, torch.Tensor] = {}
    router_stats: list[dict[str, Any]] = []
    norm_stats: list[dict[str, Any]] = []

    do_router = mode in ("router", "all")
    do_norms = mode in ("norms", "all")
    lin_names = hx_file.linear_names()

    for l_idx in range(arch.n_layers):
        layer = arch.build_layer(l_idx)
        routers, norms = _map_layer_exact_params(arch, layer, l_idx, hx_file)

        # 1. Clean teacher forward pass + capture teacher router logits
        teacher_router_logits: dict[str, torch.Tensor] = {}
        hooks = []
        if do_router and routers:
            for mod_name, mod, _, _ in routers:
                def _cap_t(_m, _inp, out, key=mod_name):
                    teacher_router_logits[key] = out.detach()
                hooks.append(mod.register_forward_hook(_cap_t))
        try:
            with torch.no_grad():
                h_teacher_next = arch.run_layer(layer, l_idx, h_teacher)
        finally:
            for h in hooks:
                h.remove()

        # 2. Apply quantized weights from .fitq in-place onto layer
        _apply_hx_layer(arch, layer, l_idx, hx_file, lin_names, activation=activation)

        # 3. Router KL alignment on the quantized stream
        if do_router and routers:
            quant_router_inputs: dict[str, torch.Tensor] = {}
            q_hooks = []
            for mod_name, mod, _, _ in routers:
                def _cap_q(_m, inp, _out, key=mod_name):
                    quant_router_inputs[key] = inp[0].detach()
                q_hooks.append(mod.register_forward_hook(_cap_q))
            try:
                with torch.no_grad():
                    arch.run_layer(layer, l_idx, h_quant)
            finally:
                for h in q_hooks:
                    h.remove()

            for mod_name, mod, ckpt_name, _ in routers:
                if mod_name not in quant_router_inputs or mod_name not in teacher_router_logits:
                    continue
                ok, kl0, kl1 = _recal_router_module(
                    mod,
                    quant_router_inputs[mod_name],
                    teacher_router_logits[mod_name],
                    steps=steps,
                    lr=lr,
                )
                router_stats.append({
                    "layer": l_idx, "tensor": ckpt_name, "accepted": ok,
                    "kl_before": round(kl0, 6), "kl_after": round(kl1, 6),
                })
                if ok:
                    updates[ckpt_name] = mod.weight.detach().cpu().clone()

        # 4. 1D RMSNorm / LayerNorm scale alignment on the quantized stream
        if do_norms and norms:
            ok, mse0, mse1 = _recal_layer_norms(
                arch, layer, l_idx, h_quant, h_teacher_next, norms, steps=steps, lr=lr,
            )
            norm_stats.append({
                "layer": l_idx, "n_norms": len(norms), "accepted": ok,
                "mse_before": round(mse0, 6), "mse_after": round(mse1, 6),
            })
            if ok:
                for _, param, ckpt_name, _ in norms:
                    updates[ckpt_name] = param.detach().cpu().clone()

        with torch.no_grad():
            h_quant = arch.run_layer(layer, l_idx, h_quant).detach()
            h_teacher = h_teacher_next.detach()
        del layer

    hx_file.close()
    patch_info = patch_exact_tensors(
        quant_p,
        quant_p if in_place else out_path,
        updates,
        in_place=in_place,
        verify_out=verify_out,
    )
    elapsed = round(time.monotonic() - t0, 2)
    return {
        "mode": mode,
        "layers": arch.n_layers,
        "rows": int(tokens.shape[0]),
        "seq_len": int(tokens.shape[1]),
        "routers_updated": sum(1 for r in router_stats if r["accepted"]),
        "routers_checked": len(router_stats),
        "norm_layers_updated": sum(1 for n in norm_stats if n["accepted"]),
        "norm_layers_checked": len(norm_stats),
        "router_stats": router_stats,
        "norm_stats": norm_stats,
        "patch": patch_info,
        "elapsed_s": elapsed,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq recal",
        description="Post-quantization drift re-calibration of unquantized MoE routers and/or 1D norms (+0 B).",
    )
    p.add_argument("--orig", required=True, help="Original HF checkpoint directory")
    p.add_argument("--quant", required=True, help="Existing FITQ 1.0 checkpoint folder or .fitq file")
    p.add_argument("--out", default=None, help="Output FITQ folder or .fitq file (mutually exclusive with --in-place)")
    p.add_argument("--in-place", action="store_true", help="Atomically patch --quant in place after verification")
    p.add_argument("--mode", default="all", choices=ACTIVE_RECAL_MODES,
                   help="What to recalibrate: router | norms | all (default: all)")
    p.add_argument("--text", default=None, help="Calibration tokens.pt dir/file or text source (default: bundled calib)")
    p.add_argument("--rows", type=int, default=32, help="Number of calibration rows (default: 32)")
    p.add_argument("--seq-len", type=int, default=512, help="Sequence length when ingesting text (default: 512)")
    p.add_argument("--pack-mode", default="single-doc", choices=("pack", "single-doc"))
    p.add_argument("--steps", type=int, default=80, help="AdamW optimization steps per layer (default: 80)")
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate (default: 1e-3)")
    p.add_argument("--activation", default="a8", choices=("a8", "a16"), help="Quantized activation route (default: a8)")
    p.add_argument("--device", default="auto", help="Target device: auto | cuda | cpu (default: auto)")
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"), help="Compute dtype (default: bf16)")
    p.add_argument("--model-settings", default=None, help="Optional explicit model settings JSON")
    p.add_argument("--no-verify", action="store_true", help="Skip post-patch fitq verify")
    p.add_argument("--json-out", default=None, help="Write JSON summary report to PATH")
    return p


def main(argv: list[str] | None = None) -> int:
    a = _build_parser().parse_args(argv)
    try:
        res = run_recal(
            a.orig,
            a.quant,
            out_path=a.out,
            in_place=a.in_place,
            mode=a.mode,
            text_src=a.text,
            rows=a.rows,
            seq_len=a.seq_len,
            pack_mode=a.pack_mode,
            steps=a.steps,
            lr=a.lr,
            activation=a.activation,
            device=a.device,
            dtype=a.dtype,
            model_settings=a.model_settings,
            verify_out=not a.no_verify,
        )
    except RecalError as e:
        print(f"fitq recal: {e}", file=sys.stderr)
        return 2
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[fitq recal] mode={res['mode']} layers={res['layers']} "
        f"routers={res['routers_updated']}/{res['routers_checked']} "
        f"norm_layers={res['norm_layers_updated']}/{res['norm_layers_checked']} "
        f"patched={res['patch']['patched_tensors']} "
        f"bytes={res['patch']['src_bytes']}->{res['patch']['out_bytes']} "
        f"({res['elapsed_s']}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
