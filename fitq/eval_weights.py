# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ weight decoding, batched GPU unrotation, and layer weight/A8 hook binding for ``fitq.eval``."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from fitq.convert.a8 import (
    attach_a8_input_hook as _attach_a8_input_hook,
    bind_a8_experts as _bind_a8_experts,
    bind_a8_linear as _bind_a8_linear,
)
from fitq.convert.runner import (
    build_ckpt_local_inv,
    candidate_param_keys,
)
from fitq.eval_text import EvalError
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


def _input_rht(hx: HxFile, tname: str, device) -> RHT | None:
    """Return input RHT ``U`` for a packed/plain8 record with ``rot_in > 1``, else None (A16 route)."""
    e = hx.entry(tname)
    if e["kind"] not in MATRIX_KINDS or int(e.get("rot_in", 1)) <= 1:
        return None
    return RHT.from_signs(hx.signs(e["sign_in"]), int(e["rot_in"]), device=device)


def _weight_in_rotated(hx: HxFile, tname: str) -> torch.Tensor:
    """FORMAT.md §9.2 step 1: ``W_c = V^T W~ = W U^T`` (input-rotated basis, fp32 on ``hx.device``)."""
    e = hx.entry(tname)
    N, K = e["shape"]
    U_id = rht_from_signs(K, 1, None, hx.device)
    neg = unpack_signs(hx._raw(tname, "out_signs"), N, tname) if int(e["rot_out"]) > 1 else None
    if N * K <= ROW_CHUNK_ABOVE:
        Wr = hx.rotated(tname, device=hx.device)
        V = rht_from_signs(N, int(e["rot_out"]), neg, hx.device)
        return unrotate_weight(Wr, U_id, V)
    Wr = hx.rotated(tname)
    out = torch.empty(N, K, dtype=torch.float32, device=hx.device)
    step = max(ROW_CHUNK, int(e["rot_out"]))
    for a in range(0, N, step):
        b = min(N, a + step)
        V = rht_from_signs(b - a, int(e["rot_out"]), neg[a:b] if neg is not None else None, hx.device)
        out[a:b] = unrotate_weight(Wr[a:b].to(hx.device), U_id, V)
    return out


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
    L, kS, V = int(e0["L"]), int(e0["kS"]), int(e0["V"])
    centre, unit = float(e0["centre"]), float(e0["unit"])
    cc = hx._cc(e0["code"], V=V, centre=centre)
    c32 = torch.tensor(centre, dtype=torch.float32, device=device)
    u32 = torch.tensor(unit, dtype=torch.float32, device=device)
    for start in range(0, len(items), chunk):
        sub = items[start : start + chunk]
        M = len(sub)
        raw_all = np.concatenate([hx._raw(tn, "streams").view("<u4") for _, tn in sub])
        s_all = torch.stack([hx._fp16(tn, "s_row") for _, tn in sub], dim=0).to(device).float().unsqueeze(-1)
        if cc.pm.is_split:
            st = split_streams_to_states(raw_all, cc, M * N, K, sub[0][1], device=device)
        else:
            st = streams_to_states(raw_all, L, kS, V, M * N, K, device=device)
        q = untile(cc.qbytes_cpu(st)).reshape(M, N, K)
        Wr = ((q.float() - c32) * u32) * s_all
        del st, q, s_all
        yield sub, Wr
        del Wr


def _decode_packed_batch(
    hx: HxFile,
    items: list[tuple[int, str]],
    *,
    device: torch.device,
    chunk: int = 32,
):
    """Yield ``(e, tname, Wr)`` for packed experts sharing ``(code, N, K, V, centre, unit)`` decoded in GPU batches."""
    for sub, Wr in _decode_packed_batch_tensors(hx, items, device=device, chunk=chunk):
        for idx, (e_idx, tn) in enumerate(sub):
            yield e_idx, tn, Wr[idx]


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
) -> tuple[int, int]:
    """Overwrite quantized weights in decoder ``layer`` from ``hx``.

    Under ``activation="a8"`` (FORMAT.md §9.2), rotated packed/plain8 matrices (``rot_in > 1``)
    are loaded in their input-rotated basis ``W_c`` (with exact BF16 ``hi/lo`` split when running
    in BF16) and paired with per-token rotated INT8 activation quantization.
    When ``sim_tp > 1``, K-sharded (row-parallel) linears and MoE ``down`` projections simulate
    per-rank TP=N activation amax/quantization and BF16 partial-sum reduction.
    Returns ``(tensors_applied, a8_matrices_bound)``.
    """
    params = dict(layer.named_parameters())
    modules = dict(layer.named_modules())
    st_obj = arch.st if hasattr(arch, "st") else None
    inv_local, renames = build_ckpt_local_inv(st_obj)
    tp_spec = getattr(st_obj, "tp_sharding", None)
    eff_sim_tp = max(1, int(sim_tp))
    use_a8 = activation == "a8"
    applied = 0
    a8_bound = 0
    u_dense_cache: dict[tuple[str, int, str], RHT] = {}

    for (li, short_name), tname in sorted(lin_names.items()):
        if li != layer_idx:
            continue
        if hx.entry(tname).get("role") == "table":
            # Host-side n-gram tables (PLE / Engram) are gathered on host via ple_cache, not layer parameters
            if skipped_tables is not None and tname not in skipped_tables:
                skipped_tables.append(tname)
            continue
        candidates = candidate_param_keys(short_name, inv_local, renames)
        target_key = next((c for c in candidates if c in params), None)
        if target_key is None:
            raise EvalError(
                f"Layer {layer_idx}: quantized tensor {tname!r} (short={short_name!r}) "
                f"does not match any parameter on {type(layer).__name__}"
            )
        p = params[target_key]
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
                    f"(K={k_lin}, rot_in={u_in.b}; checkpoint requires --tp-safe {eff_sim_tp})"
                )
            lin_tp = eff_sim_tp
        if u_in is not None and type(mod) is nn.Linear:
            w = _weight_in_rotated(hx, tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            w_hi = w.to(device=p.device, dtype=p.dtype)
            w_lo = (w.to(device=p.device, dtype=torch.float32) - w_hi.float()).to(torch.bfloat16) if p.dtype == torch.bfloat16 else None
            if p.device.type == "cpu":
                # Detach CPU parameters instead of writing in place in case they alias read-only checkpoint mmap pages.
                p.data = w_hi.contiguous()
            else:
                p.data.copy_(w_hi)
            _bind_a8_linear(mod, u_in, w_lo=w_lo, tp_ranks=lin_tp)
            a8_bound += 1
        else:
            w = hx.weight(tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            w_dst = w.to(device=p.device, dtype=p.dtype)
            if p.device.type == "cpu":
                p.data = w_dst.contiguous()
            else:
                p.data.copy_(w_dst)
            if u_in is not None and isinstance(mod, nn.Module):
                _attach_a8_input_hook(mod, u_in, tp_ranks=lin_tp)
                a8_bound += 1
        applied += 1

    ex_map = hx._experts.get(layer_idx)
    if ex_map is not None:
        ex_mod = arch.experts(layer)
        if ex_mod is None:
            raise EvalError(f"Layer {layer_idx}: FITQ file contains routed experts but model layer has none")
        E = len(ex_map)
        p_gu = ex_mod.gate_up_proj
        p_dn = ex_mod.down_proj
        # When experts are CPU-offloaded under --expert-source mmap, p_gu/p_dn alias read-only (PROT_READ)
        # safetensors mmap pages (and may be non-contiguous transposed views). Detach onto fresh writable
        # contiguous CPU buffers before overwriting expert slices in place (preserving zero-copy mmap for
        # the preceding unquantized BF16 pass).
        for p_ex in (p_gu, p_dn):
            if p_ex.device.type == "cpu":
                if E == int(p_ex.shape[0]):
                    p_ex.data = torch.empty(p_ex.shape, dtype=p_ex.dtype, device=p_ex.device)
                else:
                    p_ex.data = p_ex.data.clone().contiguous()
        # When experts are CPU-offloaded (--offload-experts), p_gu/p_dn live on CPU while hidden_states run on arch.dev.
        # Keep A8 input RHTs (shared_u_gu / u_gu_list / u_dn_list) on the execution device, not p_all.device!
        raw_exec_dev = getattr(arch, "dev", None)
        exec_dev = torch.device(raw_exec_dev) if raw_exec_dev is not None else p_gu.device
        gu_lo = torch.zeros_like(p_gu.data) if (use_a8 and p_gu.dtype == torch.bfloat16) else None
        dn_lo = torch.zeros_like(p_dn.data) if (use_a8 and p_dn.dtype == torch.bfloat16) else None
        u_gu_list: list[RHT | None] = [None] * E
        u_dn_list: list[RHT | None] = [None] * E
        u_cache: dict[tuple[str, int, str], RHT] = {}
        u_id_cache: dict[tuple[int, str], RHT] = {}
        gu_keys: set[tuple[str, int, str] | None] = set()
        any_ex_a8 = False

        def _get_u_id(k_dim: int, dev_: torch.device) -> RHT:
            id_key = (k_dim, str(dev_))
            u0 = u_id_cache.get(id_key)
            if u0 is None:
                u0 = rht_from_signs(k_dim, 1, None, dev_)
                u_id_cache[id_key] = u0
            return u0

        def _get_u_in(ent_: dict, dev_: torch.device) -> tuple[tuple[str, int, str], RHT]:
            rot_in_ = int(ent_["rot_in"])
            ckey_ = (str(ent_["sign_in"]), rot_in_, str(dev_))
            u_obj_ = u_cache.get(ckey_)
            if u_obj_ is None:
                u_obj_ = RHT.from_signs(hx.signs(ent_["sign_in"]), rot_in_, device=dev_)
                u_cache[ckey_] = u_obj_
            return ckey_, u_obj_

        def _store_expert(
            e_idx: int,
            kind_: str,
            w_e: torch.Tensor,
            p_all: torch.nn.Parameter,
            lo_all: torch.Tensor | None,
            is_a8_ex: bool,
        ) -> None:
            nonlocal applied
            if tuple(w_e.shape) != tuple(p_all.shape[1:]):
                raise EvalError(
                    f"Layer {layer_idx}: expert {e_idx} {kind_} shape mismatch: "
                    f"FITQ {tuple(w_e.shape)} != model {tuple(p_all.shape[1:])}"
                )
            w_hi_e = w_e.to(device=p_all.device, dtype=p_all.dtype)
            p_all.data[e_idx].copy_(w_hi_e)
            if lo_all is not None and is_a8_ex:
                lo_all[e_idx].copy_(
                    (w_e.to(device=p_all.device, dtype=torch.float32) - w_hi_e.float()).to(torch.bfloat16)
                )
            applied += 1

        for kind, p_all, lo_all, u_list, is_gu in (
            ("gate_up", p_gu, gu_lo, u_gu_list, True),
            ("down", p_dn, dn_lo, u_dn_list, False),
        ):
            packed_groups: dict[tuple, list[tuple[int, str]]] = {}
            other_items: list[tuple[int, str]] = []
            for e in range(E):
                tn = ex_map[e][kind]
                ent = hx.entry(tn)
                N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                if p_all.device.type == "cuda" and ent["kind"] == "packed" and N_e * K_e <= ROW_CHUNK_ABOVE:
                    gkey = (
                        str(ent["code"]), N_e, K_e, int(ent["V"]), float(ent["centre"]), float(ent["unit"]),
                        int(ent.get("rot_in", 1)), int(ent.get("rot_out", 1)),
                    )
                    packed_groups.setdefault(gkey, []).append((e, tn))
                else:
                    other_items.append((e, tn))

            def _finish_expert(e_i: int, ent_i: dict, w_e: torch.Tensor, is_a8_ex: bool, ckey=None, u_obj=None) -> None:
                nonlocal any_ex_a8, a8_bound
                if is_a8_ex:
                    u_list[e_i] = u_obj
                    if is_gu:
                        gu_keys.add(ckey)
                    any_ex_a8 = True
                    a8_bound += 1
                elif is_gu:
                    gu_keys.add(None)
                _store_expert(e_i, kind, w_e, p_all, lo_all, is_a8_ex)

            for gkey, items in packed_groups.items():
                N_g, K_g, rot_in_g, rot_out_g = gkey[1], gkey[2], gkey[6], gkey[7]
                is_a8_g = bool(use_a8 and rot_in_g > 1)
                if (N_g, K_g) != tuple(p_all.shape[1:]):
                    raise EvalError(
                        f"Layer {layer_idx}: expert {items[0][0]} {kind} shape mismatch: "
                        f"FITQ {(N_g, K_g)} != model {tuple(p_all.shape[1:])}"
                    )
                for sub, Wr_b in _decode_packed_batch_tensors(hx, items, device=p_all.device):
                    if rot_out_g > 1:
                        neg_out_b = torch.stack([unpack_signs(hx._raw(tn, "out_signs"), N_g, tn) for _, tn in sub], dim=0)
                        signs_out_b = (1.0 - 2.0 * neg_out_b.to(torch.float32)).to(p_all.device)
                    else:
                        signs_out_b = None
                    if not is_a8_g and rot_in_g > 1:
                        signs_in_b = torch.stack([_get_u_in(hx.entry(tn), p_all.device)[1].signs for _, tn in sub], dim=0)
                    else:
                        signs_in_b = None
                    W_b = _unrotate_weight_batch(
                        Wr_b, rot_in=rot_in_g, signs_in=signs_in_b, rot_out=rot_out_g, signs_out=signs_out_b,
                    )
                    w_hi_b = W_b.to(device=p_all.device, dtype=p_all.dtype)
                    w_lo_b = (
                        (W_b.to(device=p_all.device, dtype=torch.float32) - w_hi_b.float()).to(torch.bfloat16)
                        if (lo_all is not None and is_a8_g) else None
                    )
                    e_idxs = [e for e, _ in sub]
                    contiguous_e = len(e_idxs) > 0 and e_idxs == list(range(e_idxs[0], e_idxs[0] + len(e_idxs)))
                    if contiguous_e:
                        e0_c, e1_c = e_idxs[0], e_idxs[0] + len(e_idxs)
                        p_all.data[e0_c:e1_c].copy_(w_hi_b)
                        if w_lo_b is not None and lo_all is not None:
                            lo_all[e0_c:e1_c].copy_(w_lo_b)
                    else:
                        for b_i, e_i in enumerate(e_idxs):
                            p_all.data[e_i].copy_(w_hi_b[b_i])
                            if w_lo_b is not None and lo_all is not None:
                                lo_all[e_i].copy_(w_lo_b[b_i])
                    for e_i, tn in sub:
                        if is_a8_g:
                            ckey, u_obj = _get_u_in(hx.entry(tn), exec_dev)
                            u_list[e_i] = u_obj
                            if is_gu:
                                gu_keys.add(ckey)
                            any_ex_a8 = True
                            a8_bound += 1
                        elif is_gu:
                            gu_keys.add(None)
                        applied += 1
                    del W_b, w_hi_b, w_lo_b, signs_in_b, signs_out_b

            for e, tn in other_items:
                ent = hx.entry(tn)
                if use_a8 and ent["kind"] in MATRIX_KINDS and int(ent.get("rot_in", 1)) > 1:
                    ckey, u_obj = _get_u_in(ent, exec_dev)
                    _finish_expert(e, ent, _weight_in_rotated(hx, tn), True, ckey, u_obj)
                else:
                    _finish_expert(e, ent, hx.weight(tn), False)

        if use_a8 and any_ex_a8:
            if eff_sim_tp > 1:
                dn_k = int(p_dn.shape[-1])
                for e_chk, u_chk in enumerate(u_dn_list):
                    if u_chk is not None and (dn_k % eff_sim_tp != 0 or (dn_k // eff_sim_tp) % int(u_chk.b) != 0):
                        raise EvalError(
                            f"Layer {layer_idx}: --sim-tp {eff_sim_tp} incompatible with expert {e_chk} down "
                            f"(K={dn_k}, rot_in={u_chk.b}; checkpoint requires --tp-safe {eff_sim_tp})"
                        )
            only_key = next(iter(gu_keys)) if len(gu_keys) == 1 else None
            shared_u_gu = u_cache[only_key] if only_key is not None else None
            _bind_a8_experts(
                ex_mod, u_gu_list, u_dn_list, shared_u_gu,
                gu_lo=gu_lo, dn_lo=dn_lo, dn_tp_ranks=eff_sim_tp,
            )

    return applied, a8_bound
