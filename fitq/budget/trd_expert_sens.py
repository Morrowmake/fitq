"""Codec-matched LDLQ ``tr(D) * output_energy`` per-use MoE expert sensitivity scorer.

Computes an intrinsic, domain-weight-free, frequency-free per-expert importance score inside each
MoE layer using a single clean forward pass (zero backward passes, zero Hutchinson probe noise):

1. For each routed expert ``e`` in layer ``l`` (using valid non-pad tokens only):
   - Accumulate exact FP64 input Grams ``H_in[e] = sum x x^T`` and ``H_dn[e] = sum a a^T``,
     routed token count ``n_e``, projection energies ``E_gu[e] = sum ||W_gu x||^2`` and
     ``E_y[e] = sum ||W_dn a||^2``, and routed output energy ``E_out[e] = sum ||g_e * y_e||^2``.
2. Rotate each mean Gram ``H_mean = H / n_e`` in the production ``rot_in=128`` Hadamard basis,
   apply production damping ``damp * mean(diag(H_rot))``, and compute exact left-to-right LDLQ
   pivot sums via reverse Cholesky (algebraic identity ``sum_j 1/U_inv[j,j]^2 == sum_j L_rev[j,j]^2``):
   ``tr(D_e) = sum(diag(chol(flip(H_rot)))^2)``.
3. Predicted LDLQ error per use in the layer's routed output (relative error * routed output energy):
   - ``gate_up``: ``(((||W_gu[e]||_F^2 / D) * tr(D_in[e])) / (E_gu[e] / n_e)) * (E_out[e] / n_e)``
   - ``down``:    ``(((||W_dn[e]||_F^2 / I) * tr(D_dn[e])) / (E_y[e]  / n_e)) * (E_out[e] / n_e)``
4. Shrink toward the layer's active-expert **median** with prior ``k0`` uses (default ``300``) so
   rarely seen experts are never promoted or starved on small-sample noise:
   ``s_eb[e] = (n_e * s[e] + k0 * median(s_active)) / (n_e + k0)``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from fitq.format.hadamard import hadamard_matrix

DEFAULT_TRD_PRIOR_USES: float = 300.0
DEFAULT_TRD_DAMP: float = 0.01
DEFAULT_TRD_ROT_BLOCK: int = 128


def _block_hadamard_rotate_gram(H: torch.Tensor, block: int = DEFAULT_TRD_ROT_BLOCK) -> torch.Tensor:
    """Apply orthonormal block-diagonal Hadamard rotation ``Q H Q^T`` to ``[..., N, N]``."""
    n = int(H.shape[-1])
    b = int(block)
    if b <= 1 or n < b or (n % b) != 0:
        return H
    q = hadamard_matrix(b, device=H.device, dtype=H.dtype)  # orthonormal [b, b]
    nb = n // b
    lead = H.shape[:-2]
    # Reshape [..., nb, b, nb, b] -> rotate both block axes by q
    x = H.reshape(*lead, nb, b, nb, b)
    x = torch.einsum("ij,...ajbk->...aibk", q, x)
    x = torch.einsum("kl,...aibl->...aibk", q, x)
    return x.reshape(*lead, n, n)


def tr_d_from_hessian(
    H: torch.Tensor,
    *,
    damp: float = DEFAULT_TRD_DAMP,
    rot_block: int = DEFAULT_TRD_ROT_BLOCK,
    rotate: bool = True,
) -> torch.Tensor:
    """Compute exact left-to-right LDLQ pivot trace ``tr(D)`` for SPD matrix batch ``H [..., N, N]``.

    Uses the exact algebraic identity: if ``P H P = L_rev L_rev^T`` (reverse-order Cholesky),
    then ``H = U_rev U_rev^T`` with ``U_rev = P L_rev P`` upper triangular, so ``U_inv = U_rev^{-1}``
    has ``1 / U_inv[j, j]^2 == U_rev[j, j]^2 == L_rev[n-1-j, n-1-j]^2``.
    """
    H64 = H.to(dtype=torch.float64)
    if rotate and int(rot_block) > 1:
        H64 = _block_hadamard_rotate_gram(H64, block=int(rot_block))
    # Symmetrize cleanly
    H64 = 0.5 * (H64 + H64.transpose(-1, -2))
    n = int(H64.shape[-1])
    diag_mean = H64.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-12)
    eye = torch.eye(n, device=H64.device, dtype=torch.float64)
    eps_mult = float(max(0.0, damp))
    H_rev = H64.flip(-1, -2)
    # Escalate damping cleanly if a nearly-empty expert is numerically singular
    for mult in (eps_mult, max(eps_mult * 10.0, 1e-3), max(eps_mult * 100.0, 1e-2), 1.0):
        mat = H_rev + (mult * diag_mean)[..., None, None] * eye
        L_rev, info = torch.linalg.cholesky_ex(mat)
        if bool((info == 0).all().item()):
            return L_rev.diagonal(dim1=-2, dim2=-1).square().sum(dim=-1)
    # Per-item fallback if mixed conditioning in batch
    flat = H_rev.reshape(-1, n, n)
    dm_flat = diag_mean.reshape(-1)
    out = torch.empty(flat.shape[0], device=H64.device, dtype=torch.float64)
    for i in range(flat.shape[0]):
        ok = False
        for mult in (eps_mult, max(eps_mult * 10.0, 1e-3), max(eps_mult * 100.0, 1e-2), 0.1, 1.0):
            mat = flat[i] + (mult * dm_flat[i]) * eye
            L_i, info_i = torch.linalg.cholesky_ex(mat)
            if int(info_i.item()) == 0:
                out[i] = L_i.diagonal().square().sum()
                ok = True
                break
        if not ok:
            out[i] = flat[i].diagonal().clamp_min(0.0).sum()
    return out.reshape(H64.shape[:-2])


def score_layer_trd_per_use(
    *,
    n_uses: np.ndarray,
    tr_d_mean: np.ndarray,
    w_frob_sq: np.ndarray,
    d_in: int,
    proj_energy_sum: np.ndarray,
    routed_out_energy_sum: np.ndarray,
    prior_uses: float = DEFAULT_TRD_PRIOR_USES,
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shrunk per-use ``tr(D) * output_energy`` scores and mean-1 normalized weights.

    Returns ``(weights_norm_mean1, raw_unshrunk_scores)``.
    """
    n_arr = np.maximum(0.0, np.asarray(n_uses, dtype=np.float64))
    trd = np.maximum(0.0, np.asarray(tr_d_mean, dtype=np.float64))
    wf2 = np.maximum(0.0, np.asarray(w_frob_sq, dtype=np.float64))
    pe = np.maximum(0.0, np.asarray(proj_energy_sum, dtype=np.float64))
    oe = np.maximum(0.0, np.asarray(routed_out_energy_sum, dtype=np.float64))
    n_e = int(n_arr.size)
    if n_e == 0:
        return np.ones(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    act = (n_arr > 0.0) & (pe > 1e-18)
    raw = np.zeros(n_e, dtype=np.float64)
    if bool(np.any(act)):
        # Predicted per-use projection MSE (modulo shared codebook eps(c)): (||W||_F^2 / d_in) * tr(D_mean)
        pred_mse_per_use = (wf2[act] / float(max(1, int(d_in)))) * trd[act]
        proj_per_use = pe[act] / n_arr[act]
        out_per_use = oe[act] / n_arr[act]
        raw[act] = (pred_mse_per_use / np.maximum(proj_per_use, 1e-18)) * out_per_use
        med = float(np.median(raw[act]))
    else:
        return np.ones(n_e, dtype=np.float64), raw

    k0 = max(0.0, float(prior_uses))
    shrunk = (n_arr * raw + k0 * med) / np.maximum(n_arr + k0, 1e-12)
    shrunk = np.where(act, shrunk, med)
    w = np.power(np.maximum(shrunk, 0.0), float(beta))
    mu = float(w.mean())
    if not math.isfinite(mu) or mu <= 1e-18:
        return np.ones(n_e, dtype=np.float64), raw
    return w / mu, raw


def _apply_expert_gate(ex, gu: torch.Tensor) -> torch.Tensor:
    gated = bool(getattr(ex, "_experts_gated", True))
    if not gated:
        return ex.act_fn(gu) if hasattr(ex, "act_fn") else F.silu(gu)
    if hasattr(ex, "_apply_gate"):
        return ex._apply_gate(gu)
    half = gu.shape[-1] // 2
    act_fn = getattr(ex, "act_fn", F.silu)
    return act_fn(gu[..., :half]) * gu[..., half:]


def compute_trd_expert_sensitivity(
    model_dir: Path | str,
    text_dir: Path | str,
    *,
    device: str = "cuda:0",
    max_rows: int = 256,
    max_tokens: int = 2048,
    prior_uses: float = DEFAULT_TRD_PRIOR_USES,
    damp: float = DEFAULT_TRD_DAMP,
    rot_block: int = DEFAULT_TRD_ROT_BLOCK,
    beta: float = 1.0,
    batch_size: int = 4,
    model_settings: str | None = None,
    offload_experts: str = "auto",
) -> dict[str, Any]:
    """Run a single clean forward pass layer-by-layer and compute exact per-expert ``tr(D) * E_out`` scores."""
    from fitq.budget.sens_clean import _load_calib_tokens_stratified_plan
    from fitq.budget.sens_fast import release_layer_mod
    from fitq.convert.arch import load_arch
    from fitq.convert.hout import _set_experts
    from fitq.convert.runner import (
        LayerPrefetcher,
        arch_schedule_info,
        ple_ctx,
        proportional_vram_reserve_gib,
        run_app,
    )

    t0 = time.monotonic()
    dev = torch.device(device)
    model_path = Path(model_dir)
    text_path = Path(text_dir)

    ids, _doms, _chosen, _eids, _edoms, _eidx, _kl_m, _kl_src, vm, _evm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=int(max_rows), max_tokens=int(max_tokens),
        return_kl_mask=True, return_valid_mask=True,
    )
    B, S = int(ids.shape[0]), int(ids.shape[1])
    if vm is None:
        vm = torch.ones((B, S), dtype=torch.bool)
    row_lens = [max(1, int(vm[r].sum().item())) for r in range(B)]

    arch = load_arch(
        str(model_path), str(dev), torch.bfloat16, settings=model_settings,
        offload_experts=offload_experts,
    )
    arch.expert_taps_alloc = False
    if getattr(arch, "ck", None) is not None and hasattr(arch.ck, "drop_read_cache"):
        arch.ck.drop_read_cache = True
    own_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="trd-rd") if (
        getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer")
    ) else None
    if own_pool is not None:
        arch.read_pool = own_pool

    n_layers = int(arch.n_layers)
    sched_info = arch_schedule_info(arch, n_layers=n_layers)
    sched, is_looped, has_history = sched_info.sched, sched_info.is_looped, sched_info.has_history
    if is_looped or has_history:
        raise RuntimeError("trd_expert_sens currently targets standard non-looped MoE schedules")

    prefetcher = LayerPrefetcher(
        arch, dev=dev, raw_cache_cap_bytes=0,
        vram_reserve_gib=proportional_vram_reserve_gib(dev, max_gib=12.0, frac=0.25),
    )

    weights_out: dict[str, dict[str, list[float]]] = {"gate_up": {}, "down": {}}
    diag_layers: dict[str, dict[str, Any]] = {}
    bs = max(1, int(batch_size))

    try:
        with torch.no_grad():
            # Embed all B rows onto CPU pinned/host storage once
            h_list: list[torch.Tensor] = []
            for r0 in range(0, B, bs):
                r1 = min(B, r0 + bs)
                h_list.append(arch.embed(ids[r0:r1]).detach().cpu())
            h_cpu = torch.cat(h_list, dim=0)  # [B, S, D] in bf16
            del h_list

            for app_idx, (l_i, _pass_i) in enumerate(sched):
                tl = time.monotonic()
                nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                with ple_ctx(arch, [l_i], ids, max_bytes=None):
                    lmod = prefetcher.build(l_i, nxt_l)
                    ex = arch.experts(lmod) if hasattr(arch, "experts") else None
                    if ex is not None:
                        _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
                        W_gu = ex.gate_up_proj  # [E, 2*I or I, D]
                        W_dn = ex.down_proj     # [E, D, I]
                        E = int(W_gu.shape[0])
                        D = int(W_gu.shape[2])
                        I = int(W_dn.shape[2])
                        H_in = torch.zeros((E, D, D), device=dev, dtype=torch.float64)
                        H_dn = torch.zeros((E, I, I), device=dev, dtype=torch.float64)
                        n_uses = torch.zeros(E, device=dev, dtype=torch.int64)
                        E_gu = torch.zeros(E, device=dev, dtype=torch.float64)
                        E_y = torch.zeros(E, device=dev, dtype=torch.float64)
                        E_out = torch.zeros(E, device=dev, dtype=torch.float64)

                        cur_vm_flat: list[torch.Tensor] = []
                        orig_fwd = ex.forward

                        def _hooked_fwd(hidden_states, top_k_index, top_k_weights, *args, **kw):
                            out = orig_fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)
                            hs = hidden_states.reshape(-1, D)
                            idx = top_k_index.reshape(-1, top_k_index.shape[-1])
                            wts = top_k_weights.reshape(-1, top_k_weights.shape[-1]).float()
                            if cur_vm_flat:
                                m = cur_vm_flat[0]
                                if m.numel() == hs.shape[0]:
                                    hs = hs[m]
                                    idx = idx[m]
                                    wts = wts[m]
                            if hs.shape[0] == 0:
                                return out
                            K = int(idx.shape[1])
                            flat_e = idx.reshape(-1).long()
                            order = torch.argsort(flat_e, stable=True)
                            counts = torch.bincount(flat_e, minlength=E)
                            n_uses.add_(counts.to(torch.int64))
                            tok = torch.div(order, K, rounding_mode="floor")
                            g_all = wts.reshape(-1)[order]
                            counts_cpu = counts.tolist()
                            off = 0
                            for e_id, c_e in enumerate(counts_cpu):
                                if c_e <= 0:
                                    continue
                                sl = slice(off, off + c_e)
                                off += c_e
                                x_e = hs[tok[sl]].to(device=dev, dtype=torch.float32)
                                g_e = g_all[sl].to(device=dev, dtype=torch.float32)
                                wgu_e = W_gu[e_id].to(device=dev, dtype=torch.float32)
                                wdn_e = W_dn[e_id].to(device=dev, dtype=torch.float32)
                                gu_e = F.linear(x_e, wgu_e)
                                a_e = _apply_expert_gate(ex, gu_e)
                                y_e = F.linear(a_e, wdn_e)
                                H_in[e_id].add_(x_e.T.matmul(x_e).to(torch.float64))
                                H_dn[e_id].add_(a_e.T.matmul(a_e).to(torch.float64))
                                E_gu[e_id].add_(gu_e.square().sum(dtype=torch.float64))
                                E_y[e_id].add_(y_e.square().sum(dtype=torch.float64))
                                E_out[e_id].add_((y_e * g_e[:, None]).square().sum(dtype=torch.float64))
                            return out

                        ex.forward = _hooked_fwd
                    else:
                        cur_vm_flat = []

                    try:
                        for r0 in range(0, B, bs):
                            r1 = min(B, r0 + bs)
                            Sc = max(row_lens[r0:r1])
                            xb = h_cpu[r0:r1, :Sc].to(dev, dtype=arch.dtype)
                            idb = ids[r0:r1, :Sc]
                            if ex is not None:
                                cur_vm_flat.clear()
                                cur_vm_flat.append(vm[r0:r1, :Sc].reshape(-1).to(dev))
                            yb = run_app(arch, lmod, l_i, xb, idb, app_idx, False)
                            h_cpu[r0:r1, :Sc].copy_(yb.detach().cpu())
                            del xb, yb
                    finally:
                        if ex is not None:
                            ex.forward = orig_fwd

                    if ex is not None:
                        # Compute exact tr(D) in FP64 on GPU in chunks to stay well under VRAM limits.
                        # Regularize under-sampled experts (n_e < D) with the layer's full-rank pooled
                        # covariance (trace-matched to each expert's mean input norm) so rare experts
                        # never suffer artificial rank-deficiency collapse in tr(D).
                        n_np = n_uses.cpu().numpy()
                        n_safe = n_uses.clamp_min(1).to(torch.float64)
                        tot_n_layer = float(n_uses.sum().item())
                        H_in_pool = (H_in.sum(dim=0) / max(1.0, tot_n_layer)) if tot_n_layer > 0 else torch.eye(D, device=dev, dtype=torch.float64)
                        H_dn_pool = (H_dn.sum(dim=0) / max(1.0, tot_n_layer)) if tot_n_layer > 0 else torch.eye(I, device=dev, dtype=torch.float64)
                        tr_pool_in = float(H_in_pool.diagonal().sum().clamp_min(1e-12).item())
                        tr_pool_dn = float(H_dn_pool.diagonal().sum().clamp_min(1e-12).item())
                        cov_prior_in = float(min(D, 512))
                        cov_prior_dn = float(min(I, 128))
                        trd_in = torch.zeros(E, device=dev, dtype=torch.float64)
                        trd_dn = torch.zeros(E, device=dev, dtype=torch.float64)
                        active_ids = torch.nonzero(n_uses > 0, as_tuple=False).squeeze(-1)
                        chunk_e = 32
                        for k0_i in range(0, int(active_ids.numel()), chunk_e):
                            sub = active_ids[k0_i : k0_i + chunk_e]
                            ns_sub = n_safe[sub]
                            h_in_m = H_in[sub] / ns_sub[:, None, None]
                            h_dn_m = H_dn[sub] / ns_sub[:, None, None]
                            # Empirical-Bayes full-rank covariance shrinkage (trace-matched)
                            w_in = (ns_sub / (ns_sub + cov_prior_in))[:, None, None]
                            w_dn = (ns_sub / (ns_sub + cov_prior_dn))[:, None, None]
                            s_in = (h_in_m.diagonal(dim1=-2, dim2=-1).sum(-1) / tr_pool_in)[:, None, None]
                            s_dn = (h_dn_m.diagonal(dim1=-2, dim2=-1).sum(-1) / tr_pool_dn)[:, None, None]
                            h_in_reg = w_in * h_in_m + (1.0 - w_in) * (s_in * H_in_pool[None, :, :])
                            h_dn_reg = w_dn * h_dn_m + (1.0 - w_dn) * (s_dn * H_dn_pool[None, :, :])
                            trd_in[sub] = tr_d_from_hessian(h_in_reg, damp=damp, rot_block=rot_block, rotate=True)
                            trd_dn[sub] = tr_d_from_hessian(h_dn_reg, damp=damp, rot_block=rot_block, rotate=True)
                        wgu_f2 = torch.empty(E, dtype=torch.float64)
                        wdn_f2 = torch.empty(E, dtype=torch.float64)
                        for e_id in range(E):
                            wgu_f2[e_id] = W_gu[e_id].float().square().sum(dtype=torch.float64).cpu()
                            wdn_f2[e_id] = W_dn[e_id].float().square().sum(dtype=torch.float64).cpu()

                        w_gu_norm, raw_gu = score_layer_trd_per_use(
                            n_uses=n_np,
                            tr_d_mean=trd_in.cpu().numpy(),
                            w_frob_sq=wgu_f2.numpy(),
                            d_in=D,
                            proj_energy_sum=E_gu.cpu().numpy(),
                            routed_out_energy_sum=E_out.cpu().numpy(),
                            prior_uses=prior_uses,
                            beta=beta,
                        )
                        w_dn_norm, raw_dn = score_layer_trd_per_use(
                            n_uses=n_np,
                            tr_d_mean=trd_dn.cpu().numpy(),
                            w_frob_sq=wdn_f2.numpy(),
                            d_in=I,
                            proj_energy_sum=E_y.cpu().numpy(),
                            routed_out_energy_sum=E_out.cpu().numpy(),
                            prior_uses=prior_uses,
                            beta=beta,
                        )
                        ls = str(l_i)
                        weights_out["gate_up"][ls] = [round(float(x), 8) for x in w_gu_norm.tolist()]
                        weights_out["down"][ls] = [round(float(x), 8) for x in w_dn_norm.tolist()]

                        trh_in = (H_in.diagonal(dim1=-2, dim2=-1).sum(-1) / n_safe).cpu().numpy()
                        act_m = n_np > 0
                        trd_ratio = float(np.median(trd_in.cpu().numpy()[act_m] / np.maximum(trh_in[act_m], 1e-12))) if np.any(act_m) else 1.0
                        diag_layers[ls] = {
                            "active_experts": int(np.sum(act_m)),
                            "min_uses": int(n_np.min()),
                            "med_uses": float(np.median(n_np)),
                            "max_uses": int(n_np.max()),
                            "gu_ratio_p95_p05": round(float(np.percentile(w_gu_norm, 95) / max(np.percentile(w_gu_norm, 5), 1e-9)), 4),
                            "dn_ratio_p95_p05": round(float(np.percentile(w_dn_norm, 95) / max(np.percentile(w_dn_norm, 5), 1e-9)), 4),
                            "gu_max_min": round(float(w_gu_norm.max() / max(w_gu_norm.min(), 1e-9)), 4),
                            "dn_max_min": round(float(w_dn_norm.max() / max(w_dn_norm.min(), 1e-9)), 4),
                            "med_trD_over_trH_in": round(trd_ratio, 4),
                            "elapsed_s": round(time.monotonic() - tl, 2),
                        }
                        print(
                            f"[trd_expert_sens] L{l_i:02d} ({diag_layers[ls]['elapsed_s']:.1f}s) "
                            f"uses=[{diag_layers[ls]['min_uses']},{int(diag_layers[ls]['med_uses'])},{diag_layers[ls]['max_uses']}] "
                            f"gu_p95/p05={diag_layers[ls]['gu_ratio_p95_p05']:.2f}x "
                            f"dn_p95/p05={diag_layers[ls]['dn_ratio_p95_p05']:.2f}x "
                            f"trD/trH={trd_ratio:.3f}",
                            flush=True,
                        )
                        del H_in, H_dn, n_uses, E_gu, E_y, E_out, trd_in, trd_dn

                    release_layer_mod(arch, lmod)
                    del lmod
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
    finally:
        prefetcher.close()
        if own_pool is not None:
            own_pool.shutdown(wait=False)

    if not weights_out["gate_up"] or not weights_out["down"]:
        raise RuntimeError(
            f"compute_trd_expert_sensitivity: captured 0 MoE expert layers on {model_path} "
            f"(refusing empty direct_weights)"
        )

    return {
        "schema": "fitq-trd-expert-sens/1",
        "model": str(model_path),
        "text": str(text_path),
        "rows": B,
        "seq_len": S,
        "prior_uses": float(prior_uses),
        "damp": float(damp),
        "rot_block": int(rot_block),
        "beta": float(beta),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "direct_weights": weights_out,
        "layers": diag_layers,
    }


def patch_sensitivity_dir_with_trd(
    base_sens_dir: Path | str,
    trd_doc: dict[str, Any],
    out_sens_dir: Path | str,
) -> Path:
    """Clone ``base_sens_dir`` into ``out_sens_dir`` and inject ``direct_weights`` from ``trd_doc``."""
    src = Path(base_sens_dir)
    dst = Path(out_sens_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    patched = False
    for fp in sorted(src.glob("*.json")):
        doc = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(doc.get("expert_fisher"), dict):
            ef = dict(doc["expert_fisher"])
            base_gu = ef.get("gate_up") if isinstance(ef.get("gate_up"), dict) else {}
            base_dn = ef.get("down") if isinstance(ef.get("down"), dict) else {}
            trd_gu = (trd_doc.get("direct_weights") or {}).get("gate_up") or {}
            trd_dn = (trd_doc.get("direct_weights") or {}).get("down") or {}
            miss_gu = sorted(set(base_gu.keys()) - set(trd_gu.keys()))
            miss_dn = sorted(set(base_dn.keys()) - set(trd_dn.keys()))
            if not trd_gu or not trd_dn or miss_gu or miss_dn:
                raise RuntimeError(
                    f"patch_sensitivity_dir_with_trd: incomplete tr(D) coverage "
                    f"(missing gate_up={miss_gu[:5]}, down={miss_dn[:5]})"
                )
            ef["scoring_mode"] = "direct_override"
            ef["direct_source"] = "trd_per_use_output_energy"
            ef["direct_prior_uses"] = float(trd_doc["prior_uses"])
            ef["direct_beta"] = float(trd_doc["beta"])
            ef["direct_weights"] = trd_doc["direct_weights"]
            doc["expert_fisher"] = ef
            patched = True
        (dst / fp.name).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if not patched:
        raise RuntimeError(f"patch_sensitivity_dir_with_trd: no sensitivity JSON with expert_fisher found in {src}")
    (dst / "trd_expert_scores.json").write_text(json.dumps(trd_doc, indent=2) + "\n", encoding="utf-8")
    return dst


def patch_sensitivity_dir_minimax(
    base_sens_dir: Path | str,
    out_sens_dir: Path | str,
    *,
    max_weight: float = 0.7,
) -> Path:
    """Clone ``base_sens_dir`` into ``out_sens_dir`` replacing Step-2 ``units`` curves with minimax
    ``max_weight * max_d(v_d) + (1 - max_weight) * mean_d(v_d)`` across active domains in ``domain_units``.

    Zero conjured domain percentages: any unit/layer that is fragile in ANY domain gets protected.
    """
    mw = float(max_weight)
    if not (0.0 <= mw <= 1.0):
        raise ValueError(f"max_weight must be in [0, 1], got {max_weight!r}")
    src = Path(base_sens_dir)
    dst = Path(out_sens_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    patched = False
    for fp in sorted(src.glob("*.json")):
        doc = json.loads(fp.read_text(encoding="utf-8"))
        dom_units = doc.get("domain_units")
        units = doc.get("units")
        if isinstance(dom_units, dict) and isinstance(units, dict) and dom_units:
            doms = sorted(d for d, umap in dom_units.items() if isinstance(umap, dict) and umap)
            if doms:
                new_units: dict[str, dict[str, float]] = {}
                for uid, orig_curve in units.items():
                    if not isinstance(orig_curve, dict):
                        new_units[uid] = orig_curve
                        continue
                    per_d_curves = [
                        dom_units[d][uid]
                        for d in doms
                        if isinstance(dom_units[d].get(uid), dict)
                    ]
                    if not per_d_curves:
                        new_units[uid] = orig_curve
                        continue
                    combined: dict[str, float] = {}
                    for w_key, orig_val in orig_curve.items():
                        vals = [
                            float(dc[w_key])
                            for dc in per_d_curves
                            if w_key in dc and math.isfinite(float(dc[w_key]))
                        ]
                        if vals:
                            v_max = max(vals)
                            v_mean = sum(vals) / float(len(vals))
                            combined[w_key] = round(mw * v_max + (1.0 - mw) * v_mean, 12)
                        else:
                            combined[w_key] = float(orig_val)
                    new_units[uid] = combined
                doc["units"] = new_units
                doc["step2_aggregation"] = f"minimax_{mw:.2f}_max_{1.0 - mw:.2f}_mean"
                patched = True
        (dst / fp.name).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if not patched:
        raise RuntimeError(f"patch_sensitivity_dir_minimax: no sensitivity JSON with domain_units found in {src}")
    return dst


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compute codec-matched LDLQ tr(D) * output_energy per-use MoE expert weights.")
    p.add_argument("--model", default=None)
    p.add_argument("--text", default=None)
    p.add_argument("--out", required=True, help="Output JSON path (or patched sensitivity dir when --patch-sens / --minimax-from is set)")
    p.add_argument("--patch-sens", default=None, help="Existing sensitivity dir to clone & patch with direct_weights")
    p.add_argument("--minimax-from", default=None, help="Existing sensitivity dir to clone & rewrite Step-2 units via minimax (0.7*max + 0.3*mean)")
    p.add_argument("--minimax-weight", type=float, default=0.7)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-rows", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--prior-uses", type=float, default=DEFAULT_TRD_PRIOR_USES)
    p.add_argument("--damp", type=float, default=DEFAULT_TRD_DAMP)
    p.add_argument("--rot-block", type=int, default=DEFAULT_TRD_ROT_BLOCK)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--model-settings", default=None)
    p.add_argument("--offload-experts", default="auto", choices=("auto", "always", "never"))
    a = p.parse_args(argv)

    if a.minimax_from:
        patch_sensitivity_dir_minimax(a.minimax_from, a.out, max_weight=a.minimax_weight)
        print(f"[trd_expert_sens] patched minimax ({a.minimax_weight:.2f}*max + {1.0 - a.minimax_weight:.2f}*mean) -> {a.out}", flush=True)
        return 0
    if not a.model or not a.text:
        p.error("--model and --text are required unless --minimax-from is used")

    trd_doc = compute_trd_expert_sensitivity(
        a.model, a.text,
        device=a.device, max_rows=a.max_rows, max_tokens=a.max_tokens,
        prior_uses=a.prior_uses, damp=a.damp, rot_block=a.rot_block,
        beta=a.beta, batch_size=a.batch_size,
        model_settings=a.model_settings, offload_experts=a.offload_experts,
    )
    if a.patch_sens:
        patch_sensitivity_dir_with_trd(a.patch_sens, trd_doc, a.out)
        print(f"[trd_expert_sens] patched sensitivity dir -> {a.out} ({trd_doc['elapsed_s']:.1f}s)", flush=True)
    else:
        out_p = Path(a.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(trd_doc, indent=2) + "\n", encoding="utf-8")
        print(f"[trd_expert_sens] wrote {out_p} ({trd_doc['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
