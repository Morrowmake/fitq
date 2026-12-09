# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Core rounding module of the converter: block LDLQ, two-sided where an output factor is given, one-sided otherwise.
Dense linears, attention, DeltaNet, shared experts, routed experts and the output layer all go through `round_items`.

Objective, W, Q [m, n] (rotated basis), Delta = W - Q:   f = tr(H_out Delta H_in Delta^T) (YAQA's Kronecker form).
With H_in^-1 = U_i^T U_i and H_out^-1 = U_o^T U_o (upper Cholesky factors): f = sum_tiles || E_rc ||^2,
Delta = U_o^T E U_i, and E_rc depends only on tiles (s, k) with s <= r, k <= c. Tile (r, c) of tr x d weights is
quantised against X_rc = W_rc - F_rc, F_rc = sum_{(s,k) != (r,c), s<=r, k<=c} U_o[s,r]^T E_sk U_i[k,c]; tiles of one
anti-diagonal r + c = const are independent and quantised in one batch (wavefront). Scale groups follow GPTQ
semantics (fitted on the current target of the whole group when its first tile is reached).

Every result carries the stored form: the tile states (packed codes) or u8 codes (plain 8-bit) and the fp16 row
scales actually used, so the file writer stores exactly what the rounding chose.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import torch

from fitq.convert.rounding import HessianError, hinv_chol, ldlq, ldlq_multi, prepare_hessian


def _diag_block_inv(U: torch.Tensor, b: int) -> torch.Tensor:
    """Inverses of the b x b diagonal blocks of the upper-triangular U -> [n/b, b, b]."""
    n = U.shape[0]
    nb = n // b
    Ub = U.view(nb, b, nb, b).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    return torch.linalg.solve_triangular(Ub, torch.eye(b, device=U.device, dtype=U.dtype).expand_as(Ub).contiguous(),
                                         upper=True)


def _diag_block_inv_3d(U_blk: torch.Tensor, b: int) -> torch.Tensor:
    """Batched inverses of the b x b diagonal blocks across [nb_out, blk, blk] upper-triangular blocks -> [nb_out*(blk/b), b, b]."""
    # Batched 3D diagonal inverse and strided wavefront bmm below adapted from mattbelli's Apache-2.0 upstream speedup patch.
    nb_out, blk, _ = U_blk.shape
    br = blk // b
    Ub = U_blk.view(nb_out, br, b, br, b).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).reshape(nb_out * br, b, b)
    eye = torch.eye(b, device=U_blk.device, dtype=U_blk.dtype).expand_as(Ub).contiguous()
    return torch.linalg.solve_triangular(Ub, eye, upper=True)


def prepare_hout(Ho: torch.Tensor, damp_out: float) -> torch.Tensor:
    """Dense output factor: symmetrised, dead outputs (diag <= 0) decoupled, normalised to mean diagonal 1 over
    LIVE outputs FIRST (matching prepare_hessian so dead channels never wash out small live Fisher entries), then
    dead diagonals set to 1.0, plus damp_out * I (fp64)."""
    if not bool(torch.isfinite(Ho).all()):
        raise HessianError("prepare_hout: output Hessian contains NaN or Inf")
    Ho = Ho.to(dtype=torch.float64, copy=True)
    Ho = (Ho + Ho.T).mul_(0.5)
    dead = torch.diagonal(Ho) <= 0
    live = ~dead
    if bool(dead.any()):
        Ho[dead, :] = 0.0
        Ho[:, dead] = 0.0
    if bool(live.any()):
        Ho /= torch.diagonal(Ho)[live].mean()
    if bool(dead.any()):
        Ho[dead, dead] = 1.0
    Ho.diagonal().add_(damp_out)
    if not bool(torch.isfinite(Ho).all()):
        raise HessianError("prepare_hout: prepared output Hessian is non-finite")
    return Ho


def prepare_hout_blocks(Hb: torch.Tensor, damp_out: float) -> torch.Tensor:
    """Block-diagonal output statistics Hb [nb, b, b] of one matrix (routed experts: 128-row blocks): symmetrised,
    dead outputs decoupled, normalised to mean diagonal 1 over LIVE outputs FIRST, then dead diagonals set to 1.0,
    plus damp_out * I (fp64)."""
    if not bool(torch.isfinite(Hb).all()):
        raise HessianError("prepare_hout_blocks: output Hessian blocks contain NaN or Inf")
    H = 0.5 * (Hb.double() + Hb.double().transpose(-1, -2))
    dg = torch.diagonal(H, dim1=-2, dim2=-1)                      # [nb, b]
    dead = dg <= 0
    live = ~dead
    keep = live.double()
    H = H * keep.unsqueeze(-1) * keep.unsqueeze(-2)
    if bool(live.any()):
        H = H / dg[live].mean()
    H = H + torch.diag_embed(dead.double())
    out = H + damp_out * torch.eye(H.shape[-1], dtype=H.dtype, device=H.device)
    if not bool(torch.isfinite(out).all()):
        raise HessianError("prepare_hout_blocks: prepared output Hessian blocks are non-finite")
    return out


def blockdiag(Hb: torch.Tensor) -> torch.Tensor:
    """[nb, b, b] -> dense [nb b, nb b] (zeros off the blocks)."""
    nb, b, _ = Hb.shape
    out = Hb.new_zeros(nb, b, nb, b)
    idx = torch.arange(nb, device=Hb.device)
    out[idx, :, idx, :] = Hb
    return out.reshape(nb * b, nb * b)


def _dev_index(vals: list, dev) -> torch.Tensor:
    """int64 index tensor of host ints on `dev` without a host-device synchronisation (pinned staging, asynchronous
    copy); the same values as torch.tensor(vals, device=dev)."""
    t = torch.tensor(vals, dtype=torch.int64)
    if torch.device(dev).type != "cuda":
        return t.to(dev)
    return t.pin_memory().to(dev, non_blocking=True)


_STATE_ATTRS = ("s", "_floored_nz")  # per-row scale + scale-floor state set by fit_group


class _Job:
    """One matrix of a two-sided LDLQ run: precomputation, per-wavefront targets (prepare) and feedback (finish)."""

    def __init__(self, W, H, Hop, q, damp, tr, what, precomputed_in=None):
        W = W.float()
        m, n = W.shape
        q.fit(W, H)
        if precomputed_in is not None:
            dead, Ui = precomputed_in
            if not bool(torch.isfinite(W).all()):
                raise ValueError(f"{what}: weight matrix contains non-finite values")
            if tuple(dead.shape) != (n,) or tuple(Ui.shape) != (n, n):
                raise ValueError(
                    f"{what}: precomputed_in shapes {(tuple(dead.shape), tuple(Ui.shape))} != expected {((n,), (n, n))}"
                )
            W = W.clone()
            W[:, dead.to(device=W.device, dtype=torch.bool)] = 0
            Ui = Ui.to(device=W.device, dtype=torch.float32)
        else:
            Hd, W = prepare_hessian(H, W, damp)
            Ui64 = hinv_chol(Hd, f"{what}: input Hessian")
            del Hd
            Ui = Ui64.float()
            del Ui64
        self.blk_size: int | None = None
        if Hop.dim() == 3:
            nb, blk, blk2 = Hop.shape
            if nb * blk != m or blk != blk2:
                raise ValueError(f"{what}: block-diagonal output factor shape {tuple(Hop.shape)} != {m}x{m}")
            Uo_blk64 = hinv_chol(Hop, f"{what}: output factor")
            Uo_blk = Uo_blk64.float()
            del Uo_blk64
            if blk % tr == 0:
                self.blk_size = blk
                self.b_r = blk // tr
                # Compute diagonal block inverses across all [nb, blk, blk] blocks in one batched solve_triangular
                self.Uobinv_T = _diag_block_inv_3d(Uo_blk, tr).transpose(1, 2).contiguous()
                Uo = None
            else:
                Uo = blockdiag(Uo_blk)
                del Uo_blk
        else:
            Uo64 = hinv_chol(Hop, f"{what}: output factor")
            Uo = Uo64.float().to(W.device)
            del Uo64
        d = q.block_cols
        if d != 16:
            raise ValueError(f"{what}: two-sided rounding needs a 16 x 16 tile code (block_cols {d})")
        G = q.group_cols(n)
        assert n % d == 0 and G % d == 0 and n % G == 0 and m % tr == 0, (m, n, d, G, tr)
        self.q, self.W, self.m, self.n, self.d, self.tr, self.G = q, W, m, n, d, tr, G
        self.R, self.C = m // tr, n // d
        self.ng, self.gt = n // G, G // d  # scale groups per row, tiles per group
        self.steps = self.R + self.C - 1
        Uibinv = _diag_block_inv(Ui, d)
        if self.blk_size is None:
            self.Uobinv_T = _diag_block_inv(Uo, tr).transpose(1, 2).contiguous()  # U_o[r,r]^-T
            uo_fin = torch.isfinite(Uo).all()
        else:
            uo_fin = torch.isfinite(Uo_blk).all()
        if not (
            torch.isfinite(Ui).all()
            and uo_fin
            and torch.isfinite(Uibinv).all()
            and torch.isfinite(self.Uobinv_T).all()
        ):
            raise ValueError(f"{what}: non-finite two-sided Hessian factor")
        # Win #4: pre-reverse along block-col axis while preserving column-major inner strides
        # (d*d, 1, d) and (d*n, 1, d) so finish() uses zero-copy slices AND cuBLAS executes CUBLAS_OP_N
        # (100% bit-identical to Uibinv[c] / Ui3[c, :, n_lo:] with 0 ULP divergence).
        self.Uibinv_rev = Uibinv.flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
        del Uibinv
        self.Gm = torch.zeros(m, n, device=W.device)
        self.Q = torch.empty_like(W)
        self.W4 = W.view(self.R, tr, self.C, d)
        self.Q4 = self.Q.view(self.R, tr, self.C, d)
        if self.blk_size is not None:
            # Sparse block-diagonal path: keep [R, tr, blk] (32x smaller than dense [R, tr, m], zero off-block FLOPs)
            nb, blk = Uo_blk.shape[0], self.blk_size
            uo_b = Uo_blk.view(nb, blk, self.b_r, tr).permute(0, 2, 3, 1).reshape(self.R, tr, blk)
            self.UoA_blk = uo_b.transpose(-1, -2).contiguous().transpose(-1, -2)
            self.UoA_blk_rev = (
                self.UoA_blk.view(nb, self.b_r, tr, blk)
                .flip(1)
                .transpose(-1, -2)
                .contiguous()
                .transpose(-1, -2)
            )
            self.UoA_all_rev = None
            del Uo_blk, uo_b
        else:
            # Pre-reverse Uo along block-row axis while preserving exact inner strides of UoA = Uo.view(m, R, tr)[:kmax, a_sl, :].permute(1, 2, 0)
            # so prepare() computes bmm(UoA_rev, Gc_asc).flip(0) with zero-copy Gc_asc (eliminates ~500 GB/linear of Gm[:, c, :] copies, 0 ULP diff).
            col_major = Uo.stride(0) == 1
            uo_p = Uo.view(m, self.R, tr).permute(1, 2, 0).flip(0)
            del Uo
            if col_major:
                self.UoA_all_rev = uo_p.contiguous()
            else:
                self.UoA_all_rev = uo_p.transpose(-1, -2).contiguous().transpose(-1, -2)
            self.UoA_blk = None
            self.UoA_blk_rev = None
            del uo_p
        self.Ui3_rev = Ui.view(self.C, d, n).flip(0).transpose(-1, -2).contiguous().transpose(-1, -2)
        del Ui
        self.state = {}
        self.ar = torch.arange(tr, device=W.device)
        self.ar_R = torch.arange(self.R, device=W.device)
        self.states = None

    def _blk_bmm_groups(self, a_indices: list[int], g_indices: list[int], ng: int, G: int) -> torch.Tensor:
        """Compute [len(a_indices), tr, G] block-diagonal Uo @ Gm for scale-group fits using only <= blk rows per tile."""
        blk = self.blk_size
        b_r = self.b_r
        Gm_g = self.Gm.view(self.m, ng, G)
        outs = []
        for ai, gi in zip(a_indices, g_indices):
            b0 = (ai // b_r) * blk
            k_loc = (ai % b_r + 1) * self.tr
            uo_tile = self.UoA_blk[ai : ai + 1, :, :k_loc]  # [1, tr, k_loc]
            gm_tile = Gm_g[b0 : b0 + k_loc, gi, :].unsqueeze(0)  # [1, k_loc, G]
            outs.append(torch.bmm(uo_tile, gm_tile))
        return torch.cat(outs, dim=0)

    def _blk_bmm_wavefront(self, a0: int, a1: int, s: int) -> torch.Tensor:
        """Compute [T, tr, d] block-diagonal Uo @ Gm across wavefront tiles a0..a1 (ascending a), grouped by 128-row block.
        Collapses all full 128-row blocks into one zero-copy strided batched matmul (bit-identical to per-block bmm)."""
        blk = self.blk_size
        b_r = self.b_r
        Gm_c = self.Gm.view(self.m, self.C, self.d)
        parts = []
        cur = a0
        # Leading partial block (if a0 does not start on a block boundary)
        if cur % b_r != 0:
            bid = cur // b_r
            end = min(a1, (bid + 1) * b_r - 1)
            b0 = bid * blk
            k_loc = (end % b_r + 1) * self.tr
            c_hi_b = s - cur
            c_lo_b = s - end
            uo_rev = self.UoA_blk[cur : end + 1, :, :k_loc].flip(0)
            gm_asc = Gm_c[b0 : b0 + k_loc, c_lo_b : c_hi_b + 1, :].permute(1, 0, 2)
            parts.append(torch.bmm(uo_rev, gm_asc).flip(0))
            cur = end + 1
        # Middle full blocks: one batched strided matmul across all full blocks
        if cur <= a1 and (a1 - cur + 1) >= b_r:
            fb0 = cur // b_r
            nf = (a1 - cur + 1) // b_r
            d = self.d
            c_start = s - fb0 * b_r - (b_r - 1)
            gm_full = torch.as_strided(
                self.Gm,
                size=(nf, b_r, blk, d),
                stride=((blk * self.C - b_r) * d, d, self.C * d, 1),
                storage_offset=(fb0 * blk * self.C + c_start) * d,
            )
            uo_full = self.UoA_blk_rev[fb0 : fb0 + nf]
            parts.append(torch.matmul(uo_full, gm_full).flip(1).reshape(nf * b_r, self.tr, d))
            cur += nf * b_r
        # Trailing partial block (if a1 ends mid-block)
        if cur <= a1:
            bid = cur // b_r
            end = a1
            b0 = bid * blk
            k_loc = (end % b_r + 1) * self.tr
            c_hi_b = s - cur
            c_lo_b = s - end
            uo_rev = self.UoA_blk[cur : end + 1, :, :k_loc].flip(0)
            gm_asc = Gm_c[b0 : b0 + k_loc, c_lo_b : c_hi_b + 1, :].permute(1, 0, 2)
            parts.append(torch.bmm(uo_rev, gm_asc).flip(0))
        return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]

    def prepare(self, s):
        """Targets of wavefront s: X [T, tr, d] and the per-row quantiser state {attr: [T*tr, 1]}."""
        R, C, tr, d, G, ng, gt, q = self.R, self.C, self.tr, self.d, self.G, self.ng, self.gt, self.q
        dev = self.W.device
        a0, a1 = max(0, s - (C - 1)), min(R - 1, s)
        a_sl = slice(a0, a1 + 1)
        a = self.ar_R[a_sl]
        c = s - a
        T = a1 + 1 - a0
        c_l = [s - x for x in range(a0, a1 + 1)]   # = c on the host (no device read: Search4bit)
        rows = (a.unsqueeze(1) * tr + self.ar).flatten()  # [T*tr]
        use_blk = self.blk_size is not None
        if not use_blk:
            a_rev_sl = slice(R - 1 - a1, R - a0)
            kmax = (a1 + 1) * tr  # U_o[:, r] is zero below row block r
            UoA_rev = self.UoA_all_rev[a_rev_sl, :, :kmax]  # [T, tr, kmax] in reversed a order (a1..a0), zero-copy!
        # scale groups starting at these tiles: fitted on the current target of the whole group
        gs = [i for i, cc in enumerate(c_l) if cc % gt == 0]
        if gs:
            gi_l = [c_l[i] // gt for i in gs]
            if len(gs) == 1:
                # A3-A4: fast path skipping per-wavefront pin_memory() + H2D index staging (bit-exact!)
                i0, g0 = gs[0], gi_l[0]
                if use_blk:
                    Fg = self._blk_bmm_groups([a0 + i0], [g0], ng, G)
                else:
                    rev_i0 = T - 1 - i0
                    Gg = self.Gm[:kmax].view(kmax, ng, G)[:, g0, :].unsqueeze(0)  # [1, kmax, G]
                    Fg = torch.bmm(UoA_rev[rev_i0:rev_i0 + 1], Gg)  # [1, tr, G]
                Wg = self.W.view(R, tr, ng, G)[a0 + i0:a0 + i0 + 1, :, g0, :]
                Xg = (Wg - Fg).reshape(-1, G)
                q.fit_group(Xg, g0 * G)
                r_start = (a0 + i0) * tr
                for k in _STATE_ATTRS:
                    v = getattr(q, k, None)
                    if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[0] == Xg.shape[0]:
                        if k not in self.state:
                            self.state[k] = torch.zeros(self.m, ng, device=dev, dtype=v.dtype)
                        self.state[k][r_start:r_start + tr, g0] = v[:, 0]
            else:
                gi = _dev_index(gi_l, dev)
                sel = _dev_index(gs, dev)
                if use_blk:
                    Fg = self._blk_bmm_groups([a0 + i for i in gs], gi_l, ng, G)
                else:
                    sel_rev = _dev_index([T - 1 - i for i in gs], dev)
                    Gg = self.Gm[:kmax].view(kmax, ng, G)[:, gi, :].permute(1, 0, 2)  # [Tg, kmax, G]
                    Fg = torch.bmm(UoA_rev[sel_rev], Gg)  # [Tg, tr, G]
                Wg = self.W.view(R, tr, ng, G)[a[sel], :, gi, :]
                Xg = (Wg - Fg).reshape(-1, G)
                q.fit_group(Xg, gi_l[0] * G)
                grow = rows.view(T, tr)[sel].flatten()
                for k in _STATE_ATTRS:
                    v = getattr(q, k, None)
                    if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[0] == Xg.shape[0]:
                        if k not in self.state:
                            self.state[k] = torch.zeros(self.m, ng, device=dev, dtype=v.dtype)
                        self.state[k][grow, gi.repeat_interleave(tr)] = v[:, 0]
        c_hi = s - a0
        c_lo = s - a1
        if use_blk:
            X = self.W4[a, :, c, :] - self._blk_bmm_wavefront(a0, a1, s)
        else:
            Gc_asc = self.Gm[:kmax].view(kmax, C, d)[:, c_lo:c_hi + 1, :].permute(1, 0, 2)  # [T, kmax, d], zero-copy!
            X = self.W4[a, :, c, :] - torch.bmm(UoA_rev, Gc_asc).flip(0)
        gidx = (c // gt).repeat_interleave(tr)
        st = {k: v[rows, gidx].unsqueeze(1) for k, v in self.state.items()}
        c_rev_sl = slice(C - 1 - c_hi, C - c_lo)
        self.cur = (s, a_sl, a, c, c_lo, c_rev_sl)
        return X, st

    def finish(self, X, Qt, states):
        s, a_sl, a, c, c_min, c_rev_sl = self.cur
        self.Q4[a, :, c, :] = Qt
        if self.states is None:
            self.states = torch.empty(self.R, self.C, states.shape[1], dtype=torch.int64, device=states.device)
        self.states[a, c] = states
        if s == self.steps - 1:
            return
        E = torch.bmm(torch.bmm(self.Uobinv_T[a_sl], X - Qt), self.Uibinv_rev[c_rev_sl])  # [T, tr, d]
        n_lo = c_min * self.d
        upd = torch.bmm(E, self.Ui3_rev[c_rev_sl, :, n_lo:])  # [T, tr, n - n_lo] (zero-copy view!)
        self.Gm.view(self.R, self.tr, self.n)[a_sl, :, n_lo:] += upd


# Lockstep groups of one two-sided round run concurrently, each on its own CUDA stream driven by its own host thread:
# while one group's encoder waits at a pass end (its last tiles, the status checks) or runs its
# small target / feedback ops, the other group's kernels fill the GPU. Every matrix's arithmetic is unchanged: the
# same ops on the same tensors in the same order, and each tile is its own encoder sequence (the encoders' states do
# not depend on which tiles share a call), so the result is identical for any group count. 1 = one lockstep group on
# the current stream (the previous behaviour).
PIPE_GROUPS = 2
_STREAMS: dict = {}


def _lockstep(jobs, tr: int, *, in_pipelined: bool = False):
    """wavefronts of `jobs` in lockstep: wavefront s of every matrix quantised in one call of jobs[0]'s quantiser"""
    from fitq.convert.enc import pmvit

    q0 = jobs[0].q
    d = jobs[0].d
    with pmvit.deferred_status(every=32, allow_split_microbatch=(len(jobs) == 1 and not in_pipelined)):
        for s in range(max(j.steps for j in jobs)):
            act = [j for j in jobs if s < j.steps]
            parts = [j.prepare(s) for j in act]
            Xs = [p[0] for p in parts]
            X = torch.cat(Xs) if len(Xs) > 1 else Xs[0]
            keys = set(parts[0][1])
            assert all(set(p[1]) == keys for p in parts), "quantiser state differs between matrices"
            for k in keys:
                setattr(q0, k, torch.cat([p[1][k] for p in parts]))
            T = X.shape[0]
            Qt = q0.quantize(X.reshape(T * tr, d), 0).view(T, tr, d)
            sts = q0.last_states
            o = 0
            for j, Xj in zip(act, Xs):
                t = Xj.shape[0]
                j.finish(Xj, Qt[o:o + t], sts[o:o + t])
                o += t


def _pipelined(groups, tr: int):
    """_lockstep of every group at once, one CUDA stream and host thread per group; the caller's stream waits for all"""
    import threading
    dev = groups[0][0].W.device
    main = torch.cuda.current_stream(dev)
    # one persistent stream per (card, group): the caching allocator keeps freed blocks per stream
    streams = [_STREAMS.setdefault((dev.index, i), torch.cuda.Stream(dev)) for i in range(len(groups))]
    errs: list = []

    def work(g, stream):
        try:
            with torch.cuda.device(dev), torch.cuda.stream(stream):
                _lockstep(g, tr, in_pipelined=True)
        except BaseException as e:   # re-raised in the caller's thread
            errs.append(e)

    for st in streams:
        st.wait_stream(main)   # the jobs' precomputation (made on the caller's stream) first
    th = [threading.Thread(target=work, args=(g, st), name=f"ldlq2-{i}") for i, (g, st) in
          enumerate(zip(groups, streams))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for st in streams:
        main.wait_stream(st)
    if errs:
        raise errs[0]
    for g, st in zip(groups, streams):   # results made on the side streams, read on the caller's stream
        for j in g:
            for t in (j.Q, j.states, *j.state.values()):
                t.record_stream(main)


def _quantizer_group_key(q):
    """Canonical value-equality grouping key for lockstep batching (independent of CodeChoice object identity)."""
    fn = getattr(q, "batch_key", None)
    if callable(fn):
        return fn()
    return type(q)


def ldlq2_multi(specs, damp: float, tr: int = 16):
    """Two-sided block LDLQ of several matrices in lockstep: wavefront s of every matrix is quantised in one call of
    one quantiser (same code; per-row scale state passed along); with PIPE_GROUPS > 1 the matrices are dealt into
    that many lockstep groups run concurrently (_pipelined; identical result). specs: list of (W, H_in, H_out prepared
    (fp64, see prepare_hout / prepare_hout_blocks), q, what[, precomputed_in]). Returns per matrix (Q fp32, states [R, C, nsteps]
    int64, row scales [m] fp32)."""
    specs_list = list(specs)
    jobs = []
    for i in range(len(specs_list)):
        sp = specs_list[i]
        specs_list[i] = None
        jobs.append(
            _Job(sp[0], sp[1], sp[2], sp[3], damp, tr, sp[4], precomputed_in=(sp[5] if len(sp) > 5 else None))
        )
        del sp
    del specs_list
    k0 = _quantizer_group_key(jobs[0].q)
    for j in jobs[1:]:
        assert _quantizer_group_key(j.q) == k0 and j.d == jobs[0].d
    ng = min(PIPE_GROUPS, len(jobs)) if jobs[0].W.is_cuda else 1
    if ng <= 1:
        _lockstep(jobs, tr)
    else:   # dealt round-robin in descending size, so the groups carry about the same tiles per wavefront
        order = sorted(range(len(jobs)), key=lambda i: -jobs[i].W.numel())
        _pipelined([[jobs[i] for i in order[g::ng]] for g in range(ng)], tr)
    return [(j.Q, j.states, j.state["s"][:, 0].clone()) for j in jobs]


def proxy2(W, Q, H, Ho) -> float:
    """Relative two-sided error tr(H_o dW H dW^T) / tr(H_o W H W^T) (undamped H; scale-invariant in H_o)."""
    dW = (W - Q).float()
    Hf, Hof = H.float(), Ho.float()
    num = ((dW @ Hf) * (Hof @ dW)).sum()
    den = ((W.float() @ Hf) * (Hof @ W.float())).sum()
    return float(num / den.clamp_min(1e-30))


def proxy2_blocks(W, Q, H, Hob) -> float:
    """Relative two-sided error for block-diagonal H_o [nb, b, b] (normalised to mean diagonal 1, matching proxy2)."""
    dW = (W - Q).float()
    Wf, Hf = W.float(), H.float()
    Hob_f = Hob.float()
    Hon_b = Hob_f / torch.diagonal(Hob_f, dim1=-2, dim2=-1).mean().clamp_min(1e-30)
    nb, b, _ = Hon_b.shape
    n = Wf.shape[1]
    HodW = torch.bmm(Hon_b, dW.view(nb, b, n)).view_as(dW)
    HoW = torch.bmm(Hon_b, Wf.view(nb, b, n)).view_as(Wf)
    num = ((dW @ Hf) * HodW).sum()
    den = ((Wf @ Hf) * HoW).sum()
    return float(num / den.clamp_min(1e-30))


# ----------------------------------------------------------------------------------------------------------------------
# the one entry point
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Item:
    """One matrix to round. W, H: rotated weight [m, n] and rotated input Hessian [n, n] (undamped); Hop: prepared,
    rotated output factor [m, m] fp64 (two-sided) or None (one-sided); q: a fresh quantiser; group: items with the same
    group and H are rounded as one stacked matrix when one-sided and the quantiser is row-separable (identical result,
    fewer calls; legacy model.quantize_layer's rule)."""
    name: str
    W: torch.Tensor
    H: torch.Tensor
    q: object
    Hop: torch.Tensor | None = None
    group: str | None = None
    precomputed_in: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass
class Result:
    Q: torch.Tensor                     # dequantised, rotated basis, fp32 [m, n]
    s: torch.Tensor                     # row scales actually used, fp32 [m] (fp16-exact)
    states: torch.Tensor | None = None  # packed codes: tile states [m/16, n/16, nsteps] int64
    u8: torch.Tensor | None = None      # plain 8-bit: codes [m, n] uint8
    twosided: bool = False
    sec: float = 0.0
    info: dict = field(default_factory=dict)


class _Capture:
    """Wraps a quantiser's quantize() during one-sided LDLQ to record the stored form per column block (`record`: the
    same for a block quantised in a lockstep call)."""

    def __init__(self, q, m, n):
        self.q, self.m, self.n = q, m, n
        self.states = None
        self.u8 = None
        orig = q.quantize

        def quantize(Wb, b0):
            out = orig(Wb, b0)
            self.record(Wb, b0)
            return out

        q.quantize = quantize

    def record(self, Wb, b0):
        q, m, n = self.q, self.m, self.n
        st = getattr(q, "last_states", None)
        if st is not None:
            if self.states is None:
                self.states = torch.empty(m // 16, n // 16, st.shape[1], dtype=torch.int64, device=st.device)
            self.states[:, b0 // 16] = st.view(m // 16, Wb.shape[1] // 16, -1)[:, 0] if Wb.shape[1] == 16 \
                else _bad_width(Wb)
        u = getattr(q, "last_u", None)
        if u is not None:
            if self.u8 is None:
                self.u8 = torch.empty(m, n, dtype=torch.uint8, device=u.device)
            self.u8[:, b0:b0 + Wb.shape[1]] = u.to(torch.uint8)


def _bad_width(Wb):
    raise AssertionError(f"tile quantiser called on {Wb.shape[1]} columns (expected 16)")


def _row_scales(q, m):
    s = q.s
    if s.numel() != m:
        raise AssertionError(f"row scale state of shape {tuple(s.shape)} for {m} rows")
    return s.reshape(m).float().clone()


# --block-order (study arm L1; off by default): the order in which LDLQ visits the 16-column blocks of the
# packed (tile-trellis) matrices. storage = 0, 1, ... (the decided recipe); input = descending strength, strength of
# block b = sum of diag(H_in) over its 16 columns (ties: lower index first). The rounding runs on the permuted
# matrix; Q and the tile states are put back in storage order, so nothing stored changes form (every tile is its own
# tail-biting stream at its own place, SPEC 5.1). Set once per process by fitq.convert.driver main (recipe key `block_order`
# when not storage).
BLOCK_ORDERS = ("storage", "input")
BLOCK_ORDER = "storage"


def input_block_order(H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(blocks, cols) on the CPU: the 16-column blocks of input statistics H [n, n] in descending diag(H) sum (stable:
    ties keep ascending index) and the column permutation they give."""
    blocks = torch.argsort(torch.diagonal(H).reshape(-1, 16).sum(1).cpu(), descending=True, stable=True)
    return blocks, (blocks[:, None] * 16 + torch.arange(16)).flatten()


def _round_input_order(items: list[Item], damp: float, lazy: int, log) -> dict[str, Result]:
    """round_items with --block-order input: every tile-trellis item rounded on its column-permuted W and H (items
    sharing one H share one permuted copy, so stacked groups stay stacked), results back in storage order; other
    items (plain 8-bit) unchanged."""
    from fitq.convert.trellis import _TileTrellisQuantizer
    perm, hp, pit = {}, {}, []
    for it in items:
        if not isinstance(it.q, _TileTrellisQuantizer):
            pit.append(it)
            continue
        if id(it.H) not in hp:
            blocks, cols = input_block_order(it.H)
            ch = cols.to(it.H.device)
            hp[id(it.H)] = (blocks, cols, it.H[ch][:, ch])
        blocks, cols, Hp = hp[id(it.H)]
        perm[it.name] = (blocks, cols)
        pit.append(replace(it, W=it.W[:, cols.to(it.W.device)], H=Hp, precomputed_in=None))
    del hp
    out = _round_storage_order(pit, damp, lazy, log)
    del pit
    for name, (blocks, cols) in perm.items():
        inv, binv = torch.empty_like(cols), torch.empty_like(blocks)
        inv[cols] = torch.arange(cols.numel())
        binv[blocks] = torch.arange(blocks.numel())
        r = out[name]
        r.Q = r.Q[:, inv.to(r.Q.device)]
        r.states = r.states[:, binv.to(r.states.device)]
    return out


@torch.no_grad()
def round_items(items: list[Item], damp: float, lazy: int = 128, log=None, order: str | None = None
                ) -> dict[str, Result]:
    """Rounds every item: the two-sided ones (Hop given) in lockstep (one quantiser call per wavefront), then the
    one-sided ones (stacked per group when row-separable). Returns {name: Result}. order: the LDLQ block order of the
    tile-trellis items (BLOCK_ORDERS; None = BLOCK_ORDER, the --block-order of the run)."""
    order = order or BLOCK_ORDER
    if order not in BLOCK_ORDERS:
        raise ValueError(f"block order {order!r}: one of {BLOCK_ORDERS}")
    if order == "input":
        return _round_input_order(items, damp, lazy, log)
    return _round_storage_order(items, damp, lazy, log)


def _round_storage_order(items: list[Item], damp: float, lazy: int, log) -> dict[str, Result]:
    """round_items in storage order (the decided recipe)."""
    out: dict[str, Result] = {}
    two = [it for it in items if it.Hop is not None]
    # lockstep groups by canonical encoder value key (never fragile CodeChoice object identity)
    by_code: dict = {}
    for it in two:
        by_code.setdefault(_quantizer_group_key(it.q), []).append(it)
    for part in by_code.values():
        t0 = time.time()
        res = ldlq2_multi([(it.W, it.H, it.Hop, it.q, it.name, it.precomputed_in) for it in part], damp=damp)
        dt = time.time() - t0
        ntot = sum(it.W.numel() for it in part)
        for it, (Q, states, s) in zip(part, res):
            out[it.name] = Result(Q=Q, s=s, states=states, twosided=True, sec=dt * it.W.numel() / ntot)
    one = [it for it in items if it.Hop is None]
    units: list[list[Item]] = []
    for it in one:
        it_key = _quantizer_group_key(it.q)
        grp = next((u for u in units if it.group is not None and u[0].group == it.group
                    and getattr(it.q, "row_separable", False) and getattr(u[0].q, "row_separable", False)
                    and _quantizer_group_key(u[0].q) == it_key),
                   None)
        if grp is None:
            units.append([it])
        else:
            grp.append(it)
    # rows are independent given H for a row-separable quantiser: a unit of several items = one stacked matrix,
    # identical result. Units sharing the same canonical encoder value key run in lockstep: one encoder call per
    # column block over all of them to maximise GPU utilisation; the others one by one
    batches: list[list[list[Item]]] = []
    batch_by_key: dict = {}
    for u in units:
        q0 = u[0].q
        if hasattr(type(q0), "quantize_many"):
            gkey = _quantizer_group_key(q0)
            b = batch_by_key.get(gkey)
            if b is None:
                b = [u]
                batch_by_key[gkey] = b
                batches.append(b)
            else:
                b.append(u)
        else:
            batches.append([u])
    res: dict[str, Result] = {}
    for b in batches:
        t0 = time.time()
        jobs, caps = [], []
        for u in b:
            W = u[0].W if len(u) == 1 else torch.cat([it.W for it in u])
            caps.append(_Capture(u[0].q, *W.shape))
            jobs.append((W, u[0].H, u[0].q, "+".join(it.name for it in u)))
        if len(jobs) == 1:
            W, H, q, what = jobs[0]
            Qs = [ldlq(W, H, q, damp=damp, lazy=lazy, what=what)]
        else:
            cls = type(jobs[0][2])
            cap_of = {id(c.q): c for c in caps}

            def quantize_many(qs, wbs, cols):
                outs = cls.quantize_many(qs, wbs, cols)
                for q, wb, col in zip(qs, wbs, cols):
                    cap_of[id(q)].record(wb, col)
                return outs

            Qs = ldlq_multi(jobs, quantize_many, damp=damp, lazy=lazy)
        dt = time.time() - t0
        ntot = sum(j[0].numel() for j in jobs)
        for u, (W, _, q, _), cap, Q in zip(b, jobs, caps, Qs):
            m, n = W.shape
            s_all = _row_scales(q, m)
            r0 = 0
            for it in u:
                mi = it.W.shape[0]
                res[it.name] = Result(Q=Q[r0:r0 + mi], s=s_all[r0:r0 + mi],
                                      states=None if cap.states is None else cap.states[r0 // 16:(r0 + mi) // 16],
                                      u8=None if cap.u8 is None else cap.u8[r0:r0 + mi], sec=dt * mi * n / ntot)
                r0 += mi
    for u in units:   # the items' order (callers write records in it)
        for it in u:
            out[it.name] = res[it.name]
    return out
