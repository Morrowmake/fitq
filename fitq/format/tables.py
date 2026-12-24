# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lookup tables stored row by row (FITQ 2.0 int8row, packedrow): the record,
the encoders and the pure-torch CPU decoders. No rotation; one fp16 scale per row.

  int8row     u8 [R, d] (0..255, unified with plain8), q = u - 128; converter rule: scale = fp16(absmax / 127),
              q = RNE(x / scale) clamped to [-127, 127]
  packedrow   rows in any FITQ 2.0 trellis code (fq0p5..fq6), row width d a positive multiple of 32 (64 for V=16).
              Each row of d values is cut into floor(d / 256) pieces of 256 values (256 / V steps, the code's W words)
              plus a tail ring of r = d mod 256 values (r / V steps in ceil(r kS / (32 V)) words; unused coarse/fine
              pad bits are strictly zero); each piece is its own tail-biting stream, step t holds values
              V t .. V t + V - 1 of the piece, step phase = t & 3; scale = fp16(row RMS); states come from the code's
              tail-biting encoder (CUDA). Value as the packed code with s_row := fp32(scale).
Value of int8row: fp32(scale) * fp32(u - 128).
Rows whose scale underflows fp16 to 0 (row absmax below ~3.8e-6 for int8row: all-zero or near-zero rows) get
scale = 2^-14 (SCALE_FLOOR, the smallest normal fp16): their q are 0 (int8row decodes them to exactly 0) and the
format's rule (scale finite, non-zero) holds. An overflowing scale stays a hard error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

TABLE_KINDS = ("int8row", "packedrow")
PACKED_ROW_KINDS = ("packedrow",)
PIECE = 256
SCALE_FLOOR = 2.0 ** -14     # smallest normal fp16: the scale of a row whose scale underflowed to 0


@dataclass
class TableRowsTensor:
    """A table stored row by row. data: int8row u8 [R, d] (0..255); packedrow int64 states [R, d / V]
    (pieces in row order, each piece's steps in order). scale fp16 [R].
    code: packedrow only, CodeChoice.describe() of the code."""
    name: str
    kind: str
    shape: tuple
    scale: torch.Tensor
    data: torch.Tensor
    code: dict | None = None
    role: str = "embedding"
    stats: dict = field(default_factory=dict)


def pieces(d: int) -> tuple[int, int]:
    """(number of full 256-value pieces, tail ring length r) of a row of d values."""
    if d <= 0 or d % 16:
        raise ValueError(f"table row length d = {d}: must be a positive multiple of 16")
    return d // PIECE, d % PIECE


def rows_refusal(d: int, choice) -> str | None:
    """Why a table / embedding of row length d cannot be stored as `choice` ('int8row' or a CodeChoice),
    or None: int8row takes any d > 0; FITQ 2.0 packedrow requires d a positive multiple of 32 (64 for V=16)."""
    if choice == "int8row":
        return None if d > 0 else f"row length d = {d}: int8row needs d > 0"
    if isinstance(choice, str):
        return f"unsupported table kind {choice!r} (FITQ 2.0 supports 'int8row' or a CodeChoice for 'packedrow')"
    if d <= 0 or d % 32:
        return f"row length d = {d}: {getattr(choice, 'name', choice)} packedrow needs a positive multiple of 32"
    V = choice.V
    if V == 16 and (d < 64 or d % 64 != 0):
        return f"row length d = {d}: V=16 code {choice.name} packedrow requires d divisible by 64"
    r = d % PIECE
    if not r:
        return None
    if (r // V) * choice.pm.kS_c < choice.L:
        return (f"{choice.name} cannot encode a tail ring of {r} values ({(r // V) * choice.pm.kS_c} coarse bits < "
                f"state length L={choice.L})")
    if (r // V) % choice.phases:
        return (f"{choice.name} cannot encode a tail ring of {r} values ({r // V} steps): ring step count must be "
                f"a multiple of step phase period {choice.phases} (d mod 256 multiple of {V * choice.phases})")
    return None


def packed_row_kind(bits=None) -> str:
    """The FITQ 2.0 table kind for rows in any trellis code: always 'packedrow'."""
    return "packedrow"


def row_words(d: int, V: int, kS: int) -> int:
    """u32 words of one packedrow row: the full pieces' words, then ceil(tail bits / 32)."""
    nf, r = pieces(d)
    return nf * (PIECE // V) * kS // 32 + -(-(r // V) * kS // 32)


def check_packedrow_pad_bits(
    words_u32,
    d: int,
    cc=None,
    *,
    V: int | None = None,
    kS: int | None = None,
    is_split: bool | None = None,
    kS_c: int | None = None,
    f_bits: int | None = None,
    what: str | None = None,
) -> tuple[int, int]:
    """Validate that all unused tail-piece pad bits in a packedrow ``uint32 [R, rw]`` buffer are zero.

    Returns ``(coarse_bad_rows, fine_bad_rows)`` (``fine_bad_rows == 0`` for non-split codes).
    When ``what`` is provided and any pad bit is non-zero, raises ``HxFormatError``.
    """
    import numpy as np

    nf, r = pieces(d)
    if not r:
        return 0, 0
    V_e = int(cc.V if V is None else V)
    kS_e = int(cc.kS if kS is None else kS)
    split = bool(cc.pm.is_split if is_split is None else is_split)
    n_st = r // V_e
    if split:
        from fitq.format.header import split_ring_words, words_per_stream

        ks_c = int(cc.pm.kS_c if kS_c is None else kS_c)
        fb = int(cc.pm.f_bits if f_bits is None else f_bits)
        W_c, W_f = split_ring_words(n_st, ks_c, fb)
        W_full = words_per_stream(V_e, kS_e)
        rw = nf * W_full + W_c + W_f
        arr = np.asarray(words_u32, dtype="<u4").reshape(-1, rw)
        cpad = 32 * W_c - n_st * ks_c
        cbad = int(np.count_nonzero(arr[:, nf * W_full + W_c - 1] & np.uint32((1 << cpad) - 1))) if cpad else 0
        fbad = 0
        if fb == 3 and (n_st % 8 == 4):
            fbad = int(np.count_nonzero((arr[:, -2] | arr[:, -1]) & np.uint32(0xC0C0C0C0)))
        elif fb == 1 and (n_st % 8) != 0:
            rem_f = n_st % 8
            fpad_byte = (~((1 << rem_f) - 1)) & 0xFF
            fpad_mask = np.uint32(fpad_byte * 0x01010101)
            fbad = int(np.count_nonzero(arr[:, -1] & fpad_mask))
    else:
        rw = row_words(d, V_e, kS_e)
        arr = np.asarray(words_u32, dtype="<u4").reshape(-1, rw)
        pad = -(n_st * kS_e) % 32
        cbad = int(np.count_nonzero(arr[:, -1] & np.uint32((1 << pad) - 1))) if pad else 0
        fbad = 0
    del arr
    if what is not None and (cbad or fbad):
        del words_u32
        from fitq.format.header import HxFormatError

        raise HxFormatError(f"{what}: {cbad + fbad} row(s) with non-zero pad bits after the tail piece")
    return cbad, fbad


def _floor_scale(s: torch.Tensor) -> torch.Tensor:
    """s with every 0 (fp16 underflow of a near-zero or all-zero row) replaced by SCALE_FLOOR"""
    import torch
    return torch.where(s == 0, torch.full_like(s, SCALE_FLOOR), s)


def _check_scale(name: str, s: torch.Tensor):
    import torch
    bad = ~torch.isfinite(s) | (s <= 0)
    if bool(bad.any()):
        r = bad.flatten().nonzero().flatten()[:8].tolist()
        raise ValueError(f"{name}: row scale not representable in fp16 (zero or overflow) for {int(bad.sum())} "
                         f"row(s), first rows {r} (all-zero or huge rows)")


# ------------------------------------------------------------------------------------------------ encoders
def int8_rows(name: str, E: torch.Tensor, role: str = "embedding", *, need_record: bool = True, need_recon: bool = True):
    """(optional record, reconstruction fp32 [R, d]) of a table in int8 rows."""
    import torch
    from fitq.convert.quantizers import fp16_round
    with torch.no_grad():
        Ef = E.float()
        s = _floor_scale(fp16_round(Ef.abs().amax(1, keepdim=True) / 127))
        _check_scale(name, s)
        q = torch.round(Ef / s).clamp(-127, 127) + 0.0      # + 0.0: -0 -> +0, the reader's fp32(u - 128) (bit-identical)
        rec = (
            TableRowsTensor(name, "int8row", tuple(E.shape), s.view(-1).to(torch.float16).cpu(),
                            (q + 128).to(torch.uint8).cpu(), role=role)
            if need_record
            else None
        )
        return rec, (s * q if need_recon else None)


def _fq6_words(name, states):
    """Pack a batch of complete 8-bit coarse / 4-bit fine rings on their device."""
    import torch
    from fitq.format.header import HxFormatError

    if states.ndim != 2 or states.dtype != torch.int64 or states.size(1) < 4 or states.size(1) % 4:
        raise HxFormatError(f"{name}: invalid fq6 ring")
    coarse = states & 0xffffffff
    invalid = ((states >> 48) != 0) | ((coarse >> 8) != (coarse.roll(1, 1) & 0xffffff))
    if bool(invalid.any()):
        raise HxFormatError(f"{name}: out-of-range or non-tail-biting fq6 state")
    # Every fourth coarse window already contains four consecutive symbols, MSB first.
    fine = states >> 32
    planes = ((fine & 15) | ((fine & 240) << 4) | ((fine & 3840) << 8) | ((fine & 61440) << 12))
    paired = planes[:, ::2] | (planes[:, 1::2] << 4)
    return torch.cat((coarse[:, 3::4], paired), 1).to(torch.int32)


def packed_rows(
    name: str,
    E: torch.Tensor,
    code: str | None = None,
    effort: str | None = None,
    end: str | None = None,
    role: str = "embedding",
    device="cuda",
    kernel: str = "auto",
    choice=None,
    need_recon: bool = True,
    _fq6_out=None,
    return_device_states: bool = False,
):
    """(record, reconstruction fp32 [R, d] on `device`, or None when need_recon=False) of a table in a
    FITQ 2.0 trellis code (kind 'packedrow'). The tail-biting search runs on CUDA; fp16 RMS row scale.
    code None defaults to codes.default_code(4) ('fq4')."""
    import torch
    from fitq.convert.quantizers import fp16_round
    from fitq.convert.runtime.clock import packing_timer
    from fitq.format.codes import CodeChoice, default_code
    from fitq.convert.enc import pmvit
    with torch.no_grad():
        cc = choice if choice is not None else CodeChoice(code or default_code(4), effort, end, kernel)
        R, d = E.shape
        bad = rows_refusal(d, cc)
        if bad:
            raise ValueError(f"{name}: {bad}")
        nf, r = pieces(d)
        V = cc.V
        Ef = E.to(device=device, dtype=torch.float32)
        s = _floor_scale(fp16_round(Ef.pow(2).mean(1, keepdim=True).sqrt()))
        _check_scale(name, s)
        X = Ef / s
        enc = cc.pm
        if _fq6_out is not None:
            if (need_recon or cc.name != "fq6" or (cc.L, V, enc.kS_c, enc.f_bits) != (32, 4, 8, 4)
                    or _fq6_out.shape != (R, row_words(d, V, cc.kS))):
                raise ValueError(f"{name}: invalid fq6 packing request")
            states = None
        else:
            st_dev = Ef.device if return_device_states else torch.device("cpu")
            states = torch.empty(R, d // V, dtype=torch.int64, device=st_dev)
        vals = torch.empty(R, d // V, V, dtype=torch.float32, device=Ef.device) if need_recon else None
        segs = [(i * PIECE, PIECE) for i in range(nf)] + ([(nf * PIECE, r)] if r else [])
        rerun0, pmvit.TRUNC_RERUN = pmvit.TRUNC_RERUN, "pm_viterbi"
        try:
            for a, n in segs:
                Xs = X[:, a:a + n].reshape(R, n // V, V)
                bs = max(1, (2 << 30) // enc.bp_bytes_per_seq(n // V))
                for b in range(0, R, bs):
                    with packing_timer(Ef.device):
                        st = enc.encode(Xs[b:b + bs].contiguous(), True)
                    if states is None:
                        words = _fq6_words(name, st).cpu().numpy().view("<u4")
                        _fq6_out[b:b+bs, a*3//16:(a+n)*3//16] = words
                    else:
                        states[b:b + bs, a // V:(a + n) // V] = st if return_device_states else st.cpu()
                    if vals is not None:
                        vals[b:b + bs, a // V:(a + n) // V] = enc.decode(st)[..., :V]
        finally:
            pmvit.TRUNC_RERUN = rerun0
        if states is None:
            return None, s.view(-1).to(torch.float16).cpu()
        rec = TableRowsTensor(
            name, packed_row_kind(cc.bits_per_weight), (R, d), s.view(-1).to(torch.float16).cpu(),
            states, code=cc.describe(), role=role,
        )
        return rec, (vals.reshape(R, d) * s if vals is not None else None)


def _symbols_to_words_torch(sym: torch.Tensor, kS: int) -> torch.Tensor | None:
    """Bit-exact PyTorch (CPU or CUDA) coarse ring packer for common kS -> int32 [B, W] (unsigned u32 bits)."""
    import torch

    B, n = sym.shape
    W = -(-n * kS // 32)
    if B == 0 or W == 0:
        return torch.empty((B, W), dtype=torch.int32, device=sym.device)
    if kS == 7 and n % 32 == 0:
        # Seven words per group. A symbol crossing a word boundary contributes to both.
        g = sym.reshape(B, n // 32, 32)
        words = []
        for start in range(0, 224, 32):
            word = 0
            for j in range(start // 7, (start + 31) // 7 + 1):
                shift = start + 32 - (j+1)*7
                v = g[:, :, j]
                word = word | (v << shift if shift >= 0 else v >> -shift)
            words.append(word)
        return torch.stack(words, dim=2).reshape(B, W).to(torch.int32)
    if kS == 8 and (n & 3) == 0:
        g = sym.reshape(B, W, 4)
        w = (g[:, :, 0] << 24) | (g[:, :, 1] << 16) | (g[:, :, 2] << 8) | g[:, :, 3]
        return w.to(torch.int32)
    if kS == 16 and (n & 1) == 0:
        g = sym.reshape(B, W, 2)
        return ((g[:, :, 0] << 16) | g[:, :, 1]).to(torch.int32)
    if kS == 4 and (n & 7) == 0:
        g = sym.reshape(B, W, 8)
        w = (
            (g[:, :, 0] << 28) | (g[:, :, 1] << 24) | (g[:, :, 2] << 20) | (g[:, :, 3] << 16)
            | (g[:, :, 4] << 12) | (g[:, :, 5] << 8) | (g[:, :, 6] << 4) | g[:, :, 7]
        )
        return w.to(torch.int32)
    if kS == 12 and (n & 7) == 0:
        g = sym.reshape(B, n // 8, 8)
        w0 = (g[:, :, 0] << 20) | (g[:, :, 1] << 8) | (g[:, :, 2] >> 4)
        w1 = ((g[:, :, 2] & 0xF) << 28) | (g[:, :, 3] << 16) | (g[:, :, 4] << 4) | (g[:, :, 5] >> 8)
        w2 = ((g[:, :, 5] & 0xFF) << 24) | (g[:, :, 6] << 12) | g[:, :, 7]
        return torch.stack((w0, w1, w2), dim=2).reshape(B, W).to(torch.int32)
    if kS == 6 and (n & 15) == 0:
        g = sym.reshape(B, n // 16, 16)
        w0 = (g[:, :, 0] << 26) | (g[:, :, 1] << 20) | (g[:, :, 2] << 14) | (g[:, :, 3] << 8) | (g[:, :, 4] << 2) | (g[:, :, 5] >> 4)
        w1 = ((g[:, :, 5] & 0xF) << 28) | (g[:, :, 6] << 22) | (g[:, :, 7] << 16) | (g[:, :, 8] << 10) | (g[:, :, 9] << 4) | (g[:, :, 10] >> 2)
        w2 = ((g[:, :, 10] & 0x3) << 30) | (g[:, :, 11] << 24) | (g[:, :, 12] << 18) | (g[:, :, 13] << 12) | (g[:, :, 14] << 6) | g[:, :, 15]
        return torch.stack((w0, w1, w2), dim=2).reshape(B, W).to(torch.int32)
    if kS == 10 and (n & 15) == 0:
        g = sym.reshape(B, n // 16, 16)
        w0 = (g[:, :, 0] << 22) | (g[:, :, 1] << 12) | (g[:, :, 2] << 2) | (g[:, :, 3] >> 8)
        w1 = ((g[:, :, 3] & 0xFF) << 24) | (g[:, :, 4] << 14) | (g[:, :, 5] << 4) | (g[:, :, 6] >> 6)
        w2 = ((g[:, :, 6] & 0x3F) << 26) | (g[:, :, 7] << 16) | (g[:, :, 8] << 6) | (g[:, :, 9] >> 4)
        w3 = ((g[:, :, 9] & 0xF) << 28) | (g[:, :, 10] << 18) | (g[:, :, 11] << 8) | (g[:, :, 12] >> 2)
        w4 = ((g[:, :, 12] & 0x3) << 30) | (g[:, :, 13] << 20) | (g[:, :, 14] << 10) | g[:, :, 15]
        return torch.stack((w0, w1, w2, w3, w4), dim=2).reshape(B, W).to(torch.int32)
    return None


def _invalid_pack(bits, status):
    if status is None:
        return bool(bits)
    status.bitwise_or_(bits.to(status.dtype))
    return False


def _pack_fine_words_torch(fp: torch.Tensor, f_bits: int, status=None) -> torch.Tensor | None:
    """Bit-exact PyTorch (CPU or CUDA) planar fine packer: fp int64 [B, n_steps] -> int32 [B, W_f] (or None on bad bits)."""
    import torch

    B, n_steps = fp.shape
    lim = (1 << f_bits) - 1
    bad_mask = (~(lim | (lim << 4) | (lim << 8) | (lim << 12))) & 0xFFFFFFFF
    if _invalid_pack((fp & bad_mask).any(), status):
        return None
    if status is not None:
        fp = fp & ~bad_mask
    fw = (fp & 0xF) | ((fp & 0xF0) << 4) | ((fp & 0xF00) << 8) | ((fp & 0xF000) << 12)
    if f_bits == 1:
        ng, rem = divmod(n_steps, 8)
        W_f = ng + (1 if rem else 0)
        out = torch.zeros((B, W_f), dtype=torch.int64, device=fp.device)
        if ng:
            g = fw[:, :8 * ng].reshape(B, ng, 8)
            acc = g[:, :, 0]
            for s in range(1, 8):
                acc = acc | (g[:, :, s] << s)
            out[:, :ng] = acc
        if rem:
            h = fw[:, 8 * ng:]
            out[:, ng] = h[:, 0] | (h[:, 1] << 1) | (h[:, 2] << 2) | (h[:, 3] << 3)
        return out.to(torch.int32)
    if f_bits == 2:
        g = fw.reshape(B, n_steps // 4, 4)
        return (g[:, :, 0] | (g[:, :, 1] << 2) | (g[:, :, 2] << 4) | (g[:, :, 3] << 6)).to(torch.int32)
    if f_bits == 4:
        g = fw.reshape(B, n_steps // 2, 2)
        return (g[:, :, 0] | (g[:, :, 1] << 4)).to(torch.int32)
    if f_bits == 3:
        ng, rem = divmod(n_steps, 8)
        W_f = 3 * ng + (2 if rem else 0)
        out = torch.empty((B, W_f), dtype=torch.int64, device=fp.device)
        if ng:
            g = fw[:, :8 * ng].reshape(B, ng, 8)
            u0 = g[:, :, 0] | (g[:, :, 1] << 3) | ((g[:, :, 6] & 0x03030303) << 6)
            u1 = (g[:, :, 2] | (g[:, :, 3] << 3)
                  | ((g[:, :, 6] & 0x04040404) << 4) | ((g[:, :, 7] & 0x01010101) << 7))
            u2 = g[:, :, 4] | (g[:, :, 5] << 3) | ((g[:, :, 7] & 0x06060606) << 5)
            out[:, :3 * ng] = torch.stack((u0, u1, u2), dim=2).reshape(B, 3 * ng)
        if rem:
            h = fw[:, 8 * ng:]
            out[:, 3 * ng + 0] = h[:, 0] | (h[:, 1] << 3)
            out[:, 3 * ng + 1] = h[:, 2] | (h[:, 3] << 3)
        return out.to(torch.int32)
    return None


def _pack_ring_torch(st: torch.Tensor, L: int, kS: int, status=None) -> torch.Tensor | None:
    """Validate tail-biting ring and pack coarse words on ``st.device``; returns None to fall back to CPU."""
    import torch

    n = int(st.shape[1])
    if L >= 63 or n * kS < L:
        return None
    mS = (1 << kS) - 1
    mH = (1 << max(L - kS, 0)) - 1
    if _invalid_pack(((st < 0) | ((st >> L) != 0) | ((st >> kS) != (torch.roll(st, 1, dims=1) & mH))).any(), status):
        return None
    return _symbols_to_words_torch(st & mS, kS)


def _pack_rows_torch(states: torch.Tensor, cc, R: int, d: int, *, status=None):
    """Bit-exact device packer for packedrow states [R, d/V] -> np.uint32 [R, rw], or None to fall back to CPU."""
    import numpy as np
    import torch

    if states.dtype != torch.int64 or tuple(states.shape) != (R, d // cc.V):
        return None
    nf, r = pieces(d)
    ns = 256 // cc.V
    parts_i32: list[torch.Tensor] = []
    if cc.pm.is_split:
        if _invalid_pack(((states < 0) | ((states >> 48) != 0)).any(), status):
            return None
        kS_c, f_bits = int(cc.pm.kS_c), int(cc.pm.f_bits)

        def _pack_seg_split(seg: torch.Tensor) -> torch.Tensor | None:
            wc = _pack_ring_torch(seg & 0xFFFFFFFF, cc.L, kS_c, status)
            if wc is None:
                return None
            wf = _pack_fine_words_torch((seg >> 32) & 0xFFFF, f_bits, status)
            if wf is None:
                return None
            return torch.cat((wc, wf), dim=1)

        if nf:
            pw = _pack_seg_split(states[:, :nf * ns].reshape(R * nf, ns))
            if pw is None:
                return None
            parts_i32.append(pw.reshape(R, nf * pw.shape[1]))
        if r:
            tw = _pack_seg_split(states[:, nf * ns:].contiguous())
            if tw is None:
                return None
            parts_i32.append(tw)
    else:
        if nf:
            pw = _pack_ring_torch(states[:, :nf * ns].reshape(R * nf, ns), cc.L, cc.kS, status)
            if pw is None:
                return None
            parts_i32.append(pw.reshape(R, nf * pw.shape[1]))
        if r:
            tw = _pack_ring_torch(states[:, nf * ns:].contiguous(), cc.L, cc.kS, status)
            if tw is None:
                return None
            parts_i32.append(tw)
    out_i32 = parts_i32[0] if len(parts_i32) == 1 else torch.cat(parts_i32, dim=1)
    if status is not None:
        # Speculative words must stay private until the caller checks status.
        return out_i32
    return np.ascontiguousarray(out_i32.contiguous().cpu().numpy()).view(np.uint32)


def _default_table_chunk_rows(d: int, device) -> int:
    """Choose bounded row chunk size: 32 MiB on CPU/MPS; up to 128 MiB (<= 8% free VRAM) on CUDA."""
    import torch

    budget_b = 32 << 20
    max_rows = 65536
    try:
        dev_obj = torch.device(device)
        if dev_obj.type == "cuda" and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(dev_obj)
            budget_b = max(32 << 20, min(128 << 20, int(free_b) // 12))
            max_rows = 262144
    except Exception:
        pass
    raw_rows = max(128, min(max_rows, budget_b // max(1, d * 4)))
    return max(128, (raw_rows // 128) * 128)


def encode_table_streamed(
    name: str,
    shape: tuple[int, int],
    read_rows,
    choice,
    *,
    role: str = "table",
    device="cuda",
    chunk_rows: int | None = None,
    prepack: bool = False,
    names=None,
):
    """Encode a 2-D host-side table in bounded row chunks (bit-exact with full-tensor encoding, <=32 MiB peak VRAM).

    ``read_rows(r0, r1)`` returns a CPU ``torch.Tensor`` of shape ``[r1 - r0, d]``.
    When ``prepack=True``, completed row chunks are immediately bit-packed into compact wire-format
    ``streams``/``u8`` + ``scale`` buffers and returned as a validated ``PrepackedRecord`` without
    materializing full-table ``int64`` states in host RAM (~4x lower host RAM for 4-bit V=4 tables).
    """
    import numpy as np
    import torch
    from fitq.format.codes import CodeChoice

    R, d = int(shape[0]), int(shape[1])
    if chunk_rows is None:
        chunk_rows = _default_table_chunk_rows(d, device)

    if prepack:
        from fitq.format.header import (
            NAMES_01,
            _check_little_endian,
            _code_fields,
            check_and_pack_rows,
            check_and_pack_split_rows,
        )
        from fitq.format.writer import PrepackedRecord, _check_prepacked_meta, _parts_sha256

        _check_little_endian()
        file_names = NAMES_01 if names is None else names
        scales = torch.empty(R, dtype=torch.float16)
        if isinstance(choice, CodeChoice):
            bad = rows_refusal(d, choice)
            if bad:
                raise ValueError(f"{name}: {bad}")
            kind = packed_row_kind(choice.bits_per_weight)
            code_desc = choice.describe()
            cc, ce = _code_fields(name, code_desc)
            rw = row_words(d, cc.V, cc.kS)
            streams_u32 = np.empty((R, rw), dtype=np.uint32)
            use_dev_pack = (torch.device(device).type == "cuda")
            with torch.no_grad():
                for r0 in range(0, R, chunk_rows):
                    r1 = min(R, r0 + chunk_rows)
                    chunk = read_rows(r0, r1)
                    sub, _ = packed_rows(
                        name, chunk, role=role, device=device, choice=choice,
                        need_recon=False, return_device_states=use_dev_pack,
                    )
                    n_r = r1 - r0
                    packed_w = _pack_rows_torch(sub.data, cc, n_r, d) if use_dev_pack else None
                    if packed_w is None:
                        st_cpu = sub.data.cpu()
                        packed_w = (
                            check_and_pack_split_rows(name, st_cpu, cc, n_r, d)
                            if cc.pm.is_split
                            else check_and_pack_rows(name, st_cpu, cc.L, cc.kS, cc.V, n_r, d)
                        )
                    streams_u32[r0:r1] = packed_w
                    scales[r0:r1].copy_(sub.scale)
                    del chunk, sub, packed_w
            entry = dict(kind=kind, shape=[R, d], layer=file_names.layer_of(name), role=role, **ce)
            scale_u8 = scales.view(torch.uint8).reshape(-1)
            streams_u8_np = streams_u32.view(np.uint8).reshape(-1)
            sha = _parts_sha256({"scale": scale_u8.numpy(), "streams": streams_u8_np})
            rec = PrepackedRecord(
                name=name,
                entry=entry,
                parts={"scale": scale_u8, "streams": torch.from_numpy(streams_u8_np)},
                sha256=sha,
                record_name=name,
                names_meta=file_names.meta(),
            )
            _check_prepacked_meta(rec, file_names)
            return rec
        if choice == "int8row":
            data_buf = torch.empty((R, d), dtype=torch.uint8)
            with torch.no_grad():
                for r0 in range(0, R, chunk_rows):
                    r1 = min(R, r0 + chunk_rows)
                    chunk = read_rows(r0, r1)
                    sub, _ = int8_rows(name, chunk.to(device), role=role, need_recon=False)
                    scales[r0:r1].copy_(sub.scale)
                    data_buf[r0:r1].copy_(sub.data)
                    del chunk, sub
            entry = dict(kind="int8row", shape=[R, d], layer=file_names.layer_of(name), role=role)
            scale_u8 = scales.view(torch.uint8).reshape(-1)
            data_u8 = data_buf.reshape(-1)
            sha = _parts_sha256({"scale": scale_u8.numpy(), "u8": data_u8.numpy()})
            rec = PrepackedRecord(
                name=name,
                entry=entry,
                parts={"scale": scale_u8, "u8": data_u8},
                sha256=sha,
                record_name=name,
                names_meta=file_names.meta(),
            )
            _check_prepacked_meta(rec, file_names)
            return rec
        raise ValueError(f"{name}: unsupported table encoding choice {choice!r}")

    scales = torch.empty(R, dtype=torch.float16)
    if isinstance(choice, CodeChoice):
        bad = rows_refusal(d, choice)
        if bad:
            raise ValueError(f"{name}: {bad}")
        kind = packed_row_kind(choice.bits_per_weight)
        data = torch.empty(R, d // choice.V, dtype=torch.int64)
        code_desc = choice.describe()
    elif choice == "int8row":
        kind = "int8row"
        data = torch.empty(R, d, dtype=torch.uint8)
        code_desc = None
    else:
        raise ValueError(f"{name}: unsupported table encoding choice {choice!r}")

    with torch.no_grad():
        for r0 in range(0, R, chunk_rows):
            r1 = min(R, r0 + chunk_rows)
            chunk = read_rows(r0, r1)
            if isinstance(choice, CodeChoice):
                sub, _ = packed_rows(name, chunk, role=role, device=device, choice=choice, need_recon=False)
            else:
                sub, _ = int8_rows(name, chunk.to(device), role=role, need_recon=False)
            scales[r0:r1].copy_(sub.scale)
            data[r0:r1].copy_(sub.data)
            del chunk, sub
    return TableRowsTensor(name, kind, (R, d), scales, data, code=code_desc, role=role)


def table_packed_row_bytes(d: int, choice) -> tuple[str, int]:
    """Return ``(data_part_key, bytes_per_row)`` for a 2-D table encoded as ``choice`` ('int8row' or CodeChoice)."""
    from fitq.format.codes import CodeChoice

    if isinstance(choice, CodeChoice):
        bad = rows_refusal(d, choice)
        if bad:
            raise ValueError(f"packedrow d={d}: {bad}")
        return "streams", row_words(d, choice.V, choice.kS) * 4
    if choice == "int8row":
        return "u8", int(d)
    raise ValueError(f"unsupported table encoding choice {choice!r}")


def _write_at_offset(fd: int, data: memoryview, offset: int) -> None:
    import os

    if hasattr(os, "pwrite"):
        off = offset
        mv = data
        while len(mv):
            n = os.pwrite(fd, mv, off)
            if n <= 0:
                raise OSError("short table write")
            mv, off = mv[n:], off + n
    else:
        os.lseek(fd, offset, os.SEEK_SET)
        mv = data
        while len(mv):
            n = os.write(fd, mv)
            if n <= 0:
                raise OSError("short table write")
            mv = mv[n:]


def encode_table_stripe_to_files(
    name: str,
    shape: tuple[int, int],
    r0: int,
    r1: int,
    read_rows,
    choice,
    *,
    scale_path,
    data_path,
    role: str = "table",
    device="cuda",
    chunk_rows: int | None = None,
    stripe_hashes=None,
    offsets=(0, 0),
) -> tuple[int, int]:
    """Encode row stripe ``[r0, r1)`` of a 2-D table directly into pre-allocated ``scale_path`` and ``data_path``.

    Uses bounded host RAM (<= ~256 MiB) and is safe for concurrent disjoint-stripe multi-GPU ``pwrite``.
    Returns ``(n_scale_bytes, n_data_bytes)`` written.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import torch
    from fitq.format.codes import CodeChoice
    from fitq.format.header import (
        _check_little_endian,
        _code_fields,
        check_and_pack_rows,
        check_and_pack_split_rows,
    )

    _check_little_endian()
    R, d = int(shape[0]), int(shape[1])
    if not (0 <= r0 <= r1 <= R):
        raise ValueError(f"{name}: invalid stripe [{r0}, {r1}) for R={R}")
    if chunk_rows is None:
        chunk_rows = _default_table_chunk_rows(d, device)
    data_key, row_b = table_packed_row_bytes(d, choice)
    is_code = isinstance(choice, CodeChoice)
    cc = _code_fields(name, choice.describe())[0] if is_code else None
    use_dev_pack = is_code and (torch.device(device).type == "cuda")

    chunks = [(c0, min(r1, c0 + chunk_rows)) for c0 in range(r0, r1, chunk_rows)]
    prefetch_fn = getattr(read_rows, "prefetch_cpu", None)
    to_chunk_fn = getattr(read_rows, "to_chunk", None)
    use_prefetch = bool(len(chunks) > 1 and callable(prefetch_fn) and callable(to_chunk_fn))
    use_async_write = len(chunks) > 1

    s_fd = os.open(str(scale_path), os.O_RDWR)
    d_fd = os.open(str(data_path), os.O_RDWR)
    try:
        def _hash_and_write(c0_w: int, scale_u8, data_u8) -> None:
            if stripe_hashes is not None:
                stripe_hashes[0].update(scale_u8)
                stripe_hashes[1].update(data_u8)
            _write_at_offset(s_fd, memoryview(scale_u8), offsets[0] + c0_w * 2)
            _write_at_offset(d_fd, memoryview(data_u8), offsets[1] + c0_w * row_b)

        wpool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fitq-tbl-write") if use_async_write else None
        rpool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fitq-tbl-read") if use_prefetch else None
        write_fut = None
        read_fut = None
        try:
            with torch.no_grad():
                if rpool is not None and chunks:
                    read_fut = rpool.submit(prefetch_fn, chunks[0][0], chunks[0][1])
                for idx, (c0, c1) in enumerate(chunks):
                    n_r = c1 - c0
                    if rpool is not None:
                        raw_in = read_fut.result()
                        read_fut = (
                            rpool.submit(prefetch_fn, chunks[idx + 1][0], chunks[idx + 1][1])
                            if idx + 1 < len(chunks) else None
                        )
                        chunk = to_chunk_fn(raw_in)
                        del raw_in
                    else:
                        chunk = read_rows(c0, c1)
                    if is_code:
                        sub, _ = packed_rows(
                            name, chunk, role=role, device=device, choice=choice,
                            need_recon=False, return_device_states=use_dev_pack,
                        )
                        packed_w = _pack_rows_torch(sub.data, cc, n_r, d) if use_dev_pack else None
                        if packed_w is None:
                            st_cpu = sub.data.cpu()
                            packed_w = (
                                check_and_pack_split_rows(name, st_cpu, cc, n_r, d)
                                if cc.pm.is_split
                                else check_and_pack_rows(name, st_cpu, cc.L, cc.kS, cc.V, n_r, d)
                            )
                        data_u8 = np.ascontiguousarray(packed_w, dtype=np.uint32).view(np.uint8).reshape(-1)
                    else:
                        sub, _ = int8_rows(name, chunk.to(device), role=role, need_recon=False)
                        data_u8 = sub.data.contiguous().cpu().numpy().reshape(-1)
                    scale_u8 = sub.scale.contiguous().view(torch.uint8).reshape(-1).numpy()
                    if scale_u8.nbytes != n_r * 2 or data_u8.nbytes != n_r * row_b:
                        raise ValueError(f"{name}: encoded row chunk has the wrong byte count")
                    del chunk, sub
                    if wpool is not None:
                        if write_fut is not None:
                            write_fut.result()
                        write_fut = wpool.submit(_hash_and_write, c0, scale_u8, data_u8)
                    else:
                        _hash_and_write(c0, scale_u8, data_u8)
                    del scale_u8, data_u8
                if write_fut is not None:
                    write_fut.result()
                    write_fut = None
        finally:
            if wpool is not None:
                wpool.shutdown(wait=True)
            if rpool is not None:
                rpool.shutdown(wait=True)
        if stripe_hashes is not None:
            os.fsync(s_fd)
            os.fsync(d_fd)
    finally:
        os.close(s_fd)
        os.close(d_fd)
    return (r1 - r0) * 2, (r1 - r0) * row_b


def finalize_disk_table_record(
    name: str,
    shape: tuple[int, int],
    choice,
    *,
    scale_path,
    data_path,
    role: str = "table",
    names=None,
    verified_digest=None,
):
    """Build and SHA-256 validate a ``PrepackedRecord`` backed by ``DiskPartRef`` files (<= 64 MiB RAM)."""
    from pathlib import Path
    from fitq.format.codes import CodeChoice
    from fitq.format.header import NAMES_01, _check_little_endian, _code_fields
    from fitq.format.writer import DiskPartRef, PrepackedRecord, _check_prepacked_meta, _parts_sha256

    _check_little_endian()
    R, d = int(shape[0]), int(shape[1])
    file_names = NAMES_01 if names is None else names
    data_key, row_b = table_packed_row_bytes(d, choice)
    s_p, d_p = Path(scale_path), Path(data_path)
    want_s, want_d = R * 2, R * row_b
    if not s_p.is_file() or s_p.stat().st_size != want_s:
        raise ValueError(f"{name}: scale file {s_p} size mismatch (want {want_s})")
    if not d_p.is_file() or d_p.stat().st_size != want_d:
        raise ValueError(f"{name}: data file {d_p} size mismatch (want {want_d})")
    if isinstance(choice, CodeChoice):
        kind = packed_row_kind(choice.bits_per_weight)
        _, ce = _code_fields(name, choice.describe())
        entry = dict(kind=kind, shape=[R, d], layer=file_names.layer_of(name), role=role, **ce)
    elif choice == "int8row":
        entry = dict(kind="int8row", shape=[R, d], layer=file_names.layer_of(name), role=role)
    else:
        raise ValueError(f"{name}: unsupported table encoding choice {choice!r}")
    parts = {
        "scale": DiskPartRef(str(s_p), want_s),
        data_key: DiskPartRef(str(d_p), want_d),
    }
    sha = verified_digest() if verified_digest is not None else _parts_sha256(parts)
    rec = PrepackedRecord(
        name=name,
        entry=entry,
        parts=parts,
        sha256=sha,
        record_name=name,
        names_meta=file_names.meta(),
    )
    _check_prepacked_meta(rec, file_names)
    return rec


def rows_values(rec: TableRowsTensor) -> torch.Tensor:
    """fp32 [R, d] values of a table record (on CPU)."""
    import torch
    s = rec.scale.float()[:, None]
    if rec.kind == "int8row":
        return s * (rec.data.long() - 128).float()
    if rec.kind != "packedrow":
        raise ValueError(f"{rec.name}: unsupported table kind {rec.kind!r} (FITQ 2.0 supports 'int8row' and 'packedrow')")
    from fitq.format.codes import choice_of_record
    cc = choice_of_record(rec.code)
    q = packed_row_qvalues(cc, rec.data, rec.shape[1])
    c32, u32 = torch.tensor(cc.centre, dtype=torch.float32), torch.tensor(cc.unit, dtype=torch.float32)
    return ((q.float() - c32) * u32) * s


# ------------------------------------------------------------------------------------------------ CPU decoders
def piece_split(x: torch.Tensor, d: int, per_value: float):
    """Split the last dim of x (d * per_value entries per row) into (full pieces [R, nf, 256 * per_value], tail
    [R, r * per_value])."""
    nf, r = pieces(d)
    a = int(nf * PIECE * per_value)
    return x[:, :a].reshape(x.shape[0], nf, int(PIECE * per_value)), x[:, a:]


def packed_row_qvalues(cc, states: torch.Tensor, d: int) -> torch.Tensor:
    """u8 values q [R, d] (int64) of packedrow states [R, d / V] (CodeChoice.qbytes_cpu per piece: phase
    = step index within the piece)."""
    import torch
    R = states.shape[0]
    full, tail = piece_split(states, d, 1 / cc.V)
    out = [cc.qbytes_cpu(full).reshape(R, -1)] if full.shape[1] else []
    if tail.shape[1]:
        out.append(cc.qbytes_cpu(tail).reshape(R, -1))
    return torch.cat(out, 1)
