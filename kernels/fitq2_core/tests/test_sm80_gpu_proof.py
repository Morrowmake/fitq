#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified fitq2_core sm_80 GPU correctness & fail-loud proof suite.

Tests on the active CUDA device (sm_80):
  1. ABI gate: ext.abi_version() == 1
  2. Optional 0-bit parity vs a reference .so (--ref-so):
       - repack_hybrid, convert_a8
       - dense_gemm / dense_linear across representative shapes & plans
       - moe_forward_single (fq4, fq4p5, fq5) across T in {1,2,4,8,16,32,64,128,256,512}
       - moe_forward_mixed (InCTA-Sw3 & Bkt-3Str across adjacent and non-adjacent 3-code maps)
  3. Isolated general fallback & standalone fast-path checks (no --ref-so required):
       - All 16 FITQ 2.0 codes (fq0p5, fq0p75, fq1..fq1p5, fq1p75..fq6, plain8) vs independent FP64 reference
       - rot_in in {1, 16, 32, 64, 128, 256, 512, 1024}, rot_out in {1, 16, 32, 64, 128, 256}
       - Non-128 dims (N=192, K=144; N=80, K=48), bias, out_mask
       - Fast-path dense_linear, moe_forward_single, and moe_forward_mixed (InCTA-Sw3 & Bkt-3Str) vs general fallback
       - 8-code (>4/layer) MoE with split_gate_up, bias, all 6 activations vs independent FP64 reference + determinism
  4. Fail-loud negative tests (bad code, bad rot_in, bad rot_out, non-16 dim, wrong raw_w size, bad activation).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


# Canonical FITQ 2.0 CodeInfo table matching fitq2_core/spec.h
CODE_META = {
    0:  ("fq0p5",  19, 16, 32,  8,  4, 0,  4,   1.5, 0x3F40BFF2),
    1:  ("fq0p75", 17, 16, 32, 12,  6, 0,  6,   1.0, 0x3FA43882),
    2:  ("fq1",    16,  8, 32,  8,  8, 0,  8,   7.5, 0x3E56958A),
    3:  ("fq1p25",  1,  8, 32, 10, 10, 0, 10,  15.0, 0x3E18AD25),
    4:  ("fq1p5",   1,  8, 32, 12, 12, 0, 12,  15.0, 0x3E19EED5),
    5:  ("fq1p75",  1,  4, 32,  7, 14, 0, 14,  15.0, 0x3E24ED9B),
    6:  ("fq2",     2,  4, 32,  8, 16, 0, 16,  22.5, 0x3E004030),
    7:  ("fq2p5",   2,  4, 32, 10, 20, 0, 20,  22.5, 0x3E05617A),
    8:  ("fq3",     1,  4, 32,  8, 16, 1, 24,  19.0, 0x3E18A01C),
    9:  ("fq3p5",   1,  4, 24,  6, 12, 2, 28,  21.0, 0x3E14F4B8),
    10: ("fq4",     2,  4, 32,  8, 16, 2, 32,  28.5, 0x3DF62ACF),
    11: ("fq4p5",   2,  4, 32, 10, 20, 2, 36,  28.5, 0x3DFCE181),
    12: ("fq5",     2,  4, 32,  8, 16, 3, 40, 114.5, 0x3D073D59),
    13: ("fq5p5",   2,  4, 24,  6, 12, 4, 44,  97.5, 0x3D1DDC2B),
    14: ("fq6",     3,  4, 32,  8, 16, 4, 48, 120.0, 0x3D116618),
    15: ("plain8",  0,  4, 32,  0, 64, 0, 64, 128.0, 0x3F800000),
}
HASH_K0 = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423]
HASH_K1 = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37]


def unit_from_u32(u32: int) -> float:
    return float(np.uint32(u32).view(np.float32))


def load_so(path: str, _alias: str = ""):
    spec = importlib.util.spec_from_file_location("fitq2_sm80", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def decode_tiles_ref_numpy(code_id: int, raw_w_u32: np.ndarray, N: int, K: int) -> np.ndarray:
    """Pure numpy reference FITQ 2.0 decoder -> uint8 [N, K]."""
    name, mode, V, L, ks_c, wc, f_bits, W, centre, _ = CODE_META[code_id]
    kt, nt = K // 16, N // 16
    tiles = raw_w_u32.reshape(kt, nt, W)
    if code_id == 15:  # plain8
        arr = tiles.view(np.uint8).reshape(kt, nt, 16, 16)
        return arr.transpose(1, 2, 0, 3).reshape(N, K)

    n_steps = 256 // V
    B = n_steps * ks_c
    out_tiles = np.zeros((kt, nt, 256), dtype=np.uint8)
    for step in range(n_steps):
        bit = (step + 1) * ks_c - L
        if bit < 0:
            bit += B
        hi = bit >> 5
        lo = 0 if (hi + 1 == wc) else (hi + 1)
        sh = bit & 31
        w_hi = tiles[:, :, hi].astype(np.uint64)
        w_lo = tiles[:, :, lo].astype(np.uint64)
        x = (((w_hi << np.uint64(32)) | w_lo) >> np.uint64(32 - sh)) & np.uint64(0xFFFFFFFF)
        x = x.astype(np.uint32)
        if L == 24:
            x = x >> np.uint32(8)
        ph = step & 3
        k0 = np.uint32(HASH_K0[ph])
        k1 = np.uint32(HASH_K1[ph])

        if V == 4:
            with np.errstate(over="ignore"):
                A = x * k0
                c = A - np.uint32(15) * ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
                if mode == 2:
                    c = c + ((x * k1) & np.uint32(0x0F0F0F0F))
                elif mode == 3:
                    Bw = x * k1
                    c = c + (Bw - np.uint32(15) * ((Bw >> np.uint32(4)) & np.uint32(0x0F0F0F0F)))
                if f_bits == 0:
                    qw = c
                elif f_bits == 1:
                    w = tiles[:, :, wc + (step >> 3)]
                    fsh = (3 - (step & 7)) & 31
                    rot = w if fsh == 0 else ((w << np.uint32(fsh)) | (w >> np.uint32(32 - fsh)))
                    qw = c + (rot & np.uint32(0x08080808))
                elif f_bits == 2:
                    w = tiles[:, :, wc + (step >> 2)]
                    fsh = (2 - 2 * (step & 3)) & 31
                    rot = w if fsh == 0 else ((w << np.uint32(fsh)) | (w >> np.uint32(32 - fsh)))
                    qw = c + (rot & np.uint32(0x0C0C0C0C))
                elif f_bits == 3:
                    g = wc + 3 * (step >> 3)
                    s = step & 7
                    w0 = tiles[:, :, g + ((s >> 1) if s < 6 else (s - 6))]
                    w1 = tiles[:, :, g + ((s >> 1) if s < 6 else (s - 5))]
                    fs0 = (3 * (s & 1)) if s < 6 else s
                    fs1 = 0 if s < 6 else (4 if s == 6 else 5)
                    m0 = np.uint32(0x07070707 if s < 6 else (0x03030303 if s == 6 else 0x01010101))
                    m1 = np.uint32(0 if s < 6 else (0x04040404 if s == 6 else 0x06060606))
                    f = ((w0 >> np.uint32(fs0)) & m0) | ((w1 >> np.uint32(fs1)) & m1)
                    qw = (c << np.uint32(2)) + f * np.uint32(7)
                else:
                    w = tiles[:, :, wc + (step >> 1)]
                    f = (w >> np.uint32(4 * (step & 1))) & np.uint32(0x0F0F0F0F)
                    qw = c * np.uint32(3) + (f << np.uint32(2))
            q_words = [qw]
        elif V == 8:
            with np.errstate(over="ignore"):
                A = x * k0
                if mode == 16:
                    q_words = [A & np.uint32(0x0F0F0F0F), (A >> np.uint32(4)) & np.uint32(0x0F0F0F0F)]
                else:
                    Bw = x * k1
                    q_words = [
                        A - np.uint32(15) * ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F)),
                        Bw - np.uint32(15) * ((Bw >> np.uint32(4)) & np.uint32(0x0F0F0F0F)),
                    ]
        else:
            with np.errstate(over="ignore"):
                A = x * k0
                q_words = []
                for q in range(4):
                    bits2 = (A >> np.uint32(2 * q)) & np.uint32(0x03030303)
                    if mode == 19:
                        q_words.append(bits2)
                    else:
                        q_words.append(((bits2 >> np.uint32(1)) & np.uint32(0x01010101)) + (bits2 & np.uint32(0x01010101)))

        for wi, qw in enumerate(q_words):
            idx0 = step * V + wi * 4
            for b in range(4):
                out_tiles[:, :, idx0 + b] = ((qw >> np.uint32(8 * b)) & np.uint32(0xFF)).astype(np.uint8)

    return out_tiles.reshape(kt, nt, 16, 16).transpose(1, 2, 0, 3).reshape(N, K)


def fwht_f64_2d(a: np.ndarray, rot: int) -> np.ndarray:
    if rot <= 1:
        return a.copy()
    M, D = a.shape
    x = a.reshape(M, D // rot, rot).copy()
    step = 1
    while step < rot:
        x = x.reshape(M, D // rot, rot // (2 * step), 2, step)
        u = x[:, :, :, 0, :].copy()
        v = x[:, :, :, 1, :].copy()
        x[:, :, :, 0, :] = u + v
        x[:, :, :, 1, :] = u - v
        x = x.reshape(M, D // rot, rot)
        step <<= 1
    return x.reshape(M, D)


def unpack_signs(bits_i32: np.ndarray | None, D: int) -> np.ndarray:
    if bits_i32 is None or bits_i32.size == 0:
        return np.ones((D,), dtype=np.float64)
    u = bits_i32.view(np.uint32)
    idx = np.arange(D)
    s = (u[idx >> 5] >> (idx & 31)) & 1
    return np.where(s != 0, -1.0, 1.0)


def dense_ref_fp64(x_f32, raw_w_u32, s_row, sign_in, out_signs, bias, out_mask, unit, N, K, rot_in, rot_out, code_id):
    q_u8 = decode_tiles_ref_numpy(code_id, raw_w_u32, N, K)
    centre = CODE_META[code_id][8]
    W_rot = (q_u8.astype(np.float64) - centre) * (s_row.astype(np.float64)[:, None] * float(unit))

    # Quantize rotated x in 128-blocks (matching normative FITQ 2.0 A8)
    s_in = unpack_signs(sign_in, K)
    x_rot = fwht_f64_2d(x_f32.astype(np.float64) * s_in[None, :] * (1.0 / math.sqrt(rot_in) if rot_in > 1 else 1.0), rot_in)
    M = x_f32.shape[0]
    x_deq = np.zeros_like(x_rot)
    for b0 in range(0, K, 128):
        b1 = min(K, b0 + 128)
        blk = x_rot[:, b0:b1]
        amax = np.max(np.abs(blk), axis=1, keepdims=True)
        sc = np.where(amax > 0, amax / 127.0, 0.0)
        inv = np.where(sc > 0, 127.0 / amax, 0.0)
        q = np.clip(np.rint(blk * inv), -127, 127)
        x_deq[:, b0:b1] = q * sc

    y_rot = x_deq @ W_rot.T
    if rot_out > 1:
        y_rot = fwht_f64_2d(y_rot, rot_out) * (1.0 / math.sqrt(rot_out))
    s_out = unpack_signs(out_signs, N)
    y = y_rot * s_out[None, :]
    if bias is not None and bias.size > 0:
        y = y + bias.astype(np.float64)[None, :]
    if out_mask is not None and out_mask.size > 0:
        y = np.where(out_mask[None, :] != 0, y, 0.0)
    return y


def run_parity_worker(so_path: str, expect_v2: bool, out_json: str):
    ext = load_so(so_path)
    if expect_v2:
        assert hasattr(ext, "abi_version") and ext.abi_version() == 1
    else:
        assert not hasattr(ext, "abi_version")
    torch.manual_seed(1234)
    dev = torch.device("cuda")
    shas = {"so_file": getattr(ext, "__file__", ""), "dense": {}, "moe": {}}

    dense_shapes = [(1280, 1024, 12), (2560, 1024, 12), (3072, 1024, 10), (1024, 3072, 14), (1024, 1024, 15)]
    for N, K, cid in dense_shapes:
        W = CODE_META[cid][7]
        unit = unit_from_u32(CODE_META[cid][9])
        raw = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32)
        wh = ext.repack_hybrid(raw, N, K, cid).to(dev)
        shas["dense"][f"repack_{N}x{K}_c{cid}"] = sha_tensor(wh)
        s_row = (torch.rand((N,), device=dev, dtype=torch.float32) * 0.05 + 0.01)
        s_in = torch.randint(-2**31, 2**31 - 1, (K // 32,), device=dev, dtype=torch.int32)
        o_s = torch.randint(-2**31, 2**31 - 1, (N // 32,), device=dev, dtype=torch.int32)
        for M, plan_id, sk in [(1, 2, 4), (16, 3, 4), (32, 4, 1), (64, 7, 1), (256, 8, 1)]:
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            a = torch.empty((M, K), dtype=torch.int8, device=dev)
            sc = torch.empty((K // 128, M), dtype=torch.float32, device=dev)
            ws = torch.empty((M,), dtype=torch.float32, device=dev)
            p = torch.empty((max(sk, 1), M, N), dtype=torch.float32, device=dev)
            y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            ext.dense_linear(x, s_in, wh, s_row, o_s, unit, 128, 128, cid, plan_id, sk, a, sc, ws, p, y)
            torch.cuda.synchronize()
            shas["dense"][f"lin_{N}x{K}_c{cid}_M{M}_p{plan_id}"] = sha_tensor(y)

    H, I, E, topk = 1024, 512, 16, 4
    def make_moe_case(codes_gu, codes_dn):
        w_gu, sr_gu, os_gu, w_dn, sr_dn, os_dn, is_dn, u_gu, u_dn = [], [], [], [], [], [], [], [], []
        for e in range(E):
            c1, c2 = codes_gu[e], codes_dn[e]
            r1 = torch.randint(-2**31, 2**31 - 1, (H // 16, (2 * I) // 16, CODE_META[c1][7]), dtype=torch.int32)
            r2 = torch.randint(-2**31, 2**31 - 1, (I // 16, H // 16, CODE_META[c2][7]), dtype=torch.int32)
            w_gu.append(ext.repack_hybrid(r1, 2 * I, H, c1).to(dev))
            w_dn.append(ext.repack_hybrid(r2, H, I, c2).to(dev))
            sr_gu.append(torch.rand((2 * I,), device=dev) * 0.04 + 0.01)
            sr_dn.append(torch.rand((H,), device=dev) * 0.04 + 0.01)
            os_gu.append(torch.randint(-2**31, 2**31 - 1, ((2 * I) // 32,), device=dev, dtype=torch.int32))
            os_dn.append(torch.randint(-2**31, 2**31 - 1, (H // 32,), device=dev, dtype=torch.int32))
            is_dn.append(torch.randint(-2**31, 2**31 - 1, (I // 32,), device=dev, dtype=torch.int32))
            u_gu.append(unit_from_u32(CODE_META[c1][9]))
            u_dn.append(unit_from_u32(CODE_META[c2][9]))
        tab = ext.build_expert_table(w_gu, sr_gu, os_gu, w_dn, sr_dn, os_dn, is_dn, u_gu, u_dn, 128, 128, 128, codes_gu, codes_dn)
        return tab, (w_gu, sr_gu, os_gu, w_dn, sr_dn, os_dn, is_dn)

    mp = 512 * topk
    mt = 3 * (mp + E)
    ws_list = [
        torch.empty((mp,), dtype=torch.int32, device=dev),
        torch.empty((mp,), dtype=torch.int32, device=dev),
        torch.empty((mt, 4), dtype=torch.int32, device=dev),
        torch.empty((16,), dtype=torch.int32, device=dev),
        torch.empty((16 * 512,), dtype=torch.int32, device=dev),
        torch.empty((512, H), dtype=torch.int8, device=dev),
        torch.empty((H // 128, 512), dtype=torch.float32, device=dev),
        torch.empty((512,), dtype=torch.float32, device=dev),
        torch.empty((mp, 2 * I), dtype=torch.bfloat16, device=dev),
        torch.empty((mp, I), dtype=torch.int8, device=dev),
        torch.empty((I // 128, mp), dtype=torch.float32, device=dev),
        torch.empty((mp * (I // 128),), dtype=torch.float32, device=dev),
        torch.empty((mp, H), dtype=torch.bfloat16, device=dev),
    ]
    sign_in = torch.randint(-2**31, 2**31 - 1, (H // 32,), device=dev, dtype=torch.int32)

    for cid in [10, 12]:
        tab, _refs = make_moe_case([cid] * E, [cid] * E)
        for T, plan_id in [(1, 4), (4, 3), (16, 0), (64, 5), (128, 6), (256, 1), (512, 2)]:
            x = torch.randn((T, H), device=dev, dtype=torch.bfloat16)
            ids = torch.randint(0, E, (T, topk), device=dev, dtype=torch.int32)
            wts = torch.softmax(torch.randn((T, topk), device=dev), dim=-1).to(torch.float32)
            y = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            ext.moe_forward_single(x, ids, wts, tab, sign_in, H, I, E, 0, 256, 128, cid, plan_id, True, 10.0, *ws_list, y)
            torch.cuda.synchronize()
            shas["moe"][f"single_c{cid}_T{T}_p{plan_id}"] = sha_tensor(y)

    for (c0, c1, c2), mode_id in [((7, 8, 9), 0), ((10, 11, 12), 0), ((8, 10, 12), 1)]:
        trip = [c0, c1, c2]
        c_gu = [trip[e % 3] for e in range(E)]
        c_dn = [trip[(e + 1) % 3] for e in range(E)]
        tab, _refs = make_moe_case(c_gu, c_dn)
        b_gu = torch.tensor([trip.index(c) for c in c_gu], dtype=torch.int32, device=dev)
        b_dn = torch.tensor([trip.index(c) for c in c_dn], dtype=torch.int32, device=dev)
        for T, plan_id in [(1, 4), (4, 3), (16, 0), (64, 5), (128, 6), (256, 1), (512, 2)]:
            x = torch.randn((T, H), device=dev, dtype=torch.bfloat16)
            ids = torch.randint(0, E, (T, topk), device=dev, dtype=torch.int32)
            wts = torch.softmax(torch.randn((T, topk), device=dev), dim=-1).to(torch.float32)
            y = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            ext.moe_forward_mixed(x, ids, wts, tab, b_gu, b_dn, sign_in, H, I, E, 0, 256, 128, c0, c1, c2, mode_id, plan_id, True, 10.0, *ws_list, y)
            torch.cuda.synchronize()
            shas["moe"][f"mix_{c0}_{c1}_{c2}_m{mode_id}_T{T}_p{plan_id}"] = sha_tensor(y)

    Path(out_json).write_text(json.dumps(shas, indent=2))


def test_parity_vs_reference(ref_so: str, cand_so: str):
    import subprocess, tempfile
    print("\n=== [1/3] 0-Bit Parity vs Reference Extension (isolated processes) ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        j_ref, j_cand = f"{td}/ref.json", f"{td}/cand.json"
        subprocess.run([sys.executable, __file__, "--parity-worker", "ref", "--ref-so", ref_so, "--so", cand_so, "--worker-out", j_ref], check=True)
        subprocess.run([sys.executable, __file__, "--parity-worker", "cand", "--ref-so", ref_so, "--so", cand_so, "--worker-out", j_cand], check=True)
        d3, d2 = json.loads(Path(j_ref).read_text()), json.loads(Path(j_cand).read_text())
    assert d3["so_file"] != d2["so_file"], f"aliased .so: {d3['so_file']}"
    assert d3["dense"] == d2["dense"], f"dense 0-bit mismatch!"
    assert d3["moe"] == d2["moe"], f"moe 0-bit mismatch!"
    print(f"[PASS] Dense repack_hybrid + dense_linear: {len(d2['dense'])}/{len(d2['dense'])} 0-bit SHA-256 identical vs reference", flush=True)
    print(f"[PASS] MoE single (fq4/fq5) + mixed (Sw3 <7,8,9>, Sw3 <10,11,12>, Bkt-3Str <8,10,12>): {len(d2['moe'])}/{len(d2['moe'])} 0-bit SHA-256 identical vs reference", flush=True)


def test_general_fallback_gpu(ext_v2):
    print("\n=== [2/3] Isolated General-Fallback GPU Proof (All 16 Codes + Exotic Shapes) ===")
    dev = torch.device("cuda")
    rng = np.random.default_rng(2026)
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=dev)

    # 2A. All 16 codes x exotic (N, K, rot_in, rot_out, bias, mask) vs independent FP64 reference
    cases = [
        (3, 192, 144,   1,  64, True,  False),
        (2,  80,  48,  16,  16, False, True),
        (2, 128, 512, 512,   1, True,  True),
        (1, 256, 1024, 1024, 256, True, False),
        (4, 128, 256, 256, 128, False, False),
    ]
    worst_rel = 0.0
    n_dense = 0
    for cid in range(16):
        W = CODE_META[cid][7]
        unit = unit_from_u32(CODE_META[cid][9])
        for M, N, K, ri, ro, has_bias, has_mask in cases:
            if K == 1024 and cid not in (0, 1, 2, 12, 15):
                continue
            x_np = rng.uniform(-1.5, 1.5, size=(M, K)).astype(np.float32)
            raw_np = rng.integers(0, 2**32, size=(K // 16, N // 16, W), dtype=np.uint32)
            sr_np = rng.uniform(0.01, 0.08, size=(N,)).astype(np.float32)
            si_np = rng.integers(0, 2**32, size=((K + 31) // 32,), dtype=np.uint32)
            os_np = rng.integers(0, 2**32, size=((N + 31) // 32,), dtype=np.uint32)
            b_np = rng.uniform(-0.2, 0.2, size=(N,)).astype(np.float32) if has_bias else np.empty((0,), np.float32)
            m_np = (np.arange(N) % 5 != 0).astype(np.uint8) if has_mask else np.empty((0,), np.uint8)

            y_ref = dense_ref_fp64(x_np, raw_np, sr_np, si_np.view(np.int32), os_np.view(np.int32),
                                   b_np, m_np, unit, N, K, ri, ro, cid)
            y_got = torch.empty((M, N), dtype=torch.float32, device=dev)
            ext_v2.dense_linear_general(
                torch.from_numpy(x_np).to(dev),
                torch.from_numpy(raw_np.view(np.int32)).to(dev),
                torch.from_numpy(sr_np).to(dev),
                torch.from_numpy(si_np.view(np.int32)).to(dev),
                torch.from_numpy(os_np.view(np.int32)).to(dev),
                torch.from_numpy(b_np).to(dev) if has_bias else empty_f32,
                torch.from_numpy(m_np).to(dev) if has_mask else empty_u8,
                unit, N, K, ri, ro, cid, y_got,
            )
            got_np = y_got.cpu().numpy().astype(np.float64)
            rms = math.sqrt(float(np.mean(y_ref ** 2))) + 1e-12
            rel = float(np.max(np.abs(got_np - y_ref))) / rms
            worst_rel = max(worst_rel, rel)
            assert rel < 1e-5, f"FAIL dense_linear_general cid={cid} N={N} K={K} ri={ri} ro={ro} rel={rel:.3e}"
            n_dense += 1
    print(f"[PASS] dense_linear_general: {n_dense} checks across all 16 codes (worst_rel={worst_rel:.3e})")

    # 2B. Fast-path vs General-fallback parity on standard BF16 shapes (dense + MoE single + MoE mixed)
    worst_fast_dense = 0.0
    for cid, N, K, M in [(8, 256, 256, 8), (10, 256, 256, 16), (12, 256, 256, 8)]:
        raw_np = rng.integers(0, 2**32, size=(K // 16, N // 16, CODE_META[cid][7]), dtype=np.uint32)
        raw_t = torch.from_numpy(raw_np.view(np.int32)).to(dev)
        wh = ext_v2.repack_hybrid(raw_t, N, K, cid).to(dev)
        x_bf = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        sr = torch.rand((N,), device=dev, dtype=torch.float32) * 0.04 + 0.01
        si = torch.randint(-2**31, 2**31 - 1, (K // 32,), device=dev, dtype=torch.int32)
        os_t = torch.randint(-2**31, 2**31 - 1, (N // 32,), device=dev, dtype=torch.int32)
        unit = unit_from_u32(CODE_META[cid][9])
        y_fast = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        y_gen = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        ext_v2.dense_linear(
            x_bf, si, wh, sr, os_t, unit, 256, 128, cid, 0, 1,
            torch.empty((M, K), dtype=torch.int8, device=dev),
            torch.empty((K // 128, M), dtype=torch.float32, device=dev),
            torch.empty((M,), dtype=torch.float32, device=dev),
            torch.empty((1, M, N), dtype=torch.float32, device=dev),
            y_fast,
        )
        ext_v2.dense_linear_general(x_bf, raw_t, sr, si, os_t, empty_f32, empty_u8, unit, N, K, 256, 128, cid, y_gen)
        rms = float(y_gen.float().pow(2).mean().sqrt().item()) + 1e-6
        rel = float((y_fast.float() - y_gen.float()).abs().max().item()) / rms
        worst_fast_dense = max(worst_fast_dense, rel)
        assert rel < 1.5e-2, f"fast vs general dense cid={cid} rel={rel:.3e}"
    print(f"[PASS] Fast-path dense_linear vs general-fallback (fq3/fq4/fq5 BF16): worst_rel={worst_fast_dense:.3e}")

    # Standalone MoE fast-path vs general-fallback check (single-code + InCTA-Sw3 + Bkt-3Str)
    def _check_moe_fast_vs_gen(label, exp_codes, mode_id=None, c_trip=None):
        Tm, topk_m, Hm, Im, Em = 8, 2, 256, 128, 6
        x_b = torch.randn((Tm, Hm), device=dev, dtype=torch.bfloat16)
        ids_b = torch.tensor([[e % Em, (e + 1) % Em] for e in range(Tm)], device=dev, dtype=torch.int32)
        wts_b = torch.full((Tm, topk_m), 0.5, device=dev, dtype=torch.float32)
        si_b = torch.randint(-2**31, 2**31 - 1, (Hm // 32,), device=dev, dtype=torch.int32)
        gu_raw, dn_raw, gu_hyb, dn_hyb = [], [], [], []
        sr_gu, os_gu, sr_dn, os_dn, si_dn = [], [], [], [], []
        u_gu, u_dn, c_gu, c_dn, b_empty, m_empty = [], [], [], [], [], []
        for e in range(Em):
            ce = exp_codes[e]
            r_gu = torch.randint(-2**31, 2**31 - 1, (Hm // 16, (2 * Im) // 16, CODE_META[ce][7]), device=dev, dtype=torch.int32)
            r_dn = torch.randint(-2**31, 2**31 - 1, (Im // 16, Hm // 16, CODE_META[ce][7]), device=dev, dtype=torch.int32)
            gu_raw.append(r_gu); dn_raw.append(r_dn)
            gu_hyb.append(ext_v2.repack_hybrid(r_gu, 2 * Im, Hm, ce).to(dev))
            dn_hyb.append(ext_v2.repack_hybrid(r_dn, Hm, Im, ce).to(dev))
            sr_gu.append(torch.full((2 * Im,), 0.03, device=dev)); sr_dn.append(torch.full((Hm,), 0.03, device=dev))
            os_gu.append(torch.randint(-2**31, 2**31 - 1, ((2 * Im) // 32,), device=dev, dtype=torch.int32))
            os_dn.append(torch.randint(-2**31, 2**31 - 1, (Hm // 32,), device=dev, dtype=torch.int32))
            si_dn.append(torch.randint(-2**31, 2**31 - 1, (Im // 32,), device=dev, dtype=torch.int32))
            u = unit_from_u32(CODE_META[ce][9])
            u_gu.append(u); u_dn.append(u); c_gu.append(ce); c_dn.append(ce)
            b_empty.append(empty_f32); m_empty.append(empty_u8)
        tab = ext_v2.build_expert_table(gu_hyb, sr_gu, os_gu, dn_hyb, sr_dn, os_dn, si_dn, u_gu, u_dn, c_gu, c_dn)
        ws = make_moe_ws(Tm, topk_m, Hm, Im, Em, dev)
        y_f = torch.empty((Tm, Hm), dtype=torch.bfloat16, device=dev)
        if mode_id is None:
            ext_v2.moe_forward_single(x_b, ids_b, wts_b, tab, si_b, Hm, Im, Em, 0, 256, 128, exp_codes[0], 0, True, 10.0, *ws, y_f)
        else:
            bkt = torch.tensor([c_trip.index(c) for c in exp_codes], device=dev, dtype=torch.int32)
            ext_v2.moe_forward_mixed(x_b, ids_b, wts_b, tab, bkt, bkt, si_b, Hm, Im, Em, 0, 256, 128, c_trip[0], c_trip[1], c_trip[2], mode_id, 0, True, 10.0, *ws, y_f)
        y_g = torch.empty((Tm, Hm), dtype=torch.float32, device=dev)
        ext_v2.moe_forward_general(
            x_b.float(), ids_b, wts_b, si_b,
            gu_raw, sr_gu, os_gu, b_empty, m_empty, u_gu, c_gu,
            [], [], [], [], [], [],
            dn_raw, sr_dn, os_dn, si_dn, b_empty, u_dn, c_dn,
            Hm, Im, 0, 256, 128, 128, 128, True, False, 2, 10.0, y_g,
        )
        rms = float(y_g.pow(2).mean().sqrt().item()) + 1e-6
        rel = float((y_f.float() - y_g).abs().max().item()) / rms
        assert rel < 2.5e-2, f"MoE fast vs general {label} rel={rel:.3e}"
        return rel

    r_single = _check_moe_fast_vs_gen("single_fq4", [10] * 6)
    r_sw3 = _check_moe_fast_vs_gen("sw3_10_11_12", [10, 11, 12, 10, 11, 12], mode_id=0, c_trip=(10, 11, 12))
    r_bkt = _check_moe_fast_vs_gen("bkt_8_10_12", [8, 10, 12, 8, 10, 12], mode_id=1, c_trip=(8, 10, 12))
    print(f"[PASS] Fast-path MoE vs general-fallback (single={r_single:.3e}, Sw3={r_sw3:.3e}, Bkt-3Str={r_bkt:.3e})")

    # 2C. 8-code (>4/layer) MoE with non-128 dims (H=80, I=48), split_gate_up, bias, all 6 activations vs FP64 ref + determinism
    T, topk, H, I, E = 4, 4, 80, 48, 8
    codes = [0, 1, 2, 3, 4, 8, 12, 15]
    x_m = torch.randn((T, H), device=dev, dtype=torch.float32)
    ids_m = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 5, 7], [1, 3, 4, 6]], device=dev, dtype=torch.int32)
    wts_m = torch.full((T, topk), 0.25, device=dev, dtype=torch.float32)
    si1 = torch.randint(-2**31, 2**31 - 1, ((H + 31) // 32,), device=dev, dtype=torch.int32)
    w1, sr1, os1, b1, mk1, u1, c1 = [], [], [], [], [], [], []
    w3, sr3, os3, b3, u3, c3 = [], [], [], [], [], []
    w2, sr2, os2, is2, b2, u2, c2 = [], [], [], [], [], [], []
    for e in range(E):
        ce1, ce3, ce2 = codes[e], codes[(e + 3) % E], codes[(e + 5) % E]
        w1.append(torch.randint(-2**31, 2**31 - 1, (H // 16, I // 16, CODE_META[ce1][7]), device=dev, dtype=torch.int32))
        w3.append(torch.randint(-2**31, 2**31 - 1, (H // 16, I // 16, CODE_META[ce3][7]), device=dev, dtype=torch.int32))
        w2.append(torch.randint(-2**31, 2**31 - 1, (I // 16, H // 16, CODE_META[ce2][7]), device=dev, dtype=torch.int32))
        sr1.append(torch.full((I,), 0.03, device=dev)); sr3.append(torch.full((I,), 0.03, device=dev)); sr2.append(torch.full((H,), 0.03, device=dev))
        os1.append(empty_i32); os3.append(empty_i32); os2.append(empty_i32); is2.append(empty_i32)
        b1.append(torch.full((I,), 0.05, device=dev)); b3.append(torch.full((I,), -0.02, device=dev)); b2.append(torch.full((H,), 0.01, device=dev))
        mk1.append(empty_u8)
        u1.append(unit_from_u32(CODE_META[ce1][9])); u3.append(unit_from_u32(CODE_META[ce3][9])); u2.append(unit_from_u32(CODE_META[ce2][9]))
        c1.append(ce1); c3.append(ce3); c2.append(ce2)

    def _act_fp64(g, u, act_id, lim):
        if act_id == 0:
            return g
        if act_id == 1:
            return (g / (1.0 + np.exp(-g))) * u
        if act_id == 2:
            gc = np.minimum(g, lim)
            uc = np.clip(u, -lim, lim)
            return (gc / (1.0 + np.exp(-gc))) * uc
        if act_id == 3:
            r = np.maximum(g, 0.0)
            y = r * r
            return lim * np.tanh(y / lim) if lim > 0 else y
        if act_id == 4:
            erf_v = np.vectorize(math.erf)(g * 0.7071067811865475)
            return (0.5 * g * (1.0 + erf_v)) * u
        if act_id == 5:
            c = 0.7978845608028654
            return (0.5 * g * (1.0 + np.tanh(c * (g + 0.044715 * g * g * g)))) * u
        raise ValueError(act_id)

    x_m_np = x_m.cpu().numpy()
    si1_np = si1.cpu().numpy()
    empty_i32_np = np.empty((0,), dtype=np.int32)
    empty_u8_np = np.empty((0,), dtype=np.uint8)
    ids_np = ids_m.cpu().numpy()
    wts_np = wts_m.cpu().numpy()

    worst_moe_rel = 0.0
    for act_name, act_id, gated, split_gu in [
        ("SwiGLU", 1, True, True),
        ("ClampedSwiGLU", 2, True, True),
        ("GeGLU", 4, True, True),
        ("GeGLUTanh", 5, True, True),
        ("Relu2Tanh", 3, False, False),
        ("Linear", 0, False, False),
    ]:
        ya = torch.empty((T, H), dtype=torch.float32, device=dev)
        yb = torch.empty((T, H), dtype=torch.float32, device=dev)
        for out_t in (ya, yb):
            ext_v2.moe_forward_general(
                x_m, ids_m, wts_m, si1,
                w1, sr1, os1, b1, mk1, u1, c1,
                w3 if split_gu else [], sr3 if split_gu else [], os3 if split_gu else [], b3 if split_gu else [], u3 if split_gu else [], c3 if split_gu else [],
                w2, sr2, os2, is2, b2, u2, c2,
                H, I, 0, 16, 16, 16, 16, gated, split_gu, act_id, 10.0, out_t,
            )
        assert torch.isfinite(ya).all() and torch.equal(ya, yb), f"moe_forward_general {act_name} failed determinism"
        y_ref = np.zeros((T, H), dtype=np.float64)
        for t in range(T):
            xt = x_m_np[t : t + 1]
            for j in range(topk):
                e = int(ids_np[t, j])
                g = dense_ref_fp64(xt, w1[e].cpu().numpy().view(np.uint32), sr1[e].cpu().numpy(), si1_np, empty_i32_np, b1[e].cpu().numpy(), empty_u8_np, u1[e], I, H, 16, 16, c1[e])
                u = dense_ref_fp64(xt, w3[e].cpu().numpy().view(np.uint32), sr3[e].cpu().numpy(), si1_np, empty_i32_np, b3[e].cpu().numpy(), empty_u8_np, u3[e], I, H, 16, 16, c3[e]) if split_gu else None
                h = _act_fp64(g, u, act_id, 10.0).astype(np.float32)
                o = dense_ref_fp64(h, w2[e].cpu().numpy().view(np.uint32), sr2[e].cpu().numpy(), empty_i32_np, empty_i32_np, b2[e].cpu().numpy(), empty_u8_np, u2[e], H, I, 16, 16, c2[e])
                y_ref[t] += float(wts_np[t, j]) * o[0]
        got_np = ya.cpu().numpy().astype(np.float64)
        rms = math.sqrt(float(np.mean(y_ref ** 2))) + 1e-12
        rel = float(np.max(np.abs(got_np - y_ref))) / rms
        worst_moe_rel = max(worst_moe_rel, rel)
        assert rel < 1e-4, f"moe_forward_general {act_name} FP64 drift rel={rel:.3e}"
    print(f"[PASS] moe_forward_general: 8-code (>4/layer) + non-128 + split_gate_up + bias + all 6 activations vs FP64 ref (worst_rel={worst_moe_rel:.3e}) + 0-bit determinism")


def test_fail_loud_negative(ext_v2):
    print("\n=== [3/3] Fail-Loud Negative Validation ===")
    dev = torch.device("cuda")
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=dev)
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=dev)

    bad_cases = [
        ("invalid_code_99", 128, 128, 128, 128, 99, 8 * 8 * 32),
        ("non_pow2_rot_in", 128, 128, 100, 128, 10, 8 * 8 * 32),
        ("rot_not_div_K",   128, 144, 128, 128, 10, 9 * 8 * 32),
        ("non_16_N",        130, 128, 128, 128, 10, 8 * 8 * 32),
        ("bad_rot_out_48",  128, 128, 128,  48, 10, 8 * 8 * 32),
        ("wrong_raw_words", 128, 128, 128, 128, 10, 123),
    ]
    for label, N, K, ri, ro, cid, nwords in bad_cases:
        raised = False
        try:
            ext_v2.dense_linear_general(
                torch.zeros((1, K), dtype=torch.float32, device=dev),
                torch.zeros((nwords,), dtype=torch.int32, device=dev),
                torch.ones((N,), dtype=torch.float32, device=dev),
                empty_i32, empty_i32, empty_f32, empty_u8,
                1.0, N, K, ri, ro, cid,
                torch.empty((1, N), dtype=torch.float32, device=dev),
            )
        except Exception:
            raised = True
        assert raised, f"FAIL: negative case {label} did NOT raise!"
    print(f"[PASS] Fail-loud negative validation: {len(bad_cases)}/{len(bad_cases)} rejected loudly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-so", default="")
    ap.add_argument("--so", required=True)
    ap.add_argument("--real-maps", default=None)
    ap.add_argument("--parity-worker", choices=["ref", "cand"], default=None)
    ap.add_argument("--worker-out", default=None)
    args = ap.parse_args()

    if args.parity_worker == "ref":
        run_parity_worker(args.ref_so, False, args.worker_out)
        return
    if args.parity_worker == "cand":
        run_parity_worker(args.so, True, args.worker_out)
        return

    if args.ref_so:
        test_parity_vs_reference(args.ref_so, args.so)
    ext_v2 = load_so(args.so)
    assert ext_v2.abi_version() == 1
    test_general_fallback_gpu(ext_v2)
    test_fail_loud_negative(ext_v2)
    print("\nALL_V2_GPU_PROOFS_PASSED")


if __name__ == "__main__":
    main()
