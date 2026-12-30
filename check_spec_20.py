#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 specification conformance checker:

Compiles an independent C99 reference decoder (-std=c99 -O2 -Wall -Wextra -Werror) implementing
all 15 unified FITQ 2.0 trellis codes (fq0p5..fq6), planar fine unpacking (f_bits 0..4),
short packedrow rings, signed-i8 (q ^ 0x80) factored-centre dot equivalence, and normative
block-128 A8 FP32 ties-to-even quantization, and cross-checks every vector bit-for-bit (0 ULP)
against the Python reference implementation. The same C decoder and a loader written from FORMAT.md section 1.4
decode vectors_v2/ragged (routed experts of different widths) and refuse vectors_v2/ragged_refused.

Usage:
  python3 check_spec_20.py
  python3 check_spec_20.py --plant-fault   # planted 1-bit faults (must exit 1)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from fitq.convert.a8 import quantize_activation_a8
from fitq.format.codes import CODES_20, CodeChoice
from fitq.format.container import (
    FORMAT_VERSION_20,
    NAMES_01,
    ExactTensor,
    HxFormatError,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    Writer,
    dequant_packed,
    logical_weights_sha256,
    read as fitq_read,
    split_rings_to_states,
    rings_to_states,
    split_ring_words,
    weights_sha256_of,
)
from fitq.format.hadamard import RHT


ALL_15_CODES = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
SHORT_RINGS = (
    ("fq0p5", 64),
    ("fq0p75", 192),
    ("fq1", 160),
    ("fq5p5", 128),
)


C99_DECODER = r"""
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

typedef struct {
  const char *name;
  int mode_id; /* 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN */
  int V;
  int L;
  int kS_c;
  int f_bits;
  int sc;
  int delta;
  int W;
  float centre;
  uint32_t unit_u32;
} fq2_code;

static const fq2_code FQ2_CODES[] = {
  { "fq0p5",  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, 0x3F40BFF2u },
  { "fq0p75", 17, 16, 32, 12, 0, 1, 0,  6,   1.0f, 0x3FA43882u },
  { "fq1",    16,  8, 32,  8, 0, 1, 0,  8,   7.5f, 0x3E56958Au },
  { "fq1p25",  1,  8, 32, 10, 0, 1, 0, 10,  15.0f, 0x3E18AD25u },
  { "fq1p5",   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, 0x3E19EED5u },
  { "fq1p75",  1,  4, 32,  7, 0, 1, 0, 14,  15.0f, 0x3E24ED9Bu },
  { "fq2",     2,  4, 32,  8, 0, 1, 0, 16,  22.5f, 0x3E004030u },
  { "fq2p5",   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, 0x3E05617Au },
  { "fq3",     1,  4, 32,  8, 1, 1, 8, 24,  19.0f, 0x3E18A01Cu },
  { "fq3p5",   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, 0x3E14F4B8u },
  { "fq4",     2,  4, 32,  8, 2, 1, 4, 32,  28.5f, 0x3DF62ACFu },
  { "fq4p5",   2,  4, 32, 10, 2, 1, 4, 36,  28.5f, 0x3DFCE181u },
  { "fq5",     2,  4, 32,  8, 3, 4, 7, 40, 114.5f, 0x3D073D59u },
  { "fq5p5",   2,  4, 24,  6, 4, 3, 4, 44,  97.5f, 0x3D1DDC2Bu },
  { "fq6",     3,  4, 32,  8, 4, 3, 4, 48, 120.0f, 0x3D116618u },
};

static const int N_FQ2_CODES = (int)(sizeof(FQ2_CODES) / sizeof(FQ2_CODES[0]));

static const fq2_code *fq2_by_name(const char *name) {
  for (int i = 0; i < N_FQ2_CODES; i++) {
    if (strcmp(FQ2_CODES[i].name, name) == 0) return &FQ2_CODES[i];
  }
  return NULL;
}

static float u32_to_f32(uint32_t b);

/* Block-scaled exact records (FORMAT.md 1.3.1): element formats, and one value of the matrix. */
static float e4m3_f32(uint8_t b) {
  int e = (b >> 3) & 15, m = b & 7;
  float v = e ? ldexpf(1.0f + (float)m / 8.0f, e - 7) : ldexpf((float)m, -9);
  if (e == 15 && m == 7) v = NAN;
  return (b & 0x80) ? -v : v;
}
static float e5m2_f32(uint8_t b) {
  int e = (b >> 2) & 31, m = b & 3;
  float v = e ? ldexpf(1.0f + (float)m / 4.0f, e - 15) : ldexpf((float)m, -16);
  if (e == 31) v = m ? NAN : INFINITY;
  return (b & 0x80) ? -v : v;
}
static float e2m1_f32(uint8_t n) {
  static const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (n & 8) ? -t[n & 7] : t[n & 7];
}
static float e8m0_f32(uint8_t b) { return b == 255 ? NAN : ldexpf(1.0f, (int)b - 127); }
/* data: stored bytes, row-major; K, bc: logical columns; scale: ceil(N/br) x ceil(K/bc), row-major. */
static float block_float_at(int fp4, const uint8_t *data, const uint8_t *scale, int K, int br, int bc, int r, int c) {
  float s = e8m0_f32(scale[(r / br) * ((K + bc - 1) / bc) + c / bc]);
  if (!fp4) return e4m3_f32(data[r * K + c]) * s;
  uint8_t b = data[r * (K / 2) + c / 2];
  return e2m1_f32((uint8_t)((c & 1) ? b >> 4 : b & 15)) * s;
}

static float u32_to_f32(uint32_t b) {
  float f;
  memcpy(&f, &b, 4);
  return f;
}

static uint32_t f32_to_u32(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return b;
}

static void ring_word_counts(const fq2_code *c, int n_steps, int *w_c, int *w_f) {
  *w_c = (n_steps * c->kS_c + 31) / 32;
  if (c->f_bits == 0) *w_f = 0;
  else if (c->f_bits == 1) *w_f = (n_steps + 7) / 8;
  else if (c->f_bits == 2) *w_f = n_steps / 4;
  else if (c->f_bits == 3) *w_f = (3 * n_steps + 7) / 8;
  else *w_f = n_steps / 2;
}

static int check_pad_bits_v2(const fq2_code *c, const uint32_t *w, int ring_vals) {
  if (ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) return -1;
  if (c->V == 16 && (ring_vals % 64) != 0) return -1;
  int n_steps = ring_vals / c->V;
  if (n_steps * c->kS_c < c->L) return -1;
  if ((n_steps % 4) != 0) return -1;
  int wc = 0, wf = 0;
  ring_word_counts(c, n_steps, &wc, &wf);
  int cpad = 32 * wc - n_steps * c->kS_c;
  if (cpad > 0 && (w[wc - 1] & ((1u << cpad) - 1u)) != 0u) return -2;
  if (c->f_bits == 1 && (n_steps % 8) == 4) {
    if ((w[wc + wf - 1] & 0xF0F0F0F0u) != 0u) return -3;
  } else if (c->f_bits == 3 && (n_steps % 8) == 4) {
    if (((w[wc + wf - 2] | w[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) return -3;
  }
  return 0;
}

static int get_bit_msb(const uint32_t *w, int bit_pos) {
  return (int)((w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u);
}

static void decode_ring_v2(const fq2_code *c, const uint32_t *w, int ring_vals, uint8_t *out_q) {
  int n_steps = ring_vals / c->V;
  int wc = 0, wf = 0;
  ring_word_counts(c, n_steps, &wc, &wf);
  int B = n_steps * c->kS_c;

  uint32_t fw[64];
  memset(fw, 0, sizeof(fw));
  if (c->f_bits > 0) {
    const uint32_t *pw = w + wc;
    if (c->f_bits == 1) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) {
        uint32_t u = pw[g];
        for (int s = 0; s < 8; s++) fw[8 * g + s] = (u >> s) & 0x01010101u;
      }
      if (rem == 4) {
        uint32_t u = pw[ng];
        for (int s = 0; s < 4; s++) fw[8 * ng + s] = (u >> s) & 0x01010101u;
      }
    } else if (c->f_bits == 2) {
      for (int g = 0; g < n_steps / 4; g++) {
        uint32_t u = pw[g];
        for (int s = 0; s < 4; s++) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
      }
    } else if (c->f_bits == 3) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) {
        uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
        fw[8 * g + 0] = u0 & 0x07070707u;
        fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * g + 2] = u1 & 0x07070707u;
        fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
        fw[8 * g + 4] = u2 & 0x07070707u;
        fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
        fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
      }
      if (rem == 4) {
        uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
        fw[8 * ng + 0] = u0 & 0x07070707u;
        fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * ng + 2] = u1 & 0x07070707u;
        fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
      }
    } else if (c->f_bits == 4) {
      for (int g = 0; g < n_steps / 2; g++) {
        uint32_t u = pw[g];
        fw[2 * g + 0] = u & 0x0F0F0F0Fu;
        fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
      }
    }
  }

  for (int t = 0; t < n_steps; t++) {
    int end_bit = (t + 1) * c->kS_c;
    uint32_t st = 0;
    for (int i = 0; i < c->L; i++) {
      int pos = (end_bit - c->L + i) % B;
      if (pos < 0) pos += B;
      st = (st << 1) | (uint32_t)get_bit_msb(w, pos);
    }
    int ph = t & 3;
    uint32_t A = st * K0[ph];
    uint32_t Bw = st * K1[ph];
    int nq = c->V / 4;
    for (int q = 0; q < nq; q++) {
      uint32_t cw = 0;
      if (c->mode_id == 1) {
        uint32_t X = (q == 0) ? A : Bw;
        cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
      } else if (c->mode_id == 2) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
      } else if (c->mode_id == 3) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
      } else if (c->mode_id == 16) {
        cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
      } else if (c->mode_id == 17) {
        uint32_t S = A - ((A >> 1) & 0x55555555u);
        cw = (S >> (2 * q)) & 0x03030303u;
      } else if (c->mode_id == 19) {
        cw = (A >> (2 * q)) & 0x03030303u;
      }
      for (int e = 0; e < 4; e++) {
        int v = 4 * q + e;
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        uint32_t fv = (c->f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
        out_q[t * c->V + v] = (uint8_t)((uint32_t)c->sc * cv + (uint32_t)c->delta * fv);
      }
    }
  }
}

static void quantize_a8_block128(const float *x, int n, int8_t *a_out, float *scale_out) {
  fesetround(FE_TONEAREST);
  for (int b0 = 0; b0 < n; b0 += 128) {
    float amax = 0.0f;
    for (int i = 0; i < 128; i++) {
      float v = fabsf(x[b0 + i]);
      if (v > amax) amax = v;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    float s_inv = 127.0f / amax;
    scale_out[b0 / 128] = amax / 127.0f;
    for (int i = 0; i < 128; i++) {
      float r = nearbyintf(x[b0 + i] * s_inv);
      if (r < -127.0f) r = -127.0f;
      if (r > 127.0f) r = 127.0f;
      a_out[b0 + i] = (int8_t)((int)r);
    }
  }
}

/* 16x16 tiles of one code: stream words on stdin, 256 q bytes per tile on stdout */
static int decode_tiles(const char *name) {
  const fq2_code *c = fq2_by_name(name);
  uint32_t w[48];
  uint8_t q[256];
  if (!c) return 2;
  while (fread(w, 4, (size_t)c->W, stdin) == (size_t)c->W) {
    if (check_pad_bits_v2(c, w, 256) != 0) return 5;
    decode_ring_v2(c, w, 256, q);
    if (fwrite(q, 1, 256, stdout) != 256) return 6;
  }
  return 0;
}
"""


def _deterministic_words(code_name: str, ring_vals: int) -> list[int]:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    n_steps = ring_vals // cc.V
    wc = (n_steps * cc.pm.kS_c + 31) // 32
    if cc.pm.f_bits > 0:
        wc, wf = split_ring_words(n_steps, cc.pm.kS_c, cc.pm.f_bits)
    else:
        wf = 0
    total = wc + wf
    words: list[int] = []
    for i in range(total):
        h = hashlib.sha256(f"fitq20-golden:{code_name}:{ring_vals}:{i}".encode()).digest()
        words.append(int.from_bytes(h[:4], "little"))
    # Clear valid trailing pad bits cleanly
    cpad = 32 * wc - n_steps * cc.pm.kS_c
    if cpad > 0:
        words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
    if cc.pm.f_bits == 1 and (n_steps % 8) == 4:
        words[wc + wf - 1] &= 0x0F0F0F0F
    elif cc.pm.f_bits == 3 and (n_steps % 8) == 4:
        words[wc + wf - 2] &= 0x3F3F3F3F
        words[wc + wf - 1] &= 0x3F3F3F3F
    return words


def _python_decode_ring(code_name: str, words: list[int], ring_vals: int) -> tuple[list[int], list[int]]:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    n_steps = ring_vals // cc.V
    arr = np.asarray(words, dtype=np.uint32).reshape(1, -1)
    if cc.pm.is_split:
        st = split_rings_to_states(arr, cc.L, cc.pm.kS_c, cc.pm.f_bits, n_steps, f"{code_name}/{ring_vals}")
    else:
        wc_t = torch.from_numpy(arr.astype(np.int64))
        st = rings_to_states(wc_t, cc.L, cc.kS, n_steps)
    q = cc.qbytes_cpu(st).reshape(-1)
    s_row = torch.tensor([0.1375], dtype=torch.float32)
    w_f32 = dequant_packed(q.unsqueeze(0), float(cc.centre), float(np.float32(cc.unit)), s_row).reshape(-1)
    w_u32 = [struct.unpack("<I", struct.pack("<f", float(x)))[0] for x in w_f32.tolist()]
    return [int(x) for x in q.tolist()], w_u32


def _block_float_lines(plant_fault: bool) -> list[str]:
    """C checks of the block-scaled exact formats against fitq.format: every element and scale byte, and an FP8 and an
    FP4 matrix with partial edge blocks."""
    from fitq.format import blockfp
    from fitq.format.block_float import decode

    def arr(v, fmt="0x{:08X}u"):
        return ", ".join(fmt.format(int(x)) for x in np.asarray(v).reshape(-1))

    out = []
    for fn, table in (("e4m3", blockfp.E4M3), ("e5m2", blockfp.E5M2), ("e2m1", blockfp.E2M1), ("e8m0", blockfp.E8M0)):
        out += [
            f"  {{ static const uint32_t ref[{len(table)}] = {{{arr(table.view(np.uint32))}}};",
            f"    for (int i = 0; i < {len(table)}; i++) {{ float g = {fn}_f32((uint8_t)i), w = u32_to_f32(ref[i]);",
            f'      if (isnan(w) ? !isnan(g) : f32_to_u32(g) != ref[i]) {{ fprintf(stderr, "{fn}[%d]\\n", i); return 50; }} }} }}',
        ]
    N, S = 5, 40
    data = np.array([(i * 73 + 29) % 0x7F for i in range(N * S)], dtype=np.uint8)
    for fp4 in (0, 1):
        K, block = S * (1 + fp4), [2, 32]
        n_s = -(-N // 2) * -(-K // 32)
        scale = np.array([120 + i for i in range(n_s)], dtype=np.uint8)
        e = {"dtype": "I8" if fp4 else "F8_E4M3", "shape": [N, S],
             "block_float": {"format": "fp4" if fp4 else "fp8", "block": block, "scale": "s"}}
        ref = decode("w", e, {"dtype": "F8_E8M0"}, data, scale).view(np.uint32).copy()
        if plant_fault:
            ref[0, 0] ^= 1
        out += [
            f"  {{ static const uint8_t d[{N * S}] = {{{arr(data, '{}')}}}, s[{n_s}] = {{{arr(scale, '{}')}}};",
            f"    static const uint32_t ref[{N * K}] = {{{arr(ref)}}}; int swapped = 0;",
            f"    for (int r = 0; r < {N}; r++) for (int c = 0; c < {K}; c++) {{",
            f"      if (f32_to_u32(block_float_at({fp4}, d, s, {K}, 2, 32, r, c)) != ref[r * {K} + c]) {{",
            f'        fprintf(stderr, "block_float fp4={fp4} [%d, %d]\\n", r, c); return 51; }}',
            f"      if (f32_to_u32(block_float_at({fp4}, d, s, {K}, 2, 32, r, c ^ 1)) != ref[r * {K} + c]) swapped = 1; }}",
            "    if (!swapped) return 52;   /* planted: the wrong nibble order / column must not pass */ }",
        ]
    return out


def _ragged_experts(folder: Path, exe: Path) -> dict[str, np.ndarray]:
    """The routed experts of a one-shard folder as FORMAT.md section 1.4 defines them, from its files and the C decoder:
    {"<layer>.<expert>.<projection>": FP32 matrix at the layer's full width}. A file that must be refused raises
    ValueError with the name of the vectors_v2/ragged_refused entry of that fault."""
    man = json.loads((folder / "fitq_manifest.json").read_text(encoding="utf-8"))
    meta, tensors, feature = man["meta"], man["tensors"], "ragged_expert_intermediate"
    raw = (folder / meta["shards"][0]["file"]).read_bytes()
    n_hdr = struct.unpack("<Q", raw[:8])[0]
    offsets = {k: v["data_offsets"] for k, v in json.loads(raw[8:8 + n_hdr]).items() if k != "__metadata__"}

    def part(name: str, key: str, dtype: str) -> np.ndarray:
        a, b = offsets[tensors[name]["parts"][key]]
        return np.frombuffer(raw[8 + n_hdr + a:8 + n_hdr + b], dtype=dtype)

    def hadamard(name: str, key: str, n: int, b: int) -> np.ndarray:
        """diag(signs) blockdiag(H_b / sqrt(b)) of size n, from the sign bits in part `key` of `name`."""
        h = np.array([[1 - 2 * (bin(i & j).count("1") & 1) for j in range(b)] for i in range(b)]) / math.sqrt(b)
        neg = np.unpackbits(part(name, key, "u1"), bitorder="little")[:n]
        return (1.0 - 2.0 * neg)[:, None] * np.kron(np.eye(n // b), h)

    def decode(name: str) -> np.ndarray:
        rec = tensors[name]
        (N, K), words = rec["shape"], part(name, "streams", "<u4").tobytes()
        q = subprocess.run([str(exe), rec["code"]], input=words, capture_output=True, check=True).stdout
        q = np.frombuffer(q, dtype=np.uint8).reshape(K // 16, N // 16, 16, 16).transpose(1, 2, 0, 3).reshape(N, K)
        centre = np.float32(CodeChoice(rec["code"], snapshot="2.0-dev").centre)
        w = (q.astype(np.float32) - centre) * np.float32(rec["unit"]) * part(name, "s_row", "<f4")[:, None]
        w = w.astype(np.float64) @ hadamard(rec["sign_in"], "bits", K, rec["rot_in"]).T
        return hadamard(name, "out_signs", N, rec["rot_out"]) @ w if rec["rot_out"] > 1 else w

    summary = meta.get(feature)
    if (feature in meta.get("required_features", [])) != (summary is not None):
        raise ValueError("feature and summary do not come together")
    if summary is not None and (summary["block"], summary["align_blocks"]) != (128, 1):
        raise ValueError("align_blocks_2")
    names = {k: re.escape(v) for k, v in meta["names"].items()}
    pat = re.compile(names["layers"] + r"(\d+)\." + names["experts"] + r"\.(\d+)\.down")
    layers: dict[str, dict[int, str]] = {}
    for m in filter(None, map(pat.fullmatch, tensors)):
        layers.setdefault(m[1], {})[int(m[2])] = m[0]
    out = {}
    for key, down in layers.items():
        blocks = [tensors[down[e]]["shape"][1] / 128 for e in range(len(down))]
        if summary is None or key not in summary["layers"]:
            if len(set(blocks)) > 1:
                raise ValueError("no_feature")
            full = blocks[0]
        else:
            full = summary["layers"][key]["full_blocks"]
            if blocks != summary["layers"][key]["blocks"]:
                raise ValueError("summary_mismatch")
        for e, n in enumerate(blocks):
            n, pad = int(128 * n), int(128 * (full - n))
            gate_up = decode(down[e][: -len("down")] + "gate_up")
            if len(gate_up) != 2 * n:
                raise ValueError("gate_up rows do not match down columns")
            out[f"{key}.{e}.gate_up"] = np.concatenate([np.pad(h, ((0, pad), (0, 0))) for h in np.split(gate_up, 2)])
            out[f"{key}.{e}.down"] = np.pad(decode(down[e]), ((0, 0), (0, pad)))
    return {k: v.astype(np.float32) for k, v in out.items()}


def _check_ragged(vectors: Path, exe: Path) -> str | None:
    """vectors_v2/ragged against its expected values and against the package's reader; every entry of
    vectors_v2/ragged_refused is refused for its own reason, here and by the package. Returns what failed."""
    expected = json.loads((vectors / "EXPECTED.json").read_text(encoding="utf-8"))
    got, B, blocks, full = _ragged_experts(vectors / "ragged", exe), 128, (3, 1, 2), 3
    with fitq_read(vectors / "ragged") as f:
        ex = f.experts(0)
    if set(got) != {f"0.{e}.{p}" for e in range(len(blocks)) for p in ("gate_up", "down")}:
        return f"unexpected experts {sorted(got)}"
    for e, n in enumerate(blocks):
        for proj, axis, halves in (("gate_up", 0, 2), ("down", 1, 1)):
            w = got[f"0.{e}.{proj}"]
            tol = 2.0 ** -22 * np.abs(w).max()
            if not np.allclose(ex[f"{proj}_proj"][e].numpy(), w, rtol=0, atol=tol):
                return f"expert {e} {proj}: the package's reader disagrees"
            ent = expected["files"]["ragged"]["tensors"][f"model.language_model.layers.0.mlp.experts.{e}.{proj}"]
            want = np.frombuffer(base64.b64decode(ent["orig_f32_b64"]), dtype="<f4").reshape(ent["shape"])
            kept = np.arange(halves * full * B) % (full * B) < n * B
            if not np.allclose(np.compress(kept, w, axis), want, rtol=0, atol=tol) or np.compress(~kept, w, axis).any():
                return f"expert {e} {proj}: decoded values differ from EXPECTED.json"
    for entry in expected["refused"]:
        try:
            _ragged_experts(vectors / entry, exe)
            return f"{entry} was not refused"
        except ValueError as err:
            if str(err) != Path(entry).name:
                return f"{entry} was refused for another reason: {err}"
        try:
            fitq_read(vectors / entry).close()
            return f"{entry} was not refused by the package's reader"
        except HxFormatError:
            pass
    return None


def check(plant_fault: bool = False, vectors_dir: Path = Path(__file__).resolve().parent / "vectors_v2") -> int:
    # 1. Build 19 deterministic golden vectors (15 full tiles + 4 short rings) from Python reference
    vectors: list[tuple[str, int, list[int], list[int], list[int]]] = []
    for cname in ALL_15_CODES:
        w = _deterministic_words(cname, 256)
        q, wu = _python_decode_ring(cname, w, 256)
        vectors.append((cname, 256, w, q, wu))
    for cname, rvals in SHORT_RINGS:
        w = _deterministic_words(cname, rvals)
        q, wu = _python_decode_ring(cname, w, rvals)
        vectors.append((cname, rvals, w, q, wu))

    # Verify Python spec unit hex matches C99 table for every code
    for cname in ALL_15_CODES:
        cc = CodeChoice(cname, snapshot="2.0-dev")
        u_hex = struct.unpack("<I", struct.pack("<f", float(np.float32(cc.unit))))[0]
        if f"0x{u_hex:08X}u" not in C99_DECODER:
            print(f"FITQ 2.0 FAIL: {cname} Python unit 0x{u_hex:08X} does not match C99 table!", file=sys.stderr)
            return 1

    # 2. Build deterministic block-128 A8 tie/spike/zero-floor test vector (256 floats = 2 blocks)
    x_a8 = np.zeros(256, dtype=np.float32)
    # Block 0: exact half-way ties (0.5, 1.5, 2.5, -0.5, -1.5, -2.5) with amax = 127.0 -> s_inv = 1.0 exactly!
    x_a8[0] = 127.0
    x_a8[1] = 0.5
    x_a8[2] = 1.5
    x_a8[3] = 2.5
    x_a8[4] = -0.5
    x_a8[5] = -1.5
    x_a8[6] = -2.5
    x_a8[7] = -127.0
    for i in range(8, 128):
        x_a8[i] = float(np.float32(math.sin(i * 1.3) * 37.25))
    # Block 1: all zeros -> tests exact 1e-8 zero floor
    U_id = RHT(256, 0, 1)
    a_py, sc_py = quantize_activation_a8(torch.from_numpy(x_a8).unsqueeze(0), U_id, block_size=128)
    a_py_list = [int(v) for v in a_py.reshape(-1).tolist()]
    sc_py_u32 = [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in sc_py.reshape(-1).tolist()]

    if plant_fault:
        # Flip 1 bit in fq5p5 vector word 0 (must trigger C99 mismatch!)
        c0, r0, w0, q0, wu0 = vectors[13]  # fq5p5
        w0 = list(w0)
        w0[0] ^= 1
        vectors[13] = (c0, r0, w0, q0, wu0)

    # 3. Emit standalone C99 test driver and compile with -std=c99 -O2 -Wall -Wextra -Werror
    lines = [
        C99_DECODER,
        "int main(int argc, char **argv) {",
        "  if (argc == 2) return decode_tiles(argv[1]);",
        "  uint8_t q[256];",
        "  const fq2_code *c;",
        "  /* Unknown code refusal */",
        '  if (fq2_by_name("t4") || fq2_by_name("fq7") || fq2_by_name("")) return 9;',
        "  /* All-zero invariant for all 15 codes */",
        "  for (int ci = 0; ci < N_FQ2_CODES; ci++) {",
        "    static const uint32_t z[48] = {0};",
        "    decode_ring_v2(&FQ2_CODES[ci], z, 256, q);",
        "    for (int i = 0; i < 256; i++) if (q[i] != 0) return 11;",
        "  }",
        "  /* Planted pad-bit & V16 width faults MUST be refused */",
        '  { uint32_t b[4] = {0}; if (check_pad_bits_v2(fq2_by_name("fq0p5"), b, 32) == 0) return 12; }',
        '  { uint32_t b[4] = {0}; if (check_pad_bits_v2(fq2_by_name("fq0p5"), b, 96) == 0) return 12; }',
        '  { uint32_t b[8] = {0}; b[7] = 1u; if (check_pad_bits_v2(fq2_by_name("fq2p5"), b, 96) == 0) return 12; }',
        '  { uint32_t b[8] = {0}; b[5] = 1u; if (check_pad_bits_v2(fq2_by_name("fq1p75"), b, 96) == 0) return 12; }',
        '  { uint32_t b[24] = {0}; if (check_pad_bits_v2(fq2_by_name("fq5"), b, 112) == 0) return 12; }',
    ]

    for idx, (cname, rvals, words, q_ref, wu_ref) in enumerate(vectors):
        ws = ", ".join(f"0x{x:08X}u" for x in words)
        qs = ", ".join(str(x) for x in q_ref)
        wus = ", ".join(f"0x{x:08X}u" for x in wu_ref[:8])
        lines += [
            f'  {{ static const uint32_t ww[{len(words)}] = {{{ws}}};',
            f'    static const uint8_t qref[{rvals}] = {{{qs}}};',
            f'    static const uint32_t wref[8] = {{{wus}}};',
            f'    c = fq2_by_name("{cname}"); if (!c) return 2;',
            f'    if (check_pad_bits_v2(c, ww, {rvals}) != 0) {{ fprintf(stderr, "{cname}/{rvals} pad FAIL\\n"); return 5; }}',
            f'    decode_ring_v2(c, ww, {rvals}, q);',
            f'    for (int i = 0; i < {rvals}; i++) {{',
            f'      if (q[i] != qref[i]) {{ fprintf(stderr, "{cname}/{rvals} q[%d] got %u want %u\\n", i, q[i], qref[i]); return 100 + {idx}; }}',
            f'    }}',
            f'    float u = u32_to_f32(c->unit_u32), sr = 0.1375f;',
            f'    for (int i = 0; i < 8; i++) {{',
            f'      float wf = (((float)q[i] - c->centre) * u) * sr;',
            f'      if (f32_to_u32(wf) != wref[i]) {{ fprintf(stderr, "{cname}/{rvals} w[%d] bit mismatch\\n", i); return 200 + {idx}; }}',
            f'    }}',
            f'    /* Exact signed-i8 factored-centre dot equivalence + planted dropped-centre RED */',
            f'    int64_t dot_u = 0, dot_s = 0, sum_a = 0;',
            f'    int needs_xor = (c->centre >= 64.0f);',
            f'    for (int i = 0; i < {rvals}; i++) {{',
            f'      int8_t av = (int8_t)((i * 7 - 31) % 61);',
            f'      if (av == 0) av = 1;',
            f'      sum_a += (int64_t)av;',
            f'      dot_u += (int64_t)q[i] * (int64_t)av;',
            f'      int8_t qs8 = needs_xor ? (int8_t)(q[i] ^ 0x80u) : (int8_t)q[i];',
            f'      dot_s += (int64_t)qs8 * (int64_t)av;',
            f'    }}',
            f'    double exact_u = (double)dot_u - (double)c->centre * (double)sum_a;',
            f'    double exact_s = (double)dot_s - (double)(c->centre - (needs_xor ? 128.0f : 0.0f)) * (double)sum_a;',
            f'    if (fabs(exact_u - exact_s) > 1e-9) {{ fprintf(stderr, "{cname}: signed-i8 mismatch\\n"); return 30; }}',
            f'    if (sum_a != 0 && fabs((double)dot_u - exact_u) < 1e-6) {{ fprintf(stderr, "{cname}: dropped-centre control failed\\n"); return 31; }}',
            f'  }}',
        ]

    # Normative block-128 A8 tie/spike/zero-floor check
    x_hex = ", ".join(f"u32_to_f32(0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08X}u)" for v in x_a8)
    a_ref_s = ", ".join(str(v) for v in a_py_list)
    sc_ref_s = ", ".join(f"0x{v:08X}u" for v in sc_py_u32)
    lines += _block_float_lines(plant_fault)
    lines += [
        f"  {{ float xa[256] = {{{x_hex}}};",
        f"    int8_t ao[256]; float so[2];",
        f"    static const int8_t aref[256] = {{{a_ref_s}}};",
        f"    static const uint32_t sref[2] = {{{sc_ref_s}}};",
        f"    quantize_a8_block128(xa, 256, ao, so);",
        f"    for (int i = 0; i < 256; i++) if (ao[i] != aref[i]) {{ fprintf(stderr, \"A8 tie[%d] got %d want %d\\n\", i, ao[i], aref[i]); return 40; }}",
        f"    for (int b = 0; b < 2; b++) if (f32_to_u32(so[b]) != sref[b]) {{ fprintf(stderr, \"A8 scale[%d] mismatch\\n\", b); return 41; }}",
        f"  }}",
        '  printf("FITQ 2.0 C99 PASS (%d vectors + signed-i8 + A8 ties)\\n", ' + str(len(vectors)) + ');',
        "  return 0;",
        "}",
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        c_file = td_p / "spec20.c"
        exe = td_p / "spec20"
        c_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cc_res = subprocess.run(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_file), "-lm", "-o", str(exe)],
            capture_output=True, text=True,
        )
        if cc_res.returncode != 0:
            print(f"FITQ 2.0 C99 compile FAIL:\n{cc_res.stderr}", file=sys.stderr)
            return 1
        run_res = subprocess.run([str(exe)], capture_output=True, text=True)
        if run_res.returncode != 0:
            print(f"FITQ 2.0 C99 FAIL (rc={run_res.returncode}): {run_res.stderr.strip()}", file=sys.stderr)
            return 1
        print(run_res.stdout.strip())

        # 4. Normative float-free v2 weights_sha256 vector from FORMAT.md
        repo_root = Path(__file__).resolve().parent
        spec_md = repo_root / "FORMAT.md"
        if not spec_md.is_file():
            print(f"FITQ 2.0 FAIL: FITQ 2.0 spec file not found ({spec_md})", file=sys.stderr)
            return 1
        m_vec = re.search(
            r"<!-- weights-sha256-v2:begin -->\s*```[a-z]*\n(.*?)```\s*<!-- weights-sha256-v2:end -->",
            spec_md.read_text(encoding="utf-8"),
            re.S,
        )
        if not m_vec:
            print(f"FITQ 2.0 FAIL: weights-sha256-v2 vector block missing in {spec_md}", file=sys.stderr)
            return 1
        v_lines = dict(line.split(" ", 1) for line in m_vec.group(1).splitlines() if line.strip())
        u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha_vec = {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        }
        tens_vec = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16, "parts": {"bits": "L0.in.q.signs"},
                "role": "signs", "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16], "sign_in": "L0.in.q",
                "tile_order": "input_major", "unit": u_f32, "shard": 1,
            },
        }
        got_vec = logical_weights_sha256(tsha_vec, tens_vec)
        pre_sha = hashlib.sha256(v_lines["preimage"].encode("ascii")).hexdigest()
        if got_vec != v_lines["weights_sha256"] or pre_sha != v_lines["weights_sha256"]:
            print(
                f"FITQ 2.0 FAIL: weights_sha256 vector mismatch: got={got_vec} pre={pre_sha} want={v_lines['weights_sha256']}",
                file=sys.stderr,
            )
            return 1

        # 5. Container v2 safetensors + input-major [K/16, N/16] non-square round-trip + alignment + overwrite check
        from safetensors import safe_open
        s32 = torch.linspace(0.02, 0.2, 32, dtype=torch.float32) + 1e-6
        rec_p8 = Plain8Tensor(
            name="model.language_model.layers.0.self_attn.q_proj.weight",
            layer=0, shape=(32, 32), u8=torch.full((32, 32), 140, dtype=torch.uint8),
            s_row=s32, sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
        )
        cc_fq0p5 = CodeChoice("fq0p5", snapshot="2.0-dev")
        # Non-square 32x16 matrix (2x1 tiles row-major -> 1x2 tiles input-major on disk!)
        w_t0 = np.asarray(_deterministic_words("fq0p5", 256), dtype=np.uint32)
        w_t1 = np.asarray([x ^ 0xA5A55A5A for x in _deterministic_words("fq0p5", 256)], dtype=np.uint32)
        w_grid = np.stack([w_t0, w_t1], axis=0)  # [2, 4]
        st_fq0p5 = rings_to_states(torch.from_numpy(w_grid.astype(np.int64)), cc_fq0p5.L, cc_fq0p5.kS, 16).reshape(2, 1, 16)
        rec_sig = SignVector(key="L0.in.self_attn.k_proj", neg=torch.zeros(16, dtype=torch.bool), block=16)
        rec_pk = PackedTensor(
            name="model.language_model.layers.0.self_attn.k_proj.weight",
            layer=0, shape=(32, 16), states=st_fq0p5,
            s_row=torch.linspace(0.05, 0.25, 32, dtype=torch.float32),
            code=cc_fq0p5.describe(), sign_in="L0.in.self_attn.k_proj", rot_in=16,
            out_neg=None, rot_out=1, role="attn",
        )
        rec_ex = ExactTensor(
            name="model.language_model.layers.0.input_layernorm.weight",
            tensor=torch.ones(32, dtype=torch.bfloat16), role="norm",
        )
        meta_v2 = {"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128}
        d_single, d_sh = td_p / "c_single", td_p / "c_sh"
        d_single.mkdir(); d_sh.mkdir()
        w1 = Writer(d_single, td_p / "sp1", names=NAMES_01)
        for rec in (rec_p8, rec_sig, rec_pk, rec_ex):
            w1.add(rec)
        res1 = w1.close(meta_v2)
        w2 = Writer(d_sh, td_p / "sp2", names=NAMES_01, shard_bytes=512)
        for rec in (rec_p8, rec_sig, rec_pk, rec_ex):
            w2.add(rec)
        res2 = w2.close(meta_v2)
        if weights_sha256_of(d_single) != weights_sha256_of(d_sh):
            print("FITQ 2.0 FAIL: layout-invariant weights_sha256 diverged between single and sharded!", file=sys.stderr)
            return 1
        # Verify stock safetensors.safe_open opens every shard and sees [K/16, N/16, W] = [1, 2, 4] input-major shape
        with safe_open(str(d_single / "model.safetensors"), framework="numpy") as sf:
            arr_st = sf.get_tensor(f"{rec_pk.name}.streams")
            if tuple(arr_st.shape) != (1, 2, 4):
                print(f"FITQ 2.0 FAIL: expected input-major shape (1, 2, 4), got {arr_st.shape}", file=sys.stderr)
                return 1
        for sm in res1["shards"] + res2["shards"]:
            if (sm["data_offset"] % 256) != 0 or (sm["bytes"] % 16384) != 0:
                print(f"FITQ 2.0 FAIL: alignment violation in {sm}", file=sys.stderr)
                return 1
        with fitq_read(d_sh) as f:
            if f.version != FORMAT_VERSION_20 or f.tile_order != "input_major":
                print(f"FITQ 2.0 FAIL: expected v2 input_major, got v{f.version} {f.tile_order}", file=sys.stderr)
                return 1
            if not torch.equal(f.states(rec_pk.name), st_fq0p5):
                print("FITQ 2.0 FAIL: non-square input-major round-trip states mismatch!", file=sys.stderr)
                return 1
        # Crash-safe overwrite refusal
        w3 = Writer(d_sh, td_p / "sp3", names=NAMES_01, shard_bytes=512)
        for rec in (rec_p8, rec_sig, rec_pk, rec_ex):
            w3.add(rec)
        try:
            w3.close(meta_v2)
            print("FITQ 2.0 FAIL: in-place sharded overwrite was not refused!", file=sys.stderr)
            return 1
        except HxFormatError:
            w3.abort()
        # 6. Routed experts of different widths (FORMAT.md section 1.4)
        err = _check_ragged(vectors_dir, exe)
        if err:
            print(f"FITQ 2.0 FAIL: ragged experts: {err}", file=sys.stderr)
            return 1
        print("FITQ 2.0 Ragged experts PASS (decode + expansion + refusals)")
        print("FITQ 2.0 Container PASS (v2 safetensors + input-major + 256B/16KiB alignment + sharded invariance + overwrite guard)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plant-fault", action="store_true", help="Plant a 1-bit fault (must exit 1)")
    args = ap.parse_args()
    return check(plant_fault=args.plant_fault)


if __name__ == "__main__":
    sys.exit(main())
