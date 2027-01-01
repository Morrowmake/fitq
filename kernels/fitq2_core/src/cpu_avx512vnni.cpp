// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 AVX-512 VNNI CPU kernels for zero-VBMI x86_64 (Cascade Lake-X / Xeon).
// ISA: AVX-512 F + DQ + BW + VL + VNNI + F16C + AVX2 + FMA (strictly ZERO VBMI instructions).
//
// Key Cascade Lake-X microarchitectural optimizations:
//   1. Contiguous (band, strip, kt) band128 layout -> sequential 64B cache-line streaming per strip.
//   2. Template-specialized TB in {1..4} + strip-outer loop keeps accumulators resident in ZMM registers.
//   3. Interleaved per-group decode + immediate vpdpbusd (avoids intermediate q[4] stack array).
//   4. 2-op pair-shuffle (vpermd + vpshufb) for ks_c==8, L==32 (fq2/fq3/fq4/fq5/fq6) — reduces Port-5 pressure.
//   5. Zero-vpermt2d slice trick for fq4p5 (wc==20): wc_hi=load(w+4), wc_wrap=alignr(wc0,wc_hi,15).
//   6. Single-register constant shift/perm for f_bits==2 (fq3p5/fq4/fq4p5).
#include "fitq2_core/cpu_avx512vnni.h"

#include <immintrin.h>
#include <cpuid.h>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace fitq2_core::cpu {

static constexpr int FQ0P5  = static_cast<int>(Code::FQ0P5);
static constexpr int FQ0P75 = static_cast<int>(Code::FQ0P75);
static constexpr int FQ1    = static_cast<int>(Code::FQ1);
static constexpr int FQ1P25 = static_cast<int>(Code::FQ1P25);
static constexpr int FQ1P5  = static_cast<int>(Code::FQ1P5);
static constexpr int FQ1P75 = static_cast<int>(Code::FQ1P75);
static constexpr int FQ2    = static_cast<int>(Code::FQ2);
static constexpr int FQ2P5  = static_cast<int>(Code::FQ2P5);
static constexpr int FQ3    = static_cast<int>(Code::FQ3);
static constexpr int FQ3P5  = static_cast<int>(Code::FQ3P5);
static constexpr int FQ4    = static_cast<int>(Code::FQ4);
static constexpr int FQ4P5  = static_cast<int>(Code::FQ4P5);
static constexpr int FQ5    = static_cast<int>(Code::FQ5);
static constexpr int FQ5P5  = static_cast<int>(Code::FQ5P5);
static constexpr int FQ6    = static_cast<int>(Code::FQ6);
static constexpr int PLAIN8 = static_cast<int>(Code::PLAIN8);
static constexpr auto& kCodeMeta = kCodeTable;

template <int C>
static inline void decode_tile_scalar(const uint32_t* w, uint8_t out[256]) {
    decode_tile_ref_u8(static_cast<Code>(C), w, out);
}

bool has_avx512_vnni() noexcept {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if ((ecx & (1u << 27)) == 0) return false;  // OSXSAVE
    if ((ecx & (1u << 29)) == 0) return false;  // F16C
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;  // XMM + YMM + OPMASK + ZMM
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool f  = (ebx & (1u << 16)) != 0;
    const bool dq = (ebx & (1u << 17)) != 0;
    const bool bw = (ebx & (1u << 30)) != 0;
    const bool vl = (ebx & (1u << 31)) != 0;
    const bool vnni = (ecx & (1u << 11)) != 0;
    return f && dq && bw && vl && vnni;
}

#define FITQ2_AVX512_ATTR __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))

namespace {

// Horizontal 4-way sum of 4 int32 ZMMs (each holding 4 rows x 4 partial int32s) -> 1 ZMM [row0..row15].
FITQ2_AVX512_ATTR static inline __m512i reduce_4zmm_to_16rows(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
    const __m512i u0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
    const __m512i u1 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
    const __m512i v  = _mm512_add_epi32(_mm512_unpacklo_epi64(u0, u1), _mm512_unpackhi_epi64(u0, u1));
    const __m512i perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_permutexvar_epi32(perm, v);
}

// In-register 16-point FWHT inside one FP32 ZMM.
FITQ2_AVX512_ATTR static inline __m512 fwht16_zmm(__m512 v) {
    __m512 p;
    p = _mm512_shuffle_ps(v, v, 0xB1);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xAAAAu, p, v);
    p = _mm512_shuffle_ps(v, v, 0x4E);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xCCCCu, p, v);
    p = _mm512_shuffle_f32x4(v, v, 0xB1);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xF0F0u, p, v);
    p = _mm512_shuffle_f32x4(v, v, 0x4E);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xFF00u, p, v);
    return v;
}

// In-register 128-point FWHT across 8 FP32 ZMMs + norm + optional out_signs bitmask.
FITQ2_AVX512_ATTR static inline void finalize_blk128_avx512(__m512 z[8], int rot_out, const uint32_t* out_signs, int row_base) {
    if (rot_out >= 16) {
        for (int b = 0; b < 8; ++b) z[b] = fwht16_zmm(z[b]);
    }
    if (rot_out >= 32) {
        for (int b = 0; b < 8; b += 2) {
            const __m512 a = _mm512_add_ps(z[b], z[b + 1]);
            const __m512 d = _mm512_sub_ps(z[b], z[b + 1]);
            z[b] = a; z[b + 1] = d;
        }
    }
    if (rot_out >= 64) {
        for (int b = 0; b < 8; b += 4) {
            for (int j = 0; j < 2; ++j) {
                const __m512 a = _mm512_add_ps(z[b + j], z[b + j + 2]);
                const __m512 d = _mm512_sub_ps(z[b + j], z[b + j + 2]);
                z[b + j] = a; z[b + j + 2] = d;
            }
        }
    }
    if (rot_out >= 128) {
        for (int j = 0; j < 4; ++j) {
            const __m512 a = _mm512_add_ps(z[j], z[j + 4]);
            const __m512 d = _mm512_sub_ps(z[j], z[j + 4]);
            z[j] = a; z[j + 4] = d;
        }
    }
    if (rot_out > 1) {
        const __m512 vnorm = _mm512_set1_ps(1.0f / std::sqrt(static_cast<float>(rot_out)));
        for (int b = 0; b < 8; ++b) z[b] = _mm512_mul_ps(z[b], vnorm);
    }
    if (out_signs) {
        const __m512i vsign = _mm512_set1_epi32(static_cast<int>(0x80000000u));
        for (int b = 0; b < 8; ++b) {
            const int r = row_base + b * 16;
            const uint32_t w = out_signs[r >> 5];
            const __mmask16 m = static_cast<__mmask16>((w >> (r & 31)) & 0xFFFFu);
            z[b] = _mm512_castsi512_ps(_mm512_mask_xor_epi32(_mm512_castps_si512(z[b]), m, _mm512_castps_si512(z[b]), vsign));
        }
    }
}

// Compile-time precomputed tables for V=4 codes.
template <int C>
struct GroupTablesV4 {
    using S = Spec<C>;
    alignas(64) int32_t hi_idx[4][16];
    alignas(64) int32_t lo_idx[4][16];
    alignas(64) int32_t sh_l[4][16];
    alignas(64) int32_t sh_r[4][16];
    // For ks_c==8, L==32: pair indices placing [w[j], w[j+1]] into bytes 0..7 of each 128-bit lane
    alignas(64) int32_t pair8_idx[4][16];
    // For wc==20 (fq2p5/fq4p5): remapped single-ZMM indices (g==0 into wc_wrap=[w19,w0..14], g>=1 into wc_hi=[w4..19])
    alignas(64) int32_t hi20_idx[4][16];
    alignas(64) int32_t lo20_idx[4][16];
    // Fine tables (only used for f_bits in {1, 3, 4})
    alignas(64) int32_t f0_idx[4][16];
    alignas(64) int32_t f1_idx[4][16];
    alignas(64) int32_t fs0[4][16];
    alignas(64) int32_t fs1[4][16];
    alignas(64) uint32_t fm0[4][16];
    alignas(64) uint32_t fm1[4][16];

    constexpr GroupTablesV4()
        : hi_idx{}, lo_idx{}, sh_l{}, sh_r{}, pair8_idx{}, hi20_idx{}, lo20_idx{},
          f0_idx{}, f1_idx{}, fs0{}, fs1{}, fm0{}, fm1{} {
        constexpr int B = 64 * S::ks_c;
        for (int g = 0; g < 4; ++g) {
            // Pair indices for ks_c==8, L==32: lane k (k=0..3) needs (w[(4*g + k - 1)&15], w[(4*g + k)&15])
            for (int k = 0; k < 4; ++k) {
                const int w_prev = (4 * g + k + 15) & 15;
                const int w_curr = (4 * g + k) & 15;
                pair8_idx[g][4 * k + 0] = w_prev;
                pair8_idx[g][4 * k + 1] = w_curr;
                pair8_idx[g][4 * k + 2] = 0;
                pair8_idx[g][4 * k + 3] = 0;
            }
            for (int i = 0; i < 16; ++i) {
                const int t = g * 16 + i;
                int bit = (t + 1) * S::ks_c - S::L;
                if (bit < 0) bit += B;
                const int j = bit >> 5;
                const int off = bit & 31;
                const int j2 = (j + 1 == S::wc) ? 0 : (j + 1);
                hi_idx[g][i] = j;
                lo_idx[g][i] = j2;
                sh_l[g][i] = off;
                sh_r[g][i] = 32 - off;

                if constexpr (S::wc == 20) {
                    if (g == 0) {
                        // wc_wrap = [w[19], w[0], w[1], ..., w[14]] -> w[19] is at 0, w[k] (k<=14) is at k+1
                        hi20_idx[g][i] = (j == 19) ? 0 : (j + 1);
                        lo20_idx[g][i] = (j2 == 19) ? 0 : (j2 + 1);
                    } else {
                        // wc_hi = [w[4], w[5], ..., w[19]] -> w[k] (k>=4) is at k-4; note t=63 has off=0, j=19, j2=0 (masked out since sr=32 -> 0)
                        hi20_idx[g][i] = (j >= 4) ? (j - 4) : 0;
                        lo20_idx[g][i] = (j2 >= 4) ? (j2 - 4) : 0;
                    }
                }

                if constexpr (S::f_bits == 1) {
                    f0_idx[g][i] = t >> 3;
                    fs0[g][i] = t & 7;
                } else if constexpr (S::f_bits == 2) {
                    f0_idx[g][i] = (t >> 2) & 3;
                    fs0[g][i] = 2 * (t & 3);
                } else if constexpr (S::f_bits == 3) {
                    const int grp = 3 * (t >> 3), s = t & 7;
                    if (s < 6) {
                        f0_idx[g][i] = grp + (s >> 1);
                        f1_idx[g][i] = 0;
                        fs0[g][i] = 3 * (s & 1);
                        fs1[g][i] = 0;
                        fm0[g][i] = 0x07070707u;
                        fm1[g][i] = 0u;
                    } else if (s == 6) {
                        f0_idx[g][i] = grp;
                        f1_idx[g][i] = grp + 1;
                        fs0[g][i] = 6;
                        fs1[g][i] = 4;
                        fm0[g][i] = 0x03030303u;
                        fm1[g][i] = 0x04040404u;
                    } else {
                        f0_idx[g][i] = grp + 1;
                        f1_idx[g][i] = grp + 2;
                        fs0[g][i] = 7;
                        fs1[g][i] = 5;
                        fm0[g][i] = 0x01010101u;
                        fm1[g][i] = 0x06060606u;
                    }
                } else if constexpr (S::f_bits == 4) {
                    f0_idx[g][i] = (t >> 1) & 15;
                    fs0[g][i] = 4 * (t & 1);
                }
            }
        }
    }
};

template <int C>
static constexpr GroupTablesV4<C> kTabV4{};

// GCC 13 workaround: full zmm0..31 ("v") on all 3 operands eliminates zmm16..31 <-> zmm0..15 copy storms at TB >= 2.
// AT&T operand order: vpdpbusd s8_a(%2), u8_w(%1), acc(%0)
template <int TB>
FITQ2_AVX512_ATTR static inline __m512i dpbusd_zmm(__m512i acc, __m512i u8_w, __m512i s8_a) {
    if constexpr (TB >= 2) {
        asm("vpdpbusd %2, %1, %0" : "+v"(acc) : "v"(u8_w), "v"(s8_a));
        return acc;
    } else {
        return _mm512_dpbusd_epi32(acc, u8_w, s8_a);
    }
}

// Hash + fine-bit decode starting from pre-extracted 32-bit trellis state words x.
template <int C, int G>
FITQ2_AVX512_ATTR static inline __m512i decode_hash_fine_v4_avx512(
    const uint32_t* w,
    __m512i x,
    __m512i wf0,
    __m512i wf1,
    __m512i vk0,
    __m512i vk1,
    __m512i v0f
) {
    using S = Spec<C>;
    const auto& T = kTabV4<C>;

    // Coarse decode via lo_nib + hi_nib (identical to A - 15*((A>>4)&0x0F))
    const __m512i A = _mm512_mullo_epi32(x, vk0);
    const __m512i loA = _mm512_and_si512(A, v0f);
    const __m512i hiA = _mm512_and_si512(_mm512_srli_epi16(A, 4), v0f);
    __m512i c = _mm512_add_epi8(loA, hiA);
    if constexpr (S::mode == 2) {
        const __m512i B = _mm512_mullo_epi32(x, vk1);
        c = _mm512_add_epi8(c, _mm512_and_si512(B, v0f));
    } else if constexpr (S::mode == 3) {
        const __m512i B = _mm512_mullo_epi32(x, vk1);
        const __m512i loB = _mm512_and_si512(B, v0f);
        const __m512i hiB = _mm512_and_si512(_mm512_srli_epi16(B, 4), v0f);
        c = _mm512_add_epi8(c, _mm512_add_epi8(loB, hiB));
    }

    if constexpr (S::f_bits == 0) {
        return c;
    } else if constexpr (S::f_bits == 1) {
        const __m512i lut_f8 = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8));
        const __m512i fw = _mm512_permutexvar_epi32(_mm512_load_si512(T.f0_idx[G]), wf0);
        const __m512i f = _mm512_and_si512(_mm512_srlv_epi32(fw, _mm512_load_si512(T.fs0[G])), _mm512_set1_epi8(0x01));
        return _mm512_add_epi8(c, _mm512_shuffle_epi8(lut_f8, f));
    } else if constexpr (S::f_bits == 2) {
        // Constant 1-reg index & shift across all 4 groups; 16B load per group directly from w + S::wc + 4*G
        const __m512i fidx2 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m512i fsh2  = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 2, 4, 6));
        const __m512i v03   = _mm512_set1_epi8(0x03);
        const __m512i lut_f4 = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12));
        const __m512i fg = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + S::wc + 4 * G)));
        const __m512i fw = _mm512_permutexvar_epi32(fidx2, fg);
        const __m512i f = _mm512_and_si512(_mm512_srlv_epi32(fw, fsh2), v03);
        return _mm512_add_epi8(c, _mm512_shuffle_epi8(lut_f4, f));
    } else if constexpr (S::f_bits == 3) {
        const __m512i lut_f7 = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 7, 14, 21, 28, 35, 42, 49, 0, 7, 14, 21, 28, 35, 42, 49));
        const __m512i fw0 = _mm512_permutex2var_epi32(wf0, _mm512_load_si512(T.f0_idx[G]), wf1);
        const __m512i fw1 = _mm512_permutex2var_epi32(wf0, _mm512_load_si512(T.f1_idx[G]), wf1);
        const __m512i p0 = _mm512_and_si512(_mm512_srlv_epi32(fw0, _mm512_load_si512(T.fs0[G])), _mm512_load_si512(T.fm0[G]));
        const __m512i p1 = _mm512_and_si512(_mm512_srlv_epi32(fw1, _mm512_load_si512(T.fs1[G])), _mm512_load_si512(T.fm1[G]));
        const __m512i f = _mm512_or_si512(p0, p1);
        const __m512i c2 = _mm512_add_epi8(c, c);
        const __m512i c4 = _mm512_add_epi8(c2, c2);
        return _mm512_add_epi8(c4, _mm512_shuffle_epi8(lut_f7, f));
    } else {
        const __m512i lut_f4 = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60));
        const __m512i wsrc = (G < 2) ? wf0 : wf1;
        const __m512i fw = _mm512_permutexvar_epi32(_mm512_load_si512(T.f0_idx[G]), wsrc);
        const __m512i f = _mm512_and_si512(_mm512_srlv_epi32(fw, _mm512_load_si512(T.fs0[G])), v0f);
        const __m512i c3 = _mm512_add_epi8(c, _mm512_add_epi8(c, c));
        return _mm512_add_epi8(c3, _mm512_shuffle_epi8(lut_f4, f));
    }
}

// Decode ONE group g in {0..3} (64 u8 weights = 4 rows x 16 cols) of a V=4 tile.
template <int C, int G>
FITQ2_AVX512_ATTR static inline __m512i decode_group_v4_avx512(
    const uint32_t* w,
    __m512i wc_a,    // wc0 (for wc<=16) or wc_wrap (for wc==20, G==0) or wc_hi (for wc==20, G>=1)
    __m512i wf0,
    __m512i wf1,
    __m512i vk0,
    __m512i vk1,
    __m512i v0f
) {
    using S = Spec<C>;
    const auto& T = kTabV4<C>;

    __m512i x;
    if constexpr (S::ks_c == 8 && S::L == 32) {
        // 2-op pair-shuffle (1x vpermd + 1x vpshufb): 2.5x fewer ops than 2x vpermd + 2x vpshufb + vpor
        const __m512i shuf_be8 = _mm512_broadcast_i32x4(_mm_setr_epi8(
            7, 0, 1, 2,  6, 7, 0, 1,  5, 6, 7, 0,  4, 5, 6, 7));
        const __m512i pairs = _mm512_permutexvar_epi32(_mm512_load_si512(T.pair8_idx[G]), wc_a);
        x = _mm512_shuffle_epi8(pairs, shuf_be8);
    } else if constexpr (S::wc == 20) {
        // Zero-vpermt2d path: wc_a is wc_wrap for G==0 and wc_hi=load(w+4) for G>=1!
        const __m512i hi = _mm512_permutexvar_epi32(_mm512_load_si512(T.hi20_idx[G]), wc_a);
        const __m512i lo = _mm512_permutexvar_epi32(_mm512_load_si512(T.lo20_idx[G]), wc_a);
        const __m512i sl = _mm512_load_si512(T.sh_l[G]);
        const __m512i sr = _mm512_load_si512(T.sh_r[G]);
        x = _mm512_or_si512(_mm512_sllv_epi32(hi, sl), _mm512_srlv_epi32(lo, sr));
    } else {
        const __m512i hi = _mm512_permutexvar_epi32(_mm512_load_si512(T.hi_idx[G]), wc_a);
        const __m512i lo = _mm512_permutexvar_epi32(_mm512_load_si512(T.lo_idx[G]), wc_a);
        const __m512i sl = _mm512_load_si512(T.sh_l[G]);
        const __m512i sr = _mm512_load_si512(T.sh_r[G]);
        x = _mm512_or_si512(_mm512_sllv_epi32(hi, sl), _mm512_srlv_epi32(lo, sr));
        if constexpr (S::L == 24) {
            x = _mm512_srli_epi32(x, 8);
        }
    }
    return decode_hash_fine_v4_avx512<C, G>(w, x, wf0, wf1, vk0, vk1, v0f);
}

// Decode + immediate vpdpbusd for 1 tile across TB tokens (zero q[4] array -> zero ZMM spills).
template <int TB>
FITQ2_AVX512_ATTR static inline void dpbusd_decoded_tile_tb(
    const __m512i q[4],
    const __m512i va[TB],
    __m512i acc0[TB],
    __m512i acc1[TB],
    __m512i acc2[TB],
    __m512i acc3[TB]
) {
    for (int t = 0; t < TB; ++t) {
        acc0[t] = dpbusd_zmm<TB>(acc0[t], q[0], va[t]);
        acc1[t] = dpbusd_zmm<TB>(acc1[t], q[1], va[t]);
        acc2[t] = dpbusd_zmm<TB>(acc2[t], q[2], va[t]);
        acc3[t] = dpbusd_zmm<TB>(acc3[t], q[3], va[t]);
    }
}

template <int C, int TB>
FITQ2_AVX512_ATTR static inline void decode_and_dpbusd_tile(
    const uint32_t* w,
    const __m512i va[TB],
    __m512i acc0[TB],
    __m512i acc1[TB],
    __m512i acc2[TB],
    __m512i acc3[TB],
    __m512i vk0,
    __m512i vk1,
    __m512i v0f
) {
    using S = Spec<C>;
    if constexpr (C == PLAIN8) {
        const __m512i q0 = _mm512_loadu_si512(w + 0);
        const __m512i q1 = _mm512_loadu_si512(w + 16);
        const __m512i q2 = _mm512_loadu_si512(w + 32);
        const __m512i q3 = _mm512_loadu_si512(w + 48);
        for (int t = 0; t < TB; ++t) {
            acc0[t] = dpbusd_zmm<TB>(acc0[t], q0, va[t]);
            acc1[t] = dpbusd_zmm<TB>(acc1[t], q1, va[t]);
            acc2[t] = dpbusd_zmm<TB>(acc2[t], q2, va[t]);
            acc3[t] = dpbusd_zmm<TB>(acc3[t], q3, va[t]);
        }
        return;
    }
    if constexpr (S::V != 4) {
        alignas(64) uint8_t tmp[256];
        decode_tile_scalar<C>(w, tmp);
        const __m512i q0 = _mm512_load_si512(tmp + 0);
        const __m512i q1 = _mm512_load_si512(tmp + 64);
        const __m512i q2 = _mm512_load_si512(tmp + 128);
        const __m512i q3 = _mm512_load_si512(tmp + 192);
        for (int t = 0; t < TB; ++t) {
            acc0[t] = dpbusd_zmm<TB>(acc0[t], q0, va[t]);
            acc1[t] = dpbusd_zmm<TB>(acc1[t], q1, va[t]);
            acc2[t] = dpbusd_zmm<TB>(acc2[t], q2, va[t]);
            acc3[t] = dpbusd_zmm<TB>(acc3[t], q3, va[t]);
        }
        return;
    }

    __m512i wc_g0, wc_g123;
    if constexpr (S::wc == 20) {
        const __m512i wc0 = _mm512_loadu_si512(w);
        wc_g123 = _mm512_loadu_si512(w + 4);          // w[4..19]
        wc_g0 = _mm512_alignr_epi32(wc0, wc_g123, 15); // [w[19], w[0..14]]
    } else {
        wc_g0 = _mm512_loadu_si512(w);
        wc_g123 = wc_g0;
    }

    __m512i wf0 = _mm512_setzero_si512();
    __m512i wf1 = _mm512_setzero_si512();
    if constexpr (S::f_bits == 1) {
        wf0 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S::wc)));
    } else if constexpr (S::f_bits == 3) {
        wf0 = _mm512_loadu_si512(w + S::wc);
        wf1 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S::wc + 16)));
    } else if constexpr (S::f_bits == 4) {
        wf0 = _mm512_loadu_si512(w + S::wc);
        wf1 = _mm512_loadu_si512(w + S::wc + 16);
    }

    if constexpr (S::wc == 20 && TB >= 2) {
        // valignd $3 eliminates all 4 lo20_idx table loads/ZMMs under TB>=2 register pressure (0-bit exact!)
        const auto& T = kTabV4<C>;
        const __m512i vsl = _mm512_load_si512(T.sh_l[0]);
        const __m512i vsr = _mm512_load_si512(T.sh_r[0]);
        const __m512i h0 = _mm512_permutexvar_epi32(_mm512_load_si512(T.hi20_idx[0]), wc_g0);
        const __m512i h1 = _mm512_permutexvar_epi32(_mm512_load_si512(T.hi20_idx[1]), wc_g123);
        const __m512i x0 = _mm512_or_si512(_mm512_sllv_epi32(h0, vsl), _mm512_srlv_epi32(_mm512_alignr_epi32(h1, h0, 3), vsr));
        const __m512i q0 = decode_hash_fine_v4_avx512<C, 0>(w, x0, wf0, wf1, vk0, vk1, v0f);
        for (int t = 0; t < TB; ++t) acc0[t] = dpbusd_zmm<TB>(acc0[t], q0, va[t]);

        const __m512i h2 = _mm512_permutexvar_epi32(_mm512_load_si512(T.hi20_idx[2]), wc_g123);
        const __m512i x1 = _mm512_or_si512(_mm512_sllv_epi32(h1, vsl), _mm512_srlv_epi32(_mm512_alignr_epi32(h2, h1, 3), vsr));
        const __m512i q1 = decode_hash_fine_v4_avx512<C, 1>(w, x1, wf0, wf1, vk0, vk1, v0f);
        for (int t = 0; t < TB; ++t) acc1[t] = dpbusd_zmm<TB>(acc1[t], q1, va[t]);

        const __m512i h3 = _mm512_permutexvar_epi32(_mm512_load_si512(T.hi20_idx[3]), wc_g123);
        const __m512i x2 = _mm512_or_si512(_mm512_sllv_epi32(h2, vsl), _mm512_srlv_epi32(_mm512_alignr_epi32(h3, h2, 3), vsr));
        const __m512i q2 = decode_hash_fine_v4_avx512<C, 2>(w, x2, wf0, wf1, vk0, vk1, v0f);
        for (int t = 0; t < TB; ++t) acc2[t] = dpbusd_zmm<TB>(acc2[t], q2, va[t]);

        const __m512i x3 = _mm512_or_si512(_mm512_sllv_epi32(h3, vsl), _mm512_srlv_epi32(_mm512_alignr_epi32(h0, h3, 3), vsr));
        const __m512i q3 = decode_hash_fine_v4_avx512<C, 3>(w, x3, wf0, wf1, vk0, vk1, v0f);
        for (int t = 0; t < TB; ++t) acc3[t] = dpbusd_zmm<TB>(acc3[t], q3, va[t]);
        return;
    }

    const __m512i q0 = decode_group_v4_avx512<C, 0>(w, wc_g0, wf0, wf1, vk0, vk1, v0f);
    for (int t = 0; t < TB; ++t) acc0[t] = dpbusd_zmm<TB>(acc0[t], q0, va[t]);

    const __m512i q1 = decode_group_v4_avx512<C, 1>(w, wc_g123, wf0, wf1, vk0, vk1, v0f);
    for (int t = 0; t < TB; ++t) acc1[t] = dpbusd_zmm<TB>(acc1[t], q1, va[t]);

    const __m512i q2 = decode_group_v4_avx512<C, 2>(w, wc_g123, wf0, wf1, vk0, vk1, v0f);
    for (int t = 0; t < TB; ++t) acc2[t] = dpbusd_zmm<TB>(acc2[t], q2, va[t]);

    const __m512i q3 = decode_group_v4_avx512<C, 3>(w, wc_g123, wf0, wf1, vk0, vk1, v0f);
    for (int t = 0; t < TB; ++t) acc3[t] = dpbusd_zmm<TB>(acc3[t], q3, va[t]);
}

template <int C>
FITQ2_AVX512_ATTR static inline void decode_tile_any_avx512(const uint32_t* w, __m512i out_q[4]) {
    using S = Spec<C>;
    if constexpr (C == PLAIN8) {
        out_q[0] = _mm512_loadu_si512(w + 0);
        out_q[1] = _mm512_loadu_si512(w + 16);
        out_q[2] = _mm512_loadu_si512(w + 32);
        out_q[3] = _mm512_loadu_si512(w + 48);
        return;
    }
    if constexpr (S::V != 4) {
        alignas(64) uint8_t tmp[256];
        decode_tile_scalar<C>(w, tmp);
        out_q[0] = _mm512_load_si512(tmp + 0);
        out_q[1] = _mm512_load_si512(tmp + 64);
        out_q[2] = _mm512_load_si512(tmp + 128);
        out_q[3] = _mm512_load_si512(tmp + 192);
        return;
    }
    const __m512i vk0 = _mm512_broadcast_i32x4(_mm_setr_epi32(
        static_cast<int>(kHashK0[0]), static_cast<int>(kHashK0[1]), static_cast<int>(kHashK0[2]), static_cast<int>(kHashK0[3])));
    const __m512i vk1 = _mm512_broadcast_i32x4(_mm_setr_epi32(
        static_cast<int>(kHashK1[0]), static_cast<int>(kHashK1[1]), static_cast<int>(kHashK1[2]), static_cast<int>(kHashK1[3])));
    const __m512i v0f = _mm512_set1_epi8(0x0F);

    __m512i wc_g0, wc_g123;
    if constexpr (S::wc == 20) {
        const __m512i wc0 = _mm512_loadu_si512(w);
        wc_g123 = _mm512_loadu_si512(w + 4);
        wc_g0 = _mm512_alignr_epi32(wc0, wc_g123, 15);
    } else {
        wc_g0 = _mm512_loadu_si512(w);
        wc_g123 = wc_g0;
    }
    __m512i wf0 = _mm512_setzero_si512(), wf1 = _mm512_setzero_si512();
    if constexpr (S::f_bits == 1) {
        wf0 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S::wc)));
    } else if constexpr (S::f_bits == 3) {
        wf0 = _mm512_loadu_si512(w + S::wc);
        wf1 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S::wc + 16)));
    } else if constexpr (S::f_bits == 4) {
        wf0 = _mm512_loadu_si512(w + S::wc);
        wf1 = _mm512_loadu_si512(w + S::wc + 16);
    }
    out_q[0] = decode_group_v4_avx512<C, 0>(w, wc_g0, wf0, wf1, vk0, vk1, v0f);
    out_q[1] = decode_group_v4_avx512<C, 1>(w, wc_g123, wf0, wf1, vk0, vk1, v0f);
    out_q[2] = decode_group_v4_avx512<C, 2>(w, wc_g123, wf0, wf1, vk0, vk1, v0f);
    out_q[3] = decode_group_v4_avx512<C, 3>(w, wc_g123, wf0, wf1, vk0, vk1, v0f);
}

// Zero-spill strip-outer kernel specialized on TB in {1..4}.
// In BAND_PACKED mode, layout is ((band_idx * 8 + s) * k_tiles + k_tile) * W -> 100% contiguous per strip!
template <int C, bool BAND_PACKED, int TB>
FITQ2_AVX512_ATTR static void matmul_a8_avx512_tb(
    const uint32_t* tiles,
    const float* s_row,
    float unit,
    int N,
    int K,
    int b0,
    int r0,
    int r1,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_sum,
    const uint32_t* out_signs,
    int rot_out,
    int32_t* dot_u8_out,
    float* y_rot_out,
    float* y_out
) {
    using S = Spec<C>;
    constexpr int W = S::words;
    const int n_tiles = N / 16;
    const int k_tiles = K / 16;
    const int k_blocks = K / 128;
    const __m512 vcentre = _mm512_set1_ps(S::centre);
    const __m512 vunit = _mm512_set1_ps(unit);
    const __m512i vk0 = _mm512_broadcast_i32x4(_mm_setr_epi32(
        static_cast<int>(kHashK0[0]), static_cast<int>(kHashK0[1]), static_cast<int>(kHashK0[2]), static_cast<int>(kHashK0[3])));
    const __m512i vk1 = _mm512_broadcast_i32x4(_mm_setr_epi32(
        static_cast<int>(kHashK1[0]), static_cast<int>(kHashK1[1]), static_cast<int>(kHashK1[2]), static_cast<int>(kHashK1[3])));
    const __m512i v0f = _mm512_set1_epi8(0x0F);

    for (int rb = r0; rb < r1; rb += 128) {
        const int band_idx = rb >> 7;
        const int nt0 = rb >> 4;
        alignas(64) float z_buf[TB][8][16];

        // Strip-outer: streams 100% contiguously across all K tiles of strip s!
        for (int s = 0; s < 8; ++s) {
            __m512 facc[TB];
            for (int t = 0; t < TB; ++t) facc[t] = _mm512_setzero_ps();

            const uint32_t* strip_ptr = BAND_PACKED
                ? (tiles + static_cast<size_t>(band_idx * 8 + s) * k_tiles * W)
                : nullptr;

            for (int kb = 0; kb < k_blocks; ++kb) {
                __m512i acc0[TB], acc1[TB], acc2[TB], acc3[TB];
                for (int t = 0; t < TB; ++t) {
                    acc0[t] = _mm512_setzero_si512();
                    acc1[t] = _mm512_setzero_si512();
                    acc2[t] = _mm512_setzero_si512();
                    acc3[t] = _mm512_setzero_si512();
                }

                #pragma GCC unroll 1
                for (int kt = 0; kt < 8; ++kt) {
                    const int k_tile = kb * 8 + kt;
                    const uint32_t* tptr = BAND_PACKED
                        ? (strip_ptr + static_cast<size_t>(k_tile) * W)
                        : (tiles + (static_cast<size_t>(k_tile) * n_tiles + (nt0 + s)) * W);
                    if constexpr (BAND_PACKED) {
                        // Sequential prefetch 6 tiles (~864 B) ahead for DDR4 latency hiding
                        const char* pf = reinterpret_cast<const char*>(tptr + 6 * W);
                        _mm_prefetch(pf, _MM_HINT_T0);
                        _mm_prefetch(pf + 64, _MM_HINT_T0);
                        if constexpr (W * 4 > 128) _mm_prefetch(pf + 128, _MM_HINT_T0);
                    }
                    __m512i va[TB];
                    for (int t = 0; t < TB; ++t) {
                        const int8_t* xp = x_q + static_cast<size_t>(b0 + t) * K + k_tile * 16;
                        va[t] = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp)));
                    }
                    decode_and_dpbusd_tile<C, TB>(tptr, va, acc0, acc1, acc2, acc3, vk0, vk1, v0f);
                }

                for (int t = 0; t < TB; ++t) {
                    const __m512i dot16 = reduce_4zmm_to_16rows(acc0[t], acc1[t], acc2[t], acc3[t]);
                    if (dot_u8_out) {
                        int32_t* dst = dot_u8_out + (static_cast<size_t>(b0 + t) * k_blocks + kb) * N + rb + s * 16;
                        _mm512_storeu_si512(dst, dot16);
                    }
                    const __m512 vsc = _mm512_set1_ps(x_scale[static_cast<size_t>(b0 + t) * k_blocks + kb]);
                    const __m512 vsum = _mm512_set1_ps(static_cast<float>(x_sum[static_cast<size_t>(b0 + t) * k_blocks + kb]));
                    const __m512 vdot = _mm512_fnmadd_ps(vcentre, vsum, _mm512_cvtepi32_ps(dot16));
                    facc[t] = _mm512_fmadd_ps(vdot, vsc, facc[t]);
                }
            }

            const __m512 vsr = _mm512_mul_ps(_mm512_loadu_ps(s_row + rb + s * 16), vunit);
            for (int t = 0; t < TB; ++t) {
                const __m512 yr = _mm512_mul_ps(facc[t], vsr);
                _mm512_store_ps(z_buf[t][s], yr);
                if (y_rot_out) {
                    _mm512_storeu_ps(y_rot_out + static_cast<size_t>(b0 + t) * N + rb + s * 16, yr);
                }
            }
        }

        if (y_out) {
            for (int t = 0; t < TB; ++t) {
                __m512 z[8];
                for (int s = 0; s < 8; ++s) z[s] = _mm512_load_ps(z_buf[t][s]);
                finalize_blk128_avx512(z, rot_out, out_signs, rb);
                for (int s = 0; s < 8; ++s) {
                    _mm512_storeu_ps(y_out + static_cast<size_t>(b0 + t) * N + rb + s * 16, z[s]);
                }
            }
        }
    }
}

// L1-resident tile-decode-once kernel for prefill batches (batch > 4):
// Decodes each 8-tile (16x128) weight block ONCE into a 2 KiB L1 buffer, then sweeps
// up to B_TILE tokens in zero-spill TB=4/rem vpdpbusd microbatches.
// 0-bit identical to TB=4 (identical kt=0..7 integer sums and identical kb=0..k_blocks-1 FP32 FMA order).
template <int C, bool BAND_PACKED>
FITQ2_AVX512_ATTR static void matmul_a8_avx512_batched_reuse(
    const uint32_t* tiles,
    const float* s_row,
    float unit,
    int N,
    int K,
    int batch,
    int r0,
    int r1,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_sum,
    const uint32_t* out_signs,
    int rot_out,
    int32_t* dot_u8_out,
    float* y_rot_out,
    float* y_out
) {
    using S = Spec<C>;
    constexpr int W = S::words;
    constexpr int B_TILE = 64;
    const int n_tiles = N / 16;
    const int k_tiles = K / 16;
    const int k_blocks = K / 128;
    const __m512 vcentre = _mm512_set1_ps(S::centre);
    const __m512 vunit = _mm512_set1_ps(unit);

    auto run_sub_tb = [&](auto tb_tag, int b0, int kb, const __m512i q_blk[8][4],
                          int rb, int s, float facc_buf[B_TILE][16], int b_off) {
        constexpr int TB = decltype(tb_tag)::value;
        __m512i acc0[TB], acc1[TB], acc2[TB], acc3[TB];
        for (int t = 0; t < TB; ++t) {
            acc0[t] = _mm512_setzero_si512();
            acc1[t] = _mm512_setzero_si512();
            acc2[t] = _mm512_setzero_si512();
            acc3[t] = _mm512_setzero_si512();
        }
        #pragma GCC unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = kb * 8 + kt;
            __m512i va[TB];
            for (int t = 0; t < TB; ++t) {
                const int8_t* xp = x_q + static_cast<size_t>(b0 + t) * K + k_tile * 16;
                va[t] = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp)));
            }
            dpbusd_decoded_tile_tb<TB>(q_blk[kt], va, acc0, acc1, acc2, acc3);
        }
        for (int t = 0; t < TB; ++t) {
            const __m512i dot16 = reduce_4zmm_to_16rows(acc0[t], acc1[t], acc2[t], acc3[t]);
            if (dot_u8_out) {
                int32_t* dst = dot_u8_out + (static_cast<size_t>(b0 + t) * k_blocks + kb) * N + rb + s * 16;
                _mm512_storeu_si512(dst, dot16);
            }
            const __m512 vsc = _mm512_set1_ps(x_scale[static_cast<size_t>(b0 + t) * k_blocks + kb]);
            const __m512 vsum = _mm512_set1_ps(static_cast<float>(x_sum[static_cast<size_t>(b0 + t) * k_blocks + kb]));
            const __m512 vdot = _mm512_fnmadd_ps(vcentre, vsum, _mm512_cvtepi32_ps(dot16));
            __m512 fa = _mm512_load_ps(facc_buf[b_off + t]);
            fa = _mm512_fmadd_ps(vdot, vsc, fa);
            _mm512_store_ps(facc_buf[b_off + t], fa);
        }
    };

    for (int bt0 = 0; bt0 < batch; bt0 += B_TILE) {
        const int bn = (batch - bt0 < B_TILE) ? (batch - bt0) : B_TILE;
        for (int rb = r0; rb < r1; rb += 128) {
            const int band_idx = rb >> 7;
            const int nt0 = rb >> 4;
            alignas(64) float z_buf[B_TILE][8][16];

            for (int s = 0; s < 8; ++s) {
                alignas(64) float facc_buf[B_TILE][16];
                const __m512 vzero = _mm512_setzero_ps();
                for (int t = 0; t < bn; ++t) _mm512_store_ps(facc_buf[t], vzero);

                const uint32_t* strip_ptr = BAND_PACKED
                    ? (tiles + static_cast<size_t>(band_idx * 8 + s) * k_tiles * W)
                    : nullptr;

                for (int kb = 0; kb < k_blocks; ++kb) {
                    alignas(64) __m512i q_blk[8][4];
                    for (int kt = 0; kt < 8; ++kt) {
                        const int k_tile = kb * 8 + kt;
                        const uint32_t* tptr = BAND_PACKED
                            ? (strip_ptr + static_cast<size_t>(k_tile) * W)
                            : (tiles + (static_cast<size_t>(k_tile) * n_tiles + (nt0 + s)) * W);
                        if constexpr (BAND_PACKED) {
                            const char* pf = reinterpret_cast<const char*>(tptr + 6 * W);
                            _mm_prefetch(pf, _MM_HINT_T0);
                            _mm_prefetch(pf + 64, _MM_HINT_T0);
                            if constexpr (W * 4 > 128) _mm_prefetch(pf + 128, _MM_HINT_T0);
                        }
                        decode_tile_any_avx512<C>(tptr, q_blk[kt]);
                    }
                    int bo = 0;
                    for (; bo + 4 <= bn; bo += 4)
                        run_sub_tb(std::integral_constant<int, 4>{}, bt0 + bo, kb, q_blk, rb, s, facc_buf, bo);
                    const int rem = bn - bo;
                    if (rem == 1)      run_sub_tb(std::integral_constant<int, 1>{}, bt0 + bo, kb, q_blk, rb, s, facc_buf, bo);
                    else if (rem == 2) run_sub_tb(std::integral_constant<int, 2>{}, bt0 + bo, kb, q_blk, rb, s, facc_buf, bo);
                    else if (rem == 3) run_sub_tb(std::integral_constant<int, 3>{}, bt0 + bo, kb, q_blk, rb, s, facc_buf, bo);
                }

                const __m512 vsr = _mm512_mul_ps(_mm512_loadu_ps(s_row + rb + s * 16), vunit);
                for (int t = 0; t < bn; ++t) {
                    const __m512 yr = _mm512_mul_ps(_mm512_load_ps(facc_buf[t]), vsr);
                    _mm512_store_ps(z_buf[t][s], yr);
                    if (y_rot_out) {
                        _mm512_storeu_ps(y_rot_out + static_cast<size_t>(bt0 + t) * N + rb + s * 16, yr);
                    }
                }
            }

            if (y_out) {
                for (int t = 0; t < bn; ++t) {
                    __m512 z[8];
                    for (int s = 0; s < 8; ++s) z[s] = _mm512_load_ps(z_buf[t][s]);
                    finalize_blk128_avx512(z, rot_out, out_signs, rb);
                    for (int s = 0; s < 8; ++s) {
                        _mm512_storeu_ps(y_out + static_cast<size_t>(bt0 + t) * N + rb + s * 16, z[s]);
                    }
                }
            }
        }
    }
}

template <int C, bool BAND_PACKED>
FITQ2_AVX512_ATTR static void matmul_a8_avx512_impl(
    const uint32_t* tiles, const float* s_row, float unit,
    int N, int K, int batch, int r0, int r1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum,
    const uint32_t* out_signs, int rot_out,
    int32_t* dot_u8_out, float* y_rot_out, float* y_out
) {
    if (batch > 4) {
        matmul_a8_avx512_batched_reuse<C, BAND_PACKED>(
            tiles, s_row, unit, N, K, batch, r0, r1, x_q, x_scale, x_sum, out_signs, rot_out, dot_u8_out, y_rot_out, y_out);
        return;
    }
    if (batch == 1) {
        matmul_a8_avx512_tb<C, BAND_PACKED, 1>(
            tiles, s_row, unit, N, K, 0, r0, r1, x_q, x_scale, x_sum, out_signs, rot_out, dot_u8_out, y_rot_out, y_out);
    } else if (batch == 2) {
        matmul_a8_avx512_tb<C, BAND_PACKED, 2>(
            tiles, s_row, unit, N, K, 0, r0, r1, x_q, x_scale, x_sum, out_signs, rot_out, dot_u8_out, y_rot_out, y_out);
    } else if (batch == 3) {
        matmul_a8_avx512_tb<C, BAND_PACKED, 3>(
            tiles, s_row, unit, N, K, 0, r0, r1, x_q, x_scale, x_sum, out_signs, rot_out, dot_u8_out, y_rot_out, y_out);
    } else if (batch == 4) {
        matmul_a8_avx512_tb<C, BAND_PACKED, 4>(
            tiles, s_row, unit, N, K, 0, r0, r1, x_q, x_scale, x_sum, out_signs, rot_out, dot_u8_out, y_rot_out, y_out);
    }
}

}  // namespace

FITQ2_AVX512_ATTR void decode_tile_avx512(int code, const uint32_t* tile_words, uint8_t out[256]) {
    __m512i q[4];
    switch (code) {
        case FQ0P5:  decode_tile_any_avx512<FQ0P5>(tile_words, q);  break;
        case FQ0P75: decode_tile_any_avx512<FQ0P75>(tile_words, q); break;
        case FQ1:    decode_tile_any_avx512<FQ1>(tile_words, q);    break;
        case FQ1P25: decode_tile_any_avx512<FQ1P25>(tile_words, q); break;
        case FQ1P5:  decode_tile_any_avx512<FQ1P5>(tile_words, q);  break;
        case FQ1P75: decode_tile_any_avx512<FQ1P75>(tile_words, q); break;
        case FQ2:    decode_tile_any_avx512<FQ2>(tile_words, q);    break;
        case FQ2P5:  decode_tile_any_avx512<FQ2P5>(tile_words, q);  break;
        case FQ3:    decode_tile_any_avx512<FQ3>(tile_words, q);    break;
        case FQ3P5:  decode_tile_any_avx512<FQ3P5>(tile_words, q);  break;
        case FQ4:    decode_tile_any_avx512<FQ4>(tile_words, q);    break;
        case FQ4P5:  decode_tile_any_avx512<FQ4P5>(tile_words, q);  break;
        case FQ5:    decode_tile_any_avx512<FQ5>(tile_words, q);    break;
        case FQ5P5:  decode_tile_any_avx512<FQ5P5>(tile_words, q);  break;
        case FQ6:    decode_tile_any_avx512<FQ6>(tile_words, q);    break;
        case PLAIN8: decode_tile_any_avx512<PLAIN8>(tile_words, q); break;
        default: return;
    }
    _mm512_storeu_si512(out + 0, q[0]);
    _mm512_storeu_si512(out + 64, q[1]);
    _mm512_storeu_si512(out + 128, q[2]);
    _mm512_storeu_si512(out + 192, q[3]);
}

#define FITQ2_DISPATCH(BAND_PACKED, ...)                                                     \
    switch (code) {                                                                          \
        case FQ0P5:  matmul_a8_avx512_impl<FQ0P5,  BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ0P75: matmul_a8_avx512_impl<FQ0P75, BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ1:    matmul_a8_avx512_impl<FQ1,    BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ1P25: matmul_a8_avx512_impl<FQ1P25, BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ1P5:  matmul_a8_avx512_impl<FQ1P5,  BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ1P75: matmul_a8_avx512_impl<FQ1P75, BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ2:    matmul_a8_avx512_impl<FQ2,    BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ2P5:  matmul_a8_avx512_impl<FQ2P5,  BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ3:    matmul_a8_avx512_impl<FQ3,    BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ3P5:  matmul_a8_avx512_impl<FQ3P5,  BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ4:    matmul_a8_avx512_impl<FQ4,    BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ4P5:  matmul_a8_avx512_impl<FQ4P5,  BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ5:    matmul_a8_avx512_impl<FQ5,    BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ5P5:  matmul_a8_avx512_impl<FQ5P5,  BAND_PACKED>(__VA_ARGS__); break;         \
        case FQ6:    matmul_a8_avx512_impl<FQ6,    BAND_PACKED>(__VA_ARGS__); break;         \
        case PLAIN8: matmul_a8_avx512_impl<PLAIN8, BAND_PACKED>(__VA_ARGS__); break;         \
        default: break;                                                                      \
    }

FITQ2_AVX512_ATTR void matmul_a8_avx512_range(
    int code, const uint32_t* tiles_in_major, const float* s_row, float unit,
    int N, int K, int batch, int r0, int r1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum,
    const uint32_t* out_signs, int rot_out,
    int32_t* dot_u8_out, float* y_rot_out, float* y_out) {
    FITQ2_DISPATCH(false, tiles_in_major, s_row, unit, N, K, batch, r0, r1,
                   x_q, x_scale, x_sum, out_signs, rot_out, dot_u8_out, y_rot_out, y_out);
}

// Contiguous (band, strip, kt) packing: each strip s of 16 rows streams sequentially across all K/16 tiles!
void repack_in_major_to_band128(int code, const uint32_t* tiles_in_major, uint32_t* tiles_band128, int N, int K) {
    const int W = kCodeMeta[code].words;
    const int n_tiles = N / 16;
    const int k_tiles = K / 16;
    const int n_bands = N / 128;
    for (int b = 0; b < n_bands; ++b) {
        for (int s = 0; s < 8; ++s) {
            for (int kt = 0; kt < k_tiles; ++kt) {
                const uint32_t* src = tiles_in_major + (static_cast<size_t>(kt) * n_tiles + b * 8 + s) * W;
                uint32_t* dst = tiles_band128 + (static_cast<size_t>(b * 8 + s) * k_tiles + kt) * W;
                std::memcpy(dst, src, sizeof(uint32_t) * static_cast<size_t>(W));
            }
        }
    }
}

FITQ2_AVX512_ATTR void matmul_a8_avx512_band128_range(
    int code, const uint32_t* tiles_band128, const float* s_row, float unit,
    int N, int K, int batch, int r0, int r1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum,
    const uint32_t* out_signs, int rot_out, float* y_out) {
    FITQ2_DISPATCH(true, tiles_band128, s_row, unit, N, K, batch, r0, r1,
                   x_q, x_scale, x_sum, out_signs, rot_out, nullptr, nullptr, y_out);
}

namespace {

template <int C, int TB>
FITQ2_AVX512_ATTR static void matmul_a8_band128_strips_tb(
    const uint32_t* tiles, const float* s_row, float unit,
    int N, int K, int b0, int s0, int s1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum,
    float* y_rot_out
) {
    using S = Spec<C>;
    constexpr int W = S::words;
    const int k_tiles = K / 16;
    const int k_blocks = K / 128;
    const __m512 vcentre = _mm512_set1_ps(S::centre);
    const __m512 vunit = _mm512_set1_ps(unit);
    const __m512i vk0 = _mm512_broadcast_i32x4(_mm_setr_epi32(
        static_cast<int>(kHashK0[0]), static_cast<int>(kHashK0[1]), static_cast<int>(kHashK0[2]), static_cast<int>(kHashK0[3])));
    const __m512i vk1 = _mm512_broadcast_i32x4(_mm_setr_epi32(
        static_cast<int>(kHashK1[0]), static_cast<int>(kHashK1[1]), static_cast<int>(kHashK1[2]), static_cast<int>(kHashK1[3])));
    const __m512i v0f = _mm512_set1_epi8(0x0F);

    for (int st = s0; st < s1; ++st) {
        const int row0 = st * 16;
        __m512 facc[TB];
        for (int t = 0; t < TB; ++t) facc[t] = _mm512_setzero_ps();
        const uint32_t* strip_ptr = tiles + static_cast<size_t>(st) * k_tiles * W;

        for (int kb = 0; kb < k_blocks; ++kb) {
            __m512i acc0[TB], acc1[TB], acc2[TB], acc3[TB];
            for (int t = 0; t < TB; ++t) {
                acc0[t] = _mm512_setzero_si512();
                acc1[t] = _mm512_setzero_si512();
                acc2[t] = _mm512_setzero_si512();
                acc3[t] = _mm512_setzero_si512();
            }

            #pragma GCC unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                const int k_tile = kb * 8 + kt;
                const uint32_t* tptr = strip_ptr + static_cast<size_t>(k_tile) * W;
                const char* pf = reinterpret_cast<const char*>(tptr + 6 * W);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 64, _MM_HINT_T0);
                if constexpr (W * 4 > 128) _mm_prefetch(pf + 128, _MM_HINT_T0);

                __m512i va[TB];
                for (int t = 0; t < TB; ++t) {
                    const int8_t* xp = x_q + static_cast<size_t>(b0 + t) * K + k_tile * 16;
                    va[t] = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp)));
                }
                decode_and_dpbusd_tile<C, TB>(tptr, va, acc0, acc1, acc2, acc3, vk0, vk1, v0f);
            }

            for (int t = 0; t < TB; ++t) {
                const __m512i dot16 = reduce_4zmm_to_16rows(acc0[t], acc1[t], acc2[t], acc3[t]);
                const __m512 vsc = _mm512_set1_ps(x_scale[static_cast<size_t>(b0 + t) * k_blocks + kb]);
                const __m512 vsum = _mm512_set1_ps(static_cast<float>(x_sum[static_cast<size_t>(b0 + t) * k_blocks + kb]));
                const __m512 vdot = _mm512_fnmadd_ps(vcentre, vsum, _mm512_cvtepi32_ps(dot16));
                facc[t] = _mm512_fmadd_ps(vdot, vsc, facc[t]);
            }
        }

        const __m512 vsr = _mm512_mul_ps(_mm512_loadu_ps(s_row + row0), vunit);
        for (int t = 0; t < TB; ++t) {
            _mm512_storeu_ps(y_rot_out + static_cast<size_t>(b0 + t) * N + row0, _mm512_mul_ps(facc[t], vsr));
        }
    }
}

template <int C>
FITQ2_AVX512_ATTR static void matmul_a8_band128_strips_batched_reuse(
    const uint32_t* tiles, const float* s_row, float unit,
    int N, int K, int batch, int s0, int s1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum, float* y_rot_out
) {
    using S = Spec<C>;
    constexpr int W = S::words;
    constexpr int B_TILE = 64;
    const int k_tiles = K / 16;
    const int k_blocks = K / 128;
    const __m512 vcentre = _mm512_set1_ps(S::centre);
    const __m512 vunit = _mm512_set1_ps(unit);

    auto run_sub_tb = [&](auto tb_tag, int b0, int kb, const __m512i q_blk[8][4],
                          float facc_buf[B_TILE][16], int b_off) {
        constexpr int TB = decltype(tb_tag)::value;
        __m512i acc0[TB], acc1[TB], acc2[TB], acc3[TB];
        for (int t = 0; t < TB; ++t) {
            acc0[t] = _mm512_setzero_si512();
            acc1[t] = _mm512_setzero_si512();
            acc2[t] = _mm512_setzero_si512();
            acc3[t] = _mm512_setzero_si512();
        }
        #pragma GCC unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = kb * 8 + kt;
            __m512i va[TB];
            for (int t = 0; t < TB; ++t) {
                const int8_t* xp = x_q + static_cast<size_t>(b0 + t) * K + k_tile * 16;
                va[t] = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp)));
            }
            dpbusd_decoded_tile_tb<TB>(q_blk[kt], va, acc0, acc1, acc2, acc3);
        }
        for (int t = 0; t < TB; ++t) {
            const __m512i dot16 = reduce_4zmm_to_16rows(acc0[t], acc1[t], acc2[t], acc3[t]);
            const __m512 vsc = _mm512_set1_ps(x_scale[static_cast<size_t>(b0 + t) * k_blocks + kb]);
            const __m512 vsum = _mm512_set1_ps(static_cast<float>(x_sum[static_cast<size_t>(b0 + t) * k_blocks + kb]));
            const __m512 vdot = _mm512_fnmadd_ps(vcentre, vsum, _mm512_cvtepi32_ps(dot16));
            __m512 fa = _mm512_load_ps(facc_buf[b_off + t]);
            fa = _mm512_fmadd_ps(vdot, vsc, fa);
            _mm512_store_ps(facc_buf[b_off + t], fa);
        }
    };

    for (int bt0 = 0; bt0 < batch; bt0 += B_TILE) {
        const int bn = (batch - bt0 < B_TILE) ? (batch - bt0) : B_TILE;
        for (int st = s0; st < s1; ++st) {
            const int row0 = st * 16;
            alignas(64) float facc_buf[B_TILE][16];
            const __m512 vzero = _mm512_setzero_ps();
            for (int t = 0; t < bn; ++t) _mm512_store_ps(facc_buf[t], vzero);
            const uint32_t* strip_ptr = tiles + static_cast<size_t>(st) * k_tiles * W;

            for (int kb = 0; kb < k_blocks; ++kb) {
                alignas(64) __m512i q_blk[8][4];
                for (int kt = 0; kt < 8; ++kt) {
                    const int k_tile = kb * 8 + kt;
                    const uint32_t* tptr = strip_ptr + static_cast<size_t>(k_tile) * W;
                    const char* pf = reinterpret_cast<const char*>(tptr + 6 * W);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 64, _MM_HINT_T0);
                    if constexpr (W * 4 > 128) _mm_prefetch(pf + 128, _MM_HINT_T0);
                    decode_tile_any_avx512<C>(tptr, q_blk[kt]);
                }
                int bo = 0;
                for (; bo + 4 <= bn; bo += 4)
                    run_sub_tb(std::integral_constant<int, 4>{}, bt0 + bo, kb, q_blk, facc_buf, bo);
                const int rem = bn - bo;
                if (rem == 1)      run_sub_tb(std::integral_constant<int, 1>{}, bt0 + bo, kb, q_blk, facc_buf, bo);
                else if (rem == 2) run_sub_tb(std::integral_constant<int, 2>{}, bt0 + bo, kb, q_blk, facc_buf, bo);
                else if (rem == 3) run_sub_tb(std::integral_constant<int, 3>{}, bt0 + bo, kb, q_blk, facc_buf, bo);
            }

            const __m512 vsr = _mm512_mul_ps(_mm512_loadu_ps(s_row + row0), vunit);
            for (int t = 0; t < bn; ++t) {
                _mm512_storeu_ps(y_rot_out + static_cast<size_t>(bt0 + t) * N + row0,
                                 _mm512_mul_ps(_mm512_load_ps(facc_buf[t]), vsr));
            }
        }
    }
}

template <int C>
FITQ2_AVX512_ATTR static void matmul_a8_band128_strips_impl(
    const uint32_t* tiles, const float* s_row, float unit,
    int N, int K, int batch, int s0, int s1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum, float* y_rot_out
) {
    if (batch > 4) {
        matmul_a8_band128_strips_batched_reuse<C>(tiles, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out);
        return;
    }
    if (batch == 1)      matmul_a8_band128_strips_tb<C, 1>(tiles, s_row, unit, N, K, 0, s0, s1, x_q, x_scale, x_sum, y_rot_out);
    else if (batch == 2) matmul_a8_band128_strips_tb<C, 2>(tiles, s_row, unit, N, K, 0, s0, s1, x_q, x_scale, x_sum, y_rot_out);
    else if (batch == 3) matmul_a8_band128_strips_tb<C, 3>(tiles, s_row, unit, N, K, 0, s0, s1, x_q, x_scale, x_sum, y_rot_out);
    else if (batch == 4) matmul_a8_band128_strips_tb<C, 4>(tiles, s_row, unit, N, K, 0, s0, s1, x_q, x_scale, x_sum, y_rot_out);
}

FITQ2_AVX512_ATTR static inline void quant_blk128_avx512(
    __m512 (&v)[8], int8_t* q_out, float* sc_out, int32_t* sum_out
) {
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax = _mm512_setzero_ps();
    for (int s = 0; s < 8; ++s) vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[s], vabs_mask));
    const float amax = _mm512_reduce_max_ps(vmax);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const __m512 vinv = _mm512_set1_ps(inv);
    const __m512i vclamp_lo = _mm512_set1_epi32(-127);
    const __m512i vclamp_hi = _mm512_set1_epi32(127);
    __m512i vsum = _mm512_setzero_si512();
    for (int s = 0; s < 8; ++s) {
        __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(v[s], vinv));
        qi = _mm512_min_epi32(_mm512_max_epi32(qi, vclamp_lo), vclamp_hi);
        vsum = _mm512_add_epi32(vsum, qi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + s * 16), _mm512_cvtepi32_epi8(qi));
    }
    *sc_out = sc;
    *sum_out = _mm512_reduce_add_epi32(vsum);
}

static inline float det_silu(float g) {
    return g / (1.0f + std::exp(-g));
}

}  // namespace

FITQ2_AVX512_ATTR void matmul_a8_avx512_band128_strips(
    int code, const uint32_t* tiles_band128, const float* s_row, float unit,
    int N, int K, int batch, int s0, int s1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum, float* y_rot_out) {
    switch (code) {
        case FQ1P75: matmul_a8_band128_strips_impl<FQ1P75>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ2:    matmul_a8_band128_strips_impl<FQ2>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ2P5:  matmul_a8_band128_strips_impl<FQ2P5>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ3:    matmul_a8_band128_strips_impl<FQ3>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ3P5:  matmul_a8_band128_strips_impl<FQ3P5>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ4:    matmul_a8_band128_strips_impl<FQ4>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ4P5:  matmul_a8_band128_strips_impl<FQ4P5>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ5:    matmul_a8_band128_strips_impl<FQ5>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ5P5:  matmul_a8_band128_strips_impl<FQ5P5>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case FQ6:    matmul_a8_band128_strips_impl<FQ6>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        case PLAIN8: matmul_a8_band128_strips_impl<PLAIN8>(tiles_band128, s_row, unit, N, K, batch, s0, s1, x_q, x_scale, x_sum, y_rot_out); break;
        default: std::abort();
    }
}

FITQ2_AVX512_ATTR void finalize_bands_avx512(
    const float* y_rot, float* y_out, int N, int batch, int rb0, int rb1, int rot_out, const uint32_t* out_signs) {
    for (int t = 0; t < batch; ++t) {
        const float* src = y_rot + static_cast<size_t>(t) * N;
        float* dst = y_out + static_cast<size_t>(t) * N;
        for (int rb = rb0; rb < rb1; rb += 128) {
            __m512 z[8];
            for (int s = 0; s < 8; ++s) z[s] = _mm512_loadu_ps(src + rb + s * 16);
            finalize_blk128_avx512(z, rot_out, out_signs, rb);
            for (int s = 0; s < 8; ++s) _mm512_storeu_ps(dst + rb + s * 16, z[s]);
        }
    }
}

FITQ2_AVX512_ATTR void quant_act_a8_avx512(
    const float* x, int K, int batch, const uint32_t* sign_in, int rot_in,
    int8_t* x_q, float* x_scale, int32_t* x_sum) {
    const int k_blocks = K / 128;
    const __m512 vneg = _mm512_set1_ps(-0.0f);
    for (int t = 0; t < batch; ++t) {
        const float* xr = x + static_cast<size_t>(t) * K;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int c0 = kb * 128;
            __m512 z[8];
            for (int s = 0; s < 8; ++s) {
                z[s] = _mm512_loadu_ps(xr + c0 + s * 16);
                if (rot_in > 1 && sign_in) {
                    const uint32_t w = sign_in[(c0 + s * 16) >> 5];
                    const __mmask16 km = static_cast<__mmask16>((w >> ((c0 + s * 16) & 31)) & 0xFFFFu);
                    z[s] = _mm512_mask_xor_ps(z[s], km, z[s], vneg);
                }
            }
            if (rot_in == 128) finalize_blk128_avx512(z, 128, nullptr, 0);
            quant_blk128_avx512(z, x_q + static_cast<size_t>(t) * K + c0,
                                &x_scale[static_cast<size_t>(t) * k_blocks + kb],
                                &x_sum[static_cast<size_t>(t) * k_blocks + kb]);
        }
    }
}

FITQ2_AVX512_ATTR void swiglu_and_quant_a8_avx512(
    const float* gu_out, int I, int batch, const uint32_t* dn_sign_in, int rot_in,
    int8_t* h_q, float* h_scale, int32_t* h_sum) {
    alignas(64) float h_tmp[4096];  // Supports intermediate size I <= 4096
    for (int t = 0; t < batch; ++t) {
        const float* g = gu_out + static_cast<size_t>(t) * (2 * I);
        const float* u = g + I;
        for (int i = 0; i < I; ++i) h_tmp[i] = det_silu(g[i]) * u[i];
        quant_act_a8_avx512(h_tmp, I, 1, dn_sign_in, rot_in,
                            h_q + static_cast<size_t>(t) * I,
                            h_scale + static_cast<size_t>(t) * (I / 128),
                            h_sum + static_cast<size_t>(t) * (I / 128));
    }
}

namespace {

// Branch-free AVX-512 vectorized tanh(z) for z >= 0:
//   - z <= 1.0: [7/6] Pade rational (< 1.5e-9 rel err)
//   - 1.0 < z < 9.0: (1 - exp(-2z)) / (1 + exp(-2z)) with Cody-Waite degree-6 exp (< 3.8e-7 rel err after squaring)
//   - z >= 9.0: exact 1.0f
// Verified <= 3.78e-7 max relative error on relu(16*tanh(x/16))^2 vs float64 across [-1000, +1e5], exact 0 on x <= 0.
FITQ2_AVX512_ATTR static inline __m512 fast_clamped_relu2_avx512(__m512 x, __m512 vscale, __m512 vinv_scale) {
    const __m512 vzero = _mm512_setzero_ps();
    const __mmask16 pos_mask = _mm512_cmp_ps_mask(x, vzero, _CMP_GT_OQ);
    const __m512 z = _mm512_mul_ps(_mm512_max_ps(x, vzero), vinv_scale);

    // Path 1: [7/6] Pade for z <= 1.0
    const __m512 z2 = _mm512_mul_ps(z, z);
    __m512 num = _mm512_fmadd_ps(_mm512_add_ps(z2, _mm512_set1_ps(378.0f)), z2, _mm512_set1_ps(17325.0f));
    num = _mm512_fmadd_ps(num, z2, _mm512_set1_ps(135135.0f));
    __m512 den = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(28.0f), z2, _mm512_set1_ps(3150.0f)), z2, _mm512_set1_ps(62370.0f));
    den = _mm512_fmadd_ps(den, z2, _mm512_set1_ps(135135.0f));
    const __m512 t_small = _mm512_mul_ps(z, _mm512_div_ps(num, den));

    // Path 2: (1 - exp(-2z)) / (1 + exp(-2z)) for 1.0 < z < 9.0
    const __m512 zc = _mm512_min_ps(z, _mm512_set1_ps(9.0f));
    const __m512 neg2z = _mm512_mul_ps(_mm512_set1_ps(-2.0f), zc);
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(neg2z, _mm512_set1_ps(1.4426950408889634f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i ki = _mm512_cvtps_epi32(kf);
    const __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6f),
                     _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), neg2z));
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.0f / 720.0f), r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i sc_bits = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    const __m512 e = _mm512_mul_ps(p, _mm512_castsi512_ps(sc_bits));
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 t_mid = _mm512_div_ps(_mm512_sub_ps(vone, e), _mm512_add_ps(vone, e));

    const __mmask16 small_m = _mm512_cmp_ps_mask(z, vone, _CMP_LE_OQ);
    const __mmask16 sat_m   = _mm512_cmp_ps_mask(z, _mm512_set1_ps(9.0f), _CMP_GE_OQ);
    __m512 th = _mm512_mask_mov_ps(t_mid, small_m, t_small);
    th = _mm512_mask_mov_ps(th, sat_m, vone);
    const __m512 c = _mm512_mul_ps(vscale, th);
    return _mm512_maskz_mul_ps(pos_mask, c, c);
}

}  // namespace

FITQ2_AVX512_ATTR void nongated_finalize_mask_relu2_quant_blk128_avx512(
    const float* y_rot_w1_tok, const uint32_t* out_signs_w1, const uint8_t* output_mask,
    int I, int kb0, int kb1, float clamp_scale, const uint32_t* w2_sign_in, int rot_in_w2,
    int8_t* h_q_tok, float* h_scale_tok, int32_t* h_sum_tok) {
    (void)I;
    const __m512 vscale = _mm512_set1_ps(clamp_scale);
    const __m512 vinv_scale = _mm512_set1_ps(1.0f / clamp_scale);
    const __m512 vneg = _mm512_set1_ps(-0.0f);
    const __m128i vz128 = _mm_setzero_si128();

    for (int kb = kb0; kb < kb1; ++kb) {
        const int rb = kb * 128;
        __m512 z[8];
        for (int s = 0; s < 8; ++s) z[s] = _mm512_loadu_ps(y_rot_w1_tok + rb + s * 16);
        // 1. FWHT-128 + out_signs in registers
        finalize_blk128_avx512(z, 128, out_signs_w1, rb);
        // 2. Binary output_mask (exact 0.0f on masked rows) + vectorized clamped ReLU^2 + w2_sign_in
        for (int s = 0; s < 8; ++s) {
            const int row = rb + s * 16;
            if (output_mask) {
                const __m128i mv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(output_mask + row));
                const __mmask16 keep = _mm_cmpneq_epi8_mask(mv, vz128);
                z[s] = _mm512_maskz_mov_ps(keep, z[s]);
            }
            z[s] = fast_clamped_relu2_avx512(z[s], vscale, vinv_scale);
            if (rot_in_w2 > 1 && w2_sign_in) {
                const uint32_t w = w2_sign_in[row >> 5];
                const __mmask16 km = static_cast<__mmask16>((w >> (row & 31)) & 0xFFFFu);
                z[s] = _mm512_mask_xor_ps(z[s], km, z[s], vneg);
            }
        }
        // 3. w2 rot_in FWHT-128 + A8 block-128 quantizer in registers
        if (rot_in_w2 == 128) finalize_blk128_avx512(z, 128, nullptr, 0);
        quant_blk128_avx512(z, h_q_tok + rb, &h_scale_tok[kb], &h_sum_tok[kb]);
    }
}

FITQ2_AVX512_ATTR void swiglu_finalize_quant_blk128_avx512(
    const float* y_rot_gu_tok, const uint32_t* out_signs_gu, int I, int kb0, int kb1,
    const uint32_t* dn_sign_in, int rot_in_dn,
    int8_t* h_q_tok, float* h_scale_tok, int32_t* h_sum_tok) {
    const __m512 vneg = _mm512_set1_ps(-0.0f);
    alignas(64) float g_buf[128], u_buf[128], h_buf[128];

    for (int kb = kb0; kb < kb1; ++kb) {
        const int rb = kb * 128;
        __m512 zg[8], zu[8];
        for (int s = 0; s < 8; ++s) {
            zg[s] = _mm512_loadu_ps(y_rot_gu_tok + rb + s * 16);
            zu[s] = _mm512_loadu_ps(y_rot_gu_tok + I + rb + s * 16);
        }
        finalize_blk128_avx512(zg, 128, out_signs_gu, rb);
        finalize_blk128_avx512(zu, 128, out_signs_gu, I + rb);
        for (int s = 0; s < 8; ++s) {
            _mm512_store_ps(g_buf + s * 16, zg[s]);
            _mm512_store_ps(u_buf + s * 16, zu[s]);
        }
        // Deterministic IEEE-754 det_silu(g) * u matching GPU epilogue
        for (int i = 0; i < 128; ++i) h_buf[i] = det_silu(g_buf[i]) * u_buf[i];
        __m512 z[8];
        for (int s = 0; s < 8; ++s) {
            z[s] = _mm512_load_ps(h_buf + s * 16);
            if (rot_in_dn > 1 && dn_sign_in) {
                const int row = rb + s * 16;
                const uint32_t w = dn_sign_in[row >> 5];
                const __mmask16 km = static_cast<__mmask16>((w >> (row & 31)) & 0xFFFFu);
                z[s] = _mm512_mask_xor_ps(z[s], km, z[s], vneg);
            }
        }
        if (rot_in_dn == 128) finalize_blk128_avx512(z, 128, nullptr, 0);
        quant_blk128_avx512(z, h_q_tok + rb, &h_scale_tok[kb], &h_sum_tok[kb]);
    }
}

int strip_time_weight(int code, int batch) noexcept {
    // Relative per-strip decode cost weights by (code, batch), normalized to fq3=100.
    if (batch <= 1) {
        switch (code) {
            case FQ2P5: return 105;
            case FQ3:   return 100;
            case FQ3P5: return 121;
            case FQ4:   return 128;
            case FQ4P5: return 147;
            case FQ5:   return 160;
            case FQ5P5: return 172;
            case FQ6:   return 185;
            default:    return 128;
        }
    }
    switch (code) {
        case FQ2P5: return 97;
        case FQ3:   return 100;
        case FQ3P5: return 114;
        case FQ4:   return 115;
        case FQ4P5: return 130;
        case FQ5:   return 139;
        case FQ5P5: return 150;
        case FQ6:   return 154;
        default:    return 128;
    }
}

void partition_weighted_strips(
    const int* codes, int nb, int strips_per_exp, int batch, int tid, int nt, int& g0, int& g1) noexcept {
    const int total_strips = nb * strips_per_exp;
    if (nb <= 0 || total_strips <= 0 || nt <= 0) { g0 = g1 = 0; return; }
    bool all_same = true;
    for (int e = 1; e < nb; ++e) {
        if (codes[e] != codes[0]) { all_same = false; break; }
    }
    if (all_same) {
        g0 = (total_strips * tid) / nt;
        g1 = (total_strips * (tid + 1)) / nt;
        return;
    }
    int64_t cum[65];
    const int nb_c = (nb <= 64) ? nb : 64;
    cum[0] = 0;
    for (int e = 0; e < nb_c; ++e) {
        cum[e + 1] = cum[e] + static_cast<int64_t>(strips_per_exp) * strip_time_weight(codes[e], batch);
    }
    const int64_t w_tot = cum[nb_c];
    auto map_bound = [&](int k) -> int {
        if (k <= 0) return 0;
        if (k >= nt) return total_strips;
        const int64_t target = (w_tot * k) / nt;
        int e = 0;
        while (e + 1 < nb_c && cum[e + 1] <= target) ++e;
        const int64_t w = strip_time_weight(codes[e], batch);
        const int64_t rem = target - cum[e];
        int local_s = static_cast<int>((rem + w / 2) / w);
        if (local_s < 0) local_s = 0;
        if (local_s > strips_per_exp) local_s = strips_per_exp;
        return e * strips_per_exp + local_s;
    };
    g0 = map_bound(tid);
    g1 = map_bound(tid + 1);
}

}  // namespace fitq2_core::cpu
