// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bot.dev Labs (contributed to FITQ)
// Apple Silicon Metal fused 2-pass + histogram top-K beam Viterbi encoder for FITQ 1.0 Q2
// split-trellis code (t3p5: L=24, kS_c=6, LG=18, LB=12, f_bits=2, is_q2=1, K<=512).
// Strictly 0-bit exact to FITQ 1.0 CUDA pmsplit_q2_fused.cu / pmsplit.cu (safe IEEE-754).
#include <metal_stdlib>
using namespace metal;

constant uint32_t NBIN = 256u;
constant uint32_t NPB = 32u;
constant uint32_t NMAX = 64u;
constant int32_t CMAX = 30;
constant uint32_t MASK_L = 0xFFFFFFu;
constant uint32_t MASK_G = 0x3FFFFu;
constant uint32_t MASK_B = 0xFFFu;
constant float X_LIMIT = 1e15f;

constant uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};

constant uint8_t c_n2[32] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
};

struct Q2FusedParams {
    uint32_t K0[4];
    int32_t f_bits;
    int32_t sc;
    int32_t delta;
    float centre;
    float unit;
    float tmul;
    int32_t B;
    int32_t n;
    int32_t K;
    int32_t persistent;
    int32_t _pad0;
    int32_t _pad1;
};

inline float lane_err_q(float xv, int32_t q, float centre, float unit) {
    const float d = xv - (float(q) - centre) * unit;
    return d * d;
}

inline uint32_t coarse_word_q2(uint32_t A) {
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline float step_err_exact(uint32_t c, threadgroup const float* tab_err) {
    float e = tab_err[c & 0xFFu];
    e += tab_err[64u + ((c >> 8) & 0xFFu)];
    e += tab_err[128u + ((c >> 16) & 0xFFu)];
    e += tab_err[192u + (c >> 24)];
    return e;
}

inline uint32_t ballot32(bool p) {
    return uint32_t(uint64_t(simd_ballot(p)));
}

inline uint32_t nth_bit32(uint32_t m, uint32_t k) {
    uint32_t pos = 0u;
    uint32_t c16 = popcount(m & 0xFFFFu);
    if (k >= c16) { k -= c16; m >>= 16; pos += 16u; }
    uint32_t c8 = popcount(m & 0xFFu);
    if (k >= c8) { k -= c8; m >>= 8; pos += 8u; }
    uint32_t c4 = popcount(m & 0xFu);
    if (k >= c4) { k -= c4; m >>= 4; pos += 4u; }
    uint32_t c2 = popcount(m & 0x3u);
    if (k >= c2) { k -= c2; m >>= 2; pos += 2u; }
    if (k >= (m & 1u)) { pos += 1u; }
    return pos;
}

inline int32_t hist_shift(uint32_t span) {
    if (span <= 256u) return 0;
    const int32_t bits = 32 - int32_t(clz(span - 1u));
    return (bits > 8) ? (bits - 8) : 0;
}

inline uint64_t shfl_xor_u64(uint64_t v, uint16_t mask) {
    uint32_t lo = simd_shuffle_xor(uint32_t(v), mask);
    uint32_t hi = simd_shuffle_xor(uint32_t(v >> 32), mask);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

inline uint64_t shfl_u64(uint64_t v, uint16_t src) {
    uint32_t lo = simd_shuffle(uint32_t(v), src);
    uint32_t hi = simd_shuffle(uint32_t(v >> 32), src);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

inline void warp_bitonic_step_u64(thread uint64_t& val, uint32_t lane, uint32_t j2, bool ascending) {
    const uint64_t other = shfl_xor_u64(val, uint16_t(j2));
    const bool take_min = (((lane & j2) == 0u) == ascending);
    val = take_min ? min(val, other) : max(val, other);
}

inline void warp_bitonic_sort64_u64(thread uint64_t& ka, thread uint64_t& kb, uint32_t lane) {
    for (uint32_t k2 = 2u; k2 <= 16u; k2 <<= 1) {
        const bool asc = ((lane & k2) == 0u);
        for (uint32_t j2 = k2 >> 1; j2 > 0u; j2 >>= 1) {
            warp_bitonic_step_u64(ka, lane, j2, asc);
            warp_bitonic_step_u64(kb, lane, j2, asc);
        }
    }
    for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, false);
    }
    const uint64_t lo = min(ka, kb);
    const uint64_t hi = max(ka, kb);
    ka = lo; kb = hi;
    for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, true);
    }
}

inline void scan_hist256(threadgroup atomic_int* h, int32_t need, uint32_t lane,
                         thread int32_t& out_eb, thread int32_t& out_prev, thread int32_t& out_meb) {
    int32_t acc = 0, ebl = int32_t(NBIN) - 1, prev = 0, meb = 0;
    for (uint32_t b0 = 0u; b0 < NBIN; b0 += 32u) {
        const int32_t hv = atomic_load_explicit(&h[b0 + lane], memory_order_relaxed);
        const int32_t inc = simd_prefix_inclusive_sum(hv);
        const uint32_t hb = ballot32(acc + inc >= need);
        if (hb) {
            const uint32_t lhit = ctz(hb);
            ebl = int32_t(b0 + lhit);
            prev = acc + simd_shuffle(inc - hv, uint16_t(lhit));
            meb = simd_shuffle(hv, uint16_t(lhit));
            break;
        }
        acc += simd_shuffle(inc, 31);
    }
    out_eb = ebl;
    out_prev = prev;
    out_meb = meb;
}

template <int NT>
struct Q2TG {
    enum : int {
        KM = 512,
        BUF = 1024,
        NW = NT / 32,
        HB = 9,
        HS_RING = 512,
        HHB = 9,
        HS_DEDUP = 512,
        RMAX = (BUF + NT - 1) / NT,
        RB = (KM + NT - 1) / NT
    };

    float tab_err[256];
    uint2 sym_e0[256];
    float e0lb[256];
    atomic_int hist[256];
    uint8_t ro[256];
    atomic_int bcur[32];
    float wmin[16];
    float em[4];
    uint64_t wbest[16];

    float em_sum, Mmin, Mmax, T, D, base, T_lo, T_hi, rho, cal;
    int32_t Kcur, eb, prev_acc, m_eb, besti, o_state, fail, tile_b;
    atomic_int cnt, next, ndrop, ecur, flag, nsup;
    atomic_uint umin, umax, umin_sel, umax_sel, ub, anc_min, anc_max;
    uint64_t cut;

    float xs[256];
    uint32_t bG[KM];
    float bM[KM];
    uint64_t buf[BUF];
    uint16_t perm[KM];
    uint32_t anc[KM];
    uint32_t ua[512];   // aliases nxt[1024] (u16), head[512] (atomic_uint), new_u[512] (u32)
    uint32_t ub_mem[512]; // aliases ring[512] (u16), hhead[512] (atomic_uint), edge[64] (u64)
};

template <int NT>
inline uint32_t q2_hit_u(threadgroup Q2TG<NT>& S, uint32_t low) {
    return ((S.bG[low >> 8] & MASK_B) << 6) | (low & 0x3Fu);
}

template <int NT>
inline void q2_predict_T(threadgroup Q2TG<NT>& S, int32_t Kcur, float target, uint32_t tid, uint32_t lane) {
    const float QINF = as_type<float>(0x7F800000u);
    threadgroup float* H01 = reinterpret_cast<threadgroup float*>(&S.hist[160]);
    threadgroup float* H23 = reinterpret_cast<threadgroup float*>(&S.hist[192]);
    threadgroup float* P   = reinterpret_cast<threadgroup float*>(&S.hist[224]);

    for (int32_t tries = 0; tries < 12; tries++) {
        const float D = S.D;
        const float inv = float(NPB) / D;
        for (int32_t i = int32_t(tid); i < 160; i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
            const int32_t v = idx >> 6;
            const int32_t cv = idx & 63;
            if (cv <= CMAX) {
                const float fa = (S.tab_err[idx] - S.em[v]) * inv;
                if (fa < float(NPB)) {
                    const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                    atomic_fetch_add_explicit(&S.hist[v * int32_t(NPB) + bi], int32_t(c_n2[cv]), memory_order_relaxed);
                }
            }
        }
        const float Mmin = S.Mmin;
        for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
            const float fa = (S.bM[j] - Mmin) * inv;
            if (fa < float(NPB)) {
                const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                atomic_fetch_add_explicit(&S.hist[128 + bi], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
            const int32_t pr = idx >> 7;
            const int32_t local = idx & 127;
            const int32_t ko = local >> 2;
            const int32_t sub = local & 3;
            const int32_t bA = pr * 64;
            const int32_t bB = pr * 64 + 32;
            float s = 0.0f;
            for (int32_t a = sub; a <= ko; a += 4) {
                s += float(uint32_t(atomic_load_explicit(&S.hist[bA + a], memory_order_relaxed))) *
                     float(uint32_t(atomic_load_explicit(&S.hist[bB + ko - a], memory_order_relaxed)));
            }
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            if (sub == 0) (pr ? H23 : H01)[ko] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t idx = int32_t(tid); idx < 128; idx += NT) {
            const int32_t ko = idx >> 2;
            const int32_t sub = idx & 3;
            float s = 0.0f;
            for (int32_t a = sub; a <= ko; a += 4) {
                s += float(atomic_load_explicit(&S.hist[128 + a], memory_order_relaxed)) * H01[ko - a];
            }
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            if (sub == 0) P[ko] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            float q = 0.0f;
            for (uint32_t a = 0u; a <= lane; a++) q += P[a] * H23[lane - a];
            const float thr = target * 67108864.0f;
            const float ia = simd_prefix_inclusive_sum(q);
            const uint32_t hb = ballot32(ia >= thr);
            const int32_t k = hb ? int32_t(ctz(hb)) : int32_t(NPB);
            if (lane == 0u) {
                const float d = D / float(NPB);
                if (k >= int32_t(NPB) && tries < 11) {
                    S.D = D * 8.0f;
                    atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                } else if (k < 10 && tries < 11) {
                    S.D = (k < 1) ? (D * 0.125f) : (float(k + 2) * d * 1.4f);
                    atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                } else if (k >= int32_t(NPB)) {
                    S.T = QINF;
                    atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                } else {
                    const float base = S.base;
                    float T = base + (float(k) + 1.5f) * d;
                    const float T_lo = S.T_lo, T_hi = S.T_hi;
                    if (T_lo >= 0.0f && !(T > T_lo)) {
                        if (T_hi < QINF) {
                            const uint32_t ulo = as_type<uint32_t>(T_lo), uhi = as_type<uint32_t>(T_hi);
                            T = (ulo + 1u < uhi) ? as_type<float>(ulo + ((uhi - ulo) >> 1)) : T_lo;
                        } else {
                            T = base + (T_lo - base) * 1.25f;
                            if (!(T > T_lo)) T = as_type<float>(as_type<uint32_t>(T_lo) + 1u);
                        }
                    }
                    if (T_hi < QINF && !(T < T_hi)) {
                        if (T_lo >= 0.0f) {
                            const uint32_t ulo = as_type<uint32_t>(T_lo), uhi = as_type<uint32_t>(T_hi);
                            T = (ulo + 1u < uhi) ? as_type<float>(ulo + ((uhi - ulo) >> 1)) : T_hi;
                        } else {
                            T = base + (T_hi - base) * 0.85f;
                        }
                    }
                    if ((T_lo >= 0.0f && !(T > T_lo)) || !(T < T_hi)) S.fail = 1;
                    S.T = T;
                    S.D = float(k + 2) * d * 1.4f;
                    atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&S.flag, memory_order_relaxed) == 0) break;
    }
}

template <int NT>
inline bool q2_select_beam(
    threadgroup Q2TG<NT>& S,
    int32_t cnt, int32_t nu, int32_t K, bool pass1, int32_t t, int32_t h_pass1,
    device uint32_t* bt_row,
    uint32_t tid, uint32_t lane, uint32_t wid, uint32_t below
) {
    using TG = Q2TG<NT>;
    threadgroup uint32_t* new_u = &S.ua[0];
    threadgroup uint64_t* edge_b = reinterpret_cast<threadgroup uint64_t*>(&S.ub_mem[0]);
    const bool all = (nu <= K);

    uint32_t edge_lo = 0u;
    int32_t sh = 0;
    uint64_t cut = 0xFFFFFFFFFFFFFFFFul;

    if (!all) {
        edge_lo = atomic_load_explicit(&S.umin, memory_order_relaxed);
        const uint32_t umax = atomic_load_explicit(&S.umax, memory_order_relaxed);
        int32_t need = K;
        int32_t m_eb = nu;

        if (umax > edge_lo) {
            sh = hist_shift(umax - edge_lo + 1u);
            for (;;) {
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint64_t kv = S.buf[i];
                    if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                        const uint32_t uc = uint32_t(kv >> 32);
                        if (uc >= edge_lo && ((uc - edge_lo) >> uint32_t(sh)) < NBIN) {
                            atomic_fetch_add_explicit(&S.hist[(uc - edge_lo) >> uint32_t(sh)], 1, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0u) {
                    int32_t ebl, prev, meb;
                    scan_hist256(S.hist, need, lane, ebl, prev, meb);
                    if (lane == 0u) {
                        S.eb = ebl; S.prev_acc = prev; S.m_eb = meb;
                        atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t eb = uint32_t(S.eb);
                m_eb = S.m_eb;
                need -= S.prev_acc;
                edge_lo += eb << uint32_t(sh);
                if (m_eb == need || m_eb <= 64 || sh == 0) break;
                sh = (sh > 8) ? (sh - 8) : 0;
                for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            sh = 0;
        }

        if (m_eb > need) {
            if (m_eb <= 64) {
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint64_t kv = S.buf[i];
                    if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                        const uint32_t uc = uint32_t(kv >> 32);
                        if (uc >= edge_lo && ((uc - edge_lo) >> uint32_t(sh)) == 0u) {
                            const int32_t pos = atomic_fetch_add_explicit(&S.ecur, 1, memory_order_relaxed);
                            edge_b[pos] = (kv & 0xFFFFFFFF00000000ul) | uint64_t(q2_hit_u(S, uint32_t(kv)));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0u) {
                    uint64_t ka = (int32_t(lane) < m_eb) ? edge_b[lane] : 0xFFFFFFFFFFFFFFFFul;
                    uint64_t kb = (int32_t(lane) + 32 < m_eb) ? edge_b[lane + 32u] : 0xFFFFFFFFFFFFFFFFul;
                    warp_bitonic_sort64_u64(ka, kb, lane);
                    const int32_t ri = need - 1;
                    const uint64_t v = (ri < 32) ? shfl_u64(ka, uint16_t(ri)) : shfl_u64(kb, uint16_t(ri - 32));
                    if (lane == 0u) S.cut = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cut = S.cut;
            } else {
                uint32_t u_lo = 0u;
                int32_t u_sh = 10;
                for (;;) {
                    for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                        const uint64_t kv = S.buf[i];
                        if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                            const uint32_t uc = uint32_t(kv >> 32);
                            if (uc == edge_lo) {
                                const uint32_t uv = q2_hit_u(S, uint32_t(kv));
                                if (uv >= u_lo && ((uv - u_lo) >> uint32_t(u_sh)) < NBIN) {
                                    atomic_fetch_add_explicit(&S.hist[(uv - u_lo) >> uint32_t(u_sh)], 1, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0u) {
                        int32_t ebl, prev, meb;
                        scan_hist256(S.hist, need, lane, ebl, prev, meb);
                        if (lane == 0u) {
                            S.eb = ebl; S.prev_acc = prev; S.m_eb = meb;
                            atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint32_t eb = uint32_t(S.eb);
                    m_eb = S.m_eb;
                    need -= S.prev_acc;
                    u_lo += eb << uint32_t(u_sh);
                    if (m_eb == need || m_eb <= 64 || u_sh == 0) break;
                    u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
                }
                if (m_eb == need) {
                    cut = (uint64_t(edge_lo) << 32) | uint64_t(u_lo + ((1u << uint32_t(u_sh)) - 1u));
                } else {
                    for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                        const uint64_t kv = S.buf[i];
                        if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                            const uint32_t uc = uint32_t(kv >> 32);
                            if (uc == edge_lo) {
                                const uint32_t uv = q2_hit_u(S, uint32_t(kv));
                                if (uv >= u_lo && ((uv - u_lo) >> uint32_t(u_sh)) == 0u) {
                                    const int32_t pos = atomic_fetch_add_explicit(&S.ecur, 1, memory_order_relaxed);
                                    edge_b[pos] = (uint64_t(edge_lo) << 32) | uint64_t(uv);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0u) {
                        uint64_t ka = (int32_t(lane) < m_eb) ? edge_b[lane] : 0xFFFFFFFFFFFFFFFFul;
                        uint64_t kb = (int32_t(lane) + 32 < m_eb) ? edge_b[lane + 32u] : 0xFFFFFFFFFFFFFFFFul;
                        warp_bitonic_sort64_u64(ka, kb, lane);
                        const int32_t ri = need - 1;
                        const uint64_t v = (ri < 32) ? shfl_u64(ka, uint16_t(ri)) : shfl_u64(kb, uint16_t(ri - 32));
                        if (lane == 0u) S.cut = v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cut = S.cut;
                }
            }
        }
    }

    const bool need_anc = pass1 && (t >= h_pass1 - 1);
    const bool check_anc = pass1 && (t >= h_pass1 + 6);
    if (tid == 0u) {
        atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
        atomic_store_explicit(&S.umin_sel, 0x7F800000u, memory_order_relaxed);
        atomic_store_explicit(&S.umax_sel, 0u, memory_order_relaxed);
        atomic_store_explicit(&S.anc_min, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&S.anc_max, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t l_min = 0x7F800000u, l_max = 0u;
    uint32_t l_anc_min = 0xFFFFFFFFu, l_anc_max = 0u;

    for (int32_t r = 0; r < TG::RMAX; r++) {
        const int32_t i = r * NT + int32_t(tid);
        bool sel = false;
        uint32_t uc = 0u, uv = 0u, low = 0u, anc_v = 0u;
        if (i < cnt) {
            const uint64_t kv = S.buf[i];
            if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                uc = uint32_t(kv >> 32);
                low = uint32_t(kv);
                uv = q2_hit_u(S, low);
                sel = true;
                if (!all && uc >= edge_lo) {
                    sel = (((uc - edge_lo) >> uint32_t(sh)) == 0u) &&
                          (((uint64_t(uc) << 32) | uint64_t(uv)) <= cut);
                }
                if (sel) {
                    l_min = min(l_min, uc);
                    l_max = max(l_max, uc);
                    if (need_anc) {
                        anc_v = (t == h_pass1 - 1) ? uv : S.anc[low >> 8];
                        if (check_anc) {
                            l_anc_min = min(l_anc_min, anc_v);
                            l_anc_max = max(l_anc_max, anc_v);
                        }
                        S.buf[i] = uint64_t(anc_v);
                    }
                }
            }
        }
        const uint32_t bb = ballot32(sel);
        if (bb) {
            int32_t bw = 0;
            if (lane == 0u) bw = atomic_fetch_add_explicit(&S.ecur, int32_t(popcount(bb)), memory_order_relaxed);
            bw = simd_shuffle(bw, 0);
            if (sel) {
                const int32_t k = bw + int32_t(popcount(bb & below));
                if (k < K) {
                    new_u[k] = uv;
                    S.bM[k] = as_type<float>(uc);
                    if (need_anc) S.perm[k] = uint16_t(i);
                    if (!pass1 && bt_row != nullptr) bt_row[k] = low;
                }
            }
        }
    }
    l_min = simd_min(l_min);
    l_max = simd_max(l_max);
    if (lane == 0u) {
        atomic_fetch_min_explicit(&S.umin_sel, l_min, memory_order_relaxed);
        atomic_fetch_max_explicit(&S.umax_sel, l_max, memory_order_relaxed);
    }
    if (check_anc) {
        l_anc_min = simd_min(l_anc_min);
        l_anc_max = simd_max(l_anc_max);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&S.anc_min, l_anc_min, memory_order_relaxed);
            atomic_fetch_max_explicit(&S.anc_max, l_anc_max, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const int32_t Knext = atomic_load_explicit(&S.ecur, memory_order_relaxed);
    if (Knext != (all ? nu : K)) return false;

    for (int32_t k = int32_t(tid); k < Knext; k += NT) {
        S.bG[k] = new_u[k];
        if (need_anc) S.anc[k] = uint32_t(S.buf[int32_t(S.perm[k])]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

template <int NT, int UNR>
inline bool q2_beam_steps(
    threadgroup Q2TG<NT>& S,
    constant Q2FusedParams& a,
    int32_t n, int32_t n_loop, int32_t shift, bool pass1, int32_t h_pass1, int32_t st, int32_t K,
    device uint32_t* bt_tile,
    uint32_t tid, uint32_t lane, uint32_t wid, uint32_t below
) {
    using TG = Q2TG<NT>;
    const float QINF = as_type<float>(0x7F800000u);
    const int32_t nf = 1 << a.f_bits;

    threadgroup atomic_uint* head_a = reinterpret_cast<threadgroup atomic_uint*>(&S.ua[0]);
    threadgroup uint16_t* nxt_a     = reinterpret_cast<threadgroup uint16_t*>(&S.ua[0]);
    threadgroup uint16_t* ring_b    = reinterpret_cast<threadgroup uint16_t*>(&S.ub_mem[0]);
    threadgroup atomic_uint* hhead_b = reinterpret_cast<threadgroup atomic_uint*>(&S.ub_mem[0]);

    if (tid == 0u) {
        S.bG[0] = uint32_t(st) & MASK_G;
        S.bM[0] = 0.0f;
        S.Kcur = 1;
        S.Mmin = 0.0f;
        S.Mmax = 0.0f;
        S.D = 1.0f;
        S.rho = 1.15f;
        S.cal = 1.0f;
        S.fail = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t t = 0; t < n_loop; t++) {
        const int32_t ph = t & 3;
        const uint32_t K0p = a.K0[ph];
        const int32_t Kcur = S.Kcur;
        int32_t tx = t + shift;
        if (tx >= n) tx -= n;

        for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
            const int32_t v = idx >> 6;
            const int32_t cv = idx & 63;
            float best_e = QINF;
            if (cv <= CMAX) {
                const float xv = S.xs[4 * tx + v];
                const int32_t base_q = a.sc * cv;
                for (int32_t f = 0; f < nf; f++) {
                    const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
                    if (e < best_e) best_e = e;
                }
            }
            S.tab_err[idx] = best_e;
            best_e = simd_min(best_e);
            if (lane == 0u) S.wmin[idx >> 5] = best_e;
        }
        if (tid < 32u) atomic_store_explicit(&S.bcur[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const float em0 = fmin(S.wmin[0], S.wmin[1]);
            const float em1 = fmin(S.wmin[2], S.wmin[3]);
            const float em2 = fmin(S.wmin[4], S.wmin[5]);
            const float em3 = fmin(S.wmin[6], S.wmin[7]);
            S.em[0] = em0; S.em[1] = em1; S.em[2] = em2; S.em[3] = em3;
            float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
            S.em_sum = e0123;
            S.base = S.Mmin + e0123;
            S.T = QINF; S.T_lo = -1.0f; S.T_hi = QINF;
        }

        const float Mmin_c = S.Mmin;
        const float span_m = S.Mmax - Mmin_c;
        const float inv_m = (span_m > 1e-12f) ? (7.99f / span_m) : 0.0f;
        uint8_t bkt_r[TG::RB];
        if (Kcur > 1) {
            for (int32_t r = 0; r < TG::RB; r++) {
                const int32_t j = r * NT + int32_t(tid);
                if (j < Kcur) {
                    const int32_t q = int32_t(S.bG[j] & 3u);
                    const int32_t mb = clamp(int32_t((S.bM[j] - Mmin_c) * inv_m), 0, 7);
                    const int32_t b = (q << 3) | mb;
                    bkt_r[r] = uint8_t(b);
                    atomic_fetch_add_explicit(&S.bcur[b], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (wid < 4u) {
            const uint32_t q = wid;
            const uint32_t sym_a = lane;
            const uint32_t sym_b = lane + 32u;
            const uint32_t Aa = ((q << 6) | sym_a) * K0p;
            const uint32_t Ab = ((q << 6) | sym_b) * K0p;
            const uint32_t c0_a = (Aa & 0x0Fu) + ((Aa >> 4) & 0x0Fu);
            const uint32_t c0_b = (Ab & 0x0Fu) + ((Ab >> 4) & 0x0Fu);
            uint64_t ka = (uint64_t(as_type<uint32_t>(S.tab_err[c0_a])) << 8) | uint64_t(sym_a);
            uint64_t kb = (uint64_t(as_type<uint32_t>(S.tab_err[c0_b])) << 8) | uint64_t(sym_b);
            warp_bitonic_sort64_u64(ka, kb, lane);
            const int32_t base_q = int32_t(q << 6);
            const uint32_t sa = uint32_t(ka & 63ul);
            const uint32_t sb = uint32_t(kb & 63ul);
            const uint32_t e0a_u = uint32_t(ka >> 8);
            const uint32_t e0b_u = uint32_t(kb >> 8);
            const float em1 = S.em[1], em2 = S.em[2], em3 = S.em[3];
            float lba = as_type<float>(e0a_u) + em1; lba += em2; lba += em3;
            float lbb = as_type<float>(e0b_u) + em1; lbb += em2; lbb += em3;
            S.ro[base_q + int32_t(lane)] = uint8_t(sa);
            S.ro[base_q + int32_t(lane) + 32] = uint8_t(sb);
            S.sym_e0[base_q + int32_t(lane)] = uint2(sa * K0p, e0a_u);
            S.sym_e0[base_q + int32_t(lane) + 32] = uint2(sb * K0p, e0b_u);
            S.e0lb[base_q + int32_t(lane)] = lba;
            S.e0lb[base_q + int32_t(lane) + 32] = lbb;
        }
        if (wid == (TG::NW > 4 ? 4u : 0u) && Kcur > 1) {
            const int32_t cc = atomic_load_explicit(&S.bcur[lane], memory_order_relaxed);
            const int32_t inc = simd_prefix_inclusive_sum(cc);
            atomic_store_explicit(&S.bcur[lane], inc - cc, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (Kcur == 1) {
            if (tid == 0u) S.perm[0] = 0u;
        } else {
            for (int32_t r = 0; r < TG::RB; r++) {
                const int32_t j = r * NT + int32_t(tid);
                if (j < Kcur) {
                    const int32_t pos = atomic_fetch_add_explicit(&S.bcur[int32_t(bkt_r[r])], 1, memory_order_relaxed);
                    S.perm[pos] = uint16_t(j);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_p1_last = pass1 && (t == n_loop - 1);
        const int32_t need_k = is_p1_last ? 1 : K;
        const bool all_fit = (Kcur * 64 <= TG::BUF);
        const float want = is_p1_last ? fmin(float(K) * a.tmul, 64.0f) : (float(K) * a.tmul);
        float rho = S.rho, cal = S.cal;
        float ptarget = want * rho / cal;
        int32_t cnt = 0, nu = 0;
        bool done = false, mate = false, rings = false;

        for (int32_t attempt = 0; attempt < 16; attempt++) {
            if (!all_fit && want * rho > 0.85f * float(TG::BUF)) mate = true;
            if (mate && !rings) {
                for (int32_t hh = int32_t(tid); hh < TG::HS_RING; hh += NT) atomic_store_explicit(&head_a[hh], 0xFFFFFFFFu, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                    const uint32_t bk = S.bG[j] & MASK_B;
                    const uint32_t prev = atomic_exchange_explicit(&head_a[(bk * 0x9E3779B1u) >> (32 - TG::HB)], uint32_t(j), memory_order_relaxed);
                    ring_b[j] = uint16_t(prev);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint16_t rj[TG::RB];
                for (int32_t r = 0; r < TG::RB; r++) {
                    const int32_t j = r * NT + int32_t(tid);
                    uint32_t out_j = uint32_t(j);
                    if (j < Kcur) {
                        const uint32_t bk = S.bG[j] & MASK_B;
                        uint32_t pn = uint32_t(ring_b[j]);
                        while (pn != 0xFFFFu) {
                            if ((S.bG[pn] & MASK_B) == bk) { out_j = pn; break; }
                            pn = uint32_t(ring_b[pn]);
                        }
                        if (out_j == uint32_t(j)) {
                            pn = atomic_load_explicit(&head_a[(bk * 0x9E3779B1u) >> (32 - TG::HB)], memory_order_relaxed);
                            while (pn != uint32_t(j)) {
                                if ((S.bG[pn] & MASK_B) == bk) { out_j = pn; break; }
                                pn = uint32_t(ring_b[pn]);
                            }
                        }
                    }
                    rj[r] = uint16_t(out_j);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t r = 0; r < TG::RB; r++) {
                    const int32_t j = r * NT + int32_t(tid);
                    if (j < Kcur) ring_b[j] = rj[r];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                rings = true;
            }
            if (!all_fit) q2_predict_T(S, Kcur, ptarget, tid, lane);
            if (tid == 0u) {
                atomic_store_explicit(&S.cnt, 0, memory_order_relaxed);
                atomic_store_explicit(&S.next, 0, memory_order_relaxed);
                atomic_store_explicit(&S.nsup, 0, memory_order_relaxed);
                atomic_store_explicit(&S.ndrop, 0, memory_order_relaxed);
                atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                atomic_store_explicit(&S.umin, 0x7F800000u, memory_order_relaxed);
                atomic_store_explicit(&S.umax, 0u, memory_order_relaxed);
            }
            for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (S.fail) return false;

            // eval_hits
            {
                const float T = S.T;
                int32_t nsup = 0;
                for (;;) {
                    int32_t i0 = 0;
                    if (lane == 0u) i0 = atomic_fetch_add_explicit(&S.next, 32, memory_order_relaxed);
                    i0 = simd_shuffle(i0, 0);
                    if (i0 >= Kcur) break;
                    const int32_t p = i0 + int32_t(lane);
                    const bool pv = (p < Kcur);
                    uint32_t j = 0u, g = 0u, rgj = 0u;
                    float M = QINF;
                    if (pv) { j = uint32_t(S.perm[p]); M = S.bM[j]; }
                    const bool alive = pv && (M + S.em_sum < T);
                    const uint32_t am = ballot32(alive);
                    const int32_t nv = int32_t(popcount(am));
                    if (nv == 0) continue;
                    if (alive) { g = S.bG[j]; rgj = mate ? uint32_t(ring_b[j]) : j; }
                    const uint16_t sl = uint16_t((int32_t(lane) < nv) ? nth_bit32(am, lane) : 0u);
                    j = simd_shuffle(j, sl); g = simd_shuffle(g, sl); M = simd_shuffle(M, sl);
                    if (mate) rgj = simd_shuffle(rgj, sl);

                    const uint32_t ql = g & 3u;
                    const uint32_t qlp = simd_shuffle_up(ql, 1);
                    const bool first = (int32_t(lane) < nv) && (lane == 0u || ql != qlp);
                    uint32_t rs = ballot32(first);

                    while (rs) {
                        const int32_t r0 = int32_t(ctz(rs));
                        rs &= rs - 1u;
                        const int32_t r1 = rs ? int32_t(ctz(rs)) : nv;
                        const int32_t qoff = int32_t((simd_shuffle(g, uint16_t(r0)) & 3u) << 6);

                        int32_t cur = r0;
                        while (cur < r1) {
                            const int32_t rem = r1 - cur;
                            const int32_t nr = (rem >= 16) ? 16 : ((rem >= 9 && rem <= 14) ? 8 : rem);
                            const float mm = simd_min((int32_t(lane) >= cur && int32_t(lane) < cur + nr) ? M : QINF);
                            const uint32_t m0 = ballot32(mm + S.e0lb[qoff + int32_t(lane)] < T);
                            const uint32_t m1 = ballot32(mm + S.e0lb[qoff + 32 + int32_t(lane)] < T);
                            const int32_t nsym = int32_t(popcount(m0)) + int32_t(popcount(m1));
                            const int32_t cur0 = cur;
                            cur += nr;
                            if (nsym == 0) continue;

                            const int32_t rc = int32_t(c_rcp[nr]);
                            const int32_t G = (32 * rc) >> 16;
                            const int32_t gq = (int32_t(lane) * rc) >> 16;
                            const int32_t bi = int32_t(lane) - gq * nr;
                            const int32_t gi = (gq < G) ? gq : 0x10000;
                            const uint16_t src = uint16_t(cur0 + bi);
                            const uint32_t gb = simd_shuffle(g, src);
                            const uint32_t sA = (gb << 6) * K0p;
                            const float Mb = simd_shuffle(M, src);
                            const uint32_t jb = simd_shuffle(j, src);
                            const uint32_t rg = simd_shuffle(rgj, src);
                            const bool run_mates = mate && simd_any(rg != jb);

                            for (int32_t e0i = 0; e0i < nsym; e0i += UNR * G) {
                                uint32_t cw_[UNR];
                                float e_[UNR], cost_[UNR];
                                bool v_[UNR];
                                for (int32_t k = 0; k < UNR; k++) {
                                    const int32_t ei = e0i + k * G + gi;
                                    v_[k] = (ei < nsym);
                                    const int32_t eic = v_[k] ? (qoff + ei) : qoff;
                                    const uint2 se = S.sym_e0[eic];
                                    cw_[k] = coarse_word_q2(sA + se.x);
                                    e_[k] = as_type<float>(se.y) + S.tab_err[64u + ((cw_[k] >> 8) & 0xFFu)];
                                }
                                for (int32_t k = 0; k < UNR; k++) e_[k] = e_[k] + S.tab_err[128u + ((cw_[k] >> 16) & 0xFFu)];
                                bool anyh = false;
                                for (int32_t k = 0; k < UNR; k++) {
                                    cost_[k] = Mb + (e_[k] + S.tab_err[192u + (cw_[k] >> 24)]);
                                    v_[k] = v_[k] && (cost_[k] < T);
                                    anyh = anyh || v_[k];
                                }
                                if (simd_any(anyh)) {
                                    for (int32_t k = 0; k < UNR; k++) {
                                        bool hit = v_[k];
                                        const uint32_t s = hit ? uint32_t(S.ro[qoff + e0i + k * G + gi]) : 0u;
                                        const float cost = cost_[k];
                                        if (run_mates) {
                                            const uint32_t hm0 = ballot32(hit);
                                            if (hm0) {
                                                uint32_t m = rg;
                                                const uint32_t mb_bits = as_type<uint32_t>(Mb);
                                                while (simd_any(hit && m != jb)) {
                                                    if (hit && m != jb) {
                                                        const uint32_t gm = S.bG[m];
                                                        const float Mm = S.bM[m];
                                                        const uint32_t xm = (gm << 6) | s;
                                                        const float cm = Mm + step_err_exact(coarse_word_q2(xm * K0p), S.tab_err);
                                                        if (cm < cost || (cm == cost && (as_type<uint32_t>(Mm) < mb_bits ||
                                                                                         (as_type<uint32_t>(Mm) == mb_bits && gm < gb)))) {
                                                            hit = false;
                                                        }
                                                        m = uint32_t(ring_b[m]);
                                                    }
                                                }
                                                nsup += int32_t(popcount(hm0)) - int32_t(popcount(ballot32(hit)));
                                            }
                                        }
                                        const uint32_t hm = ballot32(hit);
                                        if (hm) {
                                            int32_t base_idx = 0;
                                            if (lane == 0u) base_idx = atomic_fetch_add_explicit(&S.cnt, int32_t(popcount(hm)), memory_order_relaxed);
                                            base_idx = simd_shuffle(base_idx, 0);
                                            if (hit) {
                                                const int32_t idx = base_idx + int32_t(popcount(hm & below));
                                                if (idx < TG::BUF) {
                                                    S.buf[idx] = (uint64_t(as_type<uint32_t>(cost)) << 32) | uint64_t((jb << 8) | s);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (lane == 0u && nsup) atomic_fetch_add_explicit(&S.nsup, nsup, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            cnt = atomic_load_explicit(&S.cnt, memory_order_relaxed);
            const int32_t raw = mate ? (cnt + atomic_load_explicit(&S.nsup, memory_order_relaxed)) : cnt;
            if (cnt > TG::BUF) {
                if (all_fit) return false;
                cal = clamp(float(raw) / ptarget, 0.0625f, 16.0f);
                if (mate) {
                    rho = clamp(float(raw) / float(cnt), 1.0f, 8.0f);
                    if (tid == 0u) S.T_hi = S.T;
                    ptarget = fmin(want * rho / cal, ptarget * 0.9f);
                } else {
                    mate = true;
                    ptarget = fmin(want * rho / cal, ptarget);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            // dedup_and_minmax
            if (!mate) {
                for (int32_t hh = int32_t(tid); hh < TG::HS_DEDUP; hh += NT) atomic_store_explicit(&hhead_b[hh], 0xFFFFFFFFu, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint32_t u = q2_hit_u(S, uint32_t(S.buf[i]));
                    const uint32_t prev = atomic_exchange_explicit(&hhead_b[(u * 0x9E3779B1u) >> (32 - TG::HHB)], uint32_t(i), memory_order_relaxed);
                    nxt_a[i] = uint16_t(prev);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint32_t dropm = 0u;
                int32_t nd = 0;
                uint32_t l_min = 0x7F800000u, l_max = 0u;
                for (int32_t r = 0; r < TG::RMAX; r++) {
                    const int32_t i = r * NT + int32_t(tid);
                    if (i < cnt) {
                        const uint64_t kv = S.buf[i];
                        const uint32_t low = uint32_t(kv);
                        const uint32_t cost = uint32_t(kv >> 32);
                        const uint32_t j1 = low >> 8;
                        const uint32_t g1 = S.bG[j1];
                        const uint32_t uv = ((g1 & MASK_B) << 6) | (low & 0x3Fu);
                        uint32_t p_u = atomic_load_explicit(&hhead_b[(uv * 0x9E3779B1u) >> (32 - TG::HHB)], memory_order_relaxed);
                        bool drop = false;
                        if (!(p_u == uint32_t(i) && nxt_a[i] == 0xFFFFu)) {
                            while (p_u != 0xFFFFFFFFu && p_u != 0xFFFFu) {
                                if (p_u != uint32_t(i)) {
                                    const uint64_t kv2 = S.buf[p_u];
                                    const uint32_t low2 = uint32_t(kv2);
                                    if (((low2 ^ low) & 0x3Fu) == 0u) {
                                        const uint32_t j2 = low2 >> 8;
                                        const uint32_t g2 = S.bG[j2];
                                        if (((g2 ^ g1) & MASK_B) == 0u) {
                                            const uint32_t cost2 = uint32_t(kv2 >> 32);
                                            bool better = cost2 < cost;
                                            if (cost2 == cost) {
                                                const uint32_t m1 = as_type<uint32_t>(S.bM[j1]);
                                                const uint32_t m2 = as_type<uint32_t>(S.bM[j2]);
                                                better = (m2 < m1) || (m2 == m1 && g2 < g1);
                                            }
                                            if (better) { drop = true; break; }
                                        }
                                    }
                                }
                                p_u = uint32_t(nxt_a[p_u]);
                            }
                        }
                        if (drop) { dropm |= (1u << uint32_t(r)); nd++; }
                        else { l_min = min(l_min, cost); l_max = max(l_max, cost); }
                    }
                }
                nd = simd_sum(nd);
                l_min = simd_min(l_min);
                l_max = simd_max(l_max);
                if (lane == 0u) {
                    if (nd) atomic_fetch_add_explicit(&S.ndrop, nd, memory_order_relaxed);
                    atomic_fetch_min_explicit(&S.umin, l_min, memory_order_relaxed);
                    atomic_fetch_max_explicit(&S.umax, l_max, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                nu = cnt - atomic_load_explicit(&S.ndrop, memory_order_relaxed);
                if (nu >= need_k || all_fit || S.T == QINF) {
                    for (int32_t r = 0; r < TG::RMAX; r++) {
                        const int32_t i = r * NT + int32_t(tid);
                        if (i < cnt && (((dropm >> uint32_t(r)) & 1u) != 0u)) S.buf[i] = 0xFFFFFFFFFFFFFFFFul;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                uint32_t l_min = 0x7F800000u, l_max = 0u;
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint32_t uc = uint32_t(S.buf[i] >> 32);
                    l_min = min(l_min, uc); l_max = max(l_max, uc);
                }
                l_min = simd_min(l_min); l_max = simd_max(l_max);
                if (lane == 0u) {
                    atomic_fetch_min_explicit(&S.umin, l_min, memory_order_relaxed);
                    atomic_fetch_max_explicit(&S.umax, l_max, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                nu = cnt;
            }

            if (nu > 0) {
                rho = clamp(float(raw) / float(nu), 1.0f, 8.0f);
                cal = clamp(float(raw) / ptarget, 0.0625f, 16.0f);
            }
            if (nu >= need_k || all_fit || S.T == QINF) { done = true; break; }
            if (tid == 0u) S.T_lo = S.T;
            ptarget = fmin(fmax(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (!done || nu <= 0) return false;

        if (is_p1_last) {
            uint64_t best = 0xFFFFFFFFFFFFFFFFul;
            uint32_t best_j = 0u;
            for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                const uint64_t kv = S.buf[i];
                if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                    const uint32_t uc = uint32_t(kv >> 32);
                    const uint32_t low = uint32_t(kv);
                    const uint32_t uv = q2_hit_u(S, low);
                    const uint64_t key = (uint64_t(uc) << 32) | uint64_t(uv);
                    if (key < best) { best = key; best_j = low >> 8; }
                }
            }
            for (uint16_t off = 16; off > 0; off >>= 1) {
                const uint64_t ob = shfl_xor_u64(best, off);
                const uint32_t oj = simd_shuffle_xor(best_j, off);
                if (ob < best) { best = ob; best_j = oj; }
            }
            if (lane == 0u) {
                S.wbest[wid] = best;
                atomic_store_explicit(&S.hist[wid], int32_t(best_j), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0u) {
                best = (lane < uint32_t(TG::NW)) ? S.wbest[lane] : 0xFFFFFFFFFFFFFFFFul;
                best_j = (lane < uint32_t(TG::NW)) ? uint32_t(atomic_load_explicit(&S.hist[lane], memory_order_relaxed)) : 0u;
                for (uint16_t off = 16; off > 0; off >>= 1) {
                    const uint64_t ob = shfl_xor_u64(best, off);
                    const uint32_t oj = simd_shuffle_xor(best_j, off);
                    if (ob < best) { best = ob; best_j = oj; }
                }
                if (lane == 0u) {
                    if (best >= 0x7F80000000000000ul) {
                        atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                    } else {
                        S.o_state = int32_t(S.anc[best_j]);
                        atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return (atomic_load_explicit(&S.flag, memory_order_relaxed) == 0);
        }

        device uint32_t* bt_row = pass1 ? nullptr : (bt_tile + uint64_t(t) * uint64_t(K));
        if (!q2_select_beam(S, cnt, nu, K, pass1, t, h_pass1, bt_row, tid, lane, wid, below)) return false;

        if (pass1 && t >= h_pass1 + 6 &&
            atomic_load_explicit(&S.anc_min, memory_order_relaxed) == atomic_load_explicit(&S.anc_max, memory_order_relaxed)) {
            if (tid == 0u) S.o_state = int32_t(atomic_load_explicit(&S.anc_min, memory_order_relaxed));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return true;
        }

        if (tid == 0u) {
            S.Kcur = min(nu, K);
            S.Mmin = as_type<float>(atomic_load_explicit(&S.umin_sel, memory_order_relaxed));
            S.Mmax = as_type<float>(atomic_load_explicit(&S.umax_sel, memory_order_relaxed));
            S.rho = rho;
            if (!all_fit && S.T != QINF) S.cal = cal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return true;
}

template <int NT, int UNR>
inline void q2_fused_impl(
    device const float* X,
    device uint32_t* bt_pool,
    device int64_t* states_out,
    device int32_t* status_out,
    device atomic_int* tile_ctr,
    constant Q2FusedParams& a,
    threadgroup Q2TG<NT>& S,
    uint32_t tid, uint32_t lane, uint32_t wid, uint32_t gid
) {
    using TG = Q2TG<NT>;
    const float QINF = as_type<float>(0x7F800000u);
    const int32_t B = a.B, n = a.n, K = a.K;
    const uint32_t below = (1u << lane) - 1u;
    const int32_t nf = 1 << a.f_bits;
    device uint32_t* bt_tile = bt_pool + uint64_t(gid) * uint64_t(n - 4) * uint64_t(K);

    bool first_iter = true;
    for (;;) {
        int32_t b;
        if (!a.persistent) {
            if (!first_iter) break;
            first_iter = false;
            b = int32_t(gid);
        } else {
            if (tid == 0u) S.tile_b = atomic_fetch_add_explicit(tile_ctr, 1, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            b = S.tile_b;
        }
        if (b >= B) break;

        int32_t nonfin = 0, huge = 0;
        const int32_t n4 = n * 4;
        const uint64_t xbase = uint64_t(b) * uint64_t(n4);
        for (int32_t i = int32_t(tid); i < n4; i += NT) {
            const float xv = X[xbase + uint64_t(i)];
            S.xs[i] = xv;
            if (!isfinite(xv)) nonfin = 1;
            else if (!(fabs(xv) <= X_LIMIT)) huge = 1;
        }
        if (tid == 0u) {
            S.o_state = 0;
            atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int32_t mask_bad = (simd_any(nonfin != 0) ? 1 : 0) | (simd_any(huge != 0) ? 2 : 0);
        if (lane == 0u && mask_bad) atomic_fetch_or_explicit(&S.flag, mask_bad, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int32_t flg = atomic_load_explicit(&S.flag, memory_order_relaxed);
        if (flg != 0) {
            if (tid == 0u) status_out[b] = (flg & 1) ? -999999 : 2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        const int32_t h = n / 2;
        if (!q2_beam_steps<NT, UNR>(S, a, n, n, n - h, true, h, 0, K, nullptr, tid, lane, wid, below)) {
            if (tid == 0u) status_out[b] = 2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        const int32_t st = S.o_state;
        if (!q2_beam_steps<NT, UNR>(S, a, n, n - 4, 0, false, h, st, K, bt_tile, tid, lane, wid, below)) {
            if (tid == 0u) status_out[b] = 2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // Fused 3-step exact closure + fine-bit reconstruction
        threadgroup uint32_t* us   = reinterpret_cast<threadgroup uint32_t*>(&S.buf[0]);
        threadgroup uint8_t* syms  = reinterpret_cast<threadgroup uint8_t*>(&S.buf[0]) + 256;
        threadgroup float* terr    = reinterpret_cast<threadgroup float*>(&S.buf[0]) + 256;
        threadgroup float* e3_sym  = terr + 1024;

        const int32_t t0 = n - 4;
        const int32_t Kcur = S.Kcur;
        const uint32_t g_end = uint32_t(st) & MASK_G;
        const uint32_t sf0 = (g_end >> 12) & 0x3Fu;
        const uint32_t sf1 = (g_end >> 6) & 0x3Fu;
        const uint32_t sf2 = g_end & 0x3Fu;

        for (int32_t idx = int32_t(tid); idx < 1024; idx += NT) {
            const int32_t r = idx >> 8;
            const int32_t v = (idx >> 6) & 3;
            const int32_t cv = idx & 63;
            float best_e = QINF;
            if (cv <= CMAX) {
                const float xv = S.xs[4 * (t0 + r) + v];
                const int32_t base_q = a.sc * cv;
                for (int32_t f = 0; f < nf; f++) {
                    const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
                    if (e < best_e) best_e = e;
                }
            }
            terr[idx] = best_e;
            best_e = simd_min(best_e);
            if (lane == 0u) atomic_store_explicit(&S.hist[idx >> 5], as_type<int32_t>(best_e), memory_order_relaxed);
        }
        if (tid == 0u) {
            atomic_store_explicit(&S.ub, 0x7F800000u, memory_order_relaxed);
            atomic_store_explicit(&S.next, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            S.wmin[tid] = fmin(as_type<float>(atomic_load_explicit(&S.hist[2 * tid], memory_order_relaxed)),
                               as_type<float>(atomic_load_explicit(&S.hist[2 * tid + 1], memory_order_relaxed)));
        }
        if (tid < 64u) {
            const uint32_t s3 = (tid << 18) | g_end;
            const float e3v = step_err_exact(coarse_word_q2(s3 * a.K0[3]), terr + 768);
            e3_sym[tid] = e3v;
            const float wm = simd_min(e3v);
            if (lane == 0u) atomic_store_explicit(&S.hist[64 + wid], as_type<int32_t>(wm), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float em_r3_tight = fmin(as_type<float>(atomic_load_explicit(&S.hist[64], memory_order_relaxed)),
                                       as_type<float>(atomic_load_explicit(&S.hist[65], memory_order_relaxed)));
        const float em_r0 = ((S.wmin[0] + S.wmin[1]) + S.wmin[2]) + S.wmin[3];
        const float em_r1 = ((S.wmin[4] + S.wmin[5]) + S.wmin[6]) + S.wmin[7];
        const float em_r2 = ((S.wmin[8] + S.wmin[9]) + S.wmin[10]) + S.wmin[11];

        const float m_tier = S.Mmin + 0.25f * S.D;
        uint32_t best_tot = 0x7F800000u;
        uint64_t best_key = 0xFFFFFFFFFFFFFFFFul;

        for (int32_t tier = 0; tier < 2; tier++) {
            for (int32_t j = int32_t(wid); j < Kcur; j += TG::NW) {
                const float mj = S.bM[j];
                if ((tier == 0) ? (mj > m_tier) : (mj <= m_tier)) continue;
                float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3_tight;
                uint32_t ub_u = 0u;
                if (lane == 0u) ub_u = atomic_load_explicit(&S.ub, memory_order_relaxed);
                ub_u = simd_shuffle(ub_u, 0);
                if (lb4 > as_type<float>(ub_u)) continue;

                const uint32_t gj = S.bG[j];
                const uint32_t sym_a = lane;
                const uint32_t sym_b = lane + 32u;

                const uint32_t s0a = ((gj << 6) | sym_a) & MASK_L;
                const uint32_t s1a = ((s0a << 6) | sf0) & MASK_L;
                const uint32_t s2a = ((s1a << 6) | sf1) & MASK_L;
                float tota = mj + step_err_exact(coarse_word_q2(s0a * a.K0[0]), terr);
                tota += step_err_exact(coarse_word_q2(s1a * a.K0[1]), terr + 256);
                tota += step_err_exact(coarse_word_q2(s2a * a.K0[2]), terr + 512);
                tota += e3_sym[sym_a];

                const uint32_t s0b = ((gj << 6) | sym_b) & MASK_L;
                const uint32_t s1b = ((s0b << 6) | sf0) & MASK_L;
                const uint32_t s2b = ((s1b << 6) | sf1) & MASK_L;
                float totb = mj + step_err_exact(coarse_word_q2(s0b * a.K0[0]), terr);
                totb += step_err_exact(coarse_word_q2(s1b * a.K0[1]), terr + 256);
                totb += step_err_exact(coarse_word_q2(s2b * a.K0[2]), terr + 512);
                totb += e3_sym[sym_b];

                const uint32_t uta = as_type<uint32_t>(tota);
                const uint32_t utb = as_type<uint32_t>(totb);
                const uint32_t mj_bits = as_type<uint32_t>(mj);
                const uint64_t key_a = (uint64_t(mj_bits) << 32) | uint64_t((gj << 6) | sym_a);
                const uint64_t key_b = (uint64_t(mj_bits) << 32) | uint64_t((gj << 6) | sym_b);
                if (uta < best_tot || (uta == best_tot && key_a < best_key)) { best_tot = uta; best_key = key_a; }
                if (utb < best_tot || (utb == best_tot && key_b < best_key)) { best_tot = utb; best_key = key_b; }
                const uint32_t wtot = simd_min(min(uta, utb));
                if (lane == 0u) atomic_fetch_min_explicit(&S.ub, wtot, memory_order_relaxed);
            }
            if (tier == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t gtot = atomic_load_explicit(&S.ub, memory_order_relaxed);
        uint64_t win = (best_tot == gtot) ? best_key : 0xFFFFFFFFFFFFFFFFul;
        for (uint16_t off = 16; off > 0; off >>= 1) win = min(win, shfl_xor_u64(win, off));
        if (lane == 0u) S.wbest[wid] = win;
        if (tid == 0u) S.besti = -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            win = (lane < uint32_t(TG::NW)) ? S.wbest[lane] : 0xFFFFFFFFFFFFFFFFul;
            for (uint16_t off = 16; off > 0; off >>= 1) win = min(win, shfl_xor_u64(win, off));
            if (lane == 0u) S.cut = win;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint64_t wkey = S.cut;
        const uint32_t wg = uint32_t(wkey) >> 6;
        for (int32_t k = int32_t(tid); k < Kcur; k += NT) {
            if (S.bG[k] == wg) S.besti = k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int32_t j = S.besti;
            if (gtot >= 0x7F800000u || uint32_t(wkey >> 32) == 0xFFFFFFFFu || j < 0) {
                atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
            } else {
                syms[t0 + 0] = uint8_t(wkey & 0x3Ful);
                syms[t0 + 1] = uint8_t(sf0);
                syms[t0 + 2] = uint8_t(sf1);
                syms[t0 + 3] = uint8_t(sf2);
                for (int32_t t = t0 - 1; t >= 0; t--) {
                    const uint32_t entry = bt_tile[uint64_t(t) * uint64_t(K) + uint64_t(j)];
                    syms[t] = uint8_t(entry & 0x3Fu);
                    j = int32_t(entry >> 8);
                }
                uint32_t g = g_end;
                for (int32_t t = 0; t < n; t++) {
                    g = ((g << 6) | uint32_t(syms[t])) & MASK_G;
                    us[t] = g;
                }
                atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&S.flag, memory_order_relaxed) != 0) {
            if (tid == 0u) status_out[b] = 2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        for (int32_t t = int32_t(tid); t < n; t += NT) {
            const uint32_t prev_g = (t == 0) ? g_end : us[t - 1];
            const uint32_t x_t = ((prev_g << 6) | (us[t] & 0x3Fu)) & MASK_L;
            const uint32_t K0f = a.K0[t & 3];
            const uint32_t cw = coarse_word_q2(x_t * K0f);
            uint32_t f_pack = 0u;
            for (int32_t v = 0; v < 4; v++) {
                const int32_t cv = int32_t((cw >> (8 * v)) & 0xFFu);
                const float xv = S.xs[4 * t + v];
                const int32_t base_q = a.sc * cv;
                float best_e = QINF;
                int32_t best_f = 0;
                for (int32_t f = 0; f < nf; f++) {
                    const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
                    if (e < best_e) { best_e = e; best_f = f; }
                }
                f_pack |= (uint32_t(best_f) << (4 * v));
            }
            states_out[uint64_t(b) * uint64_t(n) + uint64_t(t)] = int64_t(uint64_t(x_t) | (uint64_t(f_pack) << 32));
        }
        if (tid == 0u) status_out[b] = 0;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

#define DEFINE_Q2_KERNEL(NAME, NT, UNR) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device uint32_t* bt_pool [[buffer(1)]], \
    device int64_t* states_out [[buffer(2)]], \
    device int32_t* status_out [[buffer(3)]], \
    device atomic_int* tile_ctr [[buffer(4)]], \
    constant Q2FusedParams& a [[buffer(5)]], \
    uint32_t tid [[thread_index_in_threadgroup]], \
    uint32_t lane [[thread_index_in_simdgroup]], \
    uint32_t wid [[simdgroup_index_in_threadgroup]], \
    uint32_t gid [[threadgroup_position_in_grid]] \
) { \
    threadgroup Q2TG<NT> S; \
    q2_fused_impl<NT, UNR>(X, bt_pool, states_out, status_out, tile_ctr, a, S, tid, lane, wid, gid); \
}

DEFINE_Q2_KERNEL(pmsplit_q2_fused_nt128, 128, 2)
DEFINE_Q2_KERNEL(pmsplit_q2_fused_nt160, 160, 4)
DEFINE_Q2_KERNEL(pmsplit_q2_fused_nt256, 256, 4)
