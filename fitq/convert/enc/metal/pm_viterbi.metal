// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon Metal port of FITQ 1.0 pm_viterbi.cu (t2, t2p5, t3 long-state Viterbi + widened closure).
#include <metal_stdlib>
using namespace metal;

constant uint32_t BUFN = 8192u;
constant uint32_t NBIN = 256u;
constant uint32_t NT_FWD = 256u;
constant uint32_t NT_CLOSE = 256u;

struct VArgs {
    uint32_t C0, C1, em;
    int32_t esh, oadd;
    uint32_t oam;
    int32_t XR, xre, x17;
    float centre, unit;
    int32_t nf;
    int32_t fsrc[3];
    int32_t frot[3];
    uint32_t fmask[3];
    uint32_t ysel, nm;
    uint32_t K2, K3, C2x, M1, M2;
    int32_t R5, A5;
    int32_t tsel;
};

struct FwdParams {
    int32_t B, n, L, kS, K, par0;
    float tau0;
    int32_t has_cstart, has_cend;
    uint32_t stride_u64;
};

struct DecParams {
    int32_t B, n, par0;
};

struct CloseArgs {
    int32_t B, n, T, K, kS, L, LG, LB, c1, count0, par0, NSL;
    uint32_t maskL, maskG;
    uint32_t d61_stride;
    uint32_t l61_stride;
    uint32_t sm_u64_stride;
};

inline uint32_t rotl32(uint32_t x, int32_t r) {
    return r ? ((x << uint32_t(r)) | (x >> uint32_t(32 - r))) : x;
}

inline uint32_t byte_perm0(uint32_t a, uint32_t sel) {
    uint32_t out = 0u;
    for (int i = 0; i < 4; i++) {
        uint32_t k = (sel >> uint32_t(4 * i)) & 7u;
        uint32_t bv = (k < 4u) ? ((a >> uint32_t(8 * k)) & 0xFFu) : 0u;
        out |= bv << uint32_t(8 * i);
    }
    return out;
}

inline uint32_t pdf_word(uint32_t s, int32_t odd, uint32_t C0, uint32_t C1, uint32_t prm, uint32_t pad) {
    int32_t kind = int32_t(prm & 3u);
    int32_t r = int32_t((prm >> 2) & 31u);
    int32_t fsh = int32_t((prm >> 7) & 31u);
    uint32_t y = (kind == 0) ? s : ((kind == 1) ? rotl32(s, r) : (s ^ (s >> uint32_t(r))));
    uint32_t p = y * (odd ? C1 : C0);
    uint32_t F = s >> uint32_t(fsh);
    uint32_t w0, w1;
    if ((prm >> 12) & 1u) {
        w0 = 8u * ((((p & 0x07070707u) * 0x01010101u) >> 24)) + (F & 7u);
        w1 = 8u * (((((p >> 4) & 0x07070707u) * 0x01010101u) >> 24)) + ((F >> 8) & 7u);
    } else {
        w0 = 4u * ((((p & 0x0F0F0F0Fu) * 0x01010101u) >> 24)) + (F & 3u);
        w1 = 4u * (((((p >> 4) & 0x0F0F0F0Fu) * 0x01010101u) >> 24)) + ((F >> 8) & 3u);
    }
    return w0 | (w1 << 8) | (pad << 16) | (pad << 24);
}

inline uint32_t pm_word(uint32_t s, int32_t ph, constant VArgs& a) {
    int32_t odd = ph & 1;
    int32_t mode = a.x17 & 0xFF;
    if (mode == 5) {
        uint32_t c_ph = (ph == 0) ? a.C0 : ((ph == 1) ? a.C1 : ((ph == 2) ? a.K2 : a.K3));
        uint32_t r1 = s * c_ph;
        uint32_t r2 = s * a.C2x;
        return (rotl32(r2 & a.M2, a.R5) + (r1 & a.M1)) * 0x11u + (a.A5 ? r1 : r2);
    }
    if (mode == 3) {
        uint32_t p = (s | (s << 24)) * a.C0;
        uint32_t w0 = ((p & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
        uint32_t w1 = (((p >> 4) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
        uint32_t pad = uint32_t(a.x17 >> 8) & 0xFFu;
        return w0 | (w1 << 8) | (pad << 16) | (pad << 24);
    }
    if (mode == 7) {
        return pdf_word(s, odd, a.C0, a.C1, a.ysel, uint32_t(a.x17 >> 8) & 0xFFu);
    }
    if (mode == 4) {
        uint32_t p = byte_perm0(s, a.ysel) * (odd ? a.C1 : a.C0);
        uint32_t w0 = ((p & a.nm) * 0x01010101u) >> 24;
        uint32_t w1 = (((p >> 4) & a.nm) * 0x01010101u) >> 24;
        uint32_t pad = uint32_t(a.x17 >> 8) & 0xFFu;
        return w0 | (w1 << 8) | (pad << 16) | (pad << 24);
    }
    if (a.nf) {
        uint32_t P0 = s * a.C0;
        uint32_t P1 = s * a.C1;
        uint32_t r = 0u;
        for (int i = 0; i < a.nf; i++) {
            r += rotl32(a.fsrc[i] ? P1 : P0, a.frot[i]) & a.fmask[i];
        }
        return r;
    }
    uint32_t p = odd
        ? (s * a.C1 + (a.oadd ? (((s >> uint32_t(a.oadd)) & a.oam) * a.C0) : 0u))
        : (((s >> uint32_t(a.esh)) & a.em) * a.C0);
    if (a.XR && (odd || a.xre)) p ^= rotl32(p, a.XR);
    if (mode == 2) return (p & 0x0F0F0F0Fu) + (rotl32(p, (a.x17 >> 8) & 31) & 0x0F0F0F0Fu);
    return mode ? ((p & 0x77777777u) * 0x11u) : p;
}

inline float pm_err(uint32_t s, int32_t ph, constant VArgs& a, float4 xv) {
    uint32_t r = pm_word(s, ph, a);
    float e = 0.0f;
    float d0 = xv.x - (float((r) & 255u) - a.centre) * a.unit;
    e = fma(d0, d0, e);
    float d1 = xv.y - (float((r >> 8) & 255u) - a.centre) * a.unit;
    e = fma(d1, d1, e);
    float d2 = xv.z - (float((r >> 16) & 255u) - a.centre) * a.unit;
    e = fma(d2, d2, e);
    float d3 = xv.w - (float((r >> 24) & 255u) - a.centre) * a.unit;
    e = fma(d3, d3, e);
    return e;
}

// Non-contracted torch eager reduction order (compiled with fastMathEnabled = NO): (e0 + e2) + (e1 + e3)
inline float tcost(float M, uint32_t s, int32_t ph, constant VArgs& a, float4 xv, threadgroup const float* vt) {
    uint32_t r = pm_word(s, ph, a);
    float d0 = xv.x - vt[(r) & 255u];
    float d1 = xv.y - vt[(r >> 8) & 255u];
    float d2 = xv.z - vt[(r >> 16) & 255u];
    float d3 = xv.w - vt[(r >> 24) & 255u];
    float e0 = d0 * d0;
    float e1 = d1 * d1;
    float e2 = d2 * d2;
    float e3 = d3 * d3;
    return M + ((e0 + e2) + (e1 + e3));
}

inline bool pm_fwd_cand(
    int64_t it, bool f0, int32_t kS, int32_t R, uint32_t maskL, int32_t odd,
    constant VArgs& a, float4 xv,
    device const uint32_t* slot_bk, device const int32_t* slot_start,
    device const int32_t* blist, device const uint32_t* kept, device const float* Mk,
    bool cend_t, int32_t en, int32_t cbits, uint32_t cmask, uint32_t cval,
    thread uint32_t& u, thread float& best
) {
    const float QINF = as_type<float>(0x7f800000u);
    best = QINF;
    if (f0) {
        u = uint32_t(it);
        best = pm_err(u, odd, a, xv);
    } else {
        int32_t sl = int32_t(it >> kS);
        uint32_t bk = slot_bk[sl];
        uint32_t c = uint32_t(it & int64_t(R - 1));
        u = (bk << uint32_t(kS)) | c;
        int32_t s0 = slot_start[sl];
        int32_t s1 = slot_start[sl + 1];
        for (int32_t q = s0; q < s1; q++) {
            int32_t j = blist[q];
            uint32_t s = ((kept[j] << uint32_t(kS)) | c) & maskL;
            float cst = Mk[j] + pm_err(s, odd, a, xv);
            if (cst < best) best = cst;
        }
    }
    bool have = best < QINF;
    if (cend_t && u != uint32_t(en)) have = false;
    if (cbits > 0 && (u & cmask) != cval) have = false;
    return have;
}

kernel void pm_fwd(
    device const float* X           [[buffer(0)]],
    device const int32_t* cstart    [[buffer(1)]],
    device const int32_t* cend      [[buffer(2)]],
    device uint32_t* gl             [[buffer(3)]],
    device uint16_t* gp             [[buffer(4)]],
    device int32_t* status          [[buffer(5)]],
    device float* gc                [[buffer(6)]],
    device uint64_t* sc_buf         [[buffer(7)]],
    device atomic_uint* g_tsel      [[buffer(8)]],
    constant FwdParams& fp          [[buffer(9)]],
    constant VArgs& a               [[buffer(10)]],
    uint32_t tid                    [[thread_index_in_threadgroup]],
    uint32_t gid                    [[threadgroup_position_in_grid]],
    uint32_t num_groups             [[threadgroups_per_grid]]
) {
    const float QINF = as_type<float>(0x7f800000u);
    const uint32_t nt = NT_FWD;
    const uint32_t lane = tid & 31u;
    const int32_t B = fp.B, n = fp.n, L = fp.L, kS = fp.kS, K = fp.K, par0 = fp.par0;
    const int32_t LG = L - kS;
    const int32_t LB = LG - kS;
    const int32_t NBK = 1 << LB;
    const int32_t R = 1 << kS;
    const uint32_t maskL = (L >= 32) ? 0xFFFFFFFFu : ((1u << uint32_t(L)) - 1u);
    const uint32_t maskG = (1u << uint32_t(LG)) - 1u;

    // Per-threadgroup private device scratch slice
    device uint64_t* base_u64 = sc_buf + uint64_t(gid) * uint64_t(fp.stride_u64);
    device uint64_t* buf = base_u64;                                              // [BUFN]
    device uint32_t* kept = reinterpret_cast<device uint32_t*>(buf + BUFN);       // [K]
    device float* Mk = reinterpret_cast<device float*>(kept + K);                 // [K]
    device int32_t* blist = reinterpret_cast<device int32_t*>(Mk + K);            // [K]
    device uint32_t* slot_bk = reinterpret_cast<device uint32_t*>(blist + K);     // [K]
    device int32_t* slot_start = reinterpret_cast<device int32_t*>(slot_bk + K);  // [K + 1]

    threadgroup atomic_int hist[NBIN];
    threadgroup atomic_int sc[16]; // 0 cnt, 1 nvalid, 2 nnb, 3 Kcur, 5 first_trunc
    threadgroup float sf[4];       // 0 Mmin, 1 T

    for (int32_t b = int32_t(gid); b < B; b += int32_t(num_groups)) {
        const int32_t st = fp.has_cstart ? cstart[b] : -1;
        const int32_t en = fp.has_cend ? cend[b] : -1;
        if (tid == 0) {
            atomic_store_explicit(&sc[3], 0, memory_order_relaxed);
            atomic_store_explicit(&sc[5], -1, memory_order_relaxed);
            sf[1] = fp.tau0;
            if (st >= 0) {
                kept[0] = uint32_t(st) & maskG;
                Mk[0] = 0.0f;
                atomic_store_explicit(&sc[3], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const bool free0 = st < 0;
        bool aborted = false;

        for (int32_t t = 0; t < n; t++) {
            const int32_t odd = (t + par0) & 3;
            const uint64_t xoff = (uint64_t(b) * uint64_t(n) + uint64_t(t)) * 4ull;
            const float4 xv = float4(X[xoff], X[xoff + 1], X[xoff + 2], X[xoff + 3]);
            const bool f0 = free0 && (t == 0);
            const int32_t Kcur = atomic_load_explicit(&sc[3], memory_order_relaxed);

            if (!f0) {
                int32_t P2 = 1;
                while (P2 < Kcur) P2 <<= 1;
                for (int32_t j = int32_t(tid); j < P2; j += int32_t(nt)) {
                    buf[j] = (j < Kcur)
                        ? ((uint64_t(kept[j] & uint32_t(NBK - 1)) << 32) | uint64_t(uint32_t(j)))
                        : ~0ull;
                }
                threadgroup_barrier(mem_flags::mem_device);
                for (int32_t k2 = 2; k2 <= P2; k2 <<= 1) {
                    for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                        for (int32_t i = int32_t(tid); i < P2; i += int32_t(nt)) {
                            int32_t ix = i ^ j2;
                            if (ix > i) {
                                uint64_t A = buf[i], Bv = buf[ix];
                                if ((A > Bv) == ((i & k2) == 0)) {
                                    buf[i] = Bv;
                                    buf[ix] = A;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_device);
                    }
                }
                for (int32_t i = int32_t(tid); i < Kcur; i += int32_t(nt)) {
                    blist[i] = int32_t(buf[i] & 0xFFFFFFFFull);
                }
                if (tid == 0) {
                    int32_t nn = 0;
                    for (int32_t i = 0; i < Kcur; i++) {
                        uint32_t bk = uint32_t(buf[i] >> 32);
                        if (i == 0 || bk != slot_bk[nn - 1]) {
                            slot_bk[nn] = bk;
                            slot_start[nn] = i;
                            nn++;
                        }
                    }
                    slot_start[nn] = Kcur;
                    atomic_store_explicit(&sc[2], nn, memory_order_relaxed);
                    float mn = QINF;
                    for (int32_t j = 0; j < Kcur; j++) mn = fmin(mn, Mk[j]);
                    sf[0] = mn;
                }
            } else if (tid == 0) {
                atomic_store_explicit(&sc[2], 0, memory_order_relaxed);
                sf[0] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            const int32_t nnb = atomic_load_explicit(&sc[2], memory_order_relaxed);
            const float Mmin = sf[0];
            const int64_t nitems = f0 ? (1ll << LG) : (int64_t(nnb) * int64_t(R));
            const bool cend_t = (en >= 0) && (t == n - 1);
            const int32_t cdd = n - 1 - t;
            const int32_t cbits = (en >= 0 && cdd >= 1) ? (LG - cdd * kS) : 0;
            const uint32_t cmask = (cbits > 0) ? ((cbits >= 32) ? 0xFFFFFFFFu : ((1u << uint32_t(cbits)) - 1u)) : 0u;
            const uint32_t cval = (cbits > 0) ? ((uint32_t(en) >> uint32_t(cdd * kS)) & cmask) : 0u;
            const int64_t nitems_pad = ((nitems + int64_t(nt) - 1) / int64_t(nt)) * int64_t(nt);

            for (int32_t pass = 0; pass < 24; pass++) {
                if (tid == 0) {
                    atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                    atomic_store_explicit(&sc[1], 0, memory_order_relaxed);
                }
                for (uint32_t i = tid; i < NBIN; i += nt) {
                    atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float T = (nitems <= int64_t(BUFN)) ? QINF : sf[1];
                for (int64_t it = int64_t(tid); it < nitems_pad; it += int64_t(nt)) {
                    uint32_t u = 0u;
                    float best = QINF;
                    bool have = (it < nitems) && pm_fwd_cand(
                        it, f0, kS, R, maskL, odd, a, xv,
                        slot_bk, slot_start, blist, kept, Mk,
                        cend_t, en, cbits, cmask, cval, u, best);
                    uint32_t v_cnt = simd_sum(uint32_t(have));
                    if (lane == 0 && v_cnt > 0u) {
                        atomic_fetch_add_explicit(&sc[1], int32_t(v_cnt), memory_order_relaxed);
                    }
                    bool below = have && ((best - Mmin) < T);
                    uint32_t b_cnt = simd_sum(uint32_t(below));
                    uint32_t b_off = simd_prefix_exclusive_sum(uint32_t(below));
                    int32_t base = 0;
                    if (lane == 0 && b_cnt > 0u) {
                        base = atomic_fetch_add_explicit(&sc[0], int32_t(b_cnt), memory_order_relaxed);
                    }
                    base = simd_broadcast_first(base);
                    if (below) {
                        int32_t idx = base + int32_t(b_off);
                        int32_t bin = 0;
                        if (isfinite(T) && T > 0.0f) {
                            bin = int32_t(((best - Mmin) / T) * float(NBIN));
                            bin = (bin < 0) ? 0 : ((bin >= int32_t(NBIN)) ? int32_t(NBIN - 1u) : bin);
                        }
                        atomic_fetch_add_explicit(&hist[bin], 1, memory_order_relaxed);
                        if (idx < int32_t(BUFN)) {
                            buf[idx] = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                const int32_t cnt = atomic_load_explicit(&sc[0], memory_order_relaxed);
                const int32_t nval = atomic_load_explicit(&sc[1], memory_order_relaxed);
                const int32_t need = (K < nval) ? K : nval;
                if (cnt >= need && cnt <= int32_t(BUFN)) break;
                if (tid == 0) {
                    if (cnt < need) {
                        sf[1] = T * 4.0f;
                    } else {
                        int32_t want = ((K + K / 2) < int32_t(BUFN)) ? (K + K / 2) : K;
                        int32_t acc = 0, e = int32_t(NBIN) - 1;
                        for (int32_t i = 0; i < int32_t(NBIN); i++) {
                            acc += atomic_load_explicit(&hist[i], memory_order_relaxed);
                            if (acc >= want) { e = i; break; }
                        }
                        sf[1] = T * float(e + 1) / float(NBIN);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (a.tsel && atomic_load_explicit(&sc[0], memory_order_relaxed) > int32_t(BUFN)) {
                const int32_t nval = atomic_load_explicit(&sc[1], memory_order_relaxed);
                const int32_t need = (K < nval) ? K : nval;
                uint64_t pre = 0ull;
                int32_t rank = need;
                for (int32_t sh = 56; sh >= 0; sh -= 8) {
                    for (uint32_t i = tid; i < NBIN; i += nt) {
                        atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint64_t hm = (sh == 56) ? 0ull : (~0ull << uint64_t(sh + 8));
                    for (int64_t it = int64_t(tid); it < nitems; it += int64_t(nt)) {
                        uint32_t u = 0u;
                        float best = QINF;
                        if (pm_fwd_cand(it, f0, kS, R, maskL, odd, a, xv,
                                        slot_bk, slot_start, blist, kept, Mk,
                                        cend_t, en, cbits, cmask, cval, u, best)) {
                            uint64_t k = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
                            if ((k & hm) == pre) {
                                atomic_fetch_add_explicit(&hist[int32_t((k >> uint64_t(sh)) & 255ull)], 1, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    int32_t acc = 0, d = int32_t(NBIN) - 1;
                    for (int32_t i = 0; i < int32_t(NBIN); i++) {
                        int32_t h_i = atomic_load_explicit(&hist[i], memory_order_relaxed);
                        if (acc + h_i >= rank) { d = i; break; }
                        acc += h_i;
                    }
                    rank -= acc;
                    pre |= uint64_t(uint32_t(d)) << uint64_t(sh);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0) atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int64_t it = int64_t(tid); it < nitems; it += int64_t(nt)) {
                    uint32_t u = 0u;
                    float best = QINF;
                    if (pm_fwd_cand(it, f0, kS, R, maskL, odd, a, xv,
                                    slot_bk, slot_start, blist, kept, Mk,
                                    cend_t, en, cbits, cmask, cval, u, best)) {
                        uint64_t k = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
                        if (k <= pre) {
                            int32_t idx = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                            if (idx < int32_t(BUFN)) buf[idx] = k;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (tid == 0) atomic_fetch_add_explicit(g_tsel, 1u, memory_order_relaxed);
            }

            const int32_t raw_cnt = atomic_load_explicit(&sc[0], memory_order_relaxed);
            const int32_t cnt = (raw_cnt < int32_t(BUFN)) ? raw_cnt : int32_t(BUFN);
            if (tid == 0 && raw_cnt > int32_t(BUFN) && atomic_load_explicit(&sc[5], memory_order_relaxed) < 0) {
                atomic_store_explicit(&sc[5], t, memory_order_relaxed);
            }
            int32_t P2 = 1;
            while (P2 < cnt) P2 <<= 1;
            for (int32_t i = cnt + int32_t(tid); i < P2; i += int32_t(nt)) buf[i] = ~0ull;
            threadgroup_barrier(mem_flags::mem_device);

            for (int32_t k2 = 2; k2 <= P2; k2 <<= 1) {
                for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                    for (int32_t i = int32_t(tid); i < P2; i += int32_t(nt)) {
                        int32_t ix = i ^ j2;
                        if (ix > i) {
                            uint64_t A = buf[i], Bv = buf[ix];
                            bool up = (i & k2) == 0;
                            if ((A > Bv) == up) {
                                buf[i] = Bv;
                                buf[ix] = A;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device);
                }
            }

            const int32_t Kn = (cnt < K) ? cnt : K;
            for (int32_t j = int32_t(tid); j < K; j += int32_t(nt)) {
                const uint64_t o = (uint64_t(b) * uint64_t(n) + uint64_t(t)) * uint64_t(K) + uint64_t(j);
                if (j < Kn) {
                    const uint32_t u = uint32_t(buf[j] & 0xFFFFFFFFull);
                    int32_t par = 0;
                    if (!f0) {
                        const uint32_t bk = u >> uint32_t(kS);
                        const uint32_t c = u & uint32_t(R - 1);
                        int32_t lo = 0, hi = nnb - 1;
                        while (lo < hi) {
                            int32_t mid = (lo + hi) >> 1;
                            if (slot_bk[mid] < bk) lo = mid + 1;
                            else hi = mid;
                        }
                        int32_t s0 = slot_start[lo], s1 = slot_start[lo + 1];
                        float best = QINF;
                        for (int32_t q = s0; q < s1; q++) {
                            int32_t jj = blist[q];
                            float cst = Mk[jj] + pm_err(((kept[jj] << uint32_t(kS)) | c) & maskL, odd, a, xv);
                            if (cst < best) { best = cst; par = jj; }
                        }
                    }
                    gl[o] = u;
                    gp[o] = uint16_t(par);
                } else {
                    gl[o] = 0xFFFFFFFFu;
                    gp[o] = 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_device);

            for (int32_t j = int32_t(tid); j < Kn; j += int32_t(nt)) {
                kept[j] = uint32_t(buf[j] & 0xFFFFFFFFull) & maskG;
                Mk[j] = as_type<float>(uint32_t(buf[j] >> 32));
            }
            threadgroup_barrier(mem_flags::mem_device);

            if (tid == 0) {
                atomic_store_explicit(&sc[3], Kn, memory_order_relaxed);
                float spread = (Kn > 0) ? (Mk[Kn - 1] - Mk[0]) : 1.0f;
                sf[1] = fmax(spread * 1.25f, 1e-6f);
                if (Kn == 0) status[b] = -1 - t;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (atomic_load_explicit(&sc[3], memory_order_relaxed) == 0) {
                aborted = true;
                break;
            }
        }
        if (!aborted) {
            const int32_t Kfin = atomic_load_explicit(&sc[3], memory_order_relaxed);
            for (int32_t j = int32_t(tid); j < K; j += int32_t(nt)) {
                gc[uint64_t(b) * uint64_t(K) + uint64_t(j)] = (j < Kfin) ? Mk[j] : QINF;
            }
            if (tid == 0) {
                int32_t ft = atomic_load_explicit(&sc[5], memory_order_relaxed);
                status[b] = (ft >= 0) ? (-100000 - ft) : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

kernel void pm_dec(
    device const int64_t* S         [[buffer(0)]],
    device int16_t* Q               [[buffer(1)]],
    constant DecParams& dp          [[buffer(2)]],
    constant VArgs& a               [[buffer(3)]],
    uint32_t gid                    [[thread_position_in_grid]]
) {
    const uint64_t total = uint64_t(dp.B) * uint64_t(dp.n);
    const uint64_t i = uint64_t(gid);
    if (i >= total) return;
    const int32_t t = int32_t(i % uint64_t(dp.n));
    const uint32_t r = pm_word(uint32_t(S[i]), (t + dp.par0) & 3, a);
    Q[i * 4 + 0] = int16_t((r) & 255u);
    Q[i * 4 + 1] = int16_t((r >> 8) & 255u);
    Q[i * 4 + 2] = int16_t((r >> 16) & 255u);
    Q[i * 4 + 3] = int16_t((r >> 24) & 255u);
}

inline uint32_t close_block_select_d(
    int32_t NE, int32_t k, device const uint32_t* D61,
    uint32_t tid, threadgroup atomic_int* hist, threadgroup int32_t* shr,
    thread int32_t& nless, thread int32_t& neq
) {
    uint32_t prefix = 0u, pmask = 0u;
    int32_t kk = k, nl = 0, ne = 0;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t i = tid; i < 256u; i += NT_CLOSE) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int32_t i = int32_t(tid); i < NE; i += int32_t(NT_CLOSE)) {
            uint32_t u = D61[i];
            if ((u & pmask) == prefix) {
                uint32_t d = (u >> uint32_t(shift)) & 255u;
                atomic_fetch_add_explicit(&hist[d], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int32_t acc = 0, dsel = 255;
            for (int32_t d = 0; d < 256; d++) {
                int32_t hd = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (acc + hd >= kk) { dsel = d; break; }
                acc += hd;
            }
            shr[0] = dsel;
            shr[1] = acc;
            shr[2] = atomic_load_explicit(&hist[dsel], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t dsel = shr[0];
        kk -= shr[1];
        nl += shr[1];
        ne = shr[2];
        prefix |= uint32_t(dsel) << uint32_t(shift);
        pmask |= 255u << uint32_t(shift);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nless = nl;
    neq = ne;
    return prefix;
}

inline uint32_t close_block_select_h(
    int32_t NE, int32_t k, uint32_t vth, int32_t kS, int32_t R,
    device const uint32_t* D61, device const uint32_t* sbk,
    uint32_t tid, threadgroup atomic_int* hist, threadgroup int32_t* shr,
    thread int32_t& nless, thread int32_t& neq
) {
    uint32_t prefix = 0u, pmask = 0u;
    int32_t kk = k, nl = 0, ne = 0;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t i = tid; i < 256u; i += NT_CLOSE) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int32_t i = int32_t(tid); i < NE; i += int32_t(NT_CLOSE)) {
            if (D61[i] == vth) {
                uint32_t u = (sbk[i >> kS] << uint32_t(kS)) | uint32_t(i & (R - 1));
                if ((u & pmask) == prefix) {
                    uint32_t d = (u >> uint32_t(shift)) & 255u;
                    atomic_fetch_add_explicit(&hist[d], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int32_t acc = 0, dsel = 255;
            for (int32_t d = 0; d < 256; d++) {
                int32_t hd = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (acc + hd >= kk) { dsel = d; break; }
                acc += hd;
            }
            shr[0] = dsel;
            shr[1] = acc;
            shr[2] = atomic_load_explicit(&hist[dsel], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t dsel = shr[0];
        kk -= shr[1];
        nl += shr[1];
        ne = shr[2];
        prefix |= uint32_t(dsel) << uint32_t(shift);
        pmask |= 255u << uint32_t(shift);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nless = nl;
    neq = ne;
    return prefix;
}

kernel void pm_close(
    device const float* X           [[buffer(0)]],
    device const int32_t* gstart    [[buffer(1)]],
    device const uint32_t* gl       [[buffer(2)]],
    device const uint16_t* gp       [[buffer(3)]],
    device const float* gc          [[buffer(4)]],
    device uint32_t* Dsc            [[buffer(5)]],
    device uint16_t* Psc            [[buffer(6)]],
    device int32_t* Lsc             [[buffer(7)]],
    device uint64_t* sm_buf         [[buffer(8)]],
    device int64_t* states          [[buffer(9)]],
    device int32_t* status          [[buffer(10)]],
    constant CloseArgs& c           [[buffer(11)]],
    constant VArgs& a               [[buffer(12)]],
    uint32_t tid                    [[thread_index_in_threadgroup]],
    uint32_t gid                    [[threadgroup_position_in_grid]],
    uint32_t num_groups             [[threadgroups_per_grid]]
) {
    const float QINF = as_type<float>(0x7f800000u);
    const uint32_t lane = tid & 31u;
    const int32_t B = c.B, K = c.K, kS = c.kS, R = 1 << kS, NBK = 1 << c.LB, T = c.T, n = c.n;
    const int32_t ns1 = 1 << (kS - c.c1);
    const int32_t NI = 1 << (c.LB + kS - c.c1);
    const uint32_t mlow = uint32_t(NBK - 1);

    // Per-threadgroup private device scratch layout
    device uint64_t* sm_base = sm_buf + uint64_t(gid) * uint64_t(c.sm_u64_stride);
    device uint64_t* key62 = sm_base;                                             // [NI]
    device uint32_t* D62 = reinterpret_cast<device uint32_t*>(key62 + NI);        // [NI]
    device uint32_t* kg = D62 + NI;                                               // [K]
    device float* kM = reinterpret_cast<device float*>(kg + K);                   // [K]
    device int32_t* mem = reinterpret_cast<device int32_t*>(kM + K);              // [K]
    device int32_t* sst = mem + K;                                                // [NSL + 1]
    device uint32_t* sbk = reinterpret_cast<device uint32_t*>(sst + c.NSL + 1);   // [NSL]
    device int32_t* bsl = reinterpret_cast<device int32_t*>(sbk + c.NSL);         // [NBK]
    device atomic_int* lcnt = reinterpret_cast<device atomic_int*>(bsl + NBK);    // [NBK + 1]
    device int32_t* lst = reinterpret_cast<device int32_t*>(lcnt + NBK + 1);      // [NBK + 1]

    device uint32_t* D61 = Dsc + uint64_t(gid) * uint64_t(c.d61_stride);
    device uint16_t* P61 = Psc + uint64_t(gid) * uint64_t(c.d61_stride);
    device int32_t* L61 = Lsc + uint64_t(gid) * uint64_t(c.l61_stride);

    threadgroup atomic_int hist[256];
    threadgroup atomic_int hb[1024];
    threadgroup int32_t shr[16];
    threadgroup atomic_uint shr_u[8];
    threadgroup float xs[12];
    threadgroup float vt[256];

    for (uint32_t q = tid; q < 256u; q += NT_CLOSE) {
        vt[q] = (float(q) - a.centre) * a.unit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t b = int32_t(gid); b < B; b += int32_t(num_groups)) {
        const uint32_t ge = uint32_t(gstart[b]) & c.maskG;
        for (int32_t j = int32_t(tid); j < K; j += int32_t(NT_CLOSE)) {
            kg[j] = gl[(uint64_t(b) * uint64_t(T) + uint64_t(T - 1)) * uint64_t(K) + uint64_t(j)];
            kM[j] = gc[uint64_t(b) * uint64_t(K) + uint64_t(j)];
        }
        if (tid < 12u) xs[tid] = X[(uint64_t(b) * uint64_t(n) + uint64_t(T)) * 4ull + uint64_t(tid)];
        for (int32_t i = int32_t(tid); i < NBK; i += int32_t(NT_CLOSE)) bsl[i] = 0;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (tid == 0) {
            int32_t Kc = 0;
            while (Kc < K && kM[Kc] < QINF) Kc++;
            shr[3] = Kc;
            for (int32_t j = 0; j < Kc; j++) bsl[kg[j] & mlow]++;
            int32_t ns = 0, o = 0;
            for (int32_t q = 0; q < NBK; q++) {
                int32_t cq = bsl[q];
                if (cq) { sbk[ns] = uint32_t(q); sst[ns] = o; bsl[q] = ns; o += cq; ns++; }
                else bsl[q] = -1;
            }
            sst[ns] = o;
            shr[4] = ns;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const int32_t Kc = shr[3], nsl = shr[4];
        for (int32_t j = int32_t(tid); j < Kc; j += int32_t(NT_CLOSE)) {
            uint32_t bk = kg[j] & mlow;
            int32_t rk = 0;
            for (int32_t i = 0; i < j; i++) rk += int32_t((kg[i] & mlow) == bk);
            mem[sst[bsl[bk]] + rk] = j;
        }
        threadgroup_barrier(mem_flags::mem_device);

        const int32_t NE = nsl * R;
        const int32_t phT = (T + c.par0) & 3;
        const float4 xT = float4(xs[0], xs[1], xs[2], xs[3]);
        const float4 xT1 = float4(xs[4], xs[5], xs[6], xs[7]);
        const float4 xT2 = float4(xs[8], xs[9], xs[10], xs[11]);

        if (tid == 0) {
            atomic_store_explicit(&shr_u[6], 0x7F800000u, memory_order_relaxed);
            atomic_store_explicit(&shr_u[7], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t dmin = 0x7F800000u, dmax = 0u;
        for (int32_t e = int32_t(tid); e < NE; e += int32_t(NT_CLOSE)) {
            int32_t sl = e >> kS;
            uint32_t sym = uint32_t(e & (R - 1));
            float best = QINF;
            int32_t bp = 0;
            for (int32_t q = sst[sl]; q < sst[sl + 1]; q++) {
                int32_t j = mem[q];
                float cst = tcost(kM[j], ((kg[j] << uint32_t(kS)) | sym) & c.maskL, phT, a, xT, vt);
                if (cst < best) { best = cst; bp = j; }
            }
            uint32_t bu = as_type<uint32_t>(best);
            D61[e] = bu;
            P61[e] = uint16_t(bp);
            dmin = min(dmin, bu);
            dmax = max(dmax, bu);
        }
        dmin = simd_min(dmin);
        dmax = simd_max(dmax);
        if (lane == 0) {
            atomic_fetch_min_explicit(&shr_u[6], dmin, memory_order_relaxed);
            atomic_fetch_max_explicit(&shr_u[7], dmax, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        uint32_t vth = 0xFFFFFFFFu, hth = 0xFFFFFFFFu;
        if (NE > c.count0) {
            const float Dlo = as_type<float>(atomic_load_explicit(&shr_u[6], memory_order_relaxed));
            const float Dhi = as_type<float>(atomic_load_explicit(&shr_u[7], memory_order_relaxed));
            const float scl = (Dhi > Dlo) ? (1023.0f / (Dhi - Dlo)) : 0.0f;
            for (uint32_t i = tid; i < 1024u; i += NT_CLOSE) atomic_store_explicit(&hb[i], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int32_t e = int32_t(tid); e < NE; e += int32_t(NT_CLOSE)) {
                int32_t bin = int32_t((as_type<float>(D61[e]) - Dlo) * scl);
                bin = max(0, min(1023, bin));
                atomic_fetch_add_explicit(&hb[bin], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int32_t acc = 0, eb = 1023;
                for (int32_t i = 0; i < 1024; i++) {
                    int32_t hi_v = atomic_load_explicit(&hb[i], memory_order_relaxed);
                    if (acc + hi_v >= c.count0) { eb = i; break; }
                    acc += hi_v;
                }
                shr[0] = eb;
                shr[1] = acc;
                shr[2] = atomic_load_explicit(&hb[eb], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int32_t eb = shr[0], nlb = shr[1], neb = shr[2], needb = c.count0 - nlb;
            if (neb <= 2048 && 2 * neb <= c.count0) {
                device uint64_t* ek = reinterpret_cast<device uint64_t*>(L61);
                if (tid == 0) atomic_store_explicit(&shr_u[3], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t e = int32_t(tid); e < NE; e += int32_t(NT_CLOSE)) {
                    uint32_t D = D61[e];
                    int32_t bin = max(0, min(1023, int32_t((as_type<float>(D) - Dlo) * scl)));
                    if (bin == eb) {
                        uint32_t pos = atomic_fetch_add_explicit(&shr_u[3], 1u, memory_order_relaxed);
                        ek[pos] = (uint64_t(D) << 32) | uint64_t((sbk[e >> kS] << uint32_t(kS)) | uint32_t(e & (R - 1)));
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                for (int32_t i = int32_t(tid); i < neb; i += int32_t(NT_CLOSE)) {
                    uint64_t k = ek[i];
                    int32_t rk = 0;
                    for (int32_t q = 0; q < neb; q++) rk += int32_t(ek[q] < k);
                    if (rk == needb - 1) {
                        shr[4] = int32_t(uint32_t(k >> 32));
                        shr[5] = int32_t(uint32_t(k));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                vth = uint32_t(shr[4]);
                hth = uint32_t(shr[5]);
            } else {
                int32_t nl = 0, ne = 0;
                vth = close_block_select_d(NE, c.count0, D61, tid, hist, shr + 8, nl, ne);
                int32_t need = c.count0 - nl;
                if (need < ne) {
                    int32_t nl2 = 0, ne2 = 0;
                    hth = close_block_select_h(NE, need, vth, kS, R, D61, sbk, tid, hist, shr + 8, nl2, ne2);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        // step T + 1
        const uint32_t f1 = (ge >> uint32_t(kS)) & ((1u << uint32_t(c.c1)) - 1u);
        const int32_t phT1 = (T + 1 + c.par0) & 3;
        for (int32_t i = int32_t(tid); i <= NBK; i += int32_t(NT_CLOSE)) {
            atomic_store_explicit(&lcnt[i], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (int32_t e = int32_t(tid); e < NE; e += int32_t(NT_CLOSE)) {
            uint32_t D = D61[e];
            uint32_t h61 = (sbk[e >> kS] << uint32_t(kS)) | uint32_t(e & (R - 1));
            if (D < vth || (D == vth && h61 <= hth)) {
                atomic_fetch_add_explicit(&lcnt[h61 & mlow], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) {
            int32_t o = 0;
            for (int32_t q = 0; q < NBK; q++) {
                int32_t cq = atomic_load_explicit(&lcnt[q], memory_order_relaxed);
                lst[q] = o;
                atomic_store_explicit(&lcnt[q], o, memory_order_relaxed);
                o += cq;
            }
            lst[NBK] = o;
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (int32_t e = int32_t(tid); e < NE; e += int32_t(NT_CLOSE)) {
            uint32_t D = D61[e];
            uint32_t h61 = (sbk[e >> kS] << uint32_t(kS)) | uint32_t(e & (R - 1));
            if (D < vth || (D == vth && h61 <= hth)) {
                int32_t pos = atomic_fetch_add_explicit(&lcnt[h61 & mlow], 1, memory_order_relaxed);
                L61[pos] = e;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        for (int32_t idx = int32_t(tid); idx < NI; idx += int32_t(NT_CLOSE)) {
            uint32_t key = uint32_t(idx) >> uint32_t(kS - c.c1);
            uint32_t hi = uint32_t(idx) & uint32_t(ns1 - 1);
            uint32_t sym = (hi << uint32_t(c.c1)) | f1;
            uint32_t bc = 0x7F800000u;
            uint64_t bk = ~0ull;
            for (int32_t q = lst[key]; q < lst[key + 1]; q++) {
                int32_t e = L61[q];
                uint32_t D = D61[e];
                uint32_t h61 = (sbk[e >> kS] << uint32_t(kS)) | uint32_t(e & (R - 1));
                uint32_t cb = as_type<uint32_t>(tcost(as_type<float>(D), ((h61 << uint32_t(kS)) | sym) & c.maskL, phT1, a, xT1, vt));
                uint64_t kk = (uint64_t(D) << 32) | uint64_t(h61);
                if (cb < bc || (cb == bc && kk < bk)) { bc = cb; bk = kk; }
            }
            D62[idx] = bc;
            key62[idx] = bk;
        }
        threadgroup_barrier(mem_flags::mem_device);

        // step T + 2: 3-pass lexicographic argmin over (cst, D, h62) using 32-bit atomics
        if (tid == 0) {
            atomic_store_explicit(&shr_u[0], 0x7F800000u, memory_order_relaxed);
            atomic_store_explicit(&shr_u[1], 0xFFFFFFFFu, memory_order_relaxed);
            atomic_store_explicit(&shr_u[2], 0xFFFFFFFFu, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int32_t phT2 = (T + 2 + c.par0) & 3;
        for (int32_t pass = 0; pass < 3; pass++) {
            uint32_t best_cst = atomic_load_explicit(&shr_u[0], memory_order_relaxed);
            uint32_t best_D = atomic_load_explicit(&shr_u[1], memory_order_relaxed);
            for (int32_t idx = int32_t(tid); idx < NI; idx += int32_t(NT_CLOSE)) {
                uint32_t D = D62[idx];
                if (D >= 0x7F800000u) continue;
                uint32_t h61 = uint32_t(key62[idx]);
                uint32_t sym = (uint32_t(idx & (ns1 - 1)) << uint32_t(c.c1)) | f1;
                uint32_t h62 = ((h61 << uint32_t(kS)) | sym) & c.maskG;
                uint32_t cst_u = as_type<uint32_t>(
                    tcost(as_type<float>(D), ((h62 << uint32_t(kS)) | (ge & uint32_t(R - 1))) & c.maskL, phT2, a, xT2, vt));
                if (pass == 0) {
                    atomic_fetch_min_explicit(&shr_u[0], cst_u, memory_order_relaxed);
                } else if (pass == 1) {
                    if (cst_u == best_cst) atomic_fetch_min_explicit(&shr_u[1], D, memory_order_relaxed);
                } else {
                    if (cst_u == best_cst && D == best_D) atomic_fetch_min_explicit(&shr_u[2], h62, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0) {
            uint32_t best_cst = atomic_load_explicit(&shr_u[0], memory_order_relaxed);
            uint32_t best_D = atomic_load_explicit(&shr_u[1], memory_order_relaxed);
            uint32_t best_h62 = atomic_load_explicit(&shr_u[2], memory_order_relaxed);
            if (best_cst >= 0x7F800000u || best_D == 0xFFFFFFFFu || best_h62 == 0xFFFFFFFFu) {
                status[b] = -2;
            } else {
                uint32_t h62 = best_h62;
                int32_t idx = int32_t(((h62 >> uint32_t(kS)) << uint32_t(kS - c.c1)) | ((h62 & uint32_t(R - 1)) >> uint32_t(c.c1)));
                uint32_t h61 = uint32_t(key62[idx]);
                int32_t e = bsl[(h61 >> uint32_t(kS)) & mlow] * R + int32_t(h61 & uint32_t(R - 1));
                int32_t j = int32_t(P61[e]);
                device int64_t* st = states + uint64_t(b) * uint64_t(n);
                st[T] = int64_t(((kg[j] << uint32_t(kS)) | (h61 & uint32_t(R - 1))) & c.maskL);
                st[T + 1] = int64_t(((h61 << uint32_t(kS)) | (h62 & uint32_t(R - 1))) & c.maskL);
                st[T + 2] = int64_t(((h62 << uint32_t(kS)) | (ge & uint32_t(R - 1))) & c.maskL);
                uint32_t nxt = 0u;
                for (int32_t t = T - 1; t >= 0; t--) {
                    uint64_t o = (uint64_t(b) * uint64_t(T) + uint64_t(t)) * uint64_t(K) + uint64_t(j);
                    uint32_t u = gl[o];
                    if (t < T - 1) st[t + 1] = int64_t(((u << uint32_t(kS)) | (nxt & uint32_t(R - 1))) & c.maskL);
                    nxt = u;
                    j = int32_t(gp[o]);
                }
                st[0] = int64_t(((ge << uint32_t(kS)) | (nxt & uint32_t(R - 1))) & c.maskL);
                status[b] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}
