// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon Metal (M5 / Metal 3.2+) exact split-trellis beam Viterbi encoder + bit-exact u8 decoder
// for FITQ 1.0 split-trellis codes (t3p5, t4, t5, t6). Bit-exact with pmsplit.cu encode_pass_ref + decode.
#include <metal_stdlib>
using namespace metal;

constant float QINF = as_type<float>(0x7F800000u);
constant uint NT = 256u;
constant uint NW = 8u;
constant uint NBIN = 256u;

struct SplitParams {
    uint K0[4];
    uint K1[4];
    uint maskL;
    uint maskG;
    uint maskB;
    int B, n, K, BUF;
    int L, kS_c, LG, LB, R, f_bits, is_q2, sc, delta, par0;
    float centre, unit;
    int has_cend;
    int wrap_max;
    float early_tol;
    float ring_tmul;
    int ring_jchunk;
};

inline uint fkey(float x) {
    return as_type<uint>(x);
}

inline uint coarse_word(uint A, uint B, int is_q2) {
    uint c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (!is_q2) c += (B & 0x0F0F0F0Fu);
    return c;
}

inline float lane_err_q(float xv, int q, float centre, float unit) {
    const float d = xv - (float(q) - centre) * unit;
    return d * d;
}

inline float step_err_exact(uint c, threadgroup const float* tab_err) {
    const float e0 = tab_err[c & 0xFFu];
    const float e1 = tab_err[64u + ((c >> 8) & 0xFFu)];
    const float e2 = tab_err[128u + ((c >> 16) & 0xFFu)];
    const float e3 = tab_err[192u + (c >> 24)];
    return ((e0 + e1) + e2) + e3;
}

// Bit-exact u8 decoder (matches pmsplit_decode_kern in pmsplit.cu)
kernel void pmsplit_decode(
    device const long* st [[buffer(0)]],
    device uchar* out [[buffer(1)]],
    constant SplitParams& p [[buffer(2)]],
    constant ulong& N_total [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong idx = ulong(gid);
    if (idx >= N_total) return;
    const int t = int(idx % ulong(p.n));
    const int ph = (t + p.par0) & 3;
    const uint K0 = p.K0[ph];
    const uint K1 = p.K1[ph];
    const ulong sv = ulong(st[idx]);
    const uint x = uint(sv & 0xFFFFFFFFul);
    const uint fp = uint((sv >> 32) & 0xFFFFul);
    const uint c = coarse_word(x * K0, p.is_q2 ? 0u : (x * K1), p.is_q2);
    const uint f = (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
    const uint r = uint(p.sc) * c + uint(p.delta) * f;
    out[4ul * idx + 0ul] = uchar(r & 0xFFu);
    out[4ul * idx + 1ul] = uchar((r >> 8) & 0xFFu);
    out[4ul * idx + 2ul] = uchar((r >> 16) & 0xFFu);
    out[4ul * idx + 3ul] = uchar((r >> 24) & 0xFFu);
}

// Device per-sequence scratch layout (all 8-byte aligned):
//   buf[BUF]      : ulong
//   bG[K]         : uint
//   bM[K]         : float
//   sbk[K]        : uint
//   sst[K+1]      : uint
//   mem[K]        : uint
//   slotA[K]      : uint
//   slotB[K]      : uint
//   us_tmp[256]   : uint
//   syms_tmp[256] : uchar
//   bt_tbl[n*K]   : uint  (separate buffer)
[[max_total_threads_per_threadgroup(256)]]
kernel void pmsplit_encode_ref(
    device const float* X [[buffer(0)]],
    device const int* cstart [[buffer(1)]],
    device const int* cend [[buffer(2)]],
    device uint* bt_all [[buffer(3)]],
    device ulong* scratch_all [[buffer(4)]],
    device long* states_out [[buffer(5)]],
    device int* status_out [[buffer(6)]],
    constant SplitParams& p [[buffer(7)]],
    constant ulong& scratch_u64_stride [[buffer(8)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int b = int(b_u);
    if (b >= p.B) return;
    const int tid = int(tid_u);
    const int K = p.K, n = p.n, R = p.R, BUF = p.BUF, kS_c = p.kS_c;
    const int cmax = p.is_q2 ? 30 : 45;
    const int nf = 1 << p.f_bits;
    const uint SYM_MASK = uint(R - 1);

    // Compact threadgroup memory: ~6.5 KB total (max occupancy on M5!)
    threadgroup float tab_err[256];
    threadgroup float t_err_all[1024];
    threadgroup atomic_uint hist[256];
    threadgroup atomic_uint sci[32];
    threadgroup float scf[16];
    threadgroup ulong wbuf[8];

    // Per-sequence device scratch pointers (L1/L2 cached on M5 Ultra!)
    device ulong* base_s = scratch_all + ulong(b) * scratch_u64_stride;
    device ulong* buf = base_s;
    device uint* u32s = (device uint*)(base_s + BUF);
    device uint* bG    = u32s;
    device float* bM   = (device float*)(bG + K);
    device uint* sbk   = (device uint*)(bM + K);
    device uint* sst   = sbk + K;
    device uint* mem   = sst + (K + 1);
    device uint* slotA = mem + K;
    device uint* slotB = slotA + K;
    device uint* bkeys = slotB + K;      // size K (used for bucket sort)
    device uint* us_tmp = bkeys + K;     // size 256
    device uint* syms_tmp = us_tmp + 256;// size 256
    device uint* bt_tbl = bt_all + (ulong(b) * ulong(n) * ulong(K));
    device const float* xs = X + ulong(b) * ulong(n) * 4ul;

    const int st = cstart[b];
    const int en = p.has_cend ? cend[b] : -1;
    const bool fused_close = (en >= 0 && n >= 4 && p.LG == 3 * kS_c);
    const int T_main = fused_close ? (n - 4) : n;

    if (tid == 0) {
        status_out[b] = 0;
        bG[0] = uint(st) & p.maskG;
        bM[0] = 0.0f;
        atomic_store_explicit(&sci[0], 1u, memory_order_relaxed);
        scf[6] = 1.0f; // initial spread guess
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int t = 0; t < T_main; t++) {
        const int Kcur = int(atomic_load_explicit(&sci[0], memory_order_relaxed));
        if (Kcur == 0) {
            if (tid == 0) status_out[b] = -1 - t;
            return;
        }
        const int ph = (t + p.par0) & 3;
        const uint K0p = p.K0[ph];
        const uint K1p = p.is_q2 ? 0u : p.K1[ph];

        // 1. Build tab_err[4 x 64]
        {
            const int v = tid >> 6;
            const int cv = tid & 63;
            float best_e = QINF;
            if (cv <= cmax) {
                const float xv = xs[4 * t + v];
                const int base_q = p.sc * cv;
                for (int f = 0; f < nf; f++) {
                    const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                    if (e < best_e) best_e = e;
                }
            }
            tab_err[tid] = best_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Group kept beam by bucket bk = bG[j] & maskB (bitonic sort bkeys = (bk << 12) | j)
        int P2k = 1;
        while (P2k < Kcur) P2k <<= 1;
        for (int j = tid; j < P2k; j += int(NT)) {
            bkeys[j] = (j < Kcur) ? (((bG[j] & p.maskB) << 12) | uint(j)) : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (int k2 = 2; k2 <= P2k; k2 <<= 1) {
            for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                for (int i = tid; i < P2k; i += int(NT)) {
                    const int ix = i ^ j2;
                    if (ix > i) {
                        const uint A = bkeys[i], Bv = bkeys[ix];
                        const bool up = (i & k2) == 0;
                        if ((A > Bv) == up) { bkeys[i] = Bv; bkeys[ix] = A; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
        }
        if (tid == 0) {
            int nn = 0;
            for (int i = 0; i < Kcur; i++) {
                const uint kv = bkeys[i];
                const uint bk = kv >> 12;
                const uint jv = kv & 0xFFFu;
                mem[i] = jv;
                const uint hi = (bG[jv] << kS_c) & p.maskL;
                slotA[i] = hi * K0p;
                if (!p.is_q2) slotB[i] = hi * K1p;
                if (i == 0 || bk != sbk[nn - 1]) {
                    sbk[nn] = bk;
                    sst[nn] = uint(i);
                    nn++;
                }
            }
            sst[nn] = uint(Kcur);
            atomic_store_explicit(&sci[1], uint(nn), memory_order_relaxed);
            scf[0] = bM[0]; // bM is ascending!
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const int nslots = int(atomic_load_explicit(&sci[1], memory_order_relaxed));
        const float Mmin = scf[0];
        const int nitems = nslots * R;

        // End reachability constraint (non-fused path)
        const bool end_exact = (!fused_close && en >= 0 && t == n - 1);
        const int cdd = n - 1 - t;
        const int cbits = (!fused_close && en >= 0 && cdd >= 1) ? (p.LG - cdd * kS_c) : 0;
        const uint cmask = cbits > 0 ? (cbits >= 32 ? 0xFFFFFFFFu : ((1u << cbits) - 1u)) : 0u;
        const uint cval = cbits > 0 ? ((uint(en) >> (cdd * kS_c)) & cmask) : 0u;

        // 3. Adaptive histogram threshold selection (up to 24 passes, exact radix tie-select if needed)
        if (tid == 0) scf[7] = (nitems <= BUF) ? QINF : max(scf[6] * 2.0f, 1e-4f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int pass = 0; pass < 24; pass++) {
            if (tid == 0) {
                atomic_store_explicit(&sci[2], 0u, memory_order_relaxed); // cnt
                atomic_store_explicit(&sci[3], 0u, memory_order_relaxed); // nval
            }
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float T = scf[7];

            for (int it = tid; it < nitems; it += int(NT)) {
                const int sl = it >> kS_c;
                const uint sym = uint(it) & SYM_MASK;
                const uint bk = sbk[sl];
                const uint u = (bk << kS_c) | sym;
                bool ok = true;
                if (end_exact && u != (uint(en) & p.maskG)) ok = false;
                if (cbits > 0 && (u & cmask) != cval) ok = false;
                float best = QINF;
                if (ok) {
                    const uint sK0 = sym * K0p;
                    const uint sK1 = p.is_q2 ? 0u : (sym * K1p);
                    const int m0 = int(sst[sl]), m1 = int(sst[sl + 1]);
                    for (int m = m0; m < m1; m++) {
                        const uint c = coarse_word(slotA[m] + sK0, p.is_q2 ? 0u : (slotB[m] + sK1), p.is_q2);
                        const float cst = bM[mem[m]] + step_err_exact(c, tab_err);
                        if (cst < best) best = cst;
                    }
                }
                const bool have = ok && (best < QINF);
                if (have) {
                    atomic_fetch_add_explicit(&sci[3], 1u, memory_order_relaxed);
                    if (T == QINF || (best - Mmin) < T) {
                        const uint idx = atomic_fetch_add_explicit(&sci[2], 1u, memory_order_relaxed);
                        if (T != QINF) {
                            int bin = int((best - Mmin) / T * float(NBIN));
                            bin = clamp(bin, 0, int(NBIN) - 1);
                            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                        }
                        if (int(idx) < BUF) {
                            buf[idx] = (ulong(fkey(best)) << 32) | ulong(u);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            const int cnt = int(atomic_load_explicit(&sci[2], memory_order_relaxed));
            const int nval = int(atomic_load_explicit(&sci[3], memory_order_relaxed));
            const int need = min(K, nval);
            if (cnt >= need && cnt <= BUF) break;
            if (tid == 0) {
                if (cnt < need) {
                    scf[7] = (pass >= 16) ? QINF : (T * 4.0f);
                } else {
                    const int want = min(BUF, K + K / 2);
                    int acc = 0, eb = int(NBIN) - 1;
                    for (int i = 0; i < int(NBIN); i++) {
                        acc += int(atomic_load_explicit(&hist[i], memory_order_relaxed));
                        if (acc >= want) { eb = i; break; }
                    }
                    scf[7] = T * float(eb + 1) / float(NBIN);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Exact radix tie-select fallback if cnt > BUF after 24 passes!
        if (int(atomic_load_explicit(&sci[2], memory_order_relaxed)) > BUF) {
            const int nval = int(atomic_load_explicit(&sci[3], memory_order_relaxed));
            const int need = min(K, nval);
            ulong pre = 0ul;
            int rank = need;
            for (int sh = 56; sh >= 0; sh -= 8) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const ulong hm = (sh == 56) ? 0ul : (~0ul << (sh + 8));
                for (int it = tid; it < nitems; it += int(NT)) {
                    const int sl = it >> kS_c;
                    const uint sym = uint(it) & SYM_MASK;
                    const uint bk = sbk[sl];
                    const uint u = (bk << kS_c) | sym;
                    bool ok = true;
                    if (end_exact && u != (uint(en) & p.maskG)) ok = false;
                    if (cbits > 0 && (u & cmask) != cval) ok = false;
                    float best = QINF;
                    if (ok) {
                        const uint sK0 = sym * K0p;
                        const uint sK1 = p.is_q2 ? 0u : (sym * K1p);
                        const int m0 = int(sst[sl]), m1 = int(sst[sl + 1]);
                        for (int m = m0; m < m1; m++) {
                            const uint c = coarse_word(slotA[m] + sK0, p.is_q2 ? 0u : (slotB[m] + sK1), p.is_q2);
                            const float cst = bM[mem[m]] + step_err_exact(c, tab_err);
                            if (cst < best) best = cst;
                        }
                    }
                    if (ok && best < QINF) {
                        const ulong kv = (ulong(fkey(best)) << 32) | ulong(u);
                        if ((kv & hm) == pre) atomic_fetch_add_explicit(&hist[int((kv >> sh) & 255ul)], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int acc = 0, d = int(NBIN) - 1;
                for (int i = 0; i < int(NBIN); i++) {
                    const int hc = int(atomic_load_explicit(&hist[i], memory_order_relaxed));
                    if (acc + hc >= rank) { d = i; break; }
                    acc += hc;
                }
                rank -= acc;
                pre |= ulong(d) << sh;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) atomic_store_explicit(&sci[2], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int it = tid; it < nitems; it += int(NT)) {
                const int sl = it >> kS_c;
                const uint sym = uint(it) & SYM_MASK;
                const uint bk = sbk[sl];
                const uint u = (bk << kS_c) | sym;
                bool ok = true;
                if (end_exact && u != (uint(en) & p.maskG)) ok = false;
                if (cbits > 0 && (u & cmask) != cval) ok = false;
                float best = QINF;
                if (ok) {
                    const uint sK0 = sym * K0p;
                    const uint sK1 = p.is_q2 ? 0u : (sym * K1p);
                    const int m0 = int(sst[sl]), m1 = int(sst[sl + 1]);
                    for (int m = m0; m < m1; m++) {
                        const uint c = coarse_word(slotA[m] + sK0, p.is_q2 ? 0u : (slotB[m] + sK1), p.is_q2);
                        const float cst = bM[mem[m]] + step_err_exact(c, tab_err);
                        if (cst < best) best = cst;
                    }
                }
                if (ok && best < QINF) {
                    const ulong kv = (ulong(fkey(best)) << 32) | ulong(u);
                    if (kv <= pre) {
                        const uint idx = atomic_fetch_add_explicit(&sci[2], 1u, memory_order_relaxed);
                        if (int(idx) < BUF) buf[idx] = kv;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        const int cnt = min(BUF, int(atomic_load_explicit(&sci[2], memory_order_relaxed)));
        if (cnt == 0) {
            if (tid == 0) status_out[b] = -1 - t;
            return;
        }

        // 4. Bitonic sort buf[0..cnt)
        int P2 = 1;
        while (P2 < cnt) P2 <<= 1;
        for (int i = cnt + tid; i < P2; i += int(NT)) buf[i] = ~0ul;
        threadgroup_barrier(mem_flags::mem_device);
        for (int k2 = 2; k2 <= P2; k2 <<= 1) {
            for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                for (int i = tid; i < P2; i += int(NT)) {
                    const int ix = i ^ j2;
                    if (ix > i) {
                        const ulong A = buf[i], Bv = buf[ix];
                        const bool up = (i & k2) == 0;
                        if ((A > Bv) == up) { buf[i] = Bv; buf[ix] = A; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
        }

        // 5. Recover parent beam index + write bt_tbl + advance bG/bM
        const int Knext = min(cnt, K);
        const ulong step_off = ulong(t) * ulong(K);
        for (int k = tid; k < Knext; k += int(NT)) {
            const ulong kv = buf[k];
            const uint u = uint(kv & 0xFFFFFFFFul);
            const uint bk = u >> kS_c;
            const uint sym_v = u & SYM_MASK;
            int lo = 0, hi = nslots - 1;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sbk[mid] < bk) lo = mid + 1; else hi = mid;
            }
            const int m0 = int(sst[lo]), m1 = int(sst[lo + 1]);
            int best_j = int(mem[m0]);
            if (m1 > m0 + 1) {
                const uint sK0 = sym_v * K0p;
                const uint sK1 = p.is_q2 ? 0u : (sym_v * K1p);
                float mn = QINF;
                for (int m = m0; m < m1; m++) {
                    const uint c = coarse_word(slotA[m] + sK0, p.is_q2 ? 0u : (slotB[m] + sK1), p.is_q2);
                    const float cst = bM[mem[m]] + step_err_exact(c, tab_err);
                    if (cst < mn) { mn = cst; best_j = int(mem[m]); }
                }
            }
            bt_tbl[step_off + ulong(k)] = (uint(best_j) << 8) | sym_v;
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (int k = tid; k < Knext; k += int(NT)) {
            const ulong kv = buf[k];
            bG[k] = uint(kv & 0xFFFFFFFFul);
            bM[k] = as_type<float>(uint(kv >> 32));
        }
        if (tid == 0) {
            atomic_store_explicit(&sci[0], uint(Knext), memory_order_relaxed);
            const float m0_n = as_type<float>(uint(buf[0] >> 32));
            const float mk_n = as_type<float>(uint(buf[Knext - 1] >> 32));
            scf[6] = max(mk_n - m0_n, 1e-4f);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // 6. Finalize closure + backtrack + reconstruct full int64 states (coarse x_t | fine f0..f3 << 32)
    if (fused_close) {
        const int t0 = n - 4;
        const int Kcur = int(atomic_load_explicit(&sci[0], memory_order_relaxed));
        const uint g_end = uint(en) & p.maskG;
        const uint sym_fix0 = (g_end >> (2 * kS_c)) & SYM_MASK;
        const uint sym_fix1 = (g_end >> kS_c) & SYM_MASK;
        const uint sym_fix2 = g_end & SYM_MASK;
        const uint K0_0 = p.K0[(t0 + 0 + p.par0) & 3], K1_0 = p.is_q2 ? 0u : p.K1[(t0 + 0 + p.par0) & 3];
        const uint K0_1 = p.K0[(t0 + 1 + p.par0) & 3], K1_1 = p.is_q2 ? 0u : p.K1[(t0 + 1 + p.par0) & 3];
        const uint K0_2 = p.K0[(t0 + 2 + p.par0) & 3], K1_2 = p.is_q2 ? 0u : p.K1[(t0 + 2 + p.par0) & 3];
        const uint K0_3 = p.K0[(t0 + 3 + p.par0) & 3], K1_3 = p.is_q2 ? 0u : p.K1[(t0 + 3 + p.par0) & 3];

        for (int pass_r = 0; pass_r < 4; pass_r++) {
            const int idx = pass_r * int(NT) + tid;
            const int r = idx >> 8;
            const int v = (idx >> 6) & 3;
            const int cv = idx & 63;
            float best_e = QINF;
            if (cv <= cmax) {
                const float xv = xs[4 * (t0 + r) + v];
                const int base_q = p.sc * cv;
                for (int f = 0; f < nf; f++) {
                    const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                    if (e < best_e) best_e = e;
                }
            }
            t_err_all[idx] = best_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float best_cost = QINF;
        uint best_pair = 0xFFFFFFFFu;
        const int total_pairs = Kcur * R;
        for (int idx = tid; idx < total_pairs; idx += int(NT)) {
            const int j = idx >> kS_c;
            const uint sym_v = uint(idx) & SYM_MASK;
            const uint s0 = ((bG[j] << kS_c) | sym_v) & p.maskL;
            const uint s1 = ((s0 << kS_c) | sym_fix0) & p.maskL;
            const uint s2 = ((s1 << kS_c) | sym_fix1) & p.maskL;
            const uint s3 = ((s2 << kS_c) | sym_fix2) & p.maskL;
            float tot = bM[j] + step_err_exact(coarse_word(s0 * K0_0, p.is_q2 ? 0u : (s0 * K1_0), p.is_q2), t_err_all);
            tot += step_err_exact(coarse_word(s1 * K0_1, p.is_q2 ? 0u : (s1 * K1_1), p.is_q2), t_err_all + 256);
            tot += step_err_exact(coarse_word(s2 * K0_2, p.is_q2 ? 0u : (s2 * K1_2), p.is_q2), t_err_all + 512);
            tot += step_err_exact(coarse_word(s3 * K0_3, p.is_q2 ? 0u : (s3 * K1_3), p.is_q2), t_err_all + 768);
            const uint pair = (uint(j) << 8) | sym_v;
            if (tot < best_cost || (tot == best_cost && pair < best_pair)) {
                best_cost = tot;
                best_pair = pair;
            }
        }
        ulong win = (ulong(fkey(best_cost)) << 32) | ulong(best_pair);
        // Reduce across simdgroup (split into lo/hi 32-bit for portable simd_shuffle_xor)
        for (ushort off = 16; off > 0; off >>= 1) {
            const uint lo = simd_shuffle_xor(uint(win & 0xFFFFFFFFul), off);
            const uint hi = simd_shuffle_xor(uint(win >> 32), off);
            const ulong o = (ulong(hi) << 32) | ulong(lo);
            if (o < win) win = o;
        }
        if (lane == 0u) wbuf[sg] = win;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            ulong best_w = ~0ul;
            for (uint w = 0u; w < NW; w++) if (wbuf[w] < best_w) best_w = wbuf[w];
            if (uint(best_w >> 32) >= 0x7F800000u) {
                status_out[b] = -2;
            } else {
                const uint pair = uint(best_w & 0xFFFFFFFFul);
                int j = int(pair >> 8);
                syms_tmp[t0]     = pair & 0xFFu;
                syms_tmp[t0 + 1] = sym_fix0;
                syms_tmp[t0 + 2] = sym_fix1;
                syms_tmp[t0 + 3] = sym_fix2;
                for (int t = t0 - 1; t >= 0; t--) {
                    const uint entry = bt_tbl[ulong(t) * ulong(K) + ulong(j)];
                    syms_tmp[t] = entry & 0xFFu;
                    j = int(entry >> 8);
                }
                uint cur = uint(st) & p.maskG;
                for (int t = 0; t < n; t++) {
                    cur = ((cur << kS_c) | (syms_tmp[t] & SYM_MASK)) & p.maskL;
                    us_tmp[t] = cur;
                }
            }
        }
    } else {
        if (tid == 0) {
            const int Kcur = int(atomic_load_explicit(&sci[0], memory_order_relaxed));
            if (Kcur == 0) {
                status_out[b] = -1 - (n - 1);
            } else {
                int j = 0; // bM is ascending so index 0 is minimum cost!
                for (int t = n - 1; t >= 0; t--) {
                    const uint entry = bt_tbl[ulong(t) * ulong(K) + ulong(j)];
                    syms_tmp[t] = entry & 0xFFu;
                    j = int(entry >> 8);
                }
                uint cur = uint(st) & p.maskG;
                for (int t = 0; t < n; t++) {
                    cur = ((cur << kS_c) | (syms_tmp[t] & SYM_MASK)) & p.maskL;
                    us_tmp[t] = cur;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (status_out[b] != 0) return;

    // 7. Reconstruct exact optimal fine nibbles f0..f3 for each step t = 0..n-1 in parallel!
    device long* dst = states_out + ulong(b) * ulong(n);
    for (int t = tid; t < n; t += int(NT)) {
        const uint x = us_tmp[t];
        const int ph = (t + p.par0) & 3;
        const uint c = coarse_word(x * p.K0[ph], p.is_q2 ? 0u : (x * p.K1[ph]), p.is_q2);
        uint fp = 0u;
        for (int v = 0; v < 4; v++) {
            const int cv = int((c >> (8 * v)) & 0xFFu);
            const float xv = xs[4 * t + v];
            const int base_q = p.sc * cv;
            float best_e = QINF;
            int best_f = 0;
            for (int f = 0; f < nf; f++) {
                const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                if (e < best_e) { best_e = e; best_f = f; }
            }
            fp |= uint(best_f) << (4 * v);
        }
        dst[t] = long(ulong(x) | (ulong(fp) << 32));
    }
}
