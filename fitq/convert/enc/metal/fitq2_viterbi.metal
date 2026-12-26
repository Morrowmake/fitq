// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Native Apple Silicon Metal (PyTorch MPS) unified tail-biting Viterbi encoder & decoder
// for all 15 FITQ 2.0-dev codes (fq0p5..fq6, including fq5p5):
//   - V=16 (16 steps/tile): MODE_V16_LIN (0.50), MODE_V16_TERN (0.75)
//   - V=8  (32 steps/tile): MODE_U4_V8 (1.00), MODE_Q2 (1.25, 1.50)
//   - V=4  (64 steps/tile): MODE_Q2 (1.75, 3.00, 3.50), MODE_Q3 (2.00, 2.50, 4.00, 4.50, 5.00, 5.50),
//                           MODE_Q4 (6.00)
//   - Cyclic multi-start tail-biting (starts in {1, 2, 4}), short rings (nsteps in 4..64, multiple of 4),
//     in-kernel NaN/Inf refusal (status = -999999), deterministic tie-breaking matching fitq2_viterbi.cu.
//   - Compact threadgroup footprint: 20,544 B (<= 32 KiB Apple Silicon threadgroup limit).

#include <metal_stdlib>
using namespace metal;

constant uint FITQ2_NT = 256u;
constant int FITQ2_MAX_K = 2048;
constant int FITQ2_MAX_CAND = 4096;
constant int FITQ2_MAX_NSTEPS = 64;
constant float FITQ2_INF = as_type<float>(0x7F800000u);

// Frozen FITQ shared hash constants (K_FITQ10).
constant uint D_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint D_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

enum Fitq2CoarseMode : int {
    MODE_Q2       = 1,   // V=4 or V=8, 0..30, centre=15.0
    MODE_Q3       = 2,   // V=4, 0..45, centre=22.5
    MODE_Q4       = 3,   // V=4, 0..60, centre=30.0
    MODE_U4_V8    = 16,  // V=8, 0..15, centre=7.5
    MODE_V16_TERN = 17,  // V=16, 0..2, centre=1.0
    MODE_V16_LIN  = 19,  // V=16, 0..3, centre=1.5
};

struct Fitq2Cfg {
    int mode;
    int V;         // 4, 8, or 16
    int L;         // state window bits (<= 32)
    int kS_c;      // coarse bits per step (1..12)
    int f_bits;    // fine planar bits per weight (0..4)
    int sc;        // coarse multiplier
    int delta;     // fine multiplier
    int max_c;     // max coarse byte value (<= 255)
    float centre;
    float unit;
};

struct Fitq2PassParams {
    int B;
    int nsteps;
    int K;
    int roll_steps;
    int scratch_stride;
    int has_start;
    int has_end;
    int has_states_out;
    int has_fine_out;
    int has_overlap_out;
    int has_mse_out;
    int unroll_output;
    int check_prev_status;
    Fitq2Cfg cfg;
};

struct Fitq2MergeParams {
    int B;
    int nsteps;
    int first_start;
    int has_fine;
};

struct Fitq2DecodeParams {
    ulong total;
    ulong nsteps;
    int par0;
    Fitq2Cfg cfg;
    int _pad;
};

inline uint coarse_eval_q(uint x, int ph, int mode, int q) {
    if (mode == MODE_Q2) {
        const uint k = (q == 0) ? D_K0[ph] : D_K1[ph];
        const uint A = x * k;
        return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q3) {
        const uint A = x * D_K0[ph];
        const uint B = x * D_K1[ph];
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q4) {
        const uint A = x * D_K0[ph];
        const uint B = x * D_K1[ph];
        const uint qA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        const uint qB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        return qA + qB;
    } else if (mode == MODE_U4_V8) {
        const uint A = x * D_K0[ph];
        return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_V16_TERN) {
        const uint A = x * D_K0[ph];
        const uint S = A - ((A >> 1) & 0x55555555u);
        return (S >> uint(2 * q)) & 0x03030303u;
    } else { // MODE_V16_LIN
        const uint A = x * D_K0[ph];
        return (A >> uint(2 * q)) & 0x03030303u;
    }
}

// Finish strides below 32 in registers on 32-wide SIMD groups. At larger
// strides (or other widths) each pair has a single owner in device memory.
inline ulong compare_lane(ulong value, int i, int k, int j) {
    const ulong other = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(value), ushort(j)));
    const bool take_min = ((i & k) == 0) == ((i & j) == 0);
    return take_min ? min(value, other) : max(value, other);
}

inline void bitonic_sort_u64(device ulong* keys, int m, int tid, int width) {
    int P2 = 1;
    while (P2 < m) P2 <<= 1;
    const int lanes = (width == 32 && P2 >= 32) ? 32 : 1;
    for (int i = tid; i < P2; i += int(FITQ2_NT)) {
        ulong key = i < m ? keys[i] : ~0ul;
        if (lanes == 32) {
            for (int k = 2; k <= 32; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    key = compare_lane(key, i, k, j);
                }
            }
        }
        keys[i] = key;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int k = lanes * 2; k <= P2; k <<= 1) {
        for (int j = k >> 1; j >= lanes; j >>= 1) {
            for (int pair = tid; pair < P2 / 2; pair += int(FITQ2_NT)) {
                // Insert a zero bit at stride j to enumerate the lower partners.
                const int i = pair + (pair & -j);
                const ulong a = keys[i];
                const ulong b = keys[i + j];
                keys[i] = (i & k) ? max(a, b) : min(a, b);
                keys[i + j] = (i & k) ? min(a, b) : max(a, b);
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        if (lanes == 32) {
            for (int i = tid; i < P2; i += int(FITQ2_NT)) {
                ulong key = keys[i];
                for (int j = 16; j > 0; j >>= 1) key = compare_lane(key, i, k, j);
                keys[i] = key;
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
}

// All data needed to reconstruct any transition from its linear index.
// Preserve the original FP32 addition order, including the parent cost last.
struct Transitions {
    Fitq2Cfg cfg;
    int ph, ns_bits, c_bits, tab_stride;
    uint forced_low, maskL;
    threadgroup const uint* bG;
    threadgroup const float* bM;
    threadgroup const float* tab_err;

    uint tag(int i) const thread {
        const uint slot = uint(i) >> uint(ns_bits);
        const uint si = uint(i) & ((1u << uint(ns_bits)) - 1u);
        return (slot << 12) | (si << uint(c_bits)) | forced_low;
    }

    uint state(uint tag) const thread {
        return ((bG[tag >> 12] << uint(cfg.kS_c)) | (tag & 0xFFFu)) & maskL;
    }

    uint cost(int i) const thread {
        const uint s = state(tag(i));
        const uint cw0 = coarse_eval_q(s, ph, cfg.mode, 0);
        float step_e = tab_err[0 * tab_stride + int(cw0 & 0xFFu)];
        step_e = step_e + tab_err[1 * tab_stride + int((cw0 >> 8) & 0xFFu)];
        step_e = step_e + tab_err[2 * tab_stride + int((cw0 >> 16) & 0xFFu)];
        step_e = step_e + tab_err[3 * tab_stride + int((cw0 >> 24) & 0xFFu)];
        if (cfg.V >= 8) {
            const uint cw1 = coarse_eval_q(s, ph, cfg.mode, 1);
            step_e = step_e + tab_err[4 * tab_stride + int(cw1 & 0xFFu)];
            step_e = step_e + tab_err[5 * tab_stride + int((cw1 >> 8) & 0xFFu)];
            step_e = step_e + tab_err[6 * tab_stride + int((cw1 >> 16) & 0xFFu)];
            step_e = step_e + tab_err[7 * tab_stride + int((cw1 >> 24) & 0xFFu)];
        }
        if (cfg.V == 16) {
            const uint cw2 = coarse_eval_q(s, ph, cfg.mode, 2);
            const uint cw3 = coarse_eval_q(s, ph, cfg.mode, 3);
            step_e = step_e + tab_err[8  * tab_stride + int(cw2 & 0xFFu)];
            step_e = step_e + tab_err[9  * tab_stride + int((cw2 >> 8) & 0xFFu)];
            step_e = step_e + tab_err[10 * tab_stride + int((cw2 >> 16) & 0xFFu)];
            step_e = step_e + tab_err[11 * tab_stride + int((cw2 >> 24) & 0xFFu)];
            step_e = step_e + tab_err[12 * tab_stride + int(cw3 & 0xFFu)];
            step_e = step_e + tab_err[13 * tab_stride + int((cw3 >> 8) & 0xFFu)];
            step_e = step_e + tab_err[14 * tab_stride + int((cw3 >> 16) & 0xFFu)];
            step_e = step_e + tab_err[15 * tab_stride + int((cw3 >> 24) & 0xFFu)];
        }
        return as_type<uint>(bM[i >> ns_bits] + step_e);
    }
};

// Collect a complete cost prefix and prove that it contains the winning
// beam. All threads agree on success or fall back to exact radix selection.
inline bool try_cost_prefix(
    thread const Transitions& step, int N_trans, int K, uint maskG, int tid, int width,
    device ulong* keys, device uint* cand_u, device uint* cand_tag,
    threadgroup atomic_uint* hist, threadgroup uint* bounds, threadgroup uint* offsets,
    threadgroup atomic_uint& lane_count, threadgroup atomic_uint& candidate_count
) {
    // Estimate a cutoff from sampled minima. Only the amount of
    // work depends on the estimate. Every cutoff is checked below.
    const int samples = N_trans / FITQ2_MAX_CAND;
    uint lowest = ~0u;
    for (int r = 0; r < samples; ++r) {
        const uint z = (uint(tid) * 0x9e3779b9u) + (uint(r) * 0x6a09e667u);
        const int i = int((ulong(z) * ulong(N_trans)) >> 32);
        const uint u = step.cost(i);
        lowest = min(lowest, u);
    }
    keys[tid] = ulong(lowest);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    bitonic_sort_u64(keys, int(FITQ2_NT), tid, width);
    // For kS_c >= 8, transitions i, i+256, ... have the same low
    // state byte. It determines the first byte of every coarse word.
    // The remaining squared errors are nonnegative and parent costs
    // are sorted, so this is a monotone lower bound along that lane.
    float e0 = 0.0f;
    if (step.cfg.kS_c >= 8) {
        const uint low = (uint(tid) << uint(step.c_bits)) | step.forced_low;
        for (int v = 0; v < step.cfg.V; v += 4) {
            const uint q = coarse_eval_q(low, step.ph, step.cfg.mode, v >> 2) & 255u;
            e0 += step.tab_err[v * step.tab_stride + q];
        }
    }

    // With N/4096 independent samples per lane, quantile p of the minima
    // would target about -4096 log(1-p) candidates. Aim for roughly 1600
    // for K=1024 and 3300 for K=2048, with headroom for duplicate groups.
    int rank = K > 1024 ? 142 : min(84, 12 + K / 7);
    for (int attempt = 0; attempt < 2; ++attempt) {
        const uint cut = uint(keys[rank]);
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        if (tid == 0) {
            atomic_store_explicit(&candidate_count, 0u, memory_order_relaxed);
            atomic_store_explicit(&lane_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (as_type<uint>(step.bM[0] + e0) <= cut) {
            const uint pos = atomic_fetch_add_explicit(&lane_count, 1u, memory_order_relaxed);
            bounds[pos] = as_type<uint>(e0);
            offsets[pos] = uint(tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Redistribute the surviving lanes across the threadgroup.
        const int live = int(atomic_load_explicit(&lane_count, memory_order_relaxed));
        if (live == 0) return false;
        const int col = tid % live;
        const int workers = int(FITQ2_NT) / live;
        const float err0 = as_type<float>(bounds[col]);
        const int worker = tid / live;
        const int first = worker < workers ? int(offsets[col]) + worker * int(FITQ2_NT) : N_trans;
        for (int i = first; i < N_trans; i += workers * int(FITQ2_NT)) {
            if (as_type<uint>(step.bM[i >> step.ns_bits] + err0) > cut) break;
            const uint u = step.cost(i);
            if (u <= cut) {
                const uint pos = atomic_fetch_add_explicit(&candidate_count, 1u, memory_order_relaxed);
                if (pos >= uint(FITQ2_MAX_CAND)) break;
                const uint tag = step.tag(i);
                const uint g = step.state(tag) & maskG;
                // Reuse the 8192 histogram bits. Collisions can only
                // underestimate how many distinct groups survived.
                const uint bin = (g * 0x9e3779b9u) >> 19;
                atomic_fetch_or_explicit(&hist[bin >> 5], 1u << (bin & 31u), memory_order_relaxed);
                cand_u[pos] = u;
                cand_tag[pos] = tag;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        // Lane offsets are dead after the barrier. Reuse them for the reduction.
        offsets[tid] = popcount(atomic_load_explicit(&hist[tid], memory_order_relaxed));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(FITQ2_NT) >> 1; j > 0; j >>= 1) {
            if (tid < j) offsets[tid] += offsets[tid + j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // If the complete prefix (including all ties) fits and has
        // K groups, every omitted cost is strictly worse than the
        // Kth winner. Keep the usual dedup and tie-breaks below.
        const uint count = atomic_load_explicit(&candidate_count, memory_order_relaxed);
        const bool certified = count <= uint(FITQ2_MAX_CAND) && offsets[0] >= uint(K);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (certified || count > uint(FITQ2_MAX_CAND)) return certified;
        rank = 150;  // Try a wider prefix before the exact radix fallback.
    }
    return false;
}

// Per-tile device candidate scratch layout (65,536 B / tile):
//   keys[4096]     : ulong (32,768 B)
//   cand_u[4096]   : uint  (16,384 B)
//   cand_tag[4096] : uint  (16,384 B)
[[max_total_threads_per_threadgroup(256)]]
kernel void fitq2_viterbi_pass_kernel(
    device const float* X          [[buffer(0)]],
    device const uint* start_g     [[buffer(1)]],
    device const uint* end_g       [[buffer(2)]],
    device uint* g_cost_all        [[buffer(3)]],
    device uint* g_tag_all         [[buffer(4)]],
    device uint* gl_all            [[buffer(5)]],
    device ushort* gp_all          [[buffer(6)]],
    device ulong* cand_scratch_all [[buffer(7)]],
    device uint* states_out        [[buffer(8)]],
    device uint* fine_out          [[buffer(9)]],
    device uint* overlap_out       [[buffer(10)]],
    device float* mse_out          [[buffer(11)]],
    device int* status_out         [[buffer(12)]],
    constant Fitq2PassParams& P    [[buffer(13)]],
    uint b_u                       [[threadgroup_position_in_grid]],
    uint width                     [[threads_per_simdgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint subgroup                  [[simdgroup_index_in_threadgroup]],
    uint tid_u                     [[thread_position_in_threadgroup]]
) {
    const int b = int(b_u);
    if (b >= P.B) return;
    const int tid = (width == 32) ? int(subgroup * width + lane) : int(tid_u);
    if (P.check_prev_status != 0 && status_out[b] != 0) {
        if (tid == 0 && P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
        return;
    }
    const Fitq2Cfg cfg = P.cfg;
    const int nsteps = P.nsteps;
    const int K = P.K;
    const int roll_steps = P.roll_steps;
    const int scratch_stride = P.scratch_stride;
    // Max coarse values are 60 (V4), 30 (V8), and 3 (V16).
    const int tab_stride = 256 / cfg.V;
    const int n_vals = nsteps * cfg.V;

    // Compact threadgroup memory: 20,544 B (<= 32,768 B Apple Silicon threadgroup limit).
    threadgroup uint bG[FITQ2_MAX_K];
    threadgroup float bM[FITQ2_MAX_K];
    threadgroup float tab_err[256];
    threadgroup atomic_uint hist[256];
    threadgroup uint s_red[FITQ2_NT];
    threadgroup uint s_red2[FITQ2_NT];
    threadgroup atomic_uint s_meta[16];

    // Per-tile device scratch pointers (cand_scratch_all stride = 8192 ulongs = 64 KiB).
    device ulong* cand_base = cand_scratch_all + ulong(b) * 8192ul;
    device ulong* keys      = cand_base;
    device uint*  cand_u    = reinterpret_cast<device uint*>(keys + FITQ2_MAX_CAND);
    device uint*  cand_tag  = cand_u + FITQ2_MAX_CAND;

    device uint*   g_cost = g_cost_all + ulong(b) * ulong(scratch_stride);
    device uint*   g_tag  = g_tag_all  + ulong(b) * ulong(scratch_stride);
    device uint*   gl     = gl_all     + ulong(b) * ulong(nsteps) * ulong(K);
    device ushort* gp     = gp_all     + ulong(b) * ulong(nsteps) * ulong(K);
    device const float* xb = X         + ulong(b) * ulong(n_vals);

    // Fast in-kernel NaN / Inf check over the sequence's targets.
    if (tid == 0) {
        atomic_store_explicit(&s_meta[10], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < n_vals; i += int(FITQ2_NT)) {
        if (!isfinite(xb[i])) {
            atomic_fetch_or_explicit(&s_meta[10], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&s_meta[10], memory_order_relaxed) != 0u) {
        if (tid == 0) {
            status_out[b] = -999999;
            if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
        }
        return;
    }

    const int LG = cfg.L - cfg.kS_c;
    const uint maskL = (cfg.L == 32) ? 0xFFFFFFFFu : ((1u << uint(cfg.L)) - 1u);
    const uint maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << uint(LG)) - 1u);
    const uint g0 = (P.has_start != 0) ? (start_g[b] & maskG) : 0u;
    const bool has_end = (P.has_end != 0);
    const uint ge = has_end ? (end_g[b] & maskG) : 0u;
    const int nF = 1 << cfg.f_bits;

    if (tid == 0) {
        bG[0] = g0;
        bM[0] = 0.0f;
        atomic_store_explicit(&s_meta[0], 1u, memory_order_relaxed);
        status_out[b] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;

        if (tid <= cfg.max_c && tid < tab_stride) {
            const int base_q = cfg.sc * tid;
            for (int v = 0; v < cfg.V; ++v) {
                const float xv = xb[cfg.V * tx + v];
                float best_e = FITQ2_INF;
                for (int f = 0; f < nF; ++f) {
                    const float qv = float(base_q + cfg.delta * f);
                    const float d = xv - (qv - cfg.centre) * cfg.unit;
                    const float e = d * d;
                    if (e < best_e) best_e = e;
                }
                tab_err[v * tab_stride + tid] = best_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int Kcur = int(atomic_load_explicit(&s_meta[0], memory_order_relaxed));
        int c_bits = 0;
        uint forced_low = 0u;
        if (has_end) {
            const int rem = (nsteps - 1) - t;
            const int rem_bits = rem * cfg.kS_c;
            if (rem_bits < LG) {
                c_bits = LG - rem_bits;
                if (c_bits > cfg.kS_c) c_bits = cfg.kS_c;
                forced_low = (ge >> uint(rem_bits)) & ((1u << uint(c_bits)) - 1u);
            }
        }
        const int ns_bits = cfg.kS_c - c_bits;
        const int ns = 1 << ns_bits;
        const int N_trans = Kcur * ns;

        const int K_cap = FITQ2_MAX_CAND;
        const int K_over = min(N_trans, K_cap);

        const Transitions step{cfg, ph, ns_bits, c_bits, tab_stride, forced_low, maskL, bG, bM, tab_err};
        if (N_trans <= K_cap) {
            for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                cand_u[i] = step.cost(i);
                cand_tag[i] = step.tag(i);
            }
            if (tid == 0) {
                atomic_store_explicit(&s_meta[8], uint(N_trans), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else if (!try_cost_prefix(step, N_trans, K, maskG, tid, width, keys, cand_u, cand_tag,
                                    hist, s_red, s_red2, s_meta[1], s_meta[8])) {
            // Fall back to the exact 4096-way radix selection. Recompute
            // costs here so scratch need only hold the final candidates.
            uint local_min = 0xFFFFFFFFu;
            uint local_max = 0u;
            for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                const uint u = step.cost(i);
                if (u < local_min) local_min = u;
                if (u > local_max) local_max = u;
            }
            s_red[tid] = local_min;
            s_red2[tid] = local_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int off = int(FITQ2_NT) >> 1; off > 0; off >>= 1) {
                if (tid < off) {
                    if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                    if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const bool constant_cost = s_red[0] == s_red2[0];
            if (tid == 0) {
                atomic_store_explicit(&s_meta[3], s_red[0], memory_order_relaxed);
                atomic_store_explicit(&s_meta[4], s_red2[0], memory_order_relaxed);
                atomic_store_explicit(&s_meta[5], uint(K_over), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int pass = 0; pass < 4; ++pass) {
                const uint lo = atomic_load_explicit(&s_meta[3], memory_order_relaxed);
                const uint hi = atomic_load_explicit(&s_meta[4], memory_order_relaxed);
                if (lo >= hi) break;
                const uint diff = hi - lo;
                const int hb = int(31u - clz(diff));
                const int sh = (hb > 7) ? (hb - 7) : 0;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    const uint u = step.cost(i);
                    if (u >= lo && u <= hi) {
                        const uint bin = (u - lo) >> uint(sh);
                        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint cum = 0u;
                    const uint need = atomic_load_explicit(&s_meta[5], memory_order_relaxed);
                    int bstar = 255;
                    for (int bb = 0; bb < 256; ++bb) {
                        const uint hv = atomic_load_explicit(&hist[bb], memory_order_relaxed);
                        if (cum + hv >= need) { bstar = bb; break; }
                        cum += hv;
                    }
                    const uint new_lo = lo + (uint(bstar) << uint(sh));
                    const uint span_m = (sh == 0) ? 0u : ((1u << uint(sh)) - 1u);
                    const ulong nh64 = ulong(new_lo) + ulong(span_m);
                    const uint new_hi = (nh64 > ulong(hi)) ? hi : uint(nh64);
                    atomic_store_explicit(&s_meta[3], new_lo, memory_order_relaxed);
                    atomic_store_explicit(&s_meta[4], new_hi, memory_order_relaxed);
                    atomic_store_explicit(&s_meta[5], need - cum, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint u_th = atomic_load_explicit(&s_meta[3], memory_order_relaxed);
            if (tid == 0) {
                atomic_store_explicit(&s_meta[6], 0u, memory_order_relaxed);
                atomic_store_explicit(&s_meta[7], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                const uint u = constant_cost ? u_th : step.cost(i);
                if (u < u_th) {
                    const uint pos = atomic_fetch_add_explicit(&s_meta[6], 1u, memory_order_relaxed);
                    if (pos < uint(K_over)) {
                        cand_u[pos] = u;
                        cand_tag[pos] = step.tag(i);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            const uint n_lt = atomic_load_explicit(&s_meta[6], memory_order_relaxed);
            if (n_lt < uint(K_over)) {
                // Deterministic tie selection on u == u_th: pick exact rem_tie transitions
                // with smallest next-state s (4-pass radix select on s, zero arrival-order dependence).
                const uint rem_tie = uint(K_over) - n_lt;
                uint s_lmin = 0xFFFFFFFFu;
                uint s_lmax = 0u;
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    if (constant_cost || step.cost(i) == u_th) {
                        const uint tag = step.tag(i);
                        const uint sv = step.state(tag);
                        if (sv < s_lmin) s_lmin = sv;
                        if (sv > s_lmax) s_lmax = sv;
                    }
                }
                s_red[tid] = s_lmin;
                s_red2[tid] = s_lmax;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int off = int(FITQ2_NT) >> 1; off > 0; off >>= 1) {
                    if (tid < off) {
                        if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                        if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0) {
                    atomic_store_explicit(&s_meta[11], s_red[0], memory_order_relaxed);
                    atomic_store_explicit(&s_meta[12], s_red2[0], memory_order_relaxed);
                    atomic_store_explicit(&s_meta[13], rem_tie, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int pass = 0; pass < 4; ++pass) {
                    const uint lo = atomic_load_explicit(&s_meta[11], memory_order_relaxed);
                    const uint hi = atomic_load_explicit(&s_meta[12], memory_order_relaxed);
                    if (lo >= hi) break;
                    const uint diff = hi - lo;
                    const int hb = int(31u - clz(diff));
                    const int sh = (hb > 7) ? (hb - 7) : 0;
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                        if (constant_cost || step.cost(i) == u_th) {
                            const uint tag = step.tag(i);
                            const uint sv = step.state(tag);
                            if (sv >= lo && sv <= hi) {
                                atomic_fetch_add_explicit(&hist[(sv - lo) >> uint(sh)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) {
                        uint cum = 0u;
                        const uint need = atomic_load_explicit(&s_meta[13], memory_order_relaxed);
                        int bstar = 255;
                        for (int bb = 0; bb < 256; ++bb) {
                            const uint hv = atomic_load_explicit(&hist[bb], memory_order_relaxed);
                            if (cum + hv >= need) { bstar = bb; break; }
                            cum += hv;
                        }
                        const uint new_lo = lo + (uint(bstar) << uint(sh));
                        const uint span_m = (sh == 0) ? 0u : ((1u << uint(sh)) - 1u);
                        const ulong nh64 = ulong(new_lo) + ulong(span_m);
                        const uint new_hi = (nh64 > ulong(hi)) ? hi : uint(nh64);
                        atomic_store_explicit(&s_meta[11], new_lo, memory_order_relaxed);
                        atomic_store_explicit(&s_meta[12], new_hi, memory_order_relaxed);
                        atomic_store_explicit(&s_meta[13], need - cum, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const uint s_th = atomic_load_explicit(&s_meta[11], memory_order_relaxed);
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    if (constant_cost || step.cost(i) == u_th) {
                        const uint tag = step.tag(i);
                        const uint sv = step.state(tag);
                        if (sv < s_th) {
                            const uint pos = atomic_fetch_add_explicit(&s_meta[7], 1u, memory_order_relaxed);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    if (constant_cost || step.cost(i) == u_th) {
                        const uint tag = step.tag(i);
                        const uint sv = step.state(tag);
                        if (sv == s_th) {
                            const uint pos = atomic_fetch_add_explicit(&s_meta[7], 1u, memory_order_relaxed);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint tot = n_lt + atomic_load_explicit(&s_meta[7], memory_order_relaxed);
                if (tot > uint(K_over)) tot = uint(K_over);
                atomic_store_explicit(&s_meta[8], tot, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Deterministic deduplication by g = s & maskG (tie-break: smallest s),
        // then deterministic top-K selection by (cost_u32, g).
        const int m = int(atomic_load_explicit(&s_meta[8], memory_order_relaxed));
        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            const uint tag = cand_tag[i];
            const int slot = int(tag >> 12);
            const uint sym = tag & 0xFFFu;
            const uint g = (((bG[slot] << uint(cfg.kS_c)) | sym) & maskL) & maskG;
            keys[i] = (ulong(g) << 13) | ulong(i);
        }
        threadgroup_barrier(mem_flags::mem_device);
        bitonic_sort_u64(keys, m, tid, width);

        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            g_cost[i] = 0xFFFFFFFFu;
            g_tag[i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_device);

        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            const uint gi = uint(keys[i] >> 13);
            const bool is_head = (i == 0) || (uint(keys[i - 1] >> 13) != gi);
            if (is_head) {
                int best_pos = i;
                const uint idx0 = uint(keys[i] & 0x1FFFu);
                uint best_u = cand_u[idx0];
                const uint tag0 = cand_tag[idx0];
                uint best_s = ((bG[tag0 >> 12] << uint(cfg.kS_c)) | (tag0 & 0xFFFu)) & maskL;
                int j = i + 1;
                while (j < m && uint(keys[j] >> 13) == gi) {
                    const uint idxj = uint(keys[j] & 0x1FFFu);
                    const uint uj = cand_u[idxj];
                    if (uj <= best_u) {
                        const uint tagj = cand_tag[idxj];
                        const uint sj = ((bG[tagj >> 12] << uint(cfg.kS_c)) | (tagj & 0xFFFu)) & maskL;
                        if (uj < best_u || sj < best_s) {
                            best_u = uj;
                            best_s = sj;
                            best_pos = j;
                        }
                    }
                    ++j;
                }
                const uint best_idx = uint(keys[best_pos] & 0x1FFFu);
                g_cost[i] = best_u;
                g_tag[i] = best_idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            const uint u_i = g_cost[i];
            if (u_i == 0xFFFFFFFFu) {
                keys[i] = ~0ul;
            } else {
                keys[i] = (ulong(u_i) << 26) | (ulong(i) << 13) | ulong(g_tag[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        bitonic_sort_u64(keys, m, tid, width);

        const int Knext = (m < K) ? m : K;
        for (int k = tid; k < Knext; k += int(FITQ2_NT)) {
            const ulong kv = keys[k];
            const uint u = uint(kv >> 26);
            const uint idx = uint(kv & 0x1FFFu);
            if (kv == ~0ul || u == 0xFFFFFFFFu) {
                g_cost[k] = 0xFFFFFFFFu;
                g_tag[k] = 0u;
            } else {
                const uint tag = cand_tag[idx];
                const int slot = int(tag >> 12);
                const uint sym = tag & 0xFFFu;
                const uint s = ((bG[slot] << uint(cfg.kS_c)) | sym) & maskL;
                g_cost[k] = u;
                g_tag[k] = s;
                gl[t * K + k] = s;
                gp[t * K + k] = ushort(slot);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (tid == 0) {
            atomic_store_explicit(&s_meta[9], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = tid; k < Knext; k += int(FITQ2_NT)) {
            const uint u = g_cost[k];
            if (u != 0xFFFFFFFFu) {
                bG[k] = g_tag[k] & maskG;
                bM[k] = as_type<float>(u);
                atomic_fetch_max_explicit(&s_meta[9], uint(k + 1), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            atomic_store_explicit(&s_meta[0], atomic_load_explicit(&s_meta[9], memory_order_relaxed), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        if (atomic_load_explicit(&s_meta[0], memory_order_relaxed) == 0u) {
            status_out[b] = -1;
            if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
            return;
        }
        int cur = 0;
        uint st_rev[FITQ2_MAX_NSTEPS];
        for (int t = nsteps - 1; t >= 0; --t) {
            st_rev[t] = gl[t * K + cur];
            cur = int(gp[t * K + cur]);
        }
        if (has_end && ((st_rev[nsteps - 1] & maskG) != ge)) {
            status_out[b] = -2;
        }
        if (P.has_overlap_out != 0) {
            const int mid_step = (nsteps / 2) - 1;
            overlap_out[b] = st_rev[mid_step] & maskG;
        }
        if (P.unroll_output == 0) {
            if (P.has_states_out != 0) {
                for (int t = 0; t < nsteps; ++t) {
                    states_out[ulong(b) * ulong(nsteps) + ulong(t)] = st_rev[t];
                }
            }
            return;
        }
        // Compensated double-float (Knuth TwoSum) MSE accumulation matching CUDA FP64 precision.
        float se_hi = 0.0f;
        float se_lo = 0.0f;
        const int nq = cfg.V >> 2;
        for (int t = 0; t < nsteps; ++t) {
            const int tx = (t + roll_steps) % nsteps;
            const int ph = tx & 3;
            uint fpack = 0u;
            for (int q = 0; q < nq; ++q) {
                const uint cw = coarse_eval_q(st_rev[t], ph, cfg.mode, q);
                for (int e = 0; e < 4; ++e) {
                    const int v = 4 * q + e;
                    const int cv = int((cw >> uint(8 * e)) & 0xFFu);
                    const float xv = xb[cfg.V * tx + v];
                    float best_e = FITQ2_INF;
                    int best_f = 0;
                    for (int f = 0; f < nF; ++f) {
                        const float qv = float(cfg.sc * cv + cfg.delta * f);
                        const float d = xv - (qv - cfg.centre) * cfg.unit;
                        const float err2 = d * d;
                        if (err2 < best_e) { best_e = err2; best_f = f; }
                    }
                    if (cfg.f_bits > 0 && v < 4) fpack |= (uint(best_f) << uint(4 * v));
                    const float s_new = se_hi + best_e;
                    const float bb = s_new - se_hi;
                    const float err_t = (se_hi - (s_new - bb)) + (best_e - bb);
                    se_hi = s_new;
                    se_lo = se_lo + err_t;
                }
            }
            states_out[ulong(b) * ulong(nsteps) + ulong(tx)] = st_rev[t];
            if (P.has_fine_out != 0) {
                fine_out[ulong(b) * ulong(nsteps) + ulong(tx)] = fpack;
            }
        }
        if (P.has_mse_out != 0) {
            mse_out[b] = (se_hi + se_lo) / float(n_vals);
        }
    }
}

kernel void fitq2_merge_best_kernel(
    device const uint* cand_st     [[buffer(0)]],
    device const uint* cand_fine   [[buffer(1)]],
    device const float* cand_mse   [[buffer(2)]],
    device const int* cand_stat    [[buffer(3)]],
    device long* best_states       [[buffer(4)]],
    device float* best_mse         [[buffer(5)]],
    device int* best_stat          [[buffer(6)]],
    constant Fitq2MergeParams& P   [[buffer(7)]],
    uint gid                       [[thread_position_in_grid]]
) {
    const int b = int(gid);
    if (b >= P.B) return;
    const int nsteps = P.nsteps;
    const int st = cand_stat[b];
    const float mse = cand_mse[b];
    if (P.first_start != 0) {
        best_stat[b] = st;
        if (st == 0) {
            best_mse[b] = mse;
            for (int t = 0; t < nsteps; ++t) {
                const ulong c = ulong(cand_st[ulong(b) * ulong(nsteps) + ulong(t)]);
                const ulong f = (P.has_fine != 0) ? ulong(cand_fine[ulong(b) * ulong(nsteps) + ulong(t)]) : 0ul;
                best_states[ulong(b) * ulong(nsteps) + ulong(t)] = long(c | (f << 32));
            }
        } else {
            best_mse[b] = FITQ2_INF;
            for (int t = 0; t < nsteps; ++t) {
                best_states[ulong(b) * ulong(nsteps) + ulong(t)] = 0;
            }
        }
        return;
    }
    if (st == -999999) {
        best_stat[b] = -999999;
        best_mse[b] = FITQ2_INF;
        for (int t = 0; t < nsteps; ++t) {
            best_states[ulong(b) * ulong(nsteps) + ulong(t)] = 0;
        }
        return;
    }
    if (best_stat[b] == -999999) return;
    const bool cand_ok = (st == 0);
    const bool best_ok = (best_stat[b] == 0);
    if (cand_ok && (!best_ok || mse < best_mse[b])) {
        best_mse[b] = mse;
        best_stat[b] = 0;
        for (int t = 0; t < nsteps; ++t) {
            const ulong c = ulong(cand_st[ulong(b) * ulong(nsteps) + ulong(t)]);
            const ulong f = (P.has_fine != 0) ? ulong(cand_fine[ulong(b) * ulong(nsteps) + ulong(t)]) : 0ul;
            best_states[ulong(b) * ulong(nsteps) + ulong(t)] = long(c | (f << 32));
        }
    }
}

kernel void fitq2_decode_kernel(
    device const long* states      [[buffer(0)]],
    device uchar* q_out            [[buffer(1)]],
    constant Fitq2DecodeParams& P  [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]
) {
    const ulong idx = ulong(gid);
    if (idx >= P.total) return;
    const Fitq2Cfg cfg = P.cfg;
    const int t = int(idx % P.nsteps);
    const int ph = (t + P.par0) & 3;
    const ulong packed = ulong(states[idx]);
    const uint s = uint(packed & 0xFFFFFFFFul);
    const uint fp = uint((packed >> 32) & 0xFFFFul);
    const int nq = cfg.V >> 2;
    device uchar* dst = q_out + idx * ulong(cfg.V);
    for (int q = 0; q < nq; ++q) {
        const uint cw = coarse_eval_q(s, ph, cfg.mode, q);
        for (int e = 0; e < 4; ++e) {
            const int v = 4 * q + e;
            const int cv = int((cw >> uint(8 * e)) & 0xFFu);
            const int fv = (cfg.f_bits > 0 && v < 4) ? int((fp >> uint(4 * v)) & 0xFu) : 0;
            dst[v] = uchar(cfg.sc * cv + cfg.delta * fv);
        }
    }
}
