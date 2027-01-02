// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// FITQ 2.0-dev unified GPU tail-biting Viterbi encoder & decoder (fitq2_enc).
//
// Supports all 15 FITQ 2.0-dev codes (fq0p5..fq6) across three u8 families:
//   - V=16 (16 steps/tile): MODE_V16_LIN (0.50), MODE_V16_TERN (0.75)
//   - V=8  (32 steps/tile): MODE_U4_V8 (1.00), MODE_Q2 (1.25, 1.50)
//   - V=4  (64 steps/tile): MODE_Q2 (1.75, 3.00, 3.50), MODE_Q3 (2.00, 2.50, 4.00, 4.50, 5.00, 5.50),
//                           MODE_Q4 (6.00)
//   - Arbitrary cyclic multi-start tail-biting (starts in {1, 2, 4}): runs `starts` evenly spaced
//     phase-aligned cyclic roll starts (roll0 % 4 == 0) completely on GPU and selects the exact
//     minimum-MSE valid tail-biting path per tile.
//   - In-kernel NaN / Inf refusal (status = -999999) and exact split-state packing:
//     states_out[b, t] = uint64_t(coarse_state_u32) | (uint64_t(fine_pack_16b) << 32).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <map>
#include <mutex>
#include <utility>

#if defined(__HIP_PLATFORM_AMD__) && \
    ((defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || defined(__GFX9__) || \
     defined(__GFX8__) || defined(__GFX7__))
#error "FITQ ROCm/HIP encoders require Wave32 (RDNA gfx10xx/gfx11xx/gfx12xx); CDNA Wave64 (warpSize == 64) is not supported."
#endif

#ifdef __HIP_PLATFORM_AMD__
#define WARP_MASK 0xFFFFFFFFull
#else
#define WARP_MASK 0xFFFFFFFFu
#endif

#include "fitq2_common.cuh"

namespace {

constexpr int NT = FITQ2_NT_FB;

__global__ void __launch_bounds__(NT) fitq2_viterbi_pass_kernel(
    const float* __restrict__ X,          // [B, nsteps, V]
    const uint32_t* __restrict__ start_g, // [B] (nullptr -> 0)
    const uint32_t* __restrict__ end_g,   // [B] (nullptr -> unconstrained)
    int B, int nsteps, int K, int roll_steps, int max_trans,
    Fitq2Cfg cfg,
    uint32_t* __restrict__ g_cost_all,    // [B * max_trans]
    uint32_t* __restrict__ g_tag_all,     // [B * max_trans]
    uint32_t* __restrict__ gl_all,        // [B * nsteps * K]
    uint16_t* __restrict__ gp_all,        // [B * nsteps * K]
    uint32_t* __restrict__ states_out,    // [B * nsteps] (rotated order for pass 1; unrolled canonical for pass 2)
    uint32_t* __restrict__ fine_out,      // [B * nsteps] (unrolled canonical for pass 2; nullable for pass 1)
    uint32_t* __restrict__ overlap_out,   // [B] (nullable; midpoint group when pass 1)
    float* __restrict__ mse_out,          // [B] (nullable)
    int* __restrict__ status_out,         // [B]
    bool unroll_output,
    bool check_prev_status
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    if (check_prev_status && status_out[b] != 0) {
        if (tid == 0 && mse_out != nullptr) mse_out[b] = INFINITY;
        return;
    }

    extern __shared__ uint64_t smem64[];
    uint32_t* g_cost = g_cost_all + (size_t)b * max_trans;
    uint32_t* g_tag  = g_tag_all  + (size_t)b * max_trans;
    uint32_t* gl     = gl_all     + (size_t)b * nsteps * K;
    uint16_t* gp     = gp_all     + (size_t)b * nsteps * K;
    const float* xb  = X          + (size_t)b * (size_t)nsteps * (size_t)cfg.V;

    const uint32_t g0 = start_g ? start_g[b] : 0u;
    const bool has_end = (end_g != nullptr);
    const uint32_t ge = has_end ? end_g[b] : 0u;

    const int stat = fitq2_exact_viterbi_pass<8 * 256, 0, 0, NT>(
        xb, g0, has_end, ge, nsteps, K, roll_steps, cfg,
        g_cost, g_tag, gl, gp, smem64, nullptr,
        /*check_finite=*/true, unroll_output, /*unroll_only_if_ok=*/false,
        /*packed_out=*/nullptr,
        states_out ? (states_out + (size_t)b * nsteps) : nullptr,
        fine_out ? (fine_out + (size_t)b * nsteps) : nullptr,
        mse_out ? (mse_out + b) : nullptr,
        overlap_out ? (overlap_out + b) : nullptr
    );
    if (tid == 0) status_out[b] = stat;
}

__global__ void fitq2_merge_best_kernel(
    const uint32_t* __restrict__ cand_st,   // [B, nsteps]
    const uint32_t* __restrict__ cand_fine, // [B, nsteps]
    const float* __restrict__ cand_mse,     // [B]
    const int* __restrict__ cand_stat,      // [B]
    int B, int nsteps, bool first_start, bool has_fine,
    int64_t* __restrict__ best_states,      // [B, nsteps]
    float* __restrict__ best_mse,           // [B]
    int* __restrict__ best_stat             // [B]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int st = cand_stat[b];
    const float mse = cand_mse[b];
    if (first_start) {
        best_stat[b] = st;
        if (st == 0) {
            best_mse[b] = mse;
            for (int t = 0; t < nsteps; ++t) {
                const uint64_t c = (uint64_t)cand_st[(size_t)b * nsteps + t];
                const uint64_t f = has_fine ? (uint64_t)cand_fine[(size_t)b * nsteps + t] : 0ull;
                best_states[(size_t)b * nsteps + t] = (int64_t)(c | (f << 32));
            }
        } else {
            best_mse[b] = INFINITY;
            for (int t = 0; t < nsteps; ++t) {
                best_states[(size_t)b * nsteps + t] = 0;
            }
        }
        return;
    }
    if (st == -999999) {
        best_stat[b] = -999999;
        best_mse[b] = INFINITY;
        for (int t = 0; t < nsteps; ++t) {
            best_states[(size_t)b * nsteps + t] = 0;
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
            const uint64_t c = (uint64_t)cand_st[(size_t)b * nsteps + t];
            const uint64_t f = has_fine ? (uint64_t)cand_fine[(size_t)b * nsteps + t] : 0ull;
            best_states[(size_t)b * nsteps + t] = (int64_t)(c | (f << 32));
        }
    }
}

size_t smem_bytes() {
    return fitq2_exact_smem_bytes(8 * 256, /*cand_in_smem=*/true);
}

struct DeviceWorkspace {
    at::Tensor g_cost;
    at::Tensor g_tag;
    at::Tensor gl;
    at::Tensor gp;
    at::Tensor st_tmp;
    at::Tensor fi_tmp;
    at::Tensor ov_tmp;
    at::Tensor mse_tmp;
    at::Tensor stat_tmp;
    at::Tensor best_mse;
};

std::mutex g_ws_mu;
std::map<std::pair<int, uintptr_t>, DeviceWorkspace> g_ws;
std::map<int, bool> g_smem_configured;

static inline cudaError_t check_cuda_clear(cudaError_t err) {
    if (err != cudaSuccess) (void)cudaGetLastError();
    return err;
}

static inline cudaError_t fitq2_get_max_smem_per_block(int* out, int dev) {
#ifdef __HIP_PLATFORM_AMD__
    int warp_size = 0;
    hipError_t werr = hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, dev);
    if (werr != hipSuccess) return werr;
    TORCH_CHECK(warp_size == 32,
                "fitq2_enc: ROCm/HIP encoder requires Wave32 (warpSize == 32, RDNA gfx10xx/gfx11xx/gfx12xx), "
                "got warpSize=", warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
    return hipDeviceGetAttribute(out, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
#else
    int optin = 0;
    cudaError_t err = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (err == cudaSuccess && optin > 0) {
        *out = optin;
        return cudaSuccess;
    }
    (void)cudaGetLastError();
    return cudaDeviceGetAttribute(out, cudaDevAttrMaxSharedMemoryPerBlock, dev);
#endif
}

void ensure_smem_for_device(int dev) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    if (g_smem_configured[dev]) return;
    const size_t sz = smem_bytes();
    int max_smem = 0;
    cudaError_t qerr = check_cuda_clear(fitq2_get_max_smem_per_block(&max_smem, dev));
    TORCH_CHECK(qerr == cudaSuccess,
                "fitq2_enc: failed to query max dynamic shared memory on device ", dev, ": ",
                cudaGetErrorString(qerr));
    TORCH_CHECK(max_smem > 0 && (size_t)max_smem >= sz,
                "fitq2_enc: dynamic shared memory requirement (", sz, " B) exceeds device ", dev,
                " limit (", max_smem, " B); use the compact fused FITQ 2.0 encoder (<= 48 KiB SMEM) "
                "or a GPU with >= ", sz, " B shared memory per block");
#if !defined(__HIP_PLATFORM_AMD__)
    cudaError_t err = check_cuda_clear(cudaFuncSetAttribute(
        fitq2_viterbi_pass_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)sz
    ));
    TORCH_CHECK(err == cudaSuccess, "fitq2_enc: cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
#endif
    g_smem_configured[dev] = true;
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    g_ws.clear();
}

std::tuple<at::Tensor, at::Tensor> encode_tiles(
    at::Tensor X,
    int64_t K,
    int64_t starts,
    int64_t mode,
    int64_t V,
    int64_t L,
    int64_t kS_c,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t max_c,
    double centre,
    double unit
) {
    X = fitq2_validate_encode_tiles(
        X, K, starts, mode, V, L, kS_c, f_bits, max_c,
        /*expected_V=*/0, /*max_c_limit=*/255, /*check_work_limit=*/false,
        "fitq2_enc.encode_tiles"
    );
    const int64_t B = X.size(0);
    const int64_t nsteps = X.size(1);

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto opts_u32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto opts_u16 = torch::TensorOptions().dtype(torch::kInt16).device(X.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());

    at::Tensor best_states = torch::empty({B, nsteps}, opts_i64);
    at::Tensor best_stat = torch::zeros({B}, opts_i32);
    if (B == 0) {
        return {best_states, best_stat};
    }

    c10::cuda::CUDAGuard device_guard(X.device());
    const int dev = X.get_device();
    ensure_smem_for_device(dev);
    const size_t shmem = smem_bytes();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    const Fitq2Cfg cfg = fitq2_make_cfg(mode, V, L, kS_c, f_bits, sc, delta, max_c, centre, unit);

    const int64_t max_trans = K * (1LL << kS_c);
    // Bound temporary scratch to ~1.5 GiB per chunk so large batches stay VRAM-safe.
    const int64_t bytes_per_tile = max_trans * 8 + nsteps * K * 6 + nsteps * 16 + 64;
    int64_t chunk = (1536LL << 20) / std::max<int64_t>(1, bytes_per_tile);
    if (chunk < 1) chunk = 1;
    if (chunk > B) chunk = B;

    DeviceWorkspace ws_local;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        DeviceWorkspace& ws = g_ws[{dev, reinterpret_cast<uintptr_t>(stream)}];
        fitq2_ensure_1d(ws.g_cost, chunk * max_trans, opts_u32);
        fitq2_ensure_1d(ws.g_tag,  chunk * max_trans, opts_u32);
        fitq2_ensure_1d(ws.gl,     chunk * nsteps * K, opts_u32);
        fitq2_ensure_1d(ws.gp,     chunk * nsteps * K, opts_u16);
        fitq2_ensure_1d(ws.st_tmp, chunk * nsteps, opts_u32);
        fitq2_ensure_1d(ws.fi_tmp, chunk * nsteps, opts_u32);
        fitq2_ensure_1d(ws.ov_tmp, chunk, opts_u32);
        fitq2_ensure_1d(ws.mse_tmp, chunk, opts_f32);
        fitq2_ensure_1d(ws.stat_tmp, chunk, opts_i32);
        fitq2_ensure_1d(ws.best_mse, chunk, opts_f32);
        ws_local = ws;
    }

    int rolls[4];
    const int n_starts = fitq2_build_rolls(starts, nsteps, rolls);

    const bool has_fine = (f_bits > 0);
    const float* X_ptr = X.data_ptr<float>();
    int64_t* out_st_ptr = best_states.data_ptr<int64_t>();
    int* out_stat_ptr = best_stat.data_ptr<int>();

    uint32_t* d_gcost = reinterpret_cast<uint32_t*>(ws_local.g_cost.data_ptr<int32_t>());
    uint32_t* d_gtag  = reinterpret_cast<uint32_t*>(ws_local.g_tag.data_ptr<int32_t>());
    uint32_t* d_gl    = reinterpret_cast<uint32_t*>(ws_local.gl.data_ptr<int32_t>());
    uint16_t* d_gp    = reinterpret_cast<uint16_t*>(ws_local.gp.data_ptr<int16_t>());
    uint32_t* d_st    = reinterpret_cast<uint32_t*>(ws_local.st_tmp.data_ptr<int32_t>());
    uint32_t* d_fi    = reinterpret_cast<uint32_t*>(ws_local.fi_tmp.data_ptr<int32_t>());
    uint32_t* d_ov    = reinterpret_cast<uint32_t*>(ws_local.ov_tmp.data_ptr<int32_t>());
    float*    d_mse   = ws_local.mse_tmp.data_ptr<float>();
    int*      d_stat  = ws_local.stat_tmp.data_ptr<int32_t>();
    float*    d_bmse  = ws_local.best_mse.data_ptr<float>();

    for (int64_t off = 0; off < B; off += chunk) {
        const int bc = (int)std::min<int64_t>(chunk, B - off);
        const float* x_chunk = X_ptr + off * nsteps * V;

        for (int s = 0; s < n_starts; ++s) {
            const int roll0 = rolls[s];
            const int roll1 = (roll0 + (int)nsteps / 2) % (int)nsteps;

            // Pass 1: rolled by roll0 + nsteps/2, unconstrained; extract midpoint overlap group.
            fitq2_viterbi_pass_kernel<<<bc, NT, shmem, stream>>>(
                x_chunk, nullptr, nullptr, bc, (int)nsteps, (int)K, roll1, (int)max_trans, cfg,
                d_gcost, d_gtag, d_gl, d_gp, nullptr, nullptr, d_ov, nullptr, d_stat, false, false
            );

            // Pass 2: rolled by roll0, constrained start = end = overlap, unrolled to canonical order.
            fitq2_viterbi_pass_kernel<<<bc, NT, shmem, stream>>>(
                x_chunk, d_ov, d_ov, bc, (int)nsteps, (int)K, roll0, (int)max_trans, cfg,
                d_gcost, d_gtag, d_gl, d_gp, d_st, d_fi, nullptr, d_mse, d_stat, true, true
            );

            // Merge minimum-MSE valid tail-biting tile across starts.
            const int m_blocks = (bc + 255) / 256;
            fitq2_merge_best_kernel<<<m_blocks, 256, 0, stream>>>(
                d_st, d_fi, d_mse, d_stat, bc, (int)nsteps, (s == 0), has_fine,
                out_st_ptr + off * nsteps, d_bmse, out_stat_ptr + off
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {best_states, best_stat};
}

at::Tensor decode(
    at::Tensor states,
    int64_t par0,
    int64_t mode,
    int64_t V,
    int64_t f_bits,
    int64_t sc,
    int64_t delta
) {
    states = fitq2_validate_decode_args(states, mode, V, f_bits, "fitq2_enc.decode");
    const int64_t nsteps = states.size(-1);
    const int64_t N_seq = states.numel() / std::max<int64_t>(1, nsteps);

    std::vector<int64_t> out_shape(states.sizes().begin(), states.sizes().end());
    out_shape.push_back(V);
    at::Tensor q_out = torch::empty(out_shape, torch::TensorOptions().dtype(torch::kUInt8).device(states.device()));
    if (states.numel() == 0) return q_out;

    const Fitq2Cfg cfg = fitq2_make_cfg(mode, V, 0, 0, f_bits, sc, delta, 0, 0.0, 0.0);

    c10::cuda::CUDAGuard device_guard(states.device());
    const int64_t total = N_seq * nsteps;
    const int64_t grid = (total + 255) / 256;
    TORCH_CHECK(grid <= INT32_MAX, "fitq2_enc.decode: grid exceeds 32-bit block count");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(states.get_device());
    fitq2_decode_kern<0><<<(int)grid, 256, 0, stream>>>(
        states.data_ptr<int64_t>(), total, nsteps, (int)par0, cfg, q_out.data_ptr<uint8_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q_out;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode_tiles", &encode_tiles, "FITQ 2.0-dev tail-biting Viterbi encoder with cyclic multi-start",
          py::call_guard<py::gil_scoped_release>());
    m.def("decode", &decode, "FITQ 2.0-dev u8 decoder",
          py::call_guard<py::gil_scoped_release>());
    m.def("smem_bytes", []() -> int64_t { return (int64_t)smem_bytes(); },
          "Dynamic shared memory requirement (bytes) of fitq2_viterbi_pass_kernel",
          py::call_guard<py::gil_scoped_release>());
    m.def("clear_workspace", &clear_workspace, "Release cached device workspace buffers",
          py::call_guard<py::gil_scoped_release>());
}
