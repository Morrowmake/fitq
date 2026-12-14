// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bot.dev Labs (contributed to FITQ)
// Native Apple Silicon Metal PyTorch MPS bridge for FITQ 1.0 fused 2-pass Q3 split-trellis encoder
// (t4 / t5 / t6: L=32, kS_c=8, LG=24, f_bits=2..4, is_q2=0, K<=512, safe IEEE-754 FMA).
#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t STD_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t STD_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct Q3FusedParams {
    uint32_t K0[4];
    uint32_t K1[4];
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

static std::mutex g_mu;
static std::string g_metal_path;
static id<MTLComputePipelineState> g_pipe_nt128 = nil;
static id<MTLComputePipelineState> g_pipe_nt160 = nil;
static id<MTLComputePipelineState> g_pipe_nt256 = nil;
static id<MTLBuffer> g_bt_pool = nil;
static size_t g_bt_cap = 0;

static inline id<MTLBuffer> mtlBuf(const torch::Tensor& t) {
    return (__bridge id<MTLBuffer>)(void*)t.storage().data();
}
static inline NSUInteger mtlOff(const torch::Tensor& t) {
    return (NSUInteger)(t.storage_offset() * t.element_size());
}

static id<MTLComputePipelineState> makePipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    TORCH_CHECK(fn != nil, "hx_pmsplit_sm12x_mps: missing kernel function ", name.UTF8String);
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    TORCH_CHECK(p != nil, "hx_pmsplit_sm12x_mps: pipeline failed for ", name.UTF8String, ": ",
                err ? err.localizedDescription.UTF8String : "unknown");
    return p;
}

static void ensurePipelines(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_pipe_nt256 != nil) return;
    TORCH_CHECK(!g_metal_path.empty(), "hx_pmsplit_sm12x_mps: set_metal_path() was not called");
    std::ifstream ifs(g_metal_path);
    TORCH_CHECK(ifs.good(), "hx_pmsplit_sm12x_mps: cannot open ", g_metal_path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_2;
    // Strict IEEE-754 safe math for deterministic tie-breaking, NaN/Inf detection, and CUDA bit-exactness
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
        opts.fastMathEnabled = NO;
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    TORCH_CHECK(lib != nil, "hx_pmsplit_sm12x_mps: shader compile failed: ",
                err ? err.localizedDescription.UTF8String : "unknown");
    auto p128 = makePipe(dev, lib, @"pmsplit_sm12x_nt128");
    auto p160 = makePipe(dev, lib, @"pmsplit_sm12x_nt160");
    auto p256 = makePipe(dev, lib, @"pmsplit_sm12x_nt256");
    g_pipe_nt128 = p128;
    g_pipe_nt160 = p160;
    g_pipe_nt256 = p256;
}

static bool fillParams(
    int64_t f_bits, int64_t sc, int64_t delta, int64_t K, const torch::Tensor& fv,
    double centre, double unit, double tmul_override,
    int32_t B, int32_t n, int32_t persistent,
    Q3FusedParams& p
) {
    auto fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                      ? fv
                      : fv.to(torch::kCPU, torch::kInt64).contiguous();
    TORCH_CHECK(fv_cpu.numel() == 8, "hx_pmsplit_sm12x_mps: fv must hold 8 int64 values");
    const int64_t* f = fv_cpu.data_ptr<int64_t>();
    p = Q3FusedParams{};
    bool std_ok = std::isfinite(centre) && std::isfinite(unit) && (unit > 0.0);
    for (int i = 0; i < 4; i++) {
        p.K0[i] = (uint32_t)(f[i] & 0xFFFFFFFFll);
        p.K1[i] = (uint32_t)(f[i + 4] & 0xFFFFFFFFll);
        if (p.K0[i] != STD_K0[i] || p.K1[i] != STD_K1[i]) std_ok = false;
    }
    p.f_bits = (int32_t)f_bits;
    p.sc = (int32_t)sc;
    p.delta = (int32_t)delta;
    p.centre = (float)centre;
    p.unit = (float)unit;
    if (!(std::isfinite(p.centre) && std::isfinite(p.unit) && p.unit > 0.0f)) std_ok = false;
    p.tmul = (tmul_override > 0.0) ? (float)tmul_override : 1.28f;
    p.B = B;
    p.n = n;
    p.K = (int32_t)K;
    p.persistent = persistent;
    p._pad0 = 0;
    p._pad1 = 0;
    return std_ok;
}

}  // namespace

void set_metal_path(std::string path) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_metal_path = std::move(path);
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_bt_pool = nil;
    g_bt_cap = 0;
}

std::vector<torch::Tensor> encode_tiles(
    torch::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K,
    torch::Tensor fv, double centre, double unit,
    int64_t grid_override = 0, int64_t nt_override = 0, double tmul_override = 0.0
) {
    TORCH_CHECK(X.is_mps() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
                "hx_pmsplit_sm12x_mps: X must be a non-empty MPS float32 [B, n, 4]");
    TORCH_CHECK(X.size(0) <= std::numeric_limits<int32_t>::max(), "hx_pmsplit_sm12x_mps: B exceeds int32");
    TORCH_CHECK(X.size(1) >= 8 && X.size(1) <= 64 && (X.size(1) & 7) == 0,
                "hx_pmsplit_sm12x_mps: n must be a multiple of 8 in 8..64");
    TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "hx_pmsplit_sm12x_mps: f_bits must be 2, 3, or 4");
    TORCH_CHECK(K >= 1 && K <= 512, "hx_pmsplit_sm12x_mps: K must be in 1..512");

    auto Xc = X.is_contiguous() ? X : X.contiguous();
    const int32_t B = (int32_t)Xc.size(0);
    const int32_t n = (int32_t)Xc.size(1);

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(Xc.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(Xc.device());
    auto states = torch::empty({B, n}, opts_i64);

    int32_t nt = 160;
    if (nt_override == 128) nt = 128;
    else if (nt_override == 160) nt = 160;
    else if (nt_override == 256) nt = 256;

    int32_t grid = 0;
    int32_t persistent = 1;
    if (grid_override < 0) {
        if (B <= 2048) {
            grid = B;
            persistent = 0;
        } else {
            grid = 2048;
            persistent = 1;
        }
    } else if (grid_override > 0) {
        grid = std::min<int32_t>(B, (int32_t)grid_override);
        persistent = (B > grid) ? 1 : 0;
    } else {
        const int32_t def_grid = (nt == 128) ? 400 : 320;
        grid = std::min<int32_t>(B, def_grid);
        persistent = (B > grid) ? 1 : 0;
    }

    Q3FusedParams params{};
    const bool std_ok = fillParams(f_bits, sc, delta, K, fv, centre, unit, tmul_override, B, n, persistent, params);
    if (!std_ok) {
        return {states, torch::ones({B}, opts_i32)};
    }

    auto status = torch::full({B}, 1, opts_i32);
    auto tile_ctr = torch::zeros({1}, opts_i32);

    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);

        id<MTLComputePipelineState> pipe = (nt == 128) ? g_pipe_nt128 : ((nt == 256) ? g_pipe_nt256 : g_pipe_nt160);
        TORCH_CHECK(pipe.threadExecutionWidth == 32, "hx_pmsplit_sm12x_mps: requires 32-wide SIMD group");
        TORCH_CHECK(pipe.maxTotalThreadsPerThreadgroup >= (NSUInteger)nt,
                    "hx_pmsplit_sm12x_mps: pipeline maxTotalThreadsPerThreadgroup < ", nt);

        id<MTLBuffer> bt_buf = nil;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            const size_t bt_need = std::max<size_t>(16u, (size_t)grid * (size_t)(n - 4) * (size_t)K * sizeof(uint32_t));
            if (!g_bt_pool || g_bt_cap < bt_need) {
                g_bt_pool = [dev newBufferWithLength:bt_need options:MTLResourceStorageModePrivate];
                TORCH_CHECK(g_bt_pool != nil, "hx_pmsplit_sm12x_mps: failed to allocate bt_pool (", bt_need, " bytes)");
                g_bt_cap = bt_need;
            }
            bt_buf = g_bt_pool;
        }

        dispatch_sync(stream->queue(), ^{
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            [enc setComputePipelineState:pipe];
            [enc setBuffer:mtlBuf(Xc) offset:mtlOff(Xc) atIndex:0];
            [enc setBuffer:bt_buf offset:0 atIndex:1];
            [enc setBuffer:mtlBuf(states) offset:mtlOff(states) atIndex:2];
            [enc setBuffer:mtlBuf(status) offset:mtlOff(status) atIndex:3];
            [enc setBuffer:mtlBuf(tile_ctr) offset:mtlOff(tile_ctr) atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)grid, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)nt, 1, 1)];
            stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
        });
    }

    return {states, status};
}

static void ensure_init() {
    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        TORCH_CHECK(dev != nil, "hx_pmsplit_sm12x_mps: MPS device unavailable");
        ensurePipelines(dev);
    }
}

PYBIND11_MODULE(hx_pmsplit_sm12x_mps, m) {
    m.def("set_metal_path", &set_metal_path);
    m.def("ensure_init", &ensure_init);
    m.def("clear_workspace", &clear_workspace);
    m.def("encode_tiles", &encode_tiles,
          py::arg("X"), py::arg("f_bits"), py::arg("sc"), py::arg("delta"), py::arg("K"),
          py::arg("fv"), py::arg("centre"), py::arg("unit"),
          py::arg("grid_override") = 0, py::arg("nt_override") = 0, py::arg("tmul_override") = 0.0);
}
