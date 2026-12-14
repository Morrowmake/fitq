// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bot.dev Labs (contributed to FITQ)
// Native Apple Silicon Metal PyTorch MPS bridge for FITQ 1.0 fused 2-pass SyAv encoder
// (t2: kS=8, t2p5: kS=10, t3: kS=12; L=32, V=4, K<=512, safe IEEE-754 FMA).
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

constexpr uint32_t STD_M1 = 0x87878787u;
constexpr uint32_t STD_K0[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

struct SyAvFusedParams {
    uint32_t K0[4];
    uint32_t M1;
    float K256;
    float u256;
    float centre;
    float unit;
    float tmul;
    int32_t B;
    int32_t n;
    int32_t K;
    int32_t kS;
    int32_t persistent;
    int32_t _pad0;
};

static std::mutex g_mu;
static std::string g_metal_path;
static id<MTLComputePipelineState> g_pipe_ks8_nt256 = nil;
static id<MTLComputePipelineState> g_pipe_ks10_nt256 = nil;
static id<MTLComputePipelineState> g_pipe_ks8_nt160 = nil;
static id<MTLComputePipelineState> g_pipe_ks10_nt160 = nil;
static id<MTLComputePipelineState> g_pipe_ks12_nt160 = nil;
static id<MTLComputePipelineState> g_pipe_ks12_nt128 = nil;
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
    TORCH_CHECK(fn != nil, "hx_syav_fused_mps: missing kernel function ", name.UTF8String);
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    TORCH_CHECK(p != nil, "hx_syav_fused_mps: pipeline failed for ", name.UTF8String, ": ",
                err ? err.localizedDescription.UTF8String : "unknown");
    return p;
}

static void ensurePipelines(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_pipe_ks12_nt128 != nil) return;
    TORCH_CHECK(!g_metal_path.empty(), "hx_syav_fused_mps: set_metal_path() was not called");
    std::ifstream ifs(g_metal_path);
    TORCH_CHECK(ifs.good(), "hx_syav_fused_mps: cannot open ", g_metal_path);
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
    TORCH_CHECK(lib != nil, "hx_syav_fused_mps: shader compile failed: ",
                err ? err.localizedDescription.UTF8String : "unknown");
    auto p8_256  = makePipe(dev, lib, @"syav_fused_ks8_nt256");
    auto p10_256 = makePipe(dev, lib, @"syav_fused_ks10_nt256");
    auto p8_160  = makePipe(dev, lib, @"syav_fused_ks8_nt160");
    auto p10_160 = makePipe(dev, lib, @"syav_fused_ks10_nt160");
    auto p12_160 = makePipe(dev, lib, @"syav_fused_ks12_nt160");
    auto p12_128 = makePipe(dev, lib, @"syav_fused_ks12_nt128");
    g_pipe_ks8_nt256  = p8_256;
    g_pipe_ks10_nt256 = p10_256;
    g_pipe_ks8_nt160  = p8_160;
    g_pipe_ks10_nt160 = p10_160;
    g_pipe_ks12_nt160 = p12_160;
    g_pipe_ks12_nt128 = p12_128;
}

static bool fillParams(
    int64_t kS, int64_t K, int64_t C0, int64_t C1, const torch::Tensor& fv,
    double centre, double unit, double tmul_override,
    int32_t B, int32_t n, int32_t persistent,
    SyAvFusedParams& p
) {
    auto fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                      ? fv
                      : fv.to(torch::kCPU, torch::kInt64).contiguous();
    TORCH_CHECK(fv_cpu.numel() == 6, "hx_syav_fused_mps: fv must hold 6 int64 values");
    const int64_t* f = fv_cpu.data_ptr<int64_t>();
    p = SyAvFusedParams{};
    p.K0[0] = (uint32_t)(C0 & 0xFFFFFFFFll);
    p.K0[1] = (uint32_t)(C1 & 0xFFFFFFFFll);
    p.K0[2] = (uint32_t)(f[0] & 0xFFFFFFFFll);
    p.K0[3] = (uint32_t)(f[1] & 0xFFFFFFFFll);
    const uint32_t C2 = (uint32_t)(f[2] & 0xFFFFFFFFll);
    p.M1 = (uint32_t)(f[3] & 0xFFFFFFFFll);
    const uint32_t M2 = (uint32_t)(f[4] & 0xFFFFFFFFll);
    const int64_t rflag = f[5];
    const int R5 = (int)(rflag & 31);
    const int a6 = (int)((rflag >> 8) & 1);

    const double c256_d = 256.0 * centre;
    const int64_t c256 = std::llround(c256_d);
    const bool centre_ok = std::isfinite(centre) && (std::fabs(c256_d - (double)c256) == 0.0);
    const bool unit_ok = std::isfinite(unit) && (unit > 0.0);
    p.K256 = (float)(8388608.0 + (double)c256);
    p.u256 = (float)unit / 256.0f;
    p.centre = (float)centre;
    p.unit = (float)unit;
    const bool f32_ok = std::isfinite(p.unit) && (p.unit > 0.0f) && std::isfinite(p.u256) && (p.u256 > 0.0f);
    if (tmul_override > 0.0) {
        p.tmul = (float)tmul_override;
    } else {
        // Default threshold multiplier balancing candidate-list fill against retry rate
        p.tmul = (kS == 12) ? 1.20f : ((kS == 8) ? 1.22f : 1.18f);
    }
    p.B = B;
    p.n = n;
    p.K = (int32_t)K;
    p.kS = (int32_t)kS;
    p.persistent = persistent;
    p._pad0 = 0;

    bool std_ok = (a6 == 1 && C2 == 0u && M2 == 0u && R5 == 0 && (rflag & ~0x11Fll) == 0 &&
                   p.M1 == STD_M1 && centre_ok && unit_ok && f32_ok);
    for (int i = 0; i < 4; i++) {
        if (p.K0[i] != STD_K0[i]) std_ok = false;
    }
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
    torch::Tensor X, int64_t kS, int64_t K, int64_t C0, int64_t C1,
    torch::Tensor fv, double centre, double unit,
    int64_t grid_override = 0, int64_t nt_override = 0, double tmul_override = 0.0
) {
    TORCH_CHECK(X.is_mps() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
                "hx_syav_fused_mps: X must be a non-empty MPS float32 [B, n, 4]");
    TORCH_CHECK(X.size(0) <= std::numeric_limits<int32_t>::max(), "hx_syav_fused_mps: B exceeds int32");
    TORCH_CHECK(X.size(1) >= 8 && X.size(1) <= 64 && (X.size(1) & 7) == 0,
                "hx_syav_fused_mps: n must be a multiple of 8 in 8..64");
    TORCH_CHECK(kS == 8 || kS == 10 || kS == 12, "hx_syav_fused_mps: kS must be 8, 10, or 12");
    TORCH_CHECK(K >= 1 && K <= 512, "hx_syav_fused_mps: K must be in 1..512");

    auto Xc = X.is_contiguous() ? X : X.contiguous();
    const int32_t B = (int32_t)Xc.size(0);
    const int32_t n = (int32_t)Xc.size(1);

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(Xc.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(Xc.device());
    auto states = torch::empty({B, n}, opts_i64);

    // Choose default threadgroup size & persistent grid per tier
    int32_t nt = 128;
    if (kS == 12) {
        nt = (nt_override == 160) ? 160 : 128;
    } else {
        nt = (nt_override == 160) ? 160 : 256;
    }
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
        // Cap persistent threadgroup count to bound backtrack workspace size while saturating GPU cores
        const int32_t def_grid = (nt == 256) ? 240 : 320;
        grid = std::min<int32_t>(B, def_grid);
        persistent = (B > grid) ? 1 : 0;
    }

    SyAvFusedParams params{};
    const bool std_ok = fillParams(kS, K, C0, C1, fv, centre, unit, tmul_override, B, n, persistent, params);
    if (!std_ok) {
        return {states, torch::ones({B}, opts_i32)};
    }

    auto status = torch::full({B}, 1, opts_i32);
    auto tile_ctr = torch::zeros({1}, opts_i32);

    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);

        id<MTLComputePipelineState> pipe = nil;
        if (kS == 12) {
            pipe = (nt == 128) ? g_pipe_ks12_nt128 : g_pipe_ks12_nt160;
        } else if (kS == 10) {
            pipe = (nt == 160) ? g_pipe_ks10_nt160 : g_pipe_ks10_nt256;
        } else {
            pipe = (nt == 160) ? g_pipe_ks8_nt160 : g_pipe_ks8_nt256;
        }
        TORCH_CHECK(pipe.threadExecutionWidth == 32, "hx_syav_fused_mps: requires 32-wide SIMD group");
        TORCH_CHECK(pipe.maxTotalThreadsPerThreadgroup >= (NSUInteger)nt,
                    "hx_syav_fused_mps: pipeline maxTotalThreadsPerThreadgroup < ", nt);

        id<MTLBuffer> bt_buf = nil;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            const size_t bt_need = std::max<size_t>(16u, (size_t)grid * (size_t)n * (size_t)K * sizeof(uint32_t));
            if (!g_bt_pool || g_bt_cap < bt_need) {
                g_bt_pool = [dev newBufferWithLength:bt_need options:MTLResourceStorageModePrivate];
                TORCH_CHECK(g_bt_pool != nil, "hx_syav_fused_mps: failed to allocate bt_pool (", bt_need, " bytes)");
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
        TORCH_CHECK(dev != nil, "hx_syav_fused_mps: MPS device unavailable");
        ensurePipelines(dev);
    }
}

PYBIND11_MODULE(hx_syav_fused_mps, m) {
    m.def("set_metal_path", &set_metal_path);
    m.def("ensure_init", &ensure_init);
    m.def("clear_workspace", &clear_workspace);
    m.def("encode_tiles", &encode_tiles,
          py::arg("X"), py::arg("kS"), py::arg("K"), py::arg("C0"), py::arg("C1"),
          py::arg("fv"), py::arg("centre"), py::arg("unit"),
          py::arg("grid_override") = 0, py::arg("nt_override") = 0, py::arg("tmul_override") = 0.0);
}
