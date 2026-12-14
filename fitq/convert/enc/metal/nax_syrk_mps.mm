// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bot.dev Labs (contributed to FITQ)
// PyTorch MPS Objective-C++ bridge for Metal 4 NAX BF16->FP32 lower-triangle SYRK and symmetry mirror.
#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>

namespace {

static std::mutex g_mu;
static std::string g_metal_path;
static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_p64 = nil;
static id<MTLComputePipelineState> g_p128x64 = nil;
static id<MTLComputePipelineState> g_pmir = nil;

static inline id<MTLBuffer> mtlBuf(const torch::Tensor& t) {
    return (__bridge id<MTLBuffer>)(void*)t.storage().data();
}
static inline NSUInteger mtlOff(const torch::Tensor& t) {
    return (NSUInteger)(t.storage_offset() * t.element_size());
}

static void ensureInit(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_pmir != nil) return;
    TORCH_CHECK(!g_metal_path.empty(), "hx_nax_syrk_mps: set_metal_path() was not called");
    std::ifstream ifs(g_metal_path);
    TORCH_CHECK(ifs.good(), "hx_nax_syrk_mps: cannot open ", g_metal_path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];
    MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        opts.languageVersion = MTLLanguageVersion4_0;
    } else {
        TORCH_CHECK(false, "hx_nax_syrk_mps: Metal 4.0 requires macOS 26.0 or newer");
    }
#else
    TORCH_CHECK(false, "hx_nax_syrk_mps: built without macOS 26.0 SDK (MTLLanguageVersion4_0 unavailable)");
#endif
    // Strict IEEE-754 safe math (no fast-math contractions or unsafe FP rearrangements)
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
        opts.fastMathEnabled = NO;
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    TORCH_CHECK(lib != nil, "hx_nax_syrk_mps: shader compile failed: ",
                err ? err.localizedDescription.UTF8String : "unknown");
    auto mk = [&](NSString* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        TORCH_CHECK(fn != nil, "hx_nax_syrk_mps: missing kernel ", name.UTF8String);
        NSError* e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
        TORCH_CHECK(p != nil, "hx_nax_syrk_mps: pipeline failed ", name.UTF8String, ": ",
                    e ? e.localizedDescription.UTF8String : "unknown");
        return p;
    };
    auto p64 = mk(@"syrk_nax_64x64");
    auto p128 = mk(@"syrk_nax_128x64");
    auto pmir = mk(@"mirror_lower_to_upper_3d");
    g_lib = lib;
    g_p64 = p64;
    g_p128x64 = p128;
    g_pmir = pmir;
}

}  // namespace

void set_metal_path(std::string path) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_metal_path = std::move(path);
}

void ensure_init() {
    id<MTLDevice> dev = at::mps::MPSDevice::getInstance()->device();
    TORCH_CHECK(dev != nil, "hx_nax_syrk_mps: no MPS device available");
    ensureInit(dev);
}

void syrk_bf16_fp32(
    torch::Tensor X,
    torch::Tensor H,
    torch::Tensor lut_r,
    torch::Tensor lut_c,
    int64_t variant,
    int64_t accum,
    bool mirror)
{
    TORCH_CHECK(X.is_mps() && H.is_mps() && lut_r.is_mps() && lut_c.is_mps(),
                "syrk_bf16_fp32: all tensors must be on MPS");
    TORCH_CHECK(X.dtype() == torch::kBFloat16 && H.dtype() == torch::kFloat32,
                "syrk_bf16_fp32: expected X=bfloat16, H=float32");
    TORCH_CHECK(lut_r.dtype() == torch::kInt32 && lut_c.dtype() == torch::kInt32,
                "syrk_bf16_fp32: expected int32 LUT tensors");
    TORCH_CHECK(X.dim() == 2 && H.dim() == 2 && X.is_contiguous() && H.is_contiguous(),
                "syrk_bf16_fp32: expected contiguous 2D X and H");
    TORCH_CHECK(lut_r.dim() == 1 && lut_c.dim() == 1 && lut_r.is_contiguous() && lut_c.is_contiguous()
                    && lut_r.size(0) == lut_c.size(0) && lut_r.size(0) > 0,
                "syrk_bf16_fp32: expected matching non-empty contiguous 1D LUT tensors");
    TORCH_CHECK(variant == 0 || variant == 1, "syrk_bf16_fp32: variant must be 0 or 1");
    TORCH_CHECK(X.size(0) <= std::numeric_limits<int32_t>::max()
                    && X.size(1) <= std::numeric_limits<int32_t>::max(),
                "syrk_bf16_fp32: matrix dimensions exceed int32");
    const int32_t T = (int32_t)X.size(0);
    const int32_t C = (int32_t)X.size(1);
    TORCH_CHECK(C >= 64 && (C % 64) == 0 && (variant == 0 || (C % 128) == 0),
                "syrk_bf16_fp32: C must be divisible by tile size");
    TORCH_CHECK(H.size(0) == C && H.size(1) == C, "syrk_bf16_fp32: H shape mismatch");
    if (T == 0) return;
    const int32_t acc_i = (int32_t)accum;
    const NSUInteger num_tri = (NSUInteger)lut_r.size(0);

    id<MTLDevice> dev = at::mps::MPSDevice::getInstance()->device();
    ensureInit(dev);
    id<MTLComputePipelineState> pipe = (variant == 1) ? g_p128x64 : g_p64;

    auto* stream = at::mps::getCurrentMPSStream();
    dispatch_sync(stream->queue(), ^{
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:pipe];
        [enc setBuffer:mtlBuf(X) offset:mtlOff(X) atIndex:0];
        [enc setBuffer:mtlBuf(H) offset:mtlOff(H) atIndex:1];
        [enc setBuffer:mtlBuf(lut_r) offset:mtlOff(lut_r) atIndex:2];
        [enc setBuffer:mtlBuf(lut_c) offset:mtlOff(lut_c) atIndex:3];
        [enc setBytes:&T length:sizeof(T) atIndex:4];
        [enc setBytes:&C length:sizeof(C) atIndex:5];
        [enc setBytes:&acc_i length:sizeof(acc_i) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(num_tri, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (mirror) {
            [enc setComputePipelineState:g_pmir];
            [enc setBuffer:mtlBuf(H) offset:mtlOff(H) atIndex:0];
            [enc setBytes:&C length:sizeof(C) atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)C, (NSUInteger)C, 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
    });
}

void mirror_sym(torch::Tensor H) {
    TORCH_CHECK(H.is_mps() && H.dtype() == torch::kFloat32 && H.is_contiguous(),
                "mirror_sym: expected contiguous float32 MPS tensor");
    int32_t B = 1;
    int32_t C = 0;
    if (H.dim() == 2) {
        TORCH_CHECK(H.size(0) <= std::numeric_limits<int32_t>::max(), "mirror_sym: C exceeds int32");
        C = (int32_t)H.size(0);
        TORCH_CHECK(H.size(1) == C, "mirror_sym: expected square matrix");
    } else if (H.dim() == 3) {
        TORCH_CHECK(H.size(0) <= std::numeric_limits<int32_t>::max()
                        && H.size(1) <= std::numeric_limits<int32_t>::max(),
                    "mirror_sym: shape exceeds int32");
        B = (int32_t)H.size(0);
        C = (int32_t)H.size(1);
        TORCH_CHECK(H.size(2) == C, "mirror_sym: expected [B, C, C]");
    } else {
        TORCH_CHECK(false, "mirror_sym: expected 2D or 3D tensor");
    }
    if (B == 0 || C <= 1) return;
    id<MTLDevice> dev = at::mps::MPSDevice::getInstance()->device();
    ensureInit(dev);
    auto* stream = at::mps::getCurrentMPSStream();
    dispatch_sync(stream->queue(), ^{
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:g_pmir];
        [enc setBuffer:mtlBuf(H) offset:mtlOff(H) atIndex:0];
        [enc setBytes:&C length:sizeof(C) atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)C, (NSUInteger)C, (NSUInteger)B)
             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    });
}

PYBIND11_MODULE(hx_nax_syrk_mps, m) {
    m.def("set_metal_path", &set_metal_path, "Set .metal shader source path");
    m.def("ensure_init", &ensure_init, "Eagerly compile Metal 4 NAX library and pipelines");
    m.def("syrk_bf16_fp32", &syrk_bf16_fp32, "Metal 4 NAX BF16->FP32 lower-triangle SYRK");
    m.def("mirror_sym", &mirror_sym, "Mirror lower triangle to upper triangle");
}
