// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon Metal PyTorch MPS bridge for FITQ 1.0 pmfast32 (Mode-6: t3, t2p5).
#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

struct Fast32Params {
    int32_t B, n, L, kS, LG, LB, K, par0;
    int32_t has_cstart, has_cend, is_raw;
    uint32_t C0, C1, K2, K3, M1;
    float centre, unit;
    uint32_t maskL, maskG;
    uint32_t bt_stride_u32;
    uint32_t buf_stride_u64;
    uint32_t spill_stride_u64;
};

static std::mutex g_mu;
static std::string g_metal_path;
static id<MTLComputePipelineState> g_k128_pipe = nil;
static id<MTLComputePipelineState> g_k512_pipe = nil;
static id<MTLBuffer> g_bt_pool = nil;
static size_t g_bt_cap = 0;
static id<MTLBuffer> g_buf_pool = nil;
static size_t g_buf_cap = 0;
static id<MTLBuffer> g_spill_pool = nil;
static size_t g_spill_cap = 0;

static inline id<MTLBuffer> mtlBuf(const torch::Tensor& t) {
    return (__bridge id<MTLBuffer>)(void*)t.storage().data();
}
static inline NSUInteger mtlOff(const torch::Tensor& t) {
    return (NSUInteger)(t.storage_offset() * t.element_size());
}

static void ensurePipelines(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_k128_pipe && g_k512_pipe) return;
    TORCH_CHECK(!g_metal_path.empty(), "hx_pmfast32_mps: set_metal_path() was not called");
    std::ifstream ifs(g_metal_path);
    TORCH_CHECK(ifs.good(), "hx_pmfast32_mps: cannot open ", g_metal_path);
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
    TORCH_CHECK(lib != nil, "hx_pmfast32_mps compile failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    id<MTLFunction> f128 = [lib newFunctionWithName:@"pm32_m6_k128"];
    id<MTLFunction> f512 = [lib newFunctionWithName:@"pm32_m6_k512"];
    TORCH_CHECK(f128 != nil && f512 != nil, "hx_pmfast32_mps missing kernel functions");
    g_k128_pipe = [dev newComputePipelineStateWithFunction:f128 error:&err];
    TORCH_CHECK(g_k128_pipe != nil, "pm32_m6_k128 pipe failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    g_k512_pipe = [dev newComputePipelineStateWithFunction:f512 error:&err];
    TORCH_CHECK(g_k512_pipe != nil, "pm32_m6_k512 pipe failed: ", err ? err.localizedDescription.UTF8String : "unknown");
}

void set_metal_path(std::string path) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_metal_path = std::move(path);
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_bt_pool = nil; g_bt_cap = 0;
    g_buf_pool = nil; g_buf_cap = 0;
    g_spill_pool = nil; g_spill_cap = 0;
}

static void run_impl(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS, int64_t K, int64_t par0,
    int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
    int64_t XR, int64_t xre, int64_t x17,
    double centre, double unit, torch::Tensor fv,
    bool is_raw,
    torch::Tensor& gl, torch::Tensor& gp, torch::Tensor& states, torch::Tensor& status, torch::Tensor& gc
) {
    (void)em; (void)esh; (void)oadd; (void)XR; (void)xre;
    TORCH_CHECK(X.is_mps() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4);
    TORCH_CHECK((x17 & 0xFF) == 5, "hx_pmfast32_mps supports mode 5/6 only");
    auto fv_cpu = fv.to(torch::kCPU, torch::kInt64).contiguous();
    TORCH_CHECK(fv_cpu.numel() == 6);
    const int64_t* f = fv_cpu.data_ptr<int64_t>();
    const int64_t LG = L - kS;
    const int64_t LB = LG - kS;
    TORCH_CHECK(L == 32 && kS >= 8 && K >= 1 && K <= 512 && LB <= 12);
    TORCH_CHECK(f[2] == 0 && f[4] == 0 && (f[5] & 31) == 0 && ((f[5] >> 8) & 1) == 1,
                "hx_pmfast32_mps requires Mode-6 (C2x==0, M2==0, R5==0, A5==1)");

    auto Xc = X.contiguous();
    const int32_t B = (int32_t)Xc.size(0);
    const int32_t n = (int32_t)Xc.size(1);
    auto cs = cstart.numel() ? cstart.to(Xc.device(), torch::kInt32).contiguous()
                             : torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(Xc.device()));
    auto ce = cend.numel() ? cend.to(Xc.device(), torch::kInt32).contiguous()
                           : torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(Xc.device()));

    status = torch::zeros({B}, Xc.options().dtype(torch::kInt32));
    if (is_raw) {
        gl = torch::empty({B, n, K}, Xc.options().dtype(torch::kInt32));
        gp = torch::empty({B, n, K}, Xc.options().dtype(torch::kInt16));
        gc = torch::empty({B, K}, Xc.options().dtype(torch::kFloat32));
        states = torch::empty({1}, Xc.options().dtype(torch::kInt64));
    } else {
        gl = torch::empty({1}, Xc.options().dtype(torch::kInt32));
        gp = torch::empty({1}, Xc.options().dtype(torch::kInt16));
        gc = torch::empty({1}, Xc.options().dtype(torch::kFloat32));
        states = torch::empty({B, n}, Xc.options().dtype(torch::kInt64));
    }

    if (B == 0) return;

    const bool use_k128 = (K <= 128 && LB <= 8);
    // 2048 TGs keeps all 80 M5 Ultra GPU cores 100% saturated while keeping spill pool compact (~150 MB)
    const uint32_t grid = (uint32_t)std::min<int32_t>(B, use_k128 ? 480 : 240);
    const uint32_t bt_stride_u32 = is_raw ? 0u : (uint32_t)(n * K);
    const uint32_t buf_stride_u64 = use_k128 ? 0u : 4096u;
    const uint32_t spill_stride_u64 = use_k128 ? (8192u + 1024u) : (16384u + 4096u);

    Fast32Params fp{};
    fp.B = B; fp.n = n; fp.L = (int32_t)L; fp.kS = (int32_t)kS;
    fp.LG = (int32_t)LG; fp.LB = (int32_t)LB; fp.K = (int32_t)K; fp.par0 = (int32_t)par0;
    fp.has_cstart = cstart.numel() ? 1 : 0;
    fp.has_cend = cend.numel() ? 1 : 0;
    fp.is_raw = is_raw ? 1 : 0;
    fp.C0 = (uint32_t)(C0 & 0xFFFFFFFFll);
    fp.C1 = (uint32_t)(C1 & 0xFFFFFFFFll);
    fp.K2 = (uint32_t)(f[0] & 0xFFFFFFFFll);
    fp.K3 = (uint32_t)(f[1] & 0xFFFFFFFFll);
    fp.M1 = (uint32_t)(f[3] & 0xFFFFFFFFll);
    fp.centre = (float)centre;
    fp.unit = (float)unit;
    fp.maskL = 0xFFFFFFFFu;
    fp.maskG = (LG >= 32) ? 0xFFFFFFFFu : ((1u << (uint32_t)LG) - 1u);
    fp.bt_stride_u32 = bt_stride_u32;
    fp.buf_stride_u64 = buf_stride_u64;
    fp.spill_stride_u64 = spill_stride_u64;

    auto wq = torch::zeros({1}, Xc.options().dtype(torch::kInt32));
    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);

        id<MTLBuffer> bt_buf = nil;
        id<MTLBuffer> buf_buf = nil;
        id<MTLBuffer> spill_buf = nil;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            size_t bt_need = is_raw ? 16 : (size_t)grid * (size_t)bt_stride_u32 * sizeof(uint32_t);
            if (!g_bt_pool || g_bt_cap < bt_need) {
                g_bt_pool = [dev newBufferWithLength:bt_need options:MTLResourceStorageModePrivate];
                g_bt_cap = bt_need;
            }
            bt_buf = g_bt_pool;

            size_t spill_need = (size_t)grid * (size_t)spill_stride_u64 * sizeof(uint64_t);
            if (!g_spill_pool || g_spill_cap < spill_need) {
                g_spill_pool = [dev newBufferWithLength:spill_need options:MTLResourceStorageModePrivate];
                g_spill_cap = spill_need;
            }
            spill_buf = g_spill_pool;

            if (!use_k128) {
                size_t buf_need = (size_t)grid * (size_t)buf_stride_u64 * sizeof(uint64_t);
                if (!g_buf_pool || g_buf_cap < buf_need) {
                    g_buf_pool = [dev newBufferWithLength:buf_need options:MTLResourceStorageModePrivate];
                    g_buf_cap = buf_need;
                }
                buf_buf = g_buf_pool;
            }
        }

        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:(use_k128 ? g_k128_pipe : g_k512_pipe)];
        [enc setBuffer:mtlBuf(Xc) offset:mtlOff(Xc) atIndex:0];
        [enc setBuffer:mtlBuf(cs) offset:mtlOff(cs) atIndex:1];
        [enc setBuffer:mtlBuf(ce) offset:mtlOff(ce) atIndex:2];
        [enc setBuffer:mtlBuf(gl) offset:mtlOff(gl) atIndex:3];
        [enc setBuffer:mtlBuf(gp) offset:mtlOff(gp) atIndex:4];
        [enc setBuffer:mtlBuf(states) offset:mtlOff(states) atIndex:5];
        [enc setBuffer:mtlBuf(status) offset:mtlOff(status) atIndex:6];
        [enc setBuffer:mtlBuf(gc) offset:mtlOff(gc) atIndex:7];
        [enc setBuffer:bt_buf offset:0 atIndex:8];
        [enc setBytes:&fp length:sizeof(fp) atIndex:9];
        [enc setBuffer:spill_buf offset:0 atIndex:10];
        if (!use_k128) {
            [enc setBuffer:buf_buf offset:0 atIndex:11];
            [enc setBuffer:mtlBuf(wq) offset:mtlOff(wq) atIndex:12];
        } else {
            [enc setBuffer:mtlBuf(wq) offset:mtlOff(wq) atIndex:11];
        }
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use_k128 ? 128 : 256, 1, 1)];
        stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
    }
}

std::vector<torch::Tensor> encode_pass(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS, int64_t K, int64_t par0,
    int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
    int64_t XR, int64_t xre, int64_t x17,
    double centre, double unit, torch::Tensor fv
) {
    torch::Tensor gl, gp, states, status, gc;
    run_impl(X, cstart, cend, L, kS, K, par0, C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv,
             false, gl, gp, states, status, gc);
    return {states, status};
}

std::vector<torch::Tensor> encode_raw(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS, int64_t K, int64_t par0,
    int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
    int64_t XR, int64_t xre, int64_t x17,
    double centre, double unit, torch::Tensor fv
) {
    torch::Tensor gl, gp, states, status, gc;
    run_impl(X, cstart, cend, L, kS, K, par0, C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv,
             true, gl, gp, states, status, gc);
    return {gl, gp, status, gc};
}

PYBIND11_MODULE(hx_pmfast32_mps, m) {
    m.def("set_metal_path", &set_metal_path);
    m.def("clear_workspace", &clear_workspace);
    m.def("encode_pass", &encode_pass);
    m.def("encode_raw", &encode_raw);
}
