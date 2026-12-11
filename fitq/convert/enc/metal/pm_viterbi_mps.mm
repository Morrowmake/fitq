// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon Metal PyTorch MPS bridge for FITQ 1.0 pm_viterbi (t2, t2p5, t3).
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

static bool g_tiesel = true;
static std::mutex g_mu;
static std::string g_metal_path;
static id<MTLComputePipelineState> g_fwd_pipe = nil;
static id<MTLComputePipelineState> g_dec_pipe = nil;
static id<MTLComputePipelineState> g_close_pipe = nil;
static id<MTLBuffer> g_tsel_buf = nil;
static id<MTLBuffer> g_fwd_sc = nil;
static size_t g_fwd_sc_cap = 0;
static id<MTLBuffer> g_cls_d = nil;
static size_t g_cls_d_cap = 0;
static id<MTLBuffer> g_cls_p = nil;
static size_t g_cls_p_cap = 0;
static id<MTLBuffer> g_cls_l = nil;
static size_t g_cls_l_cap = 0;
static id<MTLBuffer> g_cls_sm = nil;
static size_t g_cls_sm_cap = 0;

static id<MTLBuffer> mtlBuf(const torch::Tensor& t) {
    return (__bridge id<MTLBuffer>)t.storage().data();
}
static size_t mtlOff(const torch::Tensor& t) {
    return static_cast<size_t>(t.storage_offset()) * t.element_size();
}

static inline uint32_t nib_mask(int nbm) {
    uint32_t m = 0;
    for (int i = 0; i < 4; i++)
        if ((nbm >> i) & 1) m |= 0x0Fu << (8 * i);
    return m;
}

static VArgs vargs(int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd, int64_t XR, int64_t xre,
                   int64_t x17, double centre, double unit, const torch::Tensor& fv) {
    const uint32_t oam = (uint32_t)((oadd >> 8) & 0xFFFFFFFFll);
    VArgs v{};
    v.C0 = (uint32_t)C0;
    v.C1 = (uint32_t)C1;
    v.em = (uint32_t)em;
    v.esh = (int32_t)esh;
    v.oadd = (int32_t)(oadd & 0xFF);
    v.oam = oam ? oam : 0xFFFFFFFFu;
    v.XR = (int32_t)XR;
    v.xre = (int32_t)xre;
    v.x17 = (int32_t)(x17 & 0xFFFF);
    v.centre = (float)centre;
    v.unit = (float)unit;
    v.ysel = (uint32_t)((x17 >> 16) & 0xFFFF);
    v.nm = nib_mask((int)((x17 >> 32) & 0xF));
    if ((x17 & 0xFF) == 4) TORCH_CHECK(v.nm != 0 && XR == 0 && (oadd & 0xFF) == 0, "mode 4: nibble bytes, no rotate / addend");
    if ((x17 & 0xFF) == 7)
        TORCH_CHECK(XR == 0 && (oadd & 0xFF) == 0 && (x17 >> 29) == 0 && ((x17 >> 16) & 3) != 3,
                    "mode 7: pdf parameters in bits 16..28");
    auto fv_cpu = fv.numel() ? fv.to(torch::kCPU, torch::kInt64).contiguous() : fv;
    if ((x17 & 0xFF) == 5) {
        TORCH_CHECK(fv_cpu.numel() == 6 && XR == 0 && (oadd & 0xFF) == 0, "mode 5: fv = (K2, K3, C2, M1, M2, R)");
        const int64_t* f = fv_cpu.data_ptr<int64_t>();
        v.K2 = (uint32_t)f[0]; v.K3 = (uint32_t)f[1]; v.C2x = (uint32_t)f[2];
        v.M1 = (uint32_t)f[3]; v.M2 = (uint32_t)f[4];
        v.R5 = (int32_t)(f[5] & 31); v.A5 = (int32_t)((f[5] >> 8) & 1);
    } else if (fv_cpu.numel()) {
        TORCH_CHECK(fv_cpu.numel() % 3 == 0 && fv_cpu.numel() <= 9, "fields");
        const int64_t* f = fv_cpu.data_ptr<int64_t>();
        v.nf = (int32_t)(fv_cpu.numel() / 3);
        for (int i = 0; i < v.nf; i++) {
            v.fsrc[i] = (int32_t)f[3 * i];
            v.frot[i] = (int32_t)f[3 * i + 1];
            v.fmask[i] = (uint32_t)f[3 * i + 2];
        }
    }
    v.tsel = g_tiesel ? 1 : 0;
    return v;
}

static std::string readFile(const std::string& path) {
    std::ifstream ifs(path);
    TORCH_CHECK(ifs.good(), "Cannot open Metal shader at: ", path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

static void ensurePipelines(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_fwd_pipe && g_dec_pipe && g_close_pipe && g_tsel_buf) return;
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_2;
    // IEEE-754 exact non-contracted FP32 for tcost/tie-breaking parity with CUDA (never fast-math)
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
        opts.fastMathEnabled = NO;
    }

    std::string src = readFile(g_metal_path);
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    TORCH_CHECK(lib != nil, "pm_viterbi.metal compile failed: ", err ? err.localizedDescription.UTF8String : "unknown");

    id<MTLFunction> f_fwd = [lib newFunctionWithName:@"pm_fwd"];
    id<MTLFunction> f_dec = [lib newFunctionWithName:@"pm_dec"];
    id<MTLFunction> f_cls = [lib newFunctionWithName:@"pm_close"];
    TORCH_CHECK(f_fwd != nil && f_dec != nil && f_cls != nil, "Missing pm_viterbi Metal kernels");

    g_fwd_pipe = [dev newComputePipelineStateWithFunction:f_fwd error:&err];
    TORCH_CHECK(g_fwd_pipe != nil, "pm_fwd pipeline failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    g_dec_pipe = [dev newComputePipelineStateWithFunction:f_dec error:&err];
    TORCH_CHECK(g_dec_pipe != nil, "pm_dec pipeline failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    g_close_pipe = [dev newComputePipelineStateWithFunction:f_cls error:&err];
    TORCH_CHECK(g_close_pipe != nil, "pm_close pipeline failed: ", err ? err.localizedDescription.UTF8String : "unknown");

    g_tsel_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    *(uint32_t*)[g_tsel_buf contents] = 0u;
}

void set_metal_path(std::string path) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_metal_path = std::move(path);
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_fwd_sc = nil; g_fwd_sc_cap = 0;
    g_cls_d = nil; g_cls_d_cap = 0;
    g_cls_p = nil; g_cls_p_cap = 0;
    g_cls_l = nil; g_cls_l_cap = 0;
    g_cls_sm = nil; g_cls_sm_cap = 0;
}

void set_tiesel(bool on) { g_tiesel = on; }

int64_t tiesel_count(bool reset) {
    auto stream = at::mps::getCurrentMPSStream();
    stream->synchronize(at::mps::SyncType::COMMIT_AND_WAIT);
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_tsel_buf) return 0;
    uint32_t* p = (uint32_t*)[g_tsel_buf contents];
    int64_t val = (int64_t)(*p);
    if (reset) *p = 0u;
    return val;
}

std::vector<torch::Tensor> forward(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS, int64_t K, int64_t par0,
    int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
    int64_t XR, int64_t xre, int64_t x17, torch::Tensor fv,
    double centre, double unit, double tau0
) {
    TORCH_CHECK(X.is_mps() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4);
    TORCH_CHECK(L <= 32 && kS >= 1 && L - 2 * kS >= 0 && L - kS <= 24 && K >= 1 && K <= 4096);
    auto Xc = X.contiguous();
    const int32_t B = (int32_t)Xc.size(0);
    const int32_t n = (int32_t)Xc.size(1);
    auto cs = cstart.numel() ? cstart.to(Xc.device(), torch::kInt32).contiguous()
                             : torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(Xc.device()));
    auto ce = cend.numel() ? cend.to(Xc.device(), torch::kInt32).contiguous()
                           : torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(Xc.device()));
    auto gl = torch::empty({B, n, K}, Xc.options().dtype(torch::kInt32));
    auto gp = torch::empty({B, n, K}, Xc.options().dtype(torch::kInt16));
    auto status = torch::zeros({B}, Xc.options().dtype(torch::kInt32));
    auto gc = torch::empty({B, K}, Xc.options());

    const uint32_t grid = (uint32_t)std::min<int32_t>(B, 512);
    const uint32_t u32_cnt = (uint32_t)(5 * K + 1);
    const uint32_t stride_u64 = (uint32_t)(((8192u + ((u32_cnt + 1u) / 2u)) + 15u) & ~15u);
    FwdParams fp{B, n, (int32_t)L, (int32_t)kS, (int32_t)K, (int32_t)par0, (float)tau0,
                 cstart.numel() ? 1 : 0, cend.numel() ? 1 : 0, stride_u64};
    VArgs va = vargs(C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv);

    if (B > 0) {
        @autoreleasepool {
            auto stream = at::mps::getCurrentMPSStream();
            id<MTLDevice> dev = stream->device();
            ensurePipelines(dev);
            id<MTLBuffer> sc_buf = nil;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                size_t need = (size_t)grid * (size_t)stride_u64 * sizeof(uint64_t);
                if (!g_fwd_sc || g_fwd_sc_cap < need) {
                    g_fwd_sc = [dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
                    g_fwd_sc_cap = need;
                }
                sc_buf = g_fwd_sc;
            }
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            [enc setComputePipelineState:g_fwd_pipe];
            [enc setBuffer:mtlBuf(Xc) offset:mtlOff(Xc) atIndex:0];
            [enc setBuffer:mtlBuf(cs) offset:mtlOff(cs) atIndex:1];
            [enc setBuffer:mtlBuf(ce) offset:mtlOff(ce) atIndex:2];
            [enc setBuffer:mtlBuf(gl) offset:mtlOff(gl) atIndex:3];
            [enc setBuffer:mtlBuf(gp) offset:mtlOff(gp) atIndex:4];
            [enc setBuffer:mtlBuf(status) offset:mtlOff(status) atIndex:5];
            [enc setBuffer:mtlBuf(gc) offset:mtlOff(gc) atIndex:6];
            [enc setBuffer:sc_buf offset:0 atIndex:7];
            [enc setBuffer:g_tsel_buf offset:0 atIndex:8];
            [enc setBytes:&fp length:sizeof(fp) atIndex:9];
            [enc setBytes:&va length:sizeof(va) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
        }
    }
    return {gl, gp, status, gc};
}

torch::Tensor decode(
    torch::Tensor S, int64_t par0,
    int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
    int64_t XR, int64_t xre, int64_t x17, torch::Tensor fv
) {
    TORCH_CHECK(S.is_mps() && S.dtype() == torch::kInt64 && S.dim() == 2);
    auto Sc = S.contiguous();
    const int32_t B = (int32_t)Sc.size(0);
    const int32_t n = (int32_t)Sc.size(1);
    auto Q = torch::empty({B, n, 4}, Sc.options().dtype(torch::kInt16));
    const uint64_t N = (uint64_t)B * (uint64_t)n;
    if (N > 0) {
        DecParams dp{B, n, (int32_t)par0};
        VArgs va = vargs(C0, C1, em, esh, oadd, XR, xre, x17, 0.0, 1.0, fv);
        @autoreleasepool {
            auto stream = at::mps::getCurrentMPSStream();
            id<MTLDevice> dev = stream->device();
            ensurePipelines(dev);
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            [enc setComputePipelineState:g_dec_pipe];
            [enc setBuffer:mtlBuf(Sc) offset:mtlOff(Sc) atIndex:0];
            [enc setBuffer:mtlBuf(Q) offset:mtlOff(Q) atIndex:1];
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            [enc setBytes:&va length:sizeof(va) atIndex:3];
            const NSUInteger tg = 256;
            const NSUInteger grid = (NSUInteger)((N + tg - 1) / tg);
            [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
        }
    }
    return Q;
}

std::vector<torch::Tensor> close_widen(
    torch::Tensor X, torch::Tensor g, torch::Tensor gl, torch::Tensor gp, torch::Tensor gc,
    int64_t L, int64_t kS, int64_t K, int64_t par0,
    int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
    int64_t XR, int64_t xre, int64_t x17, torch::Tensor fv,
    double centre, double unit
) {
    TORCH_CHECK(X.is_mps() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4);
    auto Xc = X.contiguous();
    auto gc_g = g.to(Xc.device(), torch::kInt32).contiguous();
    auto glc = gl.contiguous();
    auto gpc = gp.contiguous();
    auto gcc = gc.contiguous();
    const int32_t B = (int32_t)Xc.size(0);
    const int32_t n = (int32_t)Xc.size(1);
    const int32_t LG = (int32_t)(L - kS), LB = LG - (int32_t)kS;
    const int32_t J = (LG + (int32_t)kS - 1) / (int32_t)kS, T = n - 1 - J;
    TORCH_CHECK(L <= 32 && kS >= 1 && LB >= 1 && LB <= 12 && J == 2 && T >= 1);
    const int32_t c1 = std::min((int32_t)kS, LB);
    TORCH_CHECK(LG - 2 * (int32_t)kS <= 0 && c1 > 0);
    const int64_t NG = 1ll << LG;
    const int64_t count0 = std::min((int64_t)K << std::min((int32_t)kS, LB), NG);
    const int64_t NI = 1ll << (LB + (int32_t)kS - c1);
    TORCH_CHECK(std::min((int64_t)K << (int32_t)kS, NG) >= NI);
    const int32_t NSL = (int32_t)std::min<int64_t>(K, 1ll << LB);
    const uint32_t maskL = (L >= 32) ? 0xFFFFFFFFu : ((1u << (uint32_t)L) - 1u);
    const uint32_t maskG = (uint32_t)(NG - 1);
    const uint32_t grid = (uint32_t)std::min<int32_t>(B, 256);
    const uint32_t d61_stride = (uint32_t)((int64_t)NSL << (int32_t)kS);
    const uint32_t l61_stride = (uint32_t)count0;
    const uint32_t NBK = 1u << (uint32_t)LB;
    const uint32_t u32_tail = (uint32_t)NI + 3u * (uint32_t)K + (uint32_t)(NSL + 1) + (uint32_t)NSL + NBK + 2u * (NBK + 1u);
    const uint32_t sm_u64_stride = (uint32_t)((((uint32_t)NI + ((u32_tail + 1u) / 2u)) + 15u) & ~15u);

    CloseArgs ca{B, n, T, (int32_t)K, (int32_t)kS, (int32_t)L, LG, LB, c1, (int32_t)count0, (int32_t)par0, NSL,
                 maskL, maskG, d61_stride, l61_stride, sm_u64_stride};
    VArgs va = vargs(C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv);

    auto states = torch::empty({B, n}, Xc.options().dtype(torch::kInt64));
    auto status = torch::zeros({B}, Xc.options().dtype(torch::kInt32));
    if (B > 0) {
        @autoreleasepool {
            auto stream = at::mps::getCurrentMPSStream();
            id<MTLDevice> dev = stream->device();
            ensurePipelines(dev);
            id<MTLBuffer> d_buf = nil, p_buf = nil, l_buf = nil, sm_b = nil;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                size_t dn = (size_t)grid * d61_stride * sizeof(uint32_t);
                size_t pn = (size_t)grid * d61_stride * sizeof(uint16_t);
                size_t ln = (size_t)grid * l61_stride * sizeof(int32_t);
                size_t sn = (size_t)grid * sm_u64_stride * sizeof(uint64_t);
                if (!g_cls_d || g_cls_d_cap < dn) { g_cls_d = [dev newBufferWithLength:dn options:MTLResourceStorageModePrivate]; g_cls_d_cap = dn; }
                if (!g_cls_p || g_cls_p_cap < pn) { g_cls_p = [dev newBufferWithLength:pn options:MTLResourceStorageModePrivate]; g_cls_p_cap = pn; }
                if (!g_cls_l || g_cls_l_cap < ln) { g_cls_l = [dev newBufferWithLength:ln options:MTLResourceStorageModePrivate]; g_cls_l_cap = ln; }
                if (!g_cls_sm || g_cls_sm_cap < sn) { g_cls_sm = [dev newBufferWithLength:sn options:MTLResourceStorageModePrivate]; g_cls_sm_cap = sn; }
                d_buf = g_cls_d; p_buf = g_cls_p; l_buf = g_cls_l; sm_b = g_cls_sm;
            }
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            [enc setComputePipelineState:g_close_pipe];
            [enc setBuffer:mtlBuf(Xc) offset:mtlOff(Xc) atIndex:0];
            [enc setBuffer:mtlBuf(gc_g) offset:mtlOff(gc_g) atIndex:1];
            [enc setBuffer:mtlBuf(glc) offset:mtlOff(glc) atIndex:2];
            [enc setBuffer:mtlBuf(gpc) offset:mtlOff(gpc) atIndex:3];
            [enc setBuffer:mtlBuf(gcc) offset:mtlOff(gcc) atIndex:4];
            [enc setBuffer:d_buf offset:0 atIndex:5];
            [enc setBuffer:p_buf offset:0 atIndex:6];
            [enc setBuffer:l_buf offset:0 atIndex:7];
            [enc setBuffer:sm_b offset:0 atIndex:8];
            [enc setBuffer:mtlBuf(states) offset:mtlOff(states) atIndex:9];
            [enc setBuffer:mtlBuf(status) offset:mtlOff(status) atIndex:10];
            [enc setBytes:&ca length:sizeof(ca) atIndex:11];
            [enc setBytes:&va length:sizeof(va) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
        }
    }
    return {states, status};
}

PYBIND11_MODULE(hx_pmvit_mps, m) {
    m.def("set_metal_path", &set_metal_path);
    m.def("clear_workspace", &clear_workspace);
    m.def("forward", &forward);
    m.def("decode", &decode);
    m.def("close_widen", &close_widen);
    m.def("set_tiesel", &set_tiesel);
    m.def("tiesel_count", &tiesel_count);
}
