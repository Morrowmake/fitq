// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon Metal PyTorch MPS bridge for FITQ 1.0 split-trellis encoder (t3p5, t4, t5, t6).
#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <mutex>

struct SplitParams {
    uint32_t K0[4];
    uint32_t K1[4];
    uint32_t maskL;
    uint32_t maskG;
    uint32_t maskB;
    int32_t B, n, K, BUF;
    int32_t L, kS_c, LG, LB, R, f_bits, is_q2, sc, delta, par0;
    float centre, unit;
    int32_t has_cend;
    int32_t wrap_max;
    float early_tol;
    float ring_tmul;
    int32_t ring_jchunk;
};

static std::mutex g_mu;
static id<MTLComputePipelineState> g_enc_ref_pipe = nil;
static id<MTLComputePipelineState> g_enc_q3_k8_pipe = nil;
static id<MTLComputePipelineState> g_enc_q2_k6_pipe = nil;
static id<MTLComputePipelineState> g_enc_q3_k8_512_pipe = nil;
static id<MTLComputePipelineState> g_enc_q2_k6_512_pipe = nil;
static id<MTLComputePipelineState> g_ring_q3_512_pipe = nil;
static id<MTLComputePipelineState> g_ring_q2_512_pipe = nil;
static id<MTLComputePipelineState> g_ring_q3_256_512_pipe = nil;
static id<MTLComputePipelineState> g_ring_q2_256_512_pipe = nil;
static id<MTLComputePipelineState> g_ring_q3_256_768_pipe = nil;
static id<MTLComputePipelineState> g_ring_q2_256_768_pipe = nil;
static id<MTLComputePipelineState> g_ring_q3_256_1024_pipe = nil;
static id<MTLComputePipelineState> g_ring_q2_256_1024_pipe = nil;
static id<MTLComputePipelineState> g_dec_pipe = nil;
static std::string g_metal_path;
static id<MTLBuffer> g_bt_buf = nil;
static size_t g_bt_cap = 0;
static id<MTLBuffer> g_sc_buf = nil;
static size_t g_sc_cap = 0;

static id<MTLBuffer> mtlBuf(const torch::Tensor& t) {
    return (__bridge id<MTLBuffer>)t.storage().data();
}
static size_t mtlOff(const torch::Tensor& t) {
    return static_cast<size_t>(t.storage_offset()) * t.element_size();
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
    if (g_enc_ref_pipe && g_dec_pipe && g_enc_q3_k8_pipe && g_enc_q2_k6_pipe) return;
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_2;

    std::string ref_src = readFile(g_metal_path);
    id<MTLLibrary> lib_ref = [dev newLibraryWithSource:[NSString stringWithUTF8String:ref_src.c_str()] options:opts error:&err];
    TORCH_CHECK(lib_ref != nil, "Metal ref compile failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    id<MTLFunction> f_ref = [lib_ref newFunctionWithName:@"pmsplit_encode_ref"];
    id<MTLFunction> f_dec = [lib_ref newFunctionWithName:@"pmsplit_decode"];
    TORCH_CHECK(f_ref != nil && f_dec != nil, "Missing ref/dec Metal kernels");
    g_enc_ref_pipe = [dev newComputePipelineStateWithFunction:f_ref error:&err];
    TORCH_CHECK(g_enc_ref_pipe != nil, "ref pipeline failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    g_dec_pipe = [dev newComputePipelineStateWithFunction:f_dec error:&err];
    TORCH_CHECK(g_dec_pipe != nil, "dec pipeline failed: ", err ? err.localizedDescription.UTF8String : "unknown");

    std::string fast_path = g_metal_path;
    auto pos = fast_path.rfind("pmsplit.metal");
    if (pos != std::string::npos) fast_path.replace(pos, 13, "pmsplit_fast.metal");
    std::string fast_src = readFile(fast_path);
    id<MTLLibrary> lib_fast = [dev newLibraryWithSource:[NSString stringWithUTF8String:fast_src.c_str()] options:opts error:&err];
    TORCH_CHECK(lib_fast != nil, "Metal fast compile failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    id<MTLFunction> f_q3 = [lib_fast newFunctionWithName:@"pmsplit_fast_q3_k8"];
    id<MTLFunction> f_q2 = [lib_fast newFunctionWithName:@"pmsplit_fast_q2_k6"];
    TORCH_CHECK(f_q3 != nil && f_q2 != nil, "Missing fast Metal kernels");
    g_enc_q3_k8_pipe = [dev newComputePipelineStateWithFunction:f_q3 error:&err];
    TORCH_CHECK(g_enc_q3_k8_pipe != nil, "q3_k8 pipeline failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    g_enc_q2_k6_pipe = [dev newComputePipelineStateWithFunction:f_q2 error:&err];
    TORCH_CHECK(g_enc_q2_k6_pipe != nil, "q2_k6 pipeline failed: ", err ? err.localizedDescription.UTF8String : "unknown");
    id<MTLFunction> f_q3_512 = [lib_fast newFunctionWithName:@"pmsplit_fast_q3_k8_512"];
    id<MTLFunction> f_q2_512 = [lib_fast newFunctionWithName:@"pmsplit_fast_q2_k6_512"];
    TORCH_CHECK(f_q3_512 != nil && f_q2_512 != nil, "Missing 512 fast Metal kernels");
    g_enc_q3_k8_512_pipe = [dev newComputePipelineStateWithFunction:f_q3_512 error:&err];
    g_enc_q2_k6_512_pipe = [dev newComputePipelineStateWithFunction:f_q2_512 error:&err];
    TORCH_CHECK(g_enc_q3_k8_512_pipe != nil && g_enc_q2_k6_512_pipe != nil, "512 pipelines failed");
    id<MTLFunction> fr_q3 = [lib_fast newFunctionWithName:@"pmsplit_fast_q3_k8_ring_512"];
    id<MTLFunction> fr_q2 = [lib_fast newFunctionWithName:@"pmsplit_fast_q2_k6_ring_512"];
    TORCH_CHECK(fr_q3 != nil && fr_q2 != nil, "Missing ring fast Metal kernels");
    g_ring_q3_512_pipe = [dev newComputePipelineStateWithFunction:fr_q3 error:&err];
    g_ring_q2_512_pipe = [dev newComputePipelineStateWithFunction:fr_q2 error:&err];
    TORCH_CHECK(g_ring_q3_512_pipe != nil && g_ring_q2_512_pipe != nil, "ring 512 pipelines failed");
    auto mkPipe = [&](const char* name) {
        id<MTLFunction> fn = [lib_fast newFunctionWithName:[NSString stringWithUTF8String:name]];
        TORCH_CHECK(fn != nil, "Missing Metal kernel: ", name);
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
        TORCH_CHECK(ps != nil, "Pipeline failed for ", name, ": ", err ? err.localizedDescription.UTF8String : "unknown");
        return ps;
    };
    g_ring_q3_256_512_pipe = mkPipe("pmsplit_fast_q3_k8_ring_256_b512");
    g_ring_q2_256_512_pipe = mkPipe("pmsplit_fast_q2_k6_ring_256_b512");
    g_ring_q3_256_768_pipe = mkPipe("pmsplit_fast_q3_k8_ring_256_b768");
    g_ring_q2_256_768_pipe = mkPipe("pmsplit_fast_q2_k6_ring_256_b768");
    g_ring_q3_256_1024_pipe = mkPipe("pmsplit_fast_q3_k8_ring_256_b1024");
    g_ring_q2_256_1024_pipe = mkPipe("pmsplit_fast_q2_k6_ring_256_b1024");
}

void set_metal_path(std::string path) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_metal_path = std::move(path);
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_bt_buf = nil; g_bt_cap = 0;
    g_sc_buf = nil; g_sc_cap = 0;
}

static std::vector<torch::Tensor> run_encode_mps(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit, bool use_fast) {
    TORCH_CHECK(X.is_mps() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4,
                "pmsplit_mps: X must be MPS float32 [B, n, 4]");
    auto Xc = X.contiguous();
    auto cs = cstart.to(X.device(), torch::kInt32).contiguous();
    auto ce = cend.numel() ? cend.to(X.device(), torch::kInt32).contiguous()
                           : torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(X.device()));
    auto fv_cpu = fv.to(torch::kCPU, torch::kInt64).contiguous();
    TORCH_CHECK(fv_cpu.numel() >= 8, "pmsplit_mps: fv needs 8 elements");
    const int64_t* fvp = fv_cpu.data_ptr<int64_t>();

    const int32_t B = (int32_t)Xc.size(0);
    const int32_t n = (int32_t)Xc.size(1);
    const int32_t LG = (int32_t)(L - kS_c);
    const int32_t LB = (int32_t)(LG - kS_c);
    const int32_t R = 1 << kS_c;
    const bool can_fast = use_fast && (K <= 1024) && ((is_q2 == 0 && kS_c == 8) || (is_q2 != 0 && kS_c == 6));
    int32_t P2K = 1;
    while (P2K < K) P2K <<= 1;
    int32_t BUF = (K <= 512) ? 2048 : (K <= 2048 ? 4096 : 8192);
    if (BUF < P2K) BUF = P2K;

    SplitParams p{};
    for (int i = 0; i < 4; i++) {
        p.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFull);
        p.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFull);
    }
    p.maskL = (L == 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
    p.maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << LG) - 1u);
    p.maskB = (LB == 32) ? 0xFFFFFFFFu : ((1u << LB) - 1u);
    p.B = B; p.n = n; p.K = (int32_t)K; p.BUF = BUF;
    p.L = (int32_t)L; p.kS_c = (int32_t)kS_c; p.LG = LG; p.LB = LB; p.R = R;
    p.f_bits = (int32_t)f_bits; p.is_q2 = (int32_t)is_q2;
    p.sc = (int32_t)sc; p.delta = (int32_t)delta; p.par0 = (int32_t)par0;
    p.centre = (float)centre; p.unit = (float)unit;
    p.has_cend = cend.numel() ? 1 : 0;

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
    auto states = torch::empty({B, n}, opts_i64);
    auto status = torch::zeros({B}, opts_i32);

    const int32_t grid = can_fast ? std::min<int32_t>(B, 240) : B;
    const uint64_t bt_need = (uint64_t)grid * (uint64_t)n * (uint64_t)K;
    uint64_t stride_u64 = 0;
    if (can_fast) {
        stride_u64 = (uint64_t)(2 * BUF + 16);
    } else {
        const uint64_t u32_cnt = (uint64_t)(7 * K + 1 + P2K + 512 + 16);
        stride_u64 = (((uint64_t)BUF + ((u32_cnt + 1) / 2)) + 15) & ~15ull;
    }
    const uint64_t sc_need = (uint64_t)grid * stride_u64;
    auto wq = can_fast ? torch::zeros({1}, Xc.options().dtype(torch::kInt32)) : torch::empty({0}, Xc.options().dtype(torch::kInt32));

    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);
        id<MTLBuffer> bt_buf = nil;
        id<MTLBuffer> sc_buf = nil;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            const size_t bt_bytes = (size_t)bt_need * 4;
            const size_t sc_bytes = (size_t)sc_need * 8;
            if (!g_bt_buf || g_bt_cap < bt_bytes) {
                g_bt_buf = [dev newBufferWithLength:bt_bytes options:MTLResourceStorageModePrivate];
                g_bt_cap = bt_bytes;
            }
            if (!g_sc_buf || g_sc_cap < sc_bytes) {
                g_sc_buf = [dev newBufferWithLength:sc_bytes options:MTLResourceStorageModePrivate];
                g_sc_cap = sc_bytes;
            }
            bt_buf = g_bt_buf;
            sc_buf = g_sc_buf;
        }
        id<MTLComputePipelineState> pipe = can_fast
            ? ((K <= 512) ? (is_q2 ? g_enc_q2_k6_512_pipe : g_enc_q3_k8_512_pipe) : (is_q2 ? g_enc_q2_k6_pipe : g_enc_q3_k8_pipe))
            : g_enc_ref_pipe;
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:pipe];
        [enc setBuffer:mtlBuf(Xc) offset:mtlOff(Xc) atIndex:0];
        [enc setBuffer:mtlBuf(cs) offset:mtlOff(cs) atIndex:1];
        [enc setBuffer:mtlBuf(ce) offset:mtlOff(ce) atIndex:2];
        [enc setBuffer:bt_buf offset:0 atIndex:3];
        [enc setBuffer:sc_buf offset:0 atIndex:4];
        [enc setBuffer:mtlBuf(states) offset:mtlOff(states) atIndex:5];
        [enc setBuffer:mtlBuf(status) offset:mtlOff(status) atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc setBytes:&stride_u64 length:sizeof(stride_u64) atIndex:8];
        if (can_fast) { [enc setBuffer:mtlBuf(wq) offset:mtlOff(wq) atIndex:9]; }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
    }
    return {states, status};
}

std::vector<torch::Tensor> encode_pass(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit) {
    return run_encode_mps(X, cstart, cend, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit, true);
}

std::vector<torch::Tensor> encode_pass_ref(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit) {
    return run_encode_mps(X, cstart, cend, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit, false);
}

torch::Tensor decode(
    torch::Tensor states, int64_t par0, int64_t is_q2,
    int64_t sc, int64_t delta, torch::Tensor fv) {
    TORCH_CHECK(states.is_mps() && states.dtype() == torch::kInt64 && states.dim() >= 1);
    auto st = states.contiguous();
    const int64_t n = st.size(-1);
    const uint64_t N_total = (uint64_t)st.numel();
    auto fv_cpu = fv.to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
    std::vector<int64_t> out_shape(st.sizes().begin(), st.sizes().end());
    out_shape.push_back(4);
    auto out = torch::empty(out_shape, torch::TensorOptions().dtype(torch::kUInt8).device(st.device()));

    SplitParams p{};
    for (int i = 0; i < 4; i++) {
        p.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFull);
        p.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFull);
    }
    p.n = (int32_t)n; p.is_q2 = (int32_t)is_q2; p.sc = (int32_t)sc; p.delta = (int32_t)delta; p.par0 = (int32_t)par0;

    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:g_dec_pipe];
        [enc setBuffer:mtlBuf(st) offset:mtlOff(st) atIndex:0];
        [enc setBuffer:mtlBuf(out) offset:mtlOff(out) atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc setBytes:&N_total length:sizeof(N_total) atIndex:3];
        const NSUInteger tg = 256;
        const NSUInteger grid = (NSUInteger)((N_total + tg - 1) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
    }
    return out;
}


std::vector<torch::Tensor> encode_ring_fast(
    torch::Tensor X, int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit, int64_t wrap_max, double early_tol) {
    TORCH_CHECK(X.is_mps() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4);
    TORCH_CHECK(K >= 1 && K <= 512 && wrap_max >= 10 && wrap_max <= 48);
    auto Xc = X.contiguous();
    auto fv_cpu = fv.to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
    const int32_t B = (int32_t)Xc.size(0);
    const int32_t n = (int32_t)Xc.size(1);
    const int32_t LG = (int32_t)(L - kS_c);
    const int32_t LB = (int32_t)(LG - kS_c);
    const int32_t R = 1 << kS_c;
    int32_t BUF = 2048;
    if (K <= 256) {
        const char* eb = std::getenv("FITQ_MPS_RING_BUF");
        int req = eb ? std::atoi(eb) : 768;
        if (req == 512 || req == 768 || req == 1024 || req == 2048) BUF = req;
        else BUF = 768;
    }

    SplitParams p{};
    for (int i = 0; i < 4; i++) {
        p.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFull);
        p.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFull);
    }
    p.maskL = (L == 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
    p.maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << LG) - 1u);
    p.maskB = (LB == 32) ? 0xFFFFFFFFu : ((1u << LB) - 1u);
    p.B = B; p.n = n; p.K = (int32_t)K; p.BUF = BUF;
    p.L = (int32_t)L; p.kS_c = (int32_t)kS_c; p.LG = LG; p.LB = LB; p.R = R;
    p.f_bits = (int32_t)f_bits; p.is_q2 = (int32_t)is_q2;
    p.sc = (int32_t)sc; p.delta = (int32_t)delta; p.par0 = (int32_t)par0;
    p.centre = (float)centre; p.unit = (float)unit;
    p.has_cend = 0;
    p.wrap_max = (int32_t)wrap_max;
    p.early_tol = (float)early_tol;
    const char* etm = std::getenv("FITQ_MPS_RING_TMUL");
    p.ring_tmul = etm ? (float)std::atof(etm) : 1.6f;
    const char* ejc = std::getenv("FITQ_MPS_RING_JCHUNK");
    p.ring_jchunk = ejc ? std::atoi(ejc) : 4;

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
    auto states = torch::empty({B, n}, opts_i64);
    auto status = torch::zeros({B}, opts_i32);
    auto dummy = torch::zeros({1}, opts_i32);
    auto wq = torch::zeros({1}, opts_i32);

    auto stream0 = at::mps::getCurrentMPSStream();
    id<MTLDevice> dev0 = stream0->device();
    const bool is_ultra = ([dev0 recommendedMaxWorkingSetSize] > (300ull << 30));
    const char* eg = std::getenv("FITQ_MPS_RING_GRID");
    const int32_t max_g = (eg && std::atoi(eg) > 0) ? std::atoi(eg) : 240;
    const int32_t grid = std::min<int32_t>(B, max_g);
    const uint64_t bt_need = (uint64_t)grid * (uint64_t)(n + wrap_max) * (uint64_t)K;
    const uint64_t stride_u64 = (uint64_t)(BUF + 2048 + 16);
    const uint64_t sc_need = (uint64_t)grid * stride_u64;

    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);
        id<MTLBuffer> bt_buf = nil;
        id<MTLBuffer> sc_buf = nil;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            const size_t bt_bytes = (size_t)bt_need * 4;
            const size_t sc_bytes = (size_t)sc_need * 8;
            if (!g_bt_buf || g_bt_cap < bt_bytes) {
                g_bt_buf = [dev newBufferWithLength:bt_bytes options:MTLResourceStorageModePrivate];
                g_bt_cap = bt_bytes;
            }
            if (!g_sc_buf || g_sc_cap < sc_bytes) {
                g_sc_buf = [dev newBufferWithLength:sc_bytes options:MTLResourceStorageModePrivate];
                g_sc_cap = sc_bytes;
            }
            bt_buf = g_bt_buf;
            sc_buf = g_sc_buf;
        }
        id<MTLComputePipelineState> pipe = is_q2 ? g_ring_q2_512_pipe : g_ring_q3_512_pipe;
        if (K <= 256) {
            if (BUF == 512) pipe = is_q2 ? g_ring_q2_256_512_pipe : g_ring_q3_256_512_pipe;
            else if (BUF == 768) pipe = is_q2 ? g_ring_q2_256_768_pipe : g_ring_q3_256_768_pipe;
            else if (BUF == 1024) pipe = is_q2 ? g_ring_q2_256_1024_pipe : g_ring_q3_256_1024_pipe;
        }
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:pipe];
        [enc setBuffer:mtlBuf(Xc) offset:mtlOff(Xc) atIndex:0];
        [enc setBuffer:mtlBuf(dummy) offset:mtlOff(dummy) atIndex:1];
        [enc setBuffer:mtlBuf(dummy) offset:mtlOff(dummy) atIndex:2];
        [enc setBuffer:bt_buf offset:0 atIndex:3];
        [enc setBuffer:sc_buf offset:0 atIndex:4];
        [enc setBuffer:mtlBuf(states) offset:mtlOff(states) atIndex:5];
        [enc setBuffer:mtlBuf(status) offset:mtlOff(status) atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc setBytes:&stride_u64 length:sizeof(stride_u64) atIndex:8];
        [enc setBuffer:mtlBuf(wq) offset:mtlOff(wq) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
    }
    return {states, status};
}

PYBIND11_MODULE(hx_pmsplit_mps, m) {
    m.def("set_metal_path", &set_metal_path);
    m.def("clear_workspace", &clear_workspace);
    m.def("encode_pass", &encode_pass);
    m.def("encode_pass_ref", &encode_pass_ref);
    m.def("encode_ring_fast", &encode_ring_fast);
    m.def("decode", &decode);
}
