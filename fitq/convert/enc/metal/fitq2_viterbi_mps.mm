// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Native Apple Silicon Metal PyTorch MPS bridge for FITQ 2.0-dev unified encoder & decoder
// (all 15 fq0p5..fq6 codes, cyclic multi-start starts in {1, 2, 4}, short rings).

#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr int32_t FITQ2_MAX_K = 2048;
constexpr int32_t FITQ2_MAX_CAND = 4096;
constexpr int32_t FITQ2_MAX_NSTEPS = 64;
constexpr size_t CAND_BYTES_PER_TILE = FITQ2_MAX_CAND * (sizeof(uint64_t) + 2 * sizeof(uint32_t)); // 65,536 B

enum Fitq2CoarseMode : int32_t {
    MODE_Q2       = 1,
    MODE_Q3       = 2,
    MODE_Q4       = 3,
    MODE_U4_V8    = 16,
    MODE_V16_TERN = 17,
    MODE_V16_LIN  = 19,
};

static inline bool is_valid_mode_v(int64_t mode, int64_t V) {
    if (V == 4)  return mode == MODE_Q2 || mode == MODE_Q3 || mode == MODE_Q4;
    if (V == 8)  return mode == MODE_U4_V8 || mode == MODE_Q2;
    if (V == 16) return mode == MODE_V16_TERN || mode == MODE_V16_LIN;
    return false;
}

struct Fitq2Cfg {
    int32_t mode;
    int32_t V;
    int32_t L;
    int32_t kS_c;
    int32_t f_bits;
    int32_t sc;
    int32_t delta;
    int32_t max_c;
    float centre;
    float unit;
};
static_assert(sizeof(Fitq2Cfg) == 40, "Fitq2Cfg size mismatch");

struct Fitq2PassParams {
    int32_t B;
    int32_t nsteps;
    int32_t K;
    int32_t roll_steps;
    int32_t scratch_stride;
    int32_t has_start;
    int32_t has_end;
    int32_t has_states_out;
    int32_t has_fine_out;
    int32_t has_overlap_out;
    int32_t has_mse_out;
    int32_t unroll_output;
    int32_t check_prev_status;
    Fitq2Cfg cfg;
};
static_assert(sizeof(Fitq2PassParams) == 92, "Fitq2PassParams size mismatch");

struct Fitq2MergeParams {
    int32_t B;
    int32_t nsteps;
    int32_t first_start;
    int32_t has_fine;
};
static_assert(sizeof(Fitq2MergeParams) == 16, "Fitq2MergeParams size mismatch");

struct Fitq2DecodeParams {
    uint64_t total;
    uint64_t nsteps;
    int32_t par0;
    Fitq2Cfg cfg;
    int32_t _pad;
};
static_assert(sizeof(Fitq2DecodeParams) == 64, "Fitq2DecodeParams size mismatch");

struct MetalWorkspace {
    id<MTLBuffer> g_cost = nil;   size_t g_cost_cap = 0;
    id<MTLBuffer> g_tag = nil;    size_t g_tag_cap = 0;
    id<MTLBuffer> gl = nil;       size_t gl_cap = 0;
    id<MTLBuffer> gp = nil;       size_t gp_cap = 0;
    id<MTLBuffer> cand = nil;     size_t cand_cap = 0;
    id<MTLBuffer> st_tmp = nil;   size_t st_tmp_cap = 0;
    id<MTLBuffer> fi_tmp = nil;   size_t fi_tmp_cap = 0;
    id<MTLBuffer> ov_tmp = nil;   size_t ov_tmp_cap = 0;
    id<MTLBuffer> mse_tmp = nil;  size_t mse_tmp_cap = 0;
    id<MTLBuffer> stat_tmp = nil; size_t stat_tmp_cap = 0;
    id<MTLBuffer> best_mse = nil; size_t best_mse_cap = 0;
};

static std::mutex g_mu;
static std::string g_metal_path;
static id<MTLComputePipelineState> g_pass_pipe = nil;
static id<MTLComputePipelineState> g_merge_pipe = nil;
static id<MTLComputePipelineState> g_dec_pipe = nil;
static MetalWorkspace g_ws;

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

// Match the strong workspace fields. ARC otherwise infers an autoreleasing parameter.
static void ensureBuf(id<MTLDevice> dev, id<MTLBuffer> __strong& buf, size_t& cap, size_t need) {
    if (need < 16u) need = 16u;
    if (!buf || cap < need) {
        buf = [dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
        TORCH_CHECK(buf != nil, "fitq2_enc_mps: failed to allocate Metal buffer of ", need, " bytes");
        cap = need;
    }
}

static void ensurePipelines(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_pass_pipe && g_merge_pipe && g_dec_pipe) return;
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_2;
    // Strict IEEE-754 safe math for deterministic tie-breaking, NaN/Inf detection, and CUDA bit-exactness.
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
        opts.fastMathEnabled = NO;
    }

    std::string src = readFile(g_metal_path);
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                           options:opts
                                             error:&err];
    TORCH_CHECK(lib != nil, "fitq2_viterbi.metal compile failed: ",
                err ? err.localizedDescription.UTF8String : "unknown");

    id<MTLFunction> f_pass  = [lib newFunctionWithName:@"fitq2_viterbi_pass_kernel"];
    id<MTLFunction> f_merge = [lib newFunctionWithName:@"fitq2_merge_best_kernel"];
    id<MTLFunction> f_dec   = [lib newFunctionWithName:@"fitq2_decode_kernel"];
    TORCH_CHECK(f_pass != nil && f_merge != nil && f_dec != nil,
                "Missing fitq2_viterbi Metal kernel function(s)");

    g_pass_pipe = [dev newComputePipelineStateWithFunction:f_pass error:&err];
    TORCH_CHECK(g_pass_pipe != nil, "fitq2_viterbi_pass pipeline failed: ",
                err ? err.localizedDescription.UTF8String : "unknown");
    g_merge_pipe = [dev newComputePipelineStateWithFunction:f_merge error:&err];
    TORCH_CHECK(g_merge_pipe != nil, "fitq2_merge_best pipeline failed: ",
                err ? err.localizedDescription.UTF8String : "unknown");
    g_dec_pipe = [dev newComputePipelineStateWithFunction:f_dec error:&err];
    TORCH_CHECK(g_dec_pipe != nil, "fitq2_decode pipeline failed: ",
                err ? err.localizedDescription.UTF8String : "unknown");
}

void set_metal_path(std::string path) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_metal_path = std::move(path);
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_ws = MetalWorkspace{};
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
    TORCH_CHECK(X.is_mps(), "fitq2_enc_mps.encode_tiles: X must be an MPS tensor");
    TORCH_CHECK(X.dtype() == torch::kFloat32, "fitq2_enc_mps.encode_tiles: X must be float32");
    TORCH_CHECK(X.dim() == 3, "fitq2_enc_mps.encode_tiles: X must be [B, nsteps, V]");
    X = X.contiguous();
    const int64_t B = X.size(0);
    const int64_t nsteps = X.size(1);
    TORCH_CHECK(X.size(2) == V, "fitq2_enc_mps.encode_tiles: X.size(2) != V");
    TORCH_CHECK(V == 4 || V == 8 || V == 16, "fitq2_enc_mps.encode_tiles: V must be 4, 8, or 16");
    TORCH_CHECK(is_valid_mode_v(mode, V), "fitq2_enc_mps.encode_tiles: invalid (mode, V) combination");
    TORCH_CHECK(nsteps >= 4 && nsteps <= FITQ2_MAX_NSTEPS && (nsteps % 4 == 0),
                "fitq2_enc_mps.encode_tiles: nsteps must be in 4..64 and a multiple of 4");
    TORCH_CHECK(K >= 1 && K <= FITQ2_MAX_K, "fitq2_enc_mps.encode_tiles: K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, "fitq2_enc_mps.encode_tiles: kS_c must be in 1..12");
    TORCH_CHECK(L >= kS_c && L <= 32, "fitq2_enc_mps.encode_tiles: L must be in kS_c..32");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, "fitq2_enc_mps.encode_tiles: f_bits must be in 0..4");
    TORCH_CHECK(max_c >= 0 && max_c <= 255 && !(V == 16 && max_c > 15),
                "fitq2_enc_mps.encode_tiles: max_c out of range for V");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4,
                "fitq2_enc_mps.encode_tiles: starts must be 1, 2, or 4");

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());

    at::Tensor best_states = torch::empty({B, nsteps}, opts_i64);
    at::Tensor best_stat = torch::zeros({B}, opts_i32);
    if (B == 0) {
        return {best_states, best_stat};
    }

    Fitq2Cfg cfg{};
    cfg.mode = (int32_t)mode;
    cfg.V = (int32_t)V;
    cfg.L = (int32_t)L;
    cfg.kS_c = (int32_t)kS_c;
    cfg.f_bits = (int32_t)f_bits;
    cfg.sc = (int32_t)sc;
    cfg.delta = (int32_t)delta;
    cfg.max_c = (int32_t)max_c;
    cfg.centre = (float)centre;
    cfg.unit = (float)unit;

    // Build distinct phase-aligned cyclic roll offsets (multiples of 4).
    int rolls[4] = {0, 0, 0, 0};
    int n_starts = 0;
    for (int s = 0; s < (int)starts; ++s) {
        int r = ((s * (int)nsteps) / (int)starts) & ~3;
        r %= (int)nsteps;
        bool dup = false;
        for (int j = 0; j < n_starts; ++j) if (rolls[j] == r) dup = true;
        if (!dup) rolls[n_starts++] = r;
    }
    if (n_starts == 0) { rolls[0] = 0; n_starts = 1; }

    const int64_t max_trans = K * (1LL << kS_c);
    // Keep the dispatch work limit even when the transition space is large.
    // Scratch now scales with retained candidates, not all K * 2^k symbols.
    const int64_t scratch_stride = std::min<int64_t>(max_trans, FITQ2_MAX_CAND);
    const int64_t span = L / kS_c;
    const int64_t checkpoints = (nsteps + span - 1) / span;
    const int64_t dispatch_cost =
        max_trans * 8 + nsteps * K * 6 + (int64_t)CAND_BYTES_PER_TILE + nsteps * 8 + 32;
    int64_t chunk = (512LL << 20) / std::max<int64_t>(1, dispatch_cost);
    if (chunk < 1) chunk = 1;
    if (chunk > B) chunk = B;

    const int32_t has_fine = (f_bits > 0) ? 1 : 0;

    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);

        id<MTLBuffer> b_gcost = nil, b_gtag = nil, b_gl = nil, b_gp = nil, b_cand = nil;
        id<MTLBuffer> b_st = nil, b_fi = nil, b_ov = nil, b_mse = nil, b_stat = nil, b_bmse = nil;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            ensureBuf(dev, g_ws.g_cost,   g_ws.g_cost_cap,   (size_t)chunk * (size_t)scratch_stride * sizeof(uint32_t));
            ensureBuf(dev, g_ws.g_tag,    g_ws.g_tag_cap,    (size_t)chunk * (size_t)scratch_stride * sizeof(uint32_t));
            ensureBuf(dev, g_ws.gl,       g_ws.gl_cap,       (size_t)chunk * (size_t)checkpoints * (size_t)K * sizeof(uint32_t));
            ensureBuf(dev, g_ws.gp,       g_ws.gp_cap,       (size_t)chunk * (size_t)(checkpoints + 1) * (size_t)K * sizeof(uint16_t));
            ensureBuf(dev, g_ws.cand,     g_ws.cand_cap,     (size_t)chunk * CAND_BYTES_PER_TILE);
            ensureBuf(dev, g_ws.st_tmp,   g_ws.st_tmp_cap,   (size_t)chunk * (size_t)nsteps * sizeof(uint32_t));
            ensureBuf(dev, g_ws.fi_tmp,   g_ws.fi_tmp_cap,   (size_t)chunk * (size_t)nsteps * sizeof(uint32_t));
            ensureBuf(dev, g_ws.ov_tmp,   g_ws.ov_tmp_cap,   (size_t)chunk * sizeof(uint32_t));
            ensureBuf(dev, g_ws.mse_tmp,  g_ws.mse_tmp_cap,  (size_t)chunk * sizeof(float));
            ensureBuf(dev, g_ws.stat_tmp, g_ws.stat_tmp_cap, (size_t)chunk * sizeof(int32_t));
            ensureBuf(dev, g_ws.best_mse, g_ws.best_mse_cap, (size_t)chunk * sizeof(float));
            b_gcost = g_ws.g_cost; b_gtag = g_ws.g_tag; b_gl = g_ws.gl; b_gp = g_ws.gp; b_cand = g_ws.cand;
            b_st = g_ws.st_tmp; b_fi = g_ws.fi_tmp; b_ov = g_ws.ov_tmp;
            b_mse = g_ws.mse_tmp; b_stat = g_ws.stat_tmp; b_bmse = g_ws.best_mse;
        }

        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        const size_t x_base_off = mtlOff(X);
        const size_t st_base_off = mtlOff(best_states);
        const size_t stat_base_off = mtlOff(best_stat);
        id<MTLBuffer> x_buf = mtlBuf(X);
        id<MTLBuffer> out_st_buf = mtlBuf(best_states);
        id<MTLBuffer> out_stat_buf = mtlBuf(best_stat);

        for (int64_t off = 0; off < B; off += chunk) {
            const int32_t bc = (int32_t)std::min<int64_t>(chunk, B - off);
            const size_t x_off = x_base_off + (size_t)off * (size_t)nsteps * (size_t)V * sizeof(float);
            const size_t out_st_off = st_base_off + (size_t)off * (size_t)nsteps * sizeof(int64_t);
            const size_t out_stat_off = stat_base_off + (size_t)off * sizeof(int32_t);

            for (int s = 0; s < n_starts; ++s) {
                const int32_t roll0 = rolls[s];
                const int32_t roll1 = (roll0 + (int32_t)nsteps / 2) % (int32_t)nsteps;

                // Pass 1: rolled by roll0 + nsteps/2, unconstrained; extract midpoint overlap group.
                Fitq2PassParams p1{};
                p1.B = bc; p1.nsteps = (int32_t)nsteps; p1.K = (int32_t)K;
                p1.roll_steps = roll1; p1.scratch_stride = (int32_t)scratch_stride;
                p1.has_start = 0; p1.has_end = 0;
                p1.has_states_out = 0; p1.has_fine_out = 0;
                p1.has_overlap_out = 1; p1.has_mse_out = 0; p1.unroll_output = 0;
                p1.check_prev_status = 0;
                p1.cfg = cfg;

                [enc setComputePipelineState:g_pass_pipe];
                [enc setBuffer:x_buf   offset:x_off atIndex:0];
                [enc setBuffer:b_ov    offset:0     atIndex:1];
                [enc setBuffer:b_ov    offset:0     atIndex:2];
                [enc setBuffer:b_gcost offset:0     atIndex:3];
                [enc setBuffer:b_gtag  offset:0     atIndex:4];
                [enc setBuffer:b_gl    offset:0     atIndex:5];
                [enc setBuffer:b_gp    offset:0     atIndex:6];
                [enc setBuffer:b_cand  offset:0     atIndex:7];
                [enc setBuffer:b_st    offset:0     atIndex:8];
                [enc setBuffer:b_fi    offset:0     atIndex:9];
                [enc setBuffer:b_ov    offset:0     atIndex:10];
                [enc setBuffer:b_mse   offset:0     atIndex:11];
                [enc setBuffer:b_stat  offset:0     atIndex:12];
                [enc setBytes:&p1 length:sizeof(p1) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bc, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Pass 2: rolled by roll0, constrained start = end = overlap, unrolled to canonical order.
                Fitq2PassParams p2{};
                p2.B = bc; p2.nsteps = (int32_t)nsteps; p2.K = (int32_t)K;
                p2.roll_steps = roll0; p2.scratch_stride = (int32_t)scratch_stride;
                p2.has_start = 1; p2.has_end = 1;
                p2.has_states_out = 1; p2.has_fine_out = has_fine;
                p2.has_overlap_out = 0; p2.has_mse_out = 1; p2.unroll_output = 1;
                p2.check_prev_status = 1;
                p2.cfg = cfg;

                [enc setComputePipelineState:g_pass_pipe];
                [enc setBuffer:x_buf   offset:x_off atIndex:0];
                [enc setBuffer:b_ov    offset:0     atIndex:1];
                [enc setBuffer:b_ov    offset:0     atIndex:2];
                [enc setBuffer:b_gcost offset:0     atIndex:3];
                [enc setBuffer:b_gtag  offset:0     atIndex:4];
                [enc setBuffer:b_gl    offset:0     atIndex:5];
                [enc setBuffer:b_gp    offset:0     atIndex:6];
                [enc setBuffer:b_cand  offset:0     atIndex:7];
                [enc setBuffer:b_st    offset:0     atIndex:8];
                [enc setBuffer:b_fi    offset:0     atIndex:9];
                [enc setBuffer:b_ov    offset:0     atIndex:10];
                [enc setBuffer:b_mse   offset:0     atIndex:11];
                [enc setBuffer:b_stat  offset:0     atIndex:12];
                [enc setBytes:&p2 length:sizeof(p2) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bc, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Merge minimum-MSE valid tail-biting tile across starts.
                Fitq2MergeParams mp{bc, (int32_t)nsteps, (s == 0) ? 1 : 0, has_fine};
                const NSUInteger tg = 256;
                const NSUInteger m_grid = (NSUInteger)((bc + 255) / 256);
                [enc setComputePipelineState:g_merge_pipe];
                [enc setBuffer:b_st         offset:0            atIndex:0];
                [enc setBuffer:b_fi         offset:0            atIndex:1];
                [enc setBuffer:b_mse        offset:0            atIndex:2];
                [enc setBuffer:b_stat       offset:0            atIndex:3];
                [enc setBuffer:out_st_buf   offset:out_st_off   atIndex:4];
                [enc setBuffer:b_bmse       offset:0            atIndex:5];
                [enc setBuffer:out_stat_buf offset:out_stat_off atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(m_grid, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
    }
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
    TORCH_CHECK(states.is_mps(), "fitq2_enc_mps.decode: states must be an MPS tensor");
    TORCH_CHECK(states.dtype() == torch::kInt64, "fitq2_enc_mps.decode: states must be int64");
    TORCH_CHECK(states.dim() >= 1, "fitq2_enc_mps.decode: states must have dim >= 1");
    TORCH_CHECK(V == 4 || V == 8 || V == 16, "fitq2_enc_mps.decode: V must be 4, 8, or 16");
    TORCH_CHECK(is_valid_mode_v(mode, V), "fitq2_enc_mps.decode: invalid (mode, V) combination");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, "fitq2_enc_mps.decode: f_bits must be in 0..4");
    states = states.contiguous();
    const int64_t nsteps = states.size(-1);
    const int64_t N_seq = states.numel() / std::max<int64_t>(1, nsteps);

    std::vector<int64_t> out_shape(states.sizes().begin(), states.sizes().end());
    out_shape.push_back(V);
    at::Tensor q_out = torch::empty(
        out_shape,
        torch::TensorOptions().dtype(torch::kUInt8).device(states.device())
    );
    if (states.numel() == 0) return q_out;

    Fitq2DecodeParams dp{};
    dp.total = (uint64_t)(N_seq * nsteps);
    dp.nsteps = (uint64_t)nsteps;
    dp.par0 = (int32_t)par0;
    dp.cfg.mode = (int32_t)mode;
    dp.cfg.V = (int32_t)V;
    dp.cfg.f_bits = (int32_t)f_bits;
    dp.cfg.sc = (int32_t)sc;
    dp.cfg.delta = (int32_t)delta;

    @autoreleasepool {
        auto stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        ensurePipelines(dev);
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        [enc setComputePipelineState:g_dec_pipe];
        [enc setBuffer:mtlBuf(states) offset:mtlOff(states) atIndex:0];
        [enc setBuffer:mtlBuf(q_out)  offset:mtlOff(q_out)  atIndex:1];
        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
        const NSUInteger tg = 256;
        const NSUInteger grid = (NSUInteger)((dp.total + tg - 1) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
    }
    return q_out;
}

} // namespace

PYBIND11_MODULE(fitq2_enc_mps, m) {
    m.def("set_metal_path", &set_metal_path);
    m.def("clear_workspace", &clear_workspace);
    m.def("encode_tiles", &encode_tiles,
          "FITQ 2.0-dev Apple Silicon Metal tail-biting Viterbi encoder with cyclic multi-start");
    m.def("decode", &decode, "FITQ 2.0-dev Apple Silicon Metal u8 decoder");
}
