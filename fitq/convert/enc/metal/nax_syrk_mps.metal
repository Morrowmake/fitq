// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bot.dev Labs (contributed to FITQ)
// Metal 4 NAX tensor-unit lower-triangle SYRK (BF16 -> FP32) and lower-to-upper mirror
// for Apple Silicon (avoids FP32 input casts and upper-triangle FLOPs during Gram accumulation).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <int BM, int BN, int NSG>
inline void syrk_nax_impl(
    const device bfloat* X,
    device float* H,
    const device int* lut_r,
    const device int* lut_c,
    int T,
    int C,
    int accum,
    uint tg_id)
{
    const int bm = lut_r[tg_id] * BM;
    const int bn = lut_c[tg_id] * BN;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tX((device bfloat*)X, dextents<int32_t, 2>(C, T));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tH(H, dextents<int32_t, 2>(C, C));

    auto sliceA = tX.slice(bm, 0);
    auto sliceB = tX.slice(bn, 0);
    auto sliceOut = tH.slice(bn, bm);

    if (accum) {
        constexpr auto desc = matmul2d_descriptor(
            BM, BN, dynamic_length_v<int>,
            true, false, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<NSG>> op;
        op.run(sliceA, sliceB, sliceOut);
    } else {
        constexpr auto desc = matmul2d_descriptor(
            BM, BN, dynamic_length_v<int>,
            true, false, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<NSG>> op;
        op.run(sliceA, sliceB, sliceOut);
    }
}

kernel void syrk_nax_64x64(
    const device bfloat* X [[buffer(0)]],
    device float* H [[buffer(1)]],
    const device int* lut_r [[buffer(2)]],
    const device int* lut_c [[buffer(3)]],
    constant int& T [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& accum [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    syrk_nax_impl<64, 64, 4>(X, H, lut_r, lut_c, T, C, accum, tg_id);
}

kernel void syrk_nax_128x64(
    const device bfloat* X [[buffer(0)]],
    device float* H [[buffer(1)]],
    const device int* lut_r [[buffer(2)]],
    const device int* lut_c [[buffer(3)]],
    constant int& T [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& accum [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    syrk_nax_impl<128, 64, 4>(X, H, lut_r, lut_c, T, C, accum, tg_id);
}

// Mirror lower triangle H[b, r, c] (r > c) to upper triangle H[b, c, r] for [B, C, C] fp32 tensor.
kernel void mirror_lower_to_upper_3d(
    device float* H [[buffer(0)]],
    constant int& C [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int r = int(gid.y);
    int b = int(gid.z);
    if (r < C && c < r) {
        size_t base = size_t(b) * size_t(C) * size_t(C);
        H[base + size_t(c) * size_t(C) + size_t(r)] = H[base + size_t(r) * size_t(C) + size_t(c)];
    }
}
