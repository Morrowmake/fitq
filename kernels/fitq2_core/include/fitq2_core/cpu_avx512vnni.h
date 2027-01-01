// SPDX-License-Identifier: Apache-2.0
// Unified FITQ 2.0 Cascade Lake-X AVX-512 VNNI CPU backend (zero VBMI).
// Single source of truth in fitq2_core (uses fitq2_core/spec.h directly).
#pragma once

#include <cstdint>
#include "spec.h"

namespace fitq2_core::cpu {

static constexpr uint32_t kHashK0[4] = {hash_k0(0), hash_k0(1), hash_k0(2), hash_k0(3)};
static constexpr uint32_t kHashK1[4] = {hash_k1(0), hash_k1(1), hash_k1(2), hash_k1(3)};

// Runtime ISA check: true iff CPU supports AVX-512 F + DQ + BW + VL + VNNI + F16C.
bool has_avx512_vnni() noexcept;

// Single-tile 16x16 decode (256 u8 weights, row-major [16, 16]) via AVX-512 (no VBMI).
void decode_tile_avx512(int code, const uint32_t* tile_words, uint8_t out[256]);

// Band-group [r0, r1) (multiples of 128) matmul for input_major [K/16, N/16, W] tiles, 1 <= batch <= 4.
void matmul_a8_avx512_range(
    int code, const uint32_t* tiles_in_major, const float* s_row, float unit,
    int N, int K, int batch, int r0, int r1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum,
    const uint32_t* out_signs, int rot_out,
    int32_t* dot_u8_out, float* y_rot_out, float* y_out);

// Band-packed [N/16, K/16, W] repack + matmul (100% sequential 16-row strip stream for max DDR4 BW).
void repack_in_major_to_band128(int code, const uint32_t* tiles_in_major, uint32_t* tiles_band128, int N, int K);

void matmul_a8_avx512_band128_range(
    int code, const uint32_t* tiles_band128, const float* s_row, float unit,
    int N, int K, int batch, int r0, int r1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum,
    const uint32_t* out_signs, int rot_out, float* y_out);

// 16-row strip-granularity matmul on band128 layout: computes pre-FWHT rows [s0*16, s1*16) into y_rot [batch, N].
void matmul_a8_avx512_band128_strips(
    int code, const uint32_t* tiles_band128, const float* s_row, float unit,
    int N, int K, int batch, int s0, int s1,
    const int8_t* x_q, const float* x_scale, const int32_t* x_sum,
    float* y_rot_out);

void finalize_bands_avx512(
    const float* y_rot, float* y_out, int N, int batch,
    int rb0, int rb1, int rot_out, const uint32_t* out_signs);

void swiglu_and_quant_a8_avx512(
    const float* gu_out, int I, int batch, const uint32_t* dn_sign_in, int rot_in,
    int8_t* h_q, float* h_scale, int32_t* h_sum);

void quant_act_a8_avx512(
    const float* x, int K, int batch, const uint32_t* sign_in, int rot_in,
    int8_t* x_q, float* x_scale, int32_t* x_sum);

// Non-gated masked MoE: Fused band-128 finalize (FWHT-128 + out_signs) + output_mask + clamped Relu2Tanh + w2_sign_in + A8 quant.
void nongated_finalize_mask_relu2_quant_blk128_avx512(
    const float* y_rot_w1_tok, const uint32_t* out_signs_w1, const uint8_t* output_mask,
    int I, int kb0, int kb1, float clamp_scale, const uint32_t* w2_sign_in, int rot_in_w2,
    int8_t* h_q_tok, float* h_scale_tok, int32_t* h_sum_tok);

// Gated SwiGLU MoE: Fused band-128 gu finalize + SwiGLU + dn_sign_in + FWHT-128 + A8 quant.
void swiglu_finalize_quant_blk128_avx512(
    const float* y_rot_gu_tok, const uint32_t* out_signs_gu, int I, int kb0, int kb1,
    const uint32_t* dn_sign_in, int rot_in_dn,
    int8_t* h_q_tok, float* h_scale_tok, int32_t* h_sum_tok);

// Stateless time-weighted strip partitioner across mixed codes.
int strip_time_weight(int code, int batch) noexcept;
void partition_weighted_strips(
    const int* codes, int nb, int strips_per_exp, int batch,
    int tid, int nt, int& g0, int& g1) noexcept;

}  // namespace fitq2_core::cpu
