// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bot.dev Labs (contributed to FITQ)
// Apple Silicon Metal fused 2-pass beam Viterbi encoder for FITQ 1.0 low-bit SyAv codes
// (t2: kS=8, t2p5: kS=10, t3: kS=12; L=32, V=4, K<=512, phase period 4, shared K_T2 constants).
// Strictly 0-bit exact to FITQ 1.0 CUDA syav_fused.cu / pmfast32.cu (safe IEEE-754 FMA).
#include <metal_stdlib>
using namespace metal;

constant uint32_t NBIN = 256u;
constant uint32_t NPB = 64u;
constant uint32_t NMAX = 64u;
constant float X_LIMIT = 1e15f;

constant uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};
constant uint8_t c_q0_val[100] = {
    0, 8, 16, 18, 24, 26, 32, 34, 36, 40, 42, 44, 48, 50, 52, 54, 56, 58, 60, 62,
    64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102,
    104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 142,
    144, 146, 148, 150, 152, 154, 156, 158, 160, 162, 164, 166, 168, 170, 172, 174, 176, 178, 180, 182,
    184, 186, 188, 190, 192, 194, 196, 198, 202, 204, 206, 210, 212, 214, 220, 222, 228, 230, 238, 246,
};
constant uint8_t c_q0_w[100] = {
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4,
    2, 2, 2, 4, 2, 2, 2, 4, 4, 2, 2, 4, 4, 2, 2, 4, 4, 4, 2, 4, 4, 4, 2, 4, 4,
    4, 4, 2, 4, 4, 4, 2, 4, 4, 4, 2, 2, 4, 4, 2, 2, 4, 4, 2, 2, 2, 4, 2, 2, 2,
    4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
};
constant uint8_t c_q1_val[200] = {
    0, 8, 9, 16, 17, 18, 24, 25, 26, 27, 32, 33, 34, 35, 36, 40, 41, 42, 43, 44,
    45, 48, 49, 50, 51, 52, 53, 54, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,
    168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
    188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 201, 202, 203, 204, 205, 206, 207, 210,
    211, 212, 213, 214, 215, 219, 220, 221, 222, 223, 228, 229, 230, 231, 237, 238, 239, 246, 247, 255,
};
constant uint8_t c_q1_w[200] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1,
    1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1,
    1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
};
constant uint8_t c_sym_idx[4][256] = {
    {0, 75, 92, 49, 68, 23, 42, 3, 16, 97, 58, 77, 32, 51, 8, 25, 44, 67, 86, 41, 60, 15, 34, 53, 9, 93, 50, 69, 24, 43, 62, 17, 36, 59, 78, 33, 52, 71, 26, 45, 4, 87, 42, 61, 80, 35, 54, 10, 28, 51, 70, 88, 44, 63, 18, 37, 1, 79, 94, 53, 72, 27, 46, 5, 20, 98, 62, 81, 36, 55, 11, 29, 48, 71, 89, 45, 64, 19, 38, 57, 12, 95, 54, 73, 28, 47, 66, 21, 40, 63, 82, 37, 56, 75, 30, 49, 6, 90, 46, 65, 84, 39, 58, 13, 32, 55, 74, 91, 48, 67, 22, 41, 2, 83, 96, 57, 76, 31, 50, 7, 24, 99, 66, 85, 40, 59, 14, 33, 0, 75, 92, 49, 68, 23, 42, 3, 16, 97, 58, 77, 32, 51, 8, 25, 44, 67, 86, 41, 60, 15, 34, 53, 9, 93, 50, 69, 24, 43, 62, 17, 36, 59, 78, 33, 52, 71, 26, 45, 4, 87, 42, 61, 80, 35, 54, 10, 28, 51, 70, 88, 44, 63, 18, 37, 1, 79, 94, 53, 72, 27, 46, 5, 20, 98, 62, 81, 36, 55, 11, 29, 48, 71, 89, 45, 64, 19, 38, 57, 12, 95, 54, 73, 28, 47, 66, 21, 40, 63, 82, 37, 56, 75, 30, 49, 6, 90, 46, 65, 84, 39, 58, 13, 32, 55, 74, 91, 48, 67, 22, 41, 2, 83, 96, 57, 76, 31, 50, 7, 24, 99, 66, 85, 40, 59, 14, 33},
    {0, 3, 8, 15, 24, 33, 42, 51, 1, 5, 11, 19, 28, 37, 46, 55, 2, 7, 14, 23, 32, 41, 50, 59, 4, 10, 18, 27, 36, 45, 54, 63, 6, 13, 22, 31, 40, 49, 58, 67, 9, 17, 26, 35, 44, 53, 62, 71, 12, 21, 30, 39, 48, 57, 66, 75, 16, 25, 34, 43, 52, 61, 70, 79, 20, 29, 38, 47, 56, 65, 74, 83, 24, 33, 42, 51, 60, 69, 78, 87, 28, 37, 46, 55, 64, 73, 82, 90, 32, 41, 50, 59, 68, 77, 86, 93, 36, 45, 54, 63, 72, 81, 89, 95, 40, 49, 58, 67, 76, 85, 92, 97, 44, 53, 62, 71, 80, 88, 94, 98, 48, 57, 66, 75, 84, 91, 96, 99, 0, 3, 8, 15, 24, 33, 42, 51, 1, 5, 11, 19, 28, 37, 46, 55, 2, 7, 14, 23, 32, 41, 50, 59, 4, 10, 18, 27, 36, 45, 54, 63, 6, 13, 22, 31, 40, 49, 58, 67, 9, 17, 26, 35, 44, 53, 62, 71, 12, 21, 30, 39, 48, 57, 66, 75, 16, 25, 34, 43, 52, 61, 70, 79, 20, 29, 38, 47, 56, 65, 74, 83, 24, 33, 42, 51, 60, 69, 78, 87, 28, 37, 46, 55, 64, 73, 82, 90, 32, 41, 50, 59, 68, 77, 86, 93, 36, 45, 54, 63, 72, 81, 89, 95, 40, 49, 58, 67, 76, 85, 92, 97, 44, 53, 62, 71, 80, 88, 94, 98, 48, 57, 66, 75, 84, 91, 96, 99},
    {0, 21, 54, 23, 56, 88, 58, 90, 1, 25, 58, 27, 60, 91, 62, 93, 2, 29, 62, 31, 64, 33, 66, 95, 4, 33, 66, 35, 68, 37, 70, 97, 6, 37, 8, 39, 72, 41, 74, 98, 9, 41, 11, 43, 76, 45, 78, 99, 12, 45, 14, 47, 80, 49, 82, 51, 16, 49, 18, 51, 84, 53, 86, 55, 20, 53, 22, 55, 24, 57, 89, 59, 24, 57, 26, 59, 28, 61, 92, 63, 28, 3, 30, 63, 32, 65, 94, 67, 32, 5, 34, 67, 36, 69, 96, 71, 36, 7, 38, 71, 40, 73, 42, 75, 40, 10, 42, 75, 44, 77, 46, 79, 44, 13, 46, 15, 48, 81, 50, 83, 48, 17, 50, 19, 52, 85, 54, 87, 0, 21, 54, 23, 56, 88, 58, 90, 1, 25, 58, 27, 60, 91, 62, 93, 2, 29, 62, 31, 64, 33, 66, 95, 4, 33, 66, 35, 68, 37, 70, 97, 6, 37, 8, 39, 72, 41, 74, 98, 9, 41, 11, 43, 76, 45, 78, 99, 12, 45, 14, 47, 80, 49, 82, 51, 16, 49, 18, 51, 84, 53, 86, 55, 20, 53, 22, 55, 24, 57, 89, 59, 24, 57, 26, 59, 28, 61, 92, 63, 28, 3, 30, 63, 32, 65, 94, 67, 32, 5, 34, 67, 36, 69, 96, 71, 36, 7, 38, 71, 40, 73, 42, 75, 40, 10, 42, 75, 44, 77, 46, 79, 44, 13, 46, 15, 48, 81, 50, 83, 48, 17, 50, 19, 52, 85, 54, 87},
    {0, 85, 50, 83, 48, 13, 46, 75, 40, 73, 38, 71, 36, 5, 94, 63, 28, 61, 26, 59, 24, 53, 86, 51, 16, 49, 14, 99, 76, 41, 74, 39, 6, 37, 66, 95, 64, 29, 62, 27, 1, 88, 54, 87, 52, 17, 50, 15, 44, 77, 42, 75, 40, 7, 96, 67, 32, 65, 30, 63, 28, 57, 89, 55, 20, 53, 18, 51, 80, 45, 78, 43, 9, 41, 8, 97, 68, 33, 66, 31, 2, 91, 58, 90, 56, 21, 54, 19, 48, 81, 46, 79, 44, 10, 42, 71, 36, 69, 34, 67, 32, 3, 92, 59, 24, 57, 22, 55, 84, 49, 82, 47, 12, 45, 11, 98, 72, 37, 70, 35, 4, 33, 62, 93, 60, 25, 58, 23, 0, 85, 50, 83, 48, 13, 46, 75, 40, 73, 38, 71, 36, 5, 94, 63, 28, 61, 26, 59, 24, 53, 86, 51, 16, 49, 14, 99, 76, 41, 74, 39, 6, 37, 66, 95, 64, 29, 62, 27, 1, 88, 54, 87, 52, 17, 50, 15, 44, 77, 42, 75, 40, 7, 96, 67, 32, 65, 30, 63, 28, 57, 89, 55, 20, 53, 18, 51, 80, 45, 78, 43, 9, 41, 8, 97, 68, 33, 66, 31, 2, 91, 58, 90, 56, 21, 54, 19, 48, 81, 46, 79, 44, 10, 42, 71, 36, 69, 34, 67, 32, 3, 92, 59, 24, 57, 22, 55, 84, 49, 82, 47, 12, 45, 11, 98, 72, 37, 70, 35, 4, 33, 62, 93, 60, 25, 58, 23},
};
constant uint8_t c_sym_rank[4][256] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 1, 2, 1, 1, 3, 1, 1, 1, 2, 1, 2, 3, 1, 1, 3, 2, 1, 2, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 3, 1, 3, 2, 1, 1, 2, 3, 1, 3, 1, 1, 1, 2, 1, 1, 3, 1, 3, 1, 2, 1, 2, 3, 1, 3, 1, 3, 1, 3, 1, 1, 3, 1, 1, 1, 3, 1, 3, 3, 1, 1, 3, 3, 1, 3, 1, 1, 1, 3, 1, 1, 3, 1, 3, 1, 3, 1, 3, 3, 1, 3},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 2, 2, 1, 1, 3, 3, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 2, 1, 3, 1, 3, 1, 2, 1, 2, 1, 3, 1, 3, 2, 2, 1, 2, 3, 3, 1, 3, 2, 1, 1, 2, 3, 1, 1, 3, 2, 1, 1, 2, 3, 1, 1, 3, 2, 1, 1, 2, 3, 1, 1, 3, 2, 1, 2, 2, 3, 1, 3, 3, 2, 1, 2, 1, 3, 1, 3, 1, 2, 1, 2, 1, 3, 1, 3, 1, 1, 1, 3, 1},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 3, 1, 2, 1, 2, 3, 3, 1, 1, 2, 2, 1, 1, 3, 3, 2, 1, 2, 1, 3, 1, 3, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 3, 1, 3, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 3, 1, 1, 1, 3, 1},
};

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

struct CloseKey {
    uint32_t c2, c1, u1, c0, u0, mj, gj;
    int32_t j;
};

inline uint32_t syav_word(uint32_t r1, uint32_t M1) {
    return (r1 & M1) * 0x11u + r1;
}

inline float t256m_sh(uint32_t r, uint32_t sh, float K256) {
    const uint32_t b = (sh == 0u) ? ((r & 0xFFu) << 8) :
                       (sh == 8u) ? (r & 0xFF00u) :
                       (sh == 16u) ? ((r >> 8) & 0xFF00u) : ((r >> 16) & 0xFF00u);
    return as_type<float>(0x4B000000u | b) - K256;
}

inline float err01m(uint32_t w, float x0, float x1, float K256, float u256) {
    const float d0 = fma(-t256m_sh(w, 0u, K256), u256, x0);
    const float e0 = fma(d0, d0, 0.0f);
    const float d1 = fma(-t256m_sh(w, 8u, K256), u256, x1);
    return fma(d1, d1, e0);
}

inline float err23m(uint32_t w, float e01, float x2, float x3, float K256, float u256) {
    const float d2 = fma(-t256m_sh(w, 16u, K256), u256, x2);
    const float e2 = fma(d2, d2, e01);
    const float d3 = fma(-t256m_sh(w, 24u, K256), u256, x3);
    return fma(d3, d3, e2);
}

inline float err3m(uint32_t w, float e012, float x3, float K256, float u256) {
    const float d3 = fma(-t256m_sh(w, 24u, K256), u256, x3);
    return fma(d3, d3, e012);
}

inline float err4m(uint32_t w, float x0, float x1, float x2, float x3, float K256, float u256) {
    const float e01 = err01m(w, x0, x1, K256, u256);
    return err23m(w, e01, x2, x3, K256, u256);
}

inline uint32_t ballot32(bool p) {
    return uint32_t(uint64_t(simd_ballot(p)));
}

inline uint32_t nth_bit32(uint32_t m, uint32_t k) {
    uint32_t pos = 0u;
    uint32_t c16 = popcount(m & 0xFFFFu);
    if (k >= c16) { k -= c16; m >>= 16; pos += 16u; }
    uint32_t c8 = popcount(m & 0xFFu);
    if (k >= c8) { k -= c8; m >>= 8; pos += 8u; }
    uint32_t c4 = popcount(m & 0xFu);
    if (k >= c4) { k -= c4; m >>= 4; pos += 4u; }
    uint32_t c2 = popcount(m & 0x3u);
    if (k >= c2) { k -= c2; m >>= 2; pos += 2u; }
    if (k >= (m & 1u)) { pos += 1u; }
    return pos;
}

inline int32_t hist_shift(uint32_t span) {
    if (span <= 256u) return 0;
    const int32_t bits = 32 - int32_t(clz(span - 1u));
    return (bits > 8) ? (bits - 8) : 0;
}

inline uint64_t shfl_xor_u64(uint64_t v, uint16_t mask) {
    uint32_t lo = simd_shuffle_xor(uint32_t(v), mask);
    uint32_t hi = simd_shuffle_xor(uint32_t(v >> 32), mask);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

inline uint64_t shfl_u64(uint64_t v, uint16_t src) {
    uint32_t lo = simd_shuffle(uint32_t(v), src);
    uint32_t hi = simd_shuffle(uint32_t(v >> 32), src);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

inline void warp_bitonic_step_u64(thread uint64_t& val, uint32_t lane, uint32_t j2, bool ascending) {
    const uint64_t other = shfl_xor_u64(val, uint16_t(j2));
    const bool take_min = (((lane & j2) == 0u) == ascending);
    val = take_min ? min(val, other) : max(val, other);
}

inline void warp_bitonic_sort64_u64(thread uint64_t& ka, thread uint64_t& kb, uint32_t lane) {
    for (uint32_t k2 = 2u; k2 <= 16u; k2 <<= 1) {
        const bool asc = ((lane & k2) == 0u);
        for (uint32_t j2 = k2 >> 1; j2 > 0u; j2 >>= 1) {
            warp_bitonic_step_u64(ka, lane, j2, asc);
            warp_bitonic_step_u64(kb, lane, j2, asc);
        }
    }
    for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, false);
    }
    const uint64_t lo = min(ka, kb);
    const uint64_t hi = max(ka, kb);
    ka = lo;
    kb = hi;
    for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, true);
    }
}

inline void warp_bitonic_sort128_u64(thread uint64_t& a, thread uint64_t& b, thread uint64_t& c, thread uint64_t& d, uint32_t lane) {
    warp_bitonic_sort64_u64(a, b, lane);
    warp_bitonic_sort64_u64(c, d, lane);
    uint64_t cr = shfl_u64(d, uint16_t(31u - lane));
    uint64_t dr = shfl_u64(c, uint16_t(31u - lane));
    {
        const uint64_t lo0 = min(a, cr), hi0 = max(a, cr);
        const uint64_t lo1 = min(b, dr), hi1 = max(b, dr);
        a = lo0; cr = hi0; b = lo1; dr = hi1;
    }
    {
        const uint64_t lo0 = min(a, b), hi0 = max(a, b);
        const uint64_t lo1 = min(cr, dr), hi1 = max(cr, dr);
        a = lo0; b = hi0; cr = lo1; dr = hi1;
    }
    for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
        warp_bitonic_step_u64(a, lane, j2, true);
        warp_bitonic_step_u64(b, lane, j2, true);
        warp_bitonic_step_u64(cr, lane, j2, true);
        warp_bitonic_step_u64(dr, lane, j2, true);
    }
    c = cr;
    d = dr;
}

inline void warp_bitonic_sort128_q0_u64(thread uint64_t& a, thread uint64_t& b, thread uint64_t& c, thread uint64_t& d, uint32_t lane) {
    const uint16_t nxt = uint16_t((lane + 1u) & 31u);
    const uint64_t ar = shfl_u64(a, nxt);
    const uint64_t br = shfl_u64(b, nxt);
    const uint64_t cr = shfl_u64(c, nxt);
    const uint64_t dr = shfl_u64(d, nxt);
    const uint64_t na = (lane < 31u) ? ar : br;
    const uint64_t nb = (lane < 31u) ? br : cr;
    const uint64_t nc = (lane < 31u) ? cr : dr;
    const uint64_t nd = (lane < 31u) ? dr : d;
    const uint32_t ra = ballot32(a < na), fa = ballot32(a > na);
    const uint32_t rb = ballot32(b < nb), fb = ballot32(b > nb);
    const uint32_t rc = ballot32(c < nc), fc = ballot32(c > nc);
    const uint32_t rd = ballot32(d < nd), fd = ballot32(d > nd);
    int32_t first_r = 128;
    if (ra) first_r = int32_t(ctz(ra));
    else if (rb) first_r = 32 + int32_t(ctz(rb));
    else if (rc) first_r = 64 + int32_t(ctz(rc));
    else if (rd) first_r = 96 + int32_t(ctz(rd));
    int32_t last_f = -1;
    if (fd) last_f = 96 + (31 - int32_t(clz(fd)));
    else if (fc) last_f = 64 + (31 - int32_t(clz(fc)));
    else if (fb) last_f = 32 + (31 - int32_t(clz(fb)));
    else if (fa) last_f = 31 - int32_t(clz(fa));
    if (last_f < first_r) {
        uint64_t lo0 = min(a, c), hi0 = max(a, c);
        uint64_t lo1 = min(b, d), hi1 = max(b, d);
        a = lo0; c = hi0; b = lo1; d = hi1;
        lo0 = min(a, b); hi0 = max(a, b);
        lo1 = min(c, d); hi1 = max(c, d);
        a = lo0; b = hi0; c = lo1; d = hi1;
        for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
            warp_bitonic_step_u64(a, lane, j2, true);
            warp_bitonic_step_u64(b, lane, j2, true);
            warp_bitonic_step_u64(c, lane, j2, true);
            warp_bitonic_step_u64(d, lane, j2, true);
        }
    } else {
        warp_bitonic_sort128_u64(a, b, c, d, lane);
    }
}

inline bool close_better(CloseKey a, CloseKey b) {
    if (a.c2 != b.c2) return a.c2 < b.c2;
    if (a.c1 != b.c1) return a.c1 < b.c1;
    if (a.u1 != b.u1) return a.u1 < b.u1;
    if (a.c0 != b.c0) return a.c0 < b.c0;
    if (a.u0 != b.u0) return a.u0 < b.u0;
    if (a.mj != b.mj) return a.mj < b.mj;
    return a.gj < b.gj;
}

inline CloseKey warp_reduce_close(CloseKey best) {
    for (uint16_t off = 16; off > 0; off >>= 1) {
        CloseKey o;
        o.c2 = simd_shuffle_xor(best.c2, off);
        o.c1 = simd_shuffle_xor(best.c1, off);
        o.u1 = simd_shuffle_xor(best.u1, off);
        o.c0 = simd_shuffle_xor(best.c0, off);
        o.u0 = simd_shuffle_xor(best.u0, off);
        o.mj = simd_shuffle_xor(best.mj, off);
        o.gj = simd_shuffle_xor(best.gj, off);
        o.j  = simd_shuffle_xor(best.j,  off);
        if (close_better(o, best)) best = o;
    }
    return best;
}

inline uint64_t warp_min_u64(uint64_t v) {
    for (uint16_t off = 16; off > 0; off >>= 1) {
        v = min(v, shfl_xor_u64(v, off));
    }
    return v;
}

inline uint64_t eval_q0_fn(int32_t idx, float x0, float K256, float u256, threadgroup atomic_int* hist) {
    if (idx >= 100) return 0xFFFFFFFFFFFFFFFFul;
    const uint32_t q = uint32_t(c_q0_val[idx]);
    const float d0 = fma(-t256m_sh(q, 0u, K256), u256, x0);
    const float e0 = fma(d0, d0, 0.0f);
    atomic_store_explicit(&hist[128 + idx], as_type<int32_t>(e0), memory_order_relaxed);
    return (uint64_t(as_type<uint32_t>(e0)) << 8) | uint64_t(uint32_t(idx));
}

inline int32_t scan_q0_chunk(uint64_t kv, int32_t base_acc, threadgroup atomic_int* hist) {
    const int32_t idx = (uint32_t(kv >> 32) != 0xFFFFFFFFu) ? int32_t(kv & 0xFFul) : -1;
    const int32_t w = (idx >= 0) ? int32_t(c_q0_w[idx]) : 0;
    const int32_t inc = simd_prefix_inclusive_sum(w);
    if (idx >= 0) atomic_store_explicit(&hist[idx], base_acc + (inc - w), memory_order_relaxed);
    return base_acc + simd_shuffle(inc, 31);
}

inline void emit_pair_fn(bool ha, float ca, uint32_t ua, bool hb, float cb, uint32_t ub,
                         uint32_t lane, uint32_t below, int32_t BUF,
                         threadgroup atomic_int* cnt_p, threadgroup uint64_t* buf) {
    const uint32_t ma = ballot32(ha);
    const uint32_t mb = ballot32(hb);
    if (!(ma | mb)) return;
    const int32_t pa = int32_t(popcount(ma)), pb = int32_t(popcount(mb));
    int32_t base_idx = 0;
    if (lane == 0u) base_idx = atomic_fetch_add_explicit(cnt_p, pa + pb, memory_order_relaxed);
    base_idx = simd_shuffle(base_idx, 0);
    if (ha) {
        const int32_t idx = base_idx + int32_t(popcount(ma & below));
        if (idx < BUF) buf[idx] = (uint64_t(as_type<uint32_t>(ca)) << 32) | uint64_t(ua);
    }
    if (hb) {
        const int32_t idx = base_idx + pa + int32_t(popcount(mb & below));
        if (idx < BUF) buf[idx] = (uint64_t(as_type<uint32_t>(cb)) << 32) | uint64_t(ub);
    }
}

inline void scan_hist256(threadgroup atomic_int* h, int32_t need, uint32_t lane,
                         thread int32_t& out_eb, thread int32_t& out_prev, thread int32_t& out_meb) {
    int32_t acc = 0, ebl = int32_t(NBIN) - 1, prev = 0, meb = 0;
    for (uint32_t b0 = 0u; b0 < NBIN; b0 += 32u) {
        const int32_t hv = atomic_load_explicit(&h[b0 + lane], memory_order_relaxed);
        const int32_t inc = simd_prefix_inclusive_sum(hv);
        const uint32_t hb = ballot32(acc + inc >= need);
        if (hb) {
            const uint32_t lhit = ctz(hb);
            ebl = int32_t(b0 + lhit);
            prev = acc + simd_shuffle(inc - hv, uint16_t(lhit));
            meb = simd_shuffle(hv, uint16_t(lhit));
            break;
        }
        acc += simd_shuffle(inc, 31);
    }
    out_eb = ebl;
    out_prev = prev;
    out_meb = meb;
}

template <int KS, int NT, int CAP>
struct SyAvTG {
    enum : int {
        KM = 512,
        BUF = (KS == 12) ? 2048 : 1024,
        HS = (KS == 12) ? 1024 : 1024,
        NW = NT / 32,
        LG = 32 - KS,
        LB = LG - KS,
        H_BITS = KS - 8,
        N_HI_SYM = 1 << H_BITS,
        R_PER_CH = 32 >> H_BITS,
        N_CH = 256 / R_PER_CH,
        CL_BITS = 16 - KS,
        N_CL = 1 << CL_BITS,
        TIER_BITS = (KS == 12) ? 4 : ((KS == 10) ? 3 : 0),
        N_TIERS = 1 << TIER_BITS,
        N_PERM_BINS = N_CL << TIER_BITS,
        HB = 9,
        HHB = (HS == 1024) ? 10 : 9,
        RMAX = (BUF + NT - 1) / NT,
        RB = (KM + NT - 1) / NT,
        N_CLOSE = (KS == 8) ? 3 : ((KS == 10) ? 2 : 1)
    };
    enum : uint32_t {
        MASK_G = (1u << LG) - 1u,
        MASK_B = (1u << LB) - 1u,
        SYM_MASK = (1u << KS) - 1u,
        CL_MASK = (1u << CL_BITS) - 1u
    };

    float e0s[256];
    float e0lb_chunk[128];
    uint8_t ro[256];
    atomic_uint dm_u[3];
    int32_t cl_off[17];
    float dm1, dm2, dm3, em0;
    float emin0123, Mmin, T, D;
    float base, T_lo, T_hi, rho, cal, Mspan;
    int32_t Kcur, eb, prev_acc, m_eb, besti, o_state, fail, tile_b, early_done;
    atomic_int cnt, next, ndrop, ecur, nsup, flag, bad_nf;
    atomic_uint umin, umax, umin_sel, umax_sel, anc_min, anc_max;
    uint32_t ub;
    uint64_t cut;

    uint32_t bG[KM];
    float bM[KM];
    uint64_t buf[BUF];
    uint16_t perm_a[KM];
    enum : int {
        LST_N = NW * CAP + (NW * CAP + 1) / 2,
        EV_N  = 256 + LST_N,
        DD_N  = (BUF / 2) + HS,
        S1_N  = (EV_N > DD_N) ? EV_N : DD_N,
        SCR_N = (S1_N > 768) ? S1_N : 768
    };
    uint32_t scratch[SCR_N];
};

template <int KS, int NT, int CAP>
inline void run_predict_T_fn(
    threadgroup SyAvTG<KS, NT, CAP>& S,
    constant SyAvFusedParams& a,
    bool is_free0, int32_t Kcur, float ptarget, int32_t ph,
    int32_t cbits, uint32_t cmask, uint32_t cval,
    float x0, float x1, float x2, float x3,
    float dm1, float dm2, float dm3,
    uint32_t tid, uint32_t lane, uint32_t wid
) {
    using TG = SyAvTG<KS, NT, CAP>;
    const float QINF = as_type<float>(0x7F800000u);
    threadgroup atomic_int* hist_p = reinterpret_cast<threadgroup atomic_int*>(&S.scratch[256]);
    threadgroup atomic_int* H0 = &hist_p[0];
    threadgroup atomic_int* H1 = &hist_p[64];
    threadgroup atomic_int* H2 = &hist_p[128];
    threadgroup atomic_int* H3 = &hist_p[192];
    threadgroup atomic_int* HM = reinterpret_cast<threadgroup atomic_int*>(&S.scratch[512]);
    threadgroup float* H01 = reinterpret_cast<threadgroup float*>(&S.scratch[576]);
    threadgroup float* H23 = reinterpret_cast<threadgroup float*>(&S.scratch[640]);
    threadgroup float* P   = reinterpret_cast<threadgroup float*>(&S.scratch[704]);

    const float em0 = S.em0;
    const float em1 = dm1 * dm1, em2 = dm2 * dm2, em3 = dm3 * dm3;
    const float Mmin_p = is_free0 ? 0.0f : S.Mmin;
    const float r_eff = is_free0 ? float(1u << TG::LG) : float(1u << KS);
    const float thr = ptarget * (4294967296.0f / r_eff);

    for (int32_t tries = 0; tries < 12; tries++) {
        const float D = fmax(S.D, 1e-12f);
        const float inv = float(NPB) / D;
        if (!(inv < QINF)) {
            if (tid == 0u) {
                S.T = (S.T_hi < QINF) ? S.T_hi : QINF;
                if (S.T_hi < QINF) S.fail = 1;
                atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }
        for (int32_t i = int32_t(tid); i < 256; i += NT) atomic_store_explicit(&hist_p[i], 0, memory_order_relaxed);
        if (tid < 64u) atomic_store_explicit(&HM[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cbits == 0) {
            if (tid < 100u) {
                const uint32_t q = uint32_t(c_q0_val[tid]);
                const float d = fma(-t256m_sh(q, 0u, a.K256), a.u256, x0);
                const float fa = (fma(d, d, 0.0f) - em0) * inv;
                if (fa < float(NPB)) {
                    const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                    atomic_fetch_add_explicit(&H0[bi], int32_t(c_q0_w[tid]), memory_order_relaxed);
                }
            }
        } else {
            for (int32_t i = int32_t(tid); i < 256; i += NT) {
                if ((uint32_t(i) & cmask) == cval) {
                    const int32_t idx = int32_t(c_sym_idx[ph][i]);
                    const uint32_t q = uint32_t(c_q0_val[idx]);
                    const float d = fma(-t256m_sh(q, 0u, a.K256), a.u256, x0);
                    const float fa = (fma(d, d, 0.0f) - em0) * inv;
                    if (fa < float(NPB)) {
                        const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                        atomic_fetch_add_explicit(&H0[bi], 1, memory_order_relaxed);
                    }
                }
            }
        }
        for (int32_t i = int32_t(tid); i < 600; i += NT) {
            const int32_t v = (i < 200) ? 1 : ((i < 400) ? 2 : 3);
            const int32_t ii = i - (v - 1) * 200;
            const uint32_t q = uint32_t(c_q1_val[ii]);
            const float xv = (v == 1) ? x1 : ((v == 2) ? x2 : x3);
            const float emv = (v == 1) ? em1 : ((v == 2) ? em2 : em3);
            const float d = fma(-t256m_sh(q, 0u, a.K256), a.u256, xv);
            const float fa = (fma(d, d, 0.0f) - emv) * inv;
            if (fa < float(NPB)) {
                const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                atomic_fetch_add_explicit(&hist_p[v * 64 + bi], int32_t(c_q1_w[ii]), memory_order_relaxed);
            }
        }
        if (is_free0) {
            if (tid == 0u) atomic_store_explicit(&HM[0], 1, memory_order_relaxed);
        } else {
            for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                const float fa = (S.bM[j] - Mmin_p) * inv;
                if (fa < float(NPB)) {
                    const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                    atomic_fetch_add_explicit(&HM[bi], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t idx = int32_t(tid); idx < 512; idx += NT) {
            const int32_t pr = idx >> 8;
            const int32_t ko = (idx >> 2) & 63;
            const int32_t sub = idx & 3;
            threadgroup atomic_int* A = pr ? H2 : H0;
            threadgroup atomic_int* Bm = pr ? H3 : H1;
            float sv = 0.0f;
            for (int32_t ai = sub; ai <= ko; ai += 4) {
                sv += float(atomic_load_explicit(&A[ai], memory_order_relaxed)) *
                      float(atomic_load_explicit(&Bm[ko - ai], memory_order_relaxed));
            }
            sv += simd_shuffle_xor(sv, 1);
            sv += simd_shuffle_xor(sv, 2);
            if (sub == 0) (pr ? H23 : H01)[ko] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_free0) {
            if (tid < 64u) P[tid] = H01[tid];
        } else {
            for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
                const int32_t ko = idx >> 2;
                const int32_t sub = idx & 3;
                float sv = 0.0f;
                for (int32_t ai = sub; ai <= ko; ai += 4) {
                    sv += float(atomic_load_explicit(&HM[ai], memory_order_relaxed)) * H01[ko - ai];
                }
                sv += simd_shuffle_xor(sv, 1);
                sv += simd_shuffle_xor(sv, 2);
                if (sub == 0) P[ko] = sv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (wid == 0u) {
            float qa = 0.0f;
            for (uint32_t ai = 0u; ai <= lane; ai++) qa += P[ai] * H23[lane - ai];
            const float ia = simd_prefix_inclusive_sum(qa);
            uint32_t hb = ballot32(ia >= thr);
            int32_t k = int32_t(NPB);
            if (hb) {
                k = int32_t(ctz(hb));
            } else {
                float qb = 0.0f;
                for (uint32_t ai = 0u; ai <= lane + 32u; ai++) qb += P[ai] * H23[lane + 32u - ai];
                const float ta = simd_shuffle(ia, 31);
                const float ib = simd_prefix_inclusive_sum(qb);
                hb = ballot32(ta + ib >= thr);
                if (hb) k = 32 + int32_t(ctz(hb));
            }
            if (lane == 0u) {
                const float d = D / float(NPB);
                if (k >= int32_t(NPB) && tries < 11) {
                    S.D = D * 8.0f;
                    atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                } else if (k < 28 && tries < 11) {
                    S.D = (k < 2) ? (D * 0.125f) : (float(k + 3) * d * 1.25f);
                    atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                } else if (k >= int32_t(NPB) && S.T_hi >= QINF) {
                    S.T = QINF;
                    atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                } else {
                    const float base_v = S.base;
                    float Tv = (k >= int32_t(NPB)) ? S.T_hi : (base_v + (float(k) + 1.5f) * d);
                    const float T_lo = S.T_lo, T_hi = S.T_hi;
                    if (T_lo >= 0.0f && !(Tv > T_lo)) {
                        if (T_hi < QINF) {
                            const uint32_t ulo = as_type<uint32_t>(T_lo), uhi = as_type<uint32_t>(T_hi);
                            Tv = (ulo + 1u < uhi) ? as_type<float>(ulo + ((uhi - ulo) >> 1)) : T_lo;
                        } else {
                            Tv = base_v + (T_lo - base_v) * 1.25f;
                            if (!(Tv > T_lo)) Tv = as_type<float>(as_type<uint32_t>(T_lo) + 1u);
                        }
                    }
                    if (T_hi < QINF && !(Tv < T_hi)) {
                        if (T_lo >= 0.0f) {
                            const uint32_t ulo = as_type<uint32_t>(T_lo), uhi = as_type<uint32_t>(T_hi);
                            Tv = (ulo + 1u < uhi) ? as_type<float>(ulo + ((uhi - ulo) >> 1)) : T_hi;
                        } else {
                            Tv = base_v + (T_hi - base_v) * 0.85f;
                        }
                    }
                    if ((T_lo >= 0.0f && !(Tv > T_lo)) || !(Tv < T_hi)) S.fail = 1;
                    S.T = Tv;
                    S.D = (k < int32_t(NPB)) ? (float(k + 3) * d * 1.25f) : D;
                    atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&S.flag, memory_order_relaxed) == 0) break;
    }
}

template <int KS, int NT, int CAP>
inline uint32_t hit_u_fn(threadgroup SyAvTG<KS, NT, CAP>& S, bool is_free0, uint32_t low) {
    using TG = SyAvTG<KS, NT, CAP>;
    if (KS >= 10) return low & TG::MASK_G;
    if (is_free0) return low;
    return ((S.bG[low >> uint32_t(KS)] & TG::MASK_B) << uint32_t(KS)) | (low & TG::SYM_MASK);
}

template <int KS, int NT, int CAP>
inline bool run_select_beam_fn(
    threadgroup SyAvTG<KS, NT, CAP>& S,
    bool is_free0, int32_t cnt, int32_t nu, int32_t K, int32_t anc_mode,
    device uint32_t* dst_ptr, device const uint32_t* src_anc,
    uint32_t tid, uint32_t lane, uint32_t wid, uint32_t below
) {
    using TG = SyAvTG<KS, NT, CAP>;
    threadgroup atomic_int* hist_p = reinterpret_cast<threadgroup atomic_int*>(&S.scratch[0]);
    threadgroup uint64_t* edge_b = reinterpret_cast<threadgroup uint64_t*>(&S.scratch[256]);
    const bool all = (nu <= K);

    uint32_t edge_lo = 0u;
    int32_t sh = 0;
    uint64_t cut = 0xFFFFFFFFFFFFFFFFul;

    if (!all) {
        for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) atomic_store_explicit(&hist_p[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        edge_lo = atomic_load_explicit(&S.umin, memory_order_relaxed);
        const uint32_t umax = atomic_load_explicit(&S.umax, memory_order_relaxed);
        int32_t need = K;
        int32_t m_eb = nu;

        if (umax > edge_lo) {
            sh = hist_shift(umax - edge_lo + 1u);
            for (;;) {
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint64_t kv = S.buf[i];
                    if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                        const uint32_t uc = uint32_t(kv >> 32);
                        if (uc >= edge_lo && ((uc - edge_lo) >> uint32_t(sh)) < NBIN) {
                            atomic_fetch_add_explicit(&hist_p[(uc - edge_lo) >> uint32_t(sh)], 1, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0u) {
                    int32_t ebl, prev, meb;
                    scan_hist256(hist_p, need, lane, ebl, prev, meb);
                    if (lane == 0u) {
                        S.eb = ebl; S.prev_acc = prev; S.m_eb = meb;
                        atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t eb = uint32_t(S.eb);
                m_eb = S.m_eb;
                need -= S.prev_acc;
                edge_lo += eb << uint32_t(sh);
                if (m_eb == need || m_eb <= 64 || sh == 0) break;
                sh = (sh > 8) ? (sh - 8) : 0;
                for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) {
                    atomic_store_explicit(&hist_p[i], 0, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            sh = 0;
        }

        if (m_eb > need) {
            if (m_eb <= 64) {
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint64_t kv = S.buf[i];
                    if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                        const uint32_t uc = uint32_t(kv >> 32);
                        if (uc >= edge_lo && ((uc - edge_lo) >> uint32_t(sh)) == 0u) {
                            const int32_t pos = atomic_fetch_add_explicit(&S.ecur, 1, memory_order_relaxed);
                            edge_b[pos] = (kv & 0xFFFFFFFF00000000ul) | uint64_t(hit_u_fn(S, is_free0, uint32_t(kv)));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0u) {
                    uint64_t ka = (int32_t(lane) < m_eb) ? edge_b[lane] : 0xFFFFFFFFFFFFFFFFul;
                    uint64_t kb = (int32_t(lane) + 32 < m_eb) ? edge_b[lane + 32u] : 0xFFFFFFFFFFFFFFFFul;
                    warp_bitonic_sort64_u64(ka, kb, lane);
                    const int32_t ri = need - 1;
                    const uint64_t v = (ri < 32) ? shfl_u64(ka, uint16_t(ri)) : shfl_u64(kb, uint16_t(ri - 32));
                    if (lane == 0u) S.cut = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cut = S.cut;
            } else {
                uint32_t u_lo = 0u;
                int32_t u_sh = (TG::LG > 16) ? 16 : 8;
                for (;;) {
                    for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) {
                        atomic_store_explicit(&hist_p[i], 0, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                        const uint64_t kv = S.buf[i];
                        if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                            const uint32_t uc = uint32_t(kv >> 32);
                            if (uc == edge_lo) {
                                const uint32_t uv = hit_u_fn(S, is_free0, uint32_t(kv));
                                if (uv >= u_lo && ((uv - u_lo) >> uint32_t(u_sh)) < NBIN) {
                                    atomic_fetch_add_explicit(&hist_p[(uv - u_lo) >> uint32_t(u_sh)], 1, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0u) {
                        int32_t ebl, prev, meb;
                        scan_hist256(hist_p, need, lane, ebl, prev, meb);
                        if (lane == 0u) {
                            S.eb = ebl; S.prev_acc = prev; S.m_eb = meb;
                            atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint32_t eb = uint32_t(S.eb);
                    m_eb = S.m_eb;
                    need -= S.prev_acc;
                    u_lo += eb << uint32_t(u_sh);
                    if (m_eb == need || m_eb <= 64 || u_sh == 0) break;
                    u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
                }
                if (m_eb == need) {
                    cut = (uint64_t(edge_lo) << 32) | uint64_t(u_lo + ((1u << uint32_t(u_sh)) - 1u));
                } else {
                    for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                        const uint64_t kv = S.buf[i];
                        if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                            const uint32_t uc = uint32_t(kv >> 32);
                            if (uc == edge_lo) {
                                const uint32_t uv = hit_u_fn(S, is_free0, uint32_t(kv));
                                if (uv >= u_lo && ((uv - u_lo) >> uint32_t(u_sh)) == 0u) {
                                    const int32_t pos = atomic_fetch_add_explicit(&S.ecur, 1, memory_order_relaxed);
                                    edge_b[pos] = (uint64_t(edge_lo) << 32) | uint64_t(uv);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0u) {
                        uint64_t ka = (int32_t(lane) < m_eb) ? edge_b[lane] : 0xFFFFFFFFFFFFFFFFul;
                        uint64_t kb = (int32_t(lane) + 32 < m_eb) ? edge_b[lane + 32u] : 0xFFFFFFFFFFFFFFFFul;
                        warp_bitonic_sort64_u64(ka, kb, lane);
                        const int32_t ri = need - 1;
                        const uint64_t v = (ri < 32) ? shfl_u64(ka, uint16_t(ri)) : shfl_u64(kb, uint16_t(ri - 32));
                        if (lane == 0u) S.cut = v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cut = S.cut;
                }
            }
        }
    }

    uint32_t l_anc_min = 0xFFFFFFFFu, l_anc_max = 0u;
    if (KS >= 10) {
        if (tid == 0u) {
            atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
            atomic_store_explicit(&S.umin_sel, 0x7F800000u, memory_order_relaxed);
            atomic_store_explicit(&S.umax_sel, 0u, memory_order_relaxed);
            if (anc_mode == 3) {
                atomic_store_explicit(&S.anc_min, 0xFFFFFFFFu, memory_order_relaxed);
                atomic_store_explicit(&S.anc_max, 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t l_min = 0x7F800000u, l_max = 0u;
        for (int32_t r = 0; r < TG::RMAX; r++) {
            const int32_t i = r * NT + int32_t(tid);
            bool sel = false;
            uint32_t uc = 0u, low = 0u, uv = 0u;
            if (i < cnt) {
                const uint64_t kv = S.buf[i];
                uc = uint32_t(kv >> 32);
                if (uc != 0xFFFFFFFFu) {
                    low = uint32_t(kv);
                    uv = low & TG::MASK_G;
                    sel = true;
                    if (!all && uc >= edge_lo) {
                        sel = (((uc - edge_lo) >> uint32_t(sh)) == 0u) &&
                              (((uint64_t(uc) << 32) | uint64_t(uv)) <= cut);
                    }
                }
            }
            const uint32_t bb = ballot32(sel);
            if (bb) {
                int32_t bw = 0;
                if (lane == 0u) bw = atomic_fetch_add_explicit(&S.ecur, int32_t(popcount(bb)), memory_order_relaxed);
                bw = simd_shuffle(bw, 0);
                if (sel) {
                    l_min = min(l_min, uc);
                    l_max = max(l_max, uc);
                    const int32_t k = bw + int32_t(popcount(bb & below));
                    if (k < K) {
                        S.bG[k] = uv;
                        S.bM[k] = as_type<float>(uc);
                        if (anc_mode == 0) {
                            dst_ptr[k] = ((low >> uint32_t(TG::LG)) << uint32_t(KS)) | (uv & TG::SYM_MASK);
                        } else if (anc_mode == 2) {
                            dst_ptr[k] = uv;
                        } else if (anc_mode == 3) {
                            const uint32_t av = src_anc[low >> uint32_t(TG::LG)];
                            dst_ptr[k] = av;
                            l_anc_min = min(l_anc_min, av);
                            l_anc_max = max(l_anc_max, av);
                        }
                    }
                }
            }
        }
        l_min = simd_min(l_min);
        l_max = simd_max(l_max);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&S.umin_sel, l_min, memory_order_relaxed);
            atomic_fetch_max_explicit(&S.umax_sel, l_max, memory_order_relaxed);
        }
    } else {
        uint32_t selm = 0u;
        uint32_t sel_uv[TG::RMAX];
        uint32_t l_min = 0x7F800000u, l_max = 0u;
        for (int32_t r = 0; r < TG::RMAX; r++) {
            const int32_t i = r * NT + int32_t(tid);
            if (i < cnt) {
                const uint64_t kv = S.buf[i];
                if (uint32_t(kv >> 32) != 0xFFFFFFFFu) {
                    const uint32_t uc = uint32_t(kv >> 32);
                    const uint32_t uv = hit_u_fn(S, is_free0, uint32_t(kv));
                    bool sel = true;
                    if (!all && uc >= edge_lo) {
                        sel = (((uc - edge_lo) >> uint32_t(sh)) == 0u) &&
                              (((uint64_t(uc) << 32) | uint64_t(uv)) <= cut);
                    }
                    if (sel) {
                        sel_uv[r] = uv;
                        selm |= (1u << uint32_t(r));
                        l_min = min(l_min, uc);
                        l_max = max(l_max, uc);
                    }
                }
            }
        }
        l_min = simd_min(l_min);
        l_max = simd_max(l_max);
        if (tid == 0u) {
            atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
            atomic_store_explicit(&S.umin_sel, 0x7F800000u, memory_order_relaxed);
            atomic_store_explicit(&S.umax_sel, 0u, memory_order_relaxed);
            if (anc_mode == 3) {
                atomic_store_explicit(&S.anc_min, 0xFFFFFFFFu, memory_order_relaxed);
                atomic_store_explicit(&S.anc_max, 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&S.umin_sel, l_min, memory_order_relaxed);
            atomic_fetch_max_explicit(&S.umax_sel, l_max, memory_order_relaxed);
        }
        for (int32_t r = 0; r < TG::RMAX; r++) {
            const int32_t i = r * NT + int32_t(tid);
            const bool sel = (i < cnt) && (((selm >> uint32_t(r)) & 1u) != 0u);
            const uint32_t bb = ballot32(sel);
            if (bb) {
                int32_t bw = 0;
                if (lane == 0u) bw = atomic_fetch_add_explicit(&S.ecur, int32_t(popcount(bb)), memory_order_relaxed);
                bw = simd_shuffle(bw, 0);
                if (sel) {
                    const int32_t k = bw + int32_t(popcount(bb & below));
                    if (k < K) {
                        const uint64_t kv = S.buf[i];
                        const uint32_t uv = sel_uv[r];
                        S.bG[k] = uv;
                        S.bM[k] = as_type<float>(uint32_t(kv >> 32));
                        if (anc_mode == 0) {
                            dst_ptr[k] = uint32_t(kv);
                        } else if (anc_mode == 2) {
                            dst_ptr[k] = uv;
                        } else if (anc_mode == 3) {
                            const uint32_t av = src_anc[uint32_t(kv) >> uint32_t(KS)];
                            dst_ptr[k] = av;
                            l_anc_min = min(l_anc_min, av);
                            l_anc_max = max(l_anc_max, av);
                        }
                    }
                }
            }
        }
    }
    if (anc_mode == 3) {
        l_anc_min = simd_min(l_anc_min);
        l_anc_max = simd_max(l_anc_max);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&S.anc_min, l_anc_min, memory_order_relaxed);
            atomic_fetch_max_explicit(&S.anc_max, l_anc_max, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return (atomic_load_explicit(&S.ecur, memory_order_relaxed) == (all ? nu : K));
}

template <int KS, int NT, int CAP, int UNR>
inline void syav_fused_impl(
    device const float* X,
    device uint32_t* bt_pool,
    device int64_t* states_out,
    device int32_t* status_out,
    device atomic_int* tile_ctr,
    constant SyAvFusedParams& a,
    threadgroup SyAvTG<KS, NT, CAP>& S,
    uint32_t tid,
    uint32_t lane,
    uint32_t wid,
    uint32_t gid
) {
    using TG = SyAvTG<KS, NT, CAP>;
    const float QINF = as_type<float>(0x7F800000u);
    const int32_t B = a.B, n = a.n, K = a.K;
    const uint32_t below = (1u << lane) - 1u;

    threadgroup atomic_int* hist_p   = reinterpret_cast<threadgroup atomic_int*>(&S.scratch[256]);
    threadgroup atomic_int* ccur_b   = reinterpret_cast<threadgroup atomic_int*>(&S.scratch[512]);
    threadgroup uint16_t* perm_a     = &S.perm_a[0];
    threadgroup uint16_t* ring_a     = reinterpret_cast<threadgroup uint16_t*>(&S.scratch[0]);
    threadgroup atomic_uint* head_a  = reinterpret_cast<threadgroup atomic_uint*>(&S.scratch[256]);
    threadgroup float* lst_e_base    = reinterpret_cast<threadgroup float*>(&S.scratch[256]);
    threadgroup uint16_t* lst_s_base = reinterpret_cast<threadgroup uint16_t*>(&S.scratch[256 + TG::NW * CAP]);
    threadgroup uint16_t* nxt_a      = reinterpret_cast<threadgroup uint16_t*>(&S.scratch[0]);
    threadgroup atomic_uint* hhead_b = reinterpret_cast<threadgroup atomic_uint*>(&S.scratch[TG::BUF / 2]);

    device uint32_t* bt_tile = bt_pool + uint64_t(gid) * uint64_t(n) * uint64_t(K);
    device uint32_t* anc0 = bt_tile;
    device uint32_t* anc1 = bt_tile + uint64_t(K);

    bool first_iter = true;
    for (;;) {
        int32_t b;
        if (!a.persistent) {
            if (!first_iter) break;
            first_iter = false;
            b = int32_t(gid);
        } else {
            if (tid == 0u) S.tile_b = atomic_fetch_add_explicit(tile_ctr, 1, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            b = S.tile_b;
        }
        if (b >= B) break;

        int32_t bad_x = 0, bad_nf = 0;
        const int32_t n4 = n * 4;
        const uint64_t xbase = uint64_t(b) * uint64_t(n4);
        for (int32_t i = int32_t(tid); i < n4; i += NT) {
            const float xv = X[xbase + uint64_t(i)];
            if (!isfinite(xv)) bad_nf = 1;
            else if (!(fabs(xv) <= X_LIMIT)) bad_x = 1;
        }
        if (tid == 0u) {
            S.o_state = 0;
            S.early_done = 0;
            atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
            atomic_store_explicit(&S.bad_nf, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_any(bad_nf != 0) && lane == 0u) atomic_fetch_or_explicit(&S.bad_nf, 1, memory_order_relaxed);
        if (simd_any(bad_x != 0) && lane == 0u) atomic_fetch_or_explicit(&S.flag, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&S.bad_nf, memory_order_relaxed) != 0) {
            if (tid == 0u) status_out[b] = -999999;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        if (atomic_load_explicit(&S.flag, memory_order_relaxed) != 0) {
            if (tid == 0u) status_out[b] = 2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        const int32_t h = n / 2;
        const int32_t t0 = n - TG::N_CLOSE;
        bool tile_failed = false;

        for (int32_t pass = 0; pass < 2; pass++) {
            const bool is_pass2 = (pass != 0);
            const uint32_t g_end = is_pass2 ? (uint32_t(S.o_state) & TG::MASK_G) : 0u;
            const int32_t n_loop = is_pass2 ? t0 : n;
            const int32_t shift = is_pass2 ? 0 : (n - h);

            if (tid == 0u) {
                if (is_pass2) {
                    S.bG[0] = g_end;
                    S.bM[0] = 0.0f;
                    S.Kcur = 1;
                } else {
                    S.Kcur = 0;
                }
                S.Mmin = 0.0f;
                S.Mspan = 0.0f;
                S.D = 1.0f;
                S.rho = 1.1f;
                S.cal = 1.0f;
                S.fail = 0;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            for (int32_t t = 0; t < n_loop; t++) {
                const int32_t ph = t & 3;
                const uint32_t Cp = a.K0[ph];
                const bool free0 = (!is_pass2) && (t == 0);
                const int32_t Kcur = S.Kcur;
                int32_t tx = t + shift;
                if (tx >= n) tx -= n;
                const float x0 = X[xbase + uint64_t(4 * tx + 0)];
                const float x1 = X[xbase + uint64_t(4 * tx + 1)];
                const float x2 = X[xbase + uint64_t(4 * tx + 2)];
                const float x3 = X[xbase + uint64_t(4 * tx + 3)];

                // prepare_step
                for (int32_t i = int32_t(tid); i < TG::N_PERM_BINS; i += NT) {
                    atomic_store_explicit(&ccur_b[i], 0, memory_order_relaxed);
                }
                if (tid < 3u) atomic_store_explicit(&S.dm_u[tid], 0x7F800000u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < 3u) {
                    const float xv = (tid == 0u) ? x1 : ((tid == 1u) ? x2 : x3);
                    const int32_t q0 = int32_t(clamp(rint(xv / a.unit + a.centre), 0.0f, 255.0f));
                    uint32_t kd = 0x7F800000u;
                    for (int32_t dq = -1; dq <= 1; dq++) {
                        const int32_t qq = clamp(q0 + dq, 0, 255);
                        const float tv = t256m_sh(uint32_t(qq), 0u, a.K256);
                        kd = min(kd, as_type<uint32_t>(fabs(fma(-tv, a.u256, xv))));
                    }
                    atomic_store_explicit(&S.dm_u[tid], kd, memory_order_relaxed);
                }

                const float inv_m = (TG::TIER_BITS > 0) ? (float(TG::N_TIERS) / fmax(S.Mspan, 1e-6f)) : 0.0f;
                const float Mmin_cur = S.Mmin;
                if (!free0 && Kcur > 1) {
                    for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                        int32_t bin = int32_t(S.bG[j] & TG::CL_MASK);
                        if (TG::TIER_BITS > 0) {
                            const int32_t mt = clamp(int32_t((S.bM[j] - Mmin_cur) * inv_m), 0, TG::N_TIERS - 1);
                            bin = (bin << TG::TIER_BITS) | mt;
                        }
                        atomic_fetch_add_explicit(&ccur_b[bin], 1, memory_order_relaxed);
                    }
                }

                if (wid == 0u) {
                    uint64_t ka = eval_q0_fn(int32_t(lane), x0, a.K256, a.u256, hist_p);
                    uint64_t kb = eval_q0_fn(int32_t(lane + 32u), x0, a.K256, a.u256, hist_p);
                    uint64_t kc = eval_q0_fn(int32_t(lane + 64u), x0, a.K256, a.u256, hist_p);
                    uint64_t kd = eval_q0_fn(int32_t(lane + 96u), x0, a.K256, a.u256, hist_p);
                    warp_bitonic_sort128_q0_u64(ka, kb, kc, kd, lane);
                    int32_t acc = 0;
                    acc = scan_q0_chunk(ka, acc, hist_p);
                    acc = scan_q0_chunk(kb, acc, hist_p);
                    acc = scan_q0_chunk(kc, acc, hist_p);
                    (void)scan_q0_chunk(kd, acc, hist_p);
                    if (lane == 0u) S.em0 = as_type<float>(uint32_t(ka >> 8));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float dm1 = as_type<float>(atomic_load_explicit(&S.dm_u[0], memory_order_relaxed));
                const float dm2 = as_type<float>(atomic_load_explicit(&S.dm_u[1], memory_order_relaxed));
                const float dm3 = as_type<float>(atomic_load_explicit(&S.dm_u[2], memory_order_relaxed));
                if (tid == 0u) {
                    const float emin = fma(dm3, dm3, fma(dm2, dm2, fma(dm1, dm1, S.em0)));
                    S.dm1 = dm1; S.dm2 = dm2; S.dm3 = dm3; S.emin0123 = emin;
                    S.base = (free0 ? 0.0f : S.Mmin) + emin;
                    S.T = QINF; S.T_lo = -1.0f; S.T_hi = QINF;
                }
                for (int32_t r = int32_t(tid); r < 256; r += NT) {
                    const int32_t idx = int32_t(c_sym_idx[ph][r]);
                    const int32_t pos = atomic_load_explicit(&hist_p[idx], memory_order_relaxed) + int32_t(c_sym_rank[ph][r]);
                    const float e0 = as_type<float>(atomic_load_explicit(&hist_p[128 + idx], memory_order_relaxed));
                    S.ro[pos] = uint8_t(r);
                    S.e0s[pos] = e0;
                    if ((pos & (TG::R_PER_CH - 1)) == 0) {
                        S.e0lb_chunk[pos >> (5 - TG::H_BITS)] = fma(dm3, dm3, fma(dm2, dm2, fma(dm1, dm1, e0)));
                    }
                }
                if (wid == 0u && !free0 && Kcur > 1) {
                    int32_t acc = 0;
                    for (int32_t b0 = 0; b0 < TG::N_PERM_BINS; b0 += 32) {
                        const int32_t idx = b0 + int32_t(lane);
                        const int32_t cc = (idx < TG::N_PERM_BINS) ? atomic_load_explicit(&ccur_b[idx], memory_order_relaxed) : 0;
                        const int32_t inc = simd_prefix_inclusive_sum(cc);
                        if (idx < TG::N_PERM_BINS) atomic_store_explicit(&ccur_b[idx], acc + (inc - cc), memory_order_relaxed);
                        acc += simd_shuffle(inc, 31);
                    }
                    if (KS == 12) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        if (lane < 16u) S.cl_off[lane] = atomic_load_explicit(&ccur_b[lane << TG::TIER_BITS], memory_order_relaxed);
                        if (lane == 16u) S.cl_off[16] = Kcur;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (!free0) {
                    if (Kcur == 1) {
                        if (tid == 0u) perm_a[0] = 0u;
                    } else {
                        for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                            int32_t bin = int32_t(S.bG[j] & TG::CL_MASK);
                            if (TG::TIER_BITS > 0) {
                                const int32_t mt = clamp(int32_t((S.bM[j] - Mmin_cur) * inv_m), 0, TG::N_TIERS - 1);
                                bin = (bin << TG::TIER_BITS) | mt;
                            }
                            const int32_t pos = atomic_fetch_add_explicit(&ccur_b[bin], 1, memory_order_relaxed);
                            perm_a[pos] = uint16_t(j);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // FREE FIRST STEP
                if (free0) {
                    const uint32_t N_HI = 1u << uint32_t(TG::LG - 16);
                    const uint32_t Cp256 = Cp << 8;
                    const uint32_t Cp16 = Cp << 16;
                    const float want = float(K) * a.tmul;
                    float cal = 1.0f, ptarget = want;
                    int32_t cnt = 0;
                    bool done = false;

                    for (int32_t attempt = 0; attempt < 16; attempt++) {
                        run_predict_T_fn(S, a, true, 1, ptarget, 0, 0, 0u, 0u, x0, x1, x2, x3, dm1, dm2, dm3, tid, lane, wid);
                        if (tid == 0u) {
                            atomic_store_explicit(&S.cnt, 0, memory_order_relaxed);
                            atomic_store_explicit(&S.next, 0, memory_order_relaxed);
                            atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                            atomic_store_explicit(&S.umin, 0x7F800000u, memory_order_relaxed);
                            atomic_store_explicit(&S.umax, 0u, memory_order_relaxed);
                        }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (S.fail) { tile_failed = true; break; }

                        const float T = S.T;
                        for (;;) {
                            int32_t ri = 0;
                            if (lane == 0u) ri = atomic_fetch_add_explicit(&S.next, 1, memory_order_relaxed);
                            ri = simd_shuffle(ri, 0);
                            if (ri >= 256) break;
                            const float e0v = S.e0s[ri];
                            const float lb0 = fma(dm3, dm3, fma(dm2, dm2, fma(dm1, dm1, e0v)));
                            if (!(lb0 < T)) break;
                            const uint32_t r0 = uint32_t(S.ro[ri]);
                            const uint32_t sk0 = r0 * Cp;

                            for (uint32_t b1_0 = 0u; b1_0 < 256u; b1_0 += 32u) {
                                const uint32_t b1 = b1_0 + lane;
                                const uint32_t s16 = (b1 << 8) | r0;
                                const uint32_t r16 = sk0 + b1 * Cp256;
                                const uint32_t w16 = syav_word(r16, a.M1);
                                const float d1 = fma(-t256m_sh(w16, 8u, a.K256), a.u256, x1);
                                const float e01 = fma(d1, d1, e0v);
                                const float lb1 = fma(dm3, dm3, fma(dm2, dm2, e01));
                                uint32_t bb = ballot32(lb1 < T);
                                if (N_HI == 16u) {
                                    while (bb) {
                                        const uint32_t src_a = ctz(bb);
                                        bb &= bb - 1u;
                                        const bool has_b = (bb != 0u);
                                        const uint32_t src_b = has_b ? ctz(bb) : src_a;
                                        if (has_b) bb &= bb - 1u;
                                        const uint16_t src = uint16_t((lane < 16u) ? src_a : src_b);
                                        const bool act_l = (lane < 16u) || has_b;
                                        const uint32_t s_cur = simd_shuffle(s16, src);
                                        const uint32_t r_cur = simd_shuffle(r16, src);
                                        const float e_cur = simd_shuffle(e01, src);
                                        const uint32_t b2 = lane & 15u;
                                        const uint32_t u = (b2 << 16) | s_cur;
                                        const float cst = act_l ? err23m(syav_word(r_cur + b2 * Cp16, a.M1), e_cur, x2, x3, a.K256, a.u256) : QINF;
                                        const bool hit = act_l && (cst < T);
                                        if (simd_any(hit)) emit_pair_fn(hit, cst, u, false, QINF, 0u, lane, below, TG::BUF, &S.cnt, S.buf);
                                    }
                                } else {
                                    while (bb) {
                                        const uint16_t src = uint16_t(ctz(bb));
                                        bb &= bb - 1u;
                                        const uint32_t s_cur = simd_shuffle(s16, src);
                                        const uint32_t r_cur = simd_shuffle(r16, src);
                                        const float e_cur = simd_shuffle(e01, src);
                                        for (uint32_t b2_0 = 0u; b2_0 < N_HI; b2_0 += 64u) {
                                            const uint32_t b2a = b2_0 + lane;
                                            const uint32_t b2b = b2a + 32u;
                                            const uint32_t ua = (b2a << 16) | s_cur;
                                            const uint32_t ub = (b2b << 16) | s_cur;
                                            const float ca = err23m(syav_word(r_cur + b2a * Cp16, a.M1), e_cur, x2, x3, a.K256, a.u256);
                                            const float cb = err23m(syav_word(r_cur + b2b * Cp16, a.M1), e_cur, x2, x3, a.K256, a.u256);
                                            const bool ha = (ca < T), hb = (cb < T);
                                            if (simd_any(ha || hb)) emit_pair_fn(ha, ca, ua, hb, cb, ub, lane, below, TG::BUF, &S.cnt, S.buf);
                                        }
                                    }
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        cnt = atomic_load_explicit(&S.cnt, memory_order_relaxed);
                        if (cnt > TG::BUF) {
                            cal = clamp(float(cnt) / ptarget, 0.0625f, 16.0f);
                            if (tid == 0u) S.T_hi = S.T;
                            ptarget = fmin(want / cal, ptarget * 0.9f);
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            continue;
                        }
                        if (cnt > 0) cal = clamp(float(cnt) / ptarget, 0.0625f, 16.0f);
                        if (cnt >= K || S.T == QINF) { done = true; break; }
                        if (tid == 0u) S.T_lo = S.T;
                        ptarget = fmin(fmax(1.15f * want / cal, ptarget * 1.25f), ptarget * 4.0f);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    if (tile_failed || !done || cnt <= 0) { tile_failed = true; break; }
                    {
                        uint32_t l_min = 0x7F800000u, l_max = 0u;
                        for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                            const uint32_t uc = uint32_t(S.buf[i] >> 32);
                            l_min = min(l_min, uc); l_max = max(l_max, uc);
                        }
                        l_min = simd_min(l_min); l_max = simd_max(l_max);
                        if (lane == 0u) {
                            atomic_fetch_min_explicit(&S.umin, l_min, memory_order_relaxed);
                            atomic_fetch_max_explicit(&S.umax, l_max, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (!run_select_beam_fn(S, true, cnt, cnt, K, 1, nullptr, nullptr, tid, lane, wid, below)) { tile_failed = true; break; }
                    if (tid == 0u) {
                        S.Kcur = min(cnt, K);
                        const float mmin = as_type<float>(atomic_load_explicit(&S.umin_sel, memory_order_relaxed));
                        const float mmax = as_type<float>(atomic_load_explicit(&S.umax_sel, memory_order_relaxed));
                        S.Mmin = mmin; S.Mspan = fmax(mmax - mmin, 0.0f);
                        S.D = 1.0f; S.rho = 1.1f; S.cal = 1.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    continue;
                }

                // NORMAL BEAM STEP
                int32_t cbits = 0;
                uint32_t cmask = 0u, cval = 0u;
                if (is_pass2) {
                    const int32_t dd = n - 1 - t;
                    const int32_t cb = TG::LG - dd * KS;
                    if (dd >= 1 && cb > 0) {
                        cbits = cb;
                        cmask = (1u << uint32_t(cb)) - 1u;
                        cval = (g_end >> uint32_t(dd * KS)) & cmask;
                    }
                }
                const int32_t n_valid_sym = 1 << (KS - cbits);
                const bool all_fit = (int64_t(Kcur) * int64_t(n_valid_sym) <= int64_t(TG::BUF));
                const float want = float(K) * a.tmul;
                float rho = S.rho, cal = S.cal;
                float ptarget = want * rho / cal;
                int32_t cnt = 0, nu = 0;
                bool done = false, mate = false, rings = false;

                for (int32_t attempt = 0; attempt < 16; attempt++) {
                    if (!all_fit && Kcur > 1 && rho > 1.25f && want * rho > 0.85f * float(TG::BUF)) mate = true;
                    if (mate && !rings) {
                        for (int32_t hh = int32_t(tid); hh < TG::KM; hh += NT) atomic_store_explicit(&head_a[hh], 0xFFFFFFFFu, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                            const uint32_t bk = S.bG[j] & TG::MASK_B;
                            const uint32_t prev = atomic_exchange_explicit(&head_a[(bk * 0x9E3779B1u) >> (32 - TG::HB)], uint32_t(j), memory_order_relaxed);
                            ring_a[j] = uint16_t(prev);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint16_t rj[TG::RB];
                        for (int32_t r = 0; r < TG::RB; r++) {
                            const int32_t j = r * NT + int32_t(tid);
                            uint32_t out_j = uint32_t(j);
                            if (j < Kcur) {
                                const uint32_t bk = S.bG[j] & TG::MASK_B;
                                uint32_t pn = uint32_t(ring_a[j]);
                                while (pn != 0xFFFFu) {
                                    if ((S.bG[pn] & TG::MASK_B) == bk) { out_j = pn; break; }
                                    pn = uint32_t(ring_a[pn]);
                                }
                                if (out_j == uint32_t(j)) {
                                    pn = atomic_load_explicit(&head_a[(bk * 0x9E3779B1u) >> (32 - TG::HB)], memory_order_relaxed);
                                    while (pn != uint32_t(j)) {
                                        if ((S.bG[pn] & TG::MASK_B) == bk) { out_j = pn; break; }
                                        pn = uint32_t(ring_a[pn]);
                                    }
                                }
                            }
                            rj[r] = uint16_t(out_j);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (int32_t r = 0; r < TG::RB; r++) {
                            const int32_t j = r * NT + int32_t(tid);
                            if (j < Kcur) ring_a[j] = rj[r];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        rings = true;
                    }

                    if (!all_fit) {
                        run_predict_T_fn(S, a, false, Kcur, ptarget, ph, cbits, cmask, cval, x0, x1, x2, x3, dm1, dm2, dm3, tid, lane, wid);
                    }
                    if (tid == 0u) {
                        atomic_store_explicit(&S.cnt, 0, memory_order_relaxed);
                        atomic_store_explicit(&S.next, 0, memory_order_relaxed);
                        atomic_store_explicit(&S.nsup, 0, memory_order_relaxed);
                        atomic_store_explicit(&S.ndrop, 0, memory_order_relaxed);
                        atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                        atomic_store_explicit(&S.umin, 0x7F800000u, memory_order_relaxed);
                        atomic_store_explicit(&S.umax, 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (S.fail) { tile_failed = true; break; }

                    // eval_hits
                    {
                        const float T = S.T;
                        const float emin0123 = S.emin0123;
                        const float lb23_lo = fma(dm2, dm2, dm3 * dm3) * 0.999998f;
                        if (Kcur == 1) {
                            const float M0 = S.bM[0];
                            if (M0 + emin0123 < T) {
                                const uint32_t hiCp = (S.bG[0] << uint32_t(KS)) * Cp;
                                const int32_t R = 1 << KS;
                                for (int32_t s0 = 0; s0 < R; s0 += NT) {
                                    const int32_t s = s0 + int32_t(tid);
                                    bool hit = false;
                                    float cost = QINF;
                                    if (s < R && (cbits == 0 || ((uint32_t(s) & cmask) == cval))) {
                                        const uint32_t w = syav_word(uint32_t(s) * Cp + hiCp, a.M1);
                                        cost = M0 + err4m(w, x0, x1, x2, x3, a.K256, a.u256);
                                        hit = (cost < T);
                                    }
                                    const uint32_t bm = ballot32(hit);
                                    if (bm) {
                                        int32_t bw = 0;
                                        if (lane == 0u) bw = atomic_fetch_add_explicit(&S.cnt, int32_t(popcount(bm)), memory_order_relaxed);
                                        bw = simd_shuffle(bw, 0);
                                        if (hit) {
                                            const int32_t idx = bw + int32_t(popcount(bm & below));
                                            if (idx < TG::BUF) {
                                                const uint32_t low = (KS >= 10) ? (((S.bG[0] & TG::MASK_B) << uint32_t(KS)) | uint32_t(s)) : uint32_t(s);
                                                S.buf[idx] = (uint64_t(as_type<uint32_t>(cost)) << 32) | uint64_t(low);
                                            }
                                        }
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        } else {
                            threadgroup float* my_e = lst_e_base + wid * uint32_t(CAP);
                            threadgroup uint16_t* my_s = lst_s_base + wid * uint32_t(CAP);
                            int32_t nsup = 0;

                            if (KS == 12) {
                                constexpr int32_t N_STRIPE = 4;
                                constexpr int32_t N_TASKS = 16 * N_STRIPE;
                                for (;;) {
                                    int32_t task = 0;
                                    if (lane == 0u) task = atomic_fetch_add_explicit(&S.next, 1, memory_order_relaxed);
                                    task = simd_shuffle(task, 0);
                                    if (task >= N_TASKS) break;
                                    const int32_t cl = task >> 2;
                                    const int32_t stripe = task & 3;
                                    if (cbits == 8 && stripe != 0) continue;
                                    const int32_t s0 = S.cl_off[cl];
                                    const int32_t s1 = S.cl_off[cl + 1];
                                    if (s0 >= s1) continue;
                                    const uint32_t clrCp = (uint32_t(cl) << 12u) * Cp;

                                    for (int32_t b0 = s0; b0 < s1; b0 += 32) {
                                        const int32_t p = b0 + int32_t(lane);
                                        const bool pv = (p < s1);
                                        uint32_t j = 0u, g = 0u, rgj = 0u;
                                        float M = QINF;
                                        if (pv) { j = uint32_t(perm_a[p]); M = S.bM[j]; }
                                        const bool alive = pv && (M + emin0123 < T);
                                        const uint32_t am = ballot32(alive);
                                        const int32_t nv = int32_t(popcount(am));
                                        if (nv == 0) continue;
                                        const float mm = simd_min(alive ? M : QINF);
                                        if (!(mm + S.e0lb_chunk[0] < T)) continue;
                                        if (alive) { g = S.bG[j]; rgj = mate ? uint32_t(ring_a[j]) : j; }

                                        int32_t G, gi;
                                        bool l_act;
                                        uint32_t gb, jb, rg;
                                        float Mb;
                                        if (nv > 16) {
                                            G = 1;
                                            gi = 0;
                                            l_act = alive;
                                            gb = g;
                                            Mb = M;
                                            jb = j;
                                            rg = mate ? rgj : j;
                                        } else {
                                            const int32_t rc = int32_t(c_rcp[nv]);
                                            G = (32 * rc) >> 16;
                                            const int32_t gq = (int32_t(lane) * rc) >> 16;
                                            const int32_t bi_i = int32_t(lane) - gq * nv;
                                            l_act = (gq < G);
                                            gi = l_act ? gq : 0x10000;
                                            const uint32_t pref = (1u << uint32_t(nv)) - 1u;
                                            const uint16_t src = uint16_t(l_act ? ((am == pref) ? uint32_t(bi_i) : nth_bit32(am, uint32_t(bi_i))) : 0u);
                                            gb = simd_shuffle(g, src);
                                            Mb = simd_shuffle(M, src);
                                            jb = simd_shuffle(j, src);
                                            rg = mate ? simd_shuffle(rgj, src) : jb;
                                        }
                                        const uint32_t hiCp = (gb << 12u) * Cp;
                                        const float e01_cap = l_act ? ((T - Mb - lb23_lo) * 1.000002f + 1e-30f) : -1.0f;
                                        const bool run_mates = mate && simd_any(l_act && (rg != jb));
                                        const uint32_t mb_bits = as_type<uint32_t>(Mb);
                                        const float e01_wcap = (T - mm - lb23_lo) * 1.000002f + 1e-30f;
                                        const uint32_t hi_sym = lane & uint32_t(TG::N_HI_SYM - 1);
                                        const uint32_t hi_sym_cp = ((hi_sym << 8) * Cp) + clrCp;

                                        int32_t cch = stripe;
                                        while (cch < TG::N_CH) {
                                            int32_t lst_n = 0;
                                            if (cbits == 8) {
                                                const bool v16 = (lane < 16u);
                                                const uint32_t s = ((lane & 15u) << 8) | cval;
                                                float e01 = QINF;
                                                bool pass_s = false;
                                                if (v16) {
                                                    const uint32_t w16 = syav_word(s * Cp + clrCp, a.M1);
                                                    e01 = err01m(w16, x0, x1, a.K256, a.u256);
                                                    const float lb1 = fma(dm3, dm3, fma(dm2, dm2, e01));
                                                    pass_s = (mm + lb1 < T);
                                                }
                                                const uint32_t m = ballot32(pass_s);
                                                if (pass_s) {
                                                    const int32_t o = int32_t(popcount(m & below));
                                                    my_e[o] = e01; my_s[o] = uint16_t(s);
                                                }
                                                lst_n = int32_t(popcount(m));
                                                cch = TG::N_CH;
                                            } else {
                                                do {
                                                    if (!(mm + S.e0lb_chunk[cch] < T)) { cch = TG::N_CH; break; }
                                                    const int32_t pos = cch * TG::R_PER_CH + int32_t(lane >> uint32_t(TG::H_BITS));
                                                    const uint32_t r0_b = uint32_t(S.ro[pos]);
                                                    const uint32_t s = (hi_sym << 8) | r0_b;
                                                    bool pass_s = (cbits == 0) || ((r0_b & cmask) == cval);
                                                    float e01 = QINF;
                                                    if (pass_s) {
                                                        const uint32_t w16 = syav_word(r0_b * Cp + hi_sym_cp, a.M1);
                                                        const float d1 = fma(-t256m_sh(w16, 8u, a.K256), a.u256, x1);
                                                        e01 = fma(d1, d1, S.e0s[pos]);
                                                        pass_s = (e01 <= e01_wcap);
                                                    }
                                                    const uint32_t m = ballot32(pass_s);
                                                    if (pass_s) {
                                                        const int32_t o = lst_n + int32_t(popcount(m & below));
                                                        my_e[o] = e01; my_s[o] = uint16_t(s);
                                                    }
                                                    lst_n += int32_t(popcount(m));
                                                    cch += N_STRIPE;
                                                } while (cch < TG::N_CH && lst_n <= CAP - 32);
                                            }
                                            if (lst_n == 0) continue;
                                            simdgroup_barrier(mem_flags::mem_threadgroup);
                                            for (int32_t e0i = 0; e0i < lst_n; e0i += UNR * G) {
                                                uint32_t s_[UNR], w_[UNR];
                                                float e01_[UNR], e2_[UNR], cost_[UNR];
                                                bool v_[UNR];
                                                bool any_live = false;
                                                for (int32_t k = 0; k < UNR; k++) {
                                                    const int32_t ei = e0i + k * G + gi;
                                                    const bool inb = (ei < lst_n);
                                                    const int32_t eic = inb ? ei : 0;
                                                    const float ev = my_e[eic];
                                                    e01_[k] = ev;
                                                    s_[k] = uint32_t(my_s[eic]);
                                                    v_[k] = inb && (ev <= e01_cap);
                                                    any_live = any_live || v_[k];
                                                }
                                                if (!simd_any(any_live)) continue;
                                                for (int32_t k = 0; k < UNR; k++) w_[k] = syav_word(s_[k] * Cp + hiCp, a.M1);
                                                for (int32_t k = 0; k < UNR; k++) {
                                                    const float d2 = fma(-t256m_sh(w_[k], 16u, a.K256), a.u256, x2);
                                                    e2_[k] = fma(d2, d2, e01_[k]);
                                                }
                                                bool anyh = false;
                                                for (int32_t k = 0; k < UNR; k++) {
                                                    const float d3 = fma(-t256m_sh(w_[k], 24u, a.K256), a.u256, x3);
                                                    cost_[k] = Mb + fma(d3, d3, e2_[k]);
                                                    v_[k] = v_[k] && (cost_[k] < T);
                                                    anyh = anyh || v_[k];
                                                }
                                                if (simd_any(anyh)) {
                                                    for (int32_t k = 0; k < UNR; k++) {
                                                        bool hit = v_[k];
                                                        const uint32_t s = s_[k];
                                                        const float cost = cost_[k];
                                                        if (run_mates) {
                                                            const uint32_t hm0 = ballot32(hit);
                                                            if (hm0) {
                                                                uint32_t m = rg;
                                                                while (simd_any(hit && m != jb)) {
                                                                    if (hit && m != jb) {
                                                                        const uint32_t gm = S.bG[m];
                                                                        const float Mm = S.bM[m];
                                                                        const uint32_t wm = syav_word(((gm << 12u) | s) * Cp, a.M1);
                                                                        const float cm = Mm + err23m(wm, e01_[k], x2, x3, a.K256, a.u256);
                                                                        if (cm < cost || (cm == cost && (as_type<uint32_t>(Mm) < mb_bits ||
                                                                                                         (as_type<uint32_t>(Mm) == mb_bits && gm < gb)))) {
                                                                            hit = false;
                                                                        }
                                                                        m = uint32_t(ring_a[m]);
                                                                    }
                                                                }
                                                                nsup += int32_t(popcount(hm0)) - int32_t(popcount(ballot32(hit)));
                                                            }
                                                        }
                                                        const uint32_t hm = ballot32(hit);
                                                        if (hm) {
                                                            int32_t bw = 0;
                                                            if (lane == 0u) bw = atomic_fetch_add_explicit(&S.cnt, int32_t(popcount(hm)), memory_order_relaxed);
                                                            bw = simd_shuffle(bw, 0);
                                                            if (hit) {
                                                                const int32_t idx = bw + int32_t(popcount(hm & below));
                                                                if (idx < TG::BUF) S.buf[idx] = (uint64_t(as_type<uint32_t>(cost)) << 32) | uint64_t((jb << uint32_t(TG::LG)) | ((gb & TG::MASK_B) << 12u) | s);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                constexpr int32_t STEP = (KS == 10) ? 16 : 32;
                                for (;;) {
                                    int32_t i0 = 0;
                                    if (lane == 0u) i0 = atomic_fetch_add_explicit(&S.next, STEP, memory_order_relaxed);
                                    i0 = simd_shuffle(i0, 0);
                                    if (i0 >= Kcur) break;
                                    const int32_t p = i0 + int32_t(lane);
                                    const bool pv = (int32_t(lane) < STEP) && (p < Kcur);
                                    uint32_t j = 0u, g = 0u, rgj = 0u;
                                    float M = QINF;
                                    if (pv) { j = uint32_t(perm_a[p]); M = S.bM[j]; }
                                    const bool alive = pv && (M + emin0123 < T);
                                    const uint32_t am = ballot32(alive);
                                    const int32_t nv = int32_t(popcount(am));
                                    if (nv == 0) continue;
                                    if (alive) { g = S.bG[j]; rgj = mate ? uint32_t(ring_a[j]) : j; }
                                    const uint16_t sl = uint16_t((int32_t(lane) < nv) ? nth_bit32(am, lane) : 0u);
                                    j = simd_shuffle(j, sl); g = simd_shuffle(g, sl); M = simd_shuffle(M, sl);
                                    if (mate) rgj = simd_shuffle(rgj, sl);

                                    const uint32_t cl = g & TG::CL_MASK;
                                    const uint32_t clp = simd_shuffle_up(cl, 1);
                                    const bool first = (int32_t(lane) < nv) && (lane == 0u || cl != clp);
                                    uint32_t rs = ballot32(first);

                                    while (rs) {
                                        const int32_t r0 = int32_t(ctz(rs));
                                        rs &= rs - 1u;
                                        const int32_t r1 = rs ? int32_t(ctz(rs)) : nv;
                                        const float mm = simd_min((int32_t(lane) >= r0 && int32_t(lane) < r1) ? M : QINF);
                                        if (!(mm + S.e0lb_chunk[0] < T)) continue;
                                        const uint32_t clrCp = ((simd_shuffle(g, uint16_t(r0)) & TG::CL_MASK) << uint32_t(KS)) * Cp;

                                        int32_t cch = 0;
                                        while (cch < TG::N_CH) {
                                            int32_t lst_n = 0;
                                            do {
                                                if (!(mm + S.e0lb_chunk[cch] < T)) { cch = TG::N_CH; break; }
                                                const int32_t pos = cch * TG::R_PER_CH + int32_t(lane >> uint32_t(TG::H_BITS));
                                                const uint32_t r0_b = uint32_t(S.ro[pos]);
                                                const uint32_t hi_sym = lane & uint32_t(TG::N_HI_SYM - 1);
                                                const uint32_t s = (hi_sym << 8) | r0_b;
                                                bool pass_s = (cbits == 0) || ((r0_b & cmask) == cval);
                                                float e01 = QINF;
                                                if (pass_s) {
                                                    const uint32_t w16 = syav_word(s * Cp + clrCp, a.M1);
                                                    const float d1 = fma(-t256m_sh(w16, 8u, a.K256), a.u256, x1);
                                                    e01 = fma(d1, d1, S.e0s[pos]);
                                                    const float lb1 = fma(dm3, dm3, fma(dm2, dm2, e01));
                                                    pass_s = (mm + lb1 < T);
                                                }
                                                const uint32_t m = ballot32(pass_s);
                                                if (pass_s) {
                                                    const int32_t o = lst_n + int32_t(popcount(m & below));
                                                    my_e[o] = e01; my_s[o] = uint16_t(s);
                                                }
                                                lst_n += int32_t(popcount(m));
                                                cch++;
                                            } while (cch < TG::N_CH && lst_n <= CAP - 32);
                                            if (lst_n == 0) continue;
                                            simdgroup_barrier(mem_flags::mem_threadgroup);

                                            int32_t cur = r0;
                                            while (cur < r1) {
                                                const int32_t rem = r1 - cur;
                                                const int32_t nr = (TG::TIER_BITS > 0)
                                                    ? ((rem >= 8) ? 8 : rem)
                                                    : ((rem >= 16) ? 16 : ((rem >= 9 && rem <= 14) ? 8 : rem));
                                                const int32_t rc = int32_t(c_rcp[nr]);
                                                const int32_t G = (32 * rc) >> 16;
                                                const int32_t gq = (int32_t(lane) * rc) >> 16;
                                                const int32_t bi = int32_t(lane) - gq * nr;
                                                const int32_t gi = (gq < G) ? gq : 0x10000;
                                                const uint16_t src = uint16_t(cur + bi);
                                                const uint32_t gb = simd_shuffle(g, src);
                                                const uint32_t hiCp = (gb << uint32_t(KS)) * Cp;
                                                const float Mb = simd_shuffle(M, src);
                                                const float e01_cap = (TG::TIER_BITS > 0) ? ((T - Mb - lb23_lo) * 1.000002f + 1e-30f) : QINF;
                                                const uint32_t jb = simd_shuffle(j, src);
                                                const uint32_t rg = simd_shuffle(rgj, src);
                                                const bool run_mates = mate && simd_any(rg != jb);
                                                cur += nr;

                                                for (int32_t e0i = 0; e0i < lst_n; e0i += UNR * G) {
                                                    uint32_t s_[UNR], w_[UNR];
                                                    float e01_[UNR], e2_[UNR], cost_[UNR];
                                                    bool v_[UNR];
                                                    bool any_live = false;
                                                    for (int32_t k = 0; k < UNR; k++) {
                                                        const int32_t ei = e0i + k * G + gi;
                                                        v_[k] = (ei < lst_n);
                                                        const int32_t eic = v_[k] ? ei : 0;
                                                        s_[k] = uint32_t(my_s[eic]);
                                                        e01_[k] = my_e[eic];
                                                        if (TG::TIER_BITS > 0 && v_[k]) v_[k] = (e01_[k] <= e01_cap);
                                                        any_live = any_live || v_[k];
                                                    }
                                                    if (TG::TIER_BITS > 0 && !simd_any(any_live)) continue;
                                                    for (int32_t k = 0; k < UNR; k++) w_[k] = syav_word(s_[k] * Cp + hiCp, a.M1);
                                                    for (int32_t k = 0; k < UNR; k++) {
                                                        const float d2 = fma(-t256m_sh(w_[k], 16u, a.K256), a.u256, x2);
                                                        e2_[k] = fma(d2, d2, e01_[k]);
                                                    }
                                                    for (int32_t k = 0; k < UNR; k++) {
                                                        const float d3 = fma(-t256m_sh(w_[k], 24u, a.K256), a.u256, x3);
                                                        cost_[k] = Mb + fma(d3, d3, e2_[k]);
                                                    }
                                                    bool anyh = false;
                                                    for (int32_t k = 0; k < UNR; k++) {
                                                        v_[k] = v_[k] && (cost_[k] < T);
                                                        anyh = anyh || v_[k];
                                                    }
                                                    if (simd_any(anyh)) {
                                                        for (int32_t k = 0; k < UNR; k++) {
                                                            bool hit = v_[k];
                                                            const uint32_t s = s_[k];
                                                            const float cost = cost_[k];
                                                            if (run_mates) {
                                                                const uint32_t hm0 = ballot32(hit);
                                                                if (hm0) {
                                                                    uint32_t m = rg;
                                                                    const uint32_t mb_bits = as_type<uint32_t>(Mb);
                                                                    while (simd_any(hit && m != jb)) {
                                                                        if (hit && m != jb) {
                                                                            const uint32_t gm = S.bG[m];
                                                                            const float Mm = S.bM[m];
                                                                            const uint32_t wm = syav_word(((gm << uint32_t(KS)) | s) * Cp, a.M1);
                                                                            const float cm = (KS == 8)
                                                                                ? (Mm + err3m(wm, e2_[k], x3, a.K256, a.u256))
                                                                                : (Mm + err23m(wm, e01_[k], x2, x3, a.K256, a.u256));
                                                                            if (cm < cost || (cm == cost && (as_type<uint32_t>(Mm) < mb_bits ||
                                                                                                             (as_type<uint32_t>(Mm) == mb_bits && gm < gb)))) {
                                                                                hit = false;
                                                                            }
                                                                            m = uint32_t(ring_a[m]);
                                                                        }
                                                                    }
                                                                    nsup += int32_t(popcount(hm0)) - int32_t(popcount(ballot32(hit)));
                                                                }
                                                            }
                                                            const uint32_t hm = ballot32(hit);
                                                            if (hm) {
                                                                int32_t bw = 0;
                                                                if (lane == 0u) bw = atomic_fetch_add_explicit(&S.cnt, int32_t(popcount(hm)), memory_order_relaxed);
                                                                bw = simd_shuffle(bw, 0);
                                                                if (hit) {
                                                                    const int32_t idx = bw + int32_t(popcount(hm & below));
                                                                    if (idx < TG::BUF) {
                                                                        const uint32_t low = (KS >= 10) ? ((jb << uint32_t(TG::LG)) | ((gb & TG::MASK_B) << uint32_t(KS)) | s) : ((jb << uint32_t(KS)) | s);
                                                                        S.buf[idx] = (uint64_t(as_type<uint32_t>(cost)) << 32) | uint64_t(low);
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (lane == 0u && nsup) atomic_fetch_add_explicit(&S.nsup, nsup, memory_order_relaxed);
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }

                    cnt = atomic_load_explicit(&S.cnt, memory_order_relaxed);
                    const int32_t raw = mate ? (cnt + atomic_load_explicit(&S.nsup, memory_order_relaxed)) : cnt;
                    if (cnt > TG::BUF) {
                        if (all_fit) { tile_failed = true; break; }
                        cal = clamp(float(raw) / ptarget, 0.0625f, 16.0f);
                        if (mate || Kcur == 1) {
                            if (mate) rho = clamp(float(raw) / float(cnt), 1.0f, 8.0f);
                            if (tid == 0u) S.T_hi = S.T;
                            ptarget = fmin(want * rho / cal, ptarget * 0.9f);
                        } else {
                            mate = true;
                            ptarget = fmin(want * rho / cal, ptarget);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        continue;
                    }

                    // dedup_and_minmax
                    const bool skip_dedup = mate || (Kcur == 1);
                    if (!skip_dedup) {
                        for (int32_t hh = int32_t(tid); hh < TG::HS; hh += NT) atomic_store_explicit(&hhead_b[hh], 0xFFFFFFFFu, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                            const uint32_t low = uint32_t(S.buf[i]);
                            const uint32_t u = (KS >= 10) ? (low & TG::MASK_G) : (((S.bG[low >> uint32_t(KS)] & TG::MASK_B) << uint32_t(KS)) | (low & TG::SYM_MASK));
                            const uint32_t prev = atomic_exchange_explicit(&hhead_b[(u * 0x9E3779B1u) >> (32 - TG::HHB)], uint32_t(i), memory_order_relaxed);
                            nxt_a[i] = uint16_t(prev);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        uint32_t dropm = 0u;
                        int32_t nd = 0;
                        uint32_t l_min = 0x7F800000u, l_max = 0u;
                        for (int32_t r = 0; r < TG::RMAX; r++) {
                            const int32_t i = r * NT + int32_t(tid);
                            if (i < cnt) {
                                const uint64_t kv = S.buf[i];
                                const uint32_t low = uint32_t(kv);
                                const uint32_t cost = uint32_t(kv >> 32);
                                bool drop = false;
                                if (KS >= 10) {
                                    const uint32_t uv = low & TG::MASK_G;
                                    uint32_t p_u = atomic_load_explicit(&hhead_b[(uv * 0x9E3779B1u) >> (32 - TG::HHB)], memory_order_relaxed);
                                    if (!(p_u == uint32_t(i) && nxt_a[i] == 0xFFFFu)) {
                                        const uint32_t j1 = low >> uint32_t(TG::LG);
                                        while (p_u != 0xFFFFFFFFu && p_u != 0xFFFFu) {
                                            if (p_u != uint32_t(i)) {
                                                const uint64_t kv2 = S.buf[p_u];
                                                const uint32_t low2 = uint32_t(kv2);
                                                if (((low2 ^ low) & TG::MASK_G) == 0u) {
                                                    const uint32_t cost2 = uint32_t(kv2 >> 32);
                                                    bool better = cost2 < cost;
                                                    if (cost2 == cost) {
                                                        const uint32_t j2 = low2 >> uint32_t(TG::LG);
                                                        const uint32_t m1 = as_type<uint32_t>(S.bM[j1]);
                                                        const uint32_t m2 = as_type<uint32_t>(S.bM[j2]);
                                                        better = (m2 < m1) || (m2 == m1 && S.bG[j2] < S.bG[j1]);
                                                    }
                                                    if (better) { drop = true; break; }
                                                }
                                            }
                                            p_u = uint32_t(nxt_a[p_u]);
                                        }
                                    }
                                } else {
                                    const uint32_t j1 = low >> uint32_t(KS);
                                    const uint32_t g1 = S.bG[j1];
                                    const uint32_t uv = ((g1 & TG::MASK_B) << uint32_t(KS)) | (low & TG::SYM_MASK);
                                    uint32_t p_u = atomic_load_explicit(&hhead_b[(uv * 0x9E3779B1u) >> (32 - TG::HHB)], memory_order_relaxed);
                                    if (!(p_u == uint32_t(i) && nxt_a[i] == 0xFFFFu)) {
                                        while (p_u != 0xFFFFFFFFu && p_u != 0xFFFFu) {
                                            if (p_u != uint32_t(i)) {
                                                const uint64_t kv2 = S.buf[p_u];
                                                const uint32_t low2 = uint32_t(kv2);
                                                if (((low2 ^ low) & TG::SYM_MASK) == 0u) {
                                                    const uint32_t j2 = low2 >> uint32_t(KS);
                                                    const uint32_t g2 = S.bG[j2];
                                                    if (((g2 ^ g1) & TG::MASK_B) == 0u) {
                                                        const uint32_t cost2 = uint32_t(kv2 >> 32);
                                                        bool better = cost2 < cost;
                                                        if (cost2 == cost) {
                                                            const uint32_t m1 = as_type<uint32_t>(S.bM[j1]);
                                                            const uint32_t m2 = as_type<uint32_t>(S.bM[j2]);
                                                            better = (m2 < m1) || (m2 == m1 && g2 < g1);
                                                        }
                                                        if (better) { drop = true; break; }
                                                    }
                                                }
                                            }
                                            p_u = uint32_t(nxt_a[p_u]);
                                        }
                                    }
                                }
                                if (drop) { dropm |= (1u << uint32_t(r)); nd++; }
                                else { l_min = min(l_min, cost); l_max = max(l_max, cost); }
                            }
                        }
                        nd = simd_sum(nd);
                        l_min = simd_min(l_min);
                        l_max = simd_max(l_max);
                        if (lane == 0u) {
                            if (nd) atomic_fetch_add_explicit(&S.ndrop, nd, memory_order_relaxed);
                            atomic_fetch_min_explicit(&S.umin, l_min, memory_order_relaxed);
                            atomic_fetch_max_explicit(&S.umax, l_max, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (int32_t r = 0; r < TG::RMAX; r++) {
                            const int32_t i = r * NT + int32_t(tid);
                            if (i < cnt && (((dropm >> uint32_t(r)) & 1u) != 0u)) S.buf[i] = 0xFFFFFFFFFFFFFFFFul;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        nu = cnt - atomic_load_explicit(&S.ndrop, memory_order_relaxed);
                    } else {
                        uint32_t l_min = 0x7F800000u, l_max = 0u;
                        for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                            const uint32_t uc = uint32_t(S.buf[i] >> 32);
                            l_min = min(l_min, uc); l_max = max(l_max, uc);
                        }
                        l_min = simd_min(l_min); l_max = simd_max(l_max);
                        if (lane == 0u) {
                            atomic_fetch_min_explicit(&S.umin, l_min, memory_order_relaxed);
                            atomic_fetch_max_explicit(&S.umax, l_max, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        nu = cnt;
                    }

                    if (nu > 0) {
                        rho = clamp(float(raw) / float(nu), 1.0f, 8.0f);
                        cal = clamp(float(raw) / ptarget, 0.0625f, 16.0f);
                    }
                    if (nu >= K || all_fit || S.T == QINF) { done = true; break; }
                    if (tid == 0u) S.T_lo = S.T;
                    ptarget = fmin(fmax(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (tile_failed || !done || nu <= 0) { tile_failed = true; break; }

                int32_t anc_mode = 0;
                device uint32_t* dst_ptr = nullptr;
                device const uint32_t* src_anc = nullptr;
                if (is_pass2) {
                    anc_mode = 0;
                    dst_ptr = bt_tile + uint64_t(t) * uint64_t(K);
                } else if (t < h - 1) {
                    anc_mode = 1;
                } else if (t == h - 1) {
                    anc_mode = 2;
                    dst_ptr = (t & 1) ? anc1 : anc0;
                } else {
                    anc_mode = 3;
                    src_anc = ((t - 1) & 1) ? anc1 : anc0;
                    dst_ptr = (t & 1) ? anc1 : anc0;
                }

                if (!run_select_beam_fn(S, false, cnt, nu, K, anc_mode, dst_ptr, src_anc, tid, lane, wid, below)) { tile_failed = true; break; }

                // Exact midpoint ancestor convergence early exit (pass 1): once all K survivors share one
                // midpoint ancestor at step t >= h, every future survivor descends from it -> o_state is fixed.
                if (anc_mode == 3 && t >= h + 2) {
                    const uint32_t amin = atomic_load_explicit(&S.anc_min, memory_order_relaxed);
                    const uint32_t amax = atomic_load_explicit(&S.anc_max, memory_order_relaxed);
                    if (amin == amax && amin != 0xFFFFFFFFu) {
                        if (tid == 0u) {
                            S.o_state = int32_t(amin);
                            S.early_done = 1;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        break;
                    }
                }

                if (tid == 0u) {
                    S.Kcur = min(nu, K);
                    const float mmin = as_type<float>(atomic_load_explicit(&S.umin_sel, memory_order_relaxed));
                    const float mmax = as_type<float>(atomic_load_explicit(&S.umax_sel, memory_order_relaxed));
                    S.Mmin = mmin; S.Mspan = fmax(mmax - mmin, 0.0f);
                    S.rho = rho;
                    if (!all_fit && S.T != QINF && cbits == 0) S.cal = cal;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tile_failed) break;

            if (pass == 0) {
                if (S.early_done == 0) {
                    const int32_t Kcur = S.Kcur;
                    uint64_t best = 0xFFFFFFFFFFFFFFFFul;
                    for (int32_t k = int32_t(tid); k < Kcur; k += NT) {
                        best = min(best, (uint64_t(as_type<uint32_t>(S.bM[k])) << 32) | uint64_t(S.bG[k]));
                    }
                    best = warp_min_u64(best);
                    threadgroup uint64_t* wbest = &S.buf[0];
                    if (lane == 0u) wbest[wid] = best;
                    if (tid == 0u) S.besti = -1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0u) {
                        best = (lane < uint32_t(TG::NW)) ? wbest[lane] : 0xFFFFFFFFFFFFFFFFul;
                        best = warp_min_u64(best);
                        if (lane == 0u) S.cut = best;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint64_t best_cut = S.cut;
                    const uint32_t gbest = uint32_t(best_cut);
                    for (int32_t k = int32_t(tid); k < Kcur; k += NT) {
                        if (S.bG[k] == gbest) S.besti = k;
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        if (best_cut >= 0x7F80000000000000ul || S.besti < 0) {
                            atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                        } else {
                            device const uint32_t* anc_final = (((n - 1) & 1) ? anc1 : anc0);
                            S.o_state = int32_t(anc_final[S.besti]);
                            atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (atomic_load_explicit(&S.flag, memory_order_relaxed) != 0) { tile_failed = true; break; }
                } else {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (tile_failed) {
            if (tid == 0u) status_out[b] = 2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        const uint32_t g_end = uint32_t(S.o_state) & TG::MASK_G;
        {
            const int32_t Kcur = S.Kcur;
            CloseKey best = {0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};
            if (KS == 8) {
                const uint32_t sf0 = (g_end >> 16) & 0xFFu;
                const uint32_t sf1 = (g_end >> 8) & 0xFFu;
                const uint32_t sf2 = g_end & 0xFFu;
                const int32_t b0 = 4 * t0;
                for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                    const uint32_t gj = S.bG[j];
                    const float mj = S.bM[j];
                    const uint32_t s0 = (gj << 8) | sf0;
                    const uint32_t u0 = s0 & 0xFFFFFFu;
                    const float c0 = mj + err4m(syav_word(s0 * a.K0[1], a.M1), X[xbase + uint64_t(b0)], X[xbase + uint64_t(b0+1)], X[xbase + uint64_t(b0+2)], X[xbase + uint64_t(b0+3)], a.K256, a.u256);
                    const uint32_t s1 = (u0 << 8) | sf1;
                    const uint32_t u1 = s1 & 0xFFFFFFu;
                    const float c1 = c0 + err4m(syav_word(s1 * a.K0[2], a.M1), X[xbase + uint64_t(b0+4)], X[xbase + uint64_t(b0+5)], X[xbase + uint64_t(b0+6)], X[xbase + uint64_t(b0+7)], a.K256, a.u256);
                    const uint32_t s2 = (u1 << 8) | sf2;
                    const float c2 = c1 + err4m(syav_word(s2 * a.K0[3], a.M1), X[xbase + uint64_t(b0+8)], X[xbase + uint64_t(b0+9)], X[xbase + uint64_t(b0+10)], X[xbase + uint64_t(b0+11)], a.K256, a.u256);
                    if (c2 < QINF) {
                        CloseKey cand = {as_type<uint32_t>(c2), as_type<uint32_t>(c1), u1,
                                         as_type<uint32_t>(c0), u0, as_type<uint32_t>(mj), gj, j};
                        if (close_better(cand, best)) best = cand;
                    }
                }
            } else if (KS == 10) {
                const uint32_t sf1 = (g_end >> 10) & 0x3FFu;
                const uint32_t sf2 = g_end & 0x3FFu;
                const int32_t b0 = 4 * t0;
                for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                    const uint32_t gj = S.bG[j];
                    const float mj = S.bM[j];
                    const uint32_t s1 = (gj << 10) | sf1;
                    const uint32_t u1 = s1 & 0x3FFFFFu;
                    const float c1 = mj + err4m(syav_word(s1 * a.K0[2], a.M1), X[xbase + uint64_t(b0)], X[xbase + uint64_t(b0+1)], X[xbase + uint64_t(b0+2)], X[xbase + uint64_t(b0+3)], a.K256, a.u256);
                    const uint32_t s2 = (u1 << 10) | sf2;
                    const float c2 = c1 + err4m(syav_word(s2 * a.K0[3], a.M1), X[xbase + uint64_t(b0+4)], X[xbase + uint64_t(b0+5)], X[xbase + uint64_t(b0+6)], X[xbase + uint64_t(b0+7)], a.K256, a.u256);
                    if (c2 < QINF) {
                        CloseKey cand = {as_type<uint32_t>(c2), as_type<uint32_t>(c1), u1,
                                         0u, 0u, as_type<uint32_t>(mj), gj, j};
                        if (close_better(cand, best)) best = cand;
                    }
                }
            } else {
                const uint32_t sf2 = g_end & 0xFFFu;
                const int32_t b0 = 4 * t0;
                for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                    const uint32_t gj = S.bG[j];
                    const float mj = S.bM[j];
                    const uint32_t s2 = (gj << 12) | sf2;
                    const float c2 = mj + err4m(syav_word(s2 * a.K0[3], a.M1), X[xbase + uint64_t(b0)], X[xbase + uint64_t(b0+1)], X[xbase + uint64_t(b0+2)], X[xbase + uint64_t(b0+3)], a.K256, a.u256);
                    if (c2 < QINF) {
                        CloseKey cand = {as_type<uint32_t>(c2), 0u, 0u, 0u, 0u, as_type<uint32_t>(mj), gj, j};
                        if (close_better(cand, best)) best = cand;
                    }
                }
            }
            best = warp_reduce_close(best);
            threadgroup CloseKey* wclose = reinterpret_cast<threadgroup CloseKey*>(&S.buf[0]);
            if (lane == 0u) wclose[wid] = best;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0u) {
                CloseKey wb = {0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};
                if (lane < uint32_t(TG::NW)) wb = wclose[lane];
                wb = warp_reduce_close(wb);
                if (lane == 0u) { S.besti = wb.j; S.ub = wb.c2; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup uint32_t* us = reinterpret_cast<threadgroup uint32_t*>(&S.buf[0]);
        threadgroup uint16_t* syms = reinterpret_cast<threadgroup uint16_t*>(&S.buf[64]);
        if (tid == 0u) {
            int32_t j = S.besti;
            if (S.ub >= 0x7F800000u || j < 0) {
                atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
            } else {
                if (KS == 8) {
                    syms[t0 + 0] = uint16_t((g_end >> 16) & 0xFFu);
                    syms[t0 + 1] = uint16_t((g_end >> 8) & 0xFFu);
                    syms[t0 + 2] = uint16_t(g_end & 0xFFu);
                } else if (KS == 10) {
                    syms[t0 + 0] = uint16_t((g_end >> 10) & 0x3FFu);
                    syms[t0 + 1] = uint16_t(g_end & 0x3FFu);
                } else {
                    syms[t0 + 0] = uint16_t(g_end & 0xFFFu);
                }
                for (int32_t t = t0 - 1; t >= 0; t--) {
                    const uint32_t entry = bt_tile[uint64_t(t) * uint64_t(K) + uint64_t(j)];
                    syms[t] = uint16_t(entry & TG::SYM_MASK);
                    j = int32_t(entry >> uint32_t(KS));
                }
                uint32_t g = g_end;
                for (int32_t t = 0; t < n; t++) {
                    g = ((g << uint32_t(KS)) | uint32_t(syms[t])) & TG::MASK_G;
                    us[t] = g;
                }
                atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&S.flag, memory_order_relaxed) != 0) {
            if (tid == 0u) status_out[b] = 2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        for (int32_t t = int32_t(tid); t < n; t += NT) {
            const uint32_t prev = (t == 0) ? g_end : us[t - 1];
            const uint32_t st32 = (prev << uint32_t(KS)) | (us[t] & TG::SYM_MASK);
            states_out[uint64_t(b) * uint64_t(n) + uint64_t(t)] = int64_t(st32);
        }
        if (tid == 0u) status_out[b] = 0;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

#define DEFINE_SYAV_KERNEL(NAME, KS, NT, CAP, UNR) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device uint32_t* bt_pool [[buffer(1)]], \
    device int64_t* states_out [[buffer(2)]], \
    device int32_t* status_out [[buffer(3)]], \
    device atomic_int* tile_ctr [[buffer(4)]], \
    constant SyAvFusedParams& a [[buffer(5)]], \
    uint32_t tid [[thread_index_in_threadgroup]], \
    uint32_t lane [[thread_index_in_simdgroup]], \
    uint32_t wid [[simdgroup_index_in_threadgroup]], \
    uint32_t gid [[threadgroup_position_in_grid]] \
) { \
    threadgroup SyAvTG<KS, NT, CAP> S; \
    syav_fused_impl<KS, NT, CAP, UNR>(X, bt_pool, states_out, status_out, tile_ctr, a, S, tid, lane, wid, gid); \
}

DEFINE_SYAV_KERNEL(syav_fused_ks8_nt256,  8,  256,  96, 2)
DEFINE_SYAV_KERNEL(syav_fused_ks10_nt256, 10, 256,  96, 2)
DEFINE_SYAV_KERNEL(syav_fused_ks12_nt160, 12, 160, 192, 4)
DEFINE_SYAV_KERNEL(syav_fused_ks8_nt160,  8,  160, 192, 2)
DEFINE_SYAV_KERNEL(syav_fused_ks10_nt160, 10, 160, 192, 2)
DEFINE_SYAV_KERNEL(syav_fused_ks12_nt128, 12, 128, 256, 4)
