// SPDX-License-Identifier: Apache-2.0
// FITQ plain8 lazy block & refit kernels: 1-warp-per-row register-resident implementation.
//
// Every arithmetic step is the exact IEEE single-precision operation PyTorch performs for the same
// expression, with explicit round-to-nearest intrinsics so nothing is contracted into an FMA:
//   torch.round(w / s) + 128      -> __fadd_rn(rintf(__fdiv_rn(w, s)), 128)
//   torch.clamp(., 1, 255)        -> NaN passes through, else fminf(fmaxf(., 1), 255)
//   s * (u - 128)                 -> __fmul_rn(s, __fsub_rn(u, 128))
//   (w - q) / U[j, j]             -> __fdiv_rn(__fsub_rn(w, q), U[j, j])
//   W1[:, j+1:] -= e @ U[j, j+1:] -> __fsub_rn(w, __fmul_rn(e, u))
#include "fitq2_common.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int PLAIN8_MAX_BLOCK = 128;
constexpr int PLAIN8_WARPS_PER_CTA = 8;    // 8 rows/CTA, 256 thr/CTA, 16.1 KiB SMEM -> 100% occupancy & 2x U reuse
constexpr int PLAIN8_THREADS = PLAIN8_WARPS_PER_CTA * 32;
constexpr unsigned FULL_MASK = 0xFFFFFFFFu;

// 1 warp (32 threads) owns 1 row of width <= 128 columns: each lane holds up to 4 columns in registers
// (wr[k] = column 32*k + lane), giving 100% coalesced 128B global loads/stores and 1-cycle shuffle broadcasts.
// U[i1+seg*32 : i1+(seg+1)*32, i1 : i1+width] is staged once per CTA in 16 KiB SMEM with
// coalesced loads for both column-major (u_row==1) and row-major (u_col==1) layouts.
__global__ void __launch_bounds__(PLAIN8_THREADS) fitq_plain8_block_warp_kernel(
    const float* __restrict__ W,
    const float* __restrict__ s,
    const float* __restrict__ U_base,
    int32_t* __restrict__ status,
    int64_t u_row,
    int64_t u_col,
    uint8_t* __restrict__ u8,
    float* __restrict__ Q,
    float* __restrict__ E,
    int rows,
    int cols,
    int i1,
    int width) {
  __shared__ float sm_u[32][129];  // +1 pad eliminates 32-way bank conflicts on column-major staging
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x * PLAIN8_WARPS_PER_CTA + wid;
  const bool active = (r < rows);
  const int64_t row_off = active ? (int64_t)r * cols + i1 : 0;
  const float* const W_row = W + row_off;
  const float sr = active ? __ldg(&s[r]) : 1.0f;
  const float* U_mat = U_base;

  float wr0 = (active && lane < width) ? __ldg(&W_row[lane]) : 0.0f;
  float wr1 = (active && lane + 32 < width) ? __ldg(&W_row[lane + 32]) : 0.0f;
  float wr2 = (active && lane + 64 < width) ? __ldg(&W_row[lane + 64]) : 0.0f;
  float wr3 = (active && lane + 96 < width) ? __ldg(&W_row[lane + 96]) : 0.0f;

  uint8_t u_out0 = 0, u_out1 = 0, u_out2 = 0, u_out3 = 0;
  float q_out0 = 0.0f, q_out1 = 0.0f, q_out2 = 0.0f, q_out3 = 0.0f;
  float e_out0 = 0.0f, e_out1 = 0.0f, e_out2 = 0.0f, e_out3 = 0.0f;

  const int n_seg = (width + 31) >> 5;
  for (int seg = 0; seg < n_seg; ++seg) {
    const int j0 = seg << 5;
    const int j_end = (j0 + 32 < width) ? (j0 + 32) : width;

    {
      if (seg > 0) __syncthreads();
      if (u_row == 1) {
        // Column-major U (native solve_triangular().flip().float()): coalesce along row (lane)
        const int r_loc = lane;
        const int g_row = i1 + j0 + r_loc;
        if (j0 + r_loc < j_end) {
          for (int c = j0 + wid; c < width; c += PLAIN8_WARPS_PER_CTA) {
            sm_u[r_loc][c] = __ldg(&U_mat[(int64_t)g_row + (int64_t)(i1 + c) * u_col]);
          }
        }
      } else {
        // Row-major or general stride U: coalesce along column (lane)
        for (int r_loc = wid; j0 + r_loc < j_end; r_loc += PLAIN8_WARPS_PER_CTA) {
          const float* const urow = U_mat + (int64_t)(i1 + j0 + r_loc) * u_row + (int64_t)i1 * u_col;
          for (int c0 = j0; c0 < width; c0 += 32) {
            const int c = c0 + lane;
            if (c < width) sm_u[r_loc][c] = __ldg(&urow[(int64_t)c * u_col]);
          }
        }
      }
      __syncthreads();
    }

    if (active) {
      for (int j = j0; j < j_end; ++j) {
        const int j_loc = j - j0;
        const int owner = j & 31;
        float e = 0.0f;
        if (lane == owner) {
          const float wb = (seg == 0) ? wr0 : (seg == 1 ? wr1 : (seg == 2 ? wr2 : wr3));
          float u = __fadd_rn(rintf(__fdiv_rn(wb, sr)), 128.0f);
          if (!isnan(u)) u = fminf(fmaxf(u, 1.0f), 255.0f);
          const float qb = __fmul_rn(sr, __fsub_rn(u, 128.0f));
          if (!isfinite(wb)) atomicOr(status, 1);
          if (!isfinite(qb)) atomicOr(status, 2);
          if (seg == 0) { u_out0 = (uint8_t)u; q_out0 = qb; }
          else if (seg == 1) { u_out1 = (uint8_t)u; q_out1 = qb; }
          else if (seg == 2) { u_out2 = (uint8_t)u; q_out2 = qb; }
          else { u_out3 = (uint8_t)u; q_out3 = qb; }
          {
            const float ujj = sm_u[j_loc][j];
            e = __fdiv_rn(__fsub_rn(wb, qb), ujj);
            if (seg == 0) e_out0 = e;
            else if (seg == 1) e_out1 = e;
            else if (seg == 2) e_out2 = e;
            else e_out3 = e;
          }
        }
        {
          e = __shfl_sync(FULL_MASK, e, owner);
          if (seg == 0) {
            if (lane > j && lane < width) wr0 = __fsub_rn(wr0, __fmul_rn(e, sm_u[j_loc][lane]));
            if (lane + 32 < width) wr1 = __fsub_rn(wr1, __fmul_rn(e, sm_u[j_loc][lane + 32]));
            if (lane + 64 < width) wr2 = __fsub_rn(wr2, __fmul_rn(e, sm_u[j_loc][lane + 64]));
            if (lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          } else if (seg == 1) {
            if (lane + 32 > j && lane + 32 < width) wr1 = __fsub_rn(wr1, __fmul_rn(e, sm_u[j_loc][lane + 32]));
            if (lane + 64 < width) wr2 = __fsub_rn(wr2, __fmul_rn(e, sm_u[j_loc][lane + 64]));
            if (lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          } else if (seg == 2) {
            if (lane + 64 > j && lane + 64 < width) wr2 = __fsub_rn(wr2, __fmul_rn(e, sm_u[j_loc][lane + 64]));
            if (lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          } else {
            if (lane + 96 > j && lane + 96 < width) wr3 = __fsub_rn(wr3, __fmul_rn(e, sm_u[j_loc][lane + 96]));
          }
        }
      }
    }
  }

  if (!active) return;

  uint8_t* const u8_row = u8 + row_off;
  float* const Q_row = Q + row_off;
  float* const E_row = E + (int64_t)r * width;

  if (lane < width) {
    u8_row[lane] = u_out0;
    Q_row[lane] = q_out0;
    E_row[lane] = e_out0;
  }
  if (lane + 32 < width) {
    u8_row[lane + 32] = u_out1;
    Q_row[lane + 32] = q_out1;
    E_row[lane + 32] = e_out1;
  }
  if (lane + 64 < width) {
    u8_row[lane + 64] = u_out2;
    Q_row[lane + 64] = q_out2;
    E_row[lane + 64] = e_out2;
  }
  if (lane + 96 < width) {
    u8_row[lane + 96] = u_out3;
    Q_row[lane + 96] = q_out3;
    E_row[lane + 96] = e_out3;
  }
}

// Certified fused FP64 row-scale refit reduction for FITQ 2.0 plain8 (FP32 row scales):
// 1 warp per row, 0 temporary FP64 global tensors, IEEE directed-rounding interval certification.
__global__ void __launch_bounds__(PLAIN8_THREADS) fitq_plain8_refit_reduce_kernel(
    const float* __restrict__ qH,
    const float* __restrict__ W_ref,
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_in,
    float* __restrict__ s_out,
    int32_t* __restrict__ ambiguous,
    int64_t total_rows,
    int cols) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row_id = (int64_t)blockIdx.x * PLAIN8_WARPS_PER_CTA + wid;
  if (row_id >= total_rows) return;

  const size_t base = (size_t)row_id * (size_t)cols;
  const float* const qH_r = qH + base;
  const float* const W_r = W_ref + base;
  const uint8_t* const u_r = u8 + base;

  double num = 0.0;
  double den = 0.0;
  double num_abs = 0.0;
  double den_abs = 0.0;
  int c = lane;
  for (; c + 96 < cols; c += 128) {
    const double h0 = (double)__ldg(&qH_r[c]);
    const double h1 = (double)__ldg(&qH_r[c + 32]);
    const double h2 = (double)__ldg(&qH_r[c + 64]);
    const double h3 = (double)__ldg(&qH_r[c + 96]);
    const double p0 = __dmul_rn(h0, (double)__ldg(&W_r[c]));
    const double q0 = __dmul_rn(h0, (double)((int)__ldg(&u_r[c]) - 128));
    const double p1 = __dmul_rn(h1, (double)__ldg(&W_r[c + 32]));
    const double q1 = __dmul_rn(h1, (double)((int)__ldg(&u_r[c + 32]) - 128));
    const double p2 = __dmul_rn(h2, (double)__ldg(&W_r[c + 64]));
    const double q2 = __dmul_rn(h2, (double)((int)__ldg(&u_r[c + 64]) - 128));
    const double p3 = __dmul_rn(h3, (double)__ldg(&W_r[c + 96]));
    const double q3 = __dmul_rn(h3, (double)((int)__ldg(&u_r[c + 96]) - 128));
    num = __dadd_rn(num, p0);
    den = __dadd_rn(den, q0);
    num_abs = __dadd_rn(num_abs, fabs(p0));
    den_abs = __dadd_rn(den_abs, fabs(q0));
    num = __dadd_rn(num, p1);
    den = __dadd_rn(den, q1);
    num_abs = __dadd_rn(num_abs, fabs(p1));
    den_abs = __dadd_rn(den_abs, fabs(q1));
    num = __dadd_rn(num, p2);
    den = __dadd_rn(den, q2);
    num_abs = __dadd_rn(num_abs, fabs(p2));
    den_abs = __dadd_rn(den_abs, fabs(q2));
    num = __dadd_rn(num, p3);
    den = __dadd_rn(den, q3);
    num_abs = __dadd_rn(num_abs, fabs(p3));
    den_abs = __dadd_rn(den_abs, fabs(q3));
  }
  for (; c < cols; c += 32) {
    const double h = (double)__ldg(&qH_r[c]);
    const double p = __dmul_rn(h, (double)__ldg(&W_r[c]));
    const double q = __dmul_rn(h, (double)((int)__ldg(&u_r[c]) - 128));
    num = __dadd_rn(num, p);
    den = __dadd_rn(den, q);
    num_abs = __dadd_rn(num_abs, fabs(p));
    den_abs = __dadd_rn(den_abs, fabs(q));
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    num = __dadd_rn(num, __shfl_xor_sync(FULL_MASK, num, off));
    den = __dadd_rn(den, __shfl_xor_sync(FULL_MASK, den, off));
    num_abs = __dadd_rn(num_abs, __shfl_xor_sync(FULL_MASK, num_abs, off));
    den_abs = __dadd_rn(den_abs, __shfl_xor_sync(FULL_MASK, den_abs, off));
  }

  if (lane == 0) {
    const float s_old = s_in[row_id];
    auto mark_ambig = [&]() {
      atomicExch(ambiguous, 1);
      s_out[row_id] = s_old;
    };
    if (!isfinite(num) || !isfinite(den) || !isfinite(num_abs) || !isfinite(den_abs) || !isfinite(s_old)) {
      mark_ambig();
      return;
    }
    const double factor = (double)(cols > 0 ? cols : 1) * 0x1.0p-50;
    const double err_n = __dmul_ru(factor, num_abs);
    const double err_d = __dmul_ru(factor, den_abs);
    const double n_lo = __dsub_rd(num, err_n);
    const double n_hi = __dadd_ru(num, err_n);
    const double d_lo = __dsub_rd(den, err_d);
    const double d_hi = __dadd_ru(den, err_d);

    if (n_hi <= 0.0 || d_hi <= 0.0) {
      s_out[row_id] = s_old;
      return;
    }
    if (!(n_lo > 0.0 && d_lo > 0.0)) {
      mark_ambig();
      return;
    }
    const double dl_c = (d_lo > 1e-30) ? d_lo : 1e-30;
    const double dh_c = (d_hi > 1e-30) ? d_hi : 1e-30;
    const float raw_lo = __double2float_rn(__ddiv_rd(n_lo, dh_c));
    const float raw_hi = __double2float_rn(__ddiv_ru(n_hi, dl_c));
    if (!(raw_lo == raw_hi && isfinite(raw_lo))) {
      mark_ambig();
      return;
    }
    const float s_den = (s_old > 1e-30f) ? s_old : 1e-30f;
    float ratio = __fdiv_rn(raw_lo, s_den);
    if (!isnan(ratio)) ratio = fminf(fmaxf(ratio, 0.8f), 1.25f);
    const float s_cand = (s_old > 0.0f) ? __fmul_rn(s_old, ratio) : s_old;
    if (!isfinite(s_cand) || !(s_cand >= 0x1.0p-126f)) {
      s_out[row_id] = s_old;
      return;
    }
    const double s_old_d = (double)s_old;
    const double s_cand_d = (double)s_cand;
    const double diff_s = s_cand_d - s_old_d;
    if (diff_s == 0.0) {
      s_out[row_id] = s_cand;
      return;
    }
    const double sum_s = s_cand_d + s_old_d;
    const double t1_lo = __dmul_rd(sum_s, d_lo);
    const double t1_hi = __dmul_ru(sum_s, d_hi);
    const double t2_lo = __dmul_rd(2.0, n_lo);
    const double t2_hi = __dmul_ru(2.0, n_hi);
    const double in_lo = __dsub_rd(t1_lo, t2_hi);
    const double in_hi = __dsub_ru(t1_hi, t2_lo);
    if (diff_s > 0.0) {
      if (in_hi <= 0.0) s_out[row_id] = s_cand;
      else if (in_lo > 0.0) s_out[row_id] = s_old;
      else mark_ambig();
    } else {
      if (in_lo >= 0.0) s_out[row_id] = s_cand;
      else if (in_hi < 0.0) s_out[row_id] = s_old;
      else mark_ambig();
    }
  }
}

}  // namespace

void fitq_plain8_block(
    at::Tensor W,
    at::Tensor s,
    at::Tensor U,
    at::Tensor u8,
    at::Tensor Q,
    at::Tensor E,
    int64_t i1,
    int64_t i2,
    at::Tensor status) {
  TORCH_CHECK(status.device() == W.device() && status.scalar_type() == at::kInt && status.numel() == 1,
              "fitq_plain8_block: invalid status");
  TORCH_CHECK(W.is_cuda() && W.dim() == 2 && W.scalar_type() == at::kFloat && W.is_contiguous(),
              "fitq_plain8_block: W must be a contiguous CUDA fp32 matrix");
  const int64_t rows = W.size(0), cols = W.size(1), width = i2 - i1;
  TORCH_CHECK(0 <= i1 && i1 < i2 && i2 <= cols && width <= PLAIN8_MAX_BLOCK,
              "fitq_plain8_block: block columns out of range");
  TORCH_CHECK(rows < (int64_t)1 << 31 && cols < (int64_t)1 << 31, "fitq_plain8_block: matrix too large");
  auto same = [&](const at::Tensor& x, at::ScalarType type, int64_t r, int64_t c, const char* name,
                  bool strided = false) {
    TORCH_CHECK(x.device() == W.device() && x.scalar_type() == type && (strided || x.is_contiguous())
                    && x.dim() == 2 && x.size(0) == r && x.size(1) == c,
                "fitq_plain8_block: bad ", name);
  };
  same(s, at::kFloat, rows, 1, "s");
  same(u8, at::kByte, rows, cols, "u8");
  same(Q, at::kFloat, rows, cols, "Q");
  same(U, at::kFloat, cols, cols, "U", true);
  same(E, at::kFloat, rows, width, "E");
  if (rows == 0) return;
  const at::cuda::OptionalCUDAGuard guard(W.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)((rows + PLAIN8_WARPS_PER_CTA - 1) / PLAIN8_WARPS_PER_CTA), 1u, 1u);
  fitq_plain8_block_warp_kernel<<<grid, PLAIN8_THREADS, 0, stream>>>(
      W.data_ptr<float>(), s.data_ptr<float>(), U.data_ptr<float>(), status.data_ptr<int32_t>(),
      U.stride(0), U.stride(1), u8.data_ptr<uint8_t>(), Q.data_ptr<float>(), E.data_ptr<float>(),
      (int)rows, (int)cols, (int)i1, (int)width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<at::Tensor> fitq_plain8_refit_reduce(
    at::Tensor qH,
    at::Tensor W_ref,
    at::Tensor u8,
    at::Tensor s) {
  TORCH_CHECK(qH.is_cuda() && qH.scalar_type() == at::kFloat && qH.is_contiguous() && qH.dim() == 2,
              "fitq_plain8_refit_reduce: qH must be contiguous CUDA fp32 2D");
  TORCH_CHECK(W_ref.device() == qH.device() && W_ref.scalar_type() == at::kFloat && W_ref.is_contiguous()
                  && W_ref.sizes() == qH.sizes(),
              "fitq_plain8_refit_reduce: bad W_ref");
  TORCH_CHECK(u8.device() == qH.device() && u8.scalar_type() == at::kByte && u8.is_contiguous()
                  && u8.sizes() == qH.sizes(),
              "fitq_plain8_refit_reduce: bad u8");
  const int64_t cols = qH.size(qH.dim() - 1);
  TORCH_CHECK(cols > 0 && cols <= INT_MAX - 128, "fitq_plain8_refit_reduce: invalid column count");
  const int64_t total_rows = qH.size(0);
  TORCH_CHECK(total_rows <= INT_MAX, "fitq_plain8_refit_reduce: too many rows");
  TORCH_CHECK(s.device() == qH.device() && s.scalar_type() == at::kFloat && s.is_contiguous()
                  && s.numel() == total_rows,
              "fitq_plain8_refit_reduce: bad s");
  auto s_out = at::empty_like(s);
  auto opts_i32 = torch::TensorOptions().dtype(at::kInt).device(qH.device());
  auto ambiguous = torch::zeros({1}, opts_i32);
  if (total_rows == 0) return {s_out, ambiguous};
  const at::cuda::OptionalCUDAGuard guard(qH.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const unsigned grid = (unsigned)((total_rows + PLAIN8_WARPS_PER_CTA - 1) / PLAIN8_WARPS_PER_CTA);
  fitq_plain8_refit_reduce_kernel<<<grid, PLAIN8_THREADS, 0, stream>>>(
      qH.data_ptr<float>(), W_ref.data_ptr<float>(), u8.data_ptr<uint8_t>(),
      s.data_ptr<float>(), s_out.data_ptr<float>(),
      ambiguous.data_ptr<int32_t>(),
      total_rows, (int)cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {s_out, ambiguous};
}

namespace {

// Certified fused FP64 row-scale refit + Q scaling (+ optional dQH) for FITQ 2.0 trellis codes (0.5-6 bpw):
// 1 warp per row, 0 temporary FP64 global tensors, IEEE directed-rounding interval certification.
__global__ void __launch_bounds__(PLAIN8_THREADS) fitq_trellis_refit_reduce_kernel(
    const float* __restrict__ qH,
    const float* __restrict__ W_ref,
    const float* __restrict__ Q_in,
    const float* __restrict__ s_in,
    float* __restrict__ s_out,
    float* __restrict__ Q_out,
    float* __restrict__ dQH_out,
    int32_t* __restrict__ ambiguous,
    int64_t total_rows,
    int cols,
    double lo,
    double hi,
    float f32_min) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row_id = (int64_t)blockIdx.x * PLAIN8_WARPS_PER_CTA + wid;
  if (row_id >= total_rows) return;

  const size_t base = (size_t)row_id * (size_t)cols;
  const float* const qH_r = qH + base;
  const float* const W_r = W_ref + base;
  const float* const Q_r = Q_in + base;

  double num = 0.0;
  double den = 0.0;
  double num_abs = 0.0;
  double den_abs = 0.0;
  int c = lane;
  for (; c + 96 < cols; c += 128) {
    const double h0 = (double)__ldg(&qH_r[c]);
    const double h1 = (double)__ldg(&qH_r[c + 32]);
    const double h2 = (double)__ldg(&qH_r[c + 64]);
    const double h3 = (double)__ldg(&qH_r[c + 96]);
    const double p0 = __dmul_rn(h0, (double)__ldg(&W_r[c]));
    const double q0 = __dmul_rn(h0, (double)__ldg(&Q_r[c]));
    const double p1 = __dmul_rn(h1, (double)__ldg(&W_r[c + 32]));
    const double q1 = __dmul_rn(h1, (double)__ldg(&Q_r[c + 32]));
    const double p2 = __dmul_rn(h2, (double)__ldg(&W_r[c + 64]));
    const double q2 = __dmul_rn(h2, (double)__ldg(&Q_r[c + 64]));
    const double p3 = __dmul_rn(h3, (double)__ldg(&W_r[c + 96]));
    const double q3 = __dmul_rn(h3, (double)__ldg(&Q_r[c + 96]));
    num = __dadd_rn(num, p0);
    den = __dadd_rn(den, q0);
    num_abs = __dadd_rn(num_abs, fabs(p0));
    den_abs = __dadd_rn(den_abs, fabs(q0));
    num = __dadd_rn(num, p1);
    den = __dadd_rn(den, q1);
    num_abs = __dadd_rn(num_abs, fabs(p1));
    den_abs = __dadd_rn(den_abs, fabs(q1));
    num = __dadd_rn(num, p2);
    den = __dadd_rn(den, q2);
    num_abs = __dadd_rn(num_abs, fabs(p2));
    den_abs = __dadd_rn(den_abs, fabs(q2));
    num = __dadd_rn(num, p3);
    den = __dadd_rn(den, q3);
    num_abs = __dadd_rn(num_abs, fabs(p3));
    den_abs = __dadd_rn(den_abs, fabs(q3));
  }
  for (; c < cols; c += 32) {
    const double h = (double)__ldg(&qH_r[c]);
    const double p = __dmul_rn(h, (double)__ldg(&W_r[c]));
    const double q = __dmul_rn(h, (double)__ldg(&Q_r[c]));
    num = __dadd_rn(num, p);
    den = __dadd_rn(den, q);
    num_abs = __dadd_rn(num_abs, fabs(p));
    den_abs = __dadd_rn(den_abs, fabs(q));
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    num = __dadd_rn(num, __shfl_xor_sync(FULL_MASK, num, off));
    den = __dadd_rn(den, __shfl_xor_sync(FULL_MASK, den, off));
    num_abs = __dadd_rn(num_abs, __shfl_xor_sync(FULL_MASK, num_abs, off));
    den_abs = __dadd_rn(den_abs, __shfl_xor_sync(FULL_MASK, den_abs, off));
  }

  int accept = 0;
  double alpha_eff = 1.0;
  if (lane == 0) {
    const float s_old = s_in[row_id];
    const double s_old_d = (double)s_old;
    float s_res = s_old;
    auto mark_ambig = [&]() {
      atomicExch(ambiguous, 1);
      accept = 0;
      s_res = s_old;
    };
    if (!isfinite(num) || !isfinite(den) || !isfinite(num_abs) || !isfinite(den_abs) || !isfinite(s_old)) {
      mark_ambig();
    } else {
      const double factor = (double)(cols > 0 ? cols : 1) * 0x1.0p-50;
      const double err_n = __dmul_ru(factor, num_abs);
      const double err_d = __dmul_ru(factor, den_abs);
      const double n_lo = __dsub_rd(num, err_n);
      const double n_hi = __dadd_ru(num, err_n);
      const double d_lo = __dsub_rd(den, err_d);
      const double d_hi = __dadd_ru(den, err_d);

      if (n_hi <= 0.0 || d_hi <= 0.0 || !(s_old_d > 0.0)) {
        accept = 0;
      } else if (!(n_lo > 0.0 && d_lo > 0.0)) {
        mark_ambig();
      } else {
        const double dl_c = (d_lo > 1e-30) ? d_lo : 1e-30;
        const double dh_c = (d_hi > 1e-30) ? d_hi : 1e-30;
        double a_lo = __ddiv_rd(n_lo, dh_c);
        double a_hi = __ddiv_ru(n_hi, dl_c);
        if (a_lo < lo) a_lo = lo;
        if (a_lo > hi) a_lo = hi;
        if (a_hi < lo) a_hi = lo;
        if (a_hi > hi) a_hi = hi;
        const float sc_lo = __double2float_rn(__dmul_rd(s_old_d, a_lo));
        const float sc_hi = __double2float_rn(__dmul_ru(s_old_d, a_hi));
        if (!(sc_lo == sc_hi && isfinite(sc_lo))) {
          mark_ambig();
        } else if (!(sc_lo >= f32_min)) {
          accept = 0;
        } else {
          const double s_den = (s_old_d > 1e-30) ? s_old_d : 1e-30;
          const double a_eff = __ddiv_rn((double)sc_lo, s_den);
          const double diff_a = __dsub_rn(a_eff, 1.0);
          if (diff_a == 0.0) {
            accept = 0;
          } else {
            const double sum_a = __dadd_rn(a_eff, 1.0);
            const double t1_lo = __dmul_rd(sum_a, d_lo);
            const double t1_hi = __dmul_ru(sum_a, d_hi);
            const double t2_lo = __dmul_rd(2.0, n_lo);
            const double t2_hi = __dmul_ru(2.0, n_hi);
            const double in_lo = __dsub_rd(t1_lo, t2_hi);
            const double in_hi = __dsub_ru(t1_hi, t2_lo);
            if (diff_a > 0.0) {
              if (in_hi < 0.0) { accept = 1; alpha_eff = a_eff; s_res = sc_lo; }
              else if (in_lo >= 0.0) { accept = 0; }
              else { mark_ambig(); }
            } else {
              if (in_lo > 0.0) { accept = 1; alpha_eff = a_eff; s_res = sc_lo; }
              else if (in_hi <= 0.0) { accept = 0; }
              else { mark_ambig(); }
            }
          }
        }
      }
    }
    s_out[row_id] = s_res;
  }

  accept = __shfl_sync(FULL_MASK, accept, 0);
  alpha_eff = __shfl_sync(FULL_MASK, alpha_eff, 0);
  const float dalpha = accept ? __double2float_rn(__dsub_rn(alpha_eff, 1.0)) : 0.0f;

  float* const Q_o = Q_out + base;
  float* const dQH_o = (dQH_out != nullptr) ? (dQH_out + base) : nullptr;
  if (accept) {
    for (int j = lane; j < cols; j += 32) {
      Q_o[j] = __double2float_rn(__dmul_rn((double)__ldg(&Q_r[j]), alpha_eff));
      if (dQH_o != nullptr) {
        dQH_o[j] = __fmul_rn(__ldg(&qH_r[j]), dalpha);
      }
    }
  } else {
    for (int j = lane; j < cols; j += 32) {
      Q_o[j] = __ldg(&Q_r[j]);
      if (dQH_o != nullptr) {
        dQH_o[j] = 0.0f;
      }
    }
  }
}

// Zero-temp-VRAM deterministic multi-block FP64 dot + abs-dot reduction across [K, L] FP32 tensors.
// Uses grid=(S, K) so both small-K/large-L (dense 4096x4096) and large-K (batched MoE) saturate all SMs.
__global__ void __launch_bounds__(PLAIN8_THREADS) fitq_batch_dot_abs_fp64_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    double* __restrict__ out_dot,
    double* __restrict__ out_abs,
    int64_t L,
    int64_t S) {
  const int64_t s = (int64_t)blockIdx.x;
  const int64_t k = (int64_t)blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const size_t base = (size_t)k * (size_t)L;
  const float* const Ak = A + base;
  const float* const Bk = B + base;

  const int64_t chunk = (L + S - 1) / S;
  const int64_t start = s * chunk;
  const int64_t end = (start + chunk < L) ? (start + chunk) : L;

  double acc = 0.0;
  double aacc = 0.0;
  for (int64_t i = start + tid; i < end; i += PLAIN8_THREADS) {
    const double p = __dmul_rn((double)__ldg(&Ak[i]), (double)__ldg(&Bk[i]));
    acc = __dadd_rn(acc, p);
    aacc = __dadd_rn(aacc, fabs(p));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc = __dadd_rn(acc, __shfl_xor_sync(FULL_MASK, acc, off));
    aacc = __dadd_rn(aacc, __shfl_xor_sync(FULL_MASK, aacc, off));
  }
  __shared__ double sm_dot[PLAIN8_WARPS_PER_CTA];
  __shared__ double sm_abs[PLAIN8_WARPS_PER_CTA];
  if (lane == 0) {
    sm_dot[wid] = acc;
    sm_abs[wid] = aacc;
  }
  __syncthreads();
  if (wid == 0) {
    double d = (lane < PLAIN8_WARPS_PER_CTA) ? sm_dot[lane] : 0.0;
    double a = (lane < PLAIN8_WARPS_PER_CTA) ? sm_abs[lane] : 0.0;
    #pragma unroll
    for (int off = PLAIN8_WARPS_PER_CTA >> 1; off > 0; off >>= 1) {
      d = __dadd_rn(d, __shfl_xor_sync(FULL_MASK, d, off));
      a = __dadd_rn(a, __shfl_xor_sync(FULL_MASK, a, off));
    }
    if (lane == 0) {
      out_dot[k * S + s] = d;
      out_abs[k * S + s] = a;
    }
  }
}

// One thread per state across ALL FITQ 2.0 codes (V = 4, 8, 16; any nsteps).
// Decodes directly into normalized FP32 values via float4 stores without intermediate byte/int64 tensors.
__global__ void decode_norm_kernel(
    const int64_t* __restrict__ states,
    float4* __restrict__ out,
    int64_t total,
    int64_t nsteps,
    int phase,
    int mode,
    int V,
    int f_bits,
    int sc,
    int delta,
    float centre,
    float unit) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int t = (int)(idx % nsteps);
  const int ph = (t + phase) & 3;
  const uint64_t packed = (uint64_t)states[idx];
  const uint32_t s = (uint32_t)(packed & 0xFFFFFFFFull);
  const uint32_t fp = (uint32_t)((packed >> 32) & 0xFFFFull);
  const int nq = V >> 2;
  float4* dst = out + (size_t)idx * (size_t)nq;
  for (int q = 0; q < nq; ++q) {
    const uint32_t cw = fitq2_coarse_eval_q(s, ph, mode, q);
    float vals[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int cv = (int)((cw >> (8 * e)) & 0xFFu);
      const int fv = (f_bits > 0 && q == 0) ? (int)((fp >> (4 * e)) & 0xFu) : 0;
      vals[e] = __fmul_rn(__fsub_rn((float)(uint8_t)(sc * cv + delta * fv), centre), unit);
    }
    dst[q] = make_float4(vals[0], vals[1], vals[2], vals[3]);
  }
}

at::Tensor decode_norm(
    at::Tensor states, int phase, int mode, int V, int f_bits, int sc, int delta, float centre, float unit) {
  TORCH_CHECK(states.is_cuda() && states.scalar_type() == at::kLong && states.is_contiguous() && states.dim() >= 1,
              "decode_norm: expected contiguous CUDA int64 states [..., nsteps]");
  TORCH_CHECK(fitq2_is_valid_mode_v(mode, V) && f_bits >= 0 && f_bits <= 4
                  && sc > 0 && sc <= 255 && delta >= 0 && delta <= 255,
              "decode_norm: unsupported FITQ 2.0 code parameters");
  const int64_t nsteps = states.size(-1);
  TORCH_CHECK(nsteps > 0, "decode_norm: nsteps must be positive");
  const int64_t total = states.numel();
  const at::cuda::OptionalCUDAGuard guard(states.device());
  auto sizes = states.sizes().vec();
  sizes.push_back(V);
  auto out = at::empty(sizes, states.options().dtype(at::kFloat));
  if (total > 0) {
    const dim3 grid((unsigned)((total + 255) / 256), 1u, 1u);
    decode_norm_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        states.data_ptr<int64_t>(), reinterpret_cast<float4*>(out.data_ptr<float>()),
        total, nsteps, phase & 3, mode, V, f_bits, sc, delta, centre, unit);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

at::Tensor decode_v4(at::Tensor states, int phase, int mode, int sc, int delta, float centre, float unit) {
  TORCH_CHECK(states.is_cuda() && states.scalar_type() == at::kLong && states.is_contiguous()
                  && states.dim() >= 1 && states.size(-1) == 64 && states.numel() <= INT_MAX - 256,
              "decode_v4: expected contiguous CUDA int64 states [..., 64]");
  TORCH_CHECK(mode >= 1 && mode <= 3 && sc > 0 && sc <= 255 && delta >= 0 && delta <= 255,
              "decode_v4: unsupported code");
  return decode_norm(states, phase, mode, 4, delta > 0 ? 4 : 0, sc, delta, centre, unit);
}

std::vector<at::Tensor> fitq_trellis_refit_reduce(
    at::Tensor qH,
    at::Tensor W_ref,
    at::Tensor Q_in,
    at::Tensor s,
    double lo,
    double hi,
    double f32_min,
    bool need_dqh) {
  TORCH_CHECK(qH.is_cuda() && qH.scalar_type() == at::kFloat && qH.is_contiguous() && qH.dim() == 2,
              "fitq_trellis_refit_reduce: qH must be contiguous CUDA fp32 2D");
  TORCH_CHECK(W_ref.device() == qH.device() && W_ref.scalar_type() == at::kFloat && W_ref.is_contiguous()
                  && W_ref.sizes() == qH.sizes(),
              "fitq_trellis_refit_reduce: bad W_ref");
  TORCH_CHECK(Q_in.device() == qH.device() && Q_in.scalar_type() == at::kFloat && Q_in.is_contiguous()
                  && Q_in.sizes() == qH.sizes(),
              "fitq_trellis_refit_reduce: bad Q_in");
  const int64_t total_rows = qH.size(0);
  const int64_t cols = qH.size(1);
  TORCH_CHECK(cols > 0 && cols <= INT_MAX - 128, "fitq_trellis_refit_reduce: invalid column count");
  TORCH_CHECK(total_rows <= INT_MAX, "fitq_trellis_refit_reduce: too many rows");
  TORCH_CHECK(s.device() == qH.device() && s.scalar_type() == at::kFloat && s.is_contiguous()
                  && s.numel() == total_rows,
              "fitq_trellis_refit_reduce: bad s");
  auto s_out = at::empty_like(s);
  auto Q_out = at::empty_like(Q_in);
  auto dQH_out = need_dqh ? at::empty_like(qH) : at::empty({0}, qH.options());
  auto opts_i32 = torch::TensorOptions().dtype(at::kInt).device(qH.device());
  auto ambiguous = torch::zeros({1}, opts_i32);
  if (total_rows == 0) return {s_out, Q_out, dQH_out, ambiguous};
  const at::cuda::OptionalCUDAGuard guard(qH.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const unsigned grid = (unsigned)((total_rows + PLAIN8_WARPS_PER_CTA - 1) / PLAIN8_WARPS_PER_CTA);
  fitq_trellis_refit_reduce_kernel<<<grid, PLAIN8_THREADS, 0, stream>>>(
      qH.data_ptr<float>(), W_ref.data_ptr<float>(), Q_in.data_ptr<float>(),
      s.data_ptr<float>(), s_out.data_ptr<float>(), Q_out.data_ptr<float>(),
      need_dqh ? dQH_out.data_ptr<float>() : nullptr,
      ambiguous.data_ptr<int32_t>(),
      total_rows, (int)cols, lo, hi, (float)f32_min);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {s_out, Q_out, dQH_out, ambiguous};
}

std::vector<at::Tensor> fitq_batch_dot_abs_fp64(at::Tensor A, at::Tensor B) {
  TORCH_CHECK(A.is_cuda() && A.scalar_type() == at::kFloat && A.is_contiguous() && A.dim() >= 2,
              "fitq_batch_dot_abs_fp64: A must be contiguous CUDA fp32 >= 2D");
  TORCH_CHECK(B.device() == A.device() && B.scalar_type() == at::kFloat && B.is_contiguous() && B.sizes() == A.sizes(),
              "fitq_batch_dot_abs_fp64: B shape/dtype mismatch");
  const int64_t K = A.size(0);
  const int64_t L = A.numel() / (K > 0 ? K : 1);
  auto opts_f64 = torch::TensorOptions().dtype(at::kDouble).device(A.device());
  if (K == 0 || L == 0) {
    return {torch::zeros({K}, opts_f64), torch::zeros({K}, opts_f64)};
  }
  const at::cuda::OptionalCUDAGuard guard(A.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  // Target >= 256 blocks total so both small-K (dense) and large-K (MoE) saturate all SMs.
  const int64_t max_s = (L + 4095) / 4096;
  int64_t S = (K < 256) ? ((256 + K - 1) / K) : 1;
  if (S > max_s) S = max_s;
  if (S < 1) S = 1;
  if (S > 256) S = 256;
  auto part_dot = at::empty({K, S}, opts_f64);
  auto part_abs = at::empty({K, S}, opts_f64);
  const dim3 grid((unsigned)S, (unsigned)K, 1u);
  fitq_batch_dot_abs_fp64_kernel<<<grid, PLAIN8_THREADS, 0, stream>>>(
      A.data_ptr<float>(), B.data_ptr<float>(),
      part_dot.data_ptr<double>(), part_abs.data_ptr<double>(), L, S);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (S == 1) {
    return {part_dot.squeeze(1), part_abs.squeeze(1)};
  }
  return {part_dot.sum(1), part_abs.sum(1)};
}

// =================================================================================================
// Fused deterministic two-sided wavefront GEMM kernels (Step 1 Fg, Step 2 X, Step 5 E & Gm_col +=)
// Fixed-K accumulation order guarantees 0-bit parity across all batch sizes (B=1 == B=48).
// =================================================================================================

constexpr int TS_THREADS = 256;  // 16 x 16 tile -> 1 thread per (r, j)

template <bool UOA_CM>
__global__ void __launch_bounds__(TS_THREADS) fitq_twosided_step1_fg_kernel(
    const float* __restrict__ W_s,
    const float* __restrict__ Uo_s,
    const float* __restrict__ Gm_col,
    float* __restrict__ Xg_out,
    int B,
    int C,
    int m,
    int n,
    int k_end) {
  __shared__ float sm_u[16][17];
  __shared__ float sm_g[16][17];
  const int c = (int)blockIdx.x;
  const int b = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int r = tid >> 4;
  const int j = tid & 15;

  const int64_t w_off = ((int64_t)(b * 16 + r) * n) + (int64_t)c * 16 + j;
  float acc = 0.0f;
  if (k_end > 0) {
    const float* const uo_b = Uo_s + (int64_t)b * 16 * m;
    const float* const gm_cb = Gm_col + (int64_t)(c * B + b) * m * 16;
    for (int k0 = 0; k0 < k_end; k0 += 16) {
      sm_g[r][j] = __ldg(&gm_cb[(int64_t)(k0 + r) * 16 + j]);
      if constexpr (!UOA_CM) {
        sm_u[r][j] = __ldg(&uo_b[(int64_t)r * m + (k0 + j)]);
      } else {
        sm_u[j][r] = __ldg(&uo_b[(int64_t)(k0 + r) * 16 + j]);
      }
      __syncthreads();
      #pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        acc = fmaf(sm_u[r][kk], sm_g[kk][j], acc);
      }
      if (k0 + 16 < k_end) __syncthreads();
    }
  }
  Xg_out[w_off] = __fsub_rn(__ldg(&W_s[w_off]), acc);
}

template <bool UOA_CM>
__global__ void __launch_bounds__(TS_THREADS) fitq_twosided_step2_wavefront_kernel(
    const float* __restrict__ W_all,
    const float* __restrict__ UoA_rev,
    const float* __restrict__ Gm_col,
    float* __restrict__ X_out,
    int a0,
    int c_hi,
    int R,
    int B,
    int m,
    int n) {
  __shared__ float sm_u[16][17];
  __shared__ float sm_g[16][17];
  const int t = (int)blockIdx.x;
  const int b = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int r = tid >> 4;
  const int j = tid & 15;

  const int a = a0 + t;
  const int c = c_hi - t;
  const int a_rev = R - 1 - a;
  const int k_end = (a + 1) * 16;

  const float* const uo_ab = UoA_rev + (int64_t)(a_rev * B + b) * 16 * m;
  const float* const gm_cb = Gm_col + (int64_t)(c * B + b) * m * 16;

  float acc = 0.0f;
  for (int k0 = 0; k0 < k_end; k0 += 16) {
    sm_g[r][j] = __ldg(&gm_cb[(int64_t)(k0 + r) * 16 + j]);
    if constexpr (!UOA_CM) {
      sm_u[r][j] = __ldg(&uo_ab[(int64_t)r * m + (k0 + j)]);
    } else {
      sm_u[j][r] = __ldg(&uo_ab[(int64_t)(k0 + r) * 16 + j]);
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      acc = fmaf(sm_u[r][kk], sm_g[kk][j], acc);
    }
    if (k0 + 16 < k_end) __syncthreads();
  }
  const int64_t w_off = ((int64_t)((a * B + b) * 16 + r) * n) + (int64_t)c * 16 + j;
  const int64_t x_off = ((int64_t)(t * B + b) * 16 + r) * 16 + j;
  X_out[x_off] = __fsub_rn(__ldg(&W_all[w_off]), acc);
}

__global__ void __launch_bounds__(TS_THREADS) fitq_twosided_step5_compute_e_kernel(
    const float* __restrict__ Uobinv_T,
    const float* __restrict__ err,
    const float* __restrict__ Uibinv_rev,
    float* __restrict__ E_out,
    int a0,
    int c_rev0,
    int B) {
  __shared__ float sm_a[16][17];
  __shared__ float sm_x[16][17];
  __shared__ float sm_b[16][17];
  const int t = (int)blockIdx.x;
  const int b = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int r = tid >> 4;
  const int j = tid & 15;

  const int tb = t * B + b;
  sm_a[r][j] = __ldg(&Uobinv_T[(int64_t)((a0 + t) * B + b) * 256 + r * 16 + j]);
  sm_x[r][j] = __ldg(&err[(int64_t)tb * 256 + r * 16 + j]);
  // Uibinv_rev has col-major inner stride (1, 16): element (row=j, col=r) is at r*16 + j.
  sm_b[j][r] = __ldg(&Uibinv_rev[(int64_t)((c_rev0 + t) * B + b) * 256 + r * 16 + j]);
  __syncthreads();

  float te = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    te = fmaf(sm_a[r][k], sm_x[k][j], te);
  }
  __syncthreads();
  sm_x[r][j] = te;
  __syncthreads();

  float ev = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    ev = fmaf(sm_x[r][k], sm_b[k][j], ev);
  }
  E_out[(int64_t)tb * 256 + r * 16 + j] = ev;
}

constexpr int TS_STEP5_CT = 4;

__global__ void __launch_bounds__(TS_THREADS) fitq_twosided_step5_feedback_kernel(
    const float* __restrict__ E,
    const float* __restrict__ Ui3_v,
    float* __restrict__ Gm_col,
    int a0,
    int c_hi,
    int B,
    int C,
    int m,
    int64_t stride_tb) {
  __shared__ float sm_e[16][17];
  __shared__ float sm_u[16][17];
  const int cg = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  const int b = (int)blockIdx.z;
  const int c_base = (c_hi - t) + cg * TS_STEP5_CT;
  if (c_base >= C) return;

  const int tid = (int)threadIdx.x;
  const int r = tid >> 4;
  const int j = tid & 15;
  const int tb = t * B + b;
  const int a = a0 + t;

  sm_e[r][j] = __ldg(&E[(int64_t)tb * 256 + r * 16 + j]);
  const float* const ui_tb = Ui3_v + (int64_t)tb * stride_tb;

  for (int off = 0; off < TS_STEP5_CT; ++off) {
    const int c_tgt = c_base + off;
    if (c_tgt >= C) break;
    // Ui3_v has col-major inner stride (1, 16): element (p=j, col=c_tgt*16+r) is at (c_tgt*16+r)*16 + j.
    sm_u[j][r] = __ldg(&ui_tb[(int64_t)(c_tgt * 16 + r) * 16 + j]);
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
      acc = fmaf(sm_e[r][p], sm_u[p][j], acc);
    }
    const int64_t g_off = ((int64_t)(c_tgt * B + b) * m + (int64_t)a * 16 + r) * 16 + j;
    Gm_col[g_off] = __fadd_rn(Gm_col[g_off], acc);
    if (off + 1 < TS_STEP5_CT && c_base + off + 1 < C) __syncthreads();
  }
}

at::Tensor fitq_twosided_step1_fg(
    at::Tensor W_s,
    at::Tensor Uo_s,
    at::Tensor Gm_col,
    int64_t k_end,
    bool uoa_cm) {
  TORCH_CHECK(W_s.is_cuda() && W_s.scalar_type() == at::kFloat && W_s.is_contiguous() && W_s.dim() == 3,
              "twosided_step1_fg: W_s must be contiguous CUDA fp32 [B, 16, n]");
  TORCH_CHECK(Gm_col.device() == W_s.device() && Gm_col.scalar_type() == at::kFloat && Gm_col.is_contiguous()
                  && Gm_col.dim() == 4,
              "twosided_step1_fg: Gm_col must be contiguous CUDA fp32 [C, B, m, 16]");
  TORCH_CHECK(Uo_s.device() == W_s.device() && Uo_s.scalar_type() == at::kFloat && Uo_s.dim() == 3,
              "twosided_step1_fg: Uo_s must be CUDA fp32 [B, 16, m]");
  const int64_t B = W_s.size(0);
  const int64_t n = W_s.size(2);
  const int64_t C = Gm_col.size(0);
  const int64_t m = Gm_col.size(2);
  TORCH_CHECK(W_s.size(1) == 16 && Gm_col.size(1) == B && Gm_col.size(3) == 16 && n == C * 16,
              "twosided_step1_fg: shape mismatch");
  TORCH_CHECK(Uo_s.size(0) == B && Uo_s.size(1) == 16 && Uo_s.size(2) == m,
              "twosided_step1_fg: Uo_s shape mismatch");
  TORCH_CHECK(0 <= k_end && k_end <= m && (k_end % 16) == 0 && B <= 65535 && C <= 65535,
              "twosided_step1_fg: invalid k_end or grid dims");
  if (uoa_cm) {
    TORCH_CHECK((B == 1 || Uo_s.stride(0) == 16 * m) && Uo_s.stride(1) == 1 && Uo_s.stride(2) == 16,
                "twosided_step1_fg: bad col-major Uo_s strides");
  } else {
    TORCH_CHECK((B == 1 || Uo_s.stride(0) == 16 * m) && Uo_s.stride(1) == m && Uo_s.stride(2) == 1,
                "twosided_step1_fg: bad row-major Uo_s strides");
  }
  auto Xg = at::empty_like(W_s);
  if (B == 0 || C == 0) return Xg;
  const at::cuda::OptionalCUDAGuard guard(W_s.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)C, (unsigned)B, 1u);
  if (uoa_cm) {
    fitq_twosided_step1_fg_kernel<true><<<grid, TS_THREADS, 0, stream>>>(
        W_s.data_ptr<float>(), Uo_s.data_ptr<float>(), Gm_col.data_ptr<float>(),
        Xg.data_ptr<float>(), (int)B, (int)C, (int)m, (int)n, (int)k_end);
  } else {
    fitq_twosided_step1_fg_kernel<false><<<grid, TS_THREADS, 0, stream>>>(
        W_s.data_ptr<float>(), Uo_s.data_ptr<float>(), Gm_col.data_ptr<float>(),
        Xg.data_ptr<float>(), (int)B, (int)C, (int)m, (int)n, (int)k_end);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return Xg;
}

at::Tensor fitq_twosided_step2_wavefront(
    at::Tensor W_all,
    at::Tensor UoA_rev,
    at::Tensor Gm_col,
    int64_t a0,
    int64_t c_hi,
    int64_t T,
    bool uoa_cm) {
  TORCH_CHECK(W_all.is_cuda() && W_all.scalar_type() == at::kFloat && W_all.is_contiguous() && W_all.dim() == 4,
              "twosided_step2_wavefront: W_all must be contiguous CUDA fp32 [R, B, 16, n]");
  TORCH_CHECK(Gm_col.device() == W_all.device() && Gm_col.scalar_type() == at::kFloat && Gm_col.is_contiguous()
                  && Gm_col.dim() == 4,
              "twosided_step2_wavefront: Gm_col must be contiguous CUDA fp32 [C, B, m, 16]");
  TORCH_CHECK(UoA_rev.device() == W_all.device() && UoA_rev.scalar_type() == at::kFloat && UoA_rev.dim() == 4,
              "twosided_step2_wavefront: UoA_rev must be CUDA fp32 [R, B, 16, m]");
  const int64_t R = W_all.size(0);
  const int64_t B = W_all.size(1);
  const int64_t n = W_all.size(3);
  const int64_t C = Gm_col.size(0);
  const int64_t m = Gm_col.size(2);
  TORCH_CHECK(W_all.size(2) == 16 && Gm_col.size(1) == B && Gm_col.size(3) == 16 && m == R * 16 && n == C * 16,
              "twosided_step2_wavefront: shape mismatch");
  TORCH_CHECK(UoA_rev.size(0) == R && UoA_rev.size(1) == B && UoA_rev.size(2) == 16 && UoA_rev.size(3) == m,
              "twosided_step2_wavefront: UoA_rev shape mismatch");
  TORCH_CHECK(T > 0 && a0 >= 0 && a0 + T <= R && c_hi >= T - 1 && c_hi < C && T <= 65535 && B <= 65535,
              "twosided_step2_wavefront: wavefront bounds out of range");
  if (uoa_cm) {
    TORCH_CHECK((R == 1 || UoA_rev.stride(0) == B * 16 * m) && (B == 1 || UoA_rev.stride(1) == 16 * m)
                    && UoA_rev.stride(2) == 1 && UoA_rev.stride(3) == 16,
                "twosided_step2_wavefront: bad col-major UoA_rev strides");
  } else {
    TORCH_CHECK((R == 1 || UoA_rev.stride(0) == B * 16 * m) && (B == 1 || UoA_rev.stride(1) == 16 * m)
                    && UoA_rev.stride(2) == m && UoA_rev.stride(3) == 1,
                "twosided_step2_wavefront: bad row-major UoA_rev strides");
  }
  auto X_out = at::empty({T, B, 16, 16}, W_all.options());
  const at::cuda::OptionalCUDAGuard guard(W_all.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)T, (unsigned)B, 1u);
  if (uoa_cm) {
    fitq_twosided_step2_wavefront_kernel<true><<<grid, TS_THREADS, 0, stream>>>(
        W_all.data_ptr<float>(), UoA_rev.data_ptr<float>(), Gm_col.data_ptr<float>(),
        X_out.data_ptr<float>(), (int)a0, (int)c_hi, (int)R, (int)B, (int)m, (int)n);
  } else {
    fitq_twosided_step2_wavefront_kernel<false><<<grid, TS_THREADS, 0, stream>>>(
        W_all.data_ptr<float>(), UoA_rev.data_ptr<float>(), Gm_col.data_ptr<float>(),
        X_out.data_ptr<float>(), (int)a0, (int)c_hi, (int)R, (int)B, (int)m, (int)n);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return X_out;
}

at::Tensor fitq_twosided_step5_compute_e(
    at::Tensor Uobinv_T,
    at::Tensor err,
    at::Tensor Uibinv_rev,
    int64_t a0,
    int64_t c_rev0,
    int64_t T) {
  TORCH_CHECK(Uobinv_T.is_cuda() && Uobinv_T.scalar_type() == at::kFloat && Uobinv_T.is_contiguous()
                  && Uobinv_T.dim() == 4,
              "twosided_step5_compute_e: Uobinv_T must be contiguous CUDA fp32 [R, B, 16, 16]");
  TORCH_CHECK(err.device() == Uobinv_T.device() && err.scalar_type() == at::kFloat && err.is_contiguous()
                  && err.dim() == 3,
              "twosided_step5_compute_e: err must be contiguous CUDA fp32 [T*B, 16, 16]");
  TORCH_CHECK(Uibinv_rev.device() == Uobinv_T.device() && Uibinv_rev.scalar_type() == at::kFloat
                  && Uibinv_rev.dim() == 4,
              "twosided_step5_compute_e: Uibinv_rev must be CUDA fp32 [C, B, 16, 16]");
  const int64_t R = Uobinv_T.size(0);
  const int64_t B = Uobinv_T.size(1);
  const int64_t C = Uibinv_rev.size(0);
  TORCH_CHECK(Uobinv_T.size(2) == 16 && Uobinv_T.size(3) == 16
                  && Uibinv_rev.size(1) == B && Uibinv_rev.size(2) == 16 && Uibinv_rev.size(3) == 16
                  && err.size(0) == T * B && err.size(1) == 16 && err.size(2) == 16,
              "twosided_step5_compute_e: shape mismatch");
  TORCH_CHECK((C == 1 || Uibinv_rev.stride(0) == B * 256) && (B == 1 || Uibinv_rev.stride(1) == 256)
                  && Uibinv_rev.stride(2) == 1 && Uibinv_rev.stride(3) == 16,
              "twosided_step5_compute_e: bad Uibinv_rev strides");
  TORCH_CHECK(T > 0 && a0 >= 0 && a0 + T <= R && c_rev0 >= 0 && c_rev0 + T <= C && T <= 65535 && B <= 65535,
              "twosided_step5_compute_e: bounds out of range");
  auto E_out = at::empty_like(err);
  const at::cuda::OptionalCUDAGuard guard(Uobinv_T.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)T, (unsigned)B, 1u);
  fitq_twosided_step5_compute_e_kernel<<<grid, TS_THREADS, 0, stream>>>(
      Uobinv_T.data_ptr<float>(), err.data_ptr<float>(), Uibinv_rev.data_ptr<float>(),
      E_out.data_ptr<float>(), (int)a0, (int)c_rev0, (int)B);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return E_out;
}

void fitq_twosided_step5_feedback(
    at::Tensor E,
    at::Tensor Ui3_v,
    at::Tensor Gm_col,
    int64_t a0,
    int64_t c_hi,
    int64_t T) {
  TORCH_CHECK(E.is_cuda() && E.scalar_type() == at::kFloat && E.is_contiguous() && E.dim() == 3,
              "twosided_step5_feedback: E must be contiguous CUDA fp32 [T*B, 16, 16]");
  TORCH_CHECK(Gm_col.device() == E.device() && Gm_col.scalar_type() == at::kFloat && Gm_col.is_contiguous()
                  && Gm_col.dim() == 4,
              "twosided_step5_feedback: Gm_col must be contiguous CUDA fp32 [C, B, m, 16]");
  TORCH_CHECK(Ui3_v.device() == E.device() && Ui3_v.scalar_type() == at::kFloat && Ui3_v.dim() == 3,
              "twosided_step5_feedback: Ui3_v must be CUDA fp32 [T*B, 16, n]");
  const int64_t C = Gm_col.size(0);
  const int64_t B = Gm_col.size(1);
  const int64_t m = Gm_col.size(2);
  const int64_t n = C * 16;
  TORCH_CHECK(Gm_col.size(3) == 16 && E.size(0) == T * B && E.size(1) == 16 && E.size(2) == 16
                  && Ui3_v.size(0) == T * B && Ui3_v.size(1) == 16 && Ui3_v.size(2) == n,
              "twosided_step5_feedback: shape mismatch");
  TORCH_CHECK(Ui3_v.stride(1) == 1 && Ui3_v.stride(2) == 16,
              "twosided_step5_feedback: Ui3_v must have col-major inner stride (1, 16)");
  const int64_t c_lo = c_hi - (T - 1);
  TORCH_CHECK(T > 0 && a0 >= 0 && (a0 + T) * 16 <= m && c_lo >= 0 && c_hi < C && T <= 65535 && B <= 65535,
              "twosided_step5_feedback: bounds out of range");
  const int64_t max_c_span = C - c_lo;
  const int64_t n_cg = (max_c_span + TS_STEP5_CT - 1) / TS_STEP5_CT;
  if (n_cg <= 0 || B == 0) return;
  const at::cuda::OptionalCUDAGuard guard(E.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned)n_cg, (unsigned)T, (unsigned)B);
  fitq_twosided_step5_feedback_kernel<<<grid, TS_THREADS, 0, stream>>>(
      E.data_ptr<float>(), Ui3_v.data_ptr<float>(), Gm_col.data_ptr<float>(),
      (int)a0, (int)c_hi, (int)B, (int)C, (int)m, Ui3_v.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =================================================================================================
// Exact-FP64 Fast Walsh-Hadamard Transform fused with +/-1 signs (b=128 warp-shuffle + general 2^k)
// Replaces dense 128x128 FP64 DGEMM (128 FMAs/elem) with 7 butterfly add/subs/elem (18.3x fewer ops).
// =================================================================================================

constexpr int FWHT_WARPS = 4;
constexpr int FWHT_THREADS = FWHT_WARPS * 32;

template <bool IS_INV, bool SIGNS_2D, bool BROADCAST_X>
__global__ void __launch_bounds__(FWHT_THREADS) fitq_fwht_fp64_b128_kernel(
    const double* __restrict__ x,
    const double* __restrict__ signs,
    double* __restrict__ out,
    int64_t total_blocks,
    int64_t R,
    int64_t N,
    int64_t nb,
    double inv_sqrt) {
  const int wid = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int64_t blk_id = (int64_t)blockIdx.x * FWHT_WARPS + wid;
  if (blk_id >= total_blocks) return;

  const int64_t blk_in_row = blk_id % nb;
  const int64_t row_all = blk_id / nb;
  const int64_t b_idx = row_all / R;
  const int64_t r_idx = row_all % R;
  const int64_t in_b = BROADCAST_X ? 0 : b_idx;
  const int64_t col_off = blk_in_row << 7;
  const int64_t in_base = (in_b * R + r_idx) * N + col_off;
  const int64_t out_base = (b_idx * R + r_idx) * N + col_off;
  const int64_t s_base = (SIGNS_2D ? b_idx * N : 0) + col_off;

  const double* const xb = x + in_base;
  const double* const sb = signs + s_base;
  double* const ob = out + out_base;

  double v0 = __ldg(&xb[lane]);
  double v1 = __ldg(&xb[lane + 32]);
  double v2 = __ldg(&xb[lane + 64]);
  double v3 = __ldg(&xb[lane + 96]);
  double s0 = __ldg(&sb[lane]);
  double s1 = __ldg(&sb[lane + 32]);
  double s2 = __ldg(&sb[lane + 64]);
  double s3 = __ldg(&sb[lane + 96]);

  if constexpr (!IS_INV) {
    v0 = __dmul_rn(v0, s0);
    v1 = __dmul_rn(v1, s1);
    v2 = __dmul_rn(v2, s2);
    v3 = __dmul_rn(v3, s3);
  }

  #pragma unroll
  for (int stride = 1; stride <= 16; stride <<= 1) {
    const bool hi = (lane & stride) != 0;
    const double o0 = __shfl_xor_sync(FULL_MASK, v0, stride);
    const double o1 = __shfl_xor_sync(FULL_MASK, v1, stride);
    const double o2 = __shfl_xor_sync(FULL_MASK, v2, stride);
    const double o3 = __shfl_xor_sync(FULL_MASK, v3, stride);
    v0 = hi ? __dsub_rn(o0, v0) : __dadd_rn(v0, o0);
    v1 = hi ? __dsub_rn(o1, v1) : __dadd_rn(v1, o1);
    v2 = hi ? __dsub_rn(o2, v2) : __dadd_rn(v2, o2);
    v3 = hi ? __dsub_rn(o3, v3) : __dadd_rn(v3, o3);
  }

  const double t0 = __dadd_rn(v0, v1);
  const double t1 = __dsub_rn(v0, v1);
  const double t2 = __dadd_rn(v2, v3);
  const double t3 = __dsub_rn(v2, v3);

  v0 = __dmul_rn(__dadd_rn(t0, t2), inv_sqrt);
  v1 = __dmul_rn(__dadd_rn(t1, t3), inv_sqrt);
  v2 = __dmul_rn(__dsub_rn(t0, t2), inv_sqrt);
  v3 = __dmul_rn(__dsub_rn(t1, t3), inv_sqrt);

  if constexpr (IS_INV) {
    v0 = __dmul_rn(v0, s0);
    v1 = __dmul_rn(v1, s1);
    v2 = __dmul_rn(v2, s2);
    v3 = __dmul_rn(v3, s3);
  }

  ob[lane] = v0;
  ob[lane + 32] = v1;
  ob[lane + 64] = v2;
  ob[lane + 96] = v3;
}

template <bool IS_INV, bool SIGNS_2D, bool BROADCAST_X>
__global__ void __launch_bounds__(FWHT_THREADS) fitq_fwht_fp64_b64_kernel(
    const double* __restrict__ x,
    const double* __restrict__ signs,
    double* __restrict__ out,
    int64_t total_blocks,
    int64_t R,
    int64_t N,
    int64_t nb,
    double inv_sqrt) {
  const int wid = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int64_t blk_id = (int64_t)blockIdx.x * FWHT_WARPS + wid;
  if (blk_id >= total_blocks) return;

  const int64_t blk_in_row = blk_id % nb;
  const int64_t row_all = blk_id / nb;
  const int64_t b_idx = row_all / R;
  const int64_t r_idx = row_all % R;
  const int64_t in_b = BROADCAST_X ? 0 : b_idx;
  const int64_t col_off = blk_in_row << 6;
  const int64_t in_base = (in_b * R + r_idx) * N + col_off;
  const int64_t out_base = (b_idx * R + r_idx) * N + col_off;
  const int64_t s_base = (SIGNS_2D ? b_idx * N : 0) + col_off;

  const double* const xb = x + in_base;
  const double* const sb = signs + s_base;
  double* const ob = out + out_base;

  double v0 = __ldg(&xb[lane]);
  double v1 = __ldg(&xb[lane + 32]);
  double s0 = __ldg(&sb[lane]);
  double s1 = __ldg(&sb[lane + 32]);

  if constexpr (!IS_INV) {
    v0 = __dmul_rn(v0, s0);
    v1 = __dmul_rn(v1, s1);
  }

  #pragma unroll
  for (int stride = 1; stride <= 16; stride <<= 1) {
    const bool hi = (lane & stride) != 0;
    const double o0 = __shfl_xor_sync(FULL_MASK, v0, stride);
    const double o1 = __shfl_xor_sync(FULL_MASK, v1, stride);
    v0 = hi ? __dsub_rn(o0, v0) : __dadd_rn(v0, o0);
    v1 = hi ? __dsub_rn(o1, v1) : __dadd_rn(v1, o1);
  }

  const double t0 = __dmul_rn(__dadd_rn(v0, v1), inv_sqrt);
  const double t1 = __dmul_rn(__dsub_rn(v0, v1), inv_sqrt);
  if constexpr (IS_INV) {
    ob[lane] = __dmul_rn(t0, s0);
    ob[lane + 32] = __dmul_rn(t1, s1);
  } else {
    ob[lane] = t0;
    ob[lane + 32] = t1;
  }
}

template <bool IS_INV, bool SIGNS_2D, bool BROADCAST_X>
__global__ void __launch_bounds__(FWHT_THREADS) fitq_fwht_fp64_small_kernel(
    const double* __restrict__ x,
    const double* __restrict__ signs,
    double* __restrict__ out,
    int64_t total_blocks,
    int64_t R,
    int64_t N,
    int64_t nb,
    int block_sz,
    double inv_sqrt) {
  const int wid = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int blks_per_warp = 32 / block_sz;
  const int64_t blk_id = ((int64_t)blockIdx.x * FWHT_WARPS + wid) * blks_per_warp + (lane / block_sz);
  const bool active = (blk_id < total_blocks);
  const int elem = lane & (block_sz - 1);

  double val = 0.0;
  double s_val = 1.0;
  int64_t out_idx = 0;
  if (active) {
    const int64_t blk_in_row = blk_id % nb;
    const int64_t row_all = blk_id / nb;
    const int64_t b_idx = row_all / R;
    const int64_t r_idx = row_all % R;
    const int64_t in_b = BROADCAST_X ? 0 : b_idx;
    const int64_t col_off = blk_in_row * block_sz + elem;
    val = __ldg(&x[(in_b * R + r_idx) * N + col_off]);
    s_val = __ldg(&signs[(SIGNS_2D ? b_idx * N : 0) + col_off]);
    out_idx = (b_idx * R + r_idx) * N + col_off;
    if constexpr (!IS_INV) val = __dmul_rn(val, s_val);
  }

  for (int stride = 1; stride < block_sz; stride <<= 1) {
    const bool hi = (lane & stride) != 0;
    const double o = __shfl_xor_sync(FULL_MASK, val, stride);
    val = hi ? __dsub_rn(o, val) : __dadd_rn(val, o);
  }

  if (active) {
    val = __dmul_rn(val, inv_sqrt);
    if constexpr (IS_INV) val = __dmul_rn(val, s_val);
    out[out_idx] = val;
  }
}

template <bool IS_INV, bool SIGNS_2D, bool BROADCAST_X>
__global__ void __launch_bounds__(256) fitq_fwht_fp64_smem_kernel(
    const double* __restrict__ x,
    const double* __restrict__ signs,
    double* __restrict__ out,
    int64_t R,
    int64_t N,
    int64_t nb,
    int block_sz,
    double inv_sqrt) {
  extern __shared__ double sm_buf[];
  const int64_t blk_id = (int64_t)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int64_t blk_in_row = blk_id % nb;
  const int64_t row_all = blk_id / nb;
  const int64_t b_idx = row_all / R;
  const int64_t r_idx = row_all % R;
  const int64_t in_b = BROADCAST_X ? 0 : b_idx;
  const int64_t col_off = blk_in_row * block_sz;
  const double* const xb = x + (in_b * R + r_idx) * N + col_off;
  const double* const sb = signs + (SIGNS_2D ? b_idx * N : 0) + col_off;
  double* const ob = out + (b_idx * R + r_idx) * N + col_off;

  for (int i = tid; i < block_sz; i += 256) {
    double v = __ldg(&xb[i]);
    if constexpr (!IS_INV) v = __dmul_rn(v, __ldg(&sb[i]));
    sm_buf[i] = v;
  }
  __syncthreads();

  for (int base = wid * 32; base < block_sz; base += 256) {
    double v = sm_buf[base + lane];
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
      const bool hi = (lane & stride) != 0;
      const double o = __shfl_xor_sync(FULL_MASK, v, stride);
      v = hi ? __dsub_rn(o, v) : __dadd_rn(v, o);
    }
    sm_buf[base + lane] = v;
  }
  __syncthreads();

  const int half = block_sz >> 1;
  for (int stride = 32; stride < block_sz; stride <<= 1) {
    const int mask = stride - 1;
    for (int p = tid; p < half; p += 256) {
      const int i0 = ((p & ~mask) << 1) | (p & mask);
      const int i1 = i0 | stride;
      const double a = sm_buf[i0];
      const double c = sm_buf[i1];
      sm_buf[i0] = __dadd_rn(a, c);
      sm_buf[i1] = __dsub_rn(a, c);
    }
    __syncthreads();
  }

  for (int i = tid; i < block_sz; i += 256) {
    double v = __dmul_rn(sm_buf[i], inv_sqrt);
    if constexpr (IS_INV) v = __dmul_rn(v, __ldg(&sb[i]));
    ob[i] = v;
  }
}

template <bool IS_INV, bool SIGNS_2D, bool BROADCAST_X>
void launch_fwht_fp64_dispatch(
    const double* x_ptr,
    const double* s_ptr,
    double* out_ptr,
    int64_t total_blocks,
    int64_t R,
    int64_t N,
    int64_t nb,
    int block_sz,
    double inv_sqrt,
    cudaStream_t stream) {
  if (block_sz == 128) {
    const unsigned grid = (unsigned)((total_blocks + FWHT_WARPS - 1) / FWHT_WARPS);
    fitq_fwht_fp64_b128_kernel<IS_INV, SIGNS_2D, BROADCAST_X><<<grid, FWHT_THREADS, 0, stream>>>(
        x_ptr, s_ptr, out_ptr, total_blocks, R, N, nb, inv_sqrt);
  } else if (block_sz == 64) {
    const unsigned grid = (unsigned)((total_blocks + FWHT_WARPS - 1) / FWHT_WARPS);
    fitq_fwht_fp64_b64_kernel<IS_INV, SIGNS_2D, BROADCAST_X><<<grid, FWHT_THREADS, 0, stream>>>(
        x_ptr, s_ptr, out_ptr, total_blocks, R, N, nb, inv_sqrt);
  } else if (block_sz <= 32) {
    const int64_t blks_per_cta = (int64_t)FWHT_WARPS * (32 / block_sz);
    const unsigned grid = (unsigned)((total_blocks + blks_per_cta - 1) / blks_per_cta);
    fitq_fwht_fp64_small_kernel<IS_INV, SIGNS_2D, BROADCAST_X><<<grid, FWHT_THREADS, 0, stream>>>(
        x_ptr, s_ptr, out_ptr, total_blocks, R, N, nb, block_sz, inv_sqrt);
  } else {
    const size_t smem = (size_t)block_sz * sizeof(double);
    fitq_fwht_fp64_smem_kernel<IS_INV, SIGNS_2D, BROADCAST_X><<<(unsigned)total_blocks, 256, smem, stream>>>(
        x_ptr, s_ptr, out_ptr, R, N, nb, block_sz, inv_sqrt);
  }
}

at::Tensor fitq_fwht_fp64(at::Tensor x, at::Tensor signs, int64_t block, bool is_inv) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kDouble && x.is_contiguous() && x.dim() == 3,
              "fwht_fp64: x must be contiguous CUDA fp64 [Bx, R, N]");
  TORCH_CHECK(signs.device() == x.device() && signs.scalar_type() == at::kDouble && signs.is_contiguous()
                  && (signs.dim() == 1 || signs.dim() == 2),
              "fwht_fp64: signs must be contiguous CUDA fp64 [N] or [B, N]");
  TORCH_CHECK(block >= 2 && block <= 4096 && (block & (block - 1)) == 0,
              "fwht_fp64: block must be a power of two in [2, 4096]");
  const int64_t Bx = x.size(0);
  const int64_t R = x.size(1);
  const int64_t N = x.size(2);
  TORCH_CHECK(N > 0 && (N % block) == 0, "fwht_fp64: N must be positive and divisible by block");
  const bool signs_2d = (signs.dim() == 2);
  int64_t B_out = Bx;
  if (signs_2d) {
    const int64_t Bs = signs.size(0);
    TORCH_CHECK(signs.size(1) == N && (Bx == Bs || Bx == 1),
                "fwht_fp64: 2D signs [B, N] requires Bx == B or Bx == 1");
    B_out = Bs;
  } else {
    TORCH_CHECK(signs.size(0) == N, "fwht_fp64: 1D signs length != N");
  }
  auto out = at::empty({B_out, R, N}, x.options());
  const int64_t nb = N / block;
  const int64_t total_blocks = B_out * R * nb;
  if (total_blocks == 0) return out;
  TORCH_CHECK(total_blocks <= (int64_t)INT_MAX * FWHT_WARPS, "fwht_fp64: grid overflow");

  const bool broadcast_x = signs_2d && (Bx == 1) && (B_out > 1);
  const double inv_sqrt = 1.0 / std::sqrt((double)block);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const int mode = (is_inv ? 4 : 0) | (signs_2d ? 2 : 0) | (broadcast_x ? 1 : 0);
  const double* xp = x.data_ptr<double>();
  const double* sp = signs.data_ptr<double>();
  double* op = out.data_ptr<double>();
  switch (mode) {
    case 0: launch_fwht_fp64_dispatch<false, false, false>(xp, sp, op, total_blocks, R, N, nb, (int)block, inv_sqrt, stream); break;
    case 2: launch_fwht_fp64_dispatch<false, true,  false>(xp, sp, op, total_blocks, R, N, nb, (int)block, inv_sqrt, stream); break;
    case 3: launch_fwht_fp64_dispatch<false, true,  true >(xp, sp, op, total_blocks, R, N, nb, (int)block, inv_sqrt, stream); break;
    case 4: launch_fwht_fp64_dispatch<true,  false, false>(xp, sp, op, total_blocks, R, N, nb, (int)block, inv_sqrt, stream); break;
    case 6: launch_fwht_fp64_dispatch<true,  true,  false>(xp, sp, op, total_blocks, R, N, nb, (int)block, inv_sqrt, stream); break;
    case 7: launch_fwht_fp64_dispatch<true,  true,  true >(xp, sp, op, total_blocks, R, N, nb, (int)block, inv_sqrt, stream); break;
    default: TORCH_CHECK(false, "fwht_fp64: invalid dispatch mode");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// =============================================================================
// Fused FITQ 2.0 packed-tile decoder: raw u32 streams -> row-major uint8 [M, N, K]
// Supports all 15 FITQ 2.0 codes (mode_id in {1,2,3,16,17,19}, V in {4,8,16}, f_bits in {0..4}),
// both input_major ([K/16, N/16, W]) and row_major ([N/16, K/16, W]) tile layouts, and optional
// dst_idx scatter into q_out[dst_idx[m]].
// =============================================================================
__global__ void __launch_bounds__(256) fitq2_decode_tiles_u8_kernel(
    const uint32_t* __restrict__ raw,     // [M_sub, tiles_per_mat, W]
    const int64_t* __restrict__ dst_idx,  // [M_sub] -> index into q_out dim 0 (or nullptr -> 0..M_sub-1)
    uint8_t* __restrict__ q_out,          // [M_out, N, K]
    int M_sub, int M_out, int N16, int K16, int W, int W_c,
    int L, int kS_c, int f_bits, int V, int input_major,
    int mode_id, uint32_t sc, uint32_t delta,
    uint32_t k0_0, uint32_t k0_1, uint32_t k0_2, uint32_t k0_3,
    uint32_t k1_0, uint32_t k1_1, uint32_t k1_2, uint32_t k1_3) {
  constexpr int TILES_PER_BLK = 4;
  const int local_tile = threadIdx.x >> 6;  // 0..3
  const int t = threadIdx.x & 63;           // 0..63
  const int64_t tile_linear = (int64_t)blockIdx.x * TILES_PER_BLK + local_tile;
  const int64_t tiles_per_mat = (int64_t)K16 * N16;
  const int64_t total_tiles = (int64_t)M_sub * tiles_per_mat;
  const bool valid_tile = (tile_linear < total_tiles);

  __shared__ uint32_t smem[TILES_PER_BLK][64];
  if (valid_tile && t < W) {
    smem[local_tile][t] = __ldg(&raw[tile_linear * W + t]);
  }
  __syncthreads();

  const int n_steps = 256 / V;
  if (!valid_tile || t >= n_steps) return;

  const uint32_t* wc = smem[local_tile];
  const uint32_t* wf = wc + W_c;

  // 1. Extract L-bit circular coarse state ending at bit (t + 1) * kS_c (MSB-first)
  const int total_bits = W_c * 32;
  const int end_bit = (t + 1) * kS_c;
  int start_bit = end_bit - L;
  if (start_bit < 0) start_bit += total_bits;
  const int w0 = start_bit >> 5;
  const int w1 = (w0 + 1 < W_c) ? (w0 + 1) : 0;
  const int off = start_bit & 31;
  const uint64_t pair = ((uint64_t)wc[w0] << 32) | (uint64_t)wc[w1];
  uint32_t x = (uint32_t)(pair >> (64 - off - L));
  if (L < 32) x &= ((1u << L) - 1u);

  // 2. Unpack planar fine bits (4 lanes packed into 4 bytes of fw)
  uint32_t fw = 0u;
  if (f_bits == 1) {
    fw = (wf[t >> 3] >> (t & 7)) & 0x01010101u;
  } else if (f_bits == 2) {
    fw = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  } else if (f_bits == 4) {
    fw = (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  } else if (f_bits == 3) {
    const int g = t >> 3;
    const int r = t & 7;
    const uint32_t u0 = wf[3 * g];
    const uint32_t u1 = wf[3 * g + 1];
    const uint32_t u2 = wf[3 * g + 2];
    if (r == 0)      fw = u0 & 0x07070707u;
    else if (r == 1) fw = (u0 >> 3) & 0x07070707u;
    else if (r == 2) fw = u1 & 0x07070707u;
    else if (r == 3) fw = (u1 >> 3) & 0x07070707u;
    else if (r == 4) fw = u2 & 0x07070707u;
    else if (r == 5) fw = (u2 >> 3) & 0x07070707u;
    else if (r == 6) fw = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    else             fw = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
  }

  // 3. Phase constants
  const int ph = t & 3;
  const uint32_t k0 = (ph == 0) ? k0_0 : (ph == 1) ? k0_1 : (ph == 2) ? k0_2 : k0_3;
  const uint32_t k1 = (ph == 0) ? k1_0 : (ph == 1) ? k1_1 : (ph == 2) ? k1_2 : k1_3;

  // 4. Tile coordinates -> row-major output write
  const int64_t m_sub_i = tile_linear / tiles_per_mat;
  const int64_t rem = tile_linear - m_sub_i * tiles_per_mat;
  const int tile_k = input_major ? (int)(rem / N16) : (int)(rem % K16);
  const int tile_n = input_major ? (int)(rem - (int64_t)tile_k * N16) : (int)(rem / K16);
  const int64_t dst_m = (dst_idx != nullptr) ? dst_idx[m_sub_i] : m_sub_i;
  if (dst_m < 0 || dst_m >= (int64_t)M_out) return;
  const int64_t N = (int64_t)N16 * 16;
  const int64_t K = (int64_t)K16 * 16;

  const int nq = V >> 2;
  for (int q = 0; q < nq; ++q) {
    uint32_t cw = 0u;
    if (mode_id == 1) {
      uint32_t A = x * ((q == 0) ? k0 : k1);
      cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode_id == 2) {
      uint32_t A = x * k0;
      uint32_t B = x * k1;
      cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if (mode_id == 3) {
      uint32_t A = x * k0;
      uint32_t B = x * k1;
      cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    } else if (mode_id == 16) {
      uint32_t A = x * k0;
      cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode_id == 17) {
      uint32_t A = x * k0;
      uint32_t S = A - ((A >> 1) & 0x55555555u);
      cw = (S >> (2 * q)) & 0x03030303u;
    } else if (mode_id == 19) {
      uint32_t A = x * k0;
      cw = (A >> (2 * q)) & 0x03030303u;
    }

    uint32_t out4 = 0u;
    if (f_bits > 0 && q == 0) {
      for (int e = 0; e < 4; ++e) {
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        uint32_t fv = (fw >> (8 * e)) & 0xFu;
        uint32_t v = sc * cv + delta * fv;
        out4 |= (v & 0xFFu) << (8 * e);
      }
    } else if (sc != 1u) {
      for (int e = 0; e < 4; ++e) {
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        out4 |= ((sc * cv) & 0xFFu) << (8 * e);
      }
    } else {
      out4 = cw;
    }

    const int pos = t * V + 4 * q;
    const int r_in = pos >> 4;
    const int c_in = pos & 15;
    const int64_t out_off = ((dst_m * N + ((int64_t)tile_n * 16 + r_in)) * K) + ((int64_t)tile_k * 16 + c_in);
    *reinterpret_cast<uint32_t*>(q_out + out_off) = out4;
  }
}

void fitq2_decode_tiles_u8(
    at::Tensor raw_words,
    c10::optional<at::Tensor> dst_idx,
    at::Tensor q_out,
    int64_t M_sub,
    int64_t W,
    int64_t W_c,
    int64_t L,
    int64_t kS_c,
    int64_t f_bits,
    int64_t V,
    bool input_major,
    int64_t mode_id,
    int64_t sc,
    int64_t delta,
    std::vector<int64_t> K0,
    std::vector<int64_t> K1) {
  TORCH_CHECK(raw_words.is_cuda() && raw_words.is_contiguous()
                  && (raw_words.scalar_type() == at::kInt || raw_words.scalar_type() == at::kUInt32),
              "decode_tiles_u8: raw_words must be contiguous CUDA int32/uint32");
  TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.scalar_type() == at::kByte && q_out.dim() == 3,
              "decode_tiles_u8: q_out must be contiguous CUDA uint8 [M_out, N, K]");
  TORCH_CHECK(q_out.device() == raw_words.device(), "decode_tiles_u8: device mismatch");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q_out.data_ptr()) % 4 == 0, "decode_tiles_u8: q_out must be 4-byte aligned");
  const int64_t M_out = q_out.size(0);
  const int64_t N = q_out.size(1);
  const int64_t K = q_out.size(2);
  TORCH_CHECK(M_sub >= 0 && N > 0 && K > 0 && (N % 16) == 0 && (K % 16) == 0,
              "decode_tiles_u8: N and K must be positive multiples of 16");
  TORCH_CHECK(V == 4 || V == 8 || V == 16, "decode_tiles_u8: V must be 4, 8, or 16");
  TORCH_CHECK(f_bits >= 0 && f_bits <= 4 && (f_bits == 0 || V == 4),
              "decode_tiles_u8: f_bits must be in 0..4 and f_bits > 0 requires V == 4");
  TORCH_CHECK(L >= 1 && L <= 32 && kS_c >= 1 && W >= 1 && W <= 64 && W_c >= 1 && W_c <= W,
              "decode_tiles_u8: invalid stream geometry");
  const int64_t n_steps = 256 / V;
  const int64_t W_f = (f_bits == 0) ? 0 : (n_steps * 4 * f_bits) / 32;
  TORCH_CHECK(W_c * 32 == n_steps * kS_c && L <= W_c * 32, "decode_tiles_u8: W_c mismatch");
  TORCH_CHECK(W_c + W_f == W, "decode_tiles_u8: W_c + W_f != W");
  TORCH_CHECK(mode_id == 1 || mode_id == 2 || mode_id == 3 || mode_id == 16 || mode_id == 17 || mode_id == 19,
              "decode_tiles_u8: unsupported mode_id");
  TORCH_CHECK(fitq2_is_valid_mode_v(mode_id, V), "decode_tiles_u8: invalid (mode_id, V) combination");
  TORCH_CHECK(K0.size() == 4 && K1.size() == 4, "decode_tiles_u8: K0 and K1 must have length 4");

  const int64_t N16 = N / 16;
  const int64_t K16 = K / 16;
  const int64_t total_tiles = M_sub * N16 * K16;
  TORCH_CHECK(raw_words.numel() >= total_tiles * W, "decode_tiles_u8: raw_words shorter than M_sub * tiles * W");

  const int64_t* dst_ptr = nullptr;
  if (dst_idx.has_value()) {
    const auto& di = dst_idx.value();
    TORCH_CHECK(di.is_cuda() && di.is_contiguous() && di.scalar_type() == at::kLong && di.dim() == 1
                    && di.size(0) == M_sub && di.device() == q_out.device(),
                "decode_tiles_u8: dst_idx must be contiguous CUDA int64 [M_sub]");
    dst_ptr = di.data_ptr<int64_t>();
  } else {
    TORCH_CHECK(M_sub <= M_out, "decode_tiles_u8: M_sub exceeds M_out without dst_idx");
  }
  if (total_tiles == 0) return;
  const int64_t blocks = (total_tiles + 3) / 4;
  TORCH_CHECK(blocks <= (int64_t)INT_MAX, "decode_tiles_u8: grid overflow");

  const at::cuda::OptionalCUDAGuard guard(q_out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  fitq2_decode_tiles_u8_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(raw_words.data_ptr()),
      dst_ptr,
      q_out.data_ptr<uint8_t>(),
      (int)M_sub, (int)M_out, (int)N16, (int)K16, (int)W, (int)W_c,
      (int)L, (int)kS_c, (int)f_bits, (int)V, input_major ? 1 : 0,
      (int)mode_id, (uint32_t)sc, (uint32_t)delta,
      (uint32_t)K0[0], (uint32_t)K0[1], (uint32_t)K0[2], (uint32_t)K0[3],
      (uint32_t)K1[0], (uint32_t)K1[1], (uint32_t)K1[2], (uint32_t)K1[3]);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plain8_block", &fitq_plain8_block, py::call_guard<py::gil_scoped_release>());
  m.def("plain8_refit", &fitq_plain8_refit_reduce, py::call_guard<py::gil_scoped_release>());
  m.def("trellis_refit", &fitq_trellis_refit_reduce, py::call_guard<py::gil_scoped_release>());
  m.def("batch_dot_abs_fp64", &fitq_batch_dot_abs_fp64, py::call_guard<py::gil_scoped_release>());
  m.def("decode_norm", &decode_norm, py::call_guard<py::gil_scoped_release>());
  m.def("decode_v4", &decode_v4, py::call_guard<py::gil_scoped_release>());
  m.def("decode_tiles_u8", &fitq2_decode_tiles_u8, py::call_guard<py::gil_scoped_release>());
  m.def("twosided_step1_fg", &fitq_twosided_step1_fg, py::call_guard<py::gil_scoped_release>());
  m.def("twosided_step2_wavefront", &fitq_twosided_step2_wavefront, py::call_guard<py::gil_scoped_release>());
  m.def("twosided_step5_compute_e", &fitq_twosided_step5_compute_e, py::call_guard<py::gil_scoped_release>());
  m.def("twosided_step5_feedback", &fitq_twosided_step5_feedback, py::call_guard<py::gil_scoped_release>());
  m.def("fwht_fp64", &fitq_fwht_fp64, py::call_guard<py::gil_scoped_release>());
}
