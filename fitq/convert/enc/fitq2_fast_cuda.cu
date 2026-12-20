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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plain8_block", &fitq_plain8_block);
  m.def("plain8_refit", &fitq_plain8_refit_reduce);
  m.def("trellis_refit", &fitq_trellis_refit_reduce);
  m.def("batch_dot_abs_fp64", &fitq_batch_dot_abs_fp64);
  m.def("decode_norm", &decode_norm);
  m.def("decode_v4", &decode_v4);
}
