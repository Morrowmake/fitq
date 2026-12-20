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
#include <torch/extension.h>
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

static __device__ __constant__ uint32_t DEC_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t DEC_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ __forceinline__ uint32_t dec_nib(uint32_t a) {
  return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t dec_coarse(uint32_t x, int ph, int qmode) {
  uint32_t c = dec_nib(x * DEC_K0[ph]);
  if (qmode >= 3) {
    const uint32_t b = x * DEC_K1[ph];
    c += (qmode == 3) ? (b & 0x0F0F0F0Fu) : dec_nib(b);
  }
  return c;
}

// One thread per V=4 state. Decode directly into normalized values without
// materializing qbytes, their int64 expansion, or intermediate FP32 tensors.
__global__ void decode_v4_kernel(
    const int64_t* states, float4* out, int count, int phase, int qmode,
    int sc, int delta, float centre, float unit) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count) return;
  const uint64_t state = states[t];
  const uint32_t cw = dec_coarse((uint32_t)state, (t + phase) & 3, qmode);
  const uint32_t fine = state >> 32;
  float vals[4];
  #pragma unroll
  for (int v = 0; v < 4; ++v) {
    const int cv = (cw >> (8 * v)) & 255;
    const int fv = (fine >> (4 * v)) & 15;
    vals[v] = __fmul_rn(__fsub_rn((float)(uint8_t)(sc * cv + delta * fv), centre), unit);
  }
  out[t] = make_float4(vals[0], vals[1], vals[2], vals[3]);
}

at::Tensor decode_v4(at::Tensor states, int phase, int mode, int sc, int delta, float centre, float unit) {
  TORCH_CHECK(states.is_cuda() && states.scalar_type() == at::kLong && states.is_contiguous()
                  && states.dim() >= 1 && states.size(-1) == 64 && states.numel() <= INT_MAX - 256,
              "decode_v4: expected contiguous CUDA int64 states [..., 64]");
  TORCH_CHECK(mode >= 1 && mode <= 3 && sc > 0 && sc <= 255 && delta >= 0 && delta <= 255,
              "decode_v4: unsupported code");
  const at::cuda::OptionalCUDAGuard guard(states.device());
  auto sizes = states.sizes().vec();
  sizes.push_back(4);
  auto out = at::empty(sizes, states.options().dtype(at::kFloat));
  const int count = states.numel();
  if (count > 0) {
    decode_v4_kernel<<<(count + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        states.data_ptr<int64_t>(), reinterpret_cast<float4*>(out.data_ptr<float>()),
        count, phase & 3, mode + 1, sc, delta, centre, unit);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plain8_block", &fitq_plain8_block);
  m.def("plain8_refit", &fitq_plain8_refit_reduce);
  m.def("decode_v4", &decode_v4);
}
