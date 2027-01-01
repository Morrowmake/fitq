# `fitq2_core` Architecture & Engineering Notes

This document summarizes the key design choices and hardware-specific findings behind `fitq2_core` for Ampere GPUs (`sm_80` and `sm_86`) and zero-VBMI AVX-512 VNNI CPUs.

## 1. Normative Arithmetic & Strict Fast-Path Isolation

- **No `--use_fast_math`:** All Hadamard transforms (`hadamard_cuda.cuh`), activation epilogues (`epilogue_cuda.cuh`), and A8 scaling use explicit IEEE-754 round-to-nearest-even intrinsics (`__fadd_rn`, `__fsub_rn`, `__fmul_rn`) and FP64-to-FP32 reciprocal roots (`1 / sqrt(rot)`). This keeps CPU, `sm_80`, and `sm_86` outputs aligned without fast-math drift.
- **Direct unsigned `u8 × s8` MMA:** FITQ 2.0 trellis decoders emit unsigned `uint8` weights directly in `[0, 240]` (`plain8`: `[0, 255]`), feeding Ampere's native `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` instruction with zero `^0x80` sign-flip overhead.
- **Zero-impact general fallback:** Exotic community checkpoints (`>4` distinct codes per MoE layer, `V=16`/`V=8` sub-2-bit codes `fq0p5`..`fq1p5`, `rot_out != 128`, `rot_in > 256`, non-128 16-aligned dimensions, `GeGLU`, `bias`, `out_mask`, `split_gate_up`) live in `general_fallback_cuda.cuh` and a separate translation unit (`adapters/pytorch_sm80/csrc/fitq2_general_ops.cu`). Fast-path translation units never include or branch on the fallback kernels, preventing register/spill perturbation on hot paths.

## 2. Ampere `sm_80` (A100) vs. `sm_86` (RTX 3080 Ti / 3090) Policy

`include/fitq2_core/arch_policy.cuh` parameterizes architecture differences at compile time via `ArchPolicy<Arch>`:

| Hardware Property / Kernel Knob | `sm_80` (NVIDIA A100) | `sm_86` (NVIDIA RTX 3080 Ti / 3090) | Reason |
|---|---|---|---|
| **Max opt-in shared memory / SM** | `164 KiB` (`163,840 B`) | `99 KiB` (`101,376 B`) | Hardware SMEM ceiling; `sm_86` variants cap tile staging to fit `<= 99 KiB` |
| **Weight-load L2 eviction (`T=1` decode)** | `evict_first` (single-token decode), `evict_normal` (`T > 1`) | `evict_first` (decode & prefill weight streams) | On `sm_86`'s smaller `6 MiB` L2, `evict_first` prevents streaming weights from thrashing cached activations and KV pages |
| **`fq5` (code 12) `decode_half_u2` shuffle** | `kFq5ShflDecodeHalfU2 = true` | `false` | Restricting the 1-LDS + `__shfl_xor_sync(4)` optimization strictly to `decode_half_u2` on `sm_80` avoids register pressure on `decode_half_u4` and dense kernels |
| **`pref_k128_tok16_gen` launch bounds** | `__launch_bounds__(128, 4)` | default | Relaxing min-CTAs from `6` to `4` on `sm_80` gives `nvcc` enough register budget to eliminate local-memory spills across 27 prefill template instantiations (verifiable via `PTXAS_VERBOSE=1 python3 adapters/pytorch_sm80/build_ext.py`) |

## 3. Single-Launch Mixed-Precision MoE Dispatch (`InCTA-Sw3` & `Bkt-3Str`)

Real FITQ 2.0 MoE layers typically assign 2–3 distinct bit-widths across experts within the same layer (for example, `fq2p5 / fq3 / fq3p5` or `fq4 / fq4p5 / fq5`). Rather than launching one kernel per code width:
- **`InCTA-Sw3`** compiles 8 adjacent 3-code triplets (`<5,6,7>` through `<12,13,14>`) into single-launch persistent MoE kernels where each CTA switches on the assigned expert's code ID inside the tile loop.
- **`Bkt-3Str`** handles arbitrary non-adjacent 3-code triplets by bucketing routed expert assignments into three streams.
- Layers with `>3` distinct codes (or `V=16`/`V=8` / non-128 dims) route to `Fitq2MoeGeneralHandle` (`moe_forward_general`), which supports up to all 16 codes in one layer with deterministic fixed-order reduction.

## 4. Zero-VBMI AVX-512 VNNI CPU Backend (`src/cpu_avx512vnni.cpp`)

Older AVX-512 VNNI x86_64 CPUs (such as Intel Cascade Lake-X / 2nd-Gen Xeon) provide `vpdpbusd` (`avx512vnni`) but **lack** `avx512vbmi` (`vpermb`). Key design points in `cpu_avx512vnni.cpp`:
1. **Strip-major `band128` weight layout (`repack.h`):** Packs weights as `[N/128, 8, K/16, W]` so sequential streaming loads stay contiguous along the inner `K` loop without cross-page gathers.
2. **Interleaved decode + immediate `vpdpbusd`:** Decodes each 4-weight / 16-weight trellis group directly into `zmm` registers and feeds `vpdpbusd` immediately, avoiding intermediate stack spills on the 32-register AVX-512 register file.
3. **`TB=64` tile-decode-once (for multi-token prefill / hybrid CPU MoE batches):** Decodes each quantized weight tile once into L1/registers and amortizes it across up to 64 active tokens simultaneously, cutting weight-decode instructions per token proportionally with batch size.

## 5. Verification Approach

- **Host & planted-fault CTest (`ctest`):**
  - `test_general_fallback_host`: 69 dense checks across all 16 FITQ 2.0 codes (`fq0p5..fq6` + `plain8`), `rot_in` `1..1024`, `rot_out` `1..256`, non-128 dims (`192x144`, `80x48`), `bias`, `out_mask`, plus 8-code MoE (`split_gate_up`, `GeGLU`, `SwiGLU`) against an independent FP64 reference, and 7 fail-loud negative tests.
  - `test_planted_fault_host`: RED control verifying that flipping bits in a packed trellis stream word or perturbing a single row scale causes measurable output divergence, and malformed `code_id` / alignment / `rot_in` throw exceptions.
  - `test_cpu_avx512vnni_host`: verifies 0-bit AVX-512 VNNI tile-decode parity across all 11 `V=4` codes and end-to-end `band128` matmul parity (`batch=1, 4`) vs `general_fallback_host` (skips cleanly on CPUs without AVX-512 VNNI).
  - `test_phase1_host`, `test_phase2_host`: codec table, `band128` / `repack_hybrid` layout parity, and strict plan loader validation.
- **CUDA compile & `sm_80` GPU verification (`test_headers_compile_cuda.cu`, `test_sm80_gpu_proof.py`, `test_real_hf_shards.py`):**
  - `test_headers_compile_cuda.cu`: compile-verifies every public header under `include/fitq2_core/` (including `moe_cuda.cuh` and `detail/fitq2_sm86_variants.cuh`) for both `sm_80` and `sm_86` *(note: `sm_86` MoE variants are compile-verified only; no standalone `sm_86` MoE runtime test is included yet)*.
  - `test_sm80_gpu_proof.py`: verifies standalone `sm_80` fast-path dense & MoE (`single`, `InCTA-Sw3`, `Bkt-3Str`) against `general_fallback`, 16-code dense & 8-code MoE GPU accuracy vs independent FP64 reference, deterministic combine, and fail-loud validation on an NVIDIA A100 (`sm_80`), plus optional zero-disk HTTP-Range verification (`test_real_hf_shards.py`) against public MIT-licensed checkpoints (`wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw` and `veau/DeepSeek-V4.1-Flash-1214-FITQ2-3.29bpw`).
