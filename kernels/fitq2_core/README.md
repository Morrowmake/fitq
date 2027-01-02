# `fitq2_core` — Reference FITQ 2.0 Inference Kernels (Ampere `sm_80`/`sm_86` & AVX-512 VNNI)

`fitq2_core` is a standalone, Apache-2.0 C++17 / CUDA / AVX-512 VNNI inference kernel library implementing the normative **FITQ 2.0** weight format specification (`FORMAT.md`, v2.0).

It targets three hardware classes from one shared header tree:
- **NVIDIA Ampere Datacenter (`sm_80`, e.g., A100):** dense and Mixture-of-Experts (MoE) INT8-tensor-core (`mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`) fast-path kernels plus a strictly isolated general fallback covering all 16 codes and exotic checkpoint layouts.
- **NVIDIA Ampere Consumer (`sm_86`, e.g., RTX 3080 Ti / RTX 3090):** architecture-parameterized MoE kernels (`include/fitq2_core/moe_cuda.cuh` + `detail/fitq2_sm86_variants.cuh`) sized to `sm_86`'s `99 KiB` opt-in shared memory budget with L2 `evict_first` streaming for weight loads *(note: `sm_86` MoE headers are compile-verified via `test_headers_compile_cuda`; no standalone `sm_86` MoE runtime test is included in this package yet)*.
- **x86_64 AVX-512 VNNI without AVX-512 VBMI (e.g., Intel Cascade Lake-X / Xeon):** zero-VBMI CPU MoE/dense kernels using `TB=64` tile-decode-once and `vpdpbusd` accumulation for hybrid GPU+CPU offloading.

## Supported Features & Limitations

| Dimension | Fast Path (`sm_80` / `sm_86` CUDA & AVX-512 VNNI) | Isolated General Fallback (`general_fallback_*.{h,cuh}`) |
|---|---|---|
| **FITQ 2.0 codes** | All 11 `V=4` codes (`fq1p75`..`fq6`, `plain8`) | All 16 codes (`fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`..`fq6`, `plain8`) |
| **Mixed-width MoE** | Single-launch `InCTA-Sw3` (8 adjacent 3-code triplets) + `Bkt-3Str` (any 3-code triplet) | Arbitrary per-expert code maps (`>4` distinct codes per layer, up to all 16) |
| **Hadamard rotations** | `rot_in` in `{1, 16, 32, 64, 128, 256}`, `rot_out = 128` | `rot_in` in `{1..1024}` (power of 2), `rot_out` in `{1..256}` (power of 2) |
| **Matrix dimensions** | `N % 128 == 0`, `K % 128 == 0` | Any 16-aligned `N >= 16`, `K >= 16` |
| **Activations & extras** | `SwiGLU`, `ClampedSwiGLU`, `Relu2Tanh` | `Linear`, `SwiGLU`, `ClampedSwiGLU`, `Relu2Tanh`, `GeGLU`, `GeGLUTanh`, optional `bias`, `out_mask`, `split_gate_up` |
| **Arithmetic** | Normative IEEE-754 (`__fadd_rn` / `__fsub_rn` / `__fmul_rn`; **never** compile with `--use_fast_math`) | Normative IEEE-754 (FP32 accumulation, deterministic combine) |

**Not supported in this package:**
- Hopper (`sm_90`), Ada (`sm_89`), and Blackwell (`sm_100`/`sm_120`) specialized WGMMA/tcgen05 paths.
- AMD ROCm/HIP and Apple Silicon Metal inference kernels.
- Non-16-aligned matrix dimensions or non-power-of-two rotation block sizes (rejected loudly with explicit validation errors).

## Directory Layout

```text
kernels/fitq2_core/
  CMakeLists.txt                   # Standalone CMake build + CTest (CUDA and AVX-512 auto-detected/toggleable)
  LICENSE                          # Apache-2.0
  NOTICE                           # Attribution notices (including Morrowmake/fitq)
  README.md                        # This file
  DESIGN.md                        # Architecture notes, Ampere sm_80 vs sm_86 trade-offs, AVX-512 VNNI design
  include/fitq2_core/
    abi.h                          # ABI version guard (FITQ2_CORE_ABI_VERSION = 1)
    spec.h                         # Canonical 16-code FITQ 2.0 metadata & bit-exact integer decoder helpers
    repack.h                       # Canonical GPU repack_hybrid & CPU band128 weight repacking
    plan.h                         # Strict fail-loud JSON dispatch plan loader (FITQ2_PLAN)
    arch_policy.cuh                # Compile-time ArchPolicy<SM_80 | SM_86> knobs
    codec_cuda.cuh                 # Public CUDA tile-codec wrapper
    hadamard_cuda.cuh              # Explicit IEEE-754 FWHT + block-128 A8 quantization
    epilogue_cuda.cuh              # Activation, unrotation, and output-dtype epilogues
    dense_cuda.cuh                 # Dense linear CUDA fast-path entry points
    moe_cuda.cuh                   # MoE CUDA fast-path entry points
    general_fallback_host.h        # Host FP32/FP64 reference & general fallback (all 16 codes)
    general_fallback_cuda.cuh      # Strictly isolated CUDA general fallback (all 16 codes)
    cpu_avx512vnni.h               # Public x86_64 AVX-512 VNNI CPU backend interface
    detail/                        # Shared CUDA implementation headers
  src/
    cpu_avx512vnni.cpp             # Zero-VBMI AVX-512 VNNI CPU kernels
  adapters/
    pytorch_sm80/                  # Standalone PyTorch C++ extension + Python module (sm_80)
  tests/
    test_general_fallback_host.cpp # 69 dense checks (all 16 codes) + 8-code MoE + fail-loud validation
    test_planted_fault_host.cpp    # Planted-fault RED control (corrupt stream/scale + malformed inputs)
    test_phase1_host.cpp           # Spec, repack, and bit-exact host unit tests
    test_phase2_host.cpp           # Plan & dispatch unit tests
    test_cpu_avx512vnni_host.cpp   # AVX-512 VNNI tile-decode (11/11 V=4) + band128 matmul vs ref (skips if no VNNI)
    test_headers_compile_cuda.cu   # Compile verification of every public header for sm_80 and sm_86
    test_phase1_codec_cuda.cu      # CUDA codec parity tests (requires nvcc + Ampere GPU)
    test_phase2_cuda.cu            # CUDA Hadamard/epilogue/MoE tests (requires nvcc + Ampere GPU)
    test_sm80_gpu_proof.py         # PyTorch sm_80 fast-path + general-fallback + fail-loud GPU test suite
    test_real_hf_shards.py         # Optional zero-disk HTTP-Range check on public MIT FITQ 2.0 HF checkpoints
```

## Building & Running Tests

### 1. Host / CPU Build & CTest (no GPU required)
```bash
cmake -S kernels/fitq2_core -B build_fitq2_core \
  -DFITQ2_CORE_BUILD_TESTS=ON \
  -DFITQ2_CORE_ENABLE_CUDA=OFF
cmake --build build_fitq2_core -j
ctest --test-dir build_fitq2_core --output-on-failure
```
On CPUs without AVX-512 VNNI, pass `-DFITQ2_CORE_ENABLE_AVX512=OFF` to build header-only tests.

### 2. CUDA Test Build (requires CUDA toolkit + Ampere GPU)
```bash
cmake -S kernels/fitq2_core -B build_fitq2_cuda \
  -DFITQ2_CORE_BUILD_TESTS=ON \
  -DFITQ2_CORE_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80;86"
cmake --build build_fitq2_cuda -j
ctest --test-dir build_fitq2_cuda --output-on-failure
```

### 3. Standalone PyTorch `sm_80` Extension & GPU Test Suite
See [`adapters/pytorch_sm80/README.md`](adapters/pytorch_sm80/README.md):
```bash
python3 kernels/fitq2_core/adapters/pytorch_sm80/build_ext.py
python3 kernels/fitq2_core/tests/test_sm80_gpu_proof.py \
  --so kernels/fitq2_core/adapters/pytorch_sm80/build/fitq2_sm80.so
```
Optional zero-disk check against public MIT-licensed Hugging Face FITQ 2.0 shards (uses HTTP Range requests only, writes nothing to disk):
```bash
python3 kernels/fitq2_core/tests/test_real_hf_shards.py \
  --so kernels/fitq2_core/adapters/pytorch_sm80/build/fitq2_sm80.so
```
