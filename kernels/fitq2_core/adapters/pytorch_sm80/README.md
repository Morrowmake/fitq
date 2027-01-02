# Standalone PyTorch `sm_80` Adapter (`adapters/pytorch_sm80`)

Thin PyTorch C++ extension (`fitq2_sm80.so`) and Python wrapper compiling directly against `kernels/fitq2_core/include/fitq2_core/`.

## Build

Requires PyTorch with CUDA toolkit matching your GPU (`sm_80` default; override with `FITQ2_CUDA_ARCH=86` if desired):

```bash
python3 kernels/fitq2_core/adapters/pytorch_sm80/build_ext.py
```

To inspect per-kernel register usage and local-memory spill counts from `ptxas`:

```bash
PTXAS_VERBOSE=1 python3 kernels/fitq2_core/adapters/pytorch_sm80/build_ext.py
```

## Verify on GPU

```bash
# Synthetic fast-path, all-16-code general fallback, 8-code MoE, and fail-loud tests:
python3 kernels/fitq2_core/tests/test_sm80_gpu_proof.py \
  --so kernels/fitq2_core/adapters/pytorch_sm80/build/fitq2_sm80.so

# Optional: zero-disk HTTP-Range verification against public MIT FITQ 2.0 HF checkpoints:
python3 kernels/fitq2_core/tests/test_real_hf_shards.py \
  --so kernels/fitq2_core/adapters/pytorch_sm80/build/fitq2_sm80.so
```

## Python API Summary

- `fitq2_linear(...)` / `Fitq2DenseWorkspace`: fast-path `V=4` dense linear (128-aligned `N`, `K`, `rot_out=128`).
- `fitq2_linear_general(...)`: isolated general fallback supporting all 16 FITQ 2.0 codes, `rot_in` `1..1024`, `rot_out` `1..256`, 16-aligned non-128 dims, `bias`, and `out_mask`.
- `Fitq2MoeLayerHandle` / `Fitq2MoeWorkspace`: fast-path single-code and 3-code mixed (`InCTA-Sw3` & `Bkt-3Str`) MoE layer handle.
- `Fitq2MoeGeneralHandle`: isolated general-fallback MoE handle supporting `>4` codes per layer (up to all 16), `V=16`/`V=8`, non-128 dims, `split_gate_up`, `bias`, and all 6 activations (`linear`, `swiglu`, `clamped_swiglu`, `relu2_tanh`, `geglu`, `geglu_tanh`).
- Environment variables: `FITQ2_EXT` (directory containing `fitq2_sm80.so`), `FITQ2_PLAN` (optional JSON band-dispatch plan).
