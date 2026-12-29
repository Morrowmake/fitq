# FITQ `2.0-dev` Conformance Vectors

Compact deterministic FITQ 2.0 (`version = 2`, `meta.snapshot = "2.0-dev"`, `tile_order = "input_major"`) standard
safetensors conformance checkpoints and their `fitq-golden/1` expectations (`EXPECTED.json`). All weights are
deterministically generated synthetic data; no model weights or machine-specific paths are included.

## Files

| Entry | Coverage |
|---|---|
| `single/` | Single-shard FITQ 2.0 safetensors folder (`fitq_manifest.json`, 256-byte aligned + 16 KiB padded `model.safetensors`, `model.safetensors.index.json`) with compact records, `tile_order: "input_major"` (`[K/16, N/16, W]`) including non-square `32x16` matrices, unconditional FP32 linear `s_row`, all 15 `fq0p5`–`fq6` `packed` codes (rotated & unrotated), `plain8`, `int8row`, short-ring `packedrow` (`V=16/8/4`, `f_bits=0..4`, zero pad bits), `exact` (`BF16`/`F32`/`BOOL`/`U32`), `signs`, `meta.partial = null`, `meta.a8_block_size = 128`, and float-free `v2 weights_sha256` |
| `sharded/` | Multi-shard FITQ 2.0 safetensors model folder (`fitq_manifest.json`, `model-0000k-of-0000n.safetensors`, `model.safetensors.index.json`, `config.json` with tiny `quantization_config`, `tokenizer.json` in `meta.source_files`) holding the **exact same logical tensors** and identical layout-invariant `weights_sha256` as `single/` |
| `block_float/` | Block-scaled `exact` weights (`FORMAT.md` section 1.3.1, `meta.required_features = ["exact_block_float"]`, `meta.snapshot = "2.0"`): FP8 `F8_E4M3`/`F8_E5M2` and FP4 in `I8`/`U8`, with `F32`, `F16`, `BF16`, `F8_E8M0` and `U8` scales, per block, per row and per tensor, and partial blocks at the edges |
| `ragged/` | Routed experts of different widths (`FORMAT.md` section 1.4): one gated MoE layer of width 384 (`D = 16`) whose 3 experts keep 3, 1 and 2 blocks of 128 neurons; `gate_up` in `fq2`, `down` in `fq4`. `EXPECTED.json` holds the stored matrices; at full width the missing rows and columns are zero |
| `ragged_refused/` | Copies of `ragged/` with one fault in the signed manifest each. `no_feature`: widths differ, but the required feature and its summary are missing. `summary_mismatch`: the summary gives expert 2 one block, its records have two. `align_blocks_2`: `align_blocks` is 2, only 1 is defined |
| `EXPECTED.json` | Expected decoded values, SHA-256 digests, shard descriptors, and `weights_sha256` in `fitq-golden/1` format; `refused` lists the folders a reader must refuse, with the reason |
| `e2e_256x512/` | Full-size `256×512` end-to-end forward-pass test suite across all 15 FITQ 2.0 codes (`fq0p5`–`fq6`) with real `128×128` input & output Hadamard rotations (`rot_in=128, rot_out=128`, 4 input blocks × 2 output blocks) and block-128 dynamic INT8 activation references (`e2e_reference.npz` + `e2e_expected.json`: raw FP32 `X` `[4, 512]`, `X_rot`, per-128-block INT8 `X_q` & FP32 `X_scale`, `X_block_sum`, exact `int32` block dot sums `dot_u8` + signed-`i8` `dot_s8` for `fq5`/`fq5p5`/`fq6`, rotated `y_rot_a8`, and final unrotated `y_a8` and `y_fp32` outputs) |

## Verification

Run the independent Python + NumPy reference reader from the repository root:

```bash
python3 reader2/fitq_read.py --vectors-v2
python3 reader2/fitq_golden.py --check vectors_v2/EXPECTED.json
python3 reader2/fitq_golden.py --e2e-256x512
```

`ragged/` and `ragged_refused/` are written by `generate_ragged` in `reader2/fitq_golden.py`:

```bash
python3 -c "import sys; sys.path.insert(0, 'reader2'); import fitq_golden; fitq_golden.generate_ragged('vectors_v2')"
```
