# FITQ `2.0-dev` Conformance Vectors

Compact deterministic FITQ 2.0 (`version = 2`, `meta.snapshot = "2.0-dev"`, `tile_order = "input_major"`) standard
safetensors conformance checkpoints and their `fitq-golden/1` expectations (`EXPECTED.json`). All weights are
deterministically generated synthetic data; no model weights or machine-specific paths are included.

## Files

| Entry | Coverage |
|---|---|
| `single/` | Single-shard FITQ 2.0 safetensors folder (`fitq_manifest.json`, 256-byte aligned + 16 KiB padded `model.safetensors`, `model.safetensors.index.json`) with compact records, `tile_order: "input_major"` (`[K/16, N/16, W]`) including non-square `32x16` matrices, unconditional FP32 linear `s_row`, all 15 `fq0p5`–`fq6` `packed` codes (rotated & unrotated), `plain8`, `int8row`, short-ring `packedrow` (`V=16/8/4`, `f_bits=0..4`, zero pad bits), `exact` (`BF16`/`F32`/`BOOL`/`U32`), `signs`, `meta.partial = null`, `meta.a8_block_size = 128`, and float-free `v2 weights_sha256` |
| `sharded/` | Multi-shard FITQ 2.0 safetensors model folder (`fitq_manifest.json`, `model-0000k-of-0000n.safetensors`, `model.safetensors.index.json`, `config.json` with tiny `quantization_config`, `tokenizer.json` in `meta.source_files`) holding the **exact same logical tensors** and identical layout-invariant `weights_sha256` as `single/` |
| `EXPECTED.json` | Expected decoded values, SHA-256 digests, shard descriptors, and `weights_sha256` in `fitq-golden/1` format |

## Verification

Run the independent Python + NumPy reference reader from the repository root:

```bash
python3 reader2/fitq_read.py --vectors-v2
python3 reader2/fitq_golden.py --check vectors_v2/EXPECTED.json
```
