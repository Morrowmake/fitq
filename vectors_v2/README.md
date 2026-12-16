# FITQ `2.0-dev` Conformance Vectors

Compact deterministic binary container version `2` (`meta.snapshot = "2.0-dev"`) conformance files and their
`fitq-golden/1` expectations (`EXPECTED.json`). All weights are deterministically generated synthetic data; no model
weights or machine-specific paths are included.

## Files

| Entry | Coverage |
|---|---|
| `single.fitq` | Single-file container `v2` with compact records (no `L`/`kS`/`V`/`centre`/`s_row_dtype`), unconditional FP32 linear `s_row`, all 15 `fq0p5`–`fq6` `packed` codes (rotated & unrotated), `plain8`, `int8row`, short-ring `packedrow` (`V=16/8/4`, `f_bits=0..4`, zero pad bits), `exact` (`BF16`/`F32`/`BOOL`/`U32`), `signs`, `meta.partial = null`, `meta.a8_block_size = 128`, and float-free `v2 weights_sha256` |
| `sharded/` | Sharded container `v2` model folder (`required_features: ["sharded"]`, header-only `model.fitq`, `*.fitq.shard` payload shards, `config.json` + `tokenizer.json` in `meta.source_files`) holding the **exact same logical tensors** and identical layout-invariant `weights_sha256` as `single.fitq` |
| `EXPECTED.json` | Expected decoded values, SHA-256 digests, shard descriptors, and `weights_sha256` in `fitq-golden/1` format |

## Verification

Run the independent Python + NumPy reference reader from the repository root:

```bash
python3 reader2/fitq_read.py --vectors-v2
python3 reader2/fitq_golden.py --check vectors_v2/EXPECTED.json
```
