<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright 2026 Morrowmake -->
# FITQ 2.0 — Format Specification

> **Container version `2`** (`meta.snapshot = "2.0"` or `"2.0-dev"`). FITQ 2.0 checkpoints are standard Hugging Face sharded `safetensors` folders accompanied by a compact canonical JSON manifest (`fitq_manifest.json`) and a small `quantization_config` block in `config.json`. Legacy FITQ 1.0 (`.fitq` binary containers, container version `1`) is archived separately and refused by FITQ 2.0 readers and writers.

---

## 1. Standard Sharded `safetensors` Container & `fitq_manifest.json` Schema

FITQ 2.0 stores quantized weights exclusively in **standard Hugging Face sharded `safetensors`** files paired with a compact canonical JSON manifest (`fitq_manifest.json`), a standard Hugging Face shard index (`model.safetensors.index.json`), and a tiny `quantization_config` pointer in `config.json`.

### 1.1 Folder Layout & Alignment Invariants

- **Safetensors shards:** `model.safetensors` (single-shard) or `model-0000k-of-0000n.safetensors` (multi-shard) + standard `model.safetensors.index.json` (`metadata` + `weight_map`). Readable by stock `safetensors.safe_open`, `huggingface_hub`, and Hugging Face Hub viewers.
- **Standard per-part tensor names:** `<w>.streams` (`U32`, `[K/16, N/16, W]` input-major for `packed`; `[R, row_words]` for `packedrow`), `<w>.s_row` (`F32`, `[N]`), `<w>.out_signs` (`U32`, `[ceil(N/32)]`), `<w>.q` (`U8`, `[N, K]` or `[R, d]`), `<w>.scales` (`F16`, `[R]`), `<s>.signs` (`U32`, `[ceil(n/32)]`), and native `<w>` for `exact` tensors.
- **Cross-platform zero-copy alignment (Apple Silicon Metal `newBufferWithBytesNoCopy`, unified-memory GPUs, CPU SIMD, discrete GPUs):**
  - Each shard's safetensors JSON header is minimally space-padded so the binary data buffer starts on a **`256`-byte boundary** (`(8 + header_len) % 256 == 0`).
  - Every quantized weight/scale tensor (`streams`, `q`, `s_row`, `scales`) and every tensor `>= 256` bytes starts on a **`256`-byte boundary** (exact 256-byte multiples are placed first with zero pad tensors; non-multiple large/quantized tensors receive zero-filled `__fitq_pad_<i>` `U8` tensors; tiny `< 256` B odd tensors are grouped at shard end).
  - Each shard's total file size is padded to a **`16 KiB` (`16,384`-byte) multiple** via a final zero-filled `__fitq_shard_pad` `U8` tensor when needed.
- **Compact `fitq_manifest.json`:** Canonical ASCII JSON (`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=True`, `allow_nan=False`) with exact top-level keys:
  ```json
  {"format":"FITQ","meta":{...},"tensors":{...},"tile_order":"input_major","version":2}
  ```
- **Tiny `quantization_config` in `config.json`:**
  ```json
  "quantization_config": {
    "quant_method": "fitq",
    "version": "2.0",
    "tile_order": "input_major",
    "manifest": "fitq_manifest.json"
  }
  ```
  (`"version"` matches `meta.snapshot`, i.e. `"2.0"` or `"2.0-dev"` for development snapshots.) Per-tensor metadata lives exclusively in `fitq_manifest.json` — never bloated into `config.json`.

### 1.2 Container v2 Rules & Required `meta` Keys

1. **Immutable code names:** Each code name (`fq0p5` .. `fq6`) identifies one exact mathematical formula (`V`, `L`, `kS_c`, `f_bits`, `sc`, `delta`, `centre`, hash constants) forever. Any future codebook improvement at any bit-width receives a new code name rather than redefining an old one.
2. **`meta.names` (REQUIRED, explicit):** Every FITQ 2.0 manifest MUST store explicit `meta.names` with exact non-empty string keys `{"embedding", "experts", "head", "layers"}` (zero implicit model default).
3. **`meta.partial` (REQUIRED):** Must be `null` for a complete model, or `{"layers": [l, ...]}` (sorted distinct non-negative integers, optionally with `"ends": true`) for a layer-set checkpoint. Readers MUST validate `meta.partial` on open; `load()` refuses non-`null` `meta.partial` by default (unless `allow_partial=True`), and drafter pairing refuses partial checkpoints.
4. **`meta.trim` (optional, non-complete marker):** Optional object marking a cut/trimmed engine-check checkpoint (e.g., `{"layers": k, "of": L, ...}`). A checkpoint carrying non-`null` `meta.trim` is NOT a complete model and MUST be refused by `load()` (unless explicitly opted in via `allow_trim=True` / `allow_partial=True`), drafter pairing, `fitq verify` (default), and independent reference readers (`reader2`).
5. **`meta.a8_block_size` (optional, default `128`):** Valid values when present are `null` (whole-token `A8`) or a power-of-2 integer `>= 16`. When absent, engines MUST default to `128` for FITQ 2.0 checkpoints. Readers MUST refuse malformed values.
6. **`meta.required_features` (hard-fail if unknown):** A sorted list of distinct non-empty feature strings required to decode this checkpoint. In FITQ 2.0, safetensors sharding and FP32 linear `s_row` are native, so `meta.required_features` is omitted by default. The known features (`KNOWN_REQUIRED_FEATURES_V2`) are `"exact_block_float"` (section 1.3.1) and `"ragged_expert_intermediate"` (section 1.4). Every reader MUST refuse the checkpoint with a clear error if `meta.required_features` contains any feature it does not implement.
7. **`meta.optional_extensions` (safe to ignore):** Optional JSON object holding strictly non-semantic metadata (provenance, hints, stats pointers) that readers may safely ignore without altering decoded weights.
8. **Forbidden `meta` keys & `meta.source_files`:** `meta.sizes` and `meta.stats` are forbidden in `fitq_manifest.json`; per-tensor stats live in the `fitq_stats.json` sidecar listed in `meta.source_files`. Every entry in `meta.source_files` maps a plain filename (`[A-Za-z0-9_.-]+`, never `.`, `..`, `fitq_manifest.json`, `*.safetensors`, `*.safetensors.index.json`, or legacy `*.fitq` / `*.fitq.shard`) to `{"bytes": int, "sha256": hex64}` and is verified byte-exact beside `fitq_manifest.json`. Specifically for `config.json`, `meta.model.config_sha256` hashes the base model's pre-annotation `config.json` so every FITQ bit-width of the same base model shares one identical hash for generic drafter pairing (§5), whereas `meta.source_files["config.json"].sha256` hashes the published annotated `config.json` on disk (with `quantization_config`). Serving loaders verifying the folder's on-disk `config.json` integrity MUST check `meta.source_files["config.json"].sha256` rather than comparing raw `config.json` bytes against `meta.model.config_sha256`.
9. **Unconditional FP32 linear scales:** In container version `2`, every `packed` and `plain8` linear weight matrix stores `s_row` as IEEE-754 little-endian **FP32** (`4 * N` bytes, finite normal values `|s| >= 2^-126`). Lookup tables (`int8row`, `packedrow`) store `scale` as IEEE-754 little-endian **FP16** (`2 * R` bytes, finite non-zero) to avoid multi-hundred-MB overhead on large n-gram / PLE tables.
10. **Compact v2 tensor records & illegal `1.0` codes:** Because `(L, kS, V, centre)` are immutable properties of `code` and FP32 linear `s_row` is mandatory in container version `2`, v2 tensor records MUST omit `L`, `kS`, `V`, `centre`, and `s_row_dtype` from `fitq_manifest.json` (`~16%` smaller manifest JSON on 512-expert MoE models). `unit` remains explicitly stored as an exact FP32 JSON float, and decoders MUST decode with the stored `unit`. Legacy FITQ `1.0` trellis codes (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`) are **illegal** in container version `2`: both writers and readers MUST refuse them unconditionally (they MUST NOT be skipped as unknown records).
11. **Integrity & unambiguous, engine-friendly `meta.weights_sha256`:** Every FITQ 2.0 manifest stores `meta.tensor_sha256`, `meta.weights_sha256`, and `meta.signature`:
    - `meta.tensor_sha256`: `{tensor_name: sha256_hex}` over each tensor's part bytes concatenated in sorted part-name order. Multi-GPU / distributed serving loaders MAY verify `meta.tensor_sha256` lazily per shard (or per needed tensor) at load time after verifying `meta.signature` and `meta.weights_sha256` on open; full offline verifiers (`fitq verify` and independent reference readers) MUST check every tensor across all shards.
    - `meta.weights_sha256` **(normative float-free algorithm for `version >= 2`):** Layout-invariant digest reproducible bit-for-bit in any language (Zig, C, Rust, Python) with zero floating-point formatting:
      1. Build `logical_tensors` by copying `tensors` with physical layout keys `"parts"` and `"shard"` omitted from every tensor record.
      2. In every tensor record containing a numeric `"unit"` field (`packed` and `packedrow`), replace `"unit"` with its exact **8-character lowercase big-endian IEEE-754 binary32 hex string** — i.e., `struct.pack(">f", float(unit)).hex()` in Python, `snprintf(buf, 9, "%08x", f32_bits)` in C, `format!("{:08x}", unit_f32.to_bits())` in Rust, or `std.fmt.bufPrint(&buf, "{x:0>8}", .{@as(u32, @bitCast(unit_f32))})` in Zig (e.g., `0.75292885` -> `"3f40bff2"`).
      3. Serialize `{"tensor_sha256": meta.tensor_sha256, "tensors": logical_tensors}` as canonical ASCII JSON: object keys sorted by Unicode code point, separators `","` and `":"` with zero whitespace, ASCII string escaping (`ensure_ascii=True`), base-10 integer literals only (zero floating-point literals remain in any standard v2 record).
      4. Compute `SHA-256` over those ASCII bytes and encode as 64 lowercase hex digits. Re-sharding a checkpoint or converting between single-shard and multi-shard preserves identical `weights_sha256` (preserving pinned drafters).
    - `meta.signature`: SHA-256 of the stored canonical `fitq_manifest.json` bytes with the 64 hex characters of `meta.signature` replaced by ASCII `'0'`. Covers the complete physical manifest (every tensor record, shard index, and `meta.shards` descriptor).

#### Normative `v2 weights_sha256` Test Vector

Given a v2 manifest with two tensors (whether single-shard or multi-shard, ignoring their `"parts"` and `"shard"` fields):
- `"L0.in.q"`: `kind="signs"`, `layer=0`, `role="signs"`, `shape=[16]`, `n=16`, `block=16`, `tensor_sha256 = "11" * 32`
- `"model.layers.0.self_attn.q_proj.weight"`: `kind="packed"`, `layer=0`, `role="attn"`, `shape=[16, 16]`, `code="fq0p5"`, `effort="1x"`, `rot_in=16`, `rot_out=1`, `sign_in="L0.in.q"`, `tile_order="input_major"`, `unit=0.7529288530349731` (IEEE-754 binary32 `0x3F40BFF2` -> `"3f40bff2"`), `tensor_sha256 = "22" * 32`

<!-- weights-sha256-v2:begin -->
```text
preimage {"tensor_sha256":{"L0.in.q":"1111111111111111111111111111111111111111111111111111111111111111","model.layers.0.self_attn.q_proj.weight":"2222222222222222222222222222222222222222222222222222222222222222"},"tensors":{"L0.in.q":{"block":16,"kind":"signs","layer":0,"n":16,"role":"signs","shape":[16]},"model.layers.0.self_attn.q_proj.weight":{"code":"fq0p5","effort":"1x","kind":"packed","layer":0,"role":"attn","rot_in":16,"rot_out":1,"shape":[16,16],"sign_in":"L0.in.q","tile_order":"input_major","unit":"3f40bff2"}}}
weights_sha256 a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57
```
<!-- weights-sha256-v2:end -->

### 1.3 Storage Kinds & Exact v2 Record Schemas

Container version `2` supports exactly **6 orthogonal storage kinds** (retired kinds `plain6`, `int6row`, `packed4row`, `nvfp4`, `mxfp8` are refused, and legacy FITQ `1.0` trellis codes `t2..t6` are illegal in container version `2` and MUST be refused unconditionally by both writers and readers):

Every tensor entry in `fitq_manifest.json` carries the **6 common keys**: `kind` (`str`), `layer` (`int`), `parts` (`{part_name: safetensors_tensor_name}`), `role` (`str`), `shape` (`list[int]`), and `shard` (`int`, `0`-based index into `meta.shards`).

| Kind | Exact v2 Extra Keys | Parts (`logical` -> `safetensors` name, dtype, shape, bytes) | Value / Constraints |
|---|---|---|---|
| `packed` | `code`, `effort`, `rot_in`, `rot_out`, `sign_in`, `tile_order`, `unit` | `streams` -> `<w>.streams` `U32` `[K/16, N/16, W]` (`(N/16)*(K/16)*4*W` B); `s_row` -> `<w>.s_row` `F32` `[N]` (`4*N` B); `out_signs` -> `<w>.out_signs` `U32` `[ceil(N/32)]` (`4*ceil(N/32)` B, *iff `rot_out > 1`*) | `shape = [N, K]` (`N, K` positive multiples of `16`); `code in fq0p5..fq6`; `tile_order = "input_major"`; `rot_in`/`rot_out` powers of 2 dividing `K`/`N`; `sign_in` non-null iff `rot_in > 1`. `w_tilde = ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)`. |
| `plain8` | `rot_in`, `rot_out`, `sign_in` | `u8` -> `<w>.q` `U8` `[N, K]` (`N*K` B); `s_row` -> `<w>.s_row` `F32` `[N]` (`4*N` B); `out_signs` -> `<w>.out_signs` `U32` `[ceil(N/32)]` (`4*ceil(N/32)` B, *iff `rot_out > 1`*) | `shape = [N, K]` (`N, K` positive multiples of `16`); `u in [0..255]`, `q = u - 128`. `w_tilde = fp32(s_row) * fp32(u - 128)`. |
| `int8row` | *(none)* | `scale` -> `<w>.scales` `F16` `[R]` (`2*R` B); `u8` -> `<w>.q` `U8` `[R, d]` (`R*d` B) | `shape = [R, d]` (`R, d >= 1`); no rotation; `u in [0..255]`. `w = fp32(scale) * fp32(u - 128)`. |
| `packedrow` | `code`, `effort`, `unit` | `scale` -> `<w>.scales` `F16` `[R]` (`2*R` B); `streams` -> `<w>.streams` `U32` `[R, row_words]` (`4*R*row_words(d, V, kS)` B) | `shape = [R, d]` (`R >= 1`, `d % 32 == 0`; `d % 64 == 0` for `V=16`); `code in fq0p5..fq6`; no rotation. Decodes as `packed` with `s_row := fp32(scale)`. |
| `exact` | `dtype` | `data` -> `<w>` `<dtype>` `shape` (`numel * itemsize` B) | `numel >= 1`; `dtype` in `BOOL, U8, I8, U16, I16, U32, I32, U64, I64, F16, BF16, F32, F64, F8_E4M3, F8_E5M2, F8_E8M0`; raw little-endian bytes (`BOOL` bytes strictly `0` or `1`). Optional extra key `block_float` (§1.3.1). |
| `signs` | `block`, `n` | `bits` -> `<s>.signs` `U32` `[ceil(n/32)]` (`4*ceil(n/32)` B) | `shape = [n]` (`n >= 1`, `block` power of 2 dividing `n`); LSB-first bits (`bit 1 = multiply by -1`), unused high bits strictly `0`. |

#### 1.3.1 Block-scaled `exact` weights (`block_float`)

A weight that the source checkpoint ships as FP8 or FP4 elements with one scale per block is stored as shipped: the element bytes and the scale, each as an `exact` record of its own. The weight's record has one extra key, `block_float`, an object with exactly these keys:

| Key | Value |
|---|---|
| `format` | `"fp8"`: one element per byte, record `dtype` `F8_E4M3` or `F8_E5M2`. `"fp4"`: two E2M1 elements per byte, the left column in the **low** nibble, record `dtype` `I8` or `U8` |
| `block` | `[br, bc]`: rows and **logical** columns that share one scale, positive integers |
| `scale` | Name of the scale's record in `tensors` |

- **Shapes:** `shape` is the stored shape `[N, S]`. The matrix is `[N, K]` with `K = S` for `fp8` and `K = 2 * S` for `fp4`. The scale has exactly `ceil(N/br) * ceil(K/bc)` elements in row-major order; its own `shape` is the shipped one and has no other meaning. Blocks at the lower and right edge may be partial.
- **Scale record:** a plain `exact` record (no `block_float`) of `dtype` `F8_E8M0`, `U8`, `F32`, `F16` or `BF16`, with the `role` and `layer` of its weight, named by exactly one weight. It may be in another shard. `F8_E8M0` and `U8` bytes `b` mean `2^(b - 127)`; `b = 255` is refused.
- A source scale whose blocks start again inside the matrix (concatenated tensor-parallel parts) is stored on the finer regular grid, with repeated rows.
- **Values:** `w[r, c] = fp32(element[r, c]) * fp32(scale[r // br, c // bc])`, one FP32 multiplication. The scale always multiplies, also when the shipped name ends in `_scale_inv`. Readers MUST refuse a non-finite element, scale or product.
- **E2M1 nibble:** `0, 0.5, 1, 1.5, 2, 3, 4, 6` for the low three bits, the fourth bit is the sign.
- **Required feature:** `meta.required_features` contains `"exact_block_float"` if and only if at least one record has `block_float`. `meta.snapshot` stays `"2.0"`. Files without it are unchanged.
- **Hashes:** weight and scale have one `tensor_sha256` each. `block_float` is part of the record in the `weights_sha256` preimage (§1.2).
- Weights with more than two dimensions, and layouts with a second scale (NVFP4), have no `block_float` form; they are stored as `BF16` or `F32` values.

```json
"mtp.0.ffn.w1.weight": {"block_float": {"block": [1, 32], "format": "fp4", "scale": "mtp.0.ffn.w1.scale"},
  "dtype": "I8", "kind": "exact", "layer": -1, "parts": {"data": "mtp.0.ffn.w1.weight"}, "role": "mtp", "shape": [2304, 2560], "shard": 0},
"mtp.0.ffn.w1.scale": {"dtype": "F8_E8M0", "kind": "exact", "layer": -1, "parts": {"data": "mtp.0.ffn.w1.scale"},
  "role": "mtp", "shape": [2304, 160], "shard": 0}
```

**Original-basis unrotation (`packed` and `plain8`):** With normalized Sylvester Hadamard blocks `H_b / sqrt(b)` and diagonal `±1` sign vectors (`bit 1 = -1`), `U = blockdiag(H_{rot_in} / sqrt(rot_in)) diag(s_in)` and `V = blockdiag(H_{rot_out} / sqrt(rot_out)) diag(s_out)`. Decoders recover `W = V^T W_tilde U = diag(s_out) blockdiag(H_{rot_out} / sqrt(rot_out)) W_tilde blockdiag(H_{rot_in} / sqrt(rot_in)) diag(s_in)` in FP64, rounded once to FP32.

### 1.4 Optional Feature: Routed Experts of Different Widths (`ragged_expert_intermediate`)

A routed expert may store fewer intermediate neurons than its layer's width `I` in `config.json` (which stays as it is), in whole blocks of 128: expert `e` stores `I_e = 128 * n_e` neurons, `1 <= n_e <= I / 128`. The kept neurons keep their original order and are neurons `0 .. I_e-1` of every record of the expert; **neurons `I_e .. I-1` are zero by definition**. An expert with nothing left keeps one block, so no tensor is empty.

| Per expert | Shape at full width | Stored shape | What shrinks |
|---|---|---|---|
| `gate_up` (gated, fused) | `[2 * I, D]` | `[2 * I_e, D]`: rows `0 .. I_e-1` gate, `I_e .. 2 * I_e - 1` up | rows: `streams`, `s_row`, `out_signs` |
| `gate`, `up` (`up` alone or `gate_up` without a gate half when ungated) | `[I, D]` | `[I_e, D]` | rows: `streams`, `s_row`, `out_signs` |
| `down` | `[D, I]` | `[D, I_e]` | columns: `streams` |
| `signs` record in `down`'s `sign_in` | `n = I` | `n = I_e` | `bits` |

Everything else stays at full width: the `D` side of these records (`down`'s `s_row` and `out_signs`, the input signs of gate/up), router, norms, shared experts, dense MLPs. Kinds, codes, tile order, alignment and hashes follow sections 1.1-1.3. In a layer with a narrower expert, `rot_out` of every expert's gate/up and `rot_in` of its `down` are 128, and `meta.a8_block_size` is 128, `null` or absent.

**Manifest.** Some expert is narrower than `I` **if and only if** `meta.required_features` lists `"ragged_expert_intermediate"` and `meta` has the summary:

```json
"ragged_expert_intermediate": {"align_blocks": 1, "block": 128,
                               "layers": {"5": {"blocks": [19, 56, 13], "full_blocks": 56}}}
```

- `layers` lists exactly the layers with a narrower expert; `full_blocks = I / 128`; `blocks[e] = n_e`, one entry per expert `0 .. E-1`.
- The key is `"<l>"` for records named `<meta.names.layers><l>.<meta.names.experts>.<e>.<proj>`, and `"mtp.<i>"` for `mtp.layers.<i>...` or `mtp_layers.<i>...`; decimal without padding.
- `align_blocks` is the step of `n_e` in blocks. Only `1` is defined.

**Readers without this feature** MUST refuse the checkpoint by name (section 1.2, rule 6). **Readers with it** MUST refuse:

- the feature without the summary or the reverse; another `block` or `align_blocks`; `n_e` outside `1 .. full_blocks`; a listed layer in which no expert is narrower;
- a summary that disagrees with the record shapes (rows of gate/up, columns of `down`), and a layer that is not listed but has experts of different widths;
- in a listed layer: any expert's gate/up record with `rot_out != 128` or `down` record with `rot_in != 128`, or a checkpoint whose `meta.a8_block_size` is neither `128`, `null`, nor absent;
- when the model's expert width is known: `128 * full_blocks != I`, or an unlisted layer whose width is not `I`.

In a checkpoint without the feature, a layer whose experts have different widths that are all multiples of 128 MUST be refused; it lost its feature entry. Everything else reads as before.

**Loading.** An engine may zero-pad at load to the usual `[E, 2 * I, D]` and `[E, D, I]`: zero rows at the end of the gate half and of the up half, zero columns at the end of `down`. Or it keeps the stored widths and stops after `n_e` blocks; the result is the same up to the order of additions.

**Tensor parallelism.** Split the `n_e` kept blocks of each expert over the ranks, not the range `0 .. I-1`: the kept neurons are at the front, so equal parts of the original width would leave the last ranks without work. A rank takes whole blocks: their rows from the gate half and from the up half, their columns of `down` and their part of its input signs. Shares may differ and may be zero. Which rank takes which block is up to the engine.

**All-zero rows.** `s_row` must be a normal FP32 number (section 1.2, rule 9). A row that is zero in the rotated basis is stored with `s_row = 2^-126` and any valid stream; it decodes to magnitudes below `1e-35`.

---

## 2. Unified 15-Code `fq` Ladder (`0.50–6.00 bpw` + `plain8`)

All 15 trellis codes share the frozen FITQ 32-bit hash constant tables:
- `K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)`
- `K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)`

All codes emit unsigned 8-bit code values `q in [0, 240]` and dequantize with the exact FP32 chain (using each code's exact mathematical `centre` and the record's stored FP32 `unit`):
```text
w_tilde = ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)
```

| Code | Rate (bpw) | Family | `V` | `L` | `kS_c` | `f_bits` | `sc` | `delta` | `W` (u32/tile) | `q` range | `centre` | `unit` *(informative default, fp32 hex)* | Default `keep` | `fast` `keep` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| `fq0p5` | 0.50 | `V16_LIN` | 16 | 32 | 8 | 0 | 1 | 0 | 4 | `0..3` | `1.5` | `0.75292885` (`0x3F40BFF2`) | 2048 | 512 |
| `fq0p75` | 0.75 | `V16_TERN` | 16 | 32 | 12 | 0 | 1 | 0 | 6 | `0..2` | `1.0` | `1.28297448` (`0x3FA43882`) | 512 | 256 |
| `fq1` | 1.00 | `U4_V8` | 8 | 32 | 8 | 0 | 1 | 0 | 8 | `0..15` | `7.5` | `0.20955482` (`0x3E56958A`) | 1024 | 512 |
| `fq1p25` | 1.25 | `Q2` | 8 | 32 | 10 | 0 | 1 | 0 | 10 | `0..30` | `15.0` | `0.14909799` (`0x3E18AD25`) | 1024 | 512 |
| `fq1p5` | 1.50 | `Q2` | 8 | 32 | 12 | 0 | 1 | 0 | 12 | `0..30` | `15.0` | `0.15032513` (`0x3E19EED5`) | 512 | 256 |
| `fq1p75` | 1.75 | `Q2` | 4 | 32 | 7 | 0 | 1 | 0 | 14 | `0..30` | `15.0` | `0.16106264` (`0x3E24ED9B`) | 2048 | 1024 |
| `fq2` | 2.00 | `Q3` | 4 | 32 | 8 | 0 | 1 | 0 | 16 | `0..45` | `22.5` | `0.12524486` (`0x3E004030`) | 1024 | 512 |
| `fq2p5` | 2.50 | `Q3` | 4 | 32 | 10 | 0 | 1 | 0 | 20 | `0..45` | `22.5` | `0.13025466` (`0x3E05617A`) | 1024 | 512 |
| `fq3` | 3.00 | `Q2+1f` | 4 | 32 | 8 | 1 | 1 | 8 | 24 | `0..38` | `19.0` | `0.14904827` (`0x3E18A01C`) | 1024 | 512 |
| `fq3p5` | 3.50 | `Q2+2f` | 4 | 24 | 6 | 2 | 1 | 4 | 28 | `0..42` | `21.0` | `0.14546478` (`0x3E14F4B8`) | 1024 | 512 |
| `fq4` | 4.00 | `Q3+2f` | 4 | 32 | 8 | 2 | 1 | 4 | 32 | `0..57` | `28.5` | `0.12019884` (`0x3DF62ACF`) | 1024 | 512 |
| `fq4p5` | 4.50 | `Q3+2f` | 4 | 32 | 10 | 2 | 1 | 4 | 36 | `0..57` | `28.5` | `0.12347699` (`0x3DFCE181`) | 1024 | 512 |
| `fq5` | 5.00 | `Q3+3f` | 4 | 32 | 8 | 3 | 4 | 7 | 40 | `0..229` | `114.5` | `0.03301749` (`0x3D073D59`) | 1024 | 512 |
| `fq5p5` | 5.50 | `Q3+4f` | 4 | 24 | 6 | 4 | 3 | 4 | 44 | `0..195` | `97.5` | `0.03854005` (`0x3D1DDC2B`) | 1024 | 512 |
| `fq6` | 6.00 | `Q4+4f` | 4 | 32 | 8 | 4 | 3 | 4 | 48 | `0..240` | `120.0` | `0.03549775` (`0x3D116618`) | 1024 | 512 |

Legacy FITQ `1.0` code names (`t2..t6`) are illegal inside container version `2` (both writers and readers refuse them unconditionally). **The `unit` column above is informative** (the converter's canonical default for each code): decoders MUST ALWAYS decode using the stored FP32 `unit` from each tensor's manifest record (`tensors[name].unit`). (`fast` `keep` is an encoder-only half-width beam option under `--fast-conversion` / `--effort fast` and does not affect wire format or decoding.)

### 2.1 Normative Decoder Formulas (Wrapping `uint32` Arithmetic)

For tile step `t in 0 .. (256 / V) - 1`, phase `ph = t & 3`, coarse `L`-bit circular window state `s` (masked to `L` bits), and optional per-lane fine integer `f[v] in 0 .. (1 << f_bits) - 1`:

```text
A = uint32(s * K0[ph])           # wrapping 32-bit unsigned multiply
B = uint32(s * K1[ph])           # wrapping 32-bit unsigned multiply
```

For each quad `q in 0 .. (V / 4) - 1`, compute the 4-byte packed word `cw` and extract lanes `v = 4 * q + e` (`e = 0..3`) as `c[v] = (cw >> (8 * e)) & 0xFF`:

- **`V16_LIN` (`fq0p5`, `V=16`, `q=0..3`):** `cw = (A >> (2 * q)) & 0x03030303` (values `0..3`).
- **`V16_TERN` (`fq0p75`, `V=16`, `q=0..3`):** `S = uint32(A - ((A >> 1) & 0x55555555))`; `cw = (S >> (2 * q)) & 0x03030303` (values `0..2`, 2-bit `{0,1,2,3} -> {0,1,1,2}`).
- **`U4_V8` (`fq1`, `V=8`, `q=0..1`):** `cw = (A & 0x0F0F0F0F)` for `q = 0`, `((A >> 4) & 0x0F0F0F0F)` for `q = 1` (values `0..15`).
- **`Q2` (`V=8`: `fq1p25`, `fq1p5`; `V=4`: `fq1p75`, `fq3`, `fq3p5`):** `X = A` for `q = 0`, `B` for `q = 1`; `cw = uint32(X - 15 * ((X >> 4) & 0x0F0F0F0F))` (sum of low & high nibble of each byte, values `0..30`).
- **`Q3` (`V=4`: `fq2`, `fq2p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`):** `cw = uint32((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B & 0x0F0F0F0F))` (values `0..45`).
- **`Q4` (`V=4`: `fq6`):** `cw = uint32((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B - 15 * ((B >> 4) & 0x0F0F0F0F)))` (values `0..60`).
- **Vernier fine combination (`f_bits > 0`):** `q[v] = sc * c[v] + delta * f[v]`.

### 2.2 Signed-`i8` Lowering & Factored-`centre` Epilogue

- **Factored-`centre` epilogue (zero in-loop centre subtraction):** Engines accumulate integer dot products `acc_{r,b} = sum_{k in block b} q_{r,k} * a_k` and compute the activation block sum `sum_a[b] = sum_{k in block b} a_k` once during activation quantization. The exact output for row `r` is:
  ```text
  y[r] = s_row[r] * unit * (sum_b scale[b] * acc_{r,b} - centre * (sum_b scale[b] * sum_a[b]))
  ```
- **Signed `s8 × s8` tensor cores:** For `12` of the `15` codes (`fq0p5` .. `fq4p5`), `q <= 57 <= 127`, so unsigned `q` is already a valid signed `int8` with zero bit manipulation. Only `fq5` (`0..229`), `fq5p5` (`0..195`), `fq6` (`0..240`), and `plain8` (`0..255`) exceed `127`; signed `s8` tensor-core kernels apply `q_s8 = int8(q ^ 0x80)` (equivalently `q - 128`) and replace `centre` with `centre - 128.0` in the factored epilogue above.

---

## 3. Tile, Planar Fine & `packedrow` Stream Layout

- **Tile geometry (`input-major` `[K/16, N/16]` on disk):** Each `16 × 16` tile has the exact same internal row-major bitstream (`n_steps = 256 / V` steps, phase `ph = t & 3`, `W` `uint32` words per tile). Across the matrix `[N, K]`, FITQ 2.0 stores tiles in canonical **input-major** outer order `[K/16, N/16, W]` (`<w>.streams` shape `[K/16, N/16, W]`, `tile_order = "input_major"`). Total effective bits per step is `kS = kS_c + V * f_bits`.
- **Separate `[coarse][fine]` ring layout:** For any ring of `n_steps` steps (`n_steps % 4 == 0`), each ring stores `W_c = ceil(n_steps * kS_c / 32)` MSB-first coarse `uint32` words followed by `W_f` planar fine `uint32` words (`W_f = 0` when `f_bits == 0`). When `32 * W_c > n_steps * kS_c`, the low `32 * W_c - n_steps * kS_c` pad bits of word `W_c - 1` MUST be zero.
- **Planar fine word packing (`V = 4`, 4 byte lanes per `uint32` word, byte `e` holds lane `e`):**
  - `f_bits == 1` (`fq3`, `W_f = ceil(n_steps / 8)`): `8` steps per word (`f[t] = (wf[t >> 3] >> (t & 7)) & 0x01010101`). For a half-group tail (`n_steps % 8 == 4`), the upper 4 bits of every byte (`0xF0F0F0F0`) in the final fine word MUST be zero.
  - `f_bits == 2` (`fq3p5`, `fq4`, `fq4p5`, `W_f = n_steps / 4`): `4` steps per word (`f[t] = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303`).
  - `f_bits == 3` (`fq5`, `W_f = ceil(3 * n_steps / 8)`): `8` steps packed into `3` words (`u0`, `u1`, `u2`) per full group (`s0..s5` in bits `0..2` and `3..5` of `u0..u2`; `s6 = ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)`; `s7 = ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)`). For a half-group tail (`n_steps % 8 == 4`), `2` tail words store `s0..s3` in bits `0..5` and bits `6..7` of every byte (`0xC0C0C0C0`) MUST be zero.
  - `f_bits == 4` (`fq5p5`, `fq6`, `W_f = n_steps / 2`): `2` steps per word (`f[t] = (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F`).
- **`packedrow` width rules:** Row width `d` MUST be a multiple of `32` (and a multiple of `64` for `V=16` codes `fq0p5`/`fq0p75`). Each row stores `floor(d / 256)` full 256-value pieces of `W` words plus an optional tail ring of `r = d mod 256` values (`n_steps = r / V`). Every tail ring MUST satisfy `(r / V) * kS_c >= L` and `(r / V) % 4 == 0`, with all unused coarse and fine pad bits strictly zero.

---

## 4. Block-128 Dynamic INT8 Activations (`A8`)

FITQ 2.0 records `meta.a8_block_size = 128` explicitly in `fitq_manifest.json` (valid values: `null` for whole-token `A8`, or a power of 2 `>= 16`; engines MUST read `meta.a8_block_size` when present, defaulting to `128`). Tensors with `rot_in == 1` (unrotated) execute in `A16` (no dynamic `A8` quantization).

- Given rotated activation vector `x_rot = U_in(x)` of width `K` (computed in FP32), partition `x_rot` into contiguous blocks of width `b_a8 = min(meta.a8_block_size, largest_pow2_divisor(K))` (`128` for all standard dimensions `K % 128 == 0`, `K / 128` blocks per token).
- **Normative FP32 operation order (ties-to-even):** For each block `j`:
  ```text
  amax[j]  = max(max_i |x_rot[j, i]|, 1e-8)            # FP32
  s_inv[j] = fp32(127.0) / amax[j]                     # FP32
  a[j, i]  = clamp(round_nearest_even(x_rot[j, i] * s_inv[j]), -127, 127)
  scale[j] = amax[j] / fp32(127.0)                     # FP32
  ```
- **Zero extra weight bytes:** Activation scales are computed dynamically at runtime; stored weight records keep pure `±1` Hadamard signs (`rot_in`, `rot_out` explicitly recorded per tensor) with no per-channel input scales (`s_in`).
- **Exact multi-node TP invariance:** A column-sharded matrix with input width `K` is native-TP-compatible at rank count `TP` iff `TP` divides `K`, `rot_in` divides `K / TP`, AND `b_a8` divides `K / TP` (plus each half of a fused `gate_up` matrix satisfies row-sharding constraints independently).
- **Engine runtime latitude:** On non-TP-sharded (`rot_in > b_a8`) or `plain8` projections, serving engines may execute `A16` or whole-token `A8` if desired; `meta.a8_block_size = 128` defines the exact reference `A8` contract.

---

## 5. Drafter Pairing & Optional Hot Vocabulary

Standalone speculative drafters (e.g. DFlash2) are written as standard FITQ 2.0 safetensors folders (`fitq_manifest.json` + `model*.safetensors` + `model.safetensors.index.json`) with `meta.drafter`:

- **Generic target pairing (default):** `meta.drafter.target` ALWAYS records `{"model_type": str, "config_sha256": hex64}` copied from the complete (non-partial, non-trimmed) target checkpoint's `meta.model`. A single drafter checkpoint pairs generically with every FITQ 2.0 bit-width of the same base model.
- **Optional pinned target:** Passing `--pin-target-weights` adds `meta.drafter.target.weights_sha256` (64 lowercase hex digits). Because v2 `weights_sha256` is layout-invariant, even pinned drafters stay valid if the target checkpoint is re-sharded.
- **Drafter linear codes:** `plain8` *(default, unrotated `rot_in = 1, rot_out = 1`, FP32 `s_row`, zero sign vectors; `meta.a8_block_size` omitted when unrotated)*, `fq4`, `fq5`, or `fq6` (rotated with `meta.a8_block_size = 128`).
- **Optional `hot_vocab`:** Stored as an `exact` `U32` tensor named `"hot_vocab"` (`role = "drafter"`, unique token IDs, `K > 0`, `K % 128 == 0`) with summary metadata in `meta.drafter.hot_vocab`.

---

## 6. Encoder & Calibration Options (Non-Format-Breaking)

These converter options affect quantization speed/quality only — container layout, stream format, and decoder math are identical for every option:

- **Cyclic multi-start (`--starts 1|2|4`):** Runs `starts` phase-aligned cyclic roll starts (`roll0 % 4 == 0`) per tile and stores the minimum-MSE valid tail-biting ring. FITQ 2.0 defaults to **`--starts 1`**; `--starts 2` and `--starts 4` are available as explicit opt-ins.
- **Mixed-length long-context calibration (`--long-calib-rows N --long-seq-len 8192`):** Feeds unpacked `8,192`-token `long_context` rows (`batch_size=1`, capped at model `max_position_embeddings`, `0` cross-document stitching) into input Hessian (`H_in`) capture alongside the standard `2,048`-token calibration rows.

---

## 7. Standard Sharded `safetensors` Storage

FITQ 2.0 ALWAYS writes standard Hugging Face `safetensors` files + `model.safetensors.index.json` + compact `fitq_manifest.json` (`--shard-gb GIB`, default `4 GiB` auto on `> 8 GiB` models; `--shard-gb 0` emits a single `model.safetensors` shard):

- **Single-shard (`model.safetensors`) & multi-shard (`model-0000k-of-0000n.safetensors`):** Every shard is a standard `.safetensors` file readable by stock `safetensors.safe_open`, `huggingface_hub`, and HF Hub viewers, with `__metadata__ = {"format": "fitq", "version": "<snapshot>", "tile_order": "input_major", "manifest": "fitq_manifest.json"}` (where `<snapshot>` is `"2.0"` or `"2.0-dev"`).
- **256-byte & 16 KiB zero-copy alignment:** Each shard header is space-padded so the binary data buffer starts on a 256-byte boundary; every quantized weight/scale tensor (`streams`, `q`, `s_row`, `scales`) and every tensor `>= 256` bytes starts on a 256-byte boundary (zero-filled `__fitq_pad_<i>` `U8` tensors where needed; tiny `< 256` B odd tensors grouped at shard end); total shard file size is a 16 KiB (`16,384`-byte) multiple via a final zero-filled `__fitq_shard_pad` `U8` tensor when needed.
- **Manifest & index:** `fitq_manifest.json` holds `meta.shards` (`file`, `bytes`, `data_offset`, `sha256`, optional `group`), per-tensor records (`shard`, `parts: {part: st_name}`, `tile_order: "input_major"` on `packed`), `meta.tensor_sha256`, layout-invariant `meta.weights_sha256`, and `meta.signature`. `model.safetensors.index.json` maps every non-padding safetensors tensor name to its shard filename.
- **Storage-group separation *(informative writer recommendation)* vs. manifest layout *(normative)*:** Separating `"native"`, `"core"`, `"experts"`, `"mtp"`, `"vision"`, and `"tables"` into dedicated shard streams lets variants that only change routed-expert bit-widths share byte-identical non-expert shards on Hugging Face / Xet. **Readers are strictly offset/manifest-driven (normative).**
- **Crash-safe write guard:** Writers refuse to overwrite an existing live checkpoint in place (preventing mixed old/new shard files on crash).

---

## 8. Conformance Verification (`check_spec_20.py` & `reader2`)

An independent C99 reference decoder (`-std=c99 -O2 -Wall -Wextra -Werror`) and container v2 verifier live in [`check_spec_20.py`](check_spec_20.py) (cross-checked against FITQ's Python/PyTorch reference), alongside the standalone zero-PyTorch Python + NumPy independent reference reader in [`reader2/`](reader2/README.md) and compact binary conformance vectors in [`vectors_v2/`](vectors_v2/README.md):

```bash
# Verify all 19 deterministic vectors (15 full tiles + 4 short rings), pad-bit & V=16 refusals,
# signed-i8 factored-centre dot equivalence, block-128 A8 ties-to-even + 1e-8 floor,
# normative float-free v2 weights_sha256 vector, routed experts of different widths (section 1.4, decoded and refused),
# and container v2 sharded invariance + overwrite guard
python3 check_spec_20.py

# Planted 1-bit corruption control (MUST fail loudly with non-zero exit code)
python3 check_spec_20.py --plant-fault

# Independent Python + NumPy reader2 verification (v2 weights_sha256 vector + vectors_v2 single, sharded & ragged)
python3 reader2/fitq_read.py --vectors-v2 FORMAT.md
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json
```
