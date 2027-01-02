<h1 align="center">FITQ — Fewest-Instruction Trellis Quantization</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a></sub>
  <br>
  <sub><b>Smaller. Faster. Sharper. Everywhere.</b></sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/FITQ%202.0%20Spec-CC%20BY%204.0-2563EB?style=for-the-badge" alt="FITQ 2.0 Specification (CC BY 4.0)" height="28" /></a>
</p>

<p align="center">
  <img src=".github/fitq-hero.webp" alt="FITQ — Fewest-Instruction Trellis Quantization" width="100%" />
</p>

This repository contains **two distinct but complementary projects**:

1. **The FITQ 2.0 Weight Format ([`FORMAT.md`](FORMAT.md), [`check_spec_20.py`](check_spec_20.py), [`reader2/`](reader2/), [`vectors_v2/`](vectors_v2/)):** An open, engine-agnostic binary/safetensors format specification (`CC BY 4.0`) and reference conformance suite for compressed neural-network weights (`0.50–6.00 bpw` + `8-bit`). Any inference engine or third-party quantizer can read or write FITQ 2.0 checkpoints independently of our tooling.
2. **The `fitq` Quantizer ([`fitq/`](fitq/), [`SKILL.md`](SKILL.md), [`docs/CONVERTING.md`](docs/CONVERTING.md)):** Our open-source (`Apache-2.0`) reference converter, bit allocator, personalizer, `+0 B` healer, verifier, and evaluator for producing FITQ 2.0 checkpoints from Hugging Face dense and Mixture-of-Experts (MoE) models across NVIDIA CUDA, AMD ROCm/HIP, and Apple Silicon Metal.

> ### Special Thanks & Contributors
>
> **Especially big thanks to T.J. Purtell ([@tpurtell](https://github.com/tpurtell))** for his ideas, support, and massive technical contributions throughout the development of **FITQ 2.0** and the quantizer — including Blackwell `sm_120`/`sm_121` search kernels, `13+` frontier model family plugins (`NemoChonk-Flash-422B`, `NemoChonk-Nano-95B` and more), block-scaled FP8/FP4 exact preservation & `fitq repair-exact`, `--drafter-experts` independent MTP quantization, dead-neuron diagnostics, multi-machine sensitivity sharding, chunked low-RAM I/O, offloaded chunked expert stand-ins, unified-memory sizing, Hy4 `no_think` & chat-template fail-closed guards, and multi-threaded sensitivity/`H_out` loading.
>
> **Hardware donors:** Developing and validating FITQ required extensive real GPU time — thank you to [@iotapi322](https://x.com/iotapi322), [@CarlSandburg19](https://x.com/CarlSandburg19), [@blockshieldcom](https://x.com/blockshieldcom), [@ashxhart](https://x.com/ashxhart), and [@MiguelCamba](https://x.com/MiguelCamba) for generously lending hardware throughout development. FITQ genuinely would not exist without them.
>
> **Open-source contributors:** Thank you as well to [@0xSandberg](https://github.com/0xSandberg) (mmap expert loading, sensitivity VRAM release, deterministic `ExpertTap`, disk-aware `H_out` chunking, path-free plan signatures, `FITQ_READ_THREADS`, Windows `reader2`, THP preflight), [@linson007](https://github.com/linson007) (Metal MPS Viterbi & packed decoding, MXFP4/NVFP4/FP8 fast decoders, CPU reader/writer/Hessian/eval optimizations), [@jeff-defuser](https://github.com/jeff-defuser) (unified-memory auto-sizing & page-cache hygiene, deferred expert stand-ins, multi-host sharded eval, DeepSeek-V4.1 sparse-attention backward & healing guard/streaming), [@MiaAI-Lab](https://github.com/MiaAI-Lab) (batched FP64 Cholesky, `KM_V=512` `V4` kernel, batched `H_out` rows, ungated MoE `ExpertTap`), [@jeberly](https://github.com/jeberly) (Apple Silicon Metal MPS backend, CUDA encoder optimizations, remote encoding), [@adrienbrault](https://github.com/adrienbrault) (fused CUDA `decode_tiles_u8` kernel & stream-mode healing speedups), [@danexpo](https://github.com/danexpo) (Volta `sm_70` CUDA support, ROCm 7.2 / Clang 22 fixes & RDNA `dot4` intrinsics), [@usmanliaqat97](https://github.com/usmanliaqat97) (ROCm hardening, `--hout-segment`, `--max-hours`), [@GGZ14](https://github.com/GGZ14) (AMD ROCm/HIP backend, `--role-widths`, `--table`, `--sim-tp`, RAM budgeting), [@rohitkumar00](https://github.com/rohitkumar00) (Apple Silicon `--device mps` FP32 CPU conversion maths, macOS Metal CI & test portability, batched ingest, reader hang & `DenseHinEmitter` fixes), [@delirious6423](https://github.com/delirious6423) (`Nanbeige4.3-3B` looped-dense family plugin & Ling-3/GDN VRAM bug reports), [@shoestringlab](https://github.com/shoestringlab) (exFAT/FUSE hardlink fallback), [@needmorevram](https://github.com/needmorevram) (16 GB GPU fixes & Tencent Hy4-Flash), [@radbrad86](https://github.com/radbrad86) (`transformers` & Qwen4 thinking/context controls), [@BlivionIaG](https://github.com/BlivionIaG) (`qwen4_exp` MTP exact mixer fix), [@loaff123](https://github.com/loaff123) (paired eval checks, cgroup-isolated RAM & stream budget tests), [@caseylamm](https://github.com/caseylamm), [@mattbelli](https://github.com/mattbelli), and [@shanedertrain](https://github.com/shanedertrain) — full details in [`NOTICE`](NOTICE) and [`CHANGELOG.md`](CHANGELOG.md).

---

## The FITQ 2.0 Format

Scalar quantization formats (GGUF K-quants, GPTQ, AWQ) dequantize cheaply but leave significant accuracy on the table below 4 bits per weight. Existing `FP16`-output trellis formats preserve more quality per bit, yet require many weight-decoding instructions or shared-memory lookup tables that can bottleneck token generation on high-bandwidth hardware and restrict inference to FP16 matrix units.

**FITQ 2.0** is designed around four format-level properties:

1. **Low-instruction, lookup-table-free weight decoding (`0.31–2.95` integer ops/wt across `0.50–6.00` bits):**
   Every FITQ 2.0 trellis code decodes `4`, `8`, or `16` weights per step using only 32-bit integer arithmetic — zero lookup tables, zero shared-memory bank conflicts, and no vendor-specific decoding instructions (`0.31–2.95` ops/wt across the full `0.50–6.00 bpw` ladder, compared to `~5` ops/wt in EXL3). Lower weight-decoding overhead allows faster token generation on high-bandwidth devices where compute might otherwise struggle to keep up.
2. **Direct `INT8` output (`2×` native matrix-unit ceiling, virtually lossless with Hadamard rotation):**
   Instead of dequantizing back to `FP16`/`BF16`, FITQ decodes directly to unsigned 8-bit integers ready for native `INT8` matrix units (NVIDIA Tensor Cores, Apple `Metal 4`, AMD `WMMA`/`MFMA`, Intel `XMX`), which deliver **2×** the theoretical throughput of `FP16`/`BF16` for prefill, multi-user concurrency, and speculative verification. Baked-in Hadamard rotations spread outlier channels evenly across vectors so block-128 dynamic `INT8` activations (`A8`) stay virtually lossless compared to `BF16`.
3. **Unified 15-code mixed-precision ladder (`0.50–6.00 bpw` + `8-bit`):**
   `fq0p5` through `fq6` (plus `plain8`, `int8row`, `packedrow`, `exact`, and `signs`), with unconditional FP32 linear row scales (`s_row`) and native multi-node tensor-parallel compatibility by default.
4. **Standard Hugging Face sharded `safetensors` & cryptographic integrity (`version = 2`):**
   Checkpoints use standard `model-0000k-of-0000n.safetensors` + `model.safetensors.index.json` + compact canonical `fitq_manifest.json` (`input_major` `[K/16, N/16]` tile order, `256`-byte tensor alignment, `16 KiB` shard padding for zero-copy `mmap`, per-tensor SHA-256 digests, layout-invariant `weights_sha256`, and generic `(model_type, config_sha256)` speculative drafter pairing).

### Format Conformance & Engine Bring-Up (CPU Only)

Everything an inference engine or independent tool needs to parse, verify, and decode FITQ 2.0 checkpoints is self-contained in [`FORMAT.md`](FORMAT.md):

```bash
# Verify C99 reference decoder, 19 vectors, signed-i8, block-128 A8 & container v2
python3 check_spec_20.py
python3 check_spec_20.py --plant-fault   # MUST exit non-zero on planted 1-bit fault

# Independent Python + NumPy reference reader & 256x512 E2E forward-pass vectors
python3 reader2/fitq_read.py --vectors-v2 FORMAT.md
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json
python3 reader2/fitq_golden.py --e2e-256x512
```

> **First-milestone engine bring-up tip (`--max-expert-codes 1`):** FITQ 2.0 MoE checkpoints can mix up to 3 distinct routed-expert codes per layer (`--max-expert-codes 3`). When bringing up a new inference engine, start with test checkpoints built using **`--max-expert-codes 1`** (uniform code per MoE layer) before implementing mixed-code grouped MoE dispatch.

---

## The `fitq` Quantizer

The `fitq` package is our reference converter for creating, verifying, and evaluating FITQ 2.0 checkpoints. Because the format and quantizer are decoupled, improvements to calibration, allocation, or healing require zero changes to FITQ 2.0 decoders or serving engines.

### What the Quantizer Does
- **Sensitivity-aware mixed-width allocation & fused two-sided `H_out`:** Measures per-layer and per-expert sensitivity via 1-Backward-Pass Fisher while accumulating output gradients (`H_out`) in the same pass — supporting standard quality-first conversion, `--fast-conversion` (lighter `128×2` fused Fisher + `H_out` while preserving two-sided rounding), and manual `--role-widths` pinning.
- **Block error-feedback LDLQ rounding across CUDA, ROCm & Metal:** Zero-spill fused trellis encoders (`V16`/`V8`/`V4`) for NVIDIA CUDA (`sm_80`–`sm_121`, including Blackwell `sm_120`/`sm_121` search kernels), AMD ROCm/HIP (`RDNA3`/`RDNA4` Wave32), and Apple Silicon (`Metal` MPS), paired with overlapped CPU-BLAS FP64 Cholesky prefetching for `1/64`-FP64 consumer/workstation GPUs, Triton lower-triangle SYRK, and multi-GPU sharding (`--gpus auto`).
- **Personalized quantization (`--personalize`, [`SKILL.md`](SKILL.md) + `fitq collect` fallback):** Tailor expert allocation and calibration to the exact projects, sessions, code, and workflows you care about while holding a Reserve Floor to protect general capability. For best results, curate a clean calibration + held-out eval pack interactively with your coding agent via [`SKILL.md`](SKILL.md); `fitq collect` is also built in as a quick automated CLI collector/redactor for Claude, Codex, Antigravity, Pi, OhMyPi, OpenCode, or local files.
- **Optional `+0 B` post-quantization healing (`fitq heal` / `--heal`):** Tunes native FITQ 2.0 FP32 row scales via forward-KL distillation against the original BF16 model without adding a single byte to disk or VRAM (with automatic general-quality guard and bit-exact `--revert` rollback).
- **Cryptographic crash-resume, verification & deterministic evaluation:** Atomic per-stage/per-layer checkpoints keyed by a path-free plan signature (`--low-disk-noresume` available for tight disks), byte-exact `fitq verify`, strictly `batch_size=1` `fitq eval` (default offline 7-domain held-out set, block-128 `A8`, multi-suite `--suite`), and paired statistical `fitq eval-compare`.
- **Official AI Coding-Agent Skill ([`SKILL.md`](SKILL.md)):** Guides technical and non-technical users end-to-end — hardware probing (`fitq probe`), KV-cache-aware sizing (`fitq plan`), collaborative session curation (`fitq collect`), optional `~1–2 min` live hardware ETA probes (`--time-probe`), active resource monitoring, and verification.

### Requirements & Install

- **Python 3.10+** plus one of:
  - **NVIDIA CUDA (Linux):** CUDA toolkit (`nvcc`) + Ampere or newer GPU (`sm_80+`: RTX 30/40/50 series, RTX PRO 6000, CMP 170HX, A100, H100, B200, GB10).
  - **AMD ROCm / HIP (Linux):** ROCm toolkit (`hipcc`) + ROCm PyTorch on a Wave32 GPU (`RDNA3` / `RDNA4`; CDNA Wave64 is refused explicitly).
  - **Apple Silicon (macOS):** Metal (`MPS`) via `pip install -e ".[mps]"`.

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq
pip install -e ".[cuda]"   # NVIDIA CUDA or AMD ROCm/HIP (with ROCm PyTorch)
# or on Apple Silicon:
# pip install -e ".[mps]"
# or CPU-only (probe, plan, collect, verify, reader2 — no PyTorch required):
# pip install -e .
```

*(Encoder kernels JIT-compile automatically on first run into `~/.cache/fitq/torch_ext`. Hybrid linear-attention models use Triton when available and fall back cleanly to PyTorch otherwise.)*

### Quick Start

```bash
# 1. Inspect local GPUs, RAM, /dev/shm & disk (< 2 s, CPU-only)
fitq probe

# 2. Preview a FITQ 2.0 bitrate menu & GPU/host-table sizing (reads headers only;
#    add --time-probe for a ~1-2 min real-hardware stage-by-stage ETA)
fitq plan Qwen/Qwen3-8B
fitq plan Qwen/Qwen3-30B-A3B --size 14G

# 3. Convert end-to-end (bundled offline 7-domain calibration, default-ON fused
#    Fisher + 2-sided H_out, auto 4 GB sharding, all visible GPUs)
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --bpw 3.5

# Faster turnaround (lighter 128x2 fused Fisher + 2-sided H_out)
fitq convert /models/My-MoE ./My-MoE-FITQ-14G --size 14G --fast-conversion -y

# Personalized quantization in two lines (redacts secrets, preserves general floor)
fitq collect -o sessions.jsonl
fitq convert /models/My-MoE ./My-MoE-FITQ-3.2bpw --bpw 3.2 --personalize sessions.jsonl --heal -y

# 4. Verify integrity & optionally measure held-out quality (strictly bs=1, block-128 A8)
fitq verify ./Qwen3-8B-FITQ-3.5bpw
fitq eval Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --gpus auto --out ./eval_report.json
fitq eval-compare ./eval_a.json ./eval_b.json --out ./compare.json

# 5. Optional standalone +0 B healing & speculative drafters
fitq heal /models/My-MoE ./My-MoE-FITQ-2.5bpw --in-place
fitq drafter /models/DFlash2 ./My-MoE-FITQ-2.5bpw ./DFlash2-FITQ
```

Key flags (`fitq convert --help` for everyday options; `--help-all` for advanced flags; `fitq quantize` is a full alias):
- **Sizing:** `--bpw B` (`0.5..8.0`), `--size 14G` (target GPU weight size; host tables shown separately), or `--role-widths core=6,experts=4` (pins every role directly and skips sensitivity).
- **Calibration & Personalization:** Omit `--calib` to use the bundled offline v5 7-domain corpus (`3,211` permissive-license records across `agentic`, `chat`, `code`, `multilingual`, `raw_anchor`, `stem`, `structured`), pass custom `--calib FILE` (`.jsonl`/`.txt`/dir/`domain=path`/`hf:...`), and/or `--personalize sessions.jsonl`.
- **Extras & Portability:** `--vision fq6|fq4|fq5|int8|exact|omit` (`fq6` default), `--drafter fq6|...` (`fq6` default; `exact` on models whose drafter FITQ can't calibrate), `--table exact|int8|fq2..fq6` (required on PLE/Engram host-table models), `--heal` (`+0 B` FP32 row-scale KL healing), `--shard-gb auto` (`4 GB` shards on `> 8 GB` models; `0` for single-file), and universal multi-node TP compatibility enabled by default (`--single-node` opt-in strictly for 1-GPU non-TP deployments).

For full walkthroughs, hardware sizing tables, multi-machine sensitivity sharding, and troubleshooting, see [`docs/CONVERTING.md`](docs/CONVERTING.md).

### Supported Model Architectures

- **Standard Hugging Face dense & MoE models (zero config):** `llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `olmoe`, `deepseek_v2`/`v3`, and standard `transformers` CausalLM checkpoints (pass `--trust-remote-code` for custom Hub modeling code).
- **31 built-in profiles & dedicated plugins (`fitq/format/models/` + `fitq/convert/families/`):**
  - `deepseek_v41`, `deepseek_v4_pro`, `ergo`, `ernie55_flash`, `gemma`, `glm5`, `glm5_next`, `glm_loop`, `hy_v4_flash`, `hy_v4_vl`, `inkling2_loop`, `inkling2_small`, `kimi_k3`, `kolibri1`, `ling3`, `llama`, `mimo_v2`, `minimax_m3`, `mistral_large4`, `mixtral`, `muse_glimmer`, `muse_spark`, `nanbeige43_33b`, `nemochonk`, `olmoe`, `phi3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_8_27b`, `qwen4_exp`, `step5`
- **Adding a new architecture:** 1 JSON profile (custom tensor names) or 2 files (`@register_family` / `@register_router`, zero core edits) — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Current Implementation Status

| Component | Layer | Status | Notes |
|---|---|---|---|
| **FITQ 2.0 Spec, C99 Reference & Python Reader** | **Format** | **Frozen (`v2.0`) & verified** | [`FORMAT.md`](FORMAT.md), [`check_spec_20.py`](check_spec_20.py) (`19/19` vectors + signed-`i8` + block-128 `A8` + Container v2 + `--plant-fault` RED), [`reader2/`](reader2/), and [`vectors_v2/`](vectors_v2/) (incl. `256×512` E2E forward references). |
| **`fitq` Quantizer — NVIDIA CUDA (`sm_80`–`sm_121`)** | **Quantizer** | **Released & tested** | Fused `V16`/`V8`/`V4` CUDA encoders (`compute-sanitizer 0/0/0`), Blackwell `sm_120`/`sm_121` search kernels, overlapped CPU-BLAS FP64 Cholesky prefetching, Triton SYRK, multi-GPU sharding, and [`SKILL.md`](SKILL.md). |
| **`fitq` Quantizer — Apple Silicon (`Metal` MPS)** | **Quantizer** | **Released & tested** | Bit-exact Metal MPS trellis encoder covering all 15 FITQ 2.0 codes (`pip install -e ".[mps]"`). |
| **`fitq` Quantizer — AMD ROCm / HIP (`RDNA3`/`RDNA4`)** | **Quantizer** | **Released & tested** | Wave32 ROCm/HIP trellis encoder covering all 15 FITQ 2.0 codes (CDNA Wave64 refused explicitly). |

---

## Repository Map

| Path | Layer | Description |
|---|---|---|
| [`FORMAT.md`](FORMAT.md) | Format | Normative FITQ 2.0 specification (`version = 2`, sharded `safetensors`, 15-code `fq` ladder, block-128 `A8`) |
| [`check_spec_20.py`](check_spec_20.py) | Format | Independent C99 reference decoder & container v2 checker cross-checked against PyTorch (`--plant-fault` RED control) |
| [`reader2/`](reader2/) & [`vectors_v2/`](vectors_v2/) | Format | Zero-PyTorch Python + NumPy independent reference reader and binary conformance checkpoints (single, sharded & `256×512` E2E) |
| [`fitq/`](fitq/) | Quantizer | Apache-2.0 converter, CUDA/ROCm/Metal encoders, Fisher + `H_out` allocator, session collector, `+0 B` healer, verifier, evaluator & 32 model profiles |
| [`SKILL.md`](SKILL.md) | Quantizer | Official AI coding-agent skill for end-to-end guided quantization & active monitoring |
| [`docs/CONVERTING.md`](docs/CONVERTING.md) | Quantizer | Complete user guide: walkthroughs, personalization, custom calibration, `fitq eval`, flags & troubleshooting |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Both | Plugin guide (`@register_family` / `@register_router`), PR evidence tracks & Already Tested & Disproved guide |
| [`CHANGELOG.md`](CHANGELOG.md) | Both | Release history from `v1.0.0` through `v2.0.8` |
| [`LICENSE`](LICENSE) / [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) | Both | Apache-2.0 (code/scripts/skill) & CC BY 4.0 (spec & test vectors), `Copyright 2026 Morrowmake` |

---

## Licences & Attribution

- **FITQ 2.0 Format Specification (`FORMAT.md`) and test vectors (`vectors_v2/`):** [CC BY 4.0](LICENSE-CC-BY-4.0), `Copyright 2026 Morrowmake`.
- **Reference Quantizer (`fitq/`), C99 reference (`check_spec_20.py`), `SKILL.md`, and `reader2/`:** [Apache-2.0](LICENSE), `Copyright 2026 Morrowmake`.
- **Bundled default corpora (`fitq/text/*.jsonl.gz`):** Permissive third-party open datasets (`Apache-2.0`, `MIT`, `BSD`, `ISC`, `CC0`, `Public Domain`, `CC-BY-4.0`/`3.0`) + original Morrowmake records — full provenance in [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md).

If you redistribute, adapt, or port FITQ codebooks, quantization methods, or encoder/decoder implementations, please retain attribution in [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff):

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`
