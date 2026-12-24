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

**FITQ 2.0** is an open, engine-agnostic weight-compression format and converter for large dense and Mixture-of-Experts (MoE) language models. It packs weights into standard Hugging Face sharded `safetensors` + `fitq_manifest.json` using 15 lookup-table-free trellis codes (`0.50–6.00 bpw` + `8-bit`) that unpack directly to `INT8` in `< 1` integer op per weight — delivering state-of-the-art accuracy per byte while targeting `2×` matrix-unit throughput across NVIDIA, AMD, Intel, and Apple Silicon.

This repository contains the normative **FITQ 2.0** specification ([`FORMAT.md`](FORMAT.md)), C99 reference decoder & conformance checker ([`check_spec_20.py`](check_spec_20.py)), independent Python + NumPy reader ([`reader2/`](reader2/)), binary test vectors ([`vectors_v2/`](vectors_v2/)), official AI coding-agent skill ([`SKILL.md`](SKILL.md)), and the Apache-2.0 **`fitq` converter** (NVIDIA CUDA, AMD ROCm/HIP Wave32, and Apple Silicon Metal).

> **Early-format note:** The **converter** is hardware-tested across NVIDIA Ampere/Ada/Hopper/Blackwell (`sm_80`–`sm_121`), AMD ROCm/HIP (`RDNA3`/`RDNA4` Wave32), and Apple Silicon (`Metal` MPS). First-generation **inference kernels** have been hardware-tested on NVIDIA Ampere (`sm_80`/`sm_86`) so far; newer NVIDIA architectures and Apple Silicon serving kernels are early/experimental, and AMD, Intel, Vulkan, and fast CPU serving backends do not exist yet. See [Current Implementation Status](#current-implementation-status).

---

## What's New in FITQ 2.0

- **Standard sharded `safetensors` container (`version = 2`):** Replaces the legacy `.fitq` binary container with Hugging Face `model-0000k-of-0000n.safetensors` + `model.safetensors.index.json` + compact `fitq_manifest.json` (`256`-byte tensor alignment, `16 KiB` shard padding for zero-copy `mmap`, layout-invariant `weights_sha256`, and native multi-node tensor-parallel safety out of the box).
- **Unified 15-code trellis ladder (`0.50–6.00 bpw` + `8-bit`):** `fq0p5` through `fq6` (plus `plain8`, `int8row`, `packedrow`, `exact`), all decoding unsigned `INT8` with pure 32-bit integer math, unconditional FP32 linear row scales, and block-128 dynamic `INT8` activations (`A8`).
- **Default-ON fused sensitivity + two-sided `H_out`:** Measures per-layer and per-expert sensitivity via 1-Backward-Pass Fisher while accumulating output gradients (`H_out`) in the same pass — cutting conversion time dramatically while keeping full two-sided rounding across standard, `--fast-conversion`, and `--personalize` runs.
- **Personalized quantization (`fitq collect` + `--personalize`) & `+0 B` healing (`fitq heal`):** Tailor expert bit allocation and calibration to your own coding/agent sessions (with automatic secret redaction and a general-quality Reserve Floor), and optionally polish FP32 row scales against the BF16 original for zero extra bytes (`+0 B`, reversible via `--revert`).
- **30 built-in model profiles + generic Hugging Face support:** First-class support for `DeepSeek-V4.1-Flash` / `V4-Pro`, `Qwen4` / `Qwen3.8` / `Qwen3.5`, `Tencent Hy4-Flash` / `Hy4-VL`, `Inkling-2`, `GLM-5` / `GLM-5.4`, `Ergo`, `ERNIE-5.5`, `Kimi-K3`, `Ling-3`, `MiMo-v2`, `MiniMax-M3`, `Mistral-Large-4`, `Muse`, `Nanbeige4.3`, `Step-5`, and standard `transformers` dense/MoE models.

---

## Why FITQ?

Scalar quantization formats (GGUF K-quants, GPTQ, AWQ) unpack quickly but lose substantial accuracy below 4 bits. Existing `FP16`-output trellis formats preserve more quality per bit, yet pay a heavy runtime tax: high unpack instruction counts or shared-memory lookup tables that stall ALUs and throttle high-bandwidth GPUs and Apple Silicon.

FITQ combines four format-level advantages:

1. **Branchless, lookup-table-free unpacking (`< 1` op/weight at 3-bit, `~0.5–2` ops across `0.5–6` bits):** Every FITQ 2.0 code decodes `4`, `8`, or `16` weights per step using only 32-bit integer arithmetic — zero lookup tables, zero shared-memory bank conflicts, and no vendor-specific unpack instructions (vs. `5.26` ops/weight in EXL3).
2. **Direct `INT8` output (`2×` matrix-unit compute ceiling, virtually lossless vs. `BF16`):** Instead of dequantizing back to `FP16`/`BF16`, FITQ unpacks straight into `INT8` for native 8-bit matrix units (NVIDIA Tensor Cores, Apple `Metal 4`, AMD `WMMA`/`MFMA`, Intel `XMX`), which offer **2×** the throughput of `FP16`/`BF16`. Hadamard rotations spread outlier channels evenly across every vector so block-128 dynamic `INT8` activations (`A8`) stay virtually lossless compared to `BF16`.
3. **Fine-grained mixed precision (`0.50–6.00 bpw` + `8-bit`):** Every linear layer and individual MoE expert gets the bit-width its sensitivity warrants — shrinking active weight reads for faster single-user decode and freeing VRAM for long context windows.
4. **Standard sharded `safetensors`, cryptographic verification & generic drafters:** Every checkpoint verifies byte-exact against `fitq_manifest.json` (`weights_sha256`, per-tensor SHA-256, `config.json`, tokenizer, `LICENSE`), and companion speculative drafters pair generically across every bitrate of the same base model.

<p align="center">
  <img src=".github/fitq-why-fast.webp" alt="Why FITQ Is Fast — 5.4x fewer decode ops, direct INT8" width="100%" />
</p>

---

## Verified FITQ 2.0 Results

All measurements below are held-out forward KL divergence against exact `BF16` references under block-128 dynamic `INT8` activations (`A8`, strictly `batch_size=1`), with `fitq verify` passing byte-exact (`0` errors):

| Model & Architecture | Target | Footprint | Held-Out Quality |
|---|---|---|---|
| **`Qwen4-35B-A3B`** *(MoE + hybrid GDN)* | **`1.75 bpw`** (`<= 8 GB` tier) | `8.4 GB` text GPU weights | **#1 `<= 8 GB` on QuantMark** (`76.03%` verified fidelity; `+0 B` healed) |
| **`Qwen4-35B-A3B`** *(MoE + hybrid GDN)* | **`2.75 bpw`** (`<= 12 GB` tier) | `12.7 GB` text GPU weights | **#1 `<= 12 GB` on QuantMark** (`90.19%` verified fidelity); `default_eval` **`0.0593` KL**, **`92.93%` Top-1**, `0` flips at `8K–16K` |
| **`Qwen4-35B-A3B` (`--personalize`)** | **`3.20 bpw`** (real coding sessions) | Equal size (`+0 B`) | **`-13.2%` lower KL** (`-18.7%` fewer HC flips) on held-out personal sessions while holding general quality within Reserve Floor |
| **`DeepSeek-V4.1-Flash-1214`** *(550.4B MoE + Engram)* | **`190 GB` + `--table fq6`** | `181.0 GB` GPU weights (`358.9 GB` total) | **`0.0115` Domain Geom Mean KL**, **`96.26%` Top-1**, **`0.0238%` HC flips** (`0` flips across 6/8 domains; `+0.25%` dPPL) |
| **`Nanbeige4.3-33B`** *(52-layer Dense)* | **`3.50 bpw`** (`--fast-conversion`) | `15.6 GB` total (`5` shards) | **`0.0362` Domain Geom Mean KL**, **`0.0138` doc median**, `+0.37%` dPPL (`0` HC flips on code, STEM, agentic, JSON) |

---

## Format Performance Ceiling (vs. EXL3 & FP16 Trellis Formats)

FITQ's primary performance comparator is **EXL3 and other `FP16`-output trellis formats**. Independent of first-generation kernels, FITQ's `~5.4×` lower unpack instruction count and direct `INT8` output raise the format-level ceiling across prefill, multi-user concurrency, speculative verify, and single-user decode (calculated from published chip specs and `sm_80` SASS counts):

<p align="center">
  <img src=".github/fitq-ceiling.webp" alt="FITQ Format Performance Ceiling vs EXL3 and FP16 trellis formats across NVIDIA, AMD, Intel, and Apple Silicon" width="100%" />
</p>

| Hardware Class | Format Ceiling Advantage vs. `EXL3` / `FP16` Trellis | Underlying Silicon Math |
|---|---|---|
| **Desktop GPUs (NVIDIA, AMD, Intel)** | **`2.0×`** prefill, multi-user & speculative matrix-compute ceiling | Direct `INT8` matrix units vs `FP16` trellis dequant: `RTX 4090` (`660` vs `330`), `RTX 3090` (`284` vs `142`), AMD `Radeon AI PRO R9700` (`383` vs `191`), Intel `Arc Pro B70` (`367` vs `183.5` INT8 TOPS vs FP16 TFLOPS) |
| **High-Bandwidth HBM GPUs (`CMP 170HX` / `A100`)** | **`1.63×–2.18×`** 3-bit single-stream decode ceiling + **`2.0×`** matrix peak | `sm_80` SASS roofline (`1.55` vs `5.83` ops/wt): FITQ saturates **`100%`** of HBM while `EXL3` stalls on ALU at **`46%`** (`CMP 170HX`, `180 W`) and **`62%`** (`A100 80 GB`) |
| **Apple Silicon (`M5 Max` / `M5 Ultra`, `Metal 4`)** | **`~2.0×`** matrix peak + full **`1,228 GB/s`** 3-bit single-user decode headroom | `< 1` unpack op/wt stays inside the `~4.85` lane-ops/wt ALU budget at `1,228 GB/s`, where `~5+` ops/wt `FP16` trellis formats hit an ALU wall |

*(These are theoretical format ceilings, not measured serving throughput on every chip — see [Current Implementation Status](#current-implementation-status).)*

---

## Quick Start (`fitq` Converter)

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

### Use with an AI Coding Agent (`SKILL.md`)
Point your coding agent at [`SKILL.md`](SKILL.md) (or copy it into your agent's skills folder). It guides technical and non-technical users end-to-end: automatic `< 2 s` hardware detection (`fitq probe --json`), zero-load sizing & KV-cache math (`fitq plan`), collaborative personal session curation (`fitq collect`), optional `~1–2 min` real-hardware ETA probes (`--time-probe`), active GPU/RAM/disk monitoring during conversion, and final verification.

### Everyday Workflow

```bash
# 1. Inspect local GPUs, RAM, /dev/shm & disk (< 2 s, CPU-only)
fitq probe

# 2. Preview a full FITQ 2.0 bitrate menu & GPU/host-table sizing (reads headers only;
#    add --time-probe for a ~1-2 min real-hardware stage-by-stage ETA)
fitq plan Qwen/Qwen3-8B
fitq plan Qwen/Qwen3-30B-A3B --size 14G

# 3. Convert end-to-end (uses bundled offline 7-domain calibration by default,
#    default-ON fused 1-Bwd Fisher + 2-sided H_out, auto 4 GB sharding, all visible GPUs)
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --bpw 3.5

# Faster turnaround (keeps full 2-sided H_out fused into a lighter 128x2 Fisher pass)
fitq convert /models/My-MoE ./My-MoE-FITQ-14G --size 14G --fast-conversion -y

# Personalized quantization in two lines (redacts secrets, preserves general quality floor)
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

Key flags (`fitq convert --help` for everyday options; `--help-all` for power-user flags; `fitq quantize` is a full alias):
- **Sizing:** `--bpw B` (`0.5..8.0`), `--size 14G` (target GPU weight size; host tables shown separately), or `--role-widths core=6,experts=4` (pins every role directly and skips sensitivity).
- **Calibration & Personalization:** Omit `--calib` to use the bundled offline v5 7-domain corpus (`3,211` permissive-license docs across `agentic`, `chat`, `code`, `multilingual`, `raw_anchor`, `stem`, `structured`), pass `--calib FILE` (`.jsonl`/`.txt`/dir/`domain=path`/`hf:...`), and/or `--personalize sessions.jsonl`.
- **Extras & Portability:** `--vision fq6|fq4|fq5|int8|exact|omit` (`fq6` default), `--drafter fq6|...` (`fq6` default), `--table exact|int8|fq2..fq6` (required on PLE/Engram host-table models), `--heal` (`+0 B` FP32 row-scale KL healing, recommended for `< 3 bpw` or personalized checkpoints), `--shard-gb auto` (`4 GB` shards on `> 8 GB` models; `0` for single-file), and universal multi-node TP safety enabled by default (`--single-node` opt-in strictly for 1-GPU non-TP deployments).
- **Crash-safe resume & low-disk:** Atomic per-stage/per-layer checkpoints in `<out>.work` keyed by a path-free SHA-256 plan signature — re-running the exact command resumes cleanly and auto-deletes `<out>.work` after `fitq verify` passes. Pass `--low-disk-noresume` on tight disks to stream-delete layer checkpoints during final assembly.

For full walkthroughs, hardware sizing tables, multi-machine sensitivity sharding, and troubleshooting, see [`docs/CONVERTING.md`](docs/CONVERTING.md).

---

## Conversion Speed Highlights

FITQ 2.0 ships `0`-spill fused CUDA/HIP/Metal trellis encoders (`compute-sanitizer 0/0/0`), Blackwell `sm_120`/`sm_121` search kernels, overlapped CPU-BLAS FP64 Cholesky prefetching for `1/64`-FP64 consumer GPUs, Triton lower-triangle SYRK, fused CUDA two-sided LDLQ wavefront rounding, and default-ON fused sensitivity + `H_out`:

| Hardware | Measured Speed Highlight |
|---|---|
| **`8× / 4× sm_80` (`64 GB` HBM2e, `180 W`, `1/2` FP64)** | Full 40-layer **`Qwen4-35B-A3B` `2.75 bpw`** (fused 1-Bwd Fisher + 2-sided `H_out`): **`44.4 min`** standard / **`39.0 min`** `--fast-conversion` on `8×` GPUs (`56.1 min` convert + `20 s` verify + `4.4 min` eval on `4×` GPUs). Full **`550.4B` `DeepSeek-V4.1-Flash-1214`** (`190 GB` + `--table fq6`): **`20.7 h`** on `4×` GPUs. |
| **`1× NVIDIA RTX PRO 6000` (`96 GB`, `sm_120`, `1/64` FP64)** | Fused encoders hit **`114K` tiles/s** (`3.20 bpw` MoE mix, `1.99×` speedup) and **`98.5K` tiles/s** (`2.00 bpw`); `256`-expert MoE LDLQ **`33.5–36.6 ms/expert`** (`1.93–2.04×`); `100%` of `17,408×17,408` FP64 Cholesky hidden behind GPU LDLQ. |
| **`1× NVIDIA GeForce RTX 3090` (`24 GB`, `sm_86`, `1/64` FP64)** | All 15 fused encoders run at **`14.9K–62.2K` tiles/s** (`99 KiB` SMEM tuned, `0` spills, `0` sanitizer errors); Triton SYRK **`3.77–4.82×`** faster than cuBLAS; CPU-BLAS FP64 Cholesky prefetcher hides **`97.2%`** of `17,408×17,408` Cholesky (`1.40×` faster wide dense triad within `13.5 GB` peak VRAM). |

---

## Supported Models

- **Standard Hugging Face dense & MoE models (zero config):** `llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `olmoe`, `deepseek_v2`/`v3`, and any standard `transformers` CausalLM (pass `--trust-remote-code` for custom Hub code).
- **30 built-in profiles & dedicated plugins (`fitq/format/models/` + `fitq/convert/families/`):**
  - **DeepSeek:** `deepseek_v41` (FP8 `[32,32]` + FP4 experts, shared KV/indexer, Engram host tables, 4-stream IHC), `deepseek_v4_pro`
  - **Qwen:** `qwen3_5`, `qwen3_5_moe`, `qwen3_8_27b`, `qwen4_exp` (hybrid DeltaNet/GDN + MoE + PLE + MTP)
  - **Tencent Hy4:** `hy_v4_flash`, `hy_v4_vl` (gated MLA, DSA, Engram tables, 4-stream IHC)
  - **GLM & Inkling (Looped & MoE):** `glm5`, `glm5_next`, `glm_loop` (GLM-5.4), `inkling2_loop`, `inkling2_small`
  - **More frontier families:** `ergo` (BF16/MXFP8/MXFP4), `ernie55_flash`, `kimi_k3`, `kolibri1`, `ling3`, `mimo_v2`, `minimax_m3`, `mistral_large4`, `muse_glimmer`, `muse_spark`, `nanbeige43_33b`, `step5`
- **Adding a brand-new architecture:** Takes 1 JSON profile (for renamed tensors) or 2 files (`@register_family` / `@register_router`, zero core edits) — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Current Implementation Status

| Component | Status | Notes |
|---|---|---|
| **FITQ 2.0 Converter (`fitq`)** | **Released (`v2.0.0`) & tested** | 9-command CLI (`probe`, `plan`, `collect`, `convert`, `heal`, `verify`, `eval`, `eval-compare`, `drafter`) + [`SKILL.md`](SKILL.md); CUDA (`sm_80`–`sm_121`), ROCm Wave32 (`RDNA3`/`RDNA4`), Apple Silicon (`MPS`); `1,852/1,852` GPU+CPU tests PASS, `compute-sanitizer 0/0/0`. |
| **Spec, C99 Reference & Python Reader** | **Frozen & verified** | [`FORMAT.md`](FORMAT.md), [`check_spec_20.py`](check_spec_20.py) (`19/19` vectors + signed-`i8` + block-128 `A8` + Container v2 + `--plant-fault` RED), [`reader2/`](reader2/), and [`vectors_v2/`](vectors_v2/) (incl. `256×512` end-to-end forward references). |
| **Inference — NVIDIA Ampere (`sm_80`/`sm_86`)** | **Hardware-tested** | First-generation decode kernels verified by contract tests, sanitizers, and live serving benchmarks on Ampere; format is engine-agnostic for vLLM, SGLang, llama.cpp, MLX, and custom engines. |
| **Inference — Ada / Hopper / Blackwell (`sm_89`–`sm_121`)** | **Converter tested · Serving early** | Converter is hardware-tested and tuned on Blackwell (`sm_120`/`sm_121`); serving kernels are not yet tuned for Ada/Hopper/Blackwell. |
| **Inference — Apple Silicon (`Metal`)** | **Converter released · Serving experimental** | Bit-exact Metal MPS converter covers all 15 codes; serving Metal shaders are experimental. |
| **Inference — AMD, Intel, Vulkan, Fast CPU** | **ROCm converter shipped · Serving unbuilt** | ROCm Wave32 converter shipped; inference engines and third-party ports are very welcome. |

---

## Format Spec, Conformance & Engine Bring-Up

Everything an inference engine needs to load, verify, and decode FITQ 2.0 checkpoints is self-contained in [`FORMAT.md`](FORMAT.md):

```bash
# Verify C99 reference decoder, 19 vectors, signed-i8, block-128 A8 & container v2 (CPU-only)
python3 check_spec_20.py
python3 check_spec_20.py --plant-fault   # MUST exit non-zero on planted 1-bit fault

# Independent Python + NumPy reference reader
python3 reader2/fitq_read.py --vectors-v2 FORMAT.md
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json
python3 reader2/fitq_golden.py --e2e-256x512
```

> **First-milestone engine bring-up tip (`--max-expert-codes 1`):** By default, FITQ 2.0 MoE checkpoints can mix up to 3 distinct routed-expert codes per layer (`--max-expert-codes 3`). When bringing up a new inference engine, start with **`--max-expert-codes 1`** (uniform code per MoE layer while keeping cross-layer sensitivity allocation) before implementing mixed-code grouped MoE dispatch.

---

## Repository Map

| Path | Description |
|---|---|
| [`fitq/`](fitq/) | Apache-2.0 FITQ 2.0 converter, CUDA/ROCm/Metal encoders, Fisher + `H_out` allocator, session collector, `+0 B` healer, verifier, evaluator & 30 model profiles |
| [`SKILL.md`](SKILL.md) | Official AI coding-agent skill for end-to-end guided quantization & active monitoring |
| [`FORMAT.md`](FORMAT.md) | Normative FITQ 2.0 specification (`version = 2`, sharded `safetensors`, 15-code `fq` ladder, block-128 `A8`) |
| [`docs/CONVERTING.md`](docs/CONVERTING.md) | Complete user guide: walkthroughs, personalization, custom calibration, `fitq eval`, flags & troubleshooting |
| [`check_spec_20.py`](check_spec_20.py) | Standalone C99 reference decoder & container v2 conformance checker (`--plant-fault` RED control) |
| [`reader2/`](reader2/) & [`vectors_v2/`](vectors_v2/) | Independent Python + NumPy reference reader and binary conformance checkpoints (single, sharded & `256×512` E2E) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Plugin guide (`@register_family` / `@register_router`), PR evidence tracks & Already Tested & Disproved guide |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history from `v1.0.0` through `v2.0.0` |
| [`LICENSE`](LICENSE) / [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) | Apache-2.0 (code/scripts/skill) & CC BY 4.0 (spec & test vectors), `Copyright 2026 Morrowmake` |

---

## Licences & Attribution

- **Specification (`FORMAT.md`) and test vectors (`vectors_v2/`):** [CC BY 4.0](LICENSE-CC-BY-4.0), `Copyright 2026 Morrowmake`.
- **Converter (`fitq/`), C99 reference (`check_spec_20.py`), `SKILL.md`, and `reader2/`:** [Apache-2.0](LICENSE), `Copyright 2026 Morrowmake`.
- **Bundled default corpora (`fitq/text/*.jsonl.gz`):** Permissive third-party open datasets (`Apache-2.0`, `MIT`, `BSD`, `ISC`, `CC0`, `Public Domain`, `CC-BY-4.0`/`3.0`) + original Morrowmake records — full provenance in [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md).

If you redistribute, adapt, or port FITQ codebooks, quantization methods, or encoder/decoder implementations, please retain attribution in [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff):

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`

---

## Special Thanks

Developing and validating **FITQ** required extensive GPU time across real hardware. A sincere thank you to [@iotapi322](https://x.com/iotapi322), [@CarlSandburg19](https://x.com/CarlSandburg19), [@blockshieldcom](https://x.com/blockshieldcom), [@ashxhart](https://x.com/ashxhart), and [@MiguelCamba](https://x.com/MiguelCamba) for generously lending hardware throughout development — FITQ genuinely would not exist without them.

Thank you as well to our open-source contributors — including [@tpurtell](https://github.com/tpurtell) (`sm_120`/`sm_121` Blackwell search kernels, 11+ model family plugins, multi-machine sensitivity sharding, Hy4 `no_think` template fix, unified-memory sizing, and `FITQ_READ_THREADS` sensitivity/`H_out` readers), [@0xSandberg](https://github.com/0xSandberg) (mmap expert loading, sensitivity VRAM release, deterministic online `ExpertTap`, disk-aware `H_out` chunking, path-free plan signatures, `FITQ_READ_THREADS`, Windows `reader2`, and THP preflight), [@MiaAI-Lab](https://github.com/MiaAI-Lab) (batched FP64 Cholesky inverse, `KM_V=512` `V4` kernel, batched `H_out` rows, and ungated MoE `ExpertTap`), [@jeberly](https://github.com/jeberly) (Apple Silicon Metal MPS backend, CUDA encoder optimizations, and remote encoding), [@usmanliaqat97](https://github.com/usmanliaqat97) (ROCm backend hardening, `--hout-segment`, and `--max-hours`), [@GGZ14](https://github.com/GGZ14) (AMD ROCm/HIP backend, `--role-widths`, `--table`, `--sim-tp`, PLE/stream RAM budgeting), [@needmorevram](https://github.com/needmorevram) (16 GB GPU fixes & Tencent Hy4-Flash), [@radbrad86](https://github.com/radbrad86) (`transformers` & Qwen4 thinking/context controls), [@caseylamm](https://github.com/caseylamm), [@mattbelli](https://github.com/mattbelli), and [@shanedertrain](https://github.com/shanedertrain) (full details in [`NOTICE`](NOTICE) and [`CHANGELOG.md`](CHANGELOG.md)).
