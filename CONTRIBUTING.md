# Contributing to FITQ 2.0

Thank you for contributing to **FITQ**! This repository contains the open **FITQ 2.0** format specification ([`FORMAT.md`](FORMAT.md)), normative C99 reference decoder & conformance checker ([`check_spec_20.py`](check_spec_20.py)), independent Python + NumPy reference reader ([`reader2/`](reader2/)), binary conformance checkpoints ([`vectors_v2/`](vectors_v2/)), the open-source `fitq` quantizer (`fitq/`), and the official coding-agent skill ([`SKILL.md`](SKILL.md)).

**License terms:** By submitting a pull request, you agree that code contributions are licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)), and contributions to `FORMAT.md` or conformance vectors (`vectors_v2/`) are licensed under **CC-BY-4.0** ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)).

---

## PR Scope, Size & Reviewability

Small, focused pull requests get reviewed and merged much faster than large multi-purpose ones. Please follow these scope rules before opening a PR:

- **One logical change per PR:** Do not mix unrelated tracks in a single PR (e.g., keep speedups, algorithm/quality changes, refactors, docs cleanup, and new model plugins in separate PRs).
- **Keep diffs tight:** Aim for **`<= ~400` non-test lines changed** (excluding unit tests, JSON model profiles, and conformance vectors). If a change genuinely needs to be larger, **open an issue first** to align on the design and split it into small, reviewable commits or stacked PRs.
- **No drive-by refactors or formatting churn:** Do not reformat, rename, or reorganize untouched files outside the scope of your fix.
- **Open an issue first for format or architectural changes:** Any change touching [`FORMAT.md`](FORMAT.md), container v2 binary layout, codebook/decoder math, or core pipeline contracts requires an issue and maintainer sign-off before coding.
- **Target `main` cleanly:** Rebase onto the latest `main` with no merge conflicts. PRs are typically squash-merged.
- **AI-assisted & agent-submitted PRs:** Coding-agent contributions are welcome (including fixes surfaced while using [`SKILL.md`](SKILL.md)), provided the change stays strictly minimal and scoped, every reported test/benchmark command was **actually executed** (never fabricated or extrapolated), and `pytest tests/test_public_hygiene.py` passes with zero leaks (no local home/machine paths, private hostnames, or AI co-author trailers).

---

## Repository Architecture

| Directory / File | Responsibility |
|---|---|
| [`FORMAT.md`](FORMAT.md) | Normative **FITQ 2.0** specification (sharded `safetensors` + `fitq_manifest.json`, container v2, 15 `fq0p5`–`fq6` trellis codes, FP32 linear scales, block-128 `A8`, drafter pairing) |
| [`check_spec_20.py`](check_spec_20.py) | Compiles & verifies the normative C99 FITQ 2.0 reference decoder (`19` vectors + signed-`i8` + block-128 `A8` + sharded `weights_sha256`; `--plant-fault` must exit non-zero) |
| [`reader2/`](reader2/) | Independent Python 3 + NumPy FITQ 2.0 reader (`fitq_read.py`, `fitq_codec.py`, `fitq_golden.py`) written strictly from `FORMAT.md` |
| [`vectors_v2/`](vectors_v2/) | FITQ 2.0 conformance checkpoints (`single/`, `sharded/`) and `EXPECTED.json` |
| [`fitq/format/`](fitq/format/) | Container v2 I/O (`safetensors_v2.py`, `header.py`, `writer.py`, `reader.py`, facade `container.py`), Hadamard rotations, 15 FITQ 2.0 trellis code specs (`fq0p5`–`fq6`), source-format decoders (`blockfp.py`, `blockfp_gpu.py`), and model profiles (`models/*.json`) |
| [`fitq/convert/families/`](fitq/convert/families/) | **Model-family plugins** (`@register_family`, `@register_router`) — auto-discovered with zero core edits |
| [`fitq/convert/enc/`](fitq/convert/enc/) | Multi-arch FITQ 2.0 CUDA/HIP trellis Viterbi search kernels (`fitq2_v16_fused.cu`, `fitq2_v8_fused.cu`, `fitq2_v4_fused.cu`, `fitq2_viterbi.cu`, dispatch `pmvit.py`; `fitq2_*_sm12x.cuh`: search kernels of the `sm_120` / `sm_121` builds) and Apple Silicon Metal MPS backend (`metal/fitq2_viterbi.metal`, `metal/fitq2_viterbi_mps.mm`) |
| [`fitq/convert/`](fitq/convert/) | Streaming layer-by-layer driver (`driver.py`), CLI/recipe parsing (`cli_args.py`), container assembly (`assembly.py`), worker/stream runtime (`runtime/`), backward output-sensitivity statistics (`hout.py`, `H_out`), block error-feedback LDLQ rounding (`rounding.py`, `twosided.py`, `layer.py`), and checkpoint loader (`ckpt.py`) |
| [`fitq/budget/`](fitq/budget/) | Unified FITQ 2.0 mixed-width allocator (`automap.py`, `global_alloc.py`, `solver.py`, `modes.py`, `rules.py`, `memory.py`, `fisher_sens.py`, `looped_hybrid_sens.py`, `sens_fast.py`) |
| [`fitq/text/`](fitq/text/) | Bundled 7-domain calibration & eval packs (`default_calib.jsonl.gz`, `default_eval.jsonl.gz`), chat-template ingestion, prompt/assistant masking (`kl_mask.py`), personalization blending (`personal_blend.py`), and local session collector (`fitq collect`) |
| [`fitq/heal/`](fitq/heal/) | Zero-byte (`+0 B`) FITQ 2.0 FP32 `s_row` post-quantization healing (`engine.py`, `teacher.py`, `multi_gpu.py`, `patcher.py`, `cli.py`) |
| [`fitq/eval.py`](fitq/eval.py) | Streaming held-out evaluation (forward/reverse KL, equal-domain macro KL, top-1/top-5 agreement, high-confidence token flips, perplexity) + paired `fitq eval-compare` (`eval_compare.py`) |
| [`fitq/verify.py`](fitq/verify.py) | Independent FITQ 2.0 manifest, shard alignment, SHA-256, scale finiteness, and multi-GPU tensor-parallel alignment verifier |
| [`SKILL.md`](SKILL.md) | Official AI coding-agent skill for guided planning, personalization, conversion monitoring, and safe upstream reporting |

---

## Adding Support for a New Model Architecture (1–2 Files)

Standard Hugging Face dense and MoE architectures (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma2`, `gemma3`, `deepseek_v3`, etc.) are auto-detected without any code changes.

When a newly released model introduces custom tensor names, a new MoE routing formula, non-standard norms/residuals, or cross-layer state, you can add first-class support in **1 or 2 files without editing `driver.py`, `hout.py`, `automap.py`, `fisher_sens.py`, or `eval.py`**:

### Case A — Standard `transformers` layers with custom names (1 file)
1. Copy the closest profile in `fitq/format/models/*.json` to `fitq/format/models/<family>.json`.
2. Update `match.model_type`, `prefix`, `roles`, `linear_roles`, `tp_sharding`, `budget.groups`, `architecture`, `chat_template`, and `memory`.
   - Declarative `ModelCapabilities` fields in `architecture` and `tp_sharding` (such as `experts.{gated,post_norm,dispatch}`, `fp32_params`, `checkpoint_transposes`, `embed_norm`, `carry_stream`, `host_table`, `tp_sharding.{col_sharded,row_sharded,replicated,strip_suffix}`, and `chat_template.{think_start,think_end}`) let every core stage adapt without hardcoding family names.
3. Test with `fitq plan <MODEL>` to confirm every checkpoint tensor classifies cleanly (`0` unknown tensors).

### Case B — Novel layer math, router, or cross-layer state (2 files)
1. Add `fitq/format/models/<family>.json` with `"code_path": "<family>"` and declarative `ModelCapabilities` / `tp_sharding`.
2. Add `fitq/convert/families/<family>.py` subclassing `FamilyAdapter` (or `DecoderArch`) using `@register_family`, `@register_router`, and shared helpers from `fitq/convert/families/_common.py` (`fill_module`, `dispatch_grouped_experts`, `apply_expert_gate`, `read_layer_tensors`, `stack_per_expert_tensors`, `apply_checkpoint_transforms`, `HostTableCache`, `ThreadLocalSlot`, `CarryStreamLayout`, `RMSNormFP32`, `topk_lowest`):

```python
from fitq.convert.families import DecoderArch, register_family, register_router, topk_lowest

@register_router("my_router")
def _route_my_model(self, hidden_states):
    ...  # pinned tie-break using topk_lowest(...)

@register_family("my_family")
class MyFamilyArch(DecoderArch):
    CODE_PATH = "my_family"
    ...
```

FITQ discovers `@register_family(...)` modules in `fitq/convert/families/*.py` automatically via zero-torch AST scanning in `fitq/convert/families/registry.py` (for CPU-only `fitq plan`) and lazy import at conversion/eval time. External packages can also expose adapters via the `fitq.families` Python entry-point group.

**Reference examples in this repo:**
- Hybrid DeltaNet + MoE: [`fitq/convert/families/qwen35.py`](fitq/convert/families/qwen35.py) and [`fitq/convert/families/qwen4x.py`](fitq/convert/families/qwen4x.py)
- Standalone layer math + ungated ReLU² MoE + MXFP4/BF16: [`fitq/convert/families/ergo.py`](fitq/convert/families/ergo.py)
- Multi-stream Sinkhorn hyper-connections + cross-layer shared KV/indexer packed into carry width `W` + host-RAM n-gram lookup tables (`HostTableCache`): [`fitq/convert/families/deepseek_v41.py`](fitq/convert/families/deepseek_v41.py)
- Looped layer schedules (`schedule` + multi-slot carry width `W`): [`fitq/convert/families/inkling2.py`](fitq/convert/families/inkling2.py)

**Automated plugin contract test:** Run `CUDA_VISIBLE_DEVICES="" pytest tests/test_arch_plugin_contract.py -v` to verify zero hardcoded family names in core modules, all-profile contract compliance, and end-to-end synthetic plugin execution across `settings`, `memory`, `automap`, `fisher_sens`, `hout`, `convert`, `eval`, and `verify`.

---

## Adding a New Source Checkpoint Format

FITQ reads BF16, FP16, FP32, NVFP4, MXFP8, MXFP4 (`U8`/`I8` + `E8M0`), 2D `E8M0` FP8 (`[32, 32]`), and standard HF FP8 (`F32`/`F16`/`BF16` scales) checkpoints via [`fitq/format/blockfp.py`](fitq/format/blockfp.py) and [`fitq/format/blockfp_gpu.py`](fitq/format/blockfp_gpu.py).

To register a new compressed source format without modifying `ckpt.py`, call `fitq.format.blockfp.register_source_format(name, decoder=..., passthrough=False, elem_bits=...)` and add discovery matching in `discover_sources()`.

---

## Running Tests & Verification

### 1. FITQ 2.0 Spec & Conformance Checks (CPU only)
```bash
python3 check_spec_20.py
python3 check_spec_20.py --plant-fault   # must exit non-zero
python3 reader2/fitq_read.py --vectors-v2 FORMAT.md
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json
python3 reader2/fitq_read.py vectors_v2/single --list
```

### 2. Python Unit Suite & Public Hygiene Gate (CPU)
```bash
CUDA_VISIBLE_DEVICES="" pytest -v
CUDA_VISIBLE_DEVICES="" pytest tests/test_public_hygiene.py -v
```
All tests in `tests/` run cleanly from the repository root on CPU (GPU-only kernel proofs skip automatically when CUDA/ROCm/MPS is unavailable).

### 3. FITQ 2.0 CUDA / ROCm Kernel Bit-Exactness & Speed Proofs (GPU)
```bash
pytest tests/test_fitq2_dev_codes.py tests/test_fitq2_speed_cuda.py tests/test_fitq2_convert_turbo.py tests/test_fitq2_safetensors.py tests/test_fitq2_heal.py -v
```

### 4. Apple Silicon Metal Kernel Build & Verification (macOS `arm64` MPS)
```bash
python -m fitq.convert.enc.metal.build
pytest tests/test_fitq2_dev_codes.py -v
```

---

## Pull Request Evidence Bar

We love community PRs — and we want your GPU hours to count! To keep `fitq` fast, reproducible, and honest across architectures, please include the matching evidence receipt for your PR track:

### Track 1 — Speed, Memory & Kernel PRs
- **0-bit exact output parity:** Prove bit-identical states and decoded weights (`torch.equal` / `max_abs == 0.0`, asserting `N > 0` compared) against the reference FITQ 2.0 encoder (`fitq2_viterbi.cu`) or baseline `weights_sha256`. Any intentional rounding change belongs in Track 2.
- **Real hardware speedup (not `< 1%` noise):** Report paired, interleaved A/B wall-time measurements on real hardware (GPU model, driver/toolkit, batch size/code cells) showing a clear, reproducible win above thermal/clock jitter — not a single-run `< 1%` delta.
- **Multi-architecture compile & safety:** Keep CUDA (`sm_80+`, including consumer `99 KiB` SMEM GPUs and Blackwell `sm_120`/`sm_121`), AMD ROCm/HIP (`Wave32`), and Apple Silicon Metal (`MPS`) paths building cleanly with zero register-spill regressions and zero unsafe warp/SMEM assumptions.

### Track 2 — Quality, Algorithm & Default-Changing PRs
- **Controlled 1-variable-at-a-time A/B:** Compare baseline vs. your change at **`<= +0 B` GPU weight size** (equal or smaller GPU VRAM footprint) and **equal calibration token count** — never compare a larger checkpoint or extra calibration tokens against a smaller baseline.
- **Explicit zero-leak check against `default_eval.jsonl.gz`:** Verify zero document, passage, or n-gram overlap between any custom calibration data and `fitq/text/default_eval.jsonl.gz` (not just file-hash inequality; `fitq eval` also automatically warns on exact/whitespace-normalized document overlap).
- **Full paired `fitq eval` + `fitq eval-compare` receipt:** Report paired Forward KL (pooled & doc macro, `95%` bootstrap CI + Wilcoxon `p`), Reverse KL, Top-1 agreement, high-confidence flips, `ΔPPL`, per-domain breakdown, and an independent out-of-distribution check (such as WikiText-2 perplexity) alongside `fitq verify` PASS.
- **Cross-architecture sanity check before changing defaults:** Before proposing a new default (rather than an opt-in flag), verify it helps — or at minimum does not regress — across **both dense and MoE** architectures.

### Track 3 — New Model Architecture Plugins
- **Clean 1–2 file plugin:** Implement via `fitq/format/models/<family>.json` and optional `fitq/convert/families/<family>.py` (`@register_family`, `@register_router`) with **zero hardcoded model names in core modules**.
- **`100%` real checkpoint tensor coverage:** Verify `0` unknown/unclassified tensors against real safetensors headers (via `fitq plan <MODEL>`), plus unit tests covering config detection, invalid-tensor refusal, forward/carry parity on a tiny synthetic model, and planted-fault controls.
- **Contract suites PASS:** Both `tests/test_arch_plugin_contract.py` and `tests/test_architecture_invariants.py` must pass (`<= 2,050` lines per core module, `<= 1,500` lines per family plugin).
- **Real checkpoint receipt (when hardware allows):** Include `fitq verify` output and `fitq eval` summary numbers on a real converted checkpoint, or clearly label header-only + synthetic verification.

---

## Already Tested & Disproved (Save Yourself GPU Hours)

The following ideas look appealing on paper, were tested in controlled equal-byte A/B runs on real checkpoints, and were **disproved** (neutral or worse KL/quality, or severe cost/benefit regression). Please don't burn GPU hours re-implementing them unless you have a fundamentally new formulation and full Track 2 evidence:

- **`4K` calibration sequences at equal total tokens on hybrid MoE:** Splitting the same token budget into fewer, longer `4K` calibration rows instead of `2K` hurt MoE routing/Hessian diversity and regressed held-out KL.
- **`g²` router-weighted expert Hessians:** Weighting per-expert `H_in` by squared router gate probabilities (`g²`) instead of unweighted routed activations degraded routed expert quality.
- **MoE ActOrder column reordering:** Reordering columns by activation diagonal on Hadamard-rotated MoE projections gave no benefit over the default order after RHT flattening.
- **Local per-layer MoE `YAQA` `H_out`:** Approximating MoE output Hessians locally per layer was consistently beaten by exact global backward `H_out` (and shared `[D, D]` `H_out` on routed `down_proj`).
- **`SpinQuant`-style learned sign optimization:** Gradient-optimized Hadamard signs added substantial complexity and compute without beating FITQ's deterministic RHT + two-sided LDLQ at equal bytes.
- **Diagonal `OAS` Hessian shrinkage at production coverage:** Oracle Approximating Shrinkage toward the diagonal over-regularized well-conditioned production Hessians compared to FITQ's tuned damping.
- **Standalone extra-probe `H_out` passes (`> 4` probes or separate un-fused passes):** Running a separate multi-probe `H_out` backward pass on top of the default 4-probe fused `fisher_sens --emit-hout` pass added major wall time for negligible quality delta.
- **Closed-loop quantized `X_q` Hessians:** Capturing `H_in` from already-quantized upstream activations (`X_q`) amplified error drift on deep/MoE trunks compared to clean teacher-forced Hessians.
- **Un-distilled post-hoc whole-model row-scale refit:** Analytical post-conversion scale refitting outside per-matrix Hessian rounding (`refit_row_scales`) without end-to-end KL distillation failed to improve (and occasionally worsened) full-model KL (use `fitq heal` for true KL-distilled FP32 `s_row` healing).

---

## Pull Request Checklist

- **Focused scope & size:** One logical change per PR (`<= ~400` non-test lines unless pre-discussed in an issue), zero unrelated formatting or refactor churn.
- **No silent fallbacks:** Unrecognized tensors, unknown MoE router classes, NaN/Inf values, and mismatched options must fail loudly with actionable errors.
- **Proofs must be able to fail:** Include at least one planted-fault test (e.g., corrupting a weight, scale, or cross-layer carry slice) that asserts a non-trivial failure or output divergence.
- **Honest verification labels:** Clearly state what was measured on real GPU hardware vs. verified on CPU/synthetic checkpoints, and pass `tests/test_public_hygiene.py`.
- **Format stability:** Do not change the container v2 layout or decoder math in `FORMAT.md` without prior maintainer sign-off and matching updates to `check_spec_20.py`, `reader2/`, and `vectors_v2/`.
