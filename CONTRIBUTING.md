# Contributing to FITQ

Thank you for contributing to **FITQ**! This repository contains the open FITQ container specification (`FORMAT.md`), normative C99 decoder & test vectors, independent Python reader (`reader2/`), and the open-source `fitq` converter (`fitq/`).

---

## Repository Architecture

| Directory / File | Responsibility |
|---|---|
| [`FORMAT.md`](FORMAT.md) | Normative binary container spec, C99 reference decoder, and 19 conformance vectors |
| [`check_spec.py`](check_spec.py) | Compiles & tests the C99 reference decoder (`--plant-fault` must exit non-zero) |
| [`reader2/`](reader2/) | Independent Python + NumPy reader written strictly from `FORMAT.md` |
| [`fitq/format/`](fitq/format/) | Container I/O (`header.py`, `writer.py`, `reader.py`, facade `container.py`), Hadamard rotations, trellis code specs (`t2`–`t6`), source-format decoders (`blockfp.py`), and model profiles (`models/*.json`) |
| [`fitq/convert/families/`](fitq/convert/families/) | **Model-family plugins** (`@register_family`, `@register_router`) — auto-discovered with zero core edits |
| [`fitq/convert/enc/`](fitq/convert/enc/) | Multi-arch CUDA trellis Viterbi search kernels (`pmfast32.cu`, `pmsplit.cu`, `pm_viterbi.cu`, fused `syav_fused.cu`, `pmsplit_q2_fused.cu`, `pmsplit_sm12x.cu`) and Apple Silicon Metal MPS backend (`metal/`) |
| [`fitq/convert/`](fitq/convert/) | Streaming layer-by-layer driver (`driver.py`), CLI/recipe parsing (`cli_args.py`), container assembly (`assembly.py`), worker/stream runtime (`runtime/workers.py`), backward output-sensitivity statistics (`hout.py`, `H_out`), block error-feedback LDLQ rounding (`rounding.py`, `layer.py`), and checkpoint loader (`ckpt.py`) |
| [`fitq/budget/`](fitq/budget/) | Unified mixed-width allocator (`automap.py`, `solve.py`, `rules.py`, `memory.py`, `auto_sensitivity.py`, `tools/perexpert.py`) |
| [`fitq/eval.py`](fitq/eval.py) | Streaming held-out evaluation (forward KL, top-1/top-5 agreement, high-confidence token flips, perplexity) |
| [`fitq/verify.py`](fitq/verify.py) | Independent `.fitq` integrity, SHA-256, scale finiteness, and multi-GPU tensor-parallel alignment verifier |

---

## Adding Support for a New Model Architecture (1–2 Files)

Standard Hugging Face dense and MoE architectures (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma2`, `gemma3`, `deepseek_v3`, etc.) are auto-detected without any code changes.

When a newly released model introduces custom tensor names, a new MoE routing formula, non-standard norms/residuals, or cross-layer state, you can add first-class support in **1 or 2 files without editing `driver.py`, `hout.py`, `automap.py`, `auto_sensitivity.py`, or `eval.py`**:

### Case A — Standard `transformers` layers with custom names (1 file)
1. Copy the closest profile in `fitq/format/models/*.json` to `fitq/format/models/<family>.json`.
2. Update `match.model_type`, `prefix`, `roles`, `linear_roles`, `tp_sharding`, `budget.groups`, `architecture`, `chat_template`, and `memory`.
   - Declarative `ModelCapabilities` fields in `architecture` and `tp_sharding` (such as `experts.{gated,post_norm,dispatch}`, `fp32_params`, `checkpoint_transposes`, `embed_norm`, `carry_stream`, `host_table`, `tp_sharding.{col_sharded,row_sharded,replicated,strip_suffix}`, and `chat_template.{think_start,think_end}`) let every core stage adapt without hardcoding family names.
3. Test with `fitq plan --model <MODEL>` to confirm every checkpoint tensor classifies cleanly (`0` unknown tensors).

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
- Minimal alias (`~15` lines): [`fitq/convert/families/glimmer.py`](fitq/convert/families/glimmer.py)
- Standalone layer math + ungated ReLU² MoE + MXFP4/BF16: [`fitq/convert/families/ergo.py`](fitq/convert/families/ergo.py)
- Multi-stream Sinkhorn hyper-connections + cross-layer shared KV/indexer packed into carry width `W` + host-RAM n-gram lookup tables (`HostTableCache`): [`fitq/convert/families/deepseek_v41.py`](fitq/convert/families/deepseek_v41.py)
- Looped layer schedules (`schedule` + multi-slot carry width `W`): [`fitq/convert/families/inkling2.py`](fitq/convert/families/inkling2.py)

**Automated plugin contract test:** Run `CUDA_VISIBLE_DEVICES="" pytest tests/test_arch_plugin_contract.py -v` to verify zero hardcoded family names in core modules, all-profile contract compliance, and end-to-end synthetic plugin execution across `settings`, `memory`, `automap`, `auto_sensitivity`, `hout`, `convert`, `eval`, and `verify`.

---

## Adding a New Source Checkpoint Format

FITQ reads BF16, FP16, FP32, NVFP4, MXFP8, MXFP4 (`U8`/`I8` + `E8M0`), 2D `E8M0` FP8 (`[32, 32]`), and standard HF FP8 (`F32`/`F16`/`BF16` scales) checkpoints via [`fitq/format/blockfp.py`](fitq/format/blockfp.py).

To register a new compressed source format without modifying `ckpt.py`, call `fitq.format.blockfp.register_source_format(name, decoder=..., passthrough=False, elem_bits=...)` and add discovery matching in `discover_sources()`.

---

## Running Tests & Verification

### 1. Spec & Conformance Checks (CPU only)
```bash
python3 check_spec.py FORMAT.md
python3 check_spec.py --plant-fault FORMAT.md   # must exit non-zero
python3 reader2/fitq_golden.py --vectors FORMAT.md
python3 reader2/fitq_golden.py --check vectors/EXPECTED.json
```

### 2. Python Unit Suite (CPU)
```bash
CUDA_VISIBLE_DEVICES="" pytest -v
```
All tests in `tests/` run cleanly from the repository root on CPU (GPU-only kernel proofs skip automatically when CUDA is unavailable).

### 3. CUDA Kernel Bit-Exactness Proofs (NVIDIA `sm_80+` GPU)
```bash
pytest tests/test_pmfast32_fast.py tests/test_pmsplit_fast.py tests/test_pmsplit_sm12x.py tests/test_pmsplit_q2_fused.py tests/test_syav_fused.py -v
```

### 4. Apple Silicon Metal Kernel Bit-Exactness Proofs (macOS `arm64` MPS)
```bash
python -m fitq.convert.enc.metal.build
pytest tests/test_metal_enc.py tests/test_mps_backend.py -v
```

---

## Pull Request Checklist

- **No silent fallbacks:** Unrecognized tensors, unknown MoE router classes, NaN/Inf values, and mismatched options must fail loudly with actionable errors.
- **Proofs must be able to fail:** Include at least one planted-fault test (e.g., corrupting a weight, scale, or cross-layer carry slice) that asserts a non-trivial failure or output divergence.
- **Honest verification labels:** Clearly state whether a new model plugin was tested on real safetensors headers + synthetic checkpoints or on a full-scale checkpoint run.
- **Format stability:** Do not change the binary layout or decoder math in `FORMAT.md` without matching updates to the C99 reference decoder, `reader2/`, and `vectors/`.

### New Model Family PRs

When contributing a new FITQ model family (`fitq/format/models/<family>.json` and optional `fitq/convert/families/<family>.py`), please include:

- **Unit test:** Covers config detection and disambiguation, tensor role classification (including refusing an invalid tensor), and forward-pass / carry-state parity on a tiny synthetic model.
- **Integrity receipt:** `fitq verify` output on a real converted checkpoint.
- **Quality evidence:** `fitq eval` summary numbers (PPL/KL vs BF16) or a link to the converted checkpoint.
