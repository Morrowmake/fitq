# Changelog

All notable changes to the `fitq` format, converter, and tooling are documented here.

## [2.1.0] — 2027-01-03

> **Binary format backward-compatible (`FITQ 2.0`):** `meta.snapshot` stays `"2.0"`. Every standard (`--clean-dead none`) checkpoint created by `2.1.0` is **0-bit identical** to `2.0.8` (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines). Opt-in `--clean-dead zero` checkpoints declare `meta.required_features = ["ragged_expert_intermediate"]` (`FORMAT.md` §1.4) only when at least one routed expert narrows; older readers fail closed by feature name.

### Lossless Dead-Neuron Pruning & End-to-End Ragged Experts (`#128`)
- **Lossless `--clean-dead zero` converter & exact ragged budget pricing (PR `#232`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Removes mathematically inert routed-expert intermediate neurons (all-zero `down` columns, plus all-zero `up`/`gate` rows where the family adapter's gate function yields exact zero) while preserving exact outputs for every input.
  - Compacts kept neurons in original order into whole 128-neuron blocks (`>= 1` block per expert), emits `meta.ragged_expert_intermediate` only when an expert narrows, and stores `2^-126` for all-zero rotated rows.
  - Scans routed experts once on CPU in `fitq plan` / `fitq convert` (`clean_dead_plan.json` + host-tagged `fsync` `.live.safetensors` sidecar) so `--bpw` targets bits per remaining weight and `--size` redistributes freed bytes to remaining weights.
  - Aligns FP64 `RHT._had()` / `fwht_fp64_batched()` fallback with the CUDA butterfly kernel (exact `±1` Sylvester Hadamard multiply before `1/sqrt(b)` scaling) so FMA BLAS preserves exact row cancellations.
- **Full `fitq eval` & `fitq heal` support for ragged checkpoints (PR `#233`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Removes ragged refusal guards in `fitq eval` and `fitq heal`; zero-pads narrower experts cleanly at load (`full_shape()`, `pad_expert()`, `pad_neurons()` with strict multi-rank `--sim-tp` 128-block alignment validation).
  - Masks unstored intermediate neuron slots to exact `0` before `down_proj` inside `GroupedFitq2PackedExperts` (preserving exact forward/backward parity even for Z2-only activations with `act(0) != 0`) and exports stored `s_row` lengths cleanly on heal patch.

### Multi-Host Eval Safety & CI Reliability
- **Automatic active original-weight check in multi-host `fitq eval --shard` (PR `#227`, fixes `#226`, thanks [`@linson007`](https://github.com/linson007)):**
  - Records active shard filenames, byte sizes, and raw safetensors header SHA-256 hashes (`< 1 ms`, zero payload reads) in the multi-host eval plan and verifies them on every worker and during merge, failing closed on stale-index or mismatched-shard copies while warning when `model.safetensors.index.json` ignores a neighboring `model.safetensors`.
- **Test hygiene:** Isolated `test_prepopulator_and_negative_guards` from tight 16 GiB CI runner headroom (`shm_free_override`/`avail_ram_override`) and fixed missing `I: int = 32` parameter on `_make_tiny_qwen4x_dir` in `tests/test_all_adapters_fitq2.py`.

## [2.0.8] — 2027-01-02

> **Binary format backward-compatible (`FITQ 2.0`):** `meta.snapshot` stays `"2.0"`. Every standard checkpoint created by `2.0.8` is 0-bit identical to `2.0.7` (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines). `FORMAT.md` §1.4 adds the opt-in `meta.required_features` capability `ragged_expert_intermediate` (reader, verifier, independent reference reader, and golden/refusal conformance vectors).

### Format, Spec & Verification
- **Ragged routed-expert reader, verifier & spec (`FORMAT.md` §1.4, PR `#153`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Defines the opt-in `ragged_expert_intermediate` feature (`meta.required_features`) allowing routed experts to store narrower 128-neuron block widths, with strict fail-closed validation across `fitq/format/reader.py`, `fitq verify`, `reader2`, `check_spec_20.py`, and new golden + refusal vectors under `vectors_v2/`.

### Multi-Host Scaling & Performance
- **Opt-in multi-host NFSv4 coordination (`FITQ_MULTI_HOST=1`, PR `#130`, fixes `#89`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)):**
  - Adds opt-in cross-host file locks, shared disk routing, and NFSv4 `fsync` durability (`0`-bit unchanged and zero overhead on default single-host runs).
- **Stream plain per-expert MoE checkpoints into `SharedExpertStore` (PR `#223`, thanks [`@jmswshr`](https://github.com/jmswshr)):**
  - Streams plain per-expert weights directly into shared memory across workers, cutting multi-worker load wall time and host RSS with 0-bit identical output.
- **Release Python GIL in all CUDA pybind11 extensions (PR `#229`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Adds `py::call_guard<py::gil_scoped_release>()` across all 30 CUDA pybind11 bindings (`compute-sanitizer` `memcheck`/`synccheck`/`racecheck` clean `0/0/0`).

### Families, Eval & Test Hygiene
- **Calibrate `Hy4.1-flash` DFly2.1 projections in the bundled MTP pass (PR `#230`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Captures and calibrates `DFly2.1` projections during bundled MTP calibration.
- **Honor host RAM limit in single-suite eval shard workers (PR `#231`, thanks [`@EthyleneC2H4`](https://github.com/EthyleneC2H4)):**
  - Enforces `--max-ram` consistently inside single-suite eval shard workers.
- **Test hygiene:** Updated stale `capshard` accumulator path expectation in `tests/test_stream_cgroup_and_reclaim.py` to match plan-scoped `accum_<plan_id[:8]>`.

## [2.0.7] — 2027-01-01

> **Binary format unchanged (`FITQ 2.0`):** Every checkpoint created by `2.0.7` conforms to `FORMAT.md` v2.0 (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines).

### Performance & Multi-Host Scaling
- **Fused Triton grouped hi/lo MoE GEMM & compact eval buffers (PR `#193`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Compacts active-token hidden buffers, skips no-op passthroughs, and replaces the Python expert loop with a fused Triton grouped `hi/lo` GEMM during MoE forward/eval.
- **Stdlib-only multi-host TCP data-parallel `fitq heal` (PR `#166`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)):**
  - Adds `--rank`, `--world-size`, `--master-addr`, and `--master-port` for multi-node data-parallel healing using only the Python standard library (zero extra distributed dependencies).

### Converter, Budget & Crash-Resume Hardening
- **Multi-stream packing & CUDA stream isolation (fixes `#188`, thanks [`@delirious6423`](https://github.com/delirious6423)):**
  - Hardens `multistream_pack` scheduling, stream event synchronization, and CUDA kernel pre-initialization (`-23.5%` peak VRAM on `--starts 4` with 0-bit exact output parity).
- **Whole-unit protect tiny promotions pinned in `width_map` (fixes `#222`, thanks [`@circuitbreaker77`](https://github.com/circuitbreaker77)):**
  - Pins whole-unit tiny tensor promotions into `width_map["groups"]` (`"exact"` or `"8"` for 16-aligned `blockfp`), keeping multi-member engine groups uniform.
- **Auto activation-spill & `H_out` chunk checkpointing for large checkpoints (PR `#196`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Automatically enables activation spill and `H_out` chunk checkpointing on large non-huge checkpoints before hitting VRAM ceilings.
- **Stale `capshard` rewind purge & shared-accumulator resume hardening:**
  - Purges stale/off-step/unhealthy `capshard/L*` directories on capture rewind and before `lead.ready`, protects `etap_base.loc` across SHM reaping, scopes disk-fallback accumulators per plan epoch, and translates vanished backing into typed `AccumCorruptError` recovery with clean GPU/spill release.
- **`SharedCholeskyCache` lifetime guard & file-backed MTP stream reader (PRs `#218`, `#221`, thanks [`@tpurtell`](https://github.com/tpurtell) and [`@1337hero`](https://github.com/1337hero)):**
  - Uses `weakref.ref` invalidation in `SharedCholeskyCache` to prevent stale `id(tensor)` cache hits (`#218`), and reads file-backed MTP streams through `stream_reader` (`#221`).

### Eval, Verify, Format & Data-Loss Guards
- **Eval portability & masked-shard support (PRs `#214`, `#215`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00) and [`@EthyleneC2H4`](https://github.com/EthyleneC2H4)):**
  - Decodes FITQ weights on CPU under `--device mps` (`#214`) and allows fully masked eval shards when sibling workers score tokens (`#215`).
- **Canonical `chat_template.jinja` emission for NemoChonk (PR `#195`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Emits canonical `chat_template.jinja` and warns on effort-only templates lacking an explicit `off` literal.
- **14 fail-closed data-loss, verification & conformance guards (PRs `#197`, `#198`, `#199`, `#200`, `#201`, `#202`, `#204`, `#206`, `#209`, `#210`, `#212`, `#213`, `#216`, `#217`, thanks [`@linson007`](https://github.com/linson007)):**
  - Preserves pre-existing work/repair/input/cache directories (`#197`, `#198`, `#204`, `#209`, `#210`), rolls back in-place `fitq heal` updates on failed verification (`#199`, `#200`), writes verify checksum sidecars only after PASS (`#206`), rejects duplicate safetensors tensor names (`#213`), validates shard tokens/row lengths/scoring positions in `fitq eval` (`#201`, `#202`, `#212`), and aligns manifest/index/A8 profile checks across `reader2` and readers (`#216`, `#217`).
- **Contributor & release process (`CONTRIBUTING.md`, PR template):**
  - Adds the two-tier No-Regression Gate (per-PR + pre-release real-model E2E A/B) and explicit Track 1–4 evidence bars.

## [2.0.6] — 2026-12-31

> **Binary format backward-compatible (`FITQ 2.0`):** Every checkpoint created by `2.0.6` conforms to `FORMAT.md` v2.0. Block-scaled `FP8`/`FP4` tensors kept `exact` (e.g. unquantized drafters/MTP layers) are now stored in their shipped compressed representation alongside their scale companion tensors instead of inflating to `BF16`, cutting exact-drafter storage by up to `3.6×`.

### Format, Exact Preservation & Repair
- **Keep shipped block-scaled FP8/FP4 exact tensors as shipped (PR `#173`, closes `#169`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Tensors kept `exact` from FP8/MXFP4/NVFP4 source checkpoints now preserve their original dtype and block-scale companion tensors instead of upcasting to `BF16`, with full verifier, reader, and `FORMAT.md` conformance coverage.
- **Standalone `fitq repair-exact` command (PR `#174`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Rewrites existing FITQ 2.0 checkpoints whose `exact` FP8/FP4 tensors were previously expanded to `BF16`, restoring shipped bytes with fail-closed source verification and atomic shard replacement.

### Performance & Multi-GPU Conversion
- **Multi-GPU `--also-out` conversion & MoE `fitq plan` estimates:**
  - Enables multi-GPU worker execution for multi-output (`--also-out`) conversions instead of forcing single-GPU mode (`~2.8×` faster end-to-end on 4 GPUs with 0-bit exact parity across all outputs), hardens resume safety, and tightens MoE resource estimates.
- **Non-CUDA conversion maths in FP32 (PR `#182`, closes `#170`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00)):**
  - Runs non-CUDA (Apple Silicon MPS / CPU) conversion math in FP32 instead of emulated BF16 while keeping CUDA execution unchanged.
- **Skip redundant expert ID expansion & GPU-to-host sync (PR `#112`, thanks [`@linson007`](https://github.com/linson007)):**
  - Removes redundant `torch.arange(...).unsqueeze(1).expand(...)` and unnecessary host synchronization in MoE expert capture.

### I/O, Memory, Crash-Resume & Bug Fixes
- **Bounded 256 KiB chunked I/O with `ENOMEM` retry (PR `#181`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Bounds `DiskActSpill`, `atomic_hash_torch_save`, and SHA-256 reads/writes to 256 KiB chunks with `ENOMEM` retry for low-RAM and unified-memory hosts.
- **Filesystem portability, Ling-3/GDN VRAM & CLI UX (fixes `#187`, `#189`, `#190`, `#191`, thanks [`@shoestringlab`](https://github.com/shoestringlab) and [`@delirious6423`](https://github.com/delirious6423)):**
  - Adds copy-on-`EPERM`/`EOPNOTSUPP`/`EXDEV` fallback when publishing parts or patching checkpoints on exFAT/FUSE filesystems without hardlink support (`#187`).
  - Chunk-checkpoints `ling3._delta` and aligns `fitq heal` KDA/GDN VRAM planning (`#189`).
  - Fixes `reference_gdn_reserve` for asymmetric key/value head counts and exposes `FITQ_SEG_GRAD_WINDOW` (`#190`).
  - Resolves Hugging Face repo IDs cleanly in `fitq heal` and clarifies `fitq drafter` positional arguments (`#191`).
- **Crash-resume stream persistence & 0-bit one-sided row-sharding parity:**
  - Clears `Stream.created[par]` on clean `RowWriter.close()` commit (and committed sharded capture steps) so fresh-run `/dev/shm` streams are always persisted to disk on mid-run `SIGINT` while still skipping empty sparse files on failed resume.
  - Uses 128-row blocks (`ROW_SHARD_ALIGN`) for 128-aligned one-sided `apply_energy_preserving_srow()` across both serial and batched LDLQ paths, restoring 0-bit exact parity between 1-GPU and multi-GPU row-sharded dense rounding.
- **Contributor guidelines (`CONTRIBUTING.md`):**
  - Documents the 4-gate PR review & acceptance process (Product Fit & guideline triage, adversarial diff audit, GPU/CUDA gate, and empirical Track 1/Track 2 proof bars).

## [2.0.5] — 2026-12-31

> **Binary format unchanged:** Every checkpoint created by `2.0.5` conforms to `FORMAT.md` v2.0 (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines).

### New Models & Quantizer Features
- **`NemoChonk-Nano-95B` support (PR `#180`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Adds score-space MoE routing (`router_bias_space="score"`), unbounded GDP decay, MTP shortcut MoE routing, and optional `.qscale_weight` companion handling with fail-closed validation.
- **`Nanbeige4.3-3B` looped-dense family plugin (PR `#136`, thanks [`@delirious6423`](https://github.com/delirious6423)):**
  - Adds the `nanbeige43_3b` looped-dense model profile and family adapter (`32` total built-in profiles).
- **Independent MTP routed-expert quantization & strict `--drafter` validation (PRs `#171`, `#172`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Adds `--drafter-experts` / `--mtp-experts` for sizing MTP routed experts independently of the trunk and refuses `--drafter` values a model cannot apply while sizing the exact written bytes.
- **Dead-neuron & never-fired expert diagnostics (PR `#127`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Reports routed-expert intermediate neurons that are dead by weight norm or never fired on calibration rows.
- **Multi-host sharded multi-suite evaluation (PR `#165`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)):**
  - Adds `--shard K/M --shard-dir DIR` to distribute `fitq eval` suites across multiple machines and merge exact pooled metrics.

### GPU Backends, Consumer GPUs & `fitq plan` Calibration
- **Volta (`sm_70`) CUDA & ROCm 7.2 / RDNA `dot4` support (PRs `#155`, `#156`, `#157`, thanks [`@danexpo`](https://github.com/danexpo)):**
  - Enables CUDA `sm_70` encoder builds (`#155`), fixes ROCm 7.2 / Clang 22 hipify extension builds (`#156`), and uses hardware RDNA `dot4` intrinsics in `fitq2_dp4a_s8` (`#157`).
- **Apple Silicon `--device mps` CPU conversion maths & macOS Metal CI (PRs `#148`, `#175`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00)):**
  - Runs conversion maths on the CPU under `--device mps` while keeping Metal trellis encoding active (`#148`), and adds a macOS Metal smoke workflow in GitHub Actions (`#175`).
- **PyTorch 2.6 compatibility & 16–32 GiB consumer-host fixes:**
  - Guards optional PCI attributes in `_power_cap_w()` to prevent PyTorch 2.6 `AttributeError`, pins `TORCH_CUDA_ARCH_LIST` during headless parallel CUDA extension prebuilds (`CUDA_VISIBLE_DEVICES=""`) to prevent PyTorch 2.6 `IndexError`, bounds default `WritePool` workers by available host RAM to avoid swap spikes on 16–32 GiB machines, and clarifies zero-PyTorch `reader2/` vs PyTorch-cross-checked `check_spec_20.py` and first-run CUDA compile times in docs.
- **Calibrated dense `fitq plan` VRAM, scratch disk, and conversion ETA:**
  - Computes `hout --segment auto` from probed free GPU VRAM (without importing PyTorch) so `fitq plan` reports realistic auto-segment peak VRAM alongside minimum `--segment 1` VRAM, sizes standalone `hout` activation scratch by `ceil(layers / segment) + 3` and `128` rows under dense `--fast-conversion`, and recalibrates dense conversion ETAs for both `1/2`-FP64 datacenter and `1/64`-FP64 consumer GPUs.

### Memory, Ingest, Healing & Correctness
- **Unified-memory guards & Phase 3 page-cache eviction (PRs `#163`, `#164`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)):**
  - Adds UMA startup and `Active(file)` guards, separates `--capture-spill` disk/RAM budgets, deduplicates clamp logs (`#163`), and evicts Phase 3 artifact page cache via `POSIX_FADV_DONTNEED` (`#164`).
- **Heal expert-gate parity, batched ingest & paired eval checks:**
  - Runs the expert gate of NemoChonk, Kimi K3, and ERNIE 5.5 during healing (PR `#158`, thanks [`@tpurtell`](https://github.com/tpurtell)), tokenizes assistant-span prefixes in bounded batches during ingest (PR `#176`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00)), verifies scored positions in paired eval reports (PR `#154`, thanks [`@loaff123`](https://github.com/loaff123)), and fixes CPU-only CI/test regressions (PR `#177`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00)).

## [2.0.4] — 2026-12-30

> **Binary format unchanged:** Every checkpoint created by `2.0.4` conforms to `FORMAT.md` v2.0 (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines).

### New Models, Sensitivity & Calibration
- **`NemoChonk-Flash-422B` support (PR `#121`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Adds the `nemochonk` model profile and family plugin supporting conversion directly from the consolidated `NemoChonk-Flash-422B` checkpoint.
- **Chat-template reasoning controls & fail-closed fallback guard (PR `#152`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Maps `high` `reasoning_effort` aliases, detects `preserved_thinking` templates, and fails closed instead of falling back silently when a tokenizer chat template cannot apply the requested reasoning control.
- **Offloaded Fisher stand-ins, Gram capture & multi-output fixes (PRs `#138`, `#140`, `#144`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Defaults chunked expert stand-ins on the CPU-offloaded Fisher path with unified-memory CUDA cache hygiene (`#140`), updates only the lower triangle of the expert activation Gram during capture (`#138`), and propagates shared MTP stats while guarding `write_procs=None` in `run.json` during `--also-out` multi-output runs (`#144`).

### Healing, Verification & Model Correctness
- **Healing guard damped fallback sweep, `--alpha` flag & streaming page-cache tuning (PRs `#146`, `#149`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)):**
  - Adds a damped fallback sweep on general-quality guard triggers, exposes `--alpha`, and captures per-eval `s_row` snapshots (`#146`); adds stream-mode `POSIX_FADV_DONTNEED` page-cache eviction and `MADV_WILLNEED` prefetch during healing (`#149`).
- **DeepSeek-V4.1 sparse-attention checkpointing & FUSE/SSHFS warning reuse (PRs `#151`, `#129`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)):**
  - Keeps the `deepseek_v41` sparse-attention autograd path invariant under gradient checkpointing (`#151`) and reuses the Linux FUSE/SSHFS startup warning from `#62` inside `fitq.convert.driver` (`#129`).
- **`qwen4_exp` MTP exact mixer parity (PR `#139`, thanks [`@BlivionIaG`](https://github.com/BlivionIaG)):**
  - Keeps the MTP final `hyper_connection_mixer` exact to match the trunk.
- **`tp_spec`-aware native TP verification & stale `--tp-safe` cleanup (Issue `#122`):**
  - Resolves registered model `TPSpec` from `config.json` or manifest metadata in `fitq verify` and model-card checks so replicated projections (such as `GLM-5.3-Flash` `self_attn.indexer.wk`) are not misclassified as row-sharded `TP=1`, replaces stale `--tp-safe` hints in `a8.py`/`eval_weights.py` with FITQ 2.0 universal TP / `--rot-in-max` guidance, and fixes `v2.0` snapshot assertions in CUDA adapter/eval test fixtures.

### CPU & Source-Decode Speedups (0-Bit Exact)
- **Fast CPU decoding, replay, `H_out`, LDLQ & evaluation (PRs `#115`, `#116`, `#117`, `#118`, `#119`, `#123`, `#124`, `#125`, `#126`, `#141`, `#142`, thanks [`@linson007`](https://github.com/linson007)):**
  - One-lookup NVFP4 byte-pair decoding (`#117`), FP8 edge-scale block broadcasting (`#118`), lower-memory CPU MXFP8 source decoding (`#125`), direct complete packed table ring decoding (`#115`), avoiding cached MoE route rescans during replay (`#119`), bounded CPU `H_out` finite validation scratch (`#116`), faster large CPU `H_out` triangle copies (`#124`), reused row offsets when verifying packed `H_out` exports (`#123`), bounded CPU finite scans during LDLQ Hessian preparation (`#126`), reduced CPU logit finiteness scan overhead (`#141`), and reusing unique top-5 winners for CPU eval top-1 agreement (`#142`).

### Platform & Test Suite Portability
- **macOS & cgroup-aware CI/test fixes:** Skips CUDA/ROCm trellis encoder tests on Macs without CUDA/ROCm (PR `#133`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00)), fixes two platform-specific macOS test assertions (PR `#134`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00)), and isolates synthetic RAM gauge and stream budget tests from host cgroup limits (PR `#114`, thanks [`@loaff123`](https://github.com/loaff123)).

## [2.0.3] — 2026-12-28

> **Binary format unchanged:** Every checkpoint created by `2.0.3` conforms to `FORMAT.md` v2.0 (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines).

### New Converter, Calibration & Stats Capabilities
- **Per-model calibration statistics repository & lossless `0.50×` `H_out` packing (PR `#107`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Adds `fitq stats` (`export`, `verify`, `info`) for portable per-model sensitivity & packed symmetric FP32 `H_out` repositories (0-bit identical round-trip at `~0.50×` shard size), strict 64-hex SHA-256 verification, `weights_only=True` legacy `.pt` loading, and full `HF_HUB_OFFLINE=1` / `--offline` cached-repo support.
- **Direct Hugging Face calibration datasets & stream-aware JSONL ingest (PR `#106`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Supports loading calibration packs directly from Hugging Face dataset specs with offline cache fallback and deterministic stream/ordinal JSONL ordering.
- **Single-pass concurrent multi-output conversion `--also-out` (PR `#65`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Converts multiple bit-rate targets from one shared capture/Hessian pass without recomputing activations or `H_in`/`H_out`.
- **Padding-reduced calibration batching & write-once `sidecar-v1` carry storage (PRs `#99`, `#93`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Groups calibration rows by length while preserving exact logical row identities (`#99`) and introduces write-once `sidecar-v1` carry storage with crash-safe sharded resume for looped architectures (`glm_loop`, `kimi_k3`, `inkling2`, `#93`).

### CUDA, Metal & CPU Speedups (0-Bit Exact)
- **Fused CUDA `decode_tiles_u8` kernel & stream-mode healing speedups (PRs `#95`, `#96`, `#97`, thanks [`@adrienbrault`](https://github.com/adrienbrault)):**
  - Adds fused CUDA `fitq2_fast_cuda` tile decoding for stream-mode FITQ 2.0 healing (`#97`), `MADV_RANDOM` + pipelined table gather & per-shard heal table caches (`#95`), and tuned teacher-only MoE offload, stream `eval_bs`, and DP layer-sync (`#96`).
- **Apple Silicon Metal MPS Viterbi & packed matrix decoding (PRs `#86`, `#109`, thanks [`@linson007`](https://github.com/linson007)):**
  - Cuts Metal Viterbi workspace and prunes provably losing transitions (`#86`), and decodes packed FITQ 2.0 matrices directly on Metal across all 15 codes (`#109`).
- **MXFP4 fast lookup, CPU reader/writer & Hessian/capture speedups (PRs `#100`, `#101`, `#102`, `#104`, `#105`, `#108`, `#110`, `#111`, `#113`, thanks [`@linson007`](https://github.com/linson007)):**
  - One-lookup MXFP4 byte-pair decoding (`~2.9–3.2×` CUDA speedup, `#111`), full-tile CPU word decoding (`#100`), direct FP32 byte-weight centering (`#105`), bounded packed table read & split-trellis packing scratch (`#110`, `#102`), direct file-order CPU tile packing (`#113`), zero-copy FP64 Hessian symmetrizing (`#101`), single-merge looped Hessians (`#104`), and reused valid-token indices in expert capture (`#108`).
- **Fisher sensitivity memory & streaming improvements (PRs `#82`, `#83`, `#84`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Per-microbatch `history_pack` + whole-entry `DiskHistorySpill` + 4D padding masks (`#82`), forward GPU expert staging, chunked GPU `w_dn_col_e`, lazy `x_flat`, and opt-in streaming stand-ins (`#83`), plus `--chunk-rows` and `--act-spill` CLI flags (`#84`).

### Bug Fixes, CI Stability & Docs
- **Bug fixes & CI stability:** Unified-memory expert batching & prefetch UMA OOM guard (PR `#90`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)), `DenseHinEmitter` one-pass `row_chunk=None` fix (PR `#91`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00)), DeepSeek-V4.1 `_BatchLookup` `cached.exact` guard (PR `#94`, thanks [`@adrienbrault`](https://github.com/adrienbrault)), and CPU CI recovery/parity test stabilization (PR `#103`, thanks [`@linson007`](https://github.com/linson007)).
- **Spec & contributor docs:** Clarified `meta.model.config_sha256` vs `meta.source_files["config.json"].sha256` in `FORMAT.md` (Issue `#98`), and tightened PR evidence bars in `CONTRIBUTING.md` & `.github/pull_request_template.md` (`compute-sanitizer`, universal `<= 2,050`-line invariants, `HF_HUB_OFFLINE=1` & crash-resume checks, Track 4 bug-fix bar).

## [2.0.2] — 2026-12-27

> **Binary format unchanged:** Every checkpoint created by `2.0.2` conforms to `FORMAT.md` v2.0 (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines).

### Stability, Memory & Multi-GPU Reliability
- **cuSOLVER handle-allocation & multi-stream VRAM resilience (Issue `#66`, thanks [`@adrienbrault`](https://github.com/adrienbrault), `fitq/convert/pipe_accel.py`, `fitq/convert/rounding.py`):**
  - Fixed eager `torch.cuda.Stream(dev)` allocation on cache hits inside `get_by_code_streams()`.
  - Added raw driver free-VRAM flush before multi-stream wave dispatch, single-retry `empty_cache()` recovery in `_ensure_cuda_linalg_initialized()`, and 0-bit identical sequential fallback on persistent `cusolverDnCreate` / `CUSOLVER_STATUS_INTERNAL_ERROR` / `CUSOLVER_STATUS_ALLOC_FAILED` / `CUBLAS_STATUS_ALLOC_FAILED` errors.
  - Extended `hinv_chol()` and batched Cholesky recovery to catch CUDA cuSOLVER handle/allocation failures (`empty_cache()` + exact FP64 CPU retry) while continuing to raise `HessianError` loudly on `LinAlgError` non-PD Hessians.
- **Pinned host-memory reclamation & `FITQ_STREAM_PIN=0` opt-out (PR `#80`, thanks [`@adrienbrault`](https://github.com/adrienbrault), `fitq/convert/runner.py`, `streamio.py`, `driver_workers.py`):**
  - Single-sourced `release_pinned_host_cache()` in `fitq/convert/runner.py` (guarded on `torch.cuda.is_available() and torch.cuda.is_initialized()` so CPU-only and uninitialized CUDA processes never trigger lazy CUDA initialization) and drained staging queues on `RowReader`/`RowWriter`/`calls_on` teardown to reclaim PyTorch `CachingHostAllocator` pinned Shmem.
  - Added `FITQ_STREAM_PIN=0` opt-out for constrained host-Shmem environments.
- **Shared-expert eviction TOCTOU race fix & 4-blob disk retention (PR `#70`, thanks [`@adrienbrault`](https://github.com/adrienbrault), `fitq/convert/shared_experts.py`):**
  - Eliminated the `open_readonly` eviction race window under concurrent multi-GPU striping and increased disk-backed retention to `4` blobs while ensuring user `FileNotFoundError` exceptions from `populate_slice_fn` propagate immediately without retries.
- **Reader failure queue-hang fix (PR `#78`, thanks [`@rohitkumar00`](https://github.com/rohitkumar00), `fitq/convert/runtime/stripes.py`):**
  - Prevented `checked_digest` from hanging when the reader thread fails while the output queue is full.
- **`pipe_accel` import fix (PR `#67`, thanks [`@adrienbrault`](https://github.com/adrienbrault), `fitq/convert/pipe_accel.py`):**
  - Fixed `role_of` import path from `fitq.convert.layer`.
- **CLI dry-run without full Hub download (PR `#74`, thanks [`@linson007`](https://github.com/linson007), `fitq/quantize.py`, `docs/CONVERTING.md`):**
  - Avoids downloading full Hugging Face weight shards during `fitq convert --dry-run`.
- **Apple Silicon Metal ARC & macOS SDK fix (PR `#76`, thanks [`@linson007`](https://github.com/linson007), `fitq/convert/enc/metal/`):**
  - Matched Objective-C++ ARC buffer ownership in `fitq2_viterbi_mps.mm` and selected the active macOS SDK automatically.

### Sensitivity, DeepSeek-V4.1 & Budget Solver Performance (0-Bit Exact)
- **80 GB ECC GPU sizing & GPU-resident `G_cur` host-RAM fix (PR `#68`, thanks [`@adrienbrault`](https://github.com/adrienbrault), `fitq/budget/sens_chunk.py`):**
  - Recognized `79.3 GiB` ECC 80 GB GPUs accurately and skipped the host-RAM `G_cur` cap when `G_cur` is GPU-resident.
- **Engram `ple_cache` budget & chunked fetches (PR `#69`, thanks [`@adrienbrault`](https://github.com/adrienbrault), `fitq/convert/families/deepseek_v41.py`):**
  - Honored explicit `max_bytes` / `PLE_CACHE_BYTES` (disabling cache cleanly when `<= 0`), chunked large Engram FP32 fetches to cap transient RAM spikes, and sorted/deduplicated `fetch_miss` row indices so `MADV_WILLNEED` stays effective.
- **Row-wise deterministic sparse-attention gather backward (PR `#72`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser), `fitq/convert/families/deepseek_v41.py`):**
  - Added `_RowGatherFn` avoiding head-dim-expanded deterministic `gather_backward`, preserving native FP32/FP64 accumulation (only upcasting FP16/BF16 to FP32).
- **Deferred unshared 3D expert stand-ins & spill/carry page-cache eviction (PR `#73`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser), `fitq/budget/fisher_sens.py`, `sens_fast.py`, `probe_math.py`, `fisher_hout.py`, `sens_chunk.py`):**
  - Deferred unshared 3D expert stand-in construction past layer backward and evicted carry/spill pages via `POSIX_FADV_DONTNEED`, keeping deferred stand-in outputs on CPU when clean experts were originally CPU-offloaded and staged onto GPU, excluding deferred experts from dense `standin_cache_cpu` sizing, and gating per-layer `empty_cache()` strictly on deferred runs.
- **Faster budget DP solver (PR `#75`, thanks [`@linson007`](https://github.com/linson007), `fitq/budget/solver.py`):**
  - Reused DP buffers and skipped unreachable budget ranges for identical allocations with lower overhead.

## [2.0.1] — 2026-12-26

> **Binary format unchanged:** Every checkpoint created by `2.0.1` conforms to `FORMAT.md` v2.0 (`+0 B` storage overhead, `+0` inference/runtime overhead, 100% compatible with existing FITQ 2.0 readers and serving engines).

### Converter Quality Improvements (`+0 B`, Default-ON)
- **Activation-weighted output-energy row scales (`fitq/convert/trellis.py`, `expert_batch.py`, `rounding_fast.py`):**
  - After FP32 `s_row` refit, scales each matrix's row scales by `gamma_H = clamp(sqrt(tr(W H W^T) / tr(Q H Q^T)), 1.0, 1.50)` to undo least-squares amplitude shrinkage in calibration activation space `H` while avoiding overshoot on anisotropic high-bit/dense projections. Preserves exact `0`-bit parity across serial, batched two-sided, batched one-sided, and 3D block-diagonal row-sharded dense paths (`FITQ_ENERGY_PRESERVE_SROW=0` opt-out).
- **Shrink-direction KL pricing in sensitivity (`fitq/budget/fisher_math.py`, `fisher_sens.py`, `looped_hybrid_sens.py`):**
  - Captures coherent layer-output scale sensitivity `K_l = 0.5 * E[<g, y_layer>^2]` for free inside the existing 1-Backward-Pass Fisher pass (zero extra passes) and projects code curves via the exact combined orthogonal curve `D_l(w) = F_noise * m + K_l * (1 - sqrt(1 - m))^2` when energy-preserving row scales are active (or `F_noise * m(1 - m) + max(K_l, F_noise) * m^2` when `FITQ_ENERGY_PRESERVE_SROW=0`), propagated through both standard and looped-hybrid sensitivity (`FITQ_SHRINK_KL_PRICING=0` opt-out).

### New Models & CLI / Unified-Memory Reliability
- **`Ling-3.3-flash` (`bailing_moe_v3_vl`) support (PR `#64`, thanks [`@tpurtell`](https://github.com/tpurtell)):** Adds `BailingCSAIndexer` sparse indexer, absorbed `w_kc`/`w_vc` MLA weights, list `layer_group_size`, optional MTP, and declarative `kv_bytes_per_token` while preserving full `Ling-3.2-flash` compatibility.
- **Pre-download CLI sizing target validation (PR `#57`, thanks [`@linson007`](https://github.com/linson007)):** Validates `--bpw` / `--target-gb` sizing flags before downloading remote Hugging Face checkpoints.
- **Unified-memory (`128 GiB` GB10 / DGX Spark) huge-layer auto-sizing & sensitivity ergonomics (Issues `#58`–`#63`, thanks [`@jeff-defuser`](https://github.com/jeff-defuser)):**
  - `#63`: Accounts for shared unified-memory pool (`2×` huge-layer expert footprint), defaults PLE hoist `off`, read-cache drop `on`, stand-in cache `0`, `chunk_rows <= 16`, `bwd_bs = 2`, and `offload_expert_chunk = 24` on `<= 140 GiB` unified-memory huge-layer runs (honoring explicit overrides).
  - `#60`: Adds `--scratch-dir` (plus `--act-spill-dir` / `FITQ_ACT_SPILL_DIR` and `--hout-carry-dir` / `FITQ_HOUT_CARRY_DIR`) so ephemeral `.act_spill` and `.fisher_hout_carry` scratch can reside on local NVMe separately from `--out`.
  - `#61`: Aligns single-node `fisher_sens` / `fisher_hout` checkpoint resume signatures to content hashes (`model_sha256`, `text_sha256`, `rows_sha256`) so multi-day runs can migrate cleanly across storage tiers.
  - `#58`, `#59`, `#62`: Reports global total chunk counts (`5/16`) on resumed runs, includes triggering linear module names in `fisher_hout` spike-clamp warnings, and emits a startup warning on Linux when huge-layer paths sit on FUSE/SSHFS.
- **Multi-GPU striped base-Gram reduction determinism (`fitq/convert/runtime/capshard.py`):** Persists the requested stripe target (`req_stripes`) in `meta.json` alongside `n_stripes` so all workers always compute identical stripe boundaries even when `_triu_stripe_plan` produces fewer stripes than requested.
- **CPU-only CI reliability:** Fixes `11` pre-existing `torch+cpu` unit test failures so GitHub Actions `FITQ CPU Checks` passes cleanly on CPU-only runners.

## [2.0.0] — 2026-12-24

### FITQ 2.0 Format & Conformance (`FORMAT.md`, `check_spec_20.py`, `reader2/`, `vectors_v2/`)
- **Standard sharded Hugging Face `safetensors` container (`version = 2`):** Replaces the custom binary container with standard `model-0000k-of-0000n.safetensors` + `model.safetensors.index.json` + compact canonical `fitq_manifest.json` (plus a small `quantization_config` pointer in `config.json`), `input_major` (`[K/16, N/16]`) tile order, `256`-byte header/tensor alignment and `16 KiB` shard padding for zero-copy `mmap`, layout-invariant `weights_sha256`, and `--shard-gb auto` (`4 GiB` shards on `> 8 GiB` checkpoints; `--shard-gb 0` for single-file `model.safetensors`).
- **Unified 15-code `fq0p5`–`fq6` trellis ladder (`0.50–6.00 bpw` + `plain8` / `int8row` / `packedrow` / `exact` / `signs`):** Pure 32-bit integer LUT-free decoders (`V16`/`V8`/`V4`) with unconditional FP32 linear `s_row` row scales, block-128 dynamic `A8` activation quantization (`meta.a8_block_size = 128`), and universal multi-node tensor-parallel compatibility by default (`--single-node` opt-in for 1-GPU non-TP deployments).
- **Standalone conformance & reference reader:** Normative C99 reference decoder (`check_spec_20.py`, `19` vectors + signed-`i8` + block-128 `A8` + `--plant-fault` RED control) and independent Python + NumPy reader (`reader2/fitq_read.py`, `vectors_v2/EXPECTED.json`). Legacy FITQ 1.0 (`.fitq` container v1) is archived separately.

### Converter Speed, Allocation, Personalization & Healing
- **Fused FITQ 2.0 CUDA / ROCm HIP / Apple Metal encoders:** Fused `V16`/`V8`/`V4` CUDA trellis kernels (`fitq2_v16_fused.cu`, `fitq2_v8_fused.cu`, `fitq2_v4_fused.cu`, `fitq2_viterbi.cu`, `0` register spills, `compute-sanitizer` `0/0/0`), Blackwell `sm_120`/`sm_121` accelerated `fq0p5`–`fq1p5` search kernels, ROCm/HIP Wave32 support, and Apple Silicon Metal (`MPS`) support, paired with overlapped CPU-BLAS FP64 Cholesky prefetching for `1/64`-FP64 consumer/workstation GPUs, Triton lower-triangle SYRK, fused CUDA two-sided LDLQ wavefront rounding, and cross-layer multi-GPU pipelining (`--starts 1` default; advanced `--starts 2|4`).
- **Default-ON fused sensitivity + `H_out` & `--personalize` `H_out` blending:** Accumulates two-sided `H_out` inside the 1-Backward-Pass Fisher pass (eliminating the separate `H_out` backward pass for standard, `--fast-conversion`, and `--personalize` runs) with deterministic multi-GPU row sharding, `/dev/shm`-aware preflight & stream staging, headroom-scaled `--low-disk-noresume` writer waves, path-free plan signatures, and `FITQ_READ_THREADS` reader parallelism.
- **25+ dedicated model families & effort-only chat templates:** Native support for `DeepSeek-V4.1-Flash` / `V4-Pro`, `Hy4-Flash` / `Hy4-VL`, `Inkling-2`, `GLM-5` / `GLM-5.4` (`glm_loop`), `Ergo`, `ERNIE-5.5-Flash`, `Kimi-K3`, `Kolibri-1`, `Ling-3`, `MiMo-v2`, `MiniMax-M3`, `Mistral-Large-4`, `Muse-Glimmer` / `Muse-Spark`, `Nanbeige4.3-33B`, `Qwen3.5` / `Qwen3.8` / `Qwen4`, `Step-5`, and generic Hugging Face CausalLM models — with automatic off/lowest-effort chat-template controls (`no_think` / `none` / `low`) for effort-only reasoning templates.
- **Canonical `final_bpw` & streamlined 9-command CLI + official `SKILL.md`:** Unified `fitq convert` (`fitq quantize` alias), `fitq plan`, `fitq probe`, `fitq collect`, `fitq heal`, `fitq verify`, `fitq eval`, `fitq eval-compare`, and `fitq drafter` with tiered `--help` / `--help-all`, consistent nominal text-decoder `final_bpw` stored in `fitq_manifest.json`, and strictly `batch_size=1` deterministic `fitq eval` with default-ON teacher reference caching.
- **Personalized quantization (`fitq collect` + `--personalize FILE`):** Interactive session collector supporting Claude, Codex, Antigravity, Pi, OhMyPi, and OpenCode with automatic secret redaction, project balancing, and Reserve-Floor allocation + 25% blended calibration.
- **Opt-in `+0 B` post-quantization healing (`fitq heal` / `fitq convert --heal`):** Tunes native FITQ 2.0 FP32 `s_row` scales via forward KL distillation against the original BF16 model (single-GPU and CPU-staged multi-GPU, auto VRAM offload for 24 GB cards, general safety guard, and byte-exact reversible `--revert` sidecar).
- **Updated v5 default calibration & held-out evaluation corpora:** Bundled offline 7-domain `default_calib.jsonl.gz` (`3,211` records) and strictly disjoint `default_eval.jsonl.gz` (`288` records, dual-pass `4K + 16K` default and `--full` mode) using unpacked single-document rows across ingest and evaluation.
- **Removed `fitq self-calib`:** Dropped the synthetic self-generation subcommand in favor of the vetted offline v5 7-domain corpus, custom `--calib`, and real-session `--personalize` (`fitq collect`).
- **Community contributions (`v2.0.0`):** Thanks to [`@tpurtell`](https://github.com/tpurtell) (Blackwell `sm_120`/`sm_121` search kernels, 11+ model family plugins, multi-machine sensitivity sharding, Hy4 `no_think` template fix, unified-memory sizing, `FITQ_READ_THREADS` in sensitivity/`H_out`), [`@0xSandberg`](https://github.com/0xSandberg) (deterministic online `ExpertTap`, disk-aware `H_out` chunking, path-free plan signatures, `FITQ_READ_THREADS`, Windows `reader2`, THP preflight), [`@MiaAI-Lab`](https://github.com/MiaAI-Lab) (`KM_V=512` `V4` kernel, batched `H_out` rows, ungated MoE `ExpertTap`, `:2x` effort resolution), [`@jeberly`](https://github.com/jeberly) (remote encoding & CUDA/MPS optimizations), and [`@usmanliaqat97`](https://github.com/usmanliaqat97) (ROCm hardening, `--hout-segment`, `--max-hours`).

## [1.0.5] — 2026-12-13

> **Binary format unchanged:** Every `.fitq` checkpoint created by `1.0.5` conforms to frozen `FORMAT.md` v1.0 and is 100% compatible with existing FITQ decoders, `fitq verify`, and serving engines.

### Performance & Memory Fixes
- **Sensitivity sweep `_AttnMemo` VRAM release (`fitq/budget/auto_sensitivity.py`, PR `#31`, thanks [`@0xSandberg`](https://github.com/0xSandberg)):**
  - Clears `attn_memo = None` right after `del layer_mod` in all five sensitivity sweep loops so previous-layer attention/MLP/MoE weights are released before the next layer is built (eliminating ~27 GiB of redundant retained VRAM on large MoE sweeps and preventing spurious `--offload-experts auto` host-RAM OOMs). Zero numerical change.
- **Blackwell `sm_120` / `sm_121` accelerated fused SyAv `t2` & `t3` encoding (`fitq/convert/enc/syav_fused.cu`, PR `#32`, supersedes `#29`, thanks [`@tpurtell`](https://github.com/tpurtell)):**
  - Adds a 320-thread 3-block/SM zero-ring `t2 keep=2048` states-only kernel on `sm_120`/`sm_121` with a conservative `dp4a` integer-bound pre-filter, exact FP32 scoring, exact tie-break fixup, and automatic retry fallback (plus the 5120-entry hit buffer for other `t2 keep=2048` calls), alongside warp-distributed small parent groups for `t3 keep=128`.
  - Dispatch on `sm_80` and other architectures is unchanged; `0`-bit exact parity verified against `pmfast32` on both unmodified `sm_80` and forced-`sm12x` paths, with `0` warnings across `sm_80`/`sm_120`/`sm_121` and `0 B` spills across all `syav_fused_kern`/`syav_retry_kern` kernels and every hot `t2` fast-path stage (`prepare`, `eval_hits`, `dedup_smem`, `select_beam`, `flush_err4m_2x`) on `sm_120`/`sm_121`.
- **Batched FP64 Cholesky inverse across lockstep jobs (`fitq/convert/rounding.py`, `fitq/convert/twosided.py`, PR `#33`, thanks [`@MiaAI-Lab`](https://github.com/MiaAI-Lab)):**
  - Adds memory-chunked `hinv_chol_batch()`, `precompute_ldlq_batch()`, and `precompute_twosided_in_batch()` to batch same-shape CUDA FP64 Hessian factorizations across lockstep jobs in `ldlq_multi()` and `ldlq2_multi()` (covering one-sided `H_in`, two-sided `H_in`, dense 2D `Hop`, and 3D block-diagonal `Hob` output factors).
  - Preserves scalar-identical dead-column zeroing (`masked_fill_`), per-matrix live-diagonal damping, column-major inner strides `(1, n)`, exact per-tensor `HessianError` reporting (no silent retry), wide-Hessian host-`Hop` placement, and logged OOM fallback to per-item `hinv_chol`.

### New Model Family & Heterogeneous Pipeline-Parallel Planning
- **Tencent Hy4-Flash model family (`hy_v4_flash`, PR `#15`, thanks [`@needmorevram`](https://github.com/needmorevram)):**
  - Ported Tencent Hy4-Flash (`fitq/format/models/hy_v4_flash.json`, `fitq/convert/families/hy_v4_flash.py`) onto the declarative `FamilyAdapter` contract (`RMSNormFP32`, `ThreadLocalSlot`, bounded `HostTableCache`, `--offload-experts`, `--expert-source mmap`, `shared_down_hout_from_dense` fix, `1,964 / 1,964` real HF checkpoint tensors classified cleanly).
  - Carried over generic bit-identical wide-Hessian memory guards (`expert_hidden_size` resume metadata, optional `build_dense_rounding_layer` hook, chunked FP64 `rotate_hessian` for `n >= 8192`, host-RAM `prepare_hout` for `m >= 24576`, and `wide_fp64_to_host` offload).
- **Asymmetric per-card `--vram` & Pipeline-Parallel (`PP`) stage planner (`fitq/budget/memory.py`, `fitq/plan.py`, `fitq/quantize.py`, Issue `#5`, idea by [`@caseylamm`](https://github.com/caseylamm)):**
  - Added comma-separated per-card `--vram` (e.g. `--vram 32G,24G` or `--vram 96G,64G,64G,64G,64G`) and `--parallel {tp,pp}` to `fitq plan` and `fitq quantize` (auto-selecting `pp` with `tp_safe=1` for comma-separated lists while keeping scalar `--vram` TP behavior 100% unchanged).
  - Added exact minimax DP `plan_pp_stages()` modeling Stage 0 embeddings/vision, final-stage `lm_head`/drafter, layer-proportional KV/state splits, per-card scratch + reserve, and `VLLM_PP_LAYER_PARTITION` output, refusing mismatched `--cards` or asymmetric `--parallel tp` loudly.

### Evaluation Diagnostics, Runtime Polish & Contributor Governance
- **Per-flip JSONL diagnostics (`fitq eval --dump-flips PATH`):** Opt-in flag emitting deterministic `(doc_id, pos)`-ordered JSONL records (`doc_id`, `domain`, `sub_domain`, `pos`, `teacher_p1`, `teacher_margin`, `quant_margin`, `kl`, `top1_id`, `quant_top1_id`) across single-GPU, dual-pass, and multi-GPU sharded evaluation (`0`-bit identical and zero overhead when omitted).
- **Automatic document-level calibration/eval overlap warning (`fitq/text/schema.py`, `fitq/text/ingest.py`, `fitq/convert/assembly.py`, `fitq/eval.py`):** Records compact 16-hex SHA-256 hashes of whitespace-normalized calibration documents (`calib_doc_hashes`) in `manifest.json` and `fitq_stats.json` (zero binary format change); `fitq eval` automatically cross-checks evaluated docs, sets `in_sample_warning=True`, records `calib_doc_overlap_count` / `calib_doc_overlap_domains`, and emits a loud stderr `WARNING` on any match.
- **Smarter `/dev/shm` vs. work-disk `clean_cache` selector (`fitq/convert/runtime/subprocess_orch.py`):** Prefers `/dev/shm` when `/dev/shm` has strictly more free space than the work filesystem and `>= 1.15×` estimated `clean_cache` bytes (respecting host/cgroup RAM headroom) instead of rejecting below `1.5×` and spilling onto a smaller SSD.
- **Contributor Evidence Bar, PR Template & CPU-only CI fix (`CONTRIBUTING.md`, `.github/pull_request_template.md`, `tests/_enc_guard.py`):** Documented clear 3-track PR evidence standards (Speed/Kernel, Quality/Algorithm, New Model Plugins) plus an *Already Tested & Disproved* guide, and guarded the 10 encoder-compilation tests so CPU-only CI runners without `nvcc` pass cleanly while GPU hosts still execute 100% of CUDA tests.

## [1.0.4] — 2026-12-12

> **Binary format unchanged:** Every `.fitq` checkpoint created by `1.0.4` conforms to frozen `FORMAT.md` v1.0 and is 100% compatible with existing FITQ decoders, `fitq verify`, and serving engines.

### Quality Improvements — Sensitivity Guardrails, Own-Model Calibration & `--pack-mode single-doc` Default
- **Scored-token-weighted sensitivity aggregation & active-token row scaling (`fitq/budget/auto_sensitivity.py`, `fitq/budget/probe_math.py`):**
  - Replaced unweighted per-row domain KL averaging with scored-token-weighted aggregation (`sum(kl_r * n_scored_r) / sum(n_scored_r)`), eliminating domain sensitivity blow-ups caused by short right-padded rows while reducing identically to the standard mean on equal-length rows.
  - Added automatic active-token-matched sensitivity row scaling (up to `64` rows, preferring rows with `>= 256` scored tokens) whenever `valid_mask.pt` (`single-doc` mode) has mean active fraction `< 0.90`, ensuring every domain receives full scored-token coverage.
- **Per-expert routed-energy outlier winsorization (`fitq/budget/automap.py`):** Caps extreme per-expert raw hit-energy spikes at `20.0 × nonzero_median` in `_compute_per_expert_routed_energy_weight`, preventing catastrophic single-expert outliers from hijacking layer bit budgets while preserving genuine high-importance experts (`98.05%` of `20,480` routed experts within `<= 0.5` bit and identical `3.1094` mean expert bits on public `v4` calibration).
- **Upgraded `fitq self-calib` corpus balancing (`fitq/text/self_calib.py`):**
  - Raised default `--external-anchor` from `0.20` to `0.35` with generic per-domain sub-domain water-filling so underrepresented sub-domains (`long_agentic_swe`, `multilingual_prose`, `chat_general`, `constraints`) receive balanced anchor coverage automatically.
  - Forces `thinking_mode="off"` on `multilingual` prompts (`0.0%` hidden English `<think>` leakage inside non-English replies) and caps thinking share on `chat_general` (`<= 15%`), while preserving balanced thinking on reasoning domains and keeping `--turns 1` as default.
- **Promoted `--pack-mode single-doc` to default on `fitq quantize`** (with `--pack-mode pack` retained as opt-in for faster runs) — zero cross-document seam contamination across sensitivity, `H_out`, and Hessian capture.
- **Verified end-to-end GPU A/B (`Qwen4-35B-A3B 3.20 bpw`, `fitq eval` `84` unseen docs / `201,036` scored tokens, `--kl-mask auto --activation a8`, `fitq verify` PASS):**
  - **Own-model `single-doc` (`1.0.4` default):** **`0.047027` Pooled KL** (**`-6.64%`** vs `1.0.3` `single-doc` `0.050370`, **`-4.07%`** vs `1.0.2` own-model `0.049024`, `95% CI [-8.01%, -0.15%]`, Wilcoxon `p = 5.34×10⁻⁴`, `56/84` docs improved, **`7/7` domains improved**), **`0.041016` Doc Macro KL** (**`-9.67%`** vs `1.0.2` own-model, virtual tie with public `v4` `0.040674`), **`ΔPPL = 0.021750`** (**`-11.8%` better** than public `v4` `0.024656`), and **`93.30%` Top-1** (beating public `v4` `93.26%`, `multilingual` `0.09130` vs `0.09185`, `structured` `0.02740` vs `0.02813`, and `code` `0.01564` vs `0.01572`).
  - **Head-to-head `single-doc` vs `pack` on `1.0.4` own-model calibration:** `single-doc` beat `pack` (`0.048001`) by **`-2.03%` Pooled KL**, **`-5.72%` Doc Macro KL** (`95% CI [-10.93%, -0.89%]`), `51/84` docs improved, `multilingual -9.00%` (`-14.00%` macro), `long_agentic_swe -22.31%`, and `row_kl_max 0.1578` vs `0.1874`.

### AMD ROCm / HIP Backend & Community Features
- **AMD ROCm / HIP quantization backend (PR `#22`, thanks [`@GGZ14`](https://github.com/GGZ14)):** Added ROCm/HIP toolchain detection (`ROCM_HOME`/`ROCM_PATH`/`hipcc`, `--offload-arch`, `HIP_VISIBLE_DEVICES`), ported `pm_viterbi.cu`, `pmfast32.cu`, and `pmsplit.cu` to 64-bit `WARP_MASK` & HIP `dp4a` helpers, filtered CUDA-only `>64 KiB` SMEM fused kernels cleanly on HIP via `runtime_kernels()`, and added compile-time (`#error`) + runtime Wave32 guards refusing unsupported CDNA Wave64 GPUs (`warpSize != 32`). NVIDIA CUDA paths remain 0-bit unchanged.
- **Role-specific width constraints (`--role-widths ROLE=CODES,...`, PR `#23`, thanks [`@GGZ14`](https://github.com/GGZ14)):** Constrain allowed FITQ codes per tensor role on `fitq plan` and `fitq quantize`, including explicit `lm_head` single-width pinning / loud refusal when `head_in_dp` is disabled.
- **Quantized host-table width selector (`--table {int8row,t4,t6,exact}`, PR `#24`, thanks [`@GGZ14`](https://github.com/GGZ14)):** Exposes host-side lookup table width control (`int8row` default recommended for quality).
- **Serving-faithful Tensor-Parallel A8 evaluation (`fitq eval --sim-tp N`, PR `#25`, thanks [`@GGZ14`](https://github.com/GGZ14)):** Simulates `TP=N` per-rank A8 activation quantization across sharded row-parallel projections (`sim_tp=1` 0-bit unchanged).
- **Sensitivity host RAM budgeting, RO `mmap`, & cyclic GC fixes (PR `#27`, thanks [`@GGZ14`](https://github.com/GGZ14)):** Dynamic per-shard PLE cache & stream RAM caps, read-only shared `mmap.ACCESS_READ` with bounded LRU in `_ReadOnlyCleanStore`, cyclic reference collection in `_free_mem` / `free_cuda_mem`, contiguous output-rotated stand-ins, **plus** `/dev/shm` tmpfs clean-cache byte subtraction (`_shm_dir_bytes`) so `anon + shmem` stays strictly bounded under cgroup limits even when `single-doc` scales sensitivity rows.
- **Conv1d seam masking, thinking controls, & opt-in auto context (cherry-picked from PR `#28`, thanks [`@radbrad86`](https://github.com/radbrad86)):** Generic config-key short-conv seam masking (`conv_seam_width`) on stitched rows, per-record `reasoning_effort`/`preserve_thinking` + `--preserve-thinking`, and generic sparse-attention window warning with opt-in `--seq-len auto` / `--sensitivity-max-tokens auto` (preserving explicit `2048` / `1024` defaults).
- **Verified release gate:** **`505 / 505`** full CPU+CUDA pytest pass (`0` failed, `4` Apple-MPS-only skipped on Linux), **`6 / 6`** fresh `nvcc` `sm_80` CUDA extension rebuilds + **`136 / 136`** GPU tests, **`19 / 19`** `FORMAT.md` spec vectors (+ `--plant-fault` RED), verified wheel (`157` files) & sdist (`248` files) builds, and `0` GPU errors across all runs.

## [1.0.3] — 2026-12-11

> **Binary format unchanged & 0-bit exact on default calibration:** Every `.fitq` checkpoint created by `1.0.3` conforms to frozen `FORMAT.md` v1.0 and is 100% compatible with existing FITQ decoders, `fitq verify`, and serving engines. Default calibration packing (`--pack-mode pack`) and 1-turn `fitq self-calib` (`--turns 1`) are preserved unchanged from `1.0.2`, so every speed, memory, disk, and evaluation optimization in `1.0.3` is **0-bit identical** to `1.0.2` on the same calibration input.

### Performance & Hardware Backends (0-Bit Exact)
- **Faster CUDA quantization across datacenter & consumer GPUs:** Fixed a `syav_fused` duplicate-overflow retry bug (`1.50×–5.65×` faster on `t2` tiles), added fused 1-sync row-major 16×16 LDLQ + direct decoded output (`out_dec`), lifted legacy `O(B)` batch chunking, and fixed `99 KiB` shared-memory occupancy on consumer GPUs (`RTX 3090/4090/5090`: `6.25×` less register spilling, `2×` higher SM occupancy).
  - **Consumer GPU (`RTX 3090`, `sm_86`, 0-bit exact):** **`1.82×–4.38×`** faster `t2`, **`1.24×–1.28×`** faster `t3p5`, and **`1.17×–1.19×`** faster `t4`/`t5`/`t6`.
  - **Real MoE layer (`Qwen3.8-Flash-Next` Layer 0):** **`1.32×`** faster full layer (`1.42×` faster MoE experts) with identical `model.fitq` SHA-256 across `210/210` records.
- **Native Apple Silicon Metal (MPS) encoder (PR `#12`, thanks [`@jeberly`](https://github.com/jeberly) / `bot.dev Labs`):** Added bit-exact Metal trellis encoder backend (`pip install -e ".[mps]"`) across all 7 codes (`t2..t6`) using safe IEEE-754 math, full workspace buffer release (`clear_workspace()`), and checked-in CUDA-golden state parity tests.

### Host RAM, VRAM, Disk & 16K Evaluation Efficiency
- **Automatic memory-mapped offloaded experts (`--expert-source auto|mmap|copy`, PR `#20`, thanks [`@0xSandberg`](https://github.com/0xSandberg)):** Enabled automatically on POSIX whenever routed experts are offloaded — eliminates per-process private RAM duplication (`-100%` private expert RSS, shifting offloaded experts to the shared OS page cache, verified 0-bit exact on real `Qwen4-35B-A3B` Layer 0).
- **`3.8×` lower sensitivity host RAM & zero clean-pass SSD wear:** Added wave-batched stream propagation with per-shard host-RAM wave sizing (`171+ GiB → 45.1 GiB` peak private RAM on 2-GPU `Qwen4-35B-A3B`, `0` SSD spill, `0` swap) plus multi-GPU row-sharded `--clean-only` with automatic `/dev/shm` staging (`44.3 GB → 0 GB` SSD writes, `0` leftover files) and accurate looped-model `/dev/shm` size estimation.
- **`6.1×` lower evaluation RAM & `16K` long-context fix:** Dropped redundant CPU `orig_cache`, sharded loop cache budgets across GPUs, added chunked-Q attention for eager/MLA families (`Inkling-2-Mini` 2-GPU `fitq eval` host RAM **`91.4 GiB → 15.01 GiB`**, `84/84` docs including all `12×16K` with `0` OOMs and **`2.40×` faster** wall time, 0-bit exact), and raised the adaptive `hout` host-RAM cap (`25% → 55%`).
- **16 GB consumer GPU conversion fixes (PRs `#13` & `#14`, thanks [`@needmorevram`](https://github.com/needmorevram)):** Automatic 16 GB sensitivity clamping, `--calib-bs`, wide FP64 host offload, and generic per-batch `int8row` embeddings.
- **Looped-model online Hessian accumulation & RAM-disk streams:** Earlier loop passes accumulate directly into packed symmetric FP64 Hessians and immediately drop raw pass spills; parity streams auto-route to `/dev/shm` when RAM headroom allows; upfront low-disk warning before Layer 0.

### Compatibility & Opt-In Calibration Enhancements
- **Compatibility bug fixes (PR `#21`, thanks [`@radbrad86`](https://github.com/radbrad86)):** Fixed `transformers >= 5.27` `indexer_mask` `block_topk` crash on Qwen4 and replaced invalid `'medium'` reasoning effort with `'high'` + `resolve_effort_map()`.
- **Opt-in single-document calibration packing (`--pack-mode single-doc`):** Available alongside the default `--pack-mode pack` for causal right-padded 1-doc/row packing (`0` stitched rows) with exact `valid_mask` enforcement across sensitivity, `H_out`, and Hessian capture.
- **Opt-in mixed 1-turn / 2-turn self-calibration (`fitq self-calib --turns 2`):** Available alongside the default `--turns 1` to leave long replies (`>= 1,600` tokens) single-turn while automatically extending shorter replies with domain-matched follow-ups or simulated tool observations, including 40 native-language follow-ups across all 10 bundled languages (`ar, zh, es, ja, fr, de, ru, ko, pt, hi`) and `< 32`-token stub rejection.

### User Experience Polish
- **Zero-flag smart defaults:** Auto `mmap` offloaded experts, dynamic per-shard wave-batched sensitivity, and automatic `/dev/shm` clean-cache staging.
- **5-line Pre-Flight Summary Card** before Stage 0 (model, estimated `.fitq` size, detected GPUs/RAM/disk, active modes, and upfront disk space check).
- **Friendly 1-line fast-kernel speedup tip** covering both `flash-linear-attention` and `causal-conv1d` via generic config-key detection (`conv_kernel`, `d_conv`, `linear_attn`, `gated_delta`, `mamba`, recurrent layer types, and short-conv masks).
- **Live rolling ETA + RAM/disk progress readout** during sensitivity, `hout`, and conversion stages, single-line per-process `expert-source mmap` logging, and clean `Ctrl-C` (`SIGINT`/`SIGTERM`) `/dev/shm` cleanup with a clear resume hint.

## [1.0.2] — 2026-12-11

> **Binary format unchanged:** Every `.fitq` checkpoint created by `1.0.2` conforms to frozen `FORMAT.md` v1.0 and is 100% compatible with existing FITQ decoders, `fitq verify`, and serving engines.

### Quality Improvements (`+0 B` same or smaller file size)
- **Floor-cancelling smooth 2-point FP32 sensitivity (`--sensitivity-mode 2pt-fp32`, now default):** Probes each unit at a low+high trellis pair (`t2p5`/`t5` on FP32 hidden states) and subtracts the shared perturbation noise floor so mixed-precision bit allocation measures true per-unit sensitivity rather than routing/numerical chaos floor. Uses consistent group-level unit shares before 2-point floor cancellation, eliminates noisy `kl_h / mh` slope fallbacks on inverted units (`0.0` below noise floor), and tightens cross-domain worst-case blend (`max_weight = 0.3`). Eliminates early-layer `t2` collapse while cutting `t2` tensor counts by up to `56–63%` at equal or smaller GPU footprint.
- **Unclamped per-expert bit allocation (`--allow-lowbit`):** Removed the obsolete per-expert width clamp so genuinely sensitive routed experts can take higher precision while quiet experts go lower, while preserving `beta=0.5` contrast dampening.
- **Assistant-only KL & `H_out` Fisher masking (`kl_mask.pt`) with `</think>`-aware chat windowing:** Calibration ingestion writes a token-aligned `kl_mask.pt` alongside `tokens.pt` (scoring assistant turns on chat documents, all tokens on raw prose/code, and `False` on `system`/`user`/`tool` prompts and `EOS` stitch separators), automatically windows long conversations into real assistant turns without jumping mid-`<think>`, and wires next-token-aligned masking into `auto_sensitivity`, `hout`, and `fitq eval` (`--kl-mask {auto,off}`, default `auto`).
- **Verified `v4` 7-domain calibration & evaluation corpora with 21-sub-domain stratification (now default):** Upgraded bundled `default_calib.jsonl.gz` (`6,947` docs), `default_eval.jsonl.gz` (`1,131` docs), and `self_calib_seeds.jsonl.gz` (`2,091` prompts) to 7 balanced domains (`agentic`, `chat`, `code`, `long_context`, `multilingual`, `stem`, `structured`) across `21` canonical sub-domains, with short-duplicate scrubbing, permanent cross-partition leak guards, and per-category sub-domain round-robin packing.
- **On-policy `fitq self-calib` upgrades:** Default thinking mix rebalanced to `0,0,50,50` (`low:50,off:50`), added `--max-think-chars 4800` with same-domain spare-seed backfill and `--resume`, and renamed volume presets to `--preset fast|standard|large` (`300`/`600`/`1200` prompts; legacy `max`/`moe` aliases preserved).
- **Standalone sparse-attention indexer protection (`plain8`):** Pins standalone `role == "indexer"` projections (`indexer.wq_b`, `indexer.wk` on `DeepSeek-V4.1` and `GLM-5.3-Flash`) to `plain8` so short-context (`<= 1K`) sensitivity never drops `> 2K` sparse token-selection weights to 4-bit, while preserving engine-grouped `attn_in` precedence on `Qwen4`.
- **Equal-or-smaller-byte end-to-end GPU proofs across all 3 architecture archetypes (default CLI vs shipped `1.0.1`, `--kl-mask auto`):**
  - **Hybrid DeltaNet MoE (`Qwen4-35B-A3B 3.20 bpw`, `-11.55 MB` smaller, `13.92 GiB` GPU weights):** **`-43.63%` lower Forward KL** on default `fitq eval` (`84` unseen docs: `72×4K + 12×16K`, `0.082501 → 0.046506`, **`84 / 84` docs improved, `0` regressed**, `p = 1.74×10⁻¹⁵`, Macro KL **`-45.65%`**, RevKL **`-44.44%`**, Top-1 `91.18% → 93.26%`, HC flips `424 → 178` `-58.0%`, `ΔPPL` `+2.25% → +0.82%` `-63.4%`, `7/7` domains improved by `-38.7%` to `-57.4%`), and **`-16.44%` lower KL** on held-out own-model responses (`6/6` domains improved, HC flips `177 → 139`).
  - **Looped Hybrid MoE (`Inkling-2-Mini 2.89 bpw`, `9.41 GiB` GPU weights):** **`-34.56%` lower Forward KL** on `72×4K` default `fitq eval` (`0.036901 → 0.024150`, **`68 / 72` docs improved**, `p = 1.16×10⁻¹⁰`, Macro KL `-31.80%`, RevKL `-32.13%`, Top-1 `94.60% → 96.05%`, `ΔPPL` `+2.03% → +0.71%` `-65.0%`, `6/6` domains improved: `agentic -47.1%`, `chat -41.3%`, `stem -39.7%`, `structured -38.4%`, `multilingual -33.5%`, `code -10.6%`).
  - **Dense (`Nanbeige4.3-33B 3.20 bpw`, `-1,920 B` smaller):** **`-2.51%` lower KL** (`0.091407 → 0.089115`), **`-11.0%` fewer HC flips** (`308 → 274`), and **`-58.6%` smaller `ΔPPL`** (`+1.19% → +0.49%`), with `0/6` domain regressions.

### Converter Speedups (`0`-bit Exact Parity Preserved)
- **`1.863×` faster end-to-end layer conversion (`-46.33%` wall time, `0`-bit identical `model.fitq` SHA-256 across `210/210` records on real `Qwen3.8-Flash-Next` Layer 0: `dense 1.622×`, `experts 1.918×`, `pack 1.835×`):**
  - **All 6 CUDA trellis encoders upgraded (`sm_80+`):**
    - Integrated and extended [`@tpurtell`](https://github.com/tpurtell)'s PR `#6` (`pmsplit_sm12x.cu`) to `sm_80+` (`K=512..2048`), fixing `sm_80` warp convergence and adding zero-sync async launch dispatch.
    - Added two new bit-exact fused 2-pass CUDA encoders: `pmsplit_q2_fused.cu` (`t3p5`) and `syav_fused.cu` (`t2`/`t2p5`/`t3`, zero-sync radix retry & fine M-tier bucketing).
    - Integrated [`@jeberly`](https://github.com/jeberly) (`bot.dev Labs`) PR `#18` bit-exact `pmfast32.cu` (`128`-thread 8-block/SM + fused `t3` expansion) and `pmsplit.cu` (compact `4544 B` `FixedSmem`, `384`-thread 3-block/SM gated to `99 KiB` GPUs, `O(1)` packed parent recovery), and resolved [`@0xSandberg`](https://github.com/0xSandberg)'s PR `#17` intra-warp shared-memory race in `pmfast32.cu`.
    - Added bit-exact Pass-1 `anc[K]` forward-propagation across `pmsplit`, `pmfast32`, and `pm_viterbi`.
  - **Outer-loop, two-sided LDLQ, and pipeline speedups:** Eliminated hidden per-block host syncs, added row-grouped wavefront LDLQ + batched `fit_group` + shared `precomputed_in`, code-sorted expert tap chunks, route caching, parallel prepack/hashing, fused dual-pass `fitq eval`, and `hout` PSD deferral + async save.
- **Fast sensitivity caching & zero-copy `mmap`:** Replaced the fixed `32 GiB` sensitivity stream RAM cap with dynamic cgroup-aware sizing (`60%` cap with `10 GiB/shard` headroom for looped models — cutting 4-GPU `Qwen4` sensitivity from `70+ min` SSD-bound thrashing to `33 min`), lifted conservative routing/VRAM-pin/looped caps with 30-second progress logs, and switched `clean_cache` reads to zero-copy `torch.from_file` `mmap` (eliminating multi-TB repeated `pread` copies).

### Evaluation & Multi-GPU Tooling
- **Unified 2-pass `4K + 16K` `fitq eval`:** Default preset runs `72 @ 4K + 12 @ 16K = 84` documents across all `7` domains and `21` sub-domains (with automatic Pass-2 OOM fallback, persisted OOM-halved batch size across layers, and `--no-long` opt-out); `--preset full` evaluates all `420` documents (`340 @ 4K + 80 @ 16K` = exact `20` documents per sub-domain). Legacy `--preset fast` removed.
- **Bit-exact multi-GPU `fitq eval --gpus auto|0,1,...`:** Row-shards evaluation across multiple GPUs with deterministic merge (`0.0` KL delta vs single-GPU reference under both `--kl-mask auto` and `--kl-mask off`).
- **21-sub-domain reporting & `fitq eval-compare`:** Per-domain and per-sub-domain KL, Reverse KL, Top-1 agreement, high-confidence flips, and perplexity diffs.

### Architecture, Memory, Disk & Reliability
- **Declarative `FamilyAdapter` plugin architecture:** Refactored all custom model families onto `ModelCapabilities` + `FamilyAdapter` ABC with shared `_common` helpers, eliminating hardcoded family branches from core orchestration and enforcing plugin boundaries via automated contract tests.
- **Memory & scratch-disk cleanup:**
  - Accounted for tap working-set buffers in `--offload-experts auto` (addressing [`@0xSandberg`](https://github.com/0xSandberg) Issue `#16`), automatically reclaimed per-layer FP64 Hessian shard binaries and post-merge `sensitivity/clean_cache/` (`15–42 GB`) + `shard_*` directories, and trimmed LDLQ `W.clone()` overhead.
  - Merged [`@0xSandberg`](https://github.com/0xSandberg)'s PRs `#9`, `#10`, and `#11` (trailing expert sub-chunk release, in-place `Rg`/Hessian blend, opt-in `gc.collect()` + tap-group memory logging).
  - Accounted for `H_out` Gram accumulators and FP64 PSD scratch in `--segment auto`, scaled sensitivity VRAM reserves proportionally to card size, prevented 512-expert VRAM OOMs, resolved nested Linux `/proc/self/cgroup` memory caps, and restored `torch.get_num_threads()` on `hout.main()` exit.
- **Pre-flight advisories & defensive fixes:** Added linear-attention backend (`flash-linear-attention` / `causal-conv1d`) pre-flight advisory and docs, guarded `hout.py` `_Rows.abort()` against partial-init `AttributeError` in `__del__`, extracted clean modular submodules (`runner.py`, `a8.py`, `solver.py`, `subprocess_orch.py`, `driver_workers.py`, `eval_text.py`, `eval_shards.py`), and added an anti-sprawl + hardening invariant test suite.
- **Verified release gate:** **`384 / 384`** certified GPU+CPU pytest tests + fresh **`97 / 97`** + **`34 / 34`** post-fix runs (`0` failed, `0` skipped), `19 / 19` `FORMAT.md` spec vectors (+ planted-fault RED), bit-exact 2-GPU `fitq eval` parity, `0`-bit exact `1.863×` real-layer conversion proof, isolated wheel/sdist build verification, and `0` GPU errors across all 3 gold conversions.

## [1.0.1] — 2026-12-08

> **Binary format unchanged:** Every `.fitq` checkpoint created by `1.0.1` conforms to frozen `FORMAT.md` v1.0 and is 100% compatible with existing FITQ decoders, `fitq verify`, and serving engines.

### Quality Improvements (`+0 B` same file size)
- **Shared `[D, D]` output Hessian (`H_out`) on routed MoE `down_proj`:** Reuses each layer's dense residual-stream output Hessian (rotated by each expert's output signs) to perform two-sided rounding on routed MoE `down_proj` weights with zero extra capture overhead and zero extra bytes.
- **L2-balanced per-expert allocation & adaptive routing coverage:** Replaced fixed `64`-row routing counts and L1 domain blending with an **adaptive streaming routing pass** (`--route-rows auto`) that scales automatically with expert count and stops once tail coverage (`<10`-hit fraction `<= 5%`) and expert rank stability (`Spearman >= 0.99`) converge, paired with per-hit routed output-perturbation energy (`routed_energy`), L2-normalized equal-domain voting, dampened contrast (`beta=0.5`), and a `t3` floor for `>= 3.0`-bit layers.
  - Full end-to-end `Qwen4-35B-A3B 3.20 bpw` (`48×2048` `A8`, `-2.00 MiB` smaller on GPU): **`-8.15%` lower KL** on built-in `default_eval` (`6/6` domains improved: `tools -19.8%`, `multilingual -10.7%`, `code -10.1%`, `chat -8.4%`; `ΔPPL` cut `-45.9%`) and **`-10.42%` lower KL** on held-out own-model replies (`-4` fewer high-confidence flips).
  - Full end-to-end `Inkling-2-Mini 2.89 bpw` (`48×2048` `A8`): **`-0.95%` lower Forward KL**, **`-4.00%` lower Reverse KL**, **`-15.55%` lower median-row KL**, and `+0.13 pp` Top-1 agreement.
- **Multi-turn `role: "tool"` self-calib seeds:** Fixed `load_prompt_seeds()` and added `96` multi-turn `role: "tool"` observation/recovery prompt prefixes (`1,296` total seeds, `0` template fallbacks).

### Converter Speed, Memory & Scalability
- **CUDA encoder & two-sided LDLQ speedups:** Incorporated and verified Apache-2.0 upstream contributions from [`mattbelli`](https://github.com/mattbelli/ds41-flash-3x80gb) (`-29–40%` `pmfast32.cu` register spills on `sm_80`/`sm_86`, `24/24` faster cells with bit-exact parity, `13.7–45.1×` faster `_diag_block_inv_3d`, `5.0–8.8×` faster `_blk_bmm_wavefront`).
- **Asymmetric trellis effort & tile batching:** Added `t6` to `MOE_KEEP_CODES`, decoupled `--bits` from `moe_keep`, locked optimal per-width beam effort, and grouped identical `CodeChoice` value tuples (`40×` fewer launches, bit-exact `2.01×` faster; up to `5.80×` faster uniform `t6` and `2.60×` faster mixed `5.00 bpw` MoE rounding).
- **Within-layer MoE expert streaming (`--offload-experts {auto,always,never}`):** Automatically streams routed expert chunks from host RAM when a single layer exceeds GPU VRAM (`-4.69 GiB` peak GPU VRAM on `Qwen3.8-Flash-Next` Layer 0 with `0` bit diffs / identical `model.fitq` SHA-256 and `0%` slowdown when layers fit in VRAM).
- **Shared packed block-FP GPU-LUT loader (`fitq/format/blockfp_gpu.py`):** Unified MXFP4, NVFP4, MXFP8, and 2D FP8 dequantization across `deepseek_v41`, `ergo`, `inkling2_small`, `glm5n`, and `arch.py` (`3.9×–7.5×` lower staged host RAM, `12.8×–25.0×` faster, bit-exact).
- **Opt-in `--embedding {int8row,exact}`:** Keeps `int8row` as the default while exposing `--embedding exact` on `fitq plan` and `fitq quantize` with exact byte and VRAM accounting.

### Bug Fixes & Robustness
- Fixed dense large-layer (`33B+`) two-sided VRAM OOM (`61.99 GiB` → `39.54 GiB` on real `Nanbeige4.3-33B` `L0`, `0` bit diffs), added exact FP64 CPU Cholesky fallback, and stopped `OutOfMemoryError` from being swallowed as `HessianError`.
- Fixed `syrk_gram` FP64 PSD guard for rank-deficient 4-stream hyper-connection layers (`0%` overhead on per-expert Gram loops).
- Fixed low-disk mode crash-resume signature matching (verified 3-way bit-identical `model.fitq` SHA-256 across uninterrupted, low-disk mode, and `SIGKILL`-resumed runs).
- Fixed `_apply_hx_layer` / `_bind_a8_experts` CPU/CUDA device alignment during low-VRAM `A8` evaluation on offloaded looped layers.
- Fixed 10 additional structural bugs across model families: FP8 indexed row-gather OOM & `eval.py` `ple_cache`, silent `_EngramHasher` fallback, all-zero dense linear crash, 6 missing TP sharding suffixes in `hadamard.py` (+ permanent all-15-model CI guard), silent FP32→BF16 truncation of `A_log`/`dt_bias`/`e_score_correction_bias`, Ergo BF16 transpose in `automap.inspect_model`, `plan` vs `quantize` `--quality max` fixed-width parity, `hout_run` auto segment chunking, and `mtp_fc` VRAM overcount.

### Packaging, Attribution & Docs
- Added Apache-2.0 [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff), and `MANIFEST.in` (verified inside both wheel and sdist in clean isolated venvs).
- Synced `README.md` and `docs/CONVERTING.md` with all current CLI flags and defaults.
- Verified `262` pytest tests (`0` failed, `0` skipped), `19/19` `FORMAT.md` spec vectors (+ planted-fault RED), `3/3` golden `.fitq` files, and `sm_80`/`sm_86`/`sm_89`/`sm_90` `nvcc` compilation (`12/12` pass).

## [1.0.0] — 2026-12-06

- Initial public release of frozen FITQ v1.0 specification (`FORMAT.md`), C99 reference decoder, independent Python/NumPy reader (`reader2/`), 19 normative test vectors, and the `fitq` CLI (`plan`, `quantize`, `self-calib`, `verify`, `eval`, `eval-compare`, `drafter`).
