# Changelog

All notable changes to the `fitq` converter and tooling are documented here.
The **FITQ binary format (`FORMAT.md` v1.0)** remains frozen and 100% backward-compatible across all `1.0.x` releases.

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
- Fixed `--low-disk` crash-resume signature matching (verified 3-way bit-identical `model.fitq` SHA-256 across uninterrupted, `--low-disk`, and `SIGKILL`-resumed runs).
- Fixed `_apply_hx_layer` / `_bind_a8_experts` CPU/CUDA device alignment during low-VRAM `A8` evaluation on offloaded looped layers.
- Fixed 10 additional structural bugs across model families: FP8 indexed row-gather OOM & `eval.py` `ple_cache`, silent `_EngramHasher` fallback, all-zero dense linear crash, 6 missing TP sharding suffixes in `hadamard.py` (+ permanent all-15-model CI guard), silent FP32→BF16 truncation of `A_log`/`dt_bias`/`e_score_correction_bias`, Ergo BF16 transpose in `automap.inspect_model`, `plan` vs `quantize` `--quality max` fixed-width parity, `hout_run` auto segment chunking, and `mtp_fc` VRAM overcount.

### Packaging, Attribution & Docs
- Added Apache-2.0 [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff), and `MANIFEST.in` (verified inside both wheel and sdist in clean isolated venvs).
- Synced `README.md` and `docs/CONVERTING.md` with all current CLI flags and defaults.
- Verified `262` pytest tests (`0` failed, `0` skipped), `19/19` `FORMAT.md` spec vectors (+ planted-fault RED), `3/3` golden `.fitq` files, and `sm_80`/`sm_86`/`sm_89`/`sm_90` `nvcc` compilation (`12/12` pass).

## [1.0.0] — 2026-12-06

- Initial public release of frozen FITQ v1.0 specification (`FORMAT.md`), C99 reference decoder, independent Python/NumPy reader (`reader2/`), 19 normative test vectors, and the `fitq` CLI (`plan`, `quantize`, `self-calib`, `verify`, `eval`, `eval-compare`, `drafter`).
