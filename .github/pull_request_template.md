## Summary
<!-- Briefly describe what this PR changes and why. -->

## PR Track (check all that apply)
- [ ] **Track 1 — Speed, Memory & Kernel**
- [ ] **Track 2 — Quality, Algorithm & Default-Changing**
- [ ] **Track 3 — New Model Architecture Plugin**
- [ ] **Bug Fix / Docs / Tooling**

## Evidence & Verification
<!-- Fill in the section(s) matching your track; see CONTRIBUTING.md for full details. -->

### Track 1 (Speed / Memory / Kernel)
- **0-bit exact parity:** <!-- e.g. torch.equal / max_abs == 0.0 on N > 0 tiles vs reference, or identical fitq_manifest.json / weights_sha256 -->
- **Real hardware measurement:** <!-- GPU model, toolkit, paired interleaved A/B wall-time ratio (not <1% noise) -->
- **Multi-arch safety:** <!-- CUDA sm_80+/sm_120/sm_121, consumer 99 KiB SMEM, ROCm/HIP Wave32, Apple MPS -->

### Track 2 (Quality / Algorithm / Defaults)
- **Controlled 1-variable A/B:** <!-- Same or smaller GPU weight bytes (<= +0 B) and equal calibration token count -->
- **Zero-leak verification:** <!-- Confirmed 0 exact + passage/n-gram overlap against fitq/text/default_eval.jsonl.gz -->
- **Paired `fitq eval` + `fitq eval-compare` receipt:** <!-- FwdKL (pooled & macro, 95% CI, Wilcoxon p), RevKL, Top-1, HC flips, ΔPPL, + OOD check (e.g. WikiText-2) -->
- **Cross-architecture check (for default changes):** <!-- Dense + MoE results -->

### Track 3 (New Model Plugin)
- **Plugin footprint:** <!-- 1-2 files under fitq/format/models/ and fitq/convert/families/, zero core edits -->
- **Real checkpoint coverage:** <!-- `fitq plan --model <MODEL>` = 0 unknown tensors (state header-only vs full conversion) -->
- **Contract tests:** <!-- `test_arch_plugin_contract.py` + `test_architecture_invariants.py` PASS -->
- **Checkpoint receipt (if converted):** <!-- `fitq verify` PASS + `fitq eval` summary -->

## Checklist
- [ ] Reviewed **Already Tested & Disproved** in `CONTRIBUTING.md`
- [ ] No silent fallbacks (invalid inputs / NaN / mismatched options fail loudly)
- [ ] Included unit test(s) with at least one planted-fault control
- [ ] `python3 check_spec_20.py` & `--plant-fault` verified (if format/decoder touched)
- [ ] `pytest` passes cleanly (state exact pass/skip counts and hardware used)
- [ ] FITQ 2.0 binary compatibility preserved (`fitq_manifest.json` + sharded safetensors layout)
