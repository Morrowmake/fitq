---
name: New Model Support
about: Request support for a new Hugging Face model architecture or variant
title: "[Model]: "
labels: enhancement
---

## Model Details
- **Hugging Face Repo ID:** <!-- e.g. org/model-name -->
- **`model_type` in `config.json`:** <!-- paste `architectures` and `model_type` -->
- **Source weight dtype:** <!-- e.g. BF16, FP8, MXFP4, NVFP4 -->
- **Special architecture features:** <!-- e.g. MoE router formula, DeltaNet / linear attention, shared experts, vision tower, MTP, looped layers -->

## `fitq plan` Output
```bash
fitq plan <MODEL>
```
```text
# Paste output (especially any unknown/unclassified tensor names)
```

## Contributing
- [ ] I am interested in submitting a 1–2 file plugin PR (see `CONTRIBUTING.md`)
