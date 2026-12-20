# Third-Party Data Notices — FITQ Default Corpora (v5)

The bundled FITQ default corpora described by `default_corpora_manifest.json` consist of:

- **`default_calib.jsonl.gz` (v5):** `3,211` records across 7 equal-weight domains
  (`agentic`: 491, `chat`: 472, `code`: 550, `multilingual`: 802, `raw_anchor`: 123,
  `stem`: 161, `structured`: 612).
- **`default_eval.jsonl.gz` (v5):** `288` held-out records across 7 equal-weight domains
  (`agentic`: 50, `chat`: 36, `code`: 49, `multilingual`: 58, `raw_anchor`: 10,
  `stem`: 24, `structured`: 61; including 22 long-context records in `long_agentic_swe`,
  `long_code_trees`, and `long_papers_qa`).
- **`self_calib_seeds.jsonl.gz` (v4):** `2,091` user-prompt seeds across 7 domains
  (`agentic`: 298, `chat`: 299, `code`: 299, `long_context`: 300, `multilingual`: 296,
  `stem`: 299, `structured`: 300).

These partitions consist primarily of **third-party permissively licensed open datasets**
(and open-model responses grounded in permissive upstream seeds), plus `296` original
Morrowmake records (`Apache-2.0`: `281` v5 synthetic records + `15` v4 safety/boundary
seed prompts). Third-party datasets remain governed by their original upstream licenses
listed below.

## Modifications Notice

All records were subsampled or derived from the verified permissive upstream datasets below,
filtered to an explicit SPDX whitelist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-2-Clause`,
`BSD-3-Clause`, `ISC`, `CC0-1.0`, `Unlicense`, `Public Domain`, `CC-BY-4.0`, `CC-BY-3.0`,
`ODC-BY-1.0`), deduplicated across partitions, screened against public benchmarks
(`HumanEval`, `MBPP`, `LiveCodeBench`, `SWE-bench Verified`, `Multi-SWE-bench`, `BFCL`,
`GSM8K-test`), and normalized into native OpenAI `tools`/`tool_calls`/`role:"tool"` JSONL
(or raw prose for `raw_anchor`).

## License Breakdown by Partition

- **`default_calib.jsonl.gz` (3,211 records):** `Apache-2.0` (1,737), `MIT` (738),
  `CC-BY-4.0` (390), `Public Domain` (201), `BSD-3-Clause` (80), `BSD-2-Clause` (35),
  `CC-BY-3.0` (19), `MIT-0` (4), `ISC` (3), `CC0-1.0` (2), `Unlicense` (2).
- **`default_eval.jsonl.gz` (288 records):** `Apache-2.0` (169), `MIT` (48),
  `CC-BY-4.0` (45), `CC0-1.0` (10), `Public Domain` (8), `BSD-3-Clause` (4),
  `ISC` (2), `BSD-2-Clause` (1), `CC-BY-3.0` (1).

## Required Attribution Notices

- **FineWeb-Edu and AllenAI IF Multi-Constraints (ODC-BY 1.0):** `self_calib_seeds.jsonl.gz`
  contains information from
  [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
  and [allenai/IF_multi_constraints_upto5](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5),
  made available under [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) and
  (for FineWeb-Edu) subject to the
  [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use).
- **CC BY 4.0 Datasets:** Contains subsampled, grounded, and normalized records from
  `Jackrong/Agent-SWE-Traces-Qwen3.8-Flash`, `Karasumikura/Ying-K1-SFT-Chinese-NonThink-102K`,
  `argilla/apigen-function-calling`, `common-pile/arxiv_papers_filtered`,
  `common-pile/doab_filtered`, `common-pile/libretexts_filtered`,
  `common-pile/peS2o_filtered`, `common-pile/pubmed_filtered`, `nebius/SWE-rebench-V2`,
  `nvidia/HelpSteer3`, `nvidia/Nemotron-Post-Training-Dataset-v1`,
  `nvidia/Nemotron-SFT-Agentic-v2`, `nvidia/OpenScience`, and `nvidia/When2Call`, licensed
  under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **CC BY 3.0 Datasets:** Contains subsampled, grounded, and normalized records from
  `common-pile/arxiv_papers_filtered` and `common-pile/doab_filtered` subsets licensed
  under [Creative Commons Attribution 3.0 Unported (CC BY 3.0)](https://creativecommons.org/licenses/by/3.0/).

## Complete Source Dataset Provenance (All 3 Partitions Combined: 5,590 Records)

Records generated from open models grounded in a third-party dataset seed are attributed
below to their upstream seed dataset under the governing upstream SPDX license.

| Upstream Source | Domains | Verified SPDX License(s) | Calib (v5) | Eval (v5) | Seeds (v4) | Total | URL |
|---|---|---|---:|---:|---:|---:|---|
| `AI-MO/NuminaMath-CoT` | stem | Apache-2.0 | 0 | 0 | 99 | 99 | https://huggingface.co/datasets/AI-MO/NuminaMath-CoT |
| `AdaMLLab/smolkalam-arabic-conversational-sft` | multilingual | Apache-2.0 | 0 | 0 | 42 | 42 | https://huggingface.co/datasets/AdaMLLab/smolkalam-arabic-conversational-sft |
| `Agent-Ark/Toucan-1.5M` | agentic | Apache-2.0 | 0 | 0 | 65 | 65 | https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M |
| `CohereLabs/aya_dataset` | multilingual | Apache-2.0 | 34 | 0 | 14 | 48 | https://huggingface.co/datasets/CohereLabs/aya_dataset |
| `Debargha/leetcode-rust-lean` | code, stem | MIT | 42 | 0 | 0 | 42 | https://huggingface.co/datasets/Debargha/leetcode-rust-lean |
| `HuggingFaceFW/fineweb-edu` | long_context | ODC-BY-1.0 | 0 | 0 | 45 | 45 | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |
| `HuggingFaceTB/smoltalk` | agentic, chat | Apache-2.0 | 72 | 0 | 217 | 289 | https://huggingface.co/datasets/HuggingFaceTB/smoltalk |
| `Jackrong/Agent-SWE-Traces-Qwen3.8-Flash` | agentic | CC-BY-4.0 | 0 | 22 | 0 | 22 | https://huggingface.co/datasets/Jackrong/Agent-SWE-Traces-Qwen3.8-Flash |
| `Karasumikura/Ying-K1-SFT-Chinese-NonThink-102K` | multilingual | CC-BY-4.0 | 142 | 0 | 0 | 142 | https://huggingface.co/datasets/Karasumikura/Ying-K1-SFT-Chinese-NonThink-102K |
| `Lego-X/LegoReview-Traj` | agentic | Apache-2.0 | 56 | 0 | 0 | 56 | https://huggingface.co/datasets/Lego-X/LegoReview-Traj |
| `LipengCS/Table-GPT` | structured | MIT | 0 | 0 | 67 | 67 | https://huggingface.co/datasets/LipengCS/Table-GPT |
| `LiquidAI/grounded-qa` | chat | Apache-2.0 | 150 | 0 | 0 | 150 | https://huggingface.co/datasets/LiquidAI/grounded-qa |
| `LiquidAI/phone-assistant-tools` | agentic, multilingual | Apache-2.0 | 347 | 0 | 0 | 347 | https://huggingface.co/datasets/LiquidAI/phone-assistant-tools |
| `LiquidAI/structured-extraction` | multilingual, structured | Apache-2.0 | 180 | 0 | 0 | 180 | https://huggingface.co/datasets/LiquidAI/structured-extraction |
| `NousResearch/hermes-function-calling-v1` | agentic, structured | Apache-2.0 | 0 | 0 | 120 | 120 | https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 |
| `PleIAs/synth-ethics` | chat | Apache-2.0 | 0 | 6 | 0 | 6 | https://huggingface.co/datasets/PleIAs/synth-ethics |
| `SWE-at-Scale/SWE-at-Scale-Trajectories` | agentic | Apache-2.0 | 160 | 0 | 0 | 160 | https://huggingface.co/datasets/SWE-at-Scale/SWE-at-Scale-Trajectories |
| `SZLHOLDINGS/lean-math-sft-v2` | stem | Apache-2.0 | 5 | 0 | 0 | 5 | https://huggingface.co/datasets/SZLHOLDINGS/lean-math-sft-v2 |
| `SalutefaceAAC/instruction-following-constraints` | chat | Apache-2.0 | 0 | 8 | 0 | 8 | https://huggingface.co/datasets/SalutefaceAAC/instruction-following-constraints |
| `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K` | multilingual | Apache-2.0 | 161 | 0 | 0 | 161 | https://huggingface.co/datasets/Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K |
| `ai-and/termgrade-bandcentral-gemma4-31b-bash` | agentic | Apache-2.0 | 87 | 10 | 0 | 97 | https://huggingface.co/datasets/ai-and/termgrade-bandcentral-gemma4-31b-bash |
| `alfredplpl/japanese-magpie-sft-100k` | multilingual | CC0-1.0 | 0 | 10 | 0 | 10 | https://huggingface.co/datasets/alfredplpl/japanese-magpie-sft-100k |
| `allenai/IF_multi_constraints_upto5` | chat | ODC-BY-1.0 | 0 | 0 | 25 | 25 | https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5 |
| `apoidea/financial-statement-table-html` | multilingual, structured | MIT | 53 | 0 | 0 | 53 | https://huggingface.co/datasets/apoidea/financial-statement-table-html |
| `argilla/apigen-function-calling` | agentic | CC-BY-4.0 | 0 | 0 | 15 | 15 | https://huggingface.co/datasets/argilla/apigen-function-calling |
| `bigcode/commitpackft` | code, structured | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, ISC, MIT, Unlicense | 303 | 0 | 0 | 303 | https://huggingface.co/datasets/bigcode/commitpackft |
| `bigcode/the-stack-smol-xl` | code, long_context, structured | Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT, Unlicense | 173 | 0 | 64 | 237 | https://huggingface.co/datasets/bigcode/the-stack-smol-xl |
| `cassanof/CodeEditSearch` | code | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, ISC, MIT, Unlicense | 0 | 34 | 135 | 169 | https://huggingface.co/datasets/cassanof/CodeEditSearch |
| `common-pile/arxiv_papers_filtered` | long_context, raw_anchor, stem | CC-BY-3.0, CC-BY-4.0, CC0-1.0, Public Domain | 38 | 0 | 42 | 80 | https://huggingface.co/datasets/common-pile/arxiv_papers_filtered |
| `common-pile/caselaw_access_project` | chat, raw_anchor | Public Domain | 73 | 0 | 0 | 73 | https://huggingface.co/datasets/common-pile/caselaw_access_project |
| `common-pile/doab_filtered` | raw_anchor, stem | CC-BY-3.0, CC-BY-4.0 | 0 | 24 | 0 | 24 | https://huggingface.co/datasets/common-pile/doab_filtered |
| `common-pile/github_archive_filtered` | chat | Apache-2.0, MIT | 0 | 6 | 0 | 6 | https://huggingface.co/datasets/common-pile/github_archive_filtered |
| `common-pile/libretexts_filtered` | raw_anchor, stem | CC-BY-4.0 | 95 | 0 | 0 | 95 | https://huggingface.co/datasets/common-pile/libretexts_filtered |
| `common-pile/peS2o_filtered` | long_context | CC-BY-4.0 | 0 | 0 | 28 | 28 | https://huggingface.co/datasets/common-pile/peS2o_filtered |
| `common-pile/project_gutenberg_filtered` | chat, raw_anchor | Public Domain | 33 | 8 | 0 | 41 | https://huggingface.co/datasets/common-pile/project_gutenberg_filtered |
| `common-pile/pubmed_filtered` | long_context, raw_anchor, stem | CC-BY-4.0 | 65 | 0 | 35 | 100 | https://huggingface.co/datasets/common-pile/pubmed_filtered |
| `common-pile/python_enhancement_proposals` | chat, raw_anchor | Public Domain | 82 | 0 | 0 | 82 | https://huggingface.co/datasets/common-pile/python_enhancement_proposals |
| `common-pile/stackv2_edu_filtered` | code, long_context | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, MIT, Unlicense | 0 | 6 | 99 | 105 | https://huggingface.co/datasets/common-pile/stackv2_edu_filtered |
| `deepmind/narrativeqa` | chat, long_context | Apache-2.0 | 70 | 0 | 45 | 115 | https://huggingface.co/datasets/deepmind/narrativeqa |
| `gretelai/synthetic_text_to_sql` | structured | Apache-2.0 | 0 | 0 | 70 | 70 | https://huggingface.co/datasets/gretelai/synthetic_text_to_sql |
| `m-a-p/CodeFeedback-Filtered-Instruction` | code | Apache-2.0 | 0 | 0 | 84 | 84 | https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction |
| `morrowmake/original-safety-boundary-v4` | chat | Apache-2.0 | 0 | 0 | 15 | 15 | Original Morrowmake (`Apache-2.0`) |
| `morrowmake/original-v5-synthetic` | agentic, chat, code, multilingual, stem, structured | Apache-2.0 | 168 | 113 | 0 | 281 | Original Morrowmake (`Apache-2.0`) |
| `nebius/SWE-rebench-V2` | agentic, code | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, ISC, MIT, MIT-0 | 220 | 0 | 75 | 295 | https://huggingface.co/datasets/nebius/SWE-rebench-V2 |
| `nvidia/HelpSteer3` | chat, code, multilingual | CC-BY-4.0 | 83 | 0 | 380 | 463 | https://huggingface.co/datasets/nvidia/HelpSteer3 |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | agentic, stem | CC-BY-4.0 | 0 | 0 | 60 | 60 | https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1 |
| `nvidia/Nemotron-SFT-Agentic-v2` | agentic | CC-BY-4.0 | 0 | 0 | 70 | 70 | https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2 |
| `nvidia/OpenScience` | stem | CC-BY-4.0 | 0 | 0 | 80 | 80 | https://huggingface.co/datasets/nvidia/OpenScience |
| `nvidia/When2Call` | agentic | CC-BY-4.0 | 0 | 0 | 20 | 20 | https://huggingface.co/datasets/nvidia/When2Call |
| `open-r1/OpenR1-Math-220k` | stem | Apache-2.0 | 0 | 0 | 80 | 80 | https://huggingface.co/datasets/open-r1/OpenR1-Math-220k |
| `openeurollm/EuroMultiSynth-Instruct` | multilingual | Apache-2.0 | 30 | 0 | 0 | 30 | https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct |
| `tasksource/procedural-extraction` | structured | MIT | 0 | 18 | 0 | 18 | https://huggingface.co/datasets/tasksource/procedural-extraction |
| `tasksource/synthetic-extraction` | structured | Apache-2.0 | 0 | 23 | 0 | 23 | https://huggingface.co/datasets/tasksource/synthetic-extraction |
| `trl-lab/SQaLe-2-text-to-SQL-Queries` | structured | MIT | 289 | 0 | 0 | 289 | https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries |
