# Third-Party Data Notices — FITQ Default Corpora (v5)

The bundled FITQ default corpora described by `default_corpora_manifest.json` consist of:

- **`default_calib.jsonl.gz` (v5):** `3,211` records across 7 equal-weight domains (`agentic`: 491, `chat`: 472, `code`: 550, `multilingual`: 802, `raw_anchor`: 123, `stem`: 161, `structured`: 612).
- **`default_eval.jsonl.gz` (v5):** `288` held-out records across 7 equal-weight domains (`agentic`: 50, `chat`: 36, `code`: 49, `multilingual`: 58, `raw_anchor`: 10, `stem`: 24, `structured`: 61; including 22 long-context records in `long_agentic_swe`, `long_code_trees`, and `long_papers_qa`).
- **`self_calib_seeds.jsonl.gz` (v5):** `2,340` user-prompt seeds (`2,100` `self_calib_v5` + `240` held-out `self_eval_v5`) across 6 equal-weight interactive v5 domains (`agentic`: 390, `chat`: 390, `code`: 390, `multilingual`: 390, `stem`: 390, `structured`: 390; with long-context prompts folded into their natural domains and `raw_anchor` supplied via external anchor blending).

These partitions consist primarily of **third-party permissively licensed open datasets** (and open-model responses grounded in permissive upstream seeds), plus original Morrowmake records (`Apache-2.0`). Third-party datasets remain governed by their original upstream licenses listed below.

## Modifications Notice

All records were subsampled or derived from the verified permissive upstream datasets below, filtered to an explicit commercial-permissive SPDX allowlist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `CC0-1.0`, `Unlicense`, `Public Domain`, `CC-BY-4.0`, `CC-BY-3.0`), deduplicated across all partitions (`0` cross-partition prompt or 150-char shingle overlaps), screened against public benchmarks (`HumanEval`, `MBPP`, `LiveCodeBench`, `SWE-bench Verified`, `Multi-SWE-bench`, `BFCL`, `GSM8K-test`), and normalized into native OpenAI `tools`/`tool_calls`/`role:"tool"` JSONL (or raw prose for `raw_anchor`).

## License Breakdown by Partition

- **`default_calib.jsonl.gz` (3,211 records):** `Apache-2.0` (1,737), `MIT` (738), `CC-BY-4.0` (390), `Public Domain` (201), `BSD-3-Clause` (80), `BSD-2-Clause` (35), `CC-BY-3.0` (19), `MIT-0` (4), `ISC` (3), `CC0-1.0` (2), `Unlicense` (2).
- **`default_eval.jsonl.gz` (288 records):** `Apache-2.0` (169), `MIT` (48), `CC-BY-4.0` (45), `CC0-1.0` (10), `Public Domain` (8), `BSD-3-Clause` (4), `ISC` (2), `BSD-2-Clause` (1), `CC-BY-3.0` (1).
- **`self_calib_seeds.jsonl.gz` (2,340 records):** `Apache-2.0` (1,177), `CC-BY-4.0` (514), `MIT` (496), `CC-BY-3.0` (67), `BSD-3-Clause` (41), `Public Domain` (17), `BSD-2-Clause` (14), `CC0-1.0` (8), `ISC` (4), `Unlicense` (2).

## Required Attribution Notices

- **CC BY 4.0 Datasets:** Contains subsampled, grounded, and normalized records from `Jackrong/Agent-SWE-Traces-Qwen3.8-Flash`, `Karasumikura/Ying-K1-SFT-Chinese-NonThink-102K`, `argilla/apigen-function-calling`, `common-pile/arxiv_papers_filtered`, `common-pile/doab_filtered`, `common-pile/github_archive_filtered`, `common-pile/libretexts_filtered`, `common-pile/peS2o_filtered`, `common-pile/pubmed_filtered`, `nebius/SWE-rebench-V2`, `nvidia/HelpSteer3`, `nvidia/Nemotron-Post-Training-Dataset-v1`, `nvidia/Nemotron-SFT-Agentic-v2`, `nvidia/OpenScience`, `nvidia/When2Call`, licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **CC BY 3.0 Datasets:** Contains subsampled, grounded, and normalized records from `common-pile/arxiv_papers_filtered`, `common-pile/doab_filtered`, `common-pile/libretexts_filtered`, licensed under [Creative Commons Attribution 3.0 Unported (CC BY 3.0)](https://creativecommons.org/licenses/by/3.0/).

## Complete Source Dataset Provenance (All 3 Partitions Combined: 5,839 Records)

Records generated from open models grounded in a third-party dataset seed are attributed below to their upstream seed dataset under the governing upstream SPDX license.

| Upstream Source | Domains | Verified SPDX License(s) | Calib (v5) | Eval (v5) | Seeds (v5) | Total | URL |
|---|---|---|---:|---:|---:|---:|---|
| `AI-MO/NuminaMath-CoT` | stem | Apache-2.0 | 0 | 0 | 29 | 29 | https://huggingface.co/datasets/AI-MO/NuminaMath-CoT |
| `Agent-Ark/Toucan-1.5M` | agentic | Apache-2.0 | 0 | 0 | 62 | 62 | https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M |
| `CohereLabs/aya_dataset` | multilingual | Apache-2.0 | 34 | 0 | 116 | 150 | https://huggingface.co/datasets/CohereLabs/aya_dataset |
| `Debargha/leetcode-rust-lean` | code, stem | MIT | 42 | 0 | 75 | 117 | https://huggingface.co/datasets/Debargha/leetcode-rust-lean |
| `HuggingFaceTB/smoltalk` | agentic, chat | Apache-2.0 | 72 | 0 | 111 | 183 | https://huggingface.co/datasets/HuggingFaceTB/smoltalk |
| `Jackrong/Agent-SWE-Traces-Qwen3.8-Flash` | agentic | CC-BY-4.0 | 0 | 22 | 0 | 22 | https://huggingface.co/datasets/Jackrong/Agent-SWE-Traces-Qwen3.8-Flash |
| `Karasumikura/Ying-K1-SFT-Chinese-NonThink-102K` | multilingual | CC-BY-4.0 | 142 | 0 | 35 | 177 | https://huggingface.co/datasets/Karasumikura/Ying-K1-SFT-Chinese-NonThink-102K |
| `Lego-X/LegoReview-Traj` | agentic | Apache-2.0 | 56 | 0 | 0 | 56 | https://huggingface.co/datasets/Lego-X/LegoReview-Traj |
| `LipengCS/Table-GPT` | structured | MIT | 0 | 0 | 24 | 24 | https://huggingface.co/datasets/LipengCS/Table-GPT |
| `LiquidAI/grounded-qa` | chat | Apache-2.0 | 150 | 0 | 142 | 292 | https://huggingface.co/datasets/LiquidAI/grounded-qa |
| `LiquidAI/phone-assistant-tools` | agentic, multilingual | Apache-2.0 | 347 | 0 | 164 | 511 | https://huggingface.co/datasets/LiquidAI/phone-assistant-tools |
| `LiquidAI/structured-extraction` | multilingual, structured | Apache-2.0 | 180 | 0 | 75 | 255 | https://huggingface.co/datasets/LiquidAI/structured-extraction |
| `NousResearch/hermes-function-calling-v1` | agentic, structured | Apache-2.0 | 0 | 0 | 21 | 21 | https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 |
| `PleIAs/synth-ethics` | chat | Apache-2.0 | 0 | 6 | 8 | 14 | https://huggingface.co/datasets/PleIAs/synth-ethics |
| `SWE-at-Scale/SWE-at-Scale-Trajectories` | agentic | Apache-2.0 | 160 | 0 | 0 | 160 | https://huggingface.co/datasets/SWE-at-Scale/SWE-at-Scale-Trajectories |
| `SZLHOLDINGS/lean-math-sft-v2` | stem | Apache-2.0 | 5 | 0 | 15 | 20 | https://huggingface.co/datasets/SZLHOLDINGS/lean-math-sft-v2 |
| `SalutefaceAAC/instruction-following-constraints` | chat | Apache-2.0 | 0 | 8 | 43 | 51 | https://huggingface.co/datasets/SalutefaceAAC/instruction-following-constraints |
| `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K` | multilingual | Apache-2.0 | 161 | 0 | 31 | 192 | https://huggingface.co/datasets/Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K |
| `ai-and/termgrade-bandcentral-gemma4-31b-bash` | agentic | Apache-2.0 | 87 | 10 | 0 | 97 | https://huggingface.co/datasets/ai-and/termgrade-bandcentral-gemma4-31b-bash |
| `alfredplpl/japanese-magpie-sft-100k` | multilingual | CC0-1.0 | 0 | 10 | 4 | 14 | https://huggingface.co/datasets/alfredplpl/japanese-magpie-sft-100k |
| `apoidea/financial-statement-table-html` | multilingual, structured | MIT | 53 | 0 | 30 | 83 | https://huggingface.co/datasets/apoidea/financial-statement-table-html |
| `argilla/apigen-function-calling` | agentic | CC-BY-4.0 | 0 | 0 | 15 | 15 | https://huggingface.co/datasets/argilla/apigen-function-calling |
| `bigcode/commitpackft` | code, structured | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, ISC, MIT, Unlicense | 303 | 0 | 141 | 444 | https://huggingface.co/datasets/bigcode/commitpackft |
| `bigcode/the-stack-smol-xl` | code, structured | Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT, Unlicense | 173 | 0 | 24 | 197 | https://huggingface.co/datasets/bigcode/the-stack-smol-xl |
| `cassanof/CodeEditSearch` | code | Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, MIT | 0 | 34 | 30 | 64 | https://huggingface.co/datasets/cassanof/CodeEditSearch |
| `common-pile/arxiv_papers_filtered` | raw_anchor, stem | CC-BY-3.0, CC-BY-4.0, CC0-1.0, Public Domain | 38 | 0 | 42 | 80 | https://huggingface.co/datasets/common-pile/arxiv_papers_filtered |
| `common-pile/caselaw_access_project` | chat, raw_anchor | Public Domain | 73 | 0 | 0 | 73 | https://huggingface.co/datasets/common-pile/caselaw_access_project |
| `common-pile/doab_filtered` | raw_anchor, stem | CC-BY-3.0, CC-BY-4.0 | 0 | 24 | 0 | 24 | https://huggingface.co/datasets/common-pile/doab_filtered |
| `common-pile/github_archive_filtered` | chat | Apache-2.0, CC-BY-4.0, MIT | 0 | 6 | 8 | 14 | https://huggingface.co/datasets/common-pile/github_archive_filtered |
| `common-pile/libretexts_filtered` | raw_anchor, stem | CC-BY-3.0, CC-BY-4.0 | 95 | 0 | 56 | 151 | https://huggingface.co/datasets/common-pile/libretexts_filtered |
| `common-pile/peS2o_filtered` | stem | CC-BY-4.0 | 0 | 0 | 14 | 14 | https://huggingface.co/datasets/common-pile/peS2o_filtered |
| `common-pile/project_gutenberg_filtered` | chat, raw_anchor | Public Domain | 33 | 8 | 0 | 41 | https://huggingface.co/datasets/common-pile/project_gutenberg_filtered |
| `common-pile/pubmed_filtered` | raw_anchor, stem | CC-BY-4.0 | 65 | 0 | 54 | 119 | https://huggingface.co/datasets/common-pile/pubmed_filtered |
| `common-pile/python_enhancement_proposals` | chat, raw_anchor | Public Domain | 82 | 0 | 0 | 82 | https://huggingface.co/datasets/common-pile/python_enhancement_proposals |
| `common-pile/stackv2_edu_filtered` | code | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, MIT | 0 | 6 | 50 | 56 | https://huggingface.co/datasets/common-pile/stackv2_edu_filtered |
| `deepmind/narrativeqa` | chat | Apache-2.0 | 70 | 0 | 55 | 125 | https://huggingface.co/datasets/deepmind/narrativeqa |
| `gretelai/synthetic_text_to_sql` | structured | Apache-2.0 | 0 | 0 | 25 | 25 | https://huggingface.co/datasets/gretelai/synthetic_text_to_sql |
| `m-a-p/CodeFeedback-Filtered-Instruction` | code | Apache-2.0 | 0 | 0 | 29 | 29 | https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction |
| `nebius/SWE-rebench-V2` | agentic, code | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, CC0-1.0, ISC, MIT, MIT-0 | 220 | 0 | 227 | 447 | https://huggingface.co/datasets/nebius/SWE-rebench-V2 |
| `nvidia/HelpSteer3` | chat, code, multilingual | CC-BY-4.0 | 83 | 0 | 110 | 193 | https://huggingface.co/datasets/nvidia/HelpSteer3 |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | agentic, stem | CC-BY-4.0 | 0 | 0 | 50 | 50 | https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1 |
| `nvidia/Nemotron-SFT-Agentic-v2` | agentic | CC-BY-4.0 | 0 | 0 | 67 | 67 | https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2 |
| `nvidia/OpenScience` | stem | CC-BY-4.0 | 0 | 0 | 60 | 60 | https://huggingface.co/datasets/nvidia/OpenScience |
| `nvidia/When2Call` | agentic | CC-BY-4.0 | 0 | 0 | 19 | 19 | https://huggingface.co/datasets/nvidia/When2Call |
| `open-r1/OpenR1-Math-220k` | stem | Apache-2.0 | 0 | 0 | 27 | 27 | https://huggingface.co/datasets/open-r1/OpenR1-Math-220k |
| `openeurollm/EuroMultiSynth-Instruct` | multilingual | Apache-2.0 | 30 | 0 | 102 | 132 | https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct |
| `tasksource/procedural-extraction` | structured | MIT | 0 | 18 | 38 | 56 | https://huggingface.co/datasets/tasksource/procedural-extraction |
| `tasksource/synthetic-extraction` | structured | Apache-2.0 | 0 | 23 | 12 | 35 | https://huggingface.co/datasets/tasksource/synthetic-extraction |
| `trl-lab/SQaLe-2-text-to-SQL-Queries` | structured | MIT | 289 | 0 | 98 | 387 | https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries |
| `morrowmake (original)` | agentic, chat, code, multilingual, stem, structured | Apache-2.0 | 168 | 113 | 2 | 283 | Original (Morrowmake) |
