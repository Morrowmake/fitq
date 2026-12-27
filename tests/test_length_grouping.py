# SPDX-License-Identifier: Apache-2.0
"""Row identities through stratification, batching and shard-local execution."""
import json

from fitq.budget import fisher_sens
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


def test_session_ids_follow_selected_rows_across_shards(tmp_path):
    model = _make_tiny_qwen35_moe_dir(tmp_path / "model", D=32, V=64, E=4)
    text = _make_calib_dir(tmp_path / "cal", n_rows=6, seq_len=12, vocab=64)
    manifest = text / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc.update(row_categories=["b", "b", "b", "a", "a", "a"],
               row_doc_ids=["shared", 0, "unused", "shared", "a1", "unused"])
    manifest.write_text(json.dumps(doc))
    sessions = {}
    for shard in range(2):
        out = tmp_path / f"shard{shard}"
        fisher_sens.run_fisher_sensitivity(model, text, out, device="cpu", max_rows=4,
                                           max_tokens=12, n_probes=1, shard=f"{shard}/2")
        result = json.loads((out / f"shard_{shard}_of_2.json").read_text())
        sessions.update(zip(result["row_global_ids"], result["row_session_ids"], strict=True))
    # Round robin selects source rows 3, 0, 4, 1. The first two share one session.
    assert sessions == {0: "shared", 1: "shared", 2: "a1", 3: "0"}
