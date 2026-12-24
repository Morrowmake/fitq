# SPDX-License-Identifier: Apache-2.0
"""Resource plans must count auxiliary state saved beside streamed hidden activations."""
import json

import pytest

from fitq.budget import memory
from fitq.convert import settings


@pytest.mark.parametrize("streams, slots, expected", [(1, 0, 1), (1, 2048, 2), (4, 2048, 5), (4, 2049, 6)])
def test_extra_carry_width(streams, slots, expected):
    doc = json.loads((settings.DIR / "llama.json").read_text())
    doc["architecture"]["carry_stream"] = {"extra_width": "3 * get('slots', 0)"}
    st = settings.ModelSettings(doc)
    cfg = dict(hidden_size=6144, hc_mult=streams, slots=slots)
    spec = settings.compute_carry_spec(cfg, st, 78)
    assert spec.hc_mult == streams
    assert spec.carry_mult == expected
    assert not spec.has_history

    args = dict(hidden_size=6144, seq_len=2048, hc_mult=streams, carry_mult=spec.carry_mult)
    scratch = memory.hout_scratch_per_row_bytes(**args, n_apps=78, segment=2, safety_margin=1)
    assert scratch == (39 + 3) * 2048 * 6144 * expected * 2
    estimates = memory.estimate_conversion_resources(
        **args, n_layers=78, is_moe=False, max_layer_params=1, max_linear_dim=6144,
        calib_rows=256, hout_dense_matrix_bytes=0,
    )
    assert estimates["estimated_hout_disk_gb"] == round(81 * 2048 * 6144 * expected * 2 * 256 * 1.25 / 1e9, 1)
    with pytest.raises(settings.SettingsError, match="extra_width"):
        settings.compute_carry_spec(dict(cfg, slots=-1), st, 78)
