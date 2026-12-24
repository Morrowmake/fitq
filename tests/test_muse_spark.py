# SPDX-License-Identifier: Apache-2.0
"""CPU parity and streamed calibration on a two-layer Muse Spark text checkpoint."""
import hashlib
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from fitq.convert.families import load_arch
from fitq.convert.roles import UnknownRole


@pytest.fixture
def spark(tmp_path):
    from transformers.models.muse_spark.configuration_muse_spark import MuseSparkConfig
    from transformers.models.muse_spark.modeling_muse_spark import MuseSparkTextModel

    root = tmp_path / "spark"
    cfg = MuseSparkConfig(audio_config={"out_hidden_size": 128}, text_config=dict(
        hidden_size=128, vocab_size=256, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        head_dim=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        sliding_window=5, layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0], num_local_experts=4, num_experts_per_tok=2,
        moe_hidden_size=64, moe_intermediate_size=128, routed_scaling_factor=1.3,
        output_multiplier=0.7, final_logit_softcapping=2.0, tie_word_embeddings=False,
    ))
    cfg.save_pretrained(root)
    cfg.text_config._attn_implementation = "sdpa"
    cfg.text_config._experts_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(203)
        ref = MuseSparkTextModel(cfg.text_config).eval().requires_grad_(False)
        for layer in ref.layers:
            layer.mlp.gate.e_score_correction_bias.uniform_(-0.02, 0.02)
            layer.mlp.experts.post_expert_norm.weight.normal_(std=0.1)
        tensors = {"model.language_model." + k: v for k, v in ref.state_dict().items()}
        tensors["lm_head.weight"] = torch.randn(256, 128) * 0.1
        ids = torch.randint(1, 256, (2, 12))
    save_file(tensors, root / "model.safetensors")
    return root, ref, ids


def test_spark_forward_and_backward(spark):
    from fitq.budget.automap import inspect_model

    root, ref, ids = spark
    arch = load_arch(root, device="cpu", dtype=torch.float32)
    assert arch.st.name == "muse_spark"
    assert not arch.st.caps.supports_twosided_experts
    assert arch.st.classify("model.audio_tower.proj.weight") == ("exact_misc", "exact")
    assert arch.st.classify("model.vision_projection.weight") == ("vision", "exact")
    with pytest.raises(UnknownRole):
        arch.st.classify("model.language_model.layers.0.mlp.unknown.weight")
    units = inspect_model(root)["units"]
    assert sum(u.numel for u in units if u.role == "experts") == 2 * 4 * 3 * 64 * 128

    x = arch.embed(ids).requires_grad_()
    y = ref.embed_tokens(ids).requires_grad_()
    torch.testing.assert_close(x, y)
    h = x
    for i in range(2):
        h = arch.run_layer(arch.build_layer(i), i, h)
    logits = arch.logits(arch.final(h), arch.head_weight())
    expected = ref(inputs_embeds=y, use_cache=False).last_hidden_state
    expected = 2 * torch.tanh((expected @ arch.head_weight().T) * 0.7 / 2)
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)
    probe = torch.randn(logits.shape, generator=torch.Generator().manual_seed(82))
    (dx,) = torch.autograd.grad(logits, x, probe)
    (dy,) = torch.autograd.grad(expected, y, probe)
    torch.testing.assert_close(dx, dy, rtol=1e-4, atol=1e-5)


def test_spark_calibration(spark, tmp_path):
    from fitq.budget import fisher_sens
    from fitq.convert import hout

    root, _, ids = spark
    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(ids, calib / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    meta = {"rows": 2, "seq_len": 12, "ids_sha256": sha}
    (calib / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": "spark", "base_rows": 2,
        "rows": 2, "seq_len": 12, "files": {"tokens.pt": meta},
    }))
    res = fisher_sens.run_fisher_sensitivity(
        root, calib, tmp_path / "sens", device="cpu", max_rows=2, max_tokens=12, n_probes=2,
    )
    units = res["document"]["units"]
    assert units and all(math.isfinite(float(v)) for c in units.values() for v in c.values())
    arch = load_arch(root, device="cpu", dtype=torch.float32)
    hout.build(arch, ids, tmp_path / "hout", seed=0, text=dict(meta, text_id="spark"),
               experts="off", log=lambda *_: None)
    assert (tmp_path / "hout" / "manifest.json").is_file()


def test_spark_router_bias_only_selects(spark):
    root, _, ids = spark
    arch = load_arch(root, device="cpu", dtype=torch.bfloat16)
    router = arch.build_layer(0).mlp.gate
    assert router.weight.dtype == router.e_score_correction_bias.dtype == torch.float32
    router.e_score_correction_bias.copy_(torch.tensor([0.0, 0.0, 1.0, 0.0]))
    # Equal logits give expert 2 priority by bias, then expert 0 by stable tie-break.
    _, weights, indices = router(arch.embed(ids[:1, :1]) * 0)
    assert indices.tolist() == [[2, 0]]
    torch.testing.assert_close(weights, torch.tensor([[0.65, 0.65]]))
