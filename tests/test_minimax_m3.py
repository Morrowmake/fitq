# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from fitq.convert.families import load_arch
from fitq.convert.settings import for_model, UnknownRole


def _toy(path):
    hf = pytest.importorskip("transformers.models.minimax_m3_vl.modeling_minimax_m3_vl")
    tc = dict(hidden_size=64, intermediate_size=32, shared_intermediate_size=32, dense_intermediate_size=96,
              vocab_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              head_dim=16, partial_rotary_factor=0.5, rope_theta=10000000, num_local_experts=4,
              num_experts_per_tok=2, moe_layer_freq=[0, 1], routed_scaling_factor=2.,
              sparse_attention_config=dict(sparse_attention_freq=[0, 1], sparse_num_index_heads=2,
                                           sparse_index_dim=16, sparse_block_size=4, sparse_topk_blocks=2))
    (path / "config.json").write_text(json.dumps({"model_type": "minimax_m3_vl", "text_config": tc}))
    cfg = hf.MiniMaxM3VLTextConfig(**tc)
    cfg._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(318)
        ref = hf.MiniMaxM3VLForCausalLM(cfg).eval()
        ref.model.layers[1].mlp.gate.e_score_correction_bias.uniform_(-.03, .03)
    tensors = {}
    for name, t in ref.state_dict().items():
        name = name.replace("self_attn.indexer.", "self_attn.index_").replace("layers.1.mlp.", "layers.1.block_sparse_moe.")
        name = "language_model." + name.replace("gate.e_score_correction_bias", "e_score_correction_bias")
        if ".experts." in name:
            stem, proj = name.rsplit(".", 1)
            for i, expert in enumerate(t):
                parts = {"w2": expert} if proj == "down_proj" else dict(zip(("w1", "w3"), expert.chunk(2)))
                for key, part in parts.items():
                    tensors[f"{stem}.{i}.{key}.weight"] = part.clone()
        elif name.endswith(".gate_up_proj.weight"):
            stem = name.removesuffix(".gate_up_proj.weight")
            gate, up = t.chunk(2)
            tensors[f"{stem}.gate_proj.weight"] = gate.clone()
            tensors[f"{stem}.up_proj.weight"] = up.clone()
        else:
            tensors[name] = t
    save_file(tensors, path / "model.safetensors")
    return ref, torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(5))


def test_decoder(tmp_path):
    ref, ids = _toy(tmp_path)
    st = for_model(tmp_path)
    assert st.name == "minimax_m3"
    with pytest.raises(UnknownRole):
        st.classify("language_model.model.layers.0.self_attn.invalid.weight")
    arch = load_arch(tmp_path, device="cpu", dtype=torch.float32)
    layers = [arch.build_layer(i) for i in range(2)]

    def run(x):
        for i, layer in enumerate(layers):
            x = arch.run_layer(layer, i, x)
        return arch.logits(arch.final(x), arch.head_weight())

    x = arch.embed(ids).requires_grad_()
    y = run(x)
    inp = ref.model.embed_tokens(ids).detach().requires_grad_()
    expected = ref(inputs_embeds=inp, use_cache=False).logits
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(torch.autograd.grad(y.square().mean(), x)[0],
                               torch.autograd.grad(expected.square().mean(), inp)[0])
    with torch.no_grad():
        layers[1].block_sparse_moe.experts.down_proj.zero_()
        assert (run(x) - expected).abs().max() > 1e-5


def test_calibration(tmp_path):
    from fitq.budget import fisher_sens
    from fitq.convert import hout

    _, ids = _toy(tmp_path)
    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(ids, calib / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    text = dict(text_id=sha[:12], rows=2, seq_len=12, ids_sha256=sha)
    (calib / "manifest.json").write_text(json.dumps({
        **text, "format": "fitq-calib-ingest/1", "base_rows": 2, "files": {"tokens.pt": text}
    }))
    result = fisher_sens.run_fisher_sensitivity(tmp_path, calib, tmp_path / "sens", device="cpu",
                                                max_rows=2, max_tokens=12, n_probes=2)
    units = result["document"]["units"]
    assert units and all(math.isfinite(float(v)) for c in units.values() for v in c.values())
    arch = load_arch(tmp_path, device="cpu", dtype=torch.float32)
    hout.build(arch, ids, tmp_path / "hout", seed=0, text=text, experts="off", log=lambda *_: None)
    assert (tmp_path / "hout/manifest.json").is_file()


def test_nvfp4_source(tmp_path):
    from fitq.convert.ckpt import Checkpoint
    from fitq.format.blockfp import BlockFPError, normalize_packed_nvfp4

    cfg = {"quantization_config": {"moe_quant_format": "nvfp4-pack-quantized"}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    raw = {
        "w.weight_packed": torch.full((16, 8), 0xC2, dtype=torch.uint8),
        "w.weight_scale": torch.full((16, 1), 2.).to(torch.float8_e4m3fn),
        "w.weight_global_scale": torch.tensor(4.),
        "w.input_global_scale": torch.tensor(32.),
    }
    path = tmp_path / "model.safetensors"
    save_file(raw, path)
    ck = Checkpoint(tmp_path)
    assert list(ck.map) == ["w.weight"]
    torch.testing.assert_close(ck.get("w.weight"), torch.tensor([.5, -1.]).repeat(16, 8))
    ck.close()
    headers = {"w.weight_packed": {"dtype": "U8", "shape": [16, 8]}}
    normalize_packed_nvfp4(headers, {"quantization_config": {"format": "mxfp4-pack-quantized"}})
    assert "w.weight_packed" in headers
    with pytest.raises(BlockFPError, match="E4M3"):
        normalize_packed_nvfp4(headers, cfg)
    for value in (0., -1., math.nan, math.inf):
        save_file({**raw, "w.weight_global_scale": torch.tensor(value)}, path)
        with pytest.raises(BlockFPError, match="weight_global_scale"):
            Checkpoint(tmp_path)
