# SPDX-License-Identifier: Apache-2.0
"""Exercise Step-5 with native checkpoint names and an independent decoder calculation."""
import hashlib
import json
import math

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq.convert.families import load_arch
from fitq.convert.roles import UnknownRole


def _checkpoint(path):
    tc = dict(model_type="step5", num_hidden_layers=2, hidden_size=128, vocab_size=128,
              layer_types=["sliding_attention", "full_attention"], num_attention_heads=4,
              num_attention_groups=2, head_dim=32, partial_rotary_factors=[1, 0.5],
              sliding_window=3, rope_theta=[10000, 10000000], rms_norm_eps=1e-5,
              moe_layer_list=[1], moe_num_experts=4, moe_top_k=2, num_experts_per_tok=2,
              moe_router_scaling_factor=3., norm_expert_weight=True,
              intermediate_size=128, share_expert_dim=128, moe_intermediate_size=128,
              swiglu_limits=[0.7, 0.7], swiglu_limits_shared=[0.5, 0.5],
              sparse_config=dict(proxy_dim=32, region_block_size=2, topk=1,
                                 sparse_indexer_rope_dim=8, sparse_indexer_num_heads=4))
    (path / "config.json").write_text(json.dumps(dict(model_type="step5_vl", text_config=tc)))
    rng = torch.Generator().manual_seed(11)

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * 0.06

    tensors = {"lm_head.weight": rand(128, 128), "model.embed_tokens.weight": rand(128, 128),
               "model.norm.weight": rand(128)}
    for i in range(2):
        p = f"model.layers.{i}."
        tensors[p + "input_layernorm.weight"] = rand(128)
        tensors[p + "post_attention_layernorm.weight"] = rand(128)
        for proj, width in zip("qkvog", [128, 64, 64, 128, 4]):
            tensors[p + f"self_attn.{proj}_proj.weight"] = rand(width, 128)
        for name in "qk":
            tensors[p + f"self_attn.{name}_norm.weight"] = rand(32)
        for name in ("gate", "up", "down"):
            ffn = "share_expert" if i else "mlp"
            tensors[p + f"{ffn}.{name}_proj.weight"] = rand(128, 128)
            if i:
                tensors[p + f"moe.{name}_proj.weight"] = rand(4, 128, 128)
    tensors[p + "moe.router_bias"] = rand(4)
    tensors[p + "moe.gate.weight"] = rand(4, 128)
    tensors[p + "self_attn.ssmax_s"] = rand(4)
    for name, width in zip("qkzw", [128, 32, 32, 4]):
        tensors[p + f"self_attn.sparse_indexer_{name}.weight"] = rand(width, 128)
    for leaf in ("q_norm.weight", "k_norm.weight", "k_norm.bias"):
        tensors[p + "self_attn.sparse_indexer_" + leaf] = rand(32)
    save_file(tensors, path / "model.safetensors")
    return tensors


def _reference(x, state, i):
    def w(name):
        return state[f"model.layers.{i}.{name}.weight"]

    def norm(x, key):
        return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5) * (1 + w(key))

    h = norm(x, "input_layernorm")
    pos = torch.arange(x.size(1))

    def project(key):
        y = (h @ w(f"self_attn.{key}_proj").T).unflatten(-1, (-1, 32)).transpose(1, 2)
        if key != "v":
            y = norm(y, f"self_attn.{key}_norm")
            d = 8 if i else 16
            angle = pos[:, None] / ((1e7 if i else 1e4) ** (torch.arange(d) / d))
            z = torch.complex(y[..., :d], y[..., d:2*d]) * torch.exp(1j * angle)
            y = torch.cat([z.real, z.imag, y[..., 2*d:]], -1)
        return y if key == "q" else y.repeat_interleave(2, dim=1)

    q, k, v = map(project, "qkv")
    # Zero index weights tie every region, so stable selection keeps the first and current.
    valid = ((pos < 2) | (pos // 2 == pos[:, None] // 2)) if i else pos > pos[:, None] - 3
    valid &= pos <= pos[:, None]
    scores = q @ k.transpose(-1, -2) / math.sqrt(32)
    y = (scores.masked_fill(~valid, -torch.inf).softmax(-1) @ v).transpose(1, 2)
    y = y * torch.sigmoid(h @ w("self_attn.g_proj").T).unsqueeze(-1)
    x = x + y.flatten(2) @ w("self_attn.o_proj").T
    h = norm(x, "post_attention_layernorm")

    def mlp(name, limit, expert=None):
        def weight(key):
            matrix = w(f"{name}.{key}_proj")
            return (matrix if expert is None else matrix[expert]).T

        activation = F.silu(h @ weight("gate")).clamp(max=limit)
        return (activation * (h @ weight("up")).clamp(-limit, limit)) @ weight("down")

    if not i:
        return x + mlp("mlp", 0.7)
    score = (h @ w("moe.gate").T).sigmoid()
    idx = (score + state["model.layers.1.moe.router_bias"]).topk(2).indices
    prob = torch.zeros_like(score).scatter(-1, idx, score.gather(-1, idx))
    prob = 3 * prob / prob.sum(-1, keepdim=True)
    return x + mlp("share_expert", 0.5) + sum(
        prob[..., j:j+1] * mlp("moe", 0.7, j) for j in range(4))


def test_step5_parity_and_faults(tmp_path):
    from fitq.convert.capture import HessianHooks

    state = _checkpoint(tmp_path)
    arch = load_arch(tmp_path, device="cpu", dtype=torch.float32)
    assert arch.st.name == "step5"
    for name in state:
        arch.st.classify(name)
    with pytest.raises(UnknownRole):
        arch.st.classify("model.layers.1.moe.mystery.weight")
    assert arch.st.classify("model.layers.92.eh_proj.weight")[0] == "mtp"
    assert arch.st.classify("vit_large_projector.weight")[0] == "vision"
    assert not any(k.startswith("moe.experts.") for k in arch.read_layer(1, skip_routed_experts=True))
    layers = [arch.build_layer(i) for i in range(2)]
    x = arch.embed(torch.arange(16).reshape(2, 8)).requires_grad_()
    y = ref = x
    attn = layers[1].self_attn
    attn.sparse_indexer_w.weight.zero_()
    for i, layer in enumerate(layers):
        prev = y
        hooks = HessianHooks(layer)
        y = arch.run_layer(layer, i, y)
        hooks.reset_call()
        stats = hooks.result()
        hooks.remove()
        assert set(stats["leader"]) == {k for k, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        assert all(torch.isfinite(h).all() for h in stats["H"].values())
        ref = _reference(ref, state, i)
        torch.testing.assert_close(y, ref, atol=3e-6, rtol=1e-5)
    probe = torch.randn(y.shape, generator=torch.Generator().manual_seed(19))
    grad, expected = [torch.autograd.grad(out, x, probe)[0] for out in (y, ref)]
    torch.testing.assert_close(grad, expected, atol=2e-4, rtol=2e-4)
    attn.topk = 10
    assert (layers[1](prev) - y).abs().max() > 0.01
    attn.topk = 1
    layers[1].moe.experts.gate_up_proj.zero_()
    assert (layers[1](prev) - y).abs().max() > 0.01


def test_step5_sensitivity_and_hout_e2e(tmp_path):
    """Verify Step-5 runs cleanly through fisher_sens and hout.build on CPU."""
    from fitq.budget import fisher_sens
    from fitq.convert import hout as fq_hout
    from fitq.convert.families import load_arch

    d = tmp_path
    _checkpoint(d)
    ids = torch.randint(0, 110, (2, 12), generator=torch.Generator().manual_seed(5), dtype=torch.int64)
    cdir = tmp_path / "calib_step5"
    cdir.mkdir()
    torch.save(ids, cdir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"step5_{sha[:12]}",
        "rows": 2,
        "base_rows": 2,
        "seq_len": 12,
        "files": {"tokens.pt": {"rows": 2, "seq_len": 12, "ids_sha256": sha}},
    }), encoding="utf-8")

    sens_dir = tmp_path / "sens_step5"
    res = fisher_sens.run_fisher_sensitivity(
        d, cdir, sens_dir,
        device="cpu",
        max_rows=2, max_tokens=12, n_probes=2,
    )
    assert (sens_dir / "sensitivity.json").is_file()
    units_map = res["document"]["units"]
    assert units_map and all(math.isfinite(float(v)) for c in units_map.values() for v in c.values())

    arch = load_arch(d, device="cpu", dtype=torch.float32)
    text_meta = {"text_id": f"step5_{sha[:12]}", "rows": 2, "seq_len": 12, "ids_sha256": sha}
    hout_dir = tmp_path / "hout_step5"
    fq_hout.build(arch, ids, hout_dir, seed=0, text=text_meta, experts="loop", log=lambda *_: None)
    assert (hout_dir / "manifest.json").is_file()
