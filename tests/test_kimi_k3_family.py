# SPDX-License-Identifier: Apache-2.0
"""CPU checks for Kimi K3 and K3.1 Pro, including compressed-tensors MXFP4 experts."""

import hashlib
import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq.budget.inspect_model import inspect_model
from fitq.convert.families import load_arch
from fitq.convert.families.kimi_k3 import KimiBlock
from fitq.convert.roles import UnknownRole
from fitq.convert.settings import for_model


PREFIX = "language_model.model."


def _checkpoint(path, sparse, width=128, latent=64):
    # Two block boundaries, both dense and routed KDA, and a gated MLA layer.
    tc = dict(
        model_type="kimi_linear", num_hidden_layers=3, hidden_size=width, vocab_size=128,
        rms_norm_eps=1e-5, attn_res_block_size=2, first_k_dense_replace=1, intermediate_size=128,
        hidden_act="situ", activation_situ_beta=4., activation_situ_linear_beta=25.,
        moe_layer_freq=1, moe_router_activation_func="sigmoid", topk_method="noaux_tc",
        moe_renormalize=True, num_expert_group=1, topk_group=1, num_experts_per_token=2,
        routed_scaling_factor=1.25, num_experts=4, num_shared_experts=2, moe_intermediate_size=latent,
        routed_expert_hidden_size=latent, latent_moe_use_norm=True, num_attention_heads=2,
        qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, q_lora_rank=32, kv_lora_rank=32,
        mla_use_nope=True, mla_use_output_gate=True,
        linear_attn_config=dict(kda_layers=[1, 3], full_attn_layers=[2], head_dim=32, num_heads=2,
                                short_conv_kernel_size=4, use_full_rank_gate=True, gate_lower_bound=-5.),
        quantization_config={"format": "mxfp4-pack-quantized", "quant_method": "compressed-tensors"},
    )
    if sparse:
        tc["dsa_config"] = dict(dsa_layers=[2], index_topk=3, index_head_dim=16, index_num_heads=2,
                                index_rope_dim=0, index_topk_freq=1, index_k_norm_type="layernorm")
    cfg = dict(model_type="kimi_k31" if sparse else "kimi_k3", text_config=tc)
    (path / "config.json").write_text(json.dumps(cfg))
    rng = torch.Generator().manual_seed(305)

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * .08

    weights = {
        PREFIX + "embed_tokens.weight": rand(128, width),
        PREFIX + "norm.weight": 1 + rand(width),
        PREFIX + "output_attn_res_norm.weight": 1 + rand(width),
        PREFIX + "output_attn_res_proj.weight": rand(1, width),
        "language_model.lm_head.weight": rand(128, width),
    }
    reference = []
    for l in range(3):
        p = f"{PREFIX}layers.{l}."
        local = {}
        with torch.device("meta"):
            layer = KimiBlock(SimpleNamespace(**tc), l)
        for name, tensor in layer.named_parameters():
            if ".experts." in name:
                continue
            value = rand(*tensor.shape)
            if "norm.weight" in name:
                value += 1
            weights[p + name] = local[name] = value
        if l:
            lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])
            for e in range(4):
                for w in ("w1", "w2", "w3"):
                    name = f"block_sparse_moe.experts.{e}.{w}.weight"
                    packed = torch.randint(256, (latent, latent // 2), dtype=torch.uint8, generator=rng)
                    scales = torch.randint(121, 124, (latent, latent // 32), dtype=torch.uint8, generator=rng)
                    weights[p + name + "_packed"] = packed
                    weights[p + name + "_scale"] = scales
                    codes = torch.stack([packed % 16, packed // 16], dim=-1).reshape(latent, latent)
                    local[name] = lut[codes.long()] * torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
        reference.append(local)
    save_file(weights, path / "model.safetensors")
    return weights, reference


def _delta(x, w):
    # Scalar time steps, explicit FIR and value-major recurrent state.
    def filtered(key):
        u = F.linear(x, w[key + "_proj.weight"])
        taps = w[key + "_conv1d.weight"][:, 0]
        windows = F.pad(u, (0, 0, 3, 0)).unfold(1, 4, 1)
        return F.silu((windows * taps).sum(-1)).unflatten(-1, (2, 32))

    q, k, v = map(filtered, "qkv")
    q = q / (1e-6 + q.square().sum(-1, keepdim=True)).sqrt()
    k = k / (1e-6 + k.square().sum(-1, keepdim=True)).sqrt()
    g = F.linear(F.linear(x, w["f_a_proj.weight"]), w["f_b_proj.weight"]) + w["dt_bias"]
    decay = torch.exp(-5 * torch.sigmoid(g.reshape_as(q) * w["A_log"].exp()[:, None]))
    beta = F.linear(x, w["b_proj.weight"]).sigmoid()
    state = x.new_zeros(x.size(0), 2, 32, 32)
    out = []
    for t in range(x.size(1)):
        state = state * decay[:, t, :, None, :]
        delta = v[:, t] - torch.einsum("bhvk,bhk->bhv", state, k[:, t])
        state = state + torch.einsum("bhv,bhk,bh->bhvk", delta, k[:, t], beta[:, t])
        out.append(torch.einsum("bhvk,bhk->bhv", state, q[:, t]) / math.sqrt(32))
    y = F.rms_norm(torch.stack(out, 1), (32,), w["o_norm.weight"], 1e-5)
    return F.linear(y.flatten(2) * F.linear(x, w["g_proj.weight"]).sigmoid(), w["o_proj.weight"])


def _mla(x, w):
    sparse = "indexer.wk.weight" in w
    eps = 1e-5 if sparse else 1e-6
    z = F.rms_norm(F.linear(x, w["q_a_proj.weight"]), (32,), w["q_a_layernorm.weight"], eps)
    q = F.linear(z, w["q_b_proj.weight"]).unflatten(-1, (2, 48))
    kv, tail = F.linear(x, w["kv_a_proj_with_mqa.weight"]).split([32, 16], -1)
    kv = F.rms_norm(kv, (32,), w["kv_a_layernorm.weight"], eps)
    k, v = F.linear(kv, w["kv_b_proj.weight"]).unflatten(-1, (2, 64)).chunk(2, -1)
    k = torch.cat([k, tail.unsqueeze(2).repeat(1, 1, 2, 1)], -1)
    score = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(48)
    causal = torch.ones(x.size(1), x.size(1), dtype=torch.bool).tril()
    if sparse:
        iq = F.linear(z, w["indexer.wq_b.weight"]).unflatten(-1, (2, 16))
        ik = F.layer_norm(F.linear(x, w["indexer.wk.weight"]), (16,),
                          w["indexer.k_norm.weight"], w["indexer.k_norm.bias"], 1e-5)
        iw = F.linear(x, w["indexer.weights_proj.weight"])
        idx = sum((iq[:, :, h] @ ik.transpose(1, 2)).relu() * iw[..., h, None] for h in range(2))
        order = idx.masked_fill(~causal, -torch.inf).argsort(descending=True, stable=True)
        causal = causal & (order.argsort() < 3)
        score = score.masked_fill(~causal[:, None], -torch.inf)
    else:
        score = score.masked_fill(~causal, -torch.inf)
    y = torch.einsum("bhts,bshd->bthd", score.softmax(-1), v).flatten(2)
    return F.linear(y * F.linear(x, w["g_proj.weight"]).sigmoid(), w["o_proj.weight"])


def _ffn(x, w):
    def run(prefix, gate="gate_proj", up="up_proj", down="down_proj"):
        a = F.linear(x, w[prefix + gate + ".weight"])
        b = F.linear(x, w[prefix + up + ".weight"])
        return F.linear(4 * (a / 4).tanh() * a.sigmoid() * (25 * (b / 25).tanh()), w[prefix + down + ".weight"])

    if "mlp.gate_proj.weight" in w:
        return run("mlp.")
    p = "block_sparse_moe."
    shared = run(p + "shared_experts.")
    scores = F.linear(x, w[p + "gate.weight"]).sigmoid()
    idx = (scores + w[p + "gate.e_score_correction_bias"]).topk(2).indices
    chosen = scores.gather(-1, idx)
    weights = chosen / chosen.sum(-1, keepdim=True) * 1.25
    x = F.linear(x, w[p + "routed_expert_down_proj.weight"])
    results = torch.stack([run(f"{p}experts.{i}.", "w1", "w3", "w2") for i in range(4)], -2)
    selected = results.gather(-2, idx.unsqueeze(-1).expand(-1, -1, -1, 64))
    y = F.rms_norm((selected * weights.unsqueeze(-1)).sum(-2), (64,), w[p + "routed_expert_norm.weight"], 1e-5)
    return shared + F.linear(y, w[p + "routed_expert_up_proj.weight"])


def _mix(values, w, p):
    v = torch.stack(values, -2)
    k = F.rms_norm(v, (128,), w[p + "_norm.weight"], 1e-5)
    return (F.linear(k, w[p + "_proj.weight"]).softmax(-2).transpose(-1, -2) @ v).squeeze(-2)


@pytest.mark.parametrize("sparse", [False, True])
def test_checkpoint_plan_forward_backward_and_carry(tmp_path, sparse):
    from fitq.convert.capture import ExpertRecorder, HessianHooks
    from fitq.convert.widthmap import units

    weights, layers = _checkpoint(tmp_path, sparse)
    st = for_model(tmp_path)
    assert st.name == "kimi_k3" and all(st.classify(k) for k in weights)
    with pytest.raises(UnknownRole):
        st.classify(PREFIX + "layers.1.self_attn.indexer.unknown.weight")
    plan = inspect_model(tmp_path)
    assert plan["carry_mult"] == 3 and plan["role_params"]["experts"] == 2 * 4 * 3 * 64**2
    arch = load_arch(tmp_path, device="cpu", dtype=torch.float32)
    assert PREFIX + "layers.1.block_sparse_moe.experts.0.gate_up" in units(arch.ck)
    ids = torch.arange(68).view(2, 34)
    x = arch.embed(ids).requires_grad_()
    h = F.embedding(ids, weights[PREFIX + "embed_tokens.weight"]).requires_grad_()
    x0, h0 = x, h
    hist, blocks = {0: h}, []
    for l, w in enumerate(layers):
        layer = arch.build_layer(l)
        torch.testing.assert_close(x, arch.history_pack(l, hist))
        hooks = HessianHooks(layer)
        rec = ExpertRecorder(arch.experts(layer)) if l else None
        x = arch.run_layer(layer, l, x)
        hooks.reset_call()
        assert set(hooks.result()["leader"]) == {n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        hooks.remove()
        if rec is not None:
            rec.remove()
            assert rec.calls[0][0].shape == (ids.numel(), 64)
        a = _mix(blocks + [h], w, "self_attention_res") if blocks else h
        a = F.rms_norm(a, (128,), w["input_layernorm.weight"], 1e-5)
        attn = {k.removeprefix("self_attn."): v for k, v in w.items() if k.startswith("self_attn.")}
        y = _mla(a, attn) if l == 1 else _delta(a, attn)
        if l % 2 == 0:
            blocks.append(h)
            h = y
        else:
            h = h + y
        z = _mix(blocks + [h], w, "mlp_res")
        h = h + _ffn(F.rms_norm(z, (128,), w["post_attention_layernorm.weight"], 1e-5), w)
        hist[l + 1] = h
        torch.testing.assert_close(arch.history_out(x), h, atol=1e-5, rtol=1e-4)
    expected = _mix(blocks + [h], weights, PREFIX + "output_attn_res")
    expected = F.rms_norm(expected, (128,), weights[PREFIX + "norm.weight"], 1e-5)
    actual = arch.final(x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    probe = torch.randn(actual.shape, generator=torch.Generator().manual_seed(77))
    dx = torch.autograd.grad((actual * probe).sum(), x0)[0]
    dh = torch.autograd.grad((expected * probe).sum(), h0)[0]
    assert dh.abs().max() > .01
    assert (dx[..., :128] - dh).norm() / dh.norm() < 1e-5
    torch.testing.assert_close(dx[..., :128], dh, atol=1e-3, rtol=1e-4)
    corrupted = x.detach().clone()
    corrupted[..., 128:256].zero_()
    assert (arch.final(corrupted) - actual).abs().max() > .01


@pytest.mark.parametrize("sparse", [False, True])
def test_sensitivity_and_hout(tmp_path, sparse):
    from fitq.budget import fisher_sens
    from fitq.convert import hout

    _checkpoint(tmp_path, sparse, width=256, latent=128)
    ids = torch.arange(16).reshape(2, 8)
    calib = tmp_path / "calib"
    calib.mkdir()
    torch.save(ids, calib / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    meta = dict(text_id=sha[:12], rows=2, seq_len=8, ids_sha256=sha)
    (calib / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", **meta, "base_rows": 2, "files": {"tokens.pt": meta},
    }))
    result = fisher_sens.run_fisher_sensitivity(tmp_path, calib, tmp_path / "sens", device="cpu",
                                                 max_rows=2, max_tokens=8, n_probes=2)
    units = result["document"]["units"]
    assert units and all(math.isfinite(float(v)) for entry in units.values() for v in entry.values())
    arch = load_arch(tmp_path, device="cpu", dtype=torch.float32)
    hout.build(arch, ids, tmp_path / "hout", text=meta, experts="loop", log=lambda *_: None)
    assert (tmp_path / "hout" / "manifest.json").is_file()


def test_native_kda_padding_and_dsa_guard(tmp_path):
    weights, _ = _checkpoint(tmp_path, True)
    config = tmp_path / "config.json"
    cfg = json.loads(config.read_text())
    cfg["text_config"]["linear_attn_config"]["num_heads"] = 96
    config.write_text(json.dumps(cfg))
    name = PREFIX + "layers.0.self_attn.A_log"
    active = torch.linspace(-.5, .5, 96)
    weights[name] = F.pad(active, (0, 32))
    save_file(weights, tmp_path / "model.safetensors")
    arch = load_arch(tmp_path, device="cpu")
    assert torch.equal(arch.read_layer(0)["self_attn.A_log"], active)
    arch.ck.close()
    weights[name][-1] = 1.
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="A_log padding"):
        load_arch(tmp_path, device="cpu").read_layer(0)
    cfg["text_config"]["dsa_config"]["dsa_layers"] = [3]
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="indexer"):
        load_arch(tmp_path, device="cpu")
