# SPDX-License-Identifier: Apache-2.0
"""Ling 3.2 Flash CPU checks against explicit causal attention and per-expert math."""
import hashlib
import json
import math
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from fitq.convert.families import load_arch
from fitq.convert.families.ling3 import LingLayer


def _model(path, *, draft=False):
    c = SimpleNamespace(
        model_type="bailing_hybrid", vocab_size=128, hidden_size=128, num_hidden_layers=2,
        intermediate_size=256, num_attention_heads=2, head_dim=64, rms_norm_eps=1e-6,
        layer_group_size=2, short_conv_kernel_size=4, no_kda_lora=True, kda_safe_gate=True,
        kda_lower_bound=-5, q_lora_rank=128, kv_lora_rank=96, qk_nope_head_dim=32,
        qk_rope_head_dim=32, v_head_dim=64, rope_theta=6000000,
        gated_attention_proj_granularity_type="head_wise", first_k_dense_replace=1,
        moe_intermediate_size=128, moe_shared_expert_intermediate_size=128,
        num_experts=4, num_experts_per_tok=2, n_group=2, topk_group=1,
        routed_scaling_factor=2.5, score_function="sigmoid",
        expert_swiglu_limit_list=[0, 0.25], share_expert_swiglu_limit_list=[0, 0.25],
    )
    if draft:
        c.num_hidden_layers = 72
        c.expert_swiglu_limit_list = [0] * 72
        c.share_expert_swiglu_limit_list = [0] * 72
    path.mkdir()
    (path / "config.json").write_text(json.dumps(dict(model_type="bailing_moe_v3_vl", text_config=vars(c))))
    rng = torch.Generator().manual_seed(13)
    tensors = {"model.norm.weight": torch.ones(128)}
    for name in ("model.word_embeddings.weight", "lm_head.weight"):
        tensors[name] = torch.randn(128, 128, generator=rng) / 12
    for i in ([72] if draft else range(2)):
        prefix = f"model.layers.{i}."
        with torch.device("meta"):
            layer = LingLayer(c, i)
        for name, p in layer.named_parameters():
            w = torch.randn(p.shape, generator=rng) / 12
            if "norm" in name:
                w += 1
            if name.startswith("mlp.experts."):
                for e, expert in enumerate(w):
                    if name.endswith("gate_up_proj"):
                        gate, up = expert.chunk(2)
                        tensors[prefix + f"mlp.experts.{e}.gate_proj.weight"] = gate.clone()
                        tensors[prefix + f"mlp.experts.{e}.up_proj.weight"] = up.clone()
                    else:
                        tensors[prefix + f"mlp.experts.{e}.down_proj.weight"] = expert.clone()
            else:
                tensors[prefix + name] = w
    save_file(tensors, path / "model.safetensors")
    return path


def _kda(a, x):
    def proj(name):
        z = getattr(a, name + "_proj")(x)
        w = getattr(a, name + "_conv1d").weight[:, 0]
        windows = F.pad(z, (0, 0, 3, 0)).unfold(1, 4, 1)
        return F.silu((windows * w).sum(-1)).view(*x.shape[:2], 2, 64)

    q, k, v = map(proj, "qkv")
    q, k = (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
    f = (a.f_proj(x) + a.dt_bias).view_as(q)
    decay = torch.exp(-5 * torch.sigmoid(f * a.A_log.exp()[:, None]))
    beta = a.b_proj(x).sigmoid()
    state = x.new_zeros(x.size(0), 2, 64, 64)
    out = []
    for t in range(x.size(1)):
        state = state * decay[:, t, :, None, :]
        pred = torch.einsum("bhvk,bhk->bhv", state, k[:, t])
        diff = (v[:, t] - pred) * beta[:, t, :, None]
        state = state + torch.einsum("bhv,bhk->bhvk", diff, k[:, t])
        out.append(torch.einsum("bhvk,bhk->bhv", state, q[:, t]) / 8)
    y = F.rms_norm(torch.stack(out, 1), (64,), a.o_norm.weight, 1e-6)
    return a.o_proj(y.flatten(2) * a.g_proj(x).sigmoid())


def _mla(a, x):
    s = x.size(1)
    phase = torch.arange(s)[:, None] * 6000000 ** (-torch.arange(16) / 16)

    def rope(t):
        z = torch.view_as_complex(t.contiguous().view(*t.shape[:-1], 16, 2))
        return torch.view_as_real(z * torch.exp(1j * phase)).flatten(-2)

    q = a.q_b_proj(a.q_a_layernorm(a.q_a_proj(x))).view(-1, s, 2, 64).transpose(1, 2)
    kv, kr = a.kv_a_proj_with_mqa(x).split((96, 32), -1)
    k, v = a.kv_b_proj(a.kv_a_layernorm(kv)).view(-1, s, 2, 96).transpose(1, 2).split((32, 64), -1)
    logits = q[..., :32] @ k.mT + rope(q[..., 32:]) @ rope(kr[:, None]).mT
    p = (logits / 8).masked_fill(torch.ones(s, s).triu(1).bool(), -torch.inf).softmax(-1)
    return a.dense(((p @ v).transpose(1, 2) * a.g_proj(x).sigmoid()[..., None]).flatten(2))


def _moe(m, x):
    scores = F.linear(x, m.gate.weight).sigmoid()
    group = (scores + m.gate.expert_bias).view(*x.shape[:2], 2, 2).sum(-1).argmax(-1)
    w = scores * (torch.arange(4) // 2 == group[..., None])
    w = 2.5 * w / w.sum(-1, keepdim=True)

    def ff(g, u, d):
        return F.linear(F.silu(g).clamp(max=0.25) * u.clamp(-0.25, 0.25), d)

    sh = m.shared_experts
    result = ff(sh.gate_proj(x), sh.up_proj(x), sh.down_proj.weight)
    for e in range(4):
        g, u = F.linear(x, m.experts.gate_up_proj[e]).chunk(2, -1)
        result = result + w[..., e, None] * ff(g, u, m.experts.down_proj[e])
    return result


def test_draft_layer(tmp_path):
    arch = load_arch(_model(tmp_path / "draft", draft=True), device="cpu", dtype=torch.float32)
    assert arch.has_mtp and arch.mtp_records == (72, "")
    m = arch.build_mtp()
    ids = torch.arange(12).view(2, 6)
    h = arch.final(arch.embed(ids)).requires_grad_()
    y = arch.run_mtp(m, h, ids)
    z = m.eh_proj(torch.cat((m.enorm(arch.embed(ids[:, 1:])), m.hnorm(h[:, :-1])), -1))
    z = z + _mla(m.attention, m.input_layernorm(z))
    torch.testing.assert_close(y, m.final_layernorm(z + m.mlp(m.post_attention_layernorm(z))))
    assert torch.isfinite(torch.autograd.grad(y.sum(), h)[0]).all()


def test_forward_backward(tmp_path):
    arch = load_arch(_model(tmp_path / "ling"), device="cpu", dtype=torch.float32)
    x = arch.embed(torch.arange(16).view(2, 8)).requires_grad_()
    actual = ref = x
    for i, attention in enumerate((_kda, _mla)):
        layer = arch.build_layer(i)
        actual = arch.run_layer(layer, i, actual)
        ref = ref + attention(layer.attention, layer.input_layernorm(ref))
        z = layer.post_attention_layernorm(ref)
        ref = ref + (_moe(layer.mlp, z) if i else layer.mlp(z))
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)
    da, dr = (torch.autograd.grad(y.square().mean(), x)[0] for y in (actual, ref))
    torch.testing.assert_close(da, dr, atol=2e-6, rtol=2e-4)


def test_ling3_sensitivity_and_hout_e2e(tmp_path):
    """Verify Ling 3.2 runs cleanly through fisher_sens and hout.build on CPU."""
    from fitq.budget import fisher_sens
    from fitq.convert import hout as fq_hout

    d = _model(tmp_path / "ling_e2e")
    ids = torch.randint(0, 110, (2, 12), generator=torch.Generator().manual_seed(5), dtype=torch.int64)
    cdir = tmp_path / "calib_ling"
    cdir.mkdir()
    torch.save(ids, cdir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"ling_{sha[:12]}",
        "rows": 2,
        "base_rows": 2,
        "seq_len": 12,
        "files": {"tokens.pt": {"rows": 2, "seq_len": 12, "ids_sha256": sha}},
    }), encoding="utf-8")

    sens_dir = tmp_path / "sens_ling"
    res = fisher_sens.run_fisher_sensitivity(
        d, cdir, sens_dir,
        device="cpu",
        max_rows=2, max_tokens=12, n_probes=2,
    )
    assert (sens_dir / "sensitivity.json").is_file()
    units_map = res["document"]["units"]
    assert units_map and all(math.isfinite(float(v)) for c in units_map.values() for v in c.values())

    arch = load_arch(d, device="cpu", dtype=torch.float32)
    text_meta = {"text_id": f"ling_{sha[:12]}", "rows": 2, "seq_len": 12, "ids_sha256": sha}
    hout_dir = tmp_path / "hout_ling"
    fq_hout.build(arch, ids, hout_dir, seed=0, text=text_meta, experts="off", log=lambda *_: None)
    assert (hout_dir / "manifest.json").is_file()
