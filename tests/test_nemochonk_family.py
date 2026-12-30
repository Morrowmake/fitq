# SPDX-License-Identifier: Apache-2.0
"""CPU checks for NemoChonk: params.json conversion, tensor coverage, forward and backward parity with explicit
per-token reference loops, MXFP4 expert decoding, the draft block, and the sensitivity / H_out / convert stages."""

import hashlib
import json
import math
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fitq.budget.inspect_model import inspect_model
from fitq.convert.families import load_arch
from fitq.convert.families.nemochonk import config_from_params, main
from fitq.convert.roles import UnknownRole
from fitq.convert.settings import for_config, for_model
from fitq.text.schema import detect_conv_seam_width, load_hf_tokenizer

D, STREAMS, HEADS, KEY, VALUE, RANK, LATENT, INNER, EXPERTS, TOPK = 128, 3, 2, 32, 32, 3, 64, 96, 4, 2
LUT = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])


def _params(pattern="M-M*EME", topk=5):
    dsa = dict(topk=topk, n_heads=2, head_dim=32, rope_head_dim=0, ssmax_scaling=False, norm_eps=1e-6,
               sharing=",".join("full" if c == "*" else "off" for c in pattern))
    return dict(
        dim=D, n_layers=len(pattern), head_dim=32, hidden_dim=256, n_heads=2, n_kv_heads=1, norm_eps=1e-5,
        vocab_size=128, tied_embeddings=False, max_position_embeddings=4096, nope="nope", dsa=dsa,
        moe=dict(num_experts=EXPERTS, num_experts_per_tok=TOPK, num_expert_groups=1, routed_scale=3.16,
                 expert_hidden_dim=INNER, num_shared_experts=1, expert_latent_dim=LATENT, expert_latent_rms_norm=True,
                 shortcut_moe_pos1=True, renorm_strategy="NORMALIZED_SIGMOID", use_load_balancing_bias=True,
                 router_bias_space="logit"),
        mtp=dict(n_layers=1, depth=3, norm_strategy="megatron", dspark=None, is_moe=True, dsa=dict(dsa, sharing=None)),
        hybrid_layer_pattern=pattern, ffn_type="squared_relu", squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        gdp=dict(n_qk_heads=HEADS, n_v_heads=HEADS, qk_head_dim=KEY, v_head_dim=VALUE, conv_kernel_size=4,
                 output_gate="mamba2", decay=dict(activation="softplus", lower_bound=-20.0), num_householder=RANK),
        residual=dict(wide_residual=dict(num_residuals=STREAMS, wide_embedding=False,
                                         retention=dict(init=0.999, max_forget=0.1))),
    )


def _checkpoint(path, params, seed=5):
    """Write the checkpoint. Return its values with the experts decoded."""
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=.08):
        return torch.randn(*shape, generator=rng) * scale

    out, plain = {}, {}

    def norm(name, n):
        out[name] = 1 + rand(n)

    def attention(p):
        for k, n in (("wq", 64), ("wk", 32), ("wv", 32)):
            out[f"{p}attention.{k}.weight"] = rand(n, D)
        out[p + "attention.wo.weight"] = rand(D, 64)
        i = p + "attention.indexer."
        out[i + "wq_b.weight"], out[i + "wk.weight"], out[i + "weights_proj.weight"] = rand(64, D), rand(32, D), rand(2, D)
        for k, n in (("q_input_norm", D), ("k_norm", 32)):
            norm(f"{i}{k}.weight", n)
            out[f"{i}{k}.bias"] = rand(n)

    def moe(p):
        norm(p + "ffn_norm.weight", D)
        norm(p + "routed_expert_norm.weight", LATENT)
        out[p + "gate.weight"], out[p + "router_biases"] = rand(EXPERTS, D, scale=.3), rand(EXPERTS, scale=.3)
        out[p + "routed_expert_down_proj.weight"], out[p + "routed_expert_up_proj.weight"] = rand(LATENT, D), rand(D, LATENT)
        out[p + "shared_experts.w1.weight"], out[p + "shared_experts.w2.weight"] = rand(INNER, D), rand(D, INNER)
        for e in range(EXPERTS):
            for k, rows, cols in (("w1", INNER, LATENT), ("w2", LATENT, INNER)):
                name = f"{p}experts.{e}.{k}.weight"
                packed = torch.randint(256, (rows, cols // 2), dtype=torch.uint8, generator=rng)
                scale = torch.randint(121, 124, (rows, cols // 32), dtype=torch.uint8, generator=rng)
                out[name], out[name + "_scale"] = packed, scale
                codes = torch.stack([packed % 16, packed // 16], -1).flatten(1)
                plain[name] = LUT[codes.long()] * torch.exp2(scale.float() - 127).repeat_interleave(32, 1)

    def connection(p):
        out[p + ".reader.read_logit"] = rand(STREAMS, scale=1)
        out[p + ".writer.write_logit"] = rand(STREAMS, scale=1)
        out[p + ".writer.discount.retention_logit"] = rand(STREAMS, scale=1)

    out["tok_embeddings.weight"], out["output.weight"] = rand(128, D, scale=.5), rand(128, D)
    norm("norm.weight", D)
    out["wide_residual_readout.read_logit"] = rand(STREAMS, scale=1)
    pattern = params["hybrid_layer_pattern"]
    for l, kind in enumerate(pattern):
        p = f"layers.{l}."
        if kind in "M*":
            norm(p + "attention_norm.weight", D)
            connection(p + "attention_connection")
        if kind == "M":
            a, value = p + "attention.", HEADS * VALUE
            for k, n in (("q", HEADS * KEY), ("k", RANK * HEADS * KEY), ("v", RANK * value)):
                out[f"{a}w{k}.weight"], out[f"{a}{k}_conv1d.weight"] = rand(n, D), rand(n, 4, scale=.5)
            out[a + "wo_gate.weight"], out[a + "wo.weight"] = rand(value, D), rand(D, value)
            out[a + "w_decay.weight"], out[a + "w_beta.weight"] = rand(HEADS, D), rand(HEADS * RANK, D)
            out[a + "decay.A_log"], out[a + "decay.dt_bias"] = rand(HEADS, scale=1), rand(HEADS, scale=1)
            norm(a + "o_norm.weight", value)
        elif kind == "*":
            attention(p)
        elif kind == "-":
            norm(p + "ffn_norm.weight", D)
            connection(p + "ffn_connection")
            out[p + "ffn.ffn.w1.weight"], out[p + "ffn.ffn.w2.weight"] = rand(256, D), rand(D, 256)
        if pattern[l + 1:l + 2] == "E":
            moe(p)
            connection(p + "ffn_connection")
            out[p + "shortcut_moe_reader.read_logit"] = rand(STREAMS, scale=1)
            norm(p + "shortcut_moe_pre_norm.weight", D)
    attention("mtp_layers.0.")
    moe("mtp_layers.0.")
    norm("mtp_layers.0.attention_norm.weight", D)
    out["mtp_linear.weight"] = rand(D, 2 * D)
    for k in ("mtp_norm", "mtp_norm_e", "mtp_norm_h"):
        norm(k + ".weight", D)
    out["vision_encoder.ln_pre.weight"] = torch.ones(16)
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config_from_params(params)))
    save_file(out, path / "consolidated-00001-of-00001.safetensors")
    return {**{k: v for k, v in out.items() if v.dtype != torch.uint8}, **plain}


# -- reference: one row [T, D], scalar time steps -------------------------------------------------------------------------
def _norm(x, w):
    return x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt() * w


def _relu2(x):
    return (16 * (x / 16).tanh()).relu() ** 2


def _read(s, w, name):
    return sum(w[name][i].sigmoid() * s[i] for i in range(STREAMS))


def _write(s, w, name, y):
    keep = [1 - .1 * (-w[name + ".discount.retention_logit"][i]).sigmoid() for i in range(STREAMS)]
    return [s[i] * keep[i] + 2 * w[name + ".write_logit"][i].sigmoid() * y for i in range(STREAMS)]


def _gdp(x, w):
    def filtered(k):
        u = F.pad(x @ w[f"attention.w{k}.weight"].T, (0, 0, 3, 0))
        return F.silu(sum(u[j:j + len(x)] * w[f"attention.{k}_conv1d.weight"][:, j] for j in range(4)))

    q = filtered("q").view(-1, HEADS, KEY)
    k, v = filtered("k").view(-1, HEADS, RANK, KEY), filtered("v").view(-1, HEADS, RANK, VALUE)
    decay = (-w["attention.decay.A_log"].exp() * F.softplus(
        x @ w["attention.w_decay.weight"].T + w["attention.decay.dt_bias"])).clamp(min=-20)
    beta = (x @ w["attention.w_beta.weight"].T).sigmoid().view(-1, HEADS, RANK)
    rows = []
    for h in range(HEADS):
        state, head = torch.zeros(VALUE, KEY), []
        for t in range(len(x)):
            state = state * decay[t, h].exp()
            for r in range(RANK):
                kt = k[t, h, r] / (k[t, h, r].square().sum() + 1e-6).sqrt()
                state = state + beta[t, h, r] * torch.outer(v[t, h, r] - state @ kt, kt)
            head.append(state @ (q[t, h] / (q[t, h].square().sum() + 1e-6).sqrt()) / math.sqrt(KEY))
        head = torch.stack(head) * F.silu((x @ w["attention.wo_gate.weight"].T).view(-1, HEADS, VALUE)[:, h])
        rows.append(head / (head.square().mean(-1, keepdim=True) + 1e-5).sqrt())
    return (torch.cat(rows, -1) * w["attention.o_norm.weight"]) @ w["attention.wo.weight"].T


def _mqa(x, w, topk):
    def ln(y, name):
        return F.layer_norm(y, y.shape[-1:], w[name + ".weight"], w[name + ".bias"], 1e-6)

    i = "attention.indexer."
    iq = (ln(x, i + "q_input_norm") @ w[i + "wq_b.weight"].T).view(-1, 2, 32)
    ik, iw = ln(x @ w[i + "wk.weight"].T, i + "k_norm"), x @ w[i + "weights_proj.weight"].T
    q = (x @ w["attention.wq.weight"].T).view(-1, 2, 32)
    k, v = x @ w["attention.wk.weight"].T, x @ w["attention.wv.weight"].T
    rows = []
    for t in range(len(x)):
        score = sum(iw[t, h] * (ik[:t + 1] @ iq[t, h]).relu() for h in range(2))
        keep = score.argsort(descending=True, stable=True)[:topk]
        rows.append(torch.cat([(k[keep] @ q[t, h] / math.sqrt(32)).softmax(0) @ v[keep] for h in range(2)]))
    return torch.stack(rows) @ w["attention.wo.weight"].T


def _moe(x, w):
    logits = x @ w["gate.weight"].T
    z = x @ w["routed_expert_down_proj.weight"].T
    rows = []
    for t in range(len(x)):
        ids = (logits[t] + w["router_biases"]).argsort(descending=True)[:TOPK]
        p = logits[t, ids].sigmoid()
        rows.append(sum(3.16 * p[i] / p.sum() * (_relu2(z[t] @ w[f"experts.{e}.w1.weight"].T)
                                                 @ w[f"experts.{e}.w2.weight"].T) for i, e in enumerate(ids.tolist())))
    return _norm(torch.stack(rows), w["routed_expert_norm.weight"]) @ w["routed_expert_up_proj.weight"].T


def _shared(x, w, p="shared_experts"):
    return _relu2(x @ w[p + ".w1.weight"].T) @ w[p + ".w2.weight"].T


def _sublayer(s, w, pattern, l, topk):
    kind, before = pattern[l], s
    if kind == "E":
        return s
    if kind in "M*":
        x = _norm(_read(s, w, "attention_connection.reader.read_logit"), w["attention_norm.weight"])
        s = _write(s, w, "attention_connection.writer", _gdp(x, w) if kind == "M" else _mqa(x, w, topk))
    if kind == "-":
        y = _shared(_norm(_read(s, w, "ffn_connection.reader.read_logit"), w["ffn_norm.weight"]), w, "ffn.ffn")
    elif pattern[l + 1:l + 2] == "E":
        y = _moe(_norm(_read(before, w, "shortcut_moe_reader.read_logit"), w["shortcut_moe_pre_norm.weight"]), w)
        y = y + _shared(_norm(_read(s, w, "ffn_connection.reader.read_logit"), w["ffn_norm.weight"]), w)
    else:
        return s
    return _write(s, w, "ffn_connection.writer", y)


def _local(weights, prefix):
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("nemochonk") / "model"
    params = _params()
    return path, params, _checkpoint(path, params)


def test_params_conversion(tmp_path):
    cfg = config_from_params(_params())
    assert cfg["sublayer_types"] == ["linear_attention", "feed_forward", "linear_attention", "indexed_attention",
                                     "merged_experts", "linear_attention", "merged_experts"]
    st = for_config(cfg)
    assert st.name == "nemochonk" and st.layer_types == tuple(cfg["sublayer_types"])
    assert detect_conv_seam_width(cfg) == 4
    src = tmp_path / "src"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_params()))
    (src / "consolidated.safetensors").write_bytes(b"x")
    subprocess.run([sys.executable, "-m", "fitq.convert.families.nemochonk", src, tmp_path / "out"], check=True)
    assert json.loads((tmp_path / "out" / "config.json").read_text()) == cfg
    assert (tmp_path / "out" / "consolidated.safetensors").read_bytes() == b"x"
    for edit in (lambda p: p["moe"].update(router_bias_space="score"), lambda p: p["mtp"].update(shortcut_moe=True),
                 lambda p: p.update(quantization={"core": "mxfp8"}), lambda p: p["dsa"].update(sharing=",".join(["off"] * 7)),
                 lambda p: p.update(hybrid_layer_pattern="M-EM*EM")):
        bad = _params()
        edit(bad)
        with pytest.raises(ValueError, match="not a supported"):
            config_from_params(bad)


def test_tokenizer_loads_next_to_the_config(tmp_path):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    cfg = config_from_params(_params())
    Tokenizer(WordLevel({"a": 0, "b": 1}, unk_token="a")).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert load_hf_tokenizer(tmp_path, local_only=True).convert_tokens_to_ids(["b", "a"]) == [1, 0]


def test_model_view_never_writes_into_the_source(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "params.json").write_text(json.dumps(_params()))
    (src / "config.json").write_bytes(b"the source's own config")
    (src / "consolidated.safetensors").write_bytes(b"x")
    (tmp_path / "alias").symlink_to(src)

    def state():
        return {str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()}, sorted(src.rglob("*"))

    before = state()
    assert main([str(src), str(tmp_path / "out")]) == 0
    assert state() == before
    config = tmp_path / "out" / "config.json"
    assert not config.is_symlink() and json.loads(config.read_text())["model_type"] == "nemochonk"
    for out in (src, src / "view", src / "sub" / "view", tmp_path / "alias", tmp_path / "alias" / "view"):
        with pytest.raises(SystemExit):
            main([str(src), str(out)])
        assert state() == before
    with pytest.raises(FileExistsError):
        main([str(src), str(tmp_path / "out")])


def test_roles(tiny):
    path, _, weights = tiny
    st = for_model(path)
    for name in load_file(path / "consolidated-00001-of-00001.safetensors"):
        st.classify(name)
    assert st.classify("layers.0.attention.wq.weight") == ("linear_attn", "packed")
    assert st.classify("layers.3.attention.wq.weight") == ("attn", "packed")
    assert st.classify("mtp_layers.0.experts.3.w2.weight") == ("mtp_experts", "packed")
    with pytest.raises(UnknownRole):
        st.classify("layers.0.attention.unknown.weight")
    info = inspect_model(path)
    assert info["n_experts"] == EXPERTS and info["hc_mult"] == STREAMS


def test_experts_decode_exactly(tiny):
    path, _, weights = tiny
    arch = load_arch(path, device="cpu", dtype=torch.bfloat16)
    ex = arch.experts(arch.build_layer(3))
    assert arch.experts(arch.build_layer(1)) is None and not list(arch.build_layer(4).parameters())
    draft = arch.experts(arch.mtp_layer(arch.build_mtp()))
    for e in range(EXPERTS):
        for m, p in ((ex, "layers.3."), (draft, "mtp_layers.0.")):
            assert torch.equal(m.gate_up_proj[e].float(), weights[f"{p}experts.{e}.w1.weight"])
            assert torch.equal(m.down_proj[e].float(), weights[f"{p}experts.{e}.w2.weight"])


@pytest.mark.parametrize("name", ["layers.3.experts.2.w1.weight_scale", "mtp_layers.0.experts.1.w2.weight_scale"])
def test_nan_scale_is_refused_by_name(tiny, tmp_path, name):
    tensors = load_file(tiny[0] / "consolidated-00001-of-00001.safetensors")
    tensors[name][5, 1] = 255
    path = tmp_path / "bad"
    path.mkdir()
    (path / "config.json").write_text((tiny[0] / "config.json").read_text())
    save_file(tensors, path / "consolidated-00001-of-00001.safetensors")
    arch = load_arch(path, device="cpu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=re.escape(name) + ".*0xFF"):
        arch.build_mtp() if name.startswith("mtp") else arch.build_layer(3)


def test_forward_backward(tiny):
    path, params, weights = tiny
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    ids = torch.randint(0, 128, (2, 11), generator=torch.Generator().manual_seed(1))
    x = arch.embed(ids).requires_grad_()
    ref = [[x[b, :, i * D:(i + 1) * D] for i in range(STREAMS)] for b in range(2)]
    y, inputs = x, []
    for l in range(arch.n_layers):
        inputs.append(y.detach())
        y = arch.run_layer(arch.build_layer(l), l, y)
        ref = [_sublayer(s, _local(weights, f"layers.{l}."), params["hybrid_layer_pattern"], l, 5) for s in ref]
        torch.testing.assert_close(y, torch.stack([torch.cat(s, -1) for s in ref]), rtol=2e-4, atol=2e-5)
    h = arch.final(y)
    expected = torch.stack([_norm(_read(s, weights, "wide_residual_readout.read_logit"), weights["norm.weight"]) for s in ref])
    torch.testing.assert_close(h, expected, rtol=2e-4, atol=2e-5)
    seed = torch.randn(h.shape, generator=torch.Generator().manual_seed(3))
    got, = torch.autograd.grad(h, x, seed, retain_graph=True)
    want, = torch.autograd.grad(expected, x, seed)
    # Relative to the gradient's scale: single elements cancel to nearly zero.
    assert (got - want).abs().max() < 5e-5 * want.abs().max() and (got - want).norm() < 5e-5 * want.norm()

    # Draft block: row t pairs the normed output at t with token t + 1.
    w = _local(weights, "mtp_layers.0.")
    draft = arch.run_mtp(arch.build_mtp(), h.detach(), ids)
    for b in range(2):
        e = _norm(weights["tok_embeddings.weight"][ids[b, 1:]], weights["mtp_norm_e.weight"])
        z = torch.cat([e, _norm(h[b, :-1].detach(), weights["mtp_norm_h.weight"])], -1) @ weights["mtp_linear.weight"].T
        z = z + _mqa(_norm(z, w["attention_norm.weight"]), w, 5)
        n = _norm(z, w["ffn_norm.weight"])
        z = _norm(z + _moe(n, w) + _shared(n, w), weights["mtp_norm.weight"])
        torch.testing.assert_close(draft[b], z, rtol=5e-4, atol=5e-5)

    # Planted faults: the MoE must read the streams from before the mixer, and the selection must be sparse.
    layer = arch.build_layer(3)
    clean = arch.run_layer(layer, 3, inputs[3])
    layer.shortcut_moe_reader.read_logit.data.neg_()
    assert (arch.run_layer(layer, 3, inputs[3]) - clean).abs().max() > 1e-3
    layer = arch.build_layer(3)
    layer.attention.indexer.topk = 99
    assert (arch.run_layer(layer, 3, inputs[3]) - clean).abs().max() > 1e-4


def _calib(path, ids):
    path.mkdir()
    torch.save(ids, path / "tokens.pt")
    meta = dict(text_id="tiny", rows=len(ids), seq_len=ids.shape[1],
                ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    (path / "manifest.json").write_text(json.dumps(
        {"format": "fitq-calib-ingest/1", **meta, "base_rows": len(ids), "files": {"tokens.pt": meta}}))
    return meta


def test_sensitivity_and_hout(tiny, tmp_path):
    from fitq.budget import fisher_sens
    from fitq.convert import hout

    path = tiny[0]
    ids = torch.randint(0, 128, (2, 24), generator=torch.Generator().manual_seed(2))
    meta = _calib(tmp_path / "calib", ids)
    doc = fisher_sens.run_fisher_sensitivity(
        path, tmp_path / "calib", tmp_path / "sens", device="cpu", max_rows=2, max_tokens=24, n_probes=2)["document"]
    assert {"L3.experts.gate_up", "L3.experts.down", "L5.experts.down"} <= set(doc["units"])
    assert all(math.isfinite(float(v)) for curve in doc["units"].values() for v in curve.values())
    arch = load_arch(path, device="cpu", dtype=torch.float32)
    hout.build(arch, ids, tmp_path / "hout", seed=0, text=meta, experts="off", log=lambda *_: None)
    files = {p.name for p in (tmp_path / "hout").glob("*.pt")}
    assert files == {f"layer{l:03d}.pt" for l in range(7)} | {"mtp.pt"}
    dense = torch.load(tmp_path / "hout" / "layer003.pt", weights_only=False)["dense"]
    assert {"attention.wo", "shared_experts.w1", "routed_expert_down_proj", "routed_expert_up_proj"} <= set(dense)
    assert not torch.load(tmp_path / "hout" / "layer004.pt", weights_only=False)["dense"]


@pytest.mark.parametrize("block", ["mtp_layers.0.", "mtp.layers.0."])
def test_draft_block_experts_are_found_by_name(tiny, tmp_path, block):
    """The draft block's experts are experts for the reader and for verify, with this family's names and the usual ones."""
    from fitq.format.container import read
    from fitq.format.header import Names
    from fitq.verify import _check_expert_completeness, verify_target
    from tests.test_canonical_bpw import _build_folder_with_records, _make_packed_record

    names = Names.of(for_model(tiny[0]).record_names())
    records = [_make_packed_record(f"{p}experts.{e}.{k}", "fq6", shape, layer=l, role=role)
               for p, l, role in (("layers.3.", 3, "experts"), (block, -1, "mtp")) for e in range(2)
               for k, shape in (("gate_up", (256, 64)), ("down", (64, 256)))]
    out = _build_folder_with_records(tmp_path / "package", tmp_path, records, use_direct=True, names=names)
    assert verify_target(out)["ok"]
    with read(out) as r:
        assert r.experts("mtp")["down_proj"].shape == r.experts(3)["down_proj"].shape == (2, 64, 256)
        tensors = {k: v for k, v in r.tensors.items() if k != f"{block}experts.1.down"}
    assert [e.split(":")[0] for e in _check_expert_completeness(tensors, names)] == ["layer mtp.0"]


def test_router_forward_matches_registered_router_on_ties():
    """NemoChonkRouter.forward and @register_router must break exact score ties identically via topk_lowest."""
    from types import SimpleNamespace
    from fitq.convert.families.nemochonk import NemoChonkRouter, _route

    tc = SimpleNamespace(num_experts=6, hidden_size=4, num_experts_per_tok=2, routed_scaling_factor=3.16)
    router = NemoChonkRouter(tc)
    with torch.no_grad():
        router.weight.zero_()
        router.router_biases.copy_(torch.tensor([0.5, 0.5, 0.5, 0.5, 0.1, 0.1]))
    x = torch.ones(2, 3, 4)
    l_fwd, w_fwd, idx_fwd = router(x)
    l_reg, w_reg, idx_reg = _route(router, x)
    assert torch.equal(idx_fwd, idx_reg)
    assert torch.equal(idx_fwd, torch.tensor([[0, 1]] * 6))
    torch.testing.assert_close(l_fwd, l_reg, rtol=0, atol=0)
    torch.testing.assert_close(w_fwd, w_reg, rtol=1e-6, atol=1e-6)


def test_heal_runs_on_merged_layers(tmp_path, monkeypatch):
    """The gate finds its clamp, and the layers whose experts belong to the mixer before them have no tensors of their own."""
    import tests.test_multi_output_convert as moc
    from fitq.heal.engine import HealConfig, heal_checkpoint
    from fitq.heal.teacher import assemble_teacher_cache, compute_teacher_ref_activations_shard, save_teacher_cache

    monkeypatch.setattr(moc.PMCode, "_encode", moc._cpu_fitq2_encode)
    model = tmp_path / "model"
    _checkpoint(model, _params("M-M*EME"))
    (model / "tokenizer.json").write_text("{}")
    calib = moc._make_calib_dir(tmp_path / "calib", rows=12, seq_len=24)
    argv = moc._base_driver_argv(model, calib, tmp_path / "pkg", tmp_path / "work")
    moc._run_driver([a for a in argv if a != "--allow-split-groups"])

    ids, mask = torch.load(calib / "tokens.pt"), torch.ones((12, 23), dtype=torch.bool)
    ref, ple, extra = compute_teacher_ref_activations_shard(model, ids, mask, device=torch.device("cpu"), eval_bs=4, rank_label="test")
    save_teacher_cache(assemble_teacher_cache(
        model, ids[:8], mask[:8], ["default"] * 8, ids[8:], mask[8:], ["default"] * 4, ref, ple, meta_extra=extra), tmp_path / "teacher.pt")
    from fitq.heal import engine as heal_engine
    seen_masks: list[list[bool]] = []
    orig_init = heal_engine.Fitq2SRowHealer.__init__

    def _spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        seen_masks.append(list(self.ckpt_mask))

    monkeypatch.setattr(heal_engine.Fitq2SRowHealer, "__init__", _spy_init)
    result = heal_checkpoint(
        model, tmp_path / "pkg", out_dir=tmp_path / "healed", teacher_cache_path=tmp_path / "teacher.pt", work_dir=tmp_path / "heal", device="cpu",
        cfg=HealConfig(steps=8, batch_rows=8, lr_max=3e-4, lr_min=3e-5, warmup_steps=1, eval_every=1, seq_len=24, micro_bs=2, eval_bs=4,
                       logit_chunk=64, ckpt_every=0, train_rows=8, val_rows=4, weight_mode="resident"))
    assert result.best_step > 0 and result.best_val_kl < result.b0_val_kl
    assert seen_masks and all(not m for m in seen_masks[-1])
