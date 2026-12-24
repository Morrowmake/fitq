# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 CPU checks against the Transformers glm_loop model: both passes, long rows, gradients and statistics."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import fisher_math, fisher_sens
from fitq.budget.looped_hybrid_sens import check_direct_probe_memory
from fitq.convert import hout, settings
from fitq.convert.capture import ExpertRecorder, HessianHooks, merge_results
from fitq.convert.families import load_arch
from fitq.convert.families.glm_loop import GlmLoopArch, pack_selection, unpack_selection
from fitq.convert.roles import UnknownRole
from fitq.convert.runner import arch_schedule_info
from fitq.convert.sources import ids_sha256

# prelude 2, loop 3 twice, coda 2; "S" layers reuse a selection. In the second layout the loop and the coda both start
# with a shared layer, so a selection crosses into the loop and the first pass's last one crosses the second pass.
LAYOUTS = {"full_first": "FSFSFFS", "shared_first": "FFSFSSF"}
TOPK, WINDOW, LENGTH, ROWS = 8, 5, 40, 2
START, COUNT, CODA = 2, 3, 2
LAYERS = START + COUNT + CODA


def test_profile():
    st = settings.for_config({"model_type": "glm_loop"})
    assert st.arch["code_path"] == "glm_loop"
    layer = "model.language_model.layers."
    for name, expected in (
        (layer + "2.self_attn.indexer.wk.weight", ("indexer", "packed")),
        (layer + "2.self_attn.indexer.weights_proj.weight", ("exact_misc", "exact")),
        (layer + "26.self_attn.kv_b_proj.weight", ("attn", "packed")),
        (layer + "3.mlp.gate.e_score_correction_bias", ("router", "exact")),
        (layer + "77.mlp.experts.255.down_proj.weight", ("experts", "packed")),
        (layer + "78.mlp.experts.0.gate_proj.weight", ("mtp_experts", "packed")),
        (layer + "78.eh_proj.weight", ("mtp", "packed")),
        (layer + "78.shared_head.norm.weight", ("mtp", "exact")),
        ("model.language_model.embed_tokens.weight", ("embedding", "int8row")),
        ("lm_head.weight", ("head", "plain8")),
        ("loop_region_gate_1_0.weight", ("linear_gate", "exact")),
        ("loop_region_gate_1_1.bias", ("linear_gate", "exact")),
        ("model.visual.merger.proj.weight", ("vision", "exact")),
    ):
        assert st.classify(name) == expected
    for name in (layer + "3.self_attn.q_proj.weight", layer + "78.unknown.weight", "loop_region_gate_2_0.weight"):
        with pytest.raises(UnknownRole):
            st.classify(name)
    config = dict(num_hidden_layers=78, hidden_size=6144, loop_prelude_layers=26, loop_layers=28, loop_cycles=2,
                  loop_coda_layers=24, kv_lora_rank=512, qk_rope_head_dim=64)
    spec = settings.compute_carry_spec({"text_config": config}, st, 78)
    assert spec.loop_passes == {l: 2 for l in range(26, 54)} and spec.n_apps == 106


def test_selection_survives_bf16_and_shorter_rows():
    S, k = 70, 9
    g = torch.Generator().manual_seed(3)
    scores = torch.rand(1, S, S, generator=g).masked_fill(~torch.ones(S, S, dtype=torch.bool).tril(), -1)
    indices = scores.topk(k, dim=-1).indices

    def mask(selected, n):
        m = torch.zeros(1, n, S, dtype=torch.bool).scatter_(-1, selected.long(), True)[..., :n]
        return m & torch.ones(n, n, dtype=torch.bool).tril()

    packed = pack_selection(indices, 12, torch.bfloat16)
    for n in (S, 33, k - 2):
        assert torch.equal(mask(unpack_selection(packed[:, :n].float(), k), n), mask(indices[:, :n], n))
    with pytest.raises(ValueError, match="missing or damaged"):
        unpack_selection(torch.zeros_like(packed), k)
    with pytest.raises(ValueError, match="do not fit"):
        pack_selection(indices, 8, torch.bfloat16)


@pytest.fixture
def single_thread():
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def text_config(hf, layout, **over):
    kw = dict(
        vocab_size=128, hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=LAYERS,
        num_attention_heads=4, num_key_value_heads=4, first_k_dense_replace=1, n_routed_experts=4,
        num_experts_per_tok=2, q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=16,
        v_head_dim=32, index_topk=TOPK, index_head_dim=32, index_n_heads=2, loop_prelude_layers=START,
        loop_layers=COUNT, loop_coda_layers=CODA, loop_swa_window=WINDOW, pad_token_id=0, eos_token_id=1,
        indexer_types=["full" if c == "F" else "shared" for c in layout],
        rope_parameters={"rope_type": "default", "rope_theta": 8000000.0, "mrope_section": [2, 3, 3]},
        use_cache=False,
    )
    cfg = hf.GlmLoopTextConfig(**{**kw, **over})
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"
    return cfg


def make_model(path, layout, dtype=torch.float32, **over):
    hf = pytest.importorskip("transformers.models.glm_loop.modeling_glm_loop")
    from safetensors.torch import save_file

    cfg = text_config(hf, layout, **over)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(106)
        ref = hf.GlmLoopForCausalLM(cfg).eval().requires_grad_(False)
        wide = copy.deepcopy(cfg)
        wide.num_hidden_layers += 1
        for key, value in (("layer_types", "indexed_attention"), ("indexer_types", "full"), ("mlp_layer_types", "sparse")):
            setattr(wide, key, [*getattr(wide, key), value])
        draft = hf.GlmLoopDecoderLayer(wide, LAYERS).eval().requires_grad_(False)
        for p in [*ref.parameters(), *draft.parameters()]:
            if p.dim() > 1:
                p.normal_(0, 0.09)      # large enough for the window, the selection and the gates to matter
            else:
                p.uniform_(0.6, 1.4)
        for layer in [*ref.model.layers, draft]:
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.e_score_correction_bias.uniform_(-0.04, 0.04)
            if layer.self_attn.indexer is not None:
                layer.self_attn.indexer.k_norm.bias.uniform_(-0.2, 0.2)
        for gate in ref.model.loop_damp_gates:
            gate.bias.uniform_(-0.5, 0.5)
        extra = {"eh_proj": torch.randn(cfg.hidden_size, 2 * cfg.hidden_size) * 0.05}
        for key in ("enorm", "hnorm", "shared_head.norm"):
            extra[key] = 1 + torch.randn(cfg.hidden_size) * 0.05

    names = {}
    for name, w in ref.state_dict().items():
        name = name.replace("model.loop_damp_gates.", "loop_region_gate_1_")
        names[name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name] = w
    prefix = f"model.language_model.layers.{LAYERS}."
    names.update({prefix + k: v for k, v in draft.state_dict().items()})
    names.update({f"{prefix}{k}.weight": v for k, v in extra.items()})
    names["model.visual.merger.proj.weight"] = torch.ones(4, 4)
    tensors = {}
    for name, w in names.items():
        w = w if name.endswith("e_score_correction_bias") else w.to(dtype)
        if ".mlp.experts." not in name:
            tensors[name] = w.clone()
            continue
        head, proj = name.rsplit(".", 1)
        for e, we in enumerate(w):
            if proj == "gate_up_proj":
                gate, up = we.chunk(2)
                tensors[f"{head}.{e}.gate_proj.weight"], tensors[f"{head}.{e}.up_proj.weight"] = gate.clone(), up.clone()
            else:
                tensors[f"{head}.{e}.down_proj.weight"] = we.clone()
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path / "model.safetensors")
    hf.GlmLoopConfig(text_config=cfg.to_dict(), vision_config={"depth": 1}, tie_word_embeddings=False).save_pretrained(path)

    (path / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab_size": cfg.vocab_size}))
    (path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}))
    doc = (settings.DIR / "glm_loop.json").read_text()
    doc = doc.replace(r"layers\\.78\\.", rf"layers\\.{LAYERS}\\.").replace("layers.78.", f"layers.{LAYERS}.")
    (path / "settings.json").write_text(doc)
    return SimpleNamespace(path=path, ref=ref, draft=draft, extra=extra, hf=hf, profile=path / "settings.json")


def open_arch(model, dtype=torch.float32):
    arch = load_arch(model.path, device="cpu", dtype=dtype, settings=settings.for_model(model.path, model.profile))
    assert isinstance(arch, GlmLoopArch) and arch.has_mtp
    return arch


@pytest.fixture(params=sorted(LAYOUTS))
def tiny(request, tmp_path, single_thread):
    model = make_model(tmp_path / "model", LAYOUTS[request.param])
    model.arch = open_arch(model)
    model.ids = torch.randint(0, 128, (ROWS, LENGTH), generator=torch.Generator().manual_seed(91))
    model.arch.configure_sequence_length(LENGTH)
    return model


def run_trunk(arch, ids, start=None):
    x = arch.embed(ids) if start is None else start
    for a, (l, _) in enumerate(arch.schedule):
        x = arch.run_layer(arch.build_layer(l), l, x, app=a)
    return x


@pytest.mark.parametrize("length", [3, WINDOW + 1, LENGTH])
def test_forward_backward_and_draft_layer(tiny, length):
    """In FP64, where any difference beyond the last bits is a difference in the computation."""
    arch, ref, ids = open_arch(tiny, torch.float64), tiny.ref.double(), tiny.ids[:, :length]
    draft, extra = tiny.draft.double(), {k: v.double() for k, v in tiny.extra.items()}
    exact = dict(rtol=1e-11, atol=1e-11)
    inputs = ref.model.embed_tokens(ids).requires_grad_()
    expected = ref.model(inputs_embeds=inputs).last_hidden_state
    start = arch.embed(ids).requires_grad_()
    got = arch.final(run_trunk(arch, ids, start))
    torch.testing.assert_close(got, expected, **exact)
    probe = torch.randn(got.shape, generator=torch.Generator().manual_seed(34)).double()
    grad = torch.autograd.grad(got, start, probe)[0]
    torch.testing.assert_close(grad[..., : arch.D], torch.autograd.grad(expected, inputs, probe)[0], **exact)
    assert not grad[..., arch.D :].count_nonzero()

    def norm(x, name):
        layer = tiny.hf.GlmLoopRMSNorm(arch.D, eps=arch.tc.rms_norm_eps)      # computes in FP32, whatever its input
        layer.weight.data = extra[name]
        return layer(x)

    emb = ref.model.embed_tokens(ids[:, 1:])
    x = F.linear(torch.cat([norm(emb, "enorm"), norm(expected[:, :-1], "hnorm")], dim=-1), extra["eh_proj"])
    y = draft(x, **arch.layer_kwargs(*x.shape[:2])["indexed_attention"])[0]
    torch.testing.assert_close(arch.run_mtp(arch.build_mtp(), got, ids), norm(y, "shared_head.norm"), **exact)


def test_real_window_and_long_rows(tmp_path, single_thread):
    """Window 128 and rows well past both the window and the selection."""
    model = make_model(tmp_path / "model", LAYOUTS["full_first"], loop_swa_window=128, index_topk=48)
    ids = torch.randint(0, 128, (1, 300), generator=torch.Generator().manual_seed(5))
    expected = model.ref.model(ids).last_hidden_state
    arch = open_arch(model)
    torch.testing.assert_close(arch.final(run_trunk(arch, ids)), expected)
    arch.tc.loop_swa_window = 127      # one token short
    arch._kw = {}
    assert (arch.final(run_trunk(arch, ids)) - expected).abs().max() > 1e-3


def test_bf16_with_reference_dtypes(tmp_path, single_thread):
    """In BF16 the gates' norm takes that type's epsilon, and the indexer's key norm stays FP32."""
    model = make_model(tmp_path / "model", LAYOUTS["full_first"], torch.bfloat16)
    ids = torch.randint(0, 128, (1, LENGTH), generator=torch.Generator().manual_seed(5))
    ref = bf16_reference(model.ref)
    arch = open_arch(model, torch.bfloat16)
    torch.testing.assert_close(arch.final(run_trunk(arch, ids)), ref.model(ids).last_hidden_state, rtol=0.04, atol=0.04)
    h, y = torch.randn(2, 1, 6, arch.D, dtype=torch.bfloat16).unbind(0)
    beta = torch.sigmoid(ref.model.loop_damp_gates[1](F.rms_norm(h, (arch.D,))))
    assert torch.equal(arch._blend(1, h, y), h + beta * (y - h))


def damage_selection(arch, x, a):
    lay = arch._layout(arch._select)
    x[..., lay["sel"] :] = pack_selection(torch.zeros(ROWS, LENGTH, 1, dtype=torch.int64), arch._select, x.dtype).repeat(
        1, 1, len(arch._group_start))


def damage_latents(arch, x, a):
    lay = arch._layout(arch._select)
    x[..., lay["kv"] : lay["sel"]] = 0


def damage_cycle(arch, x, a):
    lay = arch._layout(arch._select)
    x[..., lay["cycle"] : lay["cycle"] + arch.D] = 0


@pytest.mark.parametrize("damage", [damage_selection, damage_latents, damage_cycle])
def test_every_carried_part_is_read(tiny, damage):
    arch, ids = tiny.arch, tiny.ids
    expected = tiny.ref.model(ids).last_hidden_state
    x = arch.embed(ids)
    second = START + COUNT
    for a, (l, _) in enumerate(arch.schedule):
        if a == second + 1:
            damage(arch, x, a)
        x = arch.run_layer(arch.build_layer(l), l, x, app=a)
    assert (arch.final(x) - expected).abs().max() > 1e-3


def test_history_rebuilds_every_state(tiny):
    """H_out and the sensitivity pass store one entry per application; each state rebuilt from them must act the same."""
    arch, ids = tiny.arch, tiny.ids
    info = arch_schedule_info(arch)
    assert info.is_looped and info.has_history and len(info.sched) == LAYERS + COUNT
    x = arch.embed(ids)
    hist = {0: arch.history_out(x)}
    for a, (l, _) in enumerate(arch.schedule):
        packed = arch.history_pack(a, {j: hist[j] for js in arch.history_refs(a).values() for j in js})
        for start, width in arch.carry_fields(a):
            assert torch.equal(packed[..., start : start + width], x[..., start : start + width])
        layer = arch.build_layer(l)
        y = arch.run_layer(layer, l, x, app=a)
        assert torch.equal(arch.run_layer(layer, l, packed, app=a), y)
        x, hist[a + 1] = y, arch.history_out(y)
        assert hist[a + 1].shape[-1] == arch.history_width


# -- statistics against the reference -----------------------------------------------------------------------------------
def linears(layer):
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


def reference_inputs(ref, ids):
    """Sum of x x^T and the token count over every call of every linear in the reference's own forward pass."""
    sums, handles = {}, []
    for l, layer in enumerate(ref.model.layers):
        for name, mod in linears(layer).items():
            def hook(_m, inp, _out, key=(l, name)):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
                H, n, calls = sums.get(key, (0, 0, 0))
                sums[key] = (H + x.T @ x, n + len(x), calls + 1)
            handles.append(mod.register_forward_hook(hook))
    ref.model(ids)
    for h in handles:
        h.remove()
    return sums


def captured_inputs(arch, ids, passes=None):
    parts, calls, x = {}, {}, arch.embed(ids)
    for a, (l, cycle) in enumerate(arch.schedule):
        layer = arch.build_layer(l)
        hooks, ex = HessianHooks(layer), arch.experts(layer)
        rec = ExpertRecorder(ex) if ex is not None else None
        hooks.reset_call()
        x = arch.run_layer(layer, l, x, app=a)
        hooks.remove()
        if passes is None or cycle in passes:
            parts.setdefault(l, []).append(hooks.result())
        if rec is not None:
            rec.remove()
            calls.setdefault(l, []).extend(rec.calls)
    return {l: merge_results(p) for l, p in parts.items()}, calls


def compare_inputs(merged, sums):
    for (l, name), (H, n, _) in sums.items():
        lead = merged[l]["leader"][name]
        assert merged[l]["n"][lead] == n, (l, name)
        torch.testing.assert_close(merged[l]["H"][lead].double(), H / n, rtol=2e-4, atol=2e-5)


def test_input_hessians_sum_both_passes(tiny):
    sums = reference_inputs(tiny.ref, tiny.ids)
    tokens = tiny.ids.numel()
    for l in range(START, START + COUNT):
        # kv_b_proj runs once in the first pass; in the second it expands the window's latents and the first pass's
        # again. The adapter does the latter two in one call and must arrive at the sum of the three.
        assert sums[l, "self_attn.kv_b_proj"][1:] == (3 * tokens, 3)
        assert sums[l, "self_attn.q_b_proj"][1:] == (2 * tokens, 2)
        if (l, "self_attn.indexer.wq_b") in sums:      # selection happens in the first pass only
            assert sums[l, "self_attn.indexer.wq_b"][1:] == (tokens, 1)
    merged, calls = captured_inputs(tiny.arch, tiny.ids)
    compare_inputs(merged, sums)
    assert {l: len(c) for l, c in calls.items()} == {l: 2 if START <= l < START + COUNT else 1 for l in range(1, LAYERS)}


def test_kv_b_statistics_are_three_calls(tiny):
    """Written out: first-pass latents, the same latents again, second-pass latents. Rows begin with positions whose
    window is still shorter than its full width."""
    arch, l = tiny.arch, START + 1
    seen = []
    handle = tiny.ref.model.layers[l].self_attn.kv_b_proj.register_forward_hook(
        lambda _m, inp, _out: seen.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).double()))
    tiny.ref.model(tiny.ids)
    handle.remove()
    first, own, again = seen
    assert torch.equal(first, again) and not torch.allclose(first, own)
    want = (2 * first.T @ first + own.T @ own) / (3 * len(first))
    merged, _ = captured_inputs(arch, tiny.ids)
    got = merged[l]["H"][merged[l]["leader"]["self_attn.kv_b_proj"]].double()
    torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)
    once = (first.T @ first + own.T @ own) / (2 * len(first))
    assert (got - once).abs().max() > 1e-3 * want.abs().max()


@pytest.mark.parametrize("only", [0, 1])
def test_one_pass_alone_is_noticed(tiny, only):
    merged, _ = captured_inputs(tiny.arch, tiny.ids, passes={only})
    merged = {**{l: None for l in range(LAYERS)}, **merged}
    sums = {k: v for k, v in reference_inputs(tiny.ref, tiny.ids).items() if k[0] == START}
    with pytest.raises((AssertionError, KeyError, TypeError)):
        compare_inputs(merged, sums)


def test_expert_inputs_match_the_reference(tiny):
    seen = {}
    handles = [
        layer.mlp.experts.register_forward_pre_hook(lambda _m, args, l=l: seen.setdefault(l, []).append(args))
        for l, layer in enumerate(tiny.ref.model.layers) if hasattr(layer.mlp, "experts")
    ]
    tiny.ref.model(tiny.ids)
    for h in handles:
        h.remove()
    _, calls = captured_inputs(tiny.arch, tiny.ids)
    assert seen.keys() == calls.keys()

    def routed(idx, w):
        return torch.zeros(len(idx), 4).scatter_(1, idx.long(), w.float())

    for l, want in seen.items():
        assert len(want) == len(calls[l])
        for (x, idx, w), got in zip(want, calls[l]):
            torch.testing.assert_close(got[0], x.reshape(got[0].shape), rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(routed(got[1], got[2]), routed(idx, w), rtol=1e-4, atol=1e-5)


def calib_dir(path, ids):
    path.mkdir()
    torch.save(ids, path / "tokens.pt")
    meta = dict(rows=ids.shape[0], seq_len=ids.shape[1], ids_sha256=ids_sha256(ids))
    (path / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": "glm_loop", "base_rows": ids.shape[0],
        "files": {"tokens.pt": meta}, **meta,
    }))
    return dict(text_id="glm_loop", **meta)


def reference_output_gradients(ref, ids, seed=0):
    """Sum of g g^T over every call of every linear, with the labels the converter draws."""
    sums = {}
    for r in range(len(ids)):
        handles = []
        for l, layer in enumerate(ref.model.layers):
            for name, mod in linears(layer).items():
                def hook(_m, _inp, out, key=(l, name)):
                    if out.requires_grad:
                        def back(g):
                            g = g.reshape(-1, g.shape[-1]).double()
                            sums[key] = sums.get(key, 0) + g.T @ g
                        out.register_hook(back)
                handles.append(mod.register_forward_hook(hook))
        inputs = ref.model.embed_tokens(ids[r : r + 1]).requires_grad_()
        logits = ref(inputs_embeds=inputs).logits[0]
        grad, _ = hout.sampled_grad(logits, seed * hout.SEED_MUL + r)
        logits.backward(grad)
        for h in handles:
            h.remove()
    return sums


def test_output_statistics_sum_both_passes(tiny, tmp_path):
    arch, ids = tiny.arch, tiny.ids
    out = tmp_path / "hout"
    hout.build(arch, ids, out, text=calib_dir(tmp_path / "calib", ids), experts="loop")
    want = reference_output_gradients(tiny.ref, ids)
    compared = 0
    for l in range(LAYERS):
        doc = torch.load(out / f"layer{l:03d}.pt", weights_only=False)
        dims = doc.get(hout.HOUT_DENSE_TRIU_KEY) or {}
        for name, got in doc["dense"].items():
            got = hout.unpack_sym_triu_fast(got, int(dims[name])) if name in dims else got
            H = want[l, name]
            torch.testing.assert_close(got.double(), H, rtol=1e-3, atol=float(H.abs().max()) * 1e-4)
            compared += 1
        assert "self_attn.kv_a_proj_with_mqa" in doc["dense"] and "self_attn.kv_b_proj" in doc["dense"]
    assert compared >= 8 * LAYERS
    assert (out / "mtp.pt").is_file()


def test_output_gradient_reaches_the_first_pass_through_the_second(tiny):
    """If the second pass recomputed the latents instead of reading the carried ones, kv_a_proj would lose this part."""
    arch, ids, l = tiny.arch, tiny.ids, START
    x = arch.embed(ids)
    for a in range(l):
        x = arch.run_layer(arch.build_layer(a), a, x, app=a)
    x = arch.run_layer(arch.build_layer(l), l, x, app=l).detach().requires_grad_()
    y = x
    for a in range(l + 1, len(arch.schedule)):
        m = arch.schedule[a][0]
        y = arch.run_layer(arch.build_layer(m), m, y, app=a)
    grad = torch.autograd.grad(arch.final(y).square().sum(), x)[0]
    at = arch._layout(arch._select)["kv"]
    assert grad[..., at : at + arch._latent].abs().max() > 1e-6


def run_fisher(model, calib, out, **kw):
    return fisher_sens.run_fisher_sensitivity(
        model.path, calib, out, device="cpu", model_settings=str(model.profile),
        max_rows=ROWS, max_tokens=LENGTH, n_probes=2, **kw)


def fisher_sens_units(model):
    from fitq.budget.inspect_model import inspect_model

    return inspect_model(model.path, model_settings=str(model.profile), fmt="2.0-dev")["units"]


def compare_sensitivity(tiny, tmp_path, monkeypatch):
    """The streamed pass against one backward pass through the reference, per unit, probe and row: the wrong units."""
    calib_dir(tmp_path / "calib", tiny.ids)
    deltas, arrays = {}, []
    build, aggregate = fisher_sens._build_layer_standin_deltas, fisher_math.aggregate_linear_macro_kl

    def spy_build(layer, l, *args, **kw):
        got = build(layer, l, *args, **kw)
        linear = {id(m.weight): n for n, m in linears(layer).items()}
        for uid, params in got[1].items():
            if all(id(p) in linear for p in params):      # the experts are not linears here
                deltas[uid] = [(l, linear[id(p)], next(iter(got[0][id(p)].values())).clone()) for p in params]
        return got

    def spy_aggregate(a, *args, **kw):
        arrays.append(torch.as_tensor(a).clone())
        return aggregate(a, *args, **kw)

    monkeypatch.setattr(fisher_sens, "_build_layer_standin_deltas", spy_build)
    monkeypatch.setattr(fisher_math, "aggregate_linear_macro_kl", spy_aggregate)
    order = [u.uid for u in fisher_sens_units(tiny)]
    doc = run_fisher(tiny, tmp_path / "calib", tmp_path / "sens")["document"]
    monkeypatch.undo()
    streamed = dict(zip(order, arrays))      # one aggregation per unit, in the units' order

    ref = tiny.ref
    units = {uid: [(ref.model.layers[l].get_submodule(n), dW) for l, n, dW in mods] for uid, mods in deltas.items()}
    whole = fisher_sens.score_module_fisher_1bwd(
        lambda ids: ref(inputs_embeds=ref.model.embed_tokens(ids).requires_grad_()).logits, units, tiny.ids, n_probes=2,
    )["units"]
    assert whole.keys() <= doc["units"].keys()
    want = {uid: torch.as_tensor(res["a_signed"]) for uid, res in whole.items()}
    assert sum(bool(w.any()) for w in want.values()) >= 6 * LAYERS
    return {uid for uid, w in want.items() if (streamed[uid] - w).abs().max() > 2e-3 * w.abs().max() + 1e-9}


def test_sensitivity_matches_the_whole_model(tiny, tmp_path, monkeypatch):
    assert not compare_sensitivity(tiny, tmp_path, monkeypatch)


def test_sensitivity_of_one_pass_alone_is_noticed(tiny, tmp_path, monkeypatch):
    units, seen = fisher_sens._map_linear_modules_to_units, set()

    def second_pass_only(layer, *args):
        dense, experts = units(layer, *args)
        l = layer.self_attn.layer_idx
        dense = {} if l in seen else dense      # the backward sweep meets the second pass first
        seen.add(l)
        return dense, experts

    monkeypatch.setattr(fisher_sens, "_map_linear_modules_to_units", second_pass_only)
    wrong = compare_sensitivity(tiny, tmp_path, monkeypatch)
    assert {int(uid[1:].split(".")[0]) for uid in wrong} == set(range(START, START + COUNT))


def test_direct_probe_runs_through_the_loop(tiny, tmp_path, monkeypatch):
    """The finite-step method, the default for looped models: every unit of the loop moves the output, and the result
    does not depend on how many perturbed streams run together."""
    from fitq.budget import looped_hybrid_sens

    calib_dir(tmp_path / "calib", tiny.ids)
    results = []
    for batch in ("1", "3"):
        monkeypatch.setenv("FITQ_QBG_STREAM_BATCH", batch)
        results.append(looped_hybrid_sens.run_looped_qbg_direct(
            tiny.path, tmp_path / "calib", model_settings=str(tiny.profile), device="cpu", qbg_rows=ROWS,
            qbg_max_tokens=LENGTH, seed=5)["stream_kl_sums"])
    one, three = results
    assert one.keys() == three.keys()
    for key, value in one.items():
        value = torch.as_tensor(value)
        torch.testing.assert_close(torch.as_tensor(three[key]), value, rtol=1e-3, atol=1e-6)
        assert value.isfinite().all()
    for l in range(START, START + COUNT):
        for kind in ("dense", "exp"):
            assert min(one[f"qbg_{kind}_L{l:02d}"]) > 0


def test_direct_probe_refuses_a_layer_that_cannot_fit():
    layer = 9_870_000_000
    cpu = torch.device("cpu")
    with pytest.raises(fisher_sens.FisherSensitivityError, match="--sensitivity-method fisher"):
        check_direct_probe_memory(layer, cpu, free_bytes=100 << 30, shared_memory=True)
    check_direct_probe_memory(layer, cpu, free_bytes=112 << 30, shared_memory=True)
    check_direct_probe_memory(layer, cpu, free_bytes=96 << 30, shared_memory=False)


# -- conversion ----------------------------------------------------------------------------------------------------------
RUN = "from fitq.convert.runtime import ux; ux.reap_stale_fitq_shm = lambda **kw: []\n"
# Kill the process right after or right before a named step of the second pass of the loop's middle layer.
CRASH = """
import os
from fitq.convert import driver
from fitq.convert.runtime import atomic
point = os.environ["CRASH_AT"]
if point == "after_merge":
    merge = driver.merge_loop_applications
    def patched(l, *args, **kw):
        got = merge(l, *args, **kw)
        if l == 3:
            os._exit(99)
        return got
    driver.merge_loop_applications = patched
elif point == "before_delete":
    drop = driver.drop_loop_state
    def patched(work, l, capd):
        if l == 3 and (work / "layers/L003.pt").is_file():
            os._exit(99)
        drop(work, l, capd)
    driver.drop_loop_state = patched
else:
    save = atomic.atomic_write_json
    def patched(path, obj, *args, **kw):
        before = point.startswith("before_state_")
        if path.name == "state.json" and obj.get("next") == int(point.rsplit("_", 1)[1]):
            if not before:
                save(path, obj, *args, **kw)
            os._exit(99)
        save(path, obj, *args, **kw)
    atomic.atomic_write_json = patched
    driver.atomic_write_json = patched
driver.main()
"""


def convert(model, calib, root, label, rc=0, script="from fitq.convert import driver; driver.main()", env=None, extra=()):
    cmd = [sys.executable, "-c", RUN + script, "--model", str(model.path), "--model-settings", str(model.profile),
           "--text", str(calib), "--calib-n", str(ROWS), "--calib-bs", "1", "--coverage", "none", "--format", "2.0-dev",
           "--bits", "4", "--code", "fq4", "--rounding", "onesided", "--head", "int8row", "--mtp", "omit",
           "--device", "cpu", "--write-procs", "1", "--threads", "1",
           *(x for r in ("attn", "indexer", "mlp", "experts", "shared") for x in ("--role-code", f"{r}=plain8")),
           "--out", str(root / label), "--work", str(root / f"{label}_work"), *extra]
    full_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", FITQ_SHM_STREAMS="0", FITQ_SHARED_EXPERTS="0", **(env or {}))
    proc = subprocess.run(cmd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    assert proc.returncode == rc, proc.stdout[-6000:]
    return proc.stdout


def digest(root, label):
    from fitq.format.container import MANIFEST_NAME
    from tests.test_speed_s6_moe_pipe import _logical_fitq_digest

    got = _logical_fitq_digest(root / label / MANIFEST_NAME)
    assert got[1]
    return got


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    root = tmp_path_factory.mktemp("glm_loop_convert")
    model = make_model(root / "model", LAYOUTS["full_first"], torch.bfloat16)
    ids = torch.randint(0, 128, (ROWS, LENGTH), generator=torch.Generator().manual_seed(91))
    calib_dir(root / "calib", ids)
    log = convert(model, root / "calib", root, "clean", extra=("--keep-work",))
    return SimpleNamespace(root=root, model=model, calib=root / "calib", log=log, digest=digest(root, "clean"))


def test_conversion_encodes_each_layer_once(converted):
    from fitq.format.container import MANIFEST_NAME, read
    from safetensors import safe_open

    c = converted
    for l in range(LAYERS):
        looped = START <= l < START + COUNT
        assert c.log.count(f"  layer {l}: statistics of applications [{l}, {l + COUNT}] merged") == int(looped)
        assert c.log.count(f"  layer {l} application {l}: expert calls kept") == int(looped)
    with safe_open(c.model.path / "model.safetensors", "pt") as f, read(c.root / "clean" / MANIFEST_NAME) as got:
        gates = [n for n in f.keys() if n.startswith("loop_region_gate")]
        assert len(gates) == 4
        for name in gates:
            assert torch.equal(got.exact_tensor(name), f.get_tensor(name)), name


@pytest.mark.parametrize("extra", [(), ("--capture-spill",), ("--capture-spill", "--coverage", "auto", "--moe-cover-n", "60", "--keep-work")])
def test_kept_calls_and_running_sums_give_the_same_package(converted, tmp_path, extra):
    """Which of the two is smaller only depends on the calibration's length, so it must not show in the result. With a
    coverage pool each application also has its own quota of extra tokens per expert."""
    c, calib = converted, converted.calib
    if "auto" in extra:
        ids = torch.randint(0, 128, (3 * ROWS, LENGTH), generator=torch.Generator().manual_seed(17))
        calib = tmp_path / "calib"
        calib_dir(calib, ids)
        meta = json.loads((calib / "manifest.json").read_text())
        (calib / "manifest.json").write_text(json.dumps({**meta, "base_rows": ROWS}))
    kept = convert(c.model, calib, tmp_path, "kept", extra=extra)
    assert "expert calls kept" in kept
    if "auto" in extra:
        coverage = json.loads((tmp_path / "kept_work/state.json").read_text())["coverage"]
        assert all(coverage[f"{l}.a{a}"]["tokens_topup"] > 0 for l, a in ((2, 2), (2, 5), (3, 3), (3, 6)))
    script = "from fitq.convert import driver, moe_pipe; moe_pipe._loop_sums_bytes = lambda ex: 0; driver.main()"
    sums = convert(c.model, calib, tmp_path, "sums", script=script, extra=extra)
    assert "online ExpertTap accumulated" in sums and "expert calls kept" not in sums
    assert digest(tmp_path, "kept") == digest(tmp_path, "sums")
    assert ("auto" in extra) == (digest(tmp_path, "kept") != c.digest)
    assert not list(tmp_path.glob("*_work/**/loop.L*"))


# application 3 and 6 are the middle loop layer's two passes
@pytest.mark.parametrize("point", ["after_state_4", "after_state_6", "after_merge", "before_state_7", "before_delete"])
def test_resume_inside_the_loop(converted, point):
    c = converted
    label = f"crash_{point}"
    convert(c.model, c.calib, c.root, label, rc=99, script=CRASH, env={"CRASH_AT": point})
    work = c.root / f"{label}_work"
    state = json.loads((work / "state.json").read_text())
    assert state["carry_storage"]
    assert (work / "layers/L003.pt").is_file() == (point in ("before_state_7", "before_delete"))
    assert list((work / "loop").glob("L003.*"))
    log = convert(c.model, c.calib, c.root, label)
    assert "resuming at layer" in log
    assert digest(c.root, label) == c.digest
    assert not list(work.glob("loop/L*")) and not list(c.root.glob(f"{label}*/**/loop.L*"))


@pytest.mark.parametrize("lost", ["first pass inputs", "first pass experts"])
def test_conversion_changes_when_one_pass_is_lost(converted, lost):
    c = converted
    script = """
from fitq.convert import driver
merge = driver.merge_loop_applications
def patched(l, ai, hres, calls, ex=None, **kw):
    got = merge(l, ai, hres, calls, ex, **kw)
    return %s if l == LAYER else got
driver.merge_loop_applications = patched
driver.main()
""" % ("(hres, *got[1:])" if lost.endswith("inputs") else "(got[0], calls, None, None)")
    label = "lost_" + lost.split()[-1]
    convert(c.model, c.calib, c.root, label, script=script.replace("LAYER", "3"))
    assert digest(c.root, label) != c.digest
    if lost.endswith("inputs"):      # layer 2's indexer runs in the first pass only: the encoder stops by itself
        log = convert(c.model, c.calib, c.root, label + "_2", rc=1, script=script.replace("LAYER", "2"))
        assert "indexer.wq_b" in log and "never ran during calibration" in log


def bf16_reference(ref):
    """A BF16 copy with the reference's own exceptions: rotary buffers and the indexers' key norm stay FP32."""
    out = copy.deepcopy(ref).to(torch.bfloat16)
    for name, b in ref.named_buffers():
        owner, _, leaf = name.rpartition(".")
        setattr(out.get_submodule(owner), leaf, b.clone())
    for layer in out.model.layers:
        if layer.self_attn.indexer is not None:
            layer.self_attn.indexer.k_norm.float()
    return out


def test_evaluation_of_the_package(converted):
    """`fitq eval` against the package's decoded weights run in the Transformers model itself."""
    from fitq.eval import evaluate_checkpoint
    from fitq.format.container import MANIFEST_NAME, read

    c = converted
    got = evaluate_checkpoint(c.model.path, c.root / "clean", [str(c.calib)], rows=ROWS, seq_len=LENGTH, device="cpu",
                              activation="a16", model_settings=str(c.model.profile), batch_size=1, quiet=True, ref_cache=None)
    assert got["layers_evaluated"] == LAYERS + COUNT

    clean = bf16_reference(c.model.ref)
    coded, encoded = copy.deepcopy(clean), 0
    params = dict(coded.named_parameters())
    with read(c.root / "clean" / MANIFEST_NAME) as f, torch.no_grad():
        for name in f.tensors:
            if not name.startswith(("model.language_model.", "lm_head")) or f.entry(name)["kind"] == "exact":
                continue
            target = name.replace("model.language_model.", "model.")
            head, _, tail = target.partition(".mlp.experts.")
            if tail:
                e, proj = tail.split(".")[:2]
                params[f"{head}.mlp.experts.{proj}_proj"][int(e)].copy_(f.weight(name))
            else:
                params[target].copy_(f.weight(name))
            encoded += 1
    assert encoded > 14 * LAYERS
    ids = torch.load(c.calib / "tokens.pt")
    p, q = (torch.log_softmax(m(ids).logits[:, :-1].double(), dim=-1) for m in (clean, coded))
    kl = float((p.exp() * (p - q)).sum(-1).mean())
    assert got["metrics"]["kl_mean"] == pytest.approx(kl, rel=0.1)


def test_dry_run(converted, tmp_path):
    c = converted
    proc = subprocess.run(
        [sys.executable, "-m", "fitq", "quantize", "--model", str(c.model.path), "--model-settings", str(c.model.profile),
         "--bpw", "4.0", "--out", str(tmp_path / "out"), "--calib", str(c.calib), "--dry-run"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-3000:]
    plan = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert "convert" in [stage["name"] for stage in plan["stages"]] and not (tmp_path / "out").exists()


def test_plan_covers_the_checkpoint(converted):
    from fitq.budget.inspect_model import inspect_model

    info = inspect_model(converted.model.path, model_settings=str(converted.model.profile), fmt="2.0-dev")
    assert info["loop_passes"] and info["is_moe"]
    assert {u.layer for u in info["units"] if u.layer is not None and u.layer >= 0} >= set(range(LAYERS))
