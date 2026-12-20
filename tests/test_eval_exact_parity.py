# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Eval-vs-serving exact-tensor parity, nn.Linear subclass A8 routing, and has_history / has_ple tests."""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.numpy import save_file

from fitq import eval as fq_eval
from fitq import eval_shards as fq_eval_shards
from fitq.convert import settings as fq_settings
from fitq.convert.families import (
    CODE_PATHS,
    FamilyAdapter,
    _FAMILY_CLASSES,
    dispatch_grouped_experts,
    load_arch,
    register_family,
    topk_lowest,
)
from fitq.convert.runner import arch_has_ple_cache
from fitq.eval_text import EvalError
from fitq.eval_weights import _apply_hx_layer
from fitq.format.container import HxFile, write as write_fitq
from fitq.format.hadamard import RHT, name_seed, rotate_weight
from fitq.format.header import Names, rht_from_signs
from fitq.format.records import ExactTensor, Plain8Tensor, SignVector


class _TinyRouter(nn.Module):
    def __init__(self, E: int, D: int):
        super().__init__()
        self.top_k = 2
        self.weight = nn.Parameter(torch.empty(E, D))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(E, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        flat = x.reshape(-1, self.weight.shape[1])
        logits = F.linear(flat.float(), self.weight.float())
        scores = logits.sigmoid()
        idx = topk_lowest(scores + self.e_score_correction_bias.float(), self.top_k)[1]
        val = scores.gather(1, idx)
        val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, val.to(x.dtype), idx


class _TinyExperts(nn.Module):
    _custom_forward = True

    def __init__(self, E: int, D: int, I: int):
        super().__init__()
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(torch.empty(E, 2 * I, D))
        self.down_proj = nn.Parameter(torch.empty(E, D, I))
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        return dispatch_grouped_experts(self, x, idx, wts, accum_dtype=torch.float32)


class _TinyExactLayer(nn.Module):
    def __init__(self, D: int, E: int, I: int):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(D, eps=1e-6)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(D, D, bias=True)
        self.self_attn.o_proj = nn.Linear(D, D, bias=False)
        self.linear_attn = nn.Module()
        self.linear_attn.A_log = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.linear_attn.dt_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.linear_attn.tiny_gate = nn.Linear(D, 4, bias=False)
        self.post_attention_layernorm = nn.RMSNorm(D, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.gate = _TinyRouter(E, D)
        self.mlp.experts = _TinyExperts(E, D, I)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        a = self.self_attn.o_proj(F.silu(self.self_attn.q_proj(h)))
        ssm_gain = (self.linear_attn.tiny_gate(h) * self.linear_attn.A_log.exp() + self.linear_attn.dt_bias).mean(
            dim=-1, keepdim=True
        ).sigmoid()
        h2 = x + a * ssm_gain
        m_in = self.post_attention_layernorm(h2)
        _, w, idx = self.mlp.gate(m_in)
        routed = self.mlp.experts(m_in.reshape(-1, m_in.shape[-1]), idx, w).view_as(h2)
        return h2 + routed


class _TinyHCHead(nn.Module):
    def __init__(self, D: int):
        super().__init__()
        self.hc_head_scale = nn.Parameter(torch.ones(D, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * self.hc_head_scale.float()).to(x.dtype)


def _write_exact_fitq(
    out_dir: Path,
    orig_dir: Path,
    st,
    tensors: dict[str, np.ndarray],
    *,
    mutations: dict[str, np.ndarray] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text((orig_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    recs = []
    muts = mutations or {}
    for k in sorted(tensors):
        arr = muts.get(k, tensors[k])
        role, _ = st.classify(k)
        recs.append(ExactTensor(k, torch.from_numpy(arr.copy()), role=role))
    names = Names(**st.record_names())
    fitq_path = out_dir / "model.fitq"
    write_fitq(
        fitq_path,
        recs,
        {"snapshot": "1.0", "partial": None, "names": names.as_dict(), "source": {"model_type": st.name}},
    )
    return fitq_path


def test_eval_exact_tensor_parity_and_planted_faults(tmp_path: Path):
    """Unmodified exact tensors give 0.0 KL; mutating any exact tensor visibly changes KL while leaving ref_f intact."""
    D, E, I, V, L = 32, 4, 32, 64, 2
    cp_name = "_test_exact_parity_arch"

    @register_family(cp_name)
    class _ExactParityArch(FamilyAdapter):
        CODE_PATH = cp_name

        def _load_config(self):
            raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
            return raw, raw["model_type"], types.SimpleNamespace(**raw)

        def _import_transformers_module(self):
            return None

        def _resolve_classes(self) -> None:
            self.Layer, self.Norm, self.Rot = _TinyExactLayer, nn.RMSNorm, None

        def _configure_text_config(self) -> None:
            pass

        def _load_ends(self) -> None:
            self.embed_w = self.ck.get(self.st.embedding_name).to(self.dev, self.dtype)
            n = nn.RMSNorm(D, eps=1e-6).to(self.dev, self.dtype)
            n.weight.data.copy_(self.ck.get(self.st.final_norm_name).to(self.dev, self.dtype))
            self.norm = n.eval().requires_grad_(False)
            hc = _TinyHCHead(D).to(self.dev)
            hc.hc_head_scale.data.copy_(self.ck.get("model.hc_head.hc_head_scale").to(self.dev, torch.float32))
            self.hc_head = hc.eval().requires_grad_(False)

        def new_layer(self, l: int) -> nn.Module:
            return _TinyExactLayer(D, E, I)

        def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                      ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
            return layer(x)

        def final(self, x: torch.Tensor) -> torch.Tensor:
            return self.norm(self.hc_head(x.to(self.dev)))

    json_path = tmp_path / "exact_parity.json"
    orig_dir = tmp_path / "orig_model"
    orig_dir.mkdir()
    try:
        profile = {
            "format": "fitq-model/1",
            "name": cp_name,
            "verified": False,
            "match": {"model_type": [cp_name]},
            "prefix": "model.",
            "roles": [
                {"role": "attn", "match": r"{layer}self_attn\.(q_proj|o_proj)\.weight$", "kind": "packed"},
                {"role": "exact_misc", "match": r"{layer}self_attn\.q_proj\.bias$", "kind": "exact"},
                {"role": "exact_misc", "match": r"{layer}linear_attn\.(A_log|dt_bias|tiny_gate\.weight)$", "kind": "exact"},
                {"role": "norms", "match": r"{layer}(input_layernorm|post_attention_layernorm)\.weight$", "kind": "exact"},
                {"role": "router", "match": r"{layer}mlp\.gate\.(weight|e_score_correction_bias)$", "kind": "exact"},
                {"role": "experts", "match": r"{layer}mlp\.experts\.(gate_up_proj|down_proj)$", "kind": "packed"},
                {"role": "mixer_final", "match": r"{prefix}hc_head\.hc_head_scale$", "kind": "exact"},
                {"role": "norms", "match": r"{prefix}norm\.weight$", "kind": "exact"},
                {"role": "embedding", "match": r"{prefix}embed_tokens\.weight$", "kind": "exact"},
                {"role": "head", "match": r"^lm_head\.weight$", "kind": "exact"},
            ],
            "linear_roles": {
                "self_attn.q_proj": "attn",
                "self_attn.o_proj": "attn",
                "linear_attn.tiny_gate": "exact_misc",
            },
            "rounding": {"onesided": [], "shared_expert_inputs": []},
            "engine_groups": [],
            "budget": {"groups": {}, "group_patterns": []},
            "architecture": {
                "code_path": cp_name,
                "transformers_module": None,
                "classes": {},
                "text_config": None,
                "layer_types": {"full_attention": "create_causal_mask"},
                "default_layer_type": "full_attention",
                "moe": True,
                "experts": {"module": "mlp.experts", "router": "mlp.gate", "layout": "fused_gate_up"},
                "embedding": "embed_tokens.weight",
                "final_norm": "norm.weight",
                "head": "lm_head.weight",
                "drafting": None,
                "no_grad_linears": [],
                "inmemory": False,
            },
            "config_keys": {"layers": ["num_hidden_layers"], "hidden_size": ["hidden_size"]},
            "chat_template": {"file": None, "roles": {}, "tool_call": {}, "stop": []},
            "sampling": {"thinking": None, "plain": None, "template_kwargs": {}, "source": "test"},
            "memory": {"kv_bytes_per_token": "0", "state_gib_per_seq": 0.0, "runtime_base_gib": 1.0},
        }
        json_path.write_text(json.dumps(profile), encoding="utf-8")
        cfg = {"model_type": cp_name, "num_hidden_layers": L, "hidden_size": D, "vocab_size": V, "tie_word_embeddings": False}
        (orig_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (orig_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

        rng = np.random.default_rng(123)
        tensors: dict[str, np.ndarray] = {
            "model.embed_tokens.weight": (rng.standard_normal((V, D)) * 0.4).astype(np.float32),
            "model.norm.weight": (1.0 + rng.standard_normal((D,)) * 0.1).astype(np.float32),
            "model.hc_head.hc_head_scale": (1.0 + rng.standard_normal((D,)) * 0.1).astype(np.float32),
            "lm_head.weight": (rng.standard_normal((V, D)) * 0.4).astype(np.float32),
        }
        for l in range(L):
            p = f"model.layers.{l}."
            tensors[p + "input_layernorm.weight"] = (1.0 + rng.standard_normal((D,)) * 0.1).astype(np.float32)
            tensors[p + "post_attention_layernorm.weight"] = (1.0 + rng.standard_normal((D,)) * 0.1).astype(np.float32)
            tensors[p + "self_attn.q_proj.weight"] = (rng.standard_normal((D, D)) * 0.25).astype(np.float32)
            tensors[p + "self_attn.q_proj.bias"] = (rng.standard_normal((D,)) * 0.1).astype(np.float32)
            tensors[p + "self_attn.o_proj.weight"] = (rng.standard_normal((D, D)) * 0.25).astype(np.float32)
            tensors[p + "linear_attn.A_log"] = (rng.standard_normal((4,)) * 0.2).astype(np.float32)
            tensors[p + "linear_attn.dt_bias"] = (rng.standard_normal((4,)) * 0.2).astype(np.float32)
            tensors[p + "linear_attn.tiny_gate.weight"] = (rng.standard_normal((4, D)) * 0.25).astype(np.float32)
            tensors[p + "mlp.gate.weight"] = (rng.standard_normal((E, D)) * 0.4).astype(np.float32)
            tensors[p + "mlp.gate.e_score_correction_bias"] = (rng.standard_normal((E,)) * 0.2).astype(np.float32)
            tensors[p + "mlp.experts.gate_up_proj"] = (rng.standard_normal((E, 2 * I, D)) * 0.25).astype(np.float32)
            tensors[p + "mlp.experts.down_proj"] = (rng.standard_normal((E, D, I)) * 0.25).astype(np.float32)
        save_file(tensors, str(orig_dir / "model.safetensors"))

        st = fq_settings.for_model(orig_dir, file=json_path)
        torch.manual_seed(9)
        ids = torch.randint(0, V, (3, 16), dtype=torch.int64)
        tok_path = tmp_path / "eval_ids.pt"
        torch.save(ids, tok_path)

        # (a) Unmodified exact checkpoint -> 0.0 KL diff
        clean_dir = tmp_path / "fitq_clean"
        _write_exact_fitq(clean_dir, orig_dir, st, tensors)
        rep_clean = fq_eval.evaluate_checkpoint(
            orig_dir, clean_dir, [str(tok_path)],
            rows=3, seq_len=16, batch_size=3, activation="a16",
            device="cpu", dtype="fp32", model_settings=json_path,
            quiet=True,
        )
        assert rep_clean["metrics"]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
        assert rep_clean["metrics"]["top1_match"] == pytest.approx(1.0)
        base_ppl_orig = rep_clean["metrics"]["ppl_orig"]

        # (b) Planted faults: mutating each exact tensor class MUST visibly change KL while keeping ppl_orig untouched
        fault_cases = [
            ("layer_rmsnorm", {"model.layers.0.input_layernorm.weight": -tensors["model.layers.0.input_layernorm.weight"] * 3.0}),
            ("final_rmsnorm", {"model.norm.weight": -tensors["model.norm.weight"] * 4.0}),
            ("moe_router", {
                "model.layers.0.mlp.gate.weight": -tensors["model.layers.0.mlp.gate.weight"] * 5.0,
                "model.layers.0.mlp.gate.e_score_correction_bias": np.array([10.0, -10.0, 10.0, -10.0], dtype=np.float32),
            }),
            ("hc_head", {"model.hc_head.hc_head_scale": -tensors["model.hc_head.hc_head_scale"] * 4.0}),
            ("exact_embed", {"model.embed_tokens.weight": -tensors["model.embed_tokens.weight"] * 3.0}),
            ("ssm_a_log_bias", {
                "model.layers.1.linear_attn.A_log": np.full((4,), 4.0, dtype=np.float32),
                "model.layers.1.self_attn.q_proj.bias": np.full((D,), 3.0, dtype=np.float32),
            }),
            ("protect_tiny_linear", {
                "model.layers.0.linear_attn.tiny_gate.weight": -tensors["model.layers.0.linear_attn.tiny_gate.weight"] * 6.0,
            }),
        ]
        for label, mut in fault_cases:
            bad_dir = tmp_path / f"fitq_bad_{label}"
            _write_exact_fitq(bad_dir, orig_dir, st, tensors, mutations=mut)
            rep_bad = fq_eval.evaluate_checkpoint(
                orig_dir, bad_dir, [str(tok_path)],
                rows=3, seq_len=16, batch_size=3, activation="a16",
                device="cpu", dtype="fp32", model_settings=json_path,
                quiet=True,
            )
            assert rep_bad["metrics"]["kl_mean"] > 0.01, f"planted exact fault {label!r} produced KL={rep_bad['metrics']['kl_mean']}"
            # Reference logits (ref_f / orig_h) MUST remain strictly untouched at original HF weights!
            assert rep_bad["metrics"]["ppl_orig"] == pytest.approx(base_ppl_orig, rel=1e-6), (
                f"planted exact fault {label!r} leaked into ref_f / ppl_orig!"
            )

        # (c) Shape mismatch planted fault on exact norm MUST raise EvalError
        bad_shape_dir = tmp_path / "fitq_bad_shape"
        _write_exact_fitq(bad_shape_dir, orig_dir, st, tensors, mutations={
            "model.layers.0.input_layernorm.weight": np.ones((D + 4,), dtype=np.float32),
        })
        with pytest.raises(EvalError, match="exact tensor shape mismatch"):
            fq_eval.evaluate_checkpoint(
                orig_dir, bad_shape_dir, [str(tok_path)],
                rows=3, seq_len=16, batch_size=3, activation="a16",
                device="cpu", dtype="fp32", model_settings=json_path,
                quiet=True,
            )
    finally:
        CODE_PATHS.pop(cp_name, None)
        _FAMILY_CLASSES.pop(cp_name, None)
        fq_settings._FILES.pop(json_path.resolve(), None)
        fq_settings._MODELS.pop(orig_dir.resolve(), None)


def test_isinstance_nn_linear_preserves_custom_grouped_linear_a8_path(tmp_path: Path):
    """Standard nn.Linear subclasses use _bind_a8_linear; custom-forward subclasses (GroupedLinear) keep custom forward + A8 hook."""
    class _PlainLinearSubclass(nn.Linear):
        pass

    class _GroupedLinear(nn.Linear):
        def __init__(self, n_groups: int, group_in: int, o_rank: int):
            super().__init__(group_in, n_groups * o_rank, bias=False)
            self.n_groups, self.o_rank = n_groups, o_rank

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.weight.view(self.n_groups, self.o_rank, self.in_features)
            return torch.einsum("bsgd,grd->bsgr", x, w).flatten(2)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.plain_sub = _PlainLinearSubclass(32, 32, bias=False)
            self.grouped = _GroupedLinear(2, 16, 8)

    torch.manual_seed(11)
    layer = _Layer()
    w_plain = torch.randn(32, 32, dtype=torch.float32) * 0.2
    w_grp = torch.randn(16, 16, dtype=torch.float32) * 0.2

    u_plain = RHT(32, name_seed("L0.in.plain_sub", 0), device="cpu")
    u_grp = RHT(16, name_seed("L0.in.grouped", 0), device="cpu")
    u_id16 = rht_from_signs(16, 1, None, "cpu")
    u_id32 = rht_from_signs(32, 1, None, "cpu")

    def _pack_p8(name: str, W: torch.Tensor, U: RHT, V: RHT, sign_key: str):
        Wr = rotate_weight(W, U, V)
        s_row = (Wr.abs().amax(dim=-1) / 127.0).clamp_min(1e-6).to(torch.float16)
        q = torch.round(Wr / s_row.float().unsqueeze(-1)).clamp(-127, 127)
        u8 = (q.to(torch.int32) + 128).to(torch.uint8)
        return [
            SignVector(sign_key, (U.signs < 0).cpu(), int(U.b)),
            Plain8Tensor(name, 0, tuple(W.shape), u8, s_row, sign_key, int(U.b), None, 1, role="attn"),
        ]

    recs = [
        *_pack_p8("model.layers.0.plain_sub.weight", w_plain, u_plain, u_id32, "L0.in.plain_sub"),
        *_pack_p8("model.layers.0.grouped.weight", w_grp, u_grp, u_id16, "L0.in.grouped"),
    ]
    fitq_path = tmp_path / "sub_linear.fitq"
    test_names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight").as_dict()
    write_fitq(fitq_path, recs, {"snapshot": "1.0", "partial": None, "names": test_names, "source": {"model_type": "test"}})

    arch = types.SimpleNamespace(layer_prefix=lambda l: f"model.layers.{l}.")
    with HxFile(fitq_path, device="cpu") as hx:
        applied, a8_bound = _apply_hx_layer(arch, layer, 0, hx, hx.linear_names(), activation="a8")
    assert applied == 2 and a8_bound == 2
    # Plain subclass got bound _fwd (instance dict override) and runs cleanly on [B, S, 32]
    assert "forward" in layer.plain_sub.__dict__
    y_plain = layer.plain_sub(torch.randn(1, 4, 32))
    assert y_plain.shape == (1, 4, 32) and torch.isfinite(y_plain).all()
    # Custom grouped subclass MUST NOT have its forward clobbered — it uses pre-hook on 4D [B, S, G, D] input!
    assert "forward" not in layer.grouped.__dict__
    assert len(layer.grouped._forward_pre_hooks) == 1
    y_grp = layer.grouped(torch.randn(1, 4, 2, 16))
    assert y_grp.shape == (1, 4, 16) and torch.isfinite(y_grp).all()


def test_has_history_and_has_ple_not_broken_by_base_class_methods():
    """has_history & has_ple must be False on dense Llama/Qwen3.8 and True on Inkling/Qwen4 PLE (not always-True hasattr!)."""
    from fitq.convert.families.decoder import DecoderArch
    from fitq.convert.families.inkling2 import Inkling2LoopArch

    # Real FamilyAdapter subclasses ALL inherit FamilyAdapter.history_refs & FamilyAdapter.ple_cache!
    assert hasattr(DecoderArch, "history_refs")
    assert hasattr(DecoderArch, "ple_cache")

    # Instantiate lightweight shells without loading checkpoint weights
    models_dir = Path(__file__).resolve().parent.parent / "fitq" / "format" / "models"

    def _shell(cls, settings_obj):
        obj = cls.__new__(cls)
        obj.st = settings_obj
        obj.tc = types.SimpleNamespace(_attn_implementation="sdpa")
        return obj

    llama_arch = _shell(DecoderArch, fq_settings.for_config({"model_type": "llama"}))
    qwen38_arch = _shell(DecoderArch, fq_settings.load(models_dir / "qwen3_8_27b.json"))
    qwen4_ple_arch = _shell(DecoderArch, fq_settings.for_config({"model_type": "qwen4_moe"}))
    inkling_arch = _shell(Inkling2LoopArch, fq_settings.for_config({"model_type": "inkling2_loop"}))

    # Dense Llama & Qwen3.8: has_history == False, eager_or_history == False, has_ple == False
    for arch in (llama_arch, qwen38_arch):
        assert arch.has_history is False
        assert fq_eval_shards.arch_has_history(arch) is False
        assert fq_eval_shards.arch_uses_eager_or_history(arch) is False
        assert fq_eval._arch_uses_eager_or_history(arch) is False
        assert arch_has_ple_cache(arch) is False
        # 1-GPU 16K eff_bs on 60 GiB free VRAM must NOT be throttled to 1 (matches multi-GPU!)
        assert fq_eval_shards.batch_size_from_free_bytes(
            None, 16384, 60 << 30, eager_or_history=fq_eval._arch_uses_eager_or_history(arch)
        ) == 2

    # Inkling-2: has_history == True, eager_or_history == True, has_ple == False
    assert inkling_arch.has_history is True
    assert fq_eval_shards.arch_has_history(inkling_arch) is True
    assert fq_eval_shards.arch_uses_eager_or_history(inkling_arch) is True
    assert arch_has_ple_cache(inkling_arch) is False
    assert fq_eval_shards.batch_size_from_free_bytes(
        None, 16384, 60 << 30, eager_or_history=fq_eval._arch_uses_eager_or_history(inkling_arch)
    ) == 1

    # Qwen4 PLE (qwen4_exp): has_history == False, has_ple == True
    assert qwen4_ple_arch.has_history is False
    assert fq_eval_shards.arch_uses_eager_or_history(qwen4_ple_arch) is False
    assert arch_has_ple_cache(qwen4_ple_arch) is True


def test_apply_hx_layer_exact_detaches_readonly_cpu_mmap(tmp_path: Path):
    """Exact-tensor assignment on CPU detaches read-only PROT_READ mmap storage instead of writing in-place (no SIGSEGV)."""
    import mmap as _mmap

    blob = tmp_path / "ro_norm.bin"
    arr_orig = np.ones((32,), dtype=np.float32)
    blob.write_bytes(arr_orig.tobytes())

    arr_new = np.full((32,), 3.5, dtype=np.float32)
    fitq_path = tmp_path / "ro_exact.fitq"
    test_names = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight").as_dict()
    write_fitq(
        fitq_path,
        [ExactTensor("model.layers.0.input_layernorm.weight", torch.from_numpy(arr_new), role="norms")],
        {"snapshot": "1.0", "partial": None, "names": test_names, "source": {"model_type": "test"}},
    )

    class _NormLayer(nn.Module):
        def __init__(self, w: torch.Tensor):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(32)
            self.input_layernorm.weight = nn.Parameter(w, requires_grad=False)

    with open(blob, "rb") as f:
        mm = _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ)
        try:
            ro_t = torch.frombuffer(mm, dtype=torch.float32, count=32)
            layer = _NormLayer(ro_t)
            arch = types.SimpleNamespace(layer_prefix=lambda l: f"model.layers.{l}.")
            with HxFile(fitq_path, device="cpu") as hx:
                _apply_hx_layer(arch, layer, 0, hx, hx.linear_names(), activation="a16")
            assert torch.allclose(layer.input_layernorm.weight, torch.full((32,), 3.5))
            # Original read-only mmap bytes remain untouched
            assert np.allclose(np.frombuffer(mm, dtype=np.float32), 1.0)
        finally:
            del ro_t, layer
            mm.close()

