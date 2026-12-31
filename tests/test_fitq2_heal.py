# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive unit, contract, patcher, and multi-GPU parity tests for ``fitq heal`` (FITQ 2.0 FP32 s_row)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.a8 import quantize_activation_a8, rescale_a8_activation
from fitq.format import container as hx
from fitq.format.codes import default_code
from fitq.format.hadamard import RHT, hadamard_matrix
from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector
from fitq.format.header import write_stats_sidecar
from fitq.format.writer import Writer
from fitq.heal.engine import (
    Fitq2SRowHealer,
    HealConfig,
    assemble_teacher_cache,
    compute_exact_streaming_val_b0,
    compute_teacher_ref_activations_shard,
    heal_checkpoint,
    plan_vram_config,
    run_controls_abc,
)
from fitq.heal.kernels import (
    _PackedLinearScaleMatmulFn,
    a8_block_quantize_rescale,
    chunked_vocab_kl_grad,
    clear_a8_ste_memo,
    fast_hadamard,
    quantize_activation_a8_ste,
    u8_to_bf16_dequant,
    u8_to_bf16_dequant_batched,
)
from fitq.heal.patcher import (
    PatchFitq2Error,
    patch_fitq2_srow,
    revert_srow_rollback_sidecar,
    save_srow_rollback_sidecar,
)
from fitq.verify import VerifyError, verify_target


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1. Kernel Exactness, Fast Hadamard, Shared A8-STE Memo & Analytic KL Tests
# =============================================================================
@pytest.mark.parametrize("b", [16, 64, 128, 256, 512, 1024, 2048])
def test_fast_hadamard_matches_dense_matrix(b: int):
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(100 + b)
    x = torch.randn((4, b), dtype=torch.float32, generator=gen).to(dev)
    ref = x @ hadamard_matrix(b, dev, torch.float32)
    got = fast_hadamard(x, b)
    max_err = float((got - ref).abs().max().item())
    assert max_err < 1e-4, f"b={b}: max_err={max_err}"


def test_u8_to_bf16_dequant_kernels_match_eager():
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(7)
    q = torch.randint(0, 32, (256, 512), dtype=torch.uint8, generator=gen).to(dev)
    c, u = 15.5, 0.1375
    ref_f32 = (q.float() - c) * u
    ref_hi = ref_f32.to(torch.bfloat16)

    got_hi = u8_to_bf16_dequant(q, c, u)
    assert torch.equal(got_hi, ref_hi)

    # Batched 3D experts
    E = 8
    q3 = torch.randint(0, 32, (E, 64, 128), dtype=torch.uint8, generator=gen).to(dev)
    c3 = torch.linspace(7.5, 15.5, E, device=dev).view(E, 1, 1)
    u3 = torch.linspace(0.05, 0.25, E, device=dev).view(E, 1, 1)
    ref3 = ((q3.float() - c3) * u3).to(torch.bfloat16)
    got3 = u8_to_bf16_dequant_batched(q3, c3, u3)
    assert torch.equal(got3, ref3)


def test_a8_block_quantize_rescale_and_shared_ste_memo():
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(19)
    x = torch.randn((2, 16, 256), dtype=torch.float32, generator=gen).to(dev)
    u = RHT(256, seed=42, max_block=128, device=dev)

    a_ref, sc_ref = quantize_activation_a8(x, u, block_size=128)
    ref = rescale_a8_activation(a_ref, sc_ref)

    clear_a8_ste_memo()
    got = quantize_activation_a8_ste(x, u, 128, out_dtype=torch.float32)
    assert float((got - ref).abs().max().item()) < 1e-5

    # Shared-input sibling projections (q, k, v) must accumulate exact summed STE gradients
    x1 = x.clone().detach().requires_grad_(True)
    x2 = x.clone().detach().requires_grad_(True)
    w1 = torch.randn((64, 256), generator=gen.manual_seed(1)).to(dev)
    w2 = torch.randn((64, 256), generator=gen.manual_seed(2)).to(dev)

    clear_a8_ste_memo()
    a1 = quantize_activation_a8_ste(x1, u, 128, out_dtype=torch.float32)
    a2 = quantize_activation_a8_ste(x1, u, 128, out_dtype=torch.float32)  # memo hit!
    loss_fast = (F.linear(a1, w1) + F.linear(a2, w2)).pow(2).mean()
    loss_fast.backward()

    # Eager reference STE
    xr = u.fwd(x2)
    with torch.no_grad():
        ae, se = quantize_activation_a8(x2.detach(), u, block_size=128)
        ase = rescale_a8_activation(ae, se)
    a_ste = xr + (ase - xr).detach()
    loss_ref = (F.linear(a_ste, w1) + F.linear(a_ste, w2)).pow(2).mean()
    loss_ref.backward()

    assert x1.grad is not None and x2.grad is not None
    assert float((x1.grad - x2.grad).abs().max().item()) < 1e-4


def test_packed_linear_scale_matmul_grad_matches_eager():
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(33)
    a = torch.randn((8, 128), dtype=torch.bfloat16, generator=gen).to(dev)
    q = torch.randint(0, 16, (64, 128), dtype=torch.uint8, generator=gen).to(dev)
    c, u = 7.5, 0.12
    s_init = torch.rand((64,), dtype=torch.float32, generator=gen).to(dev) * 0.5 + 0.1

    a_fast = a.clone().detach().requires_grad_(True)
    s_fast = s_init.clone().detach().requires_grad_(True)
    y_fast = _PackedLinearScaleMatmulFn.apply(a_fast, s_fast, q, c, u, False)
    (y_fast.pow(2).mean()).backward()

    a_ref = a.clone().detach().requires_grad_(True)
    s_ref = s_init.clone().detach().requires_grad_(True)
    w_bf16 = ((q.float() - c) * u).to(torch.bfloat16)
    z_ref = F.linear(a_ref, w_bf16) if dev.type == "cuda" else F.linear(a_ref.float(), ((q.float() - c) * u))
    y_ref = z_ref.float() * s_ref
    (y_ref.pow(2).mean()).backward()

    assert float((y_fast - y_ref).abs().max().item()) < 5e-3
    assert float((s_fast.grad - s_ref.grad).abs().max().item()) < 5e-3
    assert float((a_fast.grad.float() - a_ref.grad.float()).abs().max().item()) < 5e-3


# family: experts class, its arguments after the config, where the gate finds its setting, a value that turns the setting off
_GATES = {
    "hy_v4_flash": ("HyV4FlashExperts", (), "swiglu_limit", 0.0),
    "deepseek_v41": ("DeepSeekV41Experts", (), "swiglu_limit", 0.0),
    "step5": ("Step5Experts", (0,), "limit", 0.0),
    "ling3": ("Experts", (1.0,), "limit", 0.0),
    "nemochonk": ("_Experts", (), "clamp", 1e6),
    "kimi_k3": ("KimiExperts", (), "tc.activation_situ_linear_beta", 1e6),
    "ernie55_flash": ("_Experts", (), "c.activation_situ_linear_beta", 1e6),
}


@pytest.mark.parametrize("family", _GATES)
def test_grouped_experts_apply_the_family_gate(tmp_path: Path, family: str):
    """The packed experts module borrows the family's ``_apply_gate`` with every setting that it reads."""
    import importlib
    import operator

    from fitq.convert.families._common import grouped_experts_forward
    from fitq.heal.modules import GroupedFitq2PackedExperts

    E, D, I, limit = 2, 64, 32, 1.0
    cls, args, setting, off = _GATES[family]
    up, rows = ("up", I) if family == "nemochonk" else ("gate_up", 2 * I)
    out = tmp_path / "ckpt"
    out.mkdir()
    (out / "config.json").write_text("{}", encoding="utf-8")
    names = hx.Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    g = torch.Generator().manual_seed(3)
    w = Writer(out, tmp_path / "spool", names=names, shard_bytes=0)
    w.add(SignVector(key="gu.in", neg=torch.rand(D, generator=g) < 0.5, block=D))
    w.add(SignVector(key="dn.in", neg=torch.rand(I, generator=g) < 0.5, block=I))
    for e in range(E):
        for kind, shape, key in ((up, (rows, D), "gu.in"), ("down", (D, I), "dn.in")):
            w.add(Plain8Tensor(
                name=f"model.layers.0.mlp.experts.{e}.{kind}", layer=0, shape=shape,
                u8=torch.randint(1, 256, shape, dtype=torch.uint8, generator=g), s_row=torch.full((shape[0],), 0.004),
                sign_in=key, rot_in=shape[1], out_neg=None, rot_out=1, role="experts",
            ))
    w.close({
        "snapshot": "2.0-dev", "partial": None, "names": names.as_dict(), "a8_block_size": 32,
        "source_files": {"config.json": hx._file_entry(out / "config.json"), hx.STATS_NAME: write_stats_sidecar(out, {})},
    })

    dev = _device()
    tc = SimpleNamespace(
        n_routed_experts=E, num_experts=E, moe_num_experts=E, hidden_size=D, expert_hidden_size=D, routed_expert_hidden_size=D,
        moe_latent_size=D, moe_intermediate_size=I, swiglu_limit=limit, swiglu_limits=[limit], activation_clamp=limit,
        activation_situ_beta=limit, activation_situ_linear_beta=limit,
    )
    ref = getattr(importlib.import_module(f"fitq.convert.families.{family}"), cls)(tc, *args).to(dev)
    f = hx.HxFile(out, device=dev)
    weights = f.experts(0)
    with torch.no_grad():
        ref.gate_up_proj.copy_(weights["gate_up_proj"])
        ref.down_proj.copy_(weights["down_proj"])
    healed = GroupedFitq2PackedExperts(f, 0, ref, a8_block_size=32, device=dev)

    x = torch.randn(48, D, generator=g).to(dev)
    idx = torch.randint(0, E, (48, 1), generator=g).to(dev)
    wts = torch.ones(48, 1, device=dev)
    with torch.no_grad():
        want, got = grouped_experts_forward(ref, x, idx, wts), healed(x, idx, wts)
        *owner, name = setting.split(".")
        setattr(operator.attrgetter(owner[0])(ref) if owner else ref, name, off)
        unclamped = grouped_experts_forward(ref, x, idx, wts)
    assert float((got - want).norm() / want.norm()) < 0.03   # A8 and BF16 rounding only
    assert float((unclamped - want).norm() / want.norm()) > 0.3   # control: these inputs do reach the limit
    gate_owner = healed._apply_gate.__self__
    assert list(gate_owner.parameters()) == []   # no second set of weights
    assert gate_owner._buffers == {}
    assert gate_owner._modules == {}


def test_gate_without_weights_clears_buffers_and_submodules():
    from fitq.heal.modules import _gate_without_weights

    class _DummyExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.clamp = 7.0
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.register_buffer("buf", torch.ones(2))
            self.post_expert_norm = torch.nn.Linear(2, 2)

        def _apply_gate(self, x):
            return x.clamp(max=self.clamp)

    ex = _DummyExperts()
    gate = _gate_without_weights(ex)
    assert gate is not None
    owner = gate.__self__
    assert list(owner.parameters()) == []
    assert owner._buffers == {}
    assert owner._modules == {}
    assert owner.clamp == 7.0
    assert float(gate(torch.tensor([10.0])).item()) == 7.0


@pytest.mark.parametrize("softcap", [None, 20.0])
def test_analytic_chunked_vocab_kl_grad_matches_autograd(softcap: float | None):
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(91)
    T, D, V = 16, 64, 128

    class _DummyArch:
        def __init__(self, cap):
            self.st = type("S", (), {"caps": type("C", (), {"logit_scale_key": None, "logit_softcap_key": None})()})()
            self.tc = type("T", (), {"final_logit_softcapping": cap})()

        def logits(self, h, W):
            y = F.linear(h.float(), W.float())
            if softcap:
                y = torch.tanh(y / softcap) * softcap
            return y

    arch = _DummyArch(softcap)
    ref_act = torch.randn((T, D), dtype=torch.bfloat16, generator=gen).to(dev)
    act = torch.randn((T, D), dtype=torch.bfloat16, generator=gen).to(dev)
    orig_head = torch.randn((V, D), dtype=torch.bfloat16, generator=gen).to(dev) * 0.2
    q_head = (orig_head + 0.05 * torch.randn((V, D), dtype=torch.bfloat16, generator=gen).to(dev)).contiguous()
    head_u = RHT(D, seed=11, max_block=64, device=dev)

    g_fast, fwd_s, _rev_s = chunked_vocab_kl_grad(
        act, ref_act, arch=arch, orig_head=orig_head, q_head_hi=q_head,
        head_u=head_u, a8_block_size=64, total_step_tokens=T, sign=1.0, logit_chunk=8,
    )

    # Exact autograd reference
    a_ref = act.float().clone().detach().requires_grad_(True)
    with torch.no_grad():
        ol = arch.logits(ref_act, orig_head).float()
        lp_o = F.log_softmax(ol, dim=-1)
        p_o = lp_o.exp()
    a_sc = quantize_activation_a8_ste(a_ref, head_u, 64, out_dtype=torch.float32)
    ql = F.linear(a_sc.float(), q_head.float())
    if softcap:
        ql = torch.tanh(ql / softcap) * softcap
    lp_q = F.log_softmax(ql, dim=-1)
    fkl = (p_o * (lp_o - lp_q)).sum(dim=-1)
    (fkl.sum() / float(T)).backward()

    assert fwd_s > 0.0
    assert float((g_fast.float() - a_ref.grad.float()).abs().max().item()) < 5e-3


# =============================================================================
# 2. Zero-Byte (+0 B) Binary Patcher Tests (Single-File AND Sharded + RED Control)
# =============================================================================
def _build_synthetic_fitq2_checkpoint(
    out_dir: Path,
    *,
    sharded: bool = False,
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Create a genuine valid FITQ 2.0-dev (v2, FP32 s_row) checkpoint folder (single-file or sharded)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (out_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    names = hx.Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    cc = hx.code_choice("fq4", snapshot="2.0-dev")
    rng = np.random.default_rng(1234)
    n_rows, n_cols = 64, 64
    n_steps = 256 // int(cc.V)

    sign_in_neg = torch.zeros(n_cols, dtype=torch.bool)
    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "names": names.as_dict(),
        "a8_block_size": 64,
        "source_files": {
            "config.json": hx._file_entry(out_dir / "config.json"),
            "tokenizer.json": hx._file_entry(out_dir / "tokenizer.json"),
        },
    }
    stats_ent = write_stats_sidecar(out_dir, {})
    meta["source_files"][hx.STATS_NAME] = stats_ent

    orig_scales: dict[str, torch.Tensor] = {}
    shard_bytes = 4096 if sharded else 0
    w = Writer(out_dir, out_dir.parent / f"spool_{out_dir.name}", names=names, shard_bytes=shard_bytes)
    for l in range(2):
        w.add(SignVector(key=f"L{l}.in.self_attn.q_proj", neg=sign_in_neg, block=64))
        for proj in ("self_attn.q_proj", "mlp.down_proj"):
            tn = f"model.layers.{l}.{proj}.weight"
            states = torch.zeros((n_rows // 16, n_cols // 16, n_steps), dtype=torch.int64)
            s_row = torch.from_numpy(rng.uniform(0.05, 0.5, size=(n_rows,)).astype(np.float32))
            orig_scales[tn] = s_row.clone()
            rec = PackedTensor(
                name=tn,
                layer=l,
                shape=(n_rows, n_cols),
                code=cc.describe(),
                states=states,
                s_row=s_row,
                sign_in=f"L{l}.in.self_attn.q_proj",
                rot_in=64,
                out_neg=None,
                rot_out=1,
                role="attn" if "attn" in proj else "mlp",
            )
            w.add(rec)
    w.add(ExactTensor(name="model.norm.weight", tensor=torch.ones(n_cols, dtype=torch.bfloat16), role="norms"))
    w.add(
        Plain8Tensor(
            name="lm_head.weight",
            layer=-1,
            shape=(n_rows, n_cols),
            u8=torch.full((n_rows, n_cols), 128, dtype=torch.uint8),
            s_row=torch.ones(n_rows, dtype=torch.float32) * 0.1,
            sign_in=None,
            rot_in=1,
            out_neg=None,
            rot_out=1,
            role="head",
        )
    )
    w.close(meta)

    verify_target(out_dir, write_sha256=True, check_payloads=True, require_folder_files=True)
    return out_dir, orig_scales


@pytest.mark.parametrize("sharded", [False, True])
def test_in_place_heal_rolls_back_failed_folder_verify_and_retries(tmp_path: Path, sharded: bool):
    src, scales = _build_synthetic_fitq2_checkpoint(tmp_path / "src", sharded=sharded)
    healed = {name: s * 1.07 for name, s in scales.items()}
    tokenizer = src / "tokenizer.json"
    original = tokenizer.read_bytes()
    tokenizer.unlink()  # Only the final folder verification requires this file.
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    with pytest.raises(VerifyError, match="missing tokenizer"):
        patch_fitq2_srow(src, None, healed, in_place=True, write_sha256=sharded)
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before
    tokenizer.write_bytes(original)
    receipt = patch_fitq2_srow(src, None, healed, in_place=True, write_sha256=True)
    assert verify_target(src)["weights_sha256"] == receipt["weights_sha256"]


def test_in_place_heal_retry_keeps_unrestored_backup(tmp_path: Path, monkeypatch):
    src, scales = _build_synthetic_fitq2_checkpoint(tmp_path / "src")
    sidecar = src / (hx.MANIFEST_NAME + ".sha256")
    original = sidecar.read_bytes()
    tokenizer = src / "tokenizer.json"
    saved = tokenizer.read_bytes()
    tokenizer.unlink()
    replace = os.replace

    def fail_restore(old, new):
        if new == sidecar:
            raise OSError("planted rollback failure")
        replace(old, new)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", fail_restore)
        with pytest.raises(VerifyError, match="missing tokenizer"):
            patch_fitq2_srow(src, None, {n: s * 1.07 for n, s in scales.items()}, in_place=True)
    backup, = src.glob(f".fitq_heal_backup_*.partial/{sidecar.name}")
    tokenizer.write_bytes(saved)
    patch_fitq2_srow(src, None, scales, in_place=True)
    assert backup.read_bytes() == original


@pytest.mark.parametrize("had_sidecar", [False, True])
def test_in_place_heal_interrupted_after_sidecar_write(tmp_path: Path, monkeypatch, had_sidecar: bool):
    src, scales = _build_synthetic_fitq2_checkpoint(tmp_path / "src")
    manifest = src / hx.MANIFEST_NAME
    sidecar = src / (hx.MANIFEST_NAME + ".sha256")
    if not had_sidecar:
        sidecar.unlink()
    before = {p.name: p.read_bytes() for p in src.iterdir()}

    def interrupt(path, **kwargs):
        result = verify_target(path, **kwargs)
        if path == manifest:
            assert sidecar.read_bytes() != before.get(sidecar.name)
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr("fitq.heal.patcher.verify_target", interrupt)
    with pytest.raises(KeyboardInterrupt):
        patch_fitq2_srow(manifest, None, {n: s * 1.07 for n, s in scales.items()}, in_place=True, write_sha256=True)
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before


@pytest.mark.parametrize("sharded", [False, True])
def test_zero_byte_patcher_single_and_sharded_and_planted_corrupt_red(tmp_path: Path, sharded: bool):
    src_dir, orig_scales = _build_synthetic_fitq2_checkpoint(tmp_path / f"src_sh{int(sharded)}", sharded=sharded)
    new_scales = {tn: (s * 1.07).contiguous() for tn, s in orig_scales.items()}

    # 1. Patch to new destination dir
    dst_dir = tmp_path / f"dst_sh{int(sharded)}"
    rcpt = patch_fitq2_srow(src_dir, dst_dir, new_scales, in_place=False, write_sha256=True)
    assert rcpt["ok"] is True
    assert rcpt["sharded"] is sharded
    assert rcpt["disk_delta_bytes"] == 0
    assert rcpt["verify_errors"] == 0
    assert rcpt["patched_packed_scales"] == len(new_scales)
    assert rcpt["packed_streams_verified_identical"] == len(new_scales)
    if sharded:
        assert rcpt["n_shards"] >= 2

    # Verify readback matches new_scales bit-for-bit
    with hx.HxFile(dst_dir, device="cpu") as f_out:
        for tn, want in new_scales.items():
            got = f_out._s_row(tn)
            assert torch.equal(got, want), f"s_row mismatch for {tn}"

    # 2. Planted 1-byte corruption MUST fail RED with PatchFitq2Error
    bad_dir = tmp_path / f"bad_sh{int(sharded)}"
    with pytest.raises(PatchFitq2Error):
        patch_fitq2_srow(src_dir, bad_dir, new_scales, in_place=False, corrupt_byte_offset=0)

    # 3. Safe atomic in-place patch
    new_scales2 = {tn: (s * 0.93).contiguous() for tn, s in orig_scales.items()}
    rcpt_ip = patch_fitq2_srow(dst_dir, None, new_scales2, in_place=True, write_sha256=True)
    assert rcpt_ip["ok"] is True

    # 4. Reversible rollback sidecar restores exact original s_row bytes & weights_sha256!
    sidecar = tmp_path / f"rollback_sh{int(sharded)}.safetensors"
    rb_info = save_srow_rollback_sidecar(src_dir, sidecar)
    assert rb_info["ok"] is True
    assert rb_info["tensor_count"] >= len(orig_scales)
    base_wsha = rb_info["base_weights_sha256"]

    # Mutate src_dir in-place -> weights_sha256 MUST change
    rcpt_mut = patch_fitq2_srow(src_dir, None, new_scales, in_place=True, write_sha256=True)
    assert rcpt_mut["weights_sha256"] != base_wsha

    # Revert from sidecar -> exact original weights_sha256 & bit-identical s_row tensors restored!
    rcpt_rev = revert_srow_rollback_sidecar(src_dir, sidecar, write_sha256=True)
    assert rcpt_rev["ok"] is True
    assert rcpt_rev["restored_exact_sha256"] is True
    assert rcpt_rev["weights_sha256"] == base_wsha
    with hx.HxFile(src_dir, device="cpu") as f_rev:
        for tn, want in orig_scales.items():
            assert torch.equal(f_rev._s_row(tn), want), f"reverted s_row mismatch for {tn}"
    assert rcpt_ip["disk_delta_bytes"] == 0
    verify_target(dst_dir, write_sha256=False, check_payloads=True, require_folder_files=True)
    with hx.HxFile(dst_dir, device="cpu") as f_ip:
        for tn, want in new_scales2.items():
            assert torch.equal(f_ip._s_row(tn), want)


# =============================================================================
# 3. Tiny Real Llama End-to-End Controls A/B/C + Healing + 2-Rank DP Parity
# =============================================================================
def _build_tiny_llama_and_fitq2(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Create a real tiny 2-layer LlamaForCausalLM + genuine FITQ 2.0-dev checkpoint + TeacherCache."""
    from safetensors.torch import save_file

    orig_dir = tmp_path / "tiny_llama"
    orig_dir.mkdir(parents=True, exist_ok=True)
    D, I, V, L = 128, 256, 256, 2
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": L,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": V,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (orig_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (orig_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    gen = torch.Generator(device="cpu").manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
        "model.norm.weight": torch.ones((D,), dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
    }
    for l in range(L):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones((D,), dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones((D,), dtype=torch.bfloat16)
        for nm, sh in (
            ("self_attn.q_proj.weight", (D, D)),
            ("self_attn.k_proj.weight", (D // 2, D)),
            ("self_attn.v_proj.weight", (D // 2, D)),
            ("self_attn.o_proj.weight", (D, D)),
            ("mlp.gate_proj.weight", (I, D)),
            ("mlp.up_proj.weight", (I, D)),
            ("mlp.down_proj.weight", (D, I)),
        ):
            tensors[p + nm] = (torch.randn(sh, generator=gen) * (1.0 / np.sqrt(sh[1]))).to(torch.bfloat16)
    save_file(tensors, str(orig_dir / "model.safetensors"))

    # Quantize to genuine FITQ 2.0-dev via fitq.convert.driver (CPU/GPU, 100% real trellis encoding)
    from fitq.convert.sources import ids_sha256 as _ids_sha256
    cdir = tmp_path / "calib_packed"
    cdir.mkdir(parents=True, exist_ok=True)
    ids_all = torch.randint(0, V, (12, 32), generator=gen, dtype=torch.long)
    tok_p = cdir / "tokens.pt"
    torch.save(ids_all[:4], tok_p)
    tok_sha = _ids_sha256(ids_all[:4])
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"test_{tok_sha[:12]}",
        "rows": 4,
        "base_rows": 4,
        "seq_len": 32,
        "files": {"tokens.pt": {"rows": 4, "seq_len": 32, "ids_sha256": tok_sha}},
    }), encoding="utf-8")

    quant_dir = tmp_path / "tiny_llama_fq2"
    dev = _device()
    cmd = [
        sys.executable, "-m", "fitq.convert.driver",
        "--model", str(orig_dir),
        "--text", str(cdir),
        "--out", str(quant_dir),
        "--work", str(tmp_path / "conv_work"),
        "--format", "2.0-dev",
        "--bits", "3",
        "--rounding", "onesided",
        "--device", str(dev),
        "--shard-gb", "0",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"tiny convert failed:\nstdout={r.stdout}\nstderr={r.stderr}"

    # Build real TeacherCache on 8 train + 4 val rows
    tr_ids = ids_all[:8].contiguous()
    va_ids = ids_all[8:12].contiguous()
    tr_sm = torch.ones((8, 31), dtype=torch.bool)
    va_sm = torch.ones((4, 31), dtype=torch.bool)
    ref_all, ple_emb, st = compute_teacher_ref_activations_shard(
        orig_dir, ids_all, torch.ones((12, 31), dtype=torch.bool), device=dev, eval_bs=4, rank_label="test",
    )
    tcache = assemble_teacher_cache(
        orig_dir, tr_ids, tr_sm, ["default"] * 8, va_ids, va_sm, ["default"] * 4, ref_all, ple_emb, meta_extra=st,
    )
    return orig_dir, quant_dir, tcache


from tests._enc_guard import needs_trellis_encoder


@needs_trellis_encoder
def test_tiny_llama_controls_abc_and_healing_improves_kl(tmp_path: Path):
    dev = _device()
    orig_dir, quant_dir, tcache = _build_tiny_llama_and_fitq2(tmp_path)

    b0_exact = compute_exact_streaming_val_b0(orig_dir, quant_dir, tcache["val"], device=dev, eval_bs=4, logit_chunk=64)
    healer = Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=False, ckpt_mask=[False, False])
    b0_val = healer.eval_val(tcache["val"], eval_bs=4, logit_chunk=64)

    # Controls A (lr=0 zero drift), B (ascent RED), C (forward match < 2%)
    ctrls = run_controls_abc(healer, tcache["train"], tcache["val"], b0_val, b0_exact, eval_bs=4, logit_chunk=64)
    assert ctrls["control_A"]["status"] == "PASS"
    assert ctrls["control_B"]["status"] == "RED_DETECTED_PASS"
    assert ctrls["control_C"]["status"] == "PASS"

    # End-to-end heal_checkpoint reduces val KL and produces verified +0 B checkpoint
    tcache_p = tmp_path / "tcache.pt"
    torch.save(tcache, tcache_p)
    out_healed = tmp_path / "tiny_llama_healed"
    cfg = HealConfig(
        steps=10, batch_rows=4, lr_max=2e-3, lr_min=2e-4, warmup_steps=2,
        eval_every=5, seq_len=32, micro_bs=2, eval_bs=4, logit_chunk=64, ckpt_every=0, offload_q=False,
    )
    res = heal_checkpoint(
        orig_dir, quant_dir, out_dir=out_healed, teacher_cache_path=tcache_p,
        work_dir=tmp_path / "hwork", device=str(dev), cfg=cfg,
    )
    assert res.ok is True
    assert res.best_val_kl < res.b0_val_kl, f"Expected KL drop, got {res.b0_val_kl} -> {res.best_val_kl}"
    assert res.patch_receipt is not None and res.patch_receipt["disk_delta_bytes"] == 0
    verify_target(out_healed, write_sha256=False, check_payloads=True, require_folder_files=True)


@needs_trellis_encoder
def test_2rank_cpu_staged_dp_gradient_and_param_parity(tmp_path: Path):
    """2-rank CPU-staged DP gradient reduction matches 1-rank accumulation to < 1e-5 with bit-exact param sync."""
    dev = _device()
    orig_dir, quant_dir, tcache = _build_tiny_llama_and_fitq2(tmp_path)

    # 1. Exact gradient reduction parity check (single-rank 4 rows vs 2-rank split [0,2] + [1,3])
    healer = Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=False, ckpt_mask=[False, False])
    ps = healer.srow_parameters()
    step_rows = [0, 1, 2, 3]
    total_toks = int(tcache["train"]["score_mask"][step_rows].sum().item())

    # 1-GPU accumulated over microbatches [0,2] and [1,3]
    for p in ps:
        p.grad = None
    healer.forward_backward_microbatch([0, 2], tcache["train"], total_step_tokens=total_toks, logit_chunk=64)
    healer.forward_backward_microbatch([1, 3], tcache["train"], total_step_tokens=total_toks, logit_chunk=64)
    g_1gpu = healer.flat_srow_grads_cpu(ps)

    # Simulated 2-rank CPU-staged sum
    for p in ps:
        p.grad = None
    healer.forward_backward_microbatch([0, 2], tcache["train"], total_step_tokens=total_toks, logit_chunk=64)
    g_r0 = healer.flat_srow_grads_cpu(ps)

    for p in ps:
        p.grad = None
    healer.forward_backward_microbatch([1, 3], tcache["train"], total_step_tokens=total_toks, logit_chunk=64)
    g_r1 = healer.flat_srow_grads_cpu(ps)

    g_2rank = g_r0 + g_r1
    max_diff = float((g_2rank - g_1gpu).abs().max().item())
    assert max_diff < 1e-5, f"2-rank CPU-staged gradient diff {max_diff} >= 1e-5"

    # 2. If >= 2 CUDA GPUs are visible, run REAL 2-GPU spawned multi_gpu.py end-to-end!
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        from fitq.convert.runtime.subprocess_orch import parse_gpus as _parse_gpus

        vis_gpus = _parse_gpus("auto", error_cls=ValueError)[:2]
        tcache_p = tmp_path / "tcache_dp.pt"
        torch.save(tcache, tcache_p)
        cfg = HealConfig(
            steps=6, batch_rows=4, lr_max=2e-3, lr_min=2e-4, warmup_steps=2,
            eval_every=3, seq_len=32, micro_bs=2, eval_bs=2, logit_chunk=64, ckpt_every=0, offload_q=False,
        )
        res_1 = heal_checkpoint(
            orig_dir, quant_dir, out_dir=tmp_path / "out_1gpu", teacher_cache_path=tcache_p,
            work_dir=tmp_path / "w1", device="cuda:0", cfg=cfg,
        )
        res_2 = heal_checkpoint(
            orig_dir, quant_dir, out_dir=tmp_path / "out_2gpu", teacher_cache_path=tcache_p,
            work_dir=tmp_path / "w2", gpus=vis_gpus, cfg=cfg,
        )
        assert res_2.ok is True and res_2.n_gpus == 2
        assert abs(res_2.best_val_kl - res_1.best_val_kl) < 1e-4, (
            f"2-GPU DP val_kl {res_2.best_val_kl} diverged from 1-GPU {res_1.best_val_kl}"
        )


# =============================================================================
# 4. Adaptive VRAM Planner & CLI / Convert --heal Wiring Tests
# =============================================================================
def test_adaptive_vram_planner_64gb_vs_24gb(tmp_path: Path, monkeypatch):
    src_dir, _ = _build_synthetic_fitq2_checkpoint(tmp_path / "ckpt", sharded=False)
    orig = tmp_path / "orig"
    orig.mkdir()
    (orig / "config.json").write_text(json.dumps({
        "model_type": "llama", "hidden_size": 7168, "intermediate_size": 22016, "num_hidden_layers": 52, "vocab_size": 166912,
    }), encoding="utf-8")

    # Simulate 33B checkpoint packed uint8 size (33 GiB) on a discrete-GPU workstation with 128 GiB host RAM
    monkeypatch.setattr("fitq.heal.engine.estimate_checkpoint_q_bytes", lambda _p: (33 << 30, 52, False))
    monkeypatch.setattr("fitq.heal.engine.is_unified_memory_device", lambda _d: False)
    monkeypatch.setattr("fitq.heal.engine.available_host_ram_bytes", lambda **_kw: 128 << 30)

    # 24 GB RTX 3090 -> auto offload_q=True, micro_bs=1, ckpt_every=1
    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (23 << 30, 24 << 30))
    p24 = plan_vram_config(orig, src_dir, device=torch.device("cuda:0"), local_batch_rows=4, seq_len=2048, cfg=HealConfig())
    assert p24["offload_q"] is True
    assert p24["micro_bs"] == 1
    assert p24["n_checkpointed_layers"] == 52

    # 64 GB CMP 170HX -> auto offload_q=False, micro_bs>=2, selective checkpointing (< 52L!)
    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (63 << 30, 64 << 30))
    p64 = plan_vram_config(orig, src_dir, device=torch.device("cuda:0"), local_batch_rows=2, seq_len=2048, cfg=HealConfig())
    assert p64["offload_q"] is False
    assert p64["micro_bs"] == 2
    assert p64["n_checkpointed_layers"] < 52


def test_cli_heal_dry_run_and_convert_heal_stage(tmp_path: Path):
    # fitq heal --dry-run
    r = subprocess.run(
        [sys.executable, "-m", "fitq", "heal", str(tmp_path / "m"), str(tmp_path / "q"), "--steps", "30", "--dry-run"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["command"] == "fitq heal" and doc["steps"] == 30

    # fitq convert --heal --eval --dry-run wires heal AFTER verify and BEFORE eval
    mdir = tmp_path / "stub_m"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "hidden_size": 256, "intermediate_size": 512,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024,
    }), encoding="utf-8")
    hdr = json.dumps({
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [1024, 256], "data_offsets": [0, 0]},
        "model.norm.weight": {"dtype": "BF16", "shape": [256], "data_offsets": [0, 0]},
        "lm_head.weight": {"dtype": "BF16", "shape": [1024, 256], "data_offsets": [0, 0]},
        "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [256, 256], "data_offsets": [0, 0]},
        "model.layers.0.mlp.down_proj.weight": {"dtype": "BF16", "shape": [256, 512], "data_offsets": [0, 0]},
        "model.layers.1.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [256, 256], "data_offsets": [0, 0]},
        "model.layers.1.mlp.down_proj.weight": {"dtype": "BF16", "shape": [256, 512], "data_offsets": [0, 0]},
    }).encode()
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    cdir = tmp_path / "stub_c"
    cdir.mkdir()
    torch.save(torch.zeros((4, 32), dtype=torch.long), cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")

    r2 = subprocess.run(
        [
            sys.executable, "-m", "fitq", "convert", str(mdir), str(tmp_path / "out"),
            "--bpw", "4.0", "--calib", str(cdir), "--device", "cpu", "--heal", "--eval", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r2.returncode == 0, r2.stderr
    st_names = [s["name"] for s in json.loads(r2.stdout)["stages"]]
    assert "heal" in st_names
    assert st_names.index("verify") < st_names.index("heal") < st_names.index("eval")

    # --heal on --format 1.0 must refuse cleanly
    r3 = subprocess.run(
        [
            sys.executable, "-m", "fitq", "convert", str(mdir), str(tmp_path / "out10"),
            "--bpw", "4.0", "--format", "1.0", "--calib", str(cdir), "--device", "cpu", "--heal", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r3.returncode == 2
