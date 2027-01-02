# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Trainable FITQ 2.0 packed linear and grouped MoE expert modules for FP32 ``s_row`` healing."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.format.container import HxFile
from fitq.format.reader import full_shape, pad_expert
from fitq.format.hadamard import RHT
from fitq.format.header import (
    rht_from_signs,
    split_streams_to_states,
    streams_to_states,
    unpack_signs,
    untile,
)
from fitq.heal.kernels import (
    DEFAULT_STREAM_EXPERT_CHUNK_BYTES,
    _GroupedPackedScaleMatmulFn,
    _PackedLinearScaleMatmulFn,
    _StreamGroupedPackedScaleMatmulFn,
    _StreamPackedLinearScaleMatmulFn,
    fast_hadamard,
    fast_rht_inv,
    quantize_activation_a8_ste,
    quantize_per_expert_a8_ste,
)
from fitq.heal.patcher import clamp_fp32_scale

DELTA_CLAMP: float = 0.5

def assert_tensor_finite(name: str, t: torch.Tensor) -> torch.Tensor:
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        n_bad = int((~torch.isfinite(t)).sum().item())
        raise RuntimeError(f"Non-finite tensor {name}: {n_bad} bad values")
    return t




def _replace_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


class Fitq2PackedLinear(nn.Module):
    """FITQ 2.0 packed linear supporting GPU ``resident``, CPU ``offload``, or on-the-fly mmap ``stream`` mode."""

    def __init__(
        self,
        hx: HxFile,
        tensor_name: str,
        *,
        a8_block_size: int | None,
        bias: torch.Tensor | None = None,
        device: torch.device,
        offload_q: bool = False,
        stream_packed: bool = False,
        pin_offload_q: bool = True,
        preloaded_q_u8_cpu: torch.Tensor | None = None,
    ):
        super().__init__()
        if offload_q and stream_packed:
            raise ValueError("Fitq2PackedLinear: offload_q and stream_packed are mutually exclusive")
        ent = hx.entry(tensor_name)
        if ent["kind"] != "packed":
            raise RuntimeError(f"{tensor_name}: expected packed, got {ent['kind']!r}")
        self.tensor_name = tensor_name
        self.a8_block_size = a8_block_size
        self.offload_q = bool(offload_q)
        self.stream_packed = bool(stream_packed)
        self._hx: HxFile | None = hx if self.stream_packed else None

        N = int(ent["shape"][0])
        rot_in = int(ent.get("rot_in", 1))
        rot_out = int(ent.get("rot_out", 1))
        self.u_in = RHT.from_signs(hx.signs(ent["sign_in"]), rot_in, device=device) if rot_in > 1 else None
        if rot_out > 1:
            out_neg = unpack_signs(hx._raw(tensor_name, "out_signs"), N, tensor_name)
            self.v_out: RHT | None = rht_from_signs(N, rot_out, out_neg, device)
        else:
            self.v_out = None

        _, _, _, _, centre = hx.code_params(ent)
        self.centre = float(centre)
        self.unit = float(ent["unit"])

        if self.stream_packed:
            # Verify packed streams part exists without unpacking uint8 into RAM/VRAM.
            hx._part_loc(tensor_name, "streams")
            self._q_u8_cpu = None
            self.q_u8 = None
        elif self.offload_q:
            if preloaded_q_u8_cpu is not None:
                self._q_u8_cpu = preloaded_q_u8_cpu
            else:
                q = hx.qvalues(tensor_name, device=device).to(torch.uint8).contiguous()
                q_cpu = q.to("cpu", non_blocking=False)
                if device.type == "cuda" and pin_offload_q:
                    q_cpu = q_cpu.pin_memory()
                del q
                self._q_u8_cpu = q_cpu
            self.q_u8 = None
        else:
            q = hx.qvalues(tensor_name, device=device).to(torch.uint8).contiguous()
            self._q_u8_cpu = None
            self.register_buffer("q_u8", q, persistent=False)

        s_orig = hx._s_row(tensor_name).to(device=device, dtype=torch.float32)
        assert_tensor_finite(f"{tensor_name}.s_row_orig", s_orig)
        self.register_buffer("s_row_orig", s_orig.clone(), persistent=False)
        self.delta = nn.Parameter(torch.zeros_like(s_orig), requires_grad=False)

        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().to(device=device, dtype=torch.float32), persistent=False)
        else:
            self.bias_buf = None

    def resident_q_u8_bytes(self) -> int:
        if self.q_u8 is not None:
            return int(self.q_u8.numel() * self.q_u8.element_size())
        if self._q_u8_cpu is not None:
            return int(self._q_u8_cpu.numel() * self._q_u8_cpu.element_size())
        return 0

    def effective_s_row(self) -> torch.Tensor:
        s_raw = self.s_row_orig * (1.0 + self.delta.clamp(-DELTA_CLAMP, DELTA_CLAMP))
        return clamp_fp32_scale(s_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.u_in is not None:
            a_sc = quantize_activation_a8_ste(x, self.u_in, self.a8_block_size, out_dtype=torch.bfloat16)
        else:
            a_sc = x.to(torch.bfloat16)

        s_eff = self.effective_s_row()
        if self.stream_packed:
            assert self._hx is not None
            z = _StreamPackedLinearScaleMatmulFn.apply(
                a_sc, s_eff, self._hx, self.tensor_name, self.centre, self.unit
            )
        else:
            q_ref = self._q_u8_cpu if self.offload_q else self.q_u8
            assert q_ref is not None
            z = _PackedLinearScaleMatmulFn.apply(
                a_sc, s_eff, q_ref, self.centre, self.unit, self.offload_q
            )
        if self.v_out is not None:
            z = fast_rht_inv(z, self.v_out)
        if self.bias_buf is not None:
            z = z + self.bias_buf
        return z.to(x.dtype)

    def reset_delta(self) -> None:
        with torch.no_grad():
            self.delta.zero_()
            self.delta.requires_grad_(False)
            self.delta.grad = None

    def export_s_row_fp32(self) -> torch.Tensor:
        with torch.no_grad():
            s_cur = self.s_row_orig * (1.0 + self.delta.clamp(-DELTA_CLAMP, DELTA_CLAMP))
        return clamp_fp32_scale(s_cur.detach().cpu().float()).contiguous()


def _gate_without_weights(experts: nn.Module):
    """The family's ``_apply_gate`` (or None), bound to a copy of ``experts`` that keeps every setting but no weights."""
    if not hasattr(experts, "_apply_gate"):
        return None
    owner = copy.copy(experts)
    owner._parameters = {}
    owner._buffers = {}
    # Keep stateless activation submodules (e.g. Qwen2Moe/Qwen3_5Moe ``act_fn = nn.SiLU()``)
    # while dropping every weight- or buffer-bearing child module.
    owner._modules = {
        k: m for k, m in experts._modules.items()
        if m is not None and next(m.parameters(), None) is None and next(m.buffers(), None) is None
    }
    owner.__dict__.pop("forward", None)   # a patched forward is bound to the module with the weights
    return owner._apply_gate


class GroupedFitq2PackedExperts(nn.Module):
    """Vectorized all-experts FITQ 2.0 MoE module supporting ``resident``, ``offload``, and mmap ``stream`` modes."""

    def __init__(
        self,
        hx: HxFile,
        layer_idx: int,
        orig_ex_mod: nn.Module,
        *,
        a8_block_size: int | None,
        device: torch.device,
        offload_q: bool = False,
        stream_packed: bool = False,
        pin_offload_q: bool = True,
        stream_chunk_bytes: int = DEFAULT_STREAM_EXPERT_CHUNK_BYTES,
        shared_q_store: Any | None = None,
    ):
        super().__init__()
        if offload_q and stream_packed:
            raise ValueError("GroupedFitq2PackedExperts: offload_q and stream_packed are mutually exclusive")
        ex_map = hx._experts[layer_idx]
        E = len(ex_map)
        self.layer_idx = int(layer_idx)
        self.num_experts = E
        self.a8_block_size = a8_block_size
        self.offload_q = bool(offload_q)
        self.stream_packed = bool(stream_packed)
        self._hx: HxFile | None = hx if self.stream_packed else None
        self._stream_chunk_bytes = int(stream_chunk_bytes)
        self.act_fn = getattr(orig_ex_mod, "act_fn", F.silu)
        self._apply_gate = _gate_without_weights(orig_ex_mod)
        self.post_expert_norm = getattr(orig_ex_mod, "post_expert_norm", None)

        if "gate_up" in ex_map[0]:
            gu_key = "gate_up"
        elif "up" in ex_map[0]:
            gu_key = "up"
        else:
            raise RuntimeError(
                f"L{layer_idx}: expert 0 missing 'gate_up' or 'up' entry (got {sorted(ex_map[0])})"
            )
        self.gu_key = gu_key
        self.is_gated = (gu_key == "gate_up") and bool(getattr(orig_ex_mod, "_experts_gated", True))

        ent_gu0 = hx.entry(ex_map[0][gu_key])
        ent_dn0 = hx.entry(ex_map[0]["down"])
        N_gu, K_gu = full_shape(hx, ex_map[0][gu_key], ent_gu0["shape"])
        N_dn, K_dn = full_shape(hx, ex_map[0]["down"], ent_dn0["shape"])
        self.N_gu, self.K_gu = N_gu, K_gu
        self.N_dn, self.K_dn = N_dn, K_dn
        rot_in_gu = int(ent_gu0.get("rot_in", 1))
        rot_in_dn = int(ent_dn0.get("rot_in", 1))
        rot_out_gu = int(ent_gu0.get("rot_out", 1))
        rot_out_dn = int(ent_dn0.get("rot_out", 1))
        if rot_in_gu <= 1 or rot_in_dn <= 1:
            raise RuntimeError(f"L{layer_idx}: expected rot_in > 1 on experts, got {gu_key}={rot_in_gu} dn={rot_in_dn}")

        self.has_rot_out_gu = rot_out_gu > 1
        self.has_rot_out_dn = rot_out_dn > 1
        self.gu_tnames: list[str] = [ex_map[e][gu_key] for e in range(E)]
        self.dn_tnames: list[str] = [ex_map[e]["down"] for e in range(E)]

        centre_gu = torch.empty((E, 1, 1), dtype=torch.float32, device=device)
        unit_gu = torch.empty((E, 1, 1), dtype=torch.float32, device=device)
        centre_dn = torch.empty((E, 1, 1), dtype=torch.float32, device=device)
        unit_dn = torch.empty((E, 1, 1), dtype=torch.float32, device=device)
        s_orig_gu = torch.empty((E, N_gu), dtype=torch.float32, device=device)
        s_orig_dn = torch.empty((E, N_dn), dtype=torch.float32, device=device)
        # A layer with narrower experts runs at its full width. Rows that are not stored have scale 0 (1e-30 after the
        # clamp, which A8 rounds to 0) and mask 0: they are never trained and never exported. Intermediate activations
        # on unstored slots are also masked to exact 0 before down_proj so activations with act(0) != 0 cannot read
        # zero-padded down q_u8 entries (which dequantize to -centre * unit * s_row, not 0).
        narrow = any(tn in getattr(hx, "narrow_experts", ()) for ex in ex_map.values() for tn in ex.values())
        train_mask_gu = torch.zeros((E, N_gu if narrow else 1), dtype=torch.float32, device=device)
        train_mask_dn = torch.zeros((E, 1), dtype=torch.float32, device=device)
        neuron_mask_dn = torch.zeros((E, K_dn), dtype=torch.float32, device=device) if narrow else None
        out_signs_gu = torch.empty((E, N_gu), dtype=torch.bfloat16, device=device) if self.has_rot_out_gu else None
        out_signs_dn = torch.empty((E, N_dn), dtype=torch.bfloat16, device=device) if self.has_rot_out_dn else None
        dn_in_signs = torch.empty((E, K_dn), dtype=torch.bfloat16, device=device)

        gu_sign_in_keys: set[str] = set()
        u_dn_ref: RHT | None = None
        v_out_gu_ref: RHT | None = None
        v_out_dn_ref: RHT | None = None
        packed_groups_by_tag: dict[str, dict[tuple, list[tuple[int, str]]]] = {"gu": {}, "dn": {}}
        plain_items_by_tag: dict[str, list[tuple[int, str]]] = {"gu": [], "dn": []}

        # Pass 1: lightweight header/scale/sign metadata scan (zero packed stream unpacking!)
        for tag, kind, c_buf, u_buf, s_buf, m_buf, os_buf, is_gu in (
            ("gu", gu_key, centre_gu, unit_gu, s_orig_gu, train_mask_gu, out_signs_gu, True),
            ("dn", "down", centre_dn, unit_dn, s_orig_dn, train_mask_dn, out_signs_dn, False),
        ):
            want_shape = (N_gu, K_gu) if is_gu else (N_dn, K_dn)
            want_rot_in = rot_in_gu if is_gu else rot_in_dn
            want_rot_out = rot_out_gu if is_gu else rot_out_dn
            packed_groups = packed_groups_by_tag[tag]
            plain_items = plain_items_by_tag[tag]
            for e in range(E):
                tn = ex_map[e][kind]
                ent = hx.entry(tn)
                N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                rot_in_e = int(ent.get("rot_in", 1))
                rot_out_e = int(ent.get("rot_out", 1))
                if full_shape(hx, tn, (N_e, K_e)) != want_shape:
                    raise RuntimeError(
                        f"L{layer_idx} e={e} {kind}: inconsistent expert shape {full_shape(hx, tn, (N_e, K_e))} != {want_shape}"
                    )
                if rot_in_e != want_rot_in or rot_out_e != want_rot_out:
                    raise RuntimeError(
                        f"L{layer_idx} e={e} {kind}: inconsistent expert rotation "
                        f"(rot_in={rot_in_e}, rot_out={rot_out_e}) != expected "
                        f"(rot_in={want_rot_in}, rot_out={want_rot_out})"
                    )
                if ent["kind"] == "packed":
                    hx._part_loc(tn, "streams")
                    _, _, _, V_e, c_e = hx.code_params(ent)
                    gkey = (str(ent["code"]), N_e, K_e, int(V_e), float(c_e), float(ent["unit"]))
                    packed_groups.setdefault(gkey, []).append((e, tn))
                    c_buf[e, 0, 0] = float(c_e)
                    u_buf[e, 0, 0] = float(ent["unit"])
                    s_row = hx._s_row(tn).to(device=device, dtype=torch.float32)
                    assert_tensor_finite(f"{tn}.s_row", s_row)
                    s_buf[e].copy_(pad_expert(hx, tn, s_row, per_neuron=True) if is_gu else s_row)
                    m_buf[e] = 1.0
                    if is_gu and narrow:
                        m_buf[e].copy_(pad_expert(hx, tn, torch.ones(N_e, device=device), per_neuron=True))
                elif ent["kind"] == "plain8":
                    hx._part_loc(tn, "u8")
                    plain_items.append((e, tn))
                    c_buf[e, 0, 0] = 128.0
                    u_buf[e, 0, 0] = 1.0
                    s_row = hx._s_row(tn).to(device=device, dtype=torch.float32)
                    s_buf[e].copy_(pad_expert(hx, tn, s_row, per_neuron=True) if is_gu else s_row)
                    m_buf[e] = 0.0
                else:
                    raise RuntimeError(f"L{layer_idx} e={e} {kind}: unsupported expert kind {ent['kind']!r}")

                if os_buf is not None:
                    neg = unpack_signs(hx._raw(tn, "out_signs"), N_e, tn)
                    if is_gu:
                        neg = pad_expert(hx, tn, neg, per_neuron=True)
                    v_obj = rht_from_signs(want_shape[0], int(ent["rot_out"]), neg, device)
                    os_buf[e].copy_(v_obj.signs.to(torch.bfloat16))
                    if is_gu and v_out_gu_ref is None:
                        v_out_gu_ref = v_obj
                    elif (not is_gu) and v_out_dn_ref is None:
                        v_out_dn_ref = v_obj
                if is_gu:
                    gu_sign_in_keys.add(str(ent["sign_in"]))
                else:
                    if neuron_mask_dn is not None:
                        neuron_mask_dn[e].copy_(pad_expert(hx, tn, torch.ones(K_e, device=device), per_neuron=True))
                    neg_in = pad_expert(hx, tn, hx.signs(ent["sign_in"]), per_neuron=True)
                    u_dn = RHT.from_signs(neg_in, int(ent["rot_in"]), device=device)
                    dn_in_signs[e].copy_(u_dn.signs.to(torch.bfloat16))
                    if u_dn_ref is None:
                        u_dn_ref = u_dn

        if len(gu_sign_in_keys) != 1:
            raise RuntimeError(f"L{layer_idx}: expected shared gate_up sign_in, got {len(gu_sign_in_keys)}")
        self.shared_u_gu = RHT.from_signs(hx.signs(next(iter(gu_sign_in_keys))), rot_in_gu, device=device)
        assert u_dn_ref is not None
        self.u_dn_b = int(u_dn_ref.b)
        self.v_out_gu_b = int(v_out_gu_ref.b) if v_out_gu_ref is not None else 1
        self.v_out_dn_b = int(v_out_dn_ref.b) if v_out_dn_ref is not None else 1

        def _populate_q_u8(q_gu_dst: torch.Tensor, q_dn_dst: torch.Tensor) -> None:
            for tag, q_buf in (("gu", q_gu_dst), ("dn", q_dn_dst)):
                q_store_dev = q_buf.device
                for gkey, items in packed_groups_by_tag[tag].items():
                    code_nm, N_e, K_e, V_e, c_e, _u_e = gkey
                    cc = hx._cc(code_nm, V=V_e, centre=c_e)
                    sub_b = max(1, min(32, (512 << 20) // max(1, 10 * N_e * K_e)))
                    for start in range(0, len(items), sub_b):
                        sub = items[start : start + sub_b]
                        M = len(sub)
                        raw_all = np.concatenate([hx._streams_u32_rowmajor(tn) for _, tn in sub])
                        if cc.pm.is_split:
                            st = split_streams_to_states(raw_all, cc, M * N_e, K_e, sub[0][1], device=device)
                        else:
                            st = streams_to_states(raw_all, int(cc.L), int(cc.kS), int(cc.V), M * N_e, K_e, device=device)
                        q_batch = untile(cc.qbytes_cpu(st)).reshape(M, N_e, K_e).to(torch.uint8)
                        del st
                        for idx_b, (e, tn) in enumerate(sub):
                            q_buf[e].copy_(pad_expert(hx, tn, q_batch[idx_b]).to(q_store_dev))
                        del q_batch
                for e, tn in plain_items_by_tag[tag]:
                    q_buf[e].copy_(pad_expert(hx, tn, hx.u8(tn)).to(q_store_dev))

        # Pass 2: materialize q_u8 ONLY in resident/offload modes (0 bytes in stream_packed mode!)
        if self.stream_packed:
            self._q_u8_gu_cpu = None
            self._q_u8_dn_cpu = None
            self.q_u8_gu = None
            self.q_u8_dn = None
        elif self.offload_q and shared_q_store is not None:
            from fitq.convert.shared_experts import SharedTensorSpec

            specs = [
                SharedTensorSpec("gu", (E, N_gu, K_gu), torch.uint8),
                SharedTensorSpec("dn", (E, N_dn, K_dn), torch.uint8),
            ]
            ro_q, _ = shared_q_store.get_or_create(
                f"heal_q_L{layer_idx:03d}_ex",
                specs,
                lambda dst: _populate_q_u8(dst["gu"], dst["dn"]),
            )
            self._q_u8_gu_cpu = ro_q["gu"]
            self._q_u8_dn_cpu = ro_q["dn"]
            self.q_u8_gu = None
            self.q_u8_dn = None
        elif self.offload_q:
            q_u8_gu = torch.empty((E, N_gu, K_gu), dtype=torch.uint8, device="cpu")
            q_u8_dn = torch.empty((E, N_dn, K_dn), dtype=torch.uint8, device="cpu")
            _populate_q_u8(q_u8_gu, q_u8_dn)
            self._q_u8_gu_cpu = q_u8_gu.pin_memory() if (device.type == "cuda" and pin_offload_q) else q_u8_gu
            self._q_u8_dn_cpu = q_u8_dn.pin_memory() if (device.type == "cuda" and pin_offload_q) else q_u8_dn
            self.q_u8_gu = None
            self.q_u8_dn = None
        else:
            q_u8_gu = torch.empty((E, N_gu, K_gu), dtype=torch.uint8, device=device)
            q_u8_dn = torch.empty((E, N_dn, K_dn), dtype=torch.uint8, device=device)
            _populate_q_u8(q_u8_gu, q_u8_dn)
            self._q_u8_gu_cpu = None
            self._q_u8_dn_cpu = None
            self.register_buffer("q_u8_gu", q_u8_gu, persistent=False)
            self.register_buffer("q_u8_dn", q_u8_dn, persistent=False)

        self.register_buffer("centre_gu", centre_gu, persistent=False)
        self.register_buffer("unit_gu", unit_gu, persistent=False)
        self.register_buffer("centre_dn", centre_dn, persistent=False)
        self.register_buffer("unit_dn", unit_dn, persistent=False)
        self.register_buffer("s_row_orig_gu", s_orig_gu, persistent=False)
        self.register_buffer("s_row_orig_dn", s_orig_dn, persistent=False)
        self.register_buffer("train_mask_gu", train_mask_gu, persistent=False)
        self.register_buffer("train_mask_dn", train_mask_dn, persistent=False)
        if neuron_mask_dn is not None:
            self.register_buffer("neuron_mask_dn", neuron_mask_dn, persistent=False)
        else:
            self.neuron_mask_dn = None
        if out_signs_gu is not None:
            self.register_buffer("out_signs_gu", out_signs_gu, persistent=False)
        else:
            self.out_signs_gu = None
        if out_signs_dn is not None:
            self.register_buffer("out_signs_dn", out_signs_dn, persistent=False)
        else:
            self.out_signs_dn = None
        self.register_buffer("dn_in_signs", dn_in_signs, persistent=False)

        self.delta_gu = nn.Parameter(torch.zeros((E, N_gu), dtype=torch.float32, device=device), requires_grad=False)
        self.delta_dn = nn.Parameter(torch.zeros((E, N_dn), dtype=torch.float32, device=device), requires_grad=False)

    def resident_q_u8_bytes(self) -> int:
        tot = 0
        for t in (self.q_u8_gu, self.q_u8_dn, self._q_u8_gu_cpu, self._q_u8_dn_cpu):
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot

    def _eff_scale(self, s_orig: torch.Tensor, delta: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s_raw = s_orig * (1.0 + (delta.clamp(-DELTA_CLAMP, DELTA_CLAMP) * mask))
        return clamp_fp32_scale(s_raw)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        T, K_top = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        flat_sorted = flat[order]
        counts = torch.bincount(flat, minlength=self.num_experts)
        offs = counts.cumsum(0, dtype=torch.int32)
        tok = order // K_top
        wts = top_k_weights.reshape(-1)[order].float()

        shared_a_sc = quantize_activation_a8_ste(
            hidden_states, self.shared_u_gu, self.a8_block_size, out_dtype=torch.bfloat16
        )
        a_gu = shared_a_sc[tok]
        s_gu_eff = self._eff_scale(self.s_row_orig_gu, self.delta_gu, self.train_mask_gu)
        if self.stream_packed:
            assert self._hx is not None
            z_gu = _StreamGroupedPackedScaleMatmulFn.apply(
                a_gu,
                s_gu_eff,
                offs,
                flat_sorted,
                self._hx,
                self.gu_tnames,
                self.centre_gu,
                self.unit_gu,
                self.N_gu,
                self.K_gu,
                self._stream_chunk_bytes,
            )
        else:
            q_gu_ref = self._q_u8_gu_cpu if self.offload_q else self.q_u8_gu
            assert q_gu_ref is not None
            z_gu = _GroupedPackedScaleMatmulFn.apply(
                a_gu, s_gu_eff, offs, flat_sorted, q_gu_ref, self.centre_gu, self.unit_gu, self.offload_q
            )
        if self.has_rot_out_gu and self.out_signs_gu is not None:
            gu = (fast_hadamard(z_gu, self.v_out_gu_b) * self.out_signs_gu[flat_sorted].float()).to(hidden_states.dtype)
        else:
            gu = z_gu.to(hidden_states.dtype)

        if self._apply_gate is not None:
            h = self._apply_gate(gu)
        elif not self.is_gated:
            h = self.act_fn(gu)
        else:
            g, u = gu.chunk(2, dim=-1)
            h = self.act_fn(g) * u

        if self.neuron_mask_dn is not None:
            h = h * self.neuron_mask_dn[flat_sorted].to(h.dtype)

        a_dn = quantize_per_expert_a8_ste(
            h, self.dn_in_signs, flat_sorted, self.u_dn_b, self.a8_block_size, out_dtype=torch.bfloat16
        )
        s_dn_eff = self._eff_scale(self.s_row_orig_dn, self.delta_dn, self.train_mask_dn)
        if self.stream_packed:
            assert self._hx is not None
            z_dn = _StreamGroupedPackedScaleMatmulFn.apply(
                a_dn,
                s_dn_eff,
                offs,
                flat_sorted,
                self._hx,
                self.dn_tnames,
                self.centre_dn,
                self.unit_dn,
                self.N_dn,
                self.K_dn,
                self._stream_chunk_bytes,
            )
        else:
            q_dn_ref = self._q_u8_dn_cpu if self.offload_q else self.q_u8_dn
            assert q_dn_ref is not None
            z_dn = _GroupedPackedScaleMatmulFn.apply(
                a_dn, s_dn_eff, offs, flat_sorted, q_dn_ref, self.centre_dn, self.unit_dn, self.offload_q
            )
        if self.has_rot_out_dn and self.out_signs_dn is not None:
            y = fast_hadamard(z_dn, self.v_out_dn_b) * self.out_signs_dn[flat_sorted].float()
        else:
            y = z_dn

        if self.post_expert_norm is not None:
            y_in = y.to(hidden_states.dtype)
            offs_l = offs.cpu().tolist()
            y_parts: list[torch.Tensor] = []
            prev = 0
            for e in range(self.num_experts):
                cur = int(offs_l[e])
                if cur > prev:
                    y_parts.append(self.post_expert_norm(y_in[prev:cur], e).float())
                prev = cur
            if y_parts:
                y = torch.cat(y_parts, dim=0)

        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
        out = (y * wts[:, None]).index_select(0, inv_order).view(T, K_top, -1).sum(dim=1)
        return out.to(hidden_states.dtype)

    def reset_deltas(self) -> None:
        with torch.no_grad():
            self.delta_gu.zero_()
            self.delta_dn.zero_()
            self.delta_gu.requires_grad_(False)
            self.delta_dn.requires_grad_(False)
            self.delta_gu.grad = None
            self.delta_dn.grad = None

    def export_scales_fp32(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            s_gu = self.s_row_orig_gu * (1.0 + (self.delta_gu.clamp(-DELTA_CLAMP, DELTA_CLAMP) * self.train_mask_gu))
            s_dn = self.s_row_orig_dn * (1.0 + (self.delta_dn.clamp(-DELTA_CLAMP, DELTA_CLAMP) * self.train_mask_dn))
            keep_gu = self.train_mask_gu.expand_as(s_gu).cpu() > 0.5   # the stored rows of a packed expert, in stored order
            m_dn = self.train_mask_dn.squeeze(-1).cpu().tolist()
        for e in range(self.num_experts):
            if bool(keep_gu[e].any()):
                out[self.gu_tnames[e]] = clamp_fp32_scale(s_gu[e].detach().cpu().float()[keep_gu[e]]).contiguous()
            if m_dn[e] > 0.5:
                out[self.dn_tnames[e]] = clamp_fp32_scale(s_dn[e].detach().cpu().float()).contiguous()
        return out


# =============================================================================
# 5. Core Healer Class + Controls A/B/C + Training Loop
# =============================================================================
