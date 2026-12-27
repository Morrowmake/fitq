# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Inkling-2-Mini (``code_path = 'inkling2_loop'``) and Inkling-2-Small (``code_path = 'inkling2_small'``)
streaming adapters: looped/unlooped attention-residual carry, transformers conversion-mapping loader,
and FP32-accumulated softcapped SwiGLU MoE experts."""
from __future__ import annotations

from collections import OrderedDict
import inspect
import re
import threading
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import (
    ThreadLocalSlot,
    dispatch_grouped_experts,
    fill_module,
)
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family

_CONV_PROBE_LOCK = threading.Lock()
_KW_CACHE_MAX = 2
_CHUNK_Q_MIN_S = 8192
_BATCH_CHUNK_MIN_ELEMS = 1 << 23  # 8M (e.g. B=8, S>=1024): bit-exact B-chunking cuts B=8@4K VRAM 10x


def _should_chunk_attn(B: int, S: int, min_s: int = _CHUNK_Q_MIN_S) -> bool:
    return int(S) >= int(min_s)


def _should_batch_chunk_attn(B: int, S: int, min_s: int = _CHUNK_Q_MIN_S) -> bool:
    return int(B) > 1 and int(S) < int(min_s) and (int(B) * int(S) * int(S) > _BATCH_CHUNK_MIN_ELEMS)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, h_kv, s, d = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)


class _CausalRPBSkewFn(torch.autograd.Function):
    """0-bit exact, zero-gather Toeplitz skew for ``pb[q, k] = rel_logits[q, off + q - k]`` (0 <= d < E).

    Eliminates ``rel_logits.gather(-1, clamped_idx).masked_fill(out_of_range, 0)`` whose backward under
    ``torch.use_deterministic_algorithms(True)`` triggers deterministic ``scatter_add_`` radix sorts over
    clamped out-of-range positions (e.g. ``24 x 2048 x 2048 = 100M`` elements per backward pass).
    """

    @staticmethod
    def forward(ctx, rel_logits: torch.Tensor, kv_len: int, offset: int) -> torch.Tensor:
        B, H, Q, E = (int(s) for s in rel_logits.shape)
        K = int(kv_len)
        off = int(offset)
        ctx.kv_len = K
        ctx.offset = off
        ctx.rel_extent = E
        if Q == 0 or K == 0 or E == 0:
            return rel_logits.new_zeros((B, H, Q, K))
        j_min = E - Q - off
        j_max = E + K - 2 - off
        if j_max < 0 or j_min >= E:
            return rel_logits.new_zeros((B, H, Q, K))
        pad_l = max(0, -j_min)
        pad_r = max(0, j_max - (E - 1))
        rev = rel_logits.flip(-1).contiguous()
        buf = F.pad(rev, (pad_l, pad_r))
        W = pad_l + E + pad_r
        c0 = pad_l + (E - 1 - off)
        return buf.as_strided((B, H, Q, K), (H * Q * W, Q * W, W - 1, 1), storage_offset=c0).contiguous()

    @staticmethod
    def backward(ctx, grad_pb: torch.Tensor):
        B, H, Q, K = (int(s) for s in grad_pb.shape)
        E = int(ctx.rel_extent)
        off = int(ctx.offset)
        if Q == 0 or K == 0 or E == 0:
            return grad_pb.new_zeros((B, H, Q, E)), None, None
        k_min = off - (E - 1)
        k_max = Q - 1 + off
        if k_max < 0 or k_min >= K:
            return grad_pb.new_zeros((B, H, Q, E)), None, None
        g_pad_l = max(0, -k_min)
        g_pad_r = max(0, k_max - (K - 1))
        gbuf = F.pad(grad_pb.contiguous(), (g_pad_l, g_pad_r))
        Wg = g_pad_l + K + g_pad_r
        gc0 = g_pad_l + k_min
        grad_rev = gbuf.as_strided((B, H, Q, E), (H * Q * Wg, Q * Wg, Wg + 1, 1), storage_offset=gc0)
        return grad_rev.flip(-1).contiguous(), None, None


def rpb_toeplitz_bias(rel_logits: torch.Tensor, kv_len: int, offset: int = 0) -> torch.Tensor:
    """Apply exact causal Toeplitz relative position bias without ``gather`` / deterministic ``scatter_add_``."""
    return _CausalRPBSkewFn.apply(rel_logits, int(kv_len), int(offset))


def _bind_fast_rpb(rpb: nn.Module) -> None:
    """Bind zero-gather Toeplitz RPB onto ``rpb`` when ``relative_distance`` is marked standard causal ``q - k``."""
    if getattr(rpb, "_fitq_fast_rpb_bound", False):
        return
    orig_fwd = type(rpb).forward

    def _fast_rpb_forward(self, hidden_states: torch.Tensor, relative_distance: torch.Tensor, position_ids: torch.Tensor):
        if getattr(relative_distance, "_fitq_causal_toeplitz", False) and relative_distance.ndim == 2:
            relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
            relative_states = self.norm(relative_states, position_ids)
            rel_logits = (relative_states @ self.proj).transpose(1, 2)
            return rpb_toeplitz_bias(rel_logits, int(relative_distance.shape[1]), 0)
        return orig_fwd(self, hidden_states, relative_distance, position_ids)

    rpb.forward = types.MethodType(_fast_rpb_forward, rpb)
    rpb._fitq_fast_rpb_bound = True


def _bind_chunked_attention(attn: nn.Module) -> None:
    """Bind memory-bounded bit-exact chunked-Q eager attention onto an Inkling2 attention module."""
    if getattr(attn, "_fitq_chunked_attn_bound", False):
        return
    cls_fwd = type(attn).forward
    sig = inspect.signature(cls_fwd)

    def _chunked_forward(self, *args, **kwargs):
        ba = sig.bind(self, *args, **kwargs)
        ba.apply_defaults()
        args_d = ba.arguments
        hidden_states = args_d["hidden_states"]
        attention_mask = args_d.get("attention_mask")
        relative_distance = args_d.get("relative_distance")
        cache = args_d.get("cache")
        extra_kw = args_d.get("kwargs") or {}
        B_in = int(hidden_states.shape[0])
        S_q = int(hidden_states.shape[1])
        min_s = int(getattr(self, "_fitq_chunk_min_s", _CHUNK_Q_MIN_S))
        use_q_chunk = _should_chunk_attn(B_in, S_q, min_s) or attention_mask is None or relative_distance is None
        use_b_chunk = (not use_q_chunk) and _should_batch_chunk_attn(B_in, S_q, min_s)
        if cache is not None or self.training or extra_kw.get("output_attentions") or not (use_q_chunk or use_b_chunk):
            return cls_fwd(self, *args, **kwargs)

        key_hidden_states = args_d.get("key_hidden_states")
        value_hidden_states = args_d.get("value_hidden_states")
        if key_hidden_states is None:
            key_hidden_states = hidden_states
        if value_hidden_states is None:
            value_hidden_states = hidden_states
        conv_mask = args_d.get("conv_mask")
        cache_offset = args_d.get("cache_offset", 0)
        input_shape = hidden_states.shape[:-1]
        pos_ids = extra_kw["position_ids"]

        query_states = self.q_proj(hidden_states, pos_ids)
        key_states = self.k_proj(
            key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kw
        )
        value_states = self.v_proj(
            value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kw
        )

        rpb = self.relative_position_bias
        rel_states = rpb.linear(hidden_states).view(*input_shape, rpb.num_heads, -1)
        rel_states = rpb.norm(rel_states, pos_ids)
        sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

        key_full = _repeat_kv(key_states, self.num_key_value_groups)
        val_full = _repeat_kv(value_states, self.num_key_value_groups)
        del key_states, value_states

        B, H, _, _ = query_states.shape
        S_k = int(key_full.shape[2])
        dev = query_states.device
        q_dtype = query_states.dtype
        rel_extent = int(rpb.rel_extent)

        use_toeplitz = (relative_distance is None) or bool(getattr(relative_distance, "_fitq_causal_toeplitz", False))
        if use_b_chunk:
            # Bit-exact batch-element chunking: preserves full [S, S] GEMM shapes per row while cutting
            # B=8@4K attention VRAM from ~38.6 GiB to ~3.8 GiB (0.000000e+00 max diff vs unchunked).
            if not use_toeplitz:
                g_idx_1 = relative_distance.clamp(0, rel_extent - 1).expand(1, H, -1, -1)
                out_of_range = (relative_distance < 0) | (relative_distance >= rel_extent)
            out_b: list[torch.Tensor] = []
            mask_batched = int(attention_mask.shape[0]) == int(B)
            for b in range(int(B)):
                rel_logits_b = (rel_states[b : b + 1] @ rpb.proj).transpose(1, 2)
                if use_toeplitz:
                    pb_b = rpb_toeplitz_bias(rel_logits_b, S_k, 0)
                else:
                    pb_b = rel_logits_b.gather(-1, g_idx_1).masked_fill(out_of_range, 0.0)
                del rel_logits_b
                mask_b = attention_mask[b : b + 1] if mask_batched else attention_mask
                aw = torch.matmul(query_states[b : b + 1], key_full[b : b + 1].transpose(2, 3)) * self.scaling
                aw = aw + pb_b
                del pb_b
                aw = aw + mask_b
                combined = torch.cat([aw, sinks[b : b + 1]], dim=-1).float()
                del aw
                probs = F.softmax(combined, dim=-1)[..., :-1].to(q_dtype)
                del combined
                out_b.append(torch.matmul(probs, val_full[b : b + 1]).transpose(1, 2))
                del probs
            attn_output = torch.cat(out_b, dim=0).contiguous().reshape(*input_shape, -1)
            attn_output = self.o_proj(attn_output, hidden_states)
            return attn_output, None

        sw = getattr(self, "sliding_window", None)
        is_causal = bool(getattr(self, "is_causal", True))
        neg_fill = torch.finfo(q_dtype).min

        override_chunk = getattr(self, "_fitq_q_chunk", None)
        if override_chunk is not None:
            q_chunk = max(1, int(override_chunk))
        elif sw is not None:
            q_chunk = max(256, min(2048, 2048 // max(1, int(B))))
        else:
            # Cap FP32 attention score tile at <= ~1.5 GiB across all batch sizes and sequence lengths.
            max_q = int((1536 << 20) // max(1, int(B) * int(H) * S_k * 4))
            q_chunk = max(128, min(2048, (max_q // 128) * 128 or 128))

        out_chunks: list[torch.Tensor] = []
        for q0 in range(0, S_q, q_chunk):
            q1 = min(S_q, q0 + q_chunk)
            if is_causal and S_q == S_k:
                k1 = q1
                k0 = max(0, q0 - (int(sw) - 1)) if sw is not None else 0
            else:
                k0, k1 = 0, S_k

            if relative_distance is not None:
                rel_dist_c = relative_distance[q0:q1, k0:k1]
            else:
                q_pos = torch.arange(q0, q1, device=dev)
                k_pos = torch.arange(k0, k1, device=dev)
                rel_dist_c = q_pos[:, None] - k_pos[None, :]

            if attention_mask is not None:
                mask_c = attention_mask[:, :, q0:q1, k0:k1]
            else:
                invalid = rel_dist_c < 0
                if sw is not None:
                    invalid = invalid | (rel_dist_c >= int(sw))
                mask_c = torch.zeros((1, 1, q1 - q0, k1 - k0), dtype=q_dtype, device=dev)
                mask_c.masked_fill_(invalid.unsqueeze(0).unsqueeze(0), neg_fill)

            rel_c = (rel_states[:, q0:q1] @ rpb.proj).transpose(1, 2)
            if use_toeplitz:
                pos_bias_c = rpb_toeplitz_bias(rel_c, k1 - k0, q0 - k0)
                del rel_c
            else:
                g_idx = rel_dist_c.clamp(0, rel_extent - 1).expand(B, H, -1, -1)
                pos_bias_c = rel_c.gather(-1, g_idx)
                pos_bias_c = pos_bias_c.masked_fill((rel_dist_c < 0) | (rel_dist_c >= rel_extent), 0.0)
                del rel_c, g_idx

            aw = torch.matmul(query_states[:, :, q0:q1, :], key_full[:, :, k0:k1, :].transpose(2, 3)) * self.scaling
            aw = aw + pos_bias_c
            del pos_bias_c
            aw = aw + mask_c
            del mask_c, rel_dist_c

            combined = torch.cat([aw, sinks[:, :, q0:q1, :]], dim=-1).float()
            del aw
            probs = F.softmax(combined, dim=-1)[..., :-1].to(q_dtype)
            del combined
            out_chunks.append(torch.matmul(probs, val_full[:, :, k0:k1, :]).transpose(1, 2))
            del probs

        attn_output = torch.cat(out_chunks, dim=1).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output, hidden_states)
        return attn_output, None

    attn.forward = types.MethodType(_chunked_forward, attn)
    attn._fitq_chunked_attn_bound = True
    rpb_mod = getattr(attn, "relative_position_bias", None)
    if rpb_mod is not None:
        _bind_fast_rpb(rpb_mod)


def experts_forward_f32(self, hidden_states, top_k_index, top_k_weights):
    """Routed experts forward with FP32 accumulation across tokens (both on-GPU and CPU-offloaded)."""
    return dispatch_grouped_experts(self, hidden_states, top_k_index, top_k_weights, accum_dtype=torch.float32)


class _DtypeOf:
    """Stands in for the model in transformers' conversion ops (queries target parameter dtype only)."""

    def __init__(self, dtype):
        self.dtype = dtype

    def get_parameter(self, name):
        return torch.empty(0, dtype=self.dtype)


@register_family("inkling2_loop")
class Inkling2LoopArch(DecoderArch):
    """Inkling-2-Mini text model (looped attention-residual schedule), one layer application at a time."""

    CODE_PATH = "inkling2_loop"

    def _resolve_classes(self) -> None:
        c = self.st.arch["classes"]
        self.Norm, self.Rot = getattr(self.M, c["norm"]), None
        self.layer_classes = {k: getattr(self.M, v) for k, v in c["layers"].items()}

    def _configure_text_config(self) -> None:
        self.tc._attn_implementation = "eager"
        self.tc.use_cache = False

    def _resolve_head_name(self) -> str:
        if self.tied:
            raise ValueError(f"{self.CODE_PATH}: the converter expects separate embedding and head tensors")
        return self.st.head_name

    compact_history_slots = True

    def _init_carry(self) -> None:
        tc, L, D = self.tc, self.n_layers, self.D
        self.loop = (tc.loop_layer_index_start, tc.loop_layer_index_end)
        self.passes = P = tc.loop_num_passes
        self.block = tc.n_layers_per_attn_res_block
        ls, le = self.loop
        if not (0 < ls <= le <= L) or P < 1:
            raise ValueError(f"inkling2_loop: loop layers {ls}..{le - 1} of {L}, {P} passes: not a supported loop")
        self._schedule = (
            [(l, 0) for l in range(ls)]
            + [(l, p) for p in range(P) for l in range(ls, le)]
            + [(l, 0) for l in range(le, L)]
        )
        self.counts = []
        nb = npre = nprev = 0
        for l, p in self._schedule:
            if l == ls and p == 0:
                npre = nb
            elif l == ls:
                nprev, nb = nb - npre - 1, npre
            self.counts.append((nb, npre, nprev))
            nb += l % self.block == 0
        self.final_blocks = nb
        nbm = max(max(n for n, _, _ in self.counts), nb)
        self.slots = {"h": (0, 1), "blocks": (1, nbm)}
        if P > 1:
            o = 1 + nbm
            self.slots.update(
                pre_h=(o, 1), pre_blocks=(o + 1, npre),
                prev_blocks=(o + 1 + npre, nprev), prev_h=(o + 1 + npre + nprev, 1),
            )
        self.W = D * sum(n for _, n in self.slots.values())
        self._sidecar = ThreadLocalSlot()
        self._init_conversion_mapping()

    def _init_conversion_mapping(self) -> None:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

        st = self.st
        mp = get_checkpoint_conversion_mapping(st.arch["conversion_mapping"])
        ren = [t for t in mp if isinstance(t, WeightRenaming)]
        self._converters = [t for t in mp if isinstance(t, WeightConverter)]
        self.target, self.conv_of = {}, {}
        for k in self.ck.names(st.prefix):
            t, src = rename_source_key(k, ren, self._converters)
            self.target[k] = t
            if src is not None:
                self.conv_of[k] = next(cv for cv in self._converters if src in cv.source_patterns)
        lp = st.arch["module_layer_prefix"]
        self.layer_src: dict = {}
        self.model_src: dict = {}
        for k, t in self.target.items():
            if t.startswith(lp):
                l, _, local = t[len(lp) :].partition(".")
                self.layer_src.setdefault(int(l), {}).setdefault(local, []).append(k)
            else:
                self.model_src.setdefault(t, []).append(k)
        for l in range(self.n_layers):
            if l not in self.layer_src:
                raise KeyError(f"{self.path}: no checkpoint tensors for decoder layer {l}")

    def _final_input_cls(self):
        return self.M.Inkling2LoopBlockAttentionResidual

    def _message_input_cls(self):
        return self.M.Inkling2LoopMessageAttentionResidual if getattr(self, "passes", 1) > 1 else None

    def _load_ends(self) -> None:
        tc, D = self.tc, self.D
        mn = self.st.arch["model_names"]
        self.embed_w = self._model_tensor(mn["embedding"]).to(self.dev, self.dtype)
        msg_cls = self._message_input_cls()
        with torch.device("meta"):
            en = self.Norm(D, eps=tc.rms_norm_eps)
            norm = self.Norm(D, eps=tc.rms_norm_eps)
            fin = self._final_input_cls()(tc)
            msg = msg_cls(tc) if msg_cls is not None else None
        self.embed_norm = self._fill(en, {"weight": self._model_tensor(mn["embed_norm"])}, "embedding norm")
        self.norm = self._fill(norm, {"weight": self._model_tensor(mn["final_norm"])}, "final norm")
        self.final_input = self._fill(fin, {"query": self._model_tensor(mn["final_input"])}, "final input",
                                      keep_name="final_input")
        self.message_input = (
            self._fill(msg, {"query": self._model_tensor(mn["message_input"])}, "message input",
                       keep_name="message_input")
            if msg is not None else None
        )
        self.unpadded = int(getattr(tc, "unpadded_vocab_size", None) or tc.vocab_size)

    @property
    def schedule(self) -> list[tuple[int, int]]:
        return self._schedule

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, schedule=[list(a) for a in self.schedule])
        return d

    # -- checkpoint conversion mapping ----------------------------------------------------------------------------------
    def _convert(self, cv, srcs: dict) -> torch.Tensor:
        d = {}
        for k, t in srcs.items():
            pat = next(p for p in cv.source_patterns if self.conv_of[k] is cv and re.search(p, k) is not None)
            d[pat] = t
        for op in cv.operations:
            d = op.convert(d, source_patterns=cv.source_patterns, target_patterns=cv.target_patterns,
                           model=_DtypeOf(self.dtype), config=self.tc, full_layer_name=cv.target_patterns[0])
        if len(d) != 1:
            raise RuntimeError(f"converter {cv.source_patterns}: {len(d)} outputs, one expected")
        return next(iter(d.values()))

    def _probe_converter_row_perm(self, cv, src_name: str, shape: tuple[int, ...]) -> tuple[bool, np.ndarray | None]:
        if len(shape) not in (2, 3):
            return False, None
        n_rows = int(shape[-2])
        if n_rows <= 0 or n_rows > (1 << 23):
            return False, None
        key = (id(cv), len(shape), n_rows)
        with _CONV_PROBE_LOCK:
            cache = getattr(self, "_conv_row_perm_cache", None)
            if cache is None:
                cache = self._conv_row_perm_cache = {}
            if key in cache:
                return cache[key]
        probe_shape = (1, n_rows, 1) if len(shape) == 3 else (n_rows, 1)
        ok, perm = False, None
        try:
            p1 = torch.arange(n_rows, dtype=torch.float32).view(*probe_shape)
            o1, o2 = self._convert(cv, {src_name: p1}), self._convert(cv, {src_name: p1 + 1024.0})
            if tuple(o1.shape) == probe_shape and tuple(o2.shape) == probe_shape:
                f1, f2 = o1.reshape(-1).float(), o2.reshape(-1).float()
                if torch.equal(f2 - f1, torch.full_like(f1, 1024.0)):
                    idx = f1.to(torch.int64).numpy()
                    if torch.equal(f1, torch.from_numpy(idx.astype(np.float32))):
                        ident = np.arange(n_rows, dtype=np.int64)
                        if np.array_equal(idx, ident):
                            ok, perm = True, None
                        elif np.array_equal(np.sort(idx), ident):
                            ok, perm = True, np.ascontiguousarray(idx, dtype=np.int64)
        except Exception:
            ok, perm = False, None
        with _CONV_PROBE_LOCK:
            self._conv_row_perm_cache[key] = (ok, perm)
        return ok, perm

    def _tensor_of(self, names: list, allow_packed: bool = False):
        from fitq.format.blockfp_gpu import PackedBlockFP, is_packed_blockfp_source

        cvs = {id(self.conv_of[k]) for k in names if k in self.conv_of}
        if not cvs:
            if len(names) != 1:
                raise KeyError(f"{names}: several checkpoint tensors renamed to one module tensor")
            if allow_packed:
                bfp = self.ck.blockfp(names[0])
                if bfp is not None and is_packed_blockfp_source(bfp):
                    return PackedBlockFP.from_block_source(bfp)
            return self.ck.get(names[0])
        if len(cvs) != 1 or len(names) != len([k for k in names if k in self.conv_of]):
            raise KeyError(f"{names}: mixed converters")
        cv = self.conv_of[names[0]]
        if allow_packed and len(names) == 1:
            bfp = self.ck.blockfp(names[0])
            if bfp is not None and is_packed_blockfp_source(bfp):
                ok, perm = self._probe_converter_row_perm(cv, names[0], bfp.shape)
                if ok:
                    return PackedBlockFP.from_block_source(bfp, row_order=perm)
        return self._convert(cv, {k: self.ck.get(k) for k in names})

    def _model_tensor(self, name: str) -> torch.Tensor:
        if name not in self.model_src:
            raise KeyError(f"{self.path}: no checkpoint tensor converts to {name}")
        return self._tensor_of(self.model_src[name])

    def layer_names(self, l: int) -> list[str]:
        return [k for v in self.layer_src[l].values() for k in v]

    def read_layer(
        self,
        l: int,
        pool=None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
    ) -> dict:
        skip_set = set(skip_names) if skip_names else ()
        if skip_routed_experts:
            skip_local = set(self.expert_tensor_names(""))
            items = [
                (local, names) for local, names in self.layer_src[l].items()
                if local not in skip_local and not (skip_set and names and all(k in skip_set for k in names))
            ]
            if pool is None or len(items) <= 1:
                return {local: self._tensor_of(names, allow_packed=True) for local, names in items}
            futs = {local: pool.submit(self._tensor_of, names, True) for local, names in items}
            return {local: f.result() for local, f in futs.items()}
        shared_ex = self._try_open_shared_experts(l)
        items = [
            (local, names) for local, names in self.layer_src[l].items()
            if (shared_ex is None or local not in shared_ex)
            and not (skip_set and names and all(k in skip_set for k in names))
        ]
        if pool is None or len(items) <= 1:
            raw = {local: self._tensor_of(names, allow_packed=True) for local, names in items}
        else:
            futs = {local: pool.submit(self._tensor_of, names, True) for local, names in items}
            raw = {local: f.result() for local, f in futs.items()}
        if shared_ex is not None:
            raw["_shared_experts"] = shared_ex
        return raw

    def is_loop(self, l: int) -> bool:
        return self.loop[0] <= l < self.loop[1]

    def new_layer(self, l: int) -> nn.Module:
        kind = "sliding" if self.tc.layer_types[l] == self.st.arch["sliding_type"] else "full"
        return self.layer_classes[f"{kind}_{'loop' if self.is_loop(l) else 'plain'}"](self.tc, l)

    def _fill(
        self,
        mod: nn.Module,
        raw: dict,
        where: str,
        keep_name: str = "",
        layer_idx: int = -1,
        *,
        pre_filled: set[str] | None = None,
        plan_offload: bool = True,
    ) -> nn.Module:
        extra_fp32 = frozenset(
            n for n in raw if keep_name and any(k in f"{keep_name}.{n}" for k in getattr(self, "keep_fp32", ()))
        )
        mod, offload_names, chunk_size = fill_module(
            self, mod, raw, where, extra_fp32=extra_fp32, pre_filled=pre_filled, plan_offload=plan_offload
        )
        self._bind_experts(mod, layer_idx, offload_names, chunk_size)
        ex = self.experts(mod)
        if ex is not None:
            ex.forward = experts_forward_f32.__get__(ex)
        attn = getattr(mod, "self_attn", None)
        if attn is not None and hasattr(attn, "relative_position_bias") and hasattr(attn, "q_proj"):
            _bind_chunked_attention(attn)
        return mod

    def expert_blocks(self, l: int) -> dict:
        from fitq.format.blockfp import gate_up_order

        if l < 0 or not hasattr(self, "layer_src") or l not in self.layer_src:
            return {}
        xm = self.st.arch["experts"]["module"]
        out = {}
        for local, kind in ((f"{xm}.gate_up_proj", "gate_up"), (f"{xm}.down_proj", "down")):
            names = self.layer_src[l].get(local) or []
            src = self.ck.blockfp(names[0]) if len(names) == 1 else None
            if src is None:
                continue
            if not src.experts:
                raise ValueError(f"layer {l}: {names[0]} is block-scaled but not a per-expert tensor")
            out[kind] = (src, gate_up_order(src.shape[1], "interleaved") if kind == "gate_up" else None)
        return out

    def build_layer(
        self,
        l: int,
        raw: dict | None = None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
        skip_params: set[str] | frozenset[str] | None = None,
    ) -> nn.Module:
        if skip_params:
            raw = (
                self.read_layer(l, self.read_pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
                if raw is None
                else raw
            )
            with torch.device("meta"):
                layer = self.new_layer(l)
            layer, offload_names, chunk_size = self._plan_and_fill_skipped_layer(layer, l, raw, skip_params)
            self._bind_experts(layer, l, offload_names, chunk_size)
            ex = self.experts(layer)
            if ex is not None:
                ex.forward = experts_forward_f32.__get__(ex)
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "relative_position_bias") and hasattr(attn, "q_proj"):
                _bind_chunked_attention(attn)
            return layer
        raw = self.read_layer(l, self.read_pool, skip_routed_experts=skip_routed_experts) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        pre_filled = set(self.expert_tensor_names("")) if skip_routed_experts else None
        return self._fill(
            layer, raw, f"layer {l}", layer_idx=l, pre_filled=pre_filled, plan_offload=(not skip_routed_experts)
        )

    def layer_kwargs(self, B: int, S: int) -> dict:
        if not isinstance(self._kw, OrderedDict):
            self._kw = OrderedDict(self._kw)
        key = (B, S)
        if key in self._kw:
            self._kw.move_to_end(key)
            return self._kw[key]
        pos = torch.arange(S, device=self.dev).unsqueeze(0)
        if _should_chunk_attn(B, S):
            # Chunked-Q attention builds [q0:q1, k0:k1] masks & relative_distance slices on the fly,
            # avoiding multi-GiB full [B, 1, S, S] / [S, S] allocations at 4K/16K+ or large batches.
            x_tiny = torch.empty((B, 1, self.D), dtype=self.dtype, device=self.dev)
            conv = getattr(self.M, self.st.arch["conv_mask"])(
                config=self.tc, inputs_embeds=x_tiny, attention_mask=None, cache=None, position_ids=pos[:, :1],
            )
            entry = {
                t: dict(attention_mask=None, conv_mask=conv, cache=None, position_ids=pos, relative_distance=None)
                for t in self.st.arch["layer_types"]
            }
        else:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            mk = dict(config=self.tc, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
            conv = getattr(self.M, self.st.arch["conv_mask"])(**mk)
            # When cache is None, get_relative_distance is identical across full and sliding layers.
            rel_dist = self.M.get_relative_distance(x, None, is_sliding=False)
            pos_1d = torch.arange(S, device=self.dev)
            if rel_dist is not None and rel_dist.ndim == 2 and tuple(rel_dist.shape) == (S, S) and torch.equal(rel_dist, pos_1d[:, None] - pos_1d[None, :]):
                rel_dist._fitq_causal_toeplitz = True
            entry = {
                t: dict(
                    attention_mask=getattr(self.M, fn)(**mk), conv_mask=conv, cache=None, position_ids=pos,
                    relative_distance=rel_dist,
                )
                for t, fn in self.st.arch["layer_types"].items()
            }
        self._kw[key] = entry
        while len(self._kw) > _KW_CACHE_MAX:
            self._kw.popitem(last=False)
        return entry

    # -- carried state & history ----------------------------------------------------------------------------------------
    def app_of(self, l: int, app: int | None) -> int:
        if app is None:
            hits = [a for a, (m, _) in enumerate(self.schedule) if m == l]
            if len(hits) != 1:
                raise ValueError(f"layer {l} runs {len(hits)} times (loop layer): run_layer needs its application")
            return hits[0]
        if self.schedule[app][0] != l:
            raise ValueError(f"application {app} is layer {self.schedule[app][0]}, not {l}")
        return app

    def _get(self, x: torch.Tensor, slot: str, n: int | None = None) -> torch.Tensor:
        o, m = self.slots[slot]
        n = m if n is None else n
        return x[..., o * self.D : (o + n) * self.D].unflatten(-1, (n, self.D))

    def _pack(self, B: int, S: int, **parts) -> torch.Tensor:
        x = torch.zeros(B, S, self.W, dtype=self.dtype, device=self.dev)
        for slot, v in parts.items():
            o, m = self.slots[slot]
            n = v.shape[-2]
            if n > m:
                raise ValueError(f"slot {slot}: {n} entries > {m}")
            x[..., o * self.D : (o + n) * self.D] = v.flatten(-2).to(self.dtype)
        return x

    def history_refs(self, a: int) -> dict:
        ls = self.loop[0]
        h, blocks, pre_h, pre_b, prev_b, prev_h = 0, [], [], [], [], []
        for i, (l, p) in enumerate(self.schedule[:a]):
            npre = self.counts[i][1]
            if l == ls and p == 0:
                pre_h, pre_b = [h], list(blocks)
            elif l == ls:
                prev_b, prev_h = blocks[npre + 1 :], [h]
                h, blocks = pre_h[0], list(pre_b)
            if l % self.block == 0:
                blocks.append(h)
            h = i + 1
        refs = {"h": [h], "blocks": blocks}
        if self.passes > 1:
            refs.update(pre_h=pre_h, pre_blocks=pre_b, prev_blocks=prev_b, prev_h=prev_h)
        return refs

    def history_pack(self, a: int, hist: dict) -> torch.Tensor:
        refs = self.history_refs(a)
        B, S = next(iter(hist.values())).shape[:2]
        return self._pack(B, S, **{
            s: torch.stack([hist[j].to(self.dev) for j in js], dim=-2)
            for s, js in refs.items() if js
        })

    def history_out(self, x: torch.Tensor) -> torch.Tensor:
        return self._get(x, "h", 1)[..., 0, :]

    # -- write-once sidecar carry (fitq.convert.runtime.sidecar) -------------------------------------------------------
    def sidecar_stream_width(self, seq_len: int) -> int:
        """Narrow ping-pong stream width: only the current hidden tensor ``h`` (``1 * D``)."""
        return self.D

    def sidecar_embed(self, ids: torch.Tensor, seq_len: int) -> torch.Tensor:
        return self.embed_norm(F.embedding(ids.to(self.dev), self.embed_w)).to(self.dtype)

    def _sidecar_step_refs(self, a: int) -> tuple[int, list[int], list[int], int | None]:
        """Exact history entry IDs ``(h_id, block_ids, prev_block_ids, prev_h_id)`` read at step ``a``."""
        refs = self.history_refs(a)
        if a == len(self.schedule):
            return refs["h"][0], list(refs["blocks"]), [], None
        l, p = self.schedule[a]
        if getattr(self, "passes", 1) > 1 and l == self.loop[0] and p > 0:
            npre = self.counts[a][1]
            return (
                refs["pre_h"][0],
                list(refs["pre_blocks"]),
                list(refs["blocks"][npre + 1 :]),
                refs["h"][0],
            )
        if self.is_loop(l) and p > 0:
            return refs["h"][0], list(refs["blocks"]), list(refs["prev_blocks"]), refs["prev_h"][0]
        return refs["h"][0], list(refs["blocks"]), [], None

    def sidecar_plan(self, seq_len: int) -> list:
        """Write-once sidecar plan for all cross-step AttnRes blocks and loop-pass snapshots."""
        from fitq.convert.runtime.sidecar import SidecarSlot

        n_apps = len(self.schedule)
        readers_by_j: dict[int, list[int]] = {}
        for a in range(n_apps + 1):
            h_id, b_ids, pb_ids, ph_id = self._sidecar_step_refs(a)
            needed = [h_id, *b_ids, *pb_ids] + ([ph_id] if ph_id is not None else [])
            for j in needed:
                if j != a:
                    readers_by_j.setdefault(j, []).append(a)
        slots = []
        for j in sorted(readers_by_j):
            prod = 0 if j == 0 else j - 1
            r_steps = tuple(sorted(set(readers_by_j[j])))
            slots.append(
                SidecarSlot(
                    name=f"hist_{j:03d}",
                    width=self.D,
                    produced_at=prod,
                    read_at=r_steps,
                    last_read_at=max(r_steps),
                    kind="hist",
                    index=j,
                )
            )
        return slots

    def bind_sidecar(
        self,
        in_tensors: dict[str, torch.Tensor] | None,
        out_box: dict[str, torch.Tensor] | None,
        seq_len: int,
        *,
        valid_mask: torch.Tensor | None = None,
    ):
        slot = getattr(self, "_sidecar", None)
        if slot is None:
            slot = self._sidecar = ThreadLocalSlot()
        return slot.bind({"in": in_tensors or {}, "out": out_box, "valid_mask": valid_mask})

    def _run_layer_sidecar(self, layer, l: int, x: torch.Tensor, a: int, sc_ctx: dict) -> torch.Tensor:
        B, S, width = x.shape
        if width != self.D:
            raise ValueError(f"{self.CODE_PATH} sidecar: expected narrow width {self.D}, got {width}")
        x = x.to(self.dev)
        sc_in, sc_out = sc_ctx["in"], sc_ctx["out"]
        h_id, b_ids, pb_ids, ph_id = self._sidecar_step_refs(a)

        def _fetch(j: int) -> torch.Tensor:
            return x if j == a else sc_in[f"hist_{j:03d}"]

        h = _fetch(h_id)
        blocks = (
            torch.stack([_fetch(j) for j in b_ids], dim=-2)
            if b_ids
            else x.new_zeros(B, S, 0, self.D)
        )
        kw = self.layer_kwargs_for(l, B, S)
        p = self.schedule[a][1]
        if self.is_loop(l) and p > 0:
            prev_blocks = (
                torch.stack([_fetch(j) for j in pb_ids], dim=-2)
                if pb_ids
                else x.new_zeros(B, S, 0, self.D)
            )
            msg = self.message_input(prev_blocks, _fetch(ph_id), l - self.loop[0])
            y = layer(h, blocks, msg, **kw)
        else:
            y = layer(h, blocks, **kw)
        y_out = y.to(self.dtype)
        if sc_out is not None:
            if a == 0:
                sc_out["hist_000"] = x
            sc_out[f"hist_{a + 1:03d}"] = y_out
        return y_out

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None,
                  app: int | None = None) -> torch.Tensor:
        a = self.app_of(l, app)
        sc_slot = getattr(self, "_sidecar", None)
        sc_ctx = sc_slot.get() if sc_slot is not None else None
        if sc_ctx is not None:
            return self._run_layer_sidecar(layer, l, x, a, sc_ctx)
        p = self.schedule[a][1]
        nb, npre, nprev = self.counts[a]
        B, S, _ = x.shape
        x = x.to(self.dev)
        ls = self.loop[0]
        restart = l == ls and p > 0
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", npre + 1 + nprev if restart else nb)
        parts = {}
        if self.passes > 1:
            parts = dict(
                pre_h=self._get(x, "pre_h"), pre_blocks=self._get(x, "pre_blocks", npre),
                prev_blocks=self._get(x, "prev_blocks", nprev), prev_h=self._get(x, "prev_h"),
            )
            if l == ls and p == 0:
                parts.update(pre_h=h.unsqueeze(-2), pre_blocks=blocks)
            elif l == ls:
                parts.update(prev_blocks=blocks[..., npre + 1 :, :], prev_h=h.unsqueeze(-2))
                h, blocks = parts["pre_h"][..., 0, :], parts["pre_blocks"]
        kw = self.layer_kwargs_for(l, B, S)
        if self.is_loop(l) and p > 0:
            msg = self.message_input(parts["prev_blocks"], parts["prev_h"][..., 0, :], l - ls)
            y = layer(h, blocks, msg, **kw)
        else:
            y = layer(h, blocks, **kw)
        if l % self.block == 0:
            blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
        return self._pack(B, S, h=y.unsqueeze(-2), blocks=blocks, **parts)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.embed_norm(F.embedding(ids.to(self.dev), self.embed_w))
        return self._pack(e.shape[0], e.shape[1], h=e.unsqueeze(-2))

    def final(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.dev)
        sc_slot = getattr(self, "_sidecar", None)
        sc_ctx = sc_slot.get() if sc_slot is not None else None
        if sc_ctx is not None:
            if x.shape[-1] != self.D:
                raise ValueError(f"{self.CODE_PATH} sidecar final: expected narrow width {self.D}, got {x.shape[-1]}")
            sc_in = sc_ctx["in"]
            _, b_ids, _, _ = self._sidecar_step_refs(len(self.schedule))
            blocks = (
                torch.stack([sc_in[f"hist_{j:03d}"] for j in b_ids], dim=-2)
                if b_ids
                else x.new_zeros(*x.shape[:-1], 0, self.D)
            )
            return self.norm(self.final_input(blocks, x)[0]).to(self.dtype)
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", self.final_blocks)
        return self.norm(self.final_input(blocks, h)[0]).to(self.dtype)

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        cap = self.tc.final_logit_softcapping
        y = F.linear(h, W[: self.unpadded]).float()
        return torch.tanh(y / cap) * cap if cap else y

    @property
    def has_mtp(self) -> bool:
        return False


@register_family("inkling2_small")
class Inkling2SmallArch(Inkling2LoopArch):
    """Inkling-2-Small (unlooped 48-layer attention-residual text model), one decoder layer at a time."""

    CODE_PATH = "inkling2_small"

    def _init_carry(self) -> None:
        self.block = self.tc.n_layers_per_attn_res_block
        self.final_blocks = (self.n_layers + self.block - 1) // self.block
        self.slots = {"h": (0, 1), "blocks": (1, self.final_blocks)}
        self.W = self.D * (1 + self.final_blocks)
        self._sidecar = ThreadLocalSlot()
        self._init_conversion_mapping()

    def _final_input_cls(self):
        return self.M.Inkling2BlockAttentionResidual

    def _message_input_cls(self):
        return None

    @property
    def schedule(self) -> list[tuple[int, int]]:
        return [(l, 0) for l in range(self.n_layers)]

    def identity(self) -> dict:
        d = DecoderArch.identity(self)
        d.update(carry_width=self.W)
        return d

    def is_loop(self, l: int) -> bool:
        return False

    def app_of(self, l: int, app: int | None) -> int:
        if app not in (None, l):
            raise ValueError(f"inkling2_small: application {app} does not match layer {l}")
        return l

    def new_layer(self, l: int) -> nn.Module:
        kind = "sliding" if self.tc.layer_types[l] == self.st.arch["sliding_type"] else "full"
        return self.layer_classes[kind](self.tc, l)

    def history_refs(self, a: int) -> dict:
        return {"h": [a], "blocks": [i for i in range(a) if i % self.block == 0]}

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None,
                  app: int | None = None) -> torch.Tensor:
        a = self.app_of(l, app)
        sc_slot = getattr(self, "_sidecar", None)
        sc_ctx = sc_slot.get() if sc_slot is not None else None
        if sc_ctx is not None:
            return self._run_layer_sidecar(layer, l, x, a, sc_ctx)
        nb = (l + self.block - 1) // self.block
        B, S, _ = x.shape
        x = x.to(self.dev)
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", nb)
        y = layer(h, blocks, **self.layer_kwargs_for(l, B, S))
        if l % self.block == 0:
            blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
        return self._pack(B, S, h=y.unsqueeze(-2), blocks=blocks)
