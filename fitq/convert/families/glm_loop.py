# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 (``code_path = 'glm_loop'``): the GLM-5.3 decoder with a middle region that runs more than once.

The later passes reuse the weights of the region but attend differently. Layer l of pass 1+ reads two key/value banks
under one softmax: the first pass's bank at the tokens the first pass selected, and its own bank over a short sliding
window. What a later pass needs from the first is carried with the hidden states, so the converter's schedule, crash
resume and backward passes see an ordinary state:

  hidden | latents | selection | cycle input | latents per loop layer | selection per index group

``latents`` (compressed keys and values with the rotated key part) and ``selection`` are what the last application
produced; hidden + latents + selection is one history entry. The latents are carried, not recomputed from the layer's
input, so that the later passes' gradients reach the first pass's ``kv_a_proj`` output."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import ThreadLocalSlot, fill_module
from fitq.convert.families.glm5 import Glm5Arch
from fitq.convert.families.registry import register_family


def pack_selection(indices: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    """Selected positions [B, S, K] as a bit map of ``width`` elements per token, eight positions per element (0..255
    is exact in BF16, FP16 and FP32). Positions after the token are dropped: the causal mask hides them anyway, and
    without them a row cut to a shorter length keeps a valid selection."""
    B, S, _ = indices.shape
    if S > 8 * width:
        raise ValueError(f"{S} tokens do not fit a selection of {width} elements")
    bits = torch.zeros(B, S, 8 * width, dtype=torch.bool, device=indices.device).scatter_(-1, indices.long(), True)
    bits[..., :S] &= torch.ones(S, S, dtype=torch.bool, device=indices.device).tril()
    bits[..., S:] = False
    weight = 1 << torch.arange(8, device=indices.device)
    return (bits.unflatten(-1, (width, 8)) * weight).sum(-1).to(dtype)


def unpack_selection(
    packed: torch.Tensor, top_k: int, *, valid_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Bit map -> positions [B, S, min(top_k, S)]. A token with fewer selected positions repeats one of them."""
    S = packed.shape[1]
    bits = (packed.to(torch.int32)[..., None] >> torch.arange(8, device=packed.device)) & 1
    chosen, indices = bits.flatten(-2)[..., :S].topk(min(top_k, S), dim=-1)
    has_any = chosen[..., 0].bool()
    if valid_mask is not None:
        vm = valid_mask.to(device=has_any.device, dtype=torch.bool)
        if not bool(has_any[vm].all()):
            raise ValueError("a token without any selected position: the carried selection is missing or damaged")
        return torch.where(chosen.bool(), indices, torch.where(has_any[..., None], indices[..., :1], 0))
    if not bool(has_any.all()):
        raise ValueError("a token without any selected position: the carried selection is missing or damaged")
    return torch.where(chosen.bool(), indices, indices[..., :1])


class _Projected:
    """An attention module whose ``kv_b_proj`` output is already known."""

    def __init__(self, attn: nn.Module, output: torch.Tensor):
        self._attn = attn
        self.kv_b_proj = lambda _latents: output

    def __getattr__(self, name):
        return getattr(self._attn, name)


@register_family("glm_loop")
class GlmLoopArch(Glm5Arch):
    CODE_PATH = "glm_loop"

    def _init_carry(self) -> None:
        tc = self.tc
        start, count, cycles = tc.loop_prelude_layers, tc.loop_layers, tc.loop_cycles
        end = start + count
        if start < 1 or count < 1 or cycles < 2 or end + tc.loop_coda_layers != self.n_layers or end == self.n_layers:
            raise ValueError(f"glm_loop: {start} + {count} x {cycles} + {tc.loop_coda_layers} layers is not a "
                             f"supported loop over {self.n_layers} layers")
        modes = tc.indexer_types
        if len(modes) != self.n_layers or modes[0] != "full" or set(modes) - {"full", "shared"}:
            raise ValueError("indexer_types must start with full and specify full/shared for every layer")
        if tc.index_topk <= 0:
            raise ValueError("index_topk must be positive")
        self.loop, self.cycles, self._k = (start, end), cycles, tc.index_topk
        self._schedule = ([(l, 0) for l in range(start)]
                          + [(l, c) for c in range(cycles) for l in range(start, end)]
                          + [(l, 0) for l in range(end, self.n_layers)])
        # Index groups of the region: the offset at which each selection is first used in the first pass.
        self._group_start = [o for o in range(count) if o == 0 or modes[start + o] == "full"]
        self._group = [sum(s <= o for s in self._group_start) - 1 for o in range(count)]
        self._latent = tc.kv_lora_rank + tc.qk_rope_head_dim
        self._bank = ThreadLocalSlot()
        self._sidecar = ThreadLocalSlot()
        self.configure_sequence_length(self._k)

    def configure_sequence_length(self, length: int) -> None:
        self._select = -(-int(length) // 8)
        self.W = self._layout(self._select)["width"]

    @property
    def history_width(self) -> int:
        return self._layout(self._select)["entry"]

    def _layout(self, select: int) -> dict:
        D, K, n = self.D, self._latent, len(self._group)
        entry = D + K + select
        kv = entry + D
        sel = kv + n * K
        return dict(entry=entry, cycle=entry, kv=kv, sel=sel, width=sel + len(self._group_start) * select)

    def _select_of(self, width: int) -> int:
        """Selection width of a carried state (rows of different lengths may be in flight in an evaluation)."""
        fixed = 2 * self.D + (1 + len(self._group)) * self._latent
        select, rest = divmod(width - fixed, 1 + len(self._group_start))
        if rest or select <= 0:
            raise ValueError(f"glm_loop: carried state of width {width}")
        return select

    @property
    def schedule(self) -> list[tuple[int, int]]:
        return self._schedule

    def identity(self) -> dict:
        d = super(Glm5Arch, self).identity()
        d.update(carry="loop-latents-selection-v1", schedule=[list(a) for a in self._schedule])
        return d

    # -- loop gates ----------------------------------------------------------------------------------------------------
    def _load_ends(self) -> None:
        super()._load_ends()
        self.loop_gates = []
        for cycle in range(self.cycles):
            prefix = self.st.arch["loop_gate"].format(cycle=cycle)
            with torch.device("meta"):
                gate = nn.Linear(self.D, 1, bias=True)
            raw = {n: self.ck.get(f"{prefix}.{n}") for n in ("weight", "bias")}
            self.loop_gates.append(fill_module(self, gate, raw, f"loop gate {cycle}", plan_offload=False)[0])

    def _blend(self, cycle: int, start: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # The norm has no weight and keeps PyTorch's own epsilon, not rms_norm_eps.
        beta = torch.sigmoid(self.loop_gates[cycle](F.rms_norm(start, (self.D,))))
        return start + beta * (h - start)

    # -- carried state -------------------------------------------------------------------------------------------------
    def app_of(self, l: int, app: int | None) -> int:
        hits = [a for a, (m, _) in enumerate(self._schedule) if m == l]
        if app is None and len(hits) == 1:
            return hits[0]
        if app not in hits:
            raise ValueError(f"layer {l} runs as applications {hits}, not {app}")
        return app

    def _reads_last_selection(self, a: int) -> bool:
        l, cycle = self._schedule[a]
        return cycle == 0 and l != self.loop[1] and self.tc.indexer_types[l] == "shared"

    def _fields(self, a: int, select: int) -> list[tuple[int, int, int, int]]:
        """What application ``a`` or a later one still reads: (start, width, history entry, start in the entry)."""
        lay, D, K = self._layout(select), self.D, self._latent
        start, n = self.loop[0], len(self._group)
        out = [(0, D, a, 0)]
        if a == len(self._schedule):
            return out
        if self._reads_last_selection(a):
            out.append((D + K, select, a, D + K))
        last = start + (self.cycles - 1) * n          # first application of the last pass
        if start < a < last + n and (a - start) % n:
            out.append((lay["cycle"], D, a - (a - start) % n, 0))
        for o in range(n):
            if start + o < a <= last + o:
                out.append((lay["kv"] + o * K, K, start + o + 1, D))
        coda_shared = self.tc.indexer_types[self.loop[1]] == "shared"
        for g, o in enumerate(self._group_start):
            end = last + max(i for i, h in enumerate(self._group) if h == g)
            if g == len(self._group_start) - 1 and coda_shared:
                end = last + n
            if start + o < a <= end:
                out.append((lay["sel"] + g * select, select, start + o + 1, D + K))
        return out

    def carry_fields(self, a: int) -> list[tuple[int, int]]:
        return [(s, w) for s, w, _, _ in self._fields(a, self._select)]

    def history_refs(self, a: int) -> dict:
        return {"carry": sorted({e for _, _, e, _ in self._fields(a, self._select)})}

    def history_out(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : self._layout(self._select_of(x.shape[-1]))["entry"]]

    def history_pack(self, a: int, hist: dict) -> torch.Tensor:
        first = next(iter(hist.values()))
        select = first.shape[-1] - self.D - self._latent
        x = torch.zeros(*first.shape[:-1], self._layout(select)["width"], dtype=self.dtype, device=self.dev)
        for start, width, entry, off in self._fields(a, select):
            x[..., start : start + width] = hist[entry][..., off : off + width].to(self.dev)
        return x

    # -- write-once sidecar carry (fitq.convert.runtime.sidecar) -------------------------------------------------------
    def sidecar_select_width(self, seq_len: int) -> int:
        """Selection bit-map width needed for a stream of sequence length ``seq_len``."""
        return max(1, -(-int(seq_len) // 8))

    def sidecar_stream_width(self, seq_len: int) -> int:
        """Narrow ping-pong stream width: ``hidden (D) | last_selection (select_s)``."""
        return self.D + self.sidecar_select_width(seq_len)

    def sidecar_embed(self, ids: torch.Tensor, seq_len: int) -> torch.Tensor:
        h = F.embedding(ids.to(self.dev), self.embed_w)
        return F.pad(h, (0, self.sidecar_stream_width(seq_len) - self.D))

    def sidecar_plan(self, seq_len: int) -> list:
        """Write-once sidecar slot plan for ``cycle_input``, ``loop_kv[offset]``, and ``loop_sel[group]``."""
        from fitq.convert.runtime.sidecar import SidecarSlot

        start, end = self.loop
        count = len(self._group)
        last = start + (self.cycles - 1) * count
        D, K = self.D, self._latent
        select_s = self.sidecar_select_width(seq_len)
        lay_wide = self._layout(self._select)
        slots: list[SidecarSlot] = []
        if count >= 2:
            for c in range(self.cycles):
                prod = start + c * count
                cons = prod + count - 1
                slots.append(
                    SidecarSlot(
                        name=f"cycle_{c}",
                        width=D,
                        produced_at=prod,
                        read_at=(cons,),
                        last_read_at=cons,
                        kind="cycle",
                        index=c,
                        wide_offset=lay_wide["cycle"],
                        wide_width=D,
                    )
                )
        for o in range(count):
            readers = tuple(start + c * count + o for c in range(1, self.cycles))
            slots.append(
                SidecarSlot(
                    name=f"kv_{o:03d}",
                    width=K,
                    produced_at=start + o,
                    read_at=readers,
                    last_read_at=last + o,
                    kind="kv",
                    index=o,
                    wide_offset=lay_wide["kv"] + o * K,
                    wide_width=K,
                )
            )
        coda_shared = self.tc.indexer_types[end] == "shared"
        for g, o in enumerate(self._group_start):
            readers_l = [
                start + c * count + i
                for c in range(1, self.cycles)
                for i in range(count)
                if self._group[i] == g
            ]
            if g == len(self._group_start) - 1 and coda_shared:
                readers_l.append(last + count)
            readers_t = tuple(readers_l)
            slots.append(
                SidecarSlot(
                    name=f"sel_{g:03d}",
                    width=select_s,
                    produced_at=start + o,
                    read_at=readers_t,
                    last_read_at=max(readers_t),
                    kind="sel",
                    index=g,
                    wide_offset=lay_wide["sel"] + g * self._select,
                    wide_width=self._select,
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
        """Bind per-batch sidecar inputs/outputs for ``run_layer`` on the current thread."""
        return self._sidecar.bind({
            "in": in_tensors or {},
            "out": out_box,
            "select": self.sidecar_select_width(seq_len),
            "valid_mask": valid_mask,
        })

    def _run_layer_sidecar(
        self,
        layer: nn.Module,
        l: int,
        x: torch.Tensor,
        a: int,
        sc_ctx: dict,
    ) -> torch.Tensor:
        cycle = self._schedule[a][1]
        B, S, width = x.shape
        x = x.to(self.dev)
        D, K = self.D, self._latent
        select = int(sc_ctx["select"])
        if width != D + select:
            raise ValueError(f"glm_loop sidecar: expected narrow width {D + select}, got {width}")
        offset = l - self.loop[0] if self.loop[0] <= l < self.loop[1] else None
        h = x[..., :D]
        sc_in = sc_ctx["in"]
        sc_out = sc_ctx["out"]
        group = self._group[offset] if cycle else (len(self._group_start) - 1 if l == self.loop[1] else None)
        shared = cycle > 0 or self.tc.indexer_types[l] == "shared"
        if shared:
            if group is not None:
                selection = sc_in[f"sel_{group:03d}"].detach()
            else:
                selection = x[..., D : D + select].detach()
        else:
            selection = None
        kwargs = dict(
            self.layer_kwargs_for(l, B, S),
            prev_topk_indices=(
                unpack_selection(selection, self._k, valid_mask=sc_ctx.get("valid_mask"))
                if shared
                else None
            ),
        )
        bank = None
        if cycle:
            kv_in = sc_in[f"kv_{offset:03d}"]
            latents_in, rotated_in = kv_in.unsqueeze(1).split(
                (K - self.tc.qk_rope_head_dim, self.tc.qk_rope_head_dim), dim=-1
            )
            bank = {"latents": latents_in}
            kwargs.update(loop_prefix_key_values=(latents_in, rotated_in), loop_window_mask=self._kw[B, S]["window"])
        with self._bank.bind(bank):
            y, top, (k_pass, k_rot) = layer(h, **kwargs)
        if not shared:
            selection = pack_selection(top, select, y.dtype)
        if offset is not None:
            if sc_out is not None:
                if offset == 0 and len(self._group) >= 2:
                    sc_out[f"cycle_{cycle}"] = h
                if cycle == 0:
                    sc_out[f"kv_{offset:03d}"] = torch.cat((k_pass, k_rot), dim=-1).squeeze(1)
                    if offset in self._group_start:
                        sc_out[f"sel_{self._group[offset]:03d}"] = selection
            if offset == len(self._group) - 1:
                start_h = h if offset == 0 else sc_in[f"cycle_{cycle}"]
                y = self._blend(cycle, start_h, y)
        keep_sel = a + 1 < len(self._schedule) and self._reads_last_selection(a + 1)
        tail = selection if keep_sel else y.new_zeros(B, S, select)
        return torch.cat((y, tail), dim=-1)

    # -- layers --------------------------------------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        h = F.embedding(ids.to(self.dev), self.embed_w)
        select = max(self._select, -(-ids.shape[-1] // 8))
        return F.pad(h, (0, self._layout(select)["width"] - self.D))

    def final(self, x: torch.Tensor) -> torch.Tensor:
        return super(Glm5Arch, self).final(x[..., : self.D])

    def patch_layer(self, layer: nn.Module, l: int) -> None:
        if not self.loop[0] <= l < self.loop[1]:
            return
        attn, reference = layer.self_attn, type(layer.self_attn).expand_kv

        def expand_kv(k_pass, k_rot, **kwargs):
            """A later pass expands its own latents and then the first pass's. Both go through ``kv_b_proj`` in one
            call, as two rows per token ([B, S, 2, rank]), because statistics hooks take one call per linear. The
            first pass's latents therefore enter the statistics of ``kv_b_proj`` a second time. That is intended:
            the projection's error on them reaches the output through both passes."""
            bank = self._bank.get()
            if bank is None:
                return reference(attn, k_pass, k_rot, **kwargs)
            if "projected" not in bank:
                both = attn.kv_b_proj(torch.cat((bank["latents"], k_pass), dim=1).transpose(1, 2)).transpose(1, 2)
                bank["projected"], own = both.split(1, dim=1)
                return reference(_Projected(attn, own), k_pass, k_rot, **kwargs)
            return reference(_Projected(attn, bank["projected"]), k_pass, k_rot, **kwargs)

        attn.expand_kv = expand_kv

    def layer_kwargs(self, B: int, S: int) -> dict:
        if (B, S) not in self._kw:
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            x = torch.empty(1, S, self.D, dtype=self.dtype, device=self.dev)
            low = torch.finfo(self.dtype).min
            masks = []
            for fn in (self.M.create_causal_mask, self.M.create_sliding_window_causal_mask):
                keep = fn(config=self.tc, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos,
                          allow_is_causal_skip=False)
                if keep.dtype == torch.bool:
                    keep = torch.zeros_like(keep, dtype=self.dtype).masked_fill_(~keep, low)
                masks.append(keep.expand(B, -1, -1, -1))
            kwargs = dict(attention_mask=masks[0], position_ids=pos, position_embeddings=self.rotary(x, pos))
            self._kw = {(B, S): {"indexed_attention": kwargs, "window": masks[1]}}
        return self._kw[B, S]

    def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                  ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
        a = self.app_of(l, app)
        sc_ctx = self._sidecar.get()
        if sc_ctx is not None:
            return self._run_layer_sidecar(layer, l, x, a, sc_ctx)
        cycle = self._schedule[a][1]
        B, S, width = x.shape
        x = x.to(self.dev)
        select = self._select_of(width)
        lay, D, K = self._layout(select), self.D, self._latent
        offset = l - self.loop[0] if self.loop[0] <= l < self.loop[1] else None
        h = x[..., :D]
        group = self._group[offset] if cycle else (len(self._group_start) - 1 if l == self.loop[1] else None)
        if group is not None:
            at = lay["sel"] + group * select
            selection = x[..., at : at + select]
        else:
            selection = x[..., D + K : D + K + select]
        shared = cycle > 0 or self.tc.indexer_types[l] == "shared"
        selection = selection.detach()
        kwargs = dict(self.layer_kwargs_for(l, B, S), prev_topk_indices=unpack_selection(selection, self._k) if shared else None)
        bank = None
        if cycle:
            at = lay["kv"] + offset * K
            latents, rotated = x[..., at : at + K].unsqueeze(1).split((K - self.tc.qk_rope_head_dim,
                                                                      self.tc.qk_rope_head_dim), dim=-1)
            bank = {"latents": latents}
            kwargs.update(loop_prefix_key_values=(latents, rotated), loop_window_mask=self._kw[B, S]["window"])
        with self._bank.bind(bank):
            y, top, (k_pass, k_rot) = layer(h, **kwargs)
        if not shared:
            selection = pack_selection(top, select, y.dtype)
        latents = torch.cat((k_pass, k_rot), dim=-1).squeeze(1)

        start = x[..., lay["cycle"] : lay["cycle"] + D]
        if offset == 0:
            start = h
        if offset is not None and offset == len(self._group) - 1:
            y = self._blend(cycle, start, y)
        new = {}
        if offset is not None:
            new[lay["cycle"]] = start
            if cycle == 0:
                new[lay["kv"] + offset * K] = latents
                if offset in self._group_start:
                    new[lay["sel"] + self._group[offset] * select] = selection
        parts, at = [y, latents, selection], lay["entry"]
        for s, w in sorted((s, w) for s, w, _, _ in self._fields(a + 1, select) if s >= lay["entry"]):
            parts += [x.new_zeros(B, S, s - at), new[s] if s in new else x[..., s : s + w]]
            at = s + w
        return torch.cat([*parts, x.new_zeros(B, S, width - at)], dim=-1)
