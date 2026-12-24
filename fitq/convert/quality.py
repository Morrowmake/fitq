# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Weight decoding and layer application helpers for dense upstream correction."""
from __future__ import annotations

import torch

from fitq.format.hadamard import unrotate_weight
from fitq.format.records import PackedTensor, Plain8Tensor, SignVector


def record_weight(rec, signs: dict, device) -> torch.Tensor:
    """W fp32 [N, K] in the original basis of a PackedTensor or Plain8Tensor record.

    ``signs`` maps sign vector keys to their boolean negation tensors.
    """
    from fitq.format.container import code_choice, dequant_packed, dequant_u8, rht_from_signs, untile
    N, K = rec.shape
    if isinstance(rec, PackedTensor):
        from fitq.format.codes import SNAPSHOT, read_code_set
        snap = read_code_set(rec.code["code"], SNAPSHOT, V=rec.code.get("V"), centre=rec.code.get("centre"))
        cc = code_choice(rec.code["code"], snapshot=snap)
        st_dev = rec.states.to(device=device, dtype=torch.int64)
        if torch.device(device).type == "cuda":
            qb = cc.pm.qbytes(st_dev.reshape(-1, st_dev.shape[-1])).reshape(*st_dev.shape, cc.V)
        else:
            qb = cc.qbytes_cpu(st_dev)
        q = untile(qb)
        Wr = dequant_packed(q, rec.code["centre"], rec.code["unit"], rec.s_row.to(device))
    elif isinstance(rec, Plain8Tensor):
        Wr = dequant_u8(rec.u8.to(device), rec.s_row.to(device))
    else:
        raise TypeError(f"{getattr(rec, 'name', rec)}: not a packed / plain8 record")
    if rec.sign_in is not None and rec.sign_in not in signs:
        raise KeyError(f"{rec.name}: sign vector {rec.sign_in} not among the layer's records")
    U = rht_from_signs(K, rec.rot_in, signs.get(rec.sign_in), device)
    V = rht_from_signs(N, rec.rot_out, rec.out_neg, device)
    return unrotate_weight(Wr.to(device), U, V)


@torch.no_grad()
def apply_records(arch, layer, l: int, records: list, device) -> int:
    """Put the decoded weights of a layer's records into the (original) layer module; return the count replaced."""
    pfx = arch.layer_prefix(l)
    signs = {r.key: r.neg for r in records if isinstance(r, SignVector)}
    ex = arch.experts(layer)
    xm = arch.st.experts_module + "."
    from fitq.format.container import PrepackedRecord
    n = 0
    for r in records:
        if isinstance(r, PrepackedRecord):
            raise TypeError(f"{r.name}: apply_records requires unpacked records, not PrepackedRecord")
        if not isinstance(r, (PackedTensor, Plain8Tensor)):
            continue
        W = record_weight(r, signs, device)
        rest = r.name[len(pfx):]
        if rest.startswith(xm):
            e, kind = rest[len(xm):].split(".")
            attr = "gate_up_proj" if kind == "gate_up" else "down_proj"
            p = getattr(ex, attr)
            if p.device.type == "cpu" and getattr(p, "_fitq_ro_mmap", False):
                p = torch.nn.Parameter(p.detach().clone(), requires_grad=False)
                setattr(ex, attr, p)
            p.data[int(e)].copy_(W.to(p.dtype))
        else:
            w = layer.get_submodule(rest[:-len(".weight")]).weight
            w.data.copy_(W.to(w.dtype))
        n += 1
        del W
    return n
