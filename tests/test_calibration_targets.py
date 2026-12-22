# SPDX-License-Identifier: Apache-2.0
"""Every claimed prediction target must have a predecessor in the same window."""
import random
import json
from types import SimpleNamespace

import torch

from fitq.text import ingest
from tests.test_ingest_varlen import _ThinkChatMLTok


def _pack(monkeypatch, flags, width=256):
    # Token indices let us prove that windows are contiguous and never overlap.
    tokens = list(range(20, 20+len(flags)))
    monkeypatch.setattr(ingest, "_encode_batch", lambda *args: [tokens])
    monkeypatch.setattr(ingest, "_doc_kl_mask", lambda *args, **kw: flags)
    rows, masks, _, metadata, lengths = ingest._pack_single_bucket(
        ["one document"], _ThinkChatMLTok(), width, random.Random(22),
        chat_docs=[SimpleNamespace(messages=[])], doc_ids=["session"])
    end = 0
    for row, mask, meta, n in zip(rows, masks, metadata, lengths, strict=True):
        start = row[0]-20
        assert start >= end and row[:n] == tokens[start:start+n] and meta[-1]=="session"
        assert mask[:n] == flags[start:start+n] and not any(mask[n:])
        end = start+n
    return rows, masks


def test_short_answer_after_long_context_keeps_prompt_and_answer(monkeypatch):
    rows, masks = _pack(monkeypatch, [False]*930+[True]*29)
    assert len(rows)==1 and sum(masks[0][1:])==29
    assert not masks[0][0] and rows[0][-1]==20+958


def test_continuations_require_a_target_after_the_first_token(monkeypatch):
    flags = [False]*32+[True]*224+[False]*256+[True]+[False]*255+[True]*256
    rows, masks = _pack(monkeypatch, flags)
    assert [r[0] for r in rows]==[20,788]
    assert [sum(m[1:]) for m in masks]==[224,255]


def test_prompt_only_content_stays_masked(monkeypatch):
    rows, masks = _pack(monkeypatch, [False]*91)
    assert len(rows)==1 and not any(masks[0])


def test_ingest_counts_predictions_instead_of_first_tokens(tmp_path):
    text = tmp_path/"raw.txt"
    text.write_text("short plain text with no padding targets",encoding="utf-8")
    dest = tmp_path/"pack"
    out = ingest.ingest_calibration_text([str(text)],tmp_path,dest,rows=1,seq_len=64,
                                         tokenizer=_ThinkChatMLTok(),raw_burn_in=0)
    masks = torch.load(dest/"kl_mask.pt",weights_only=True)
    assert masks[0,0] and masks[0,1:].any() and not masks[0,-1]
    assert out["manifest"]["kl_scored_tokens"]==int(masks[:,1:].sum())
    assert out["manifest"]["kl_mask_tokens"]==int(masks.sum())
    assert out["manifest"]["zero_target_rows"]==0


def test_endings_fill_only_missing_coverage_and_never_change_the_prefix(tmp_path):
    src=tmp_path/"text.jsonl"
    src.write_text("".join(json.dumps({"text":c*462,"category":"sample","sub_domain":str(i%2)})+"\n"
                           for i,c in enumerate("abc")))
    def run(name,count,enabled):
        out=tmp_path/name
        result=ingest.ingest_calibration_text(
            [str(src)],tmp_path,out,rows=1,extra_coverage_rows=count,seq_len=256,tokenizer=_ThinkChatMLTok(),
            default_coverage_path=src,coverage_endings=enabled)
        return result["manifest"],[torch.load(out/filename,weights_only=True)
                                  for filename in ("tokens.pt","kl_mask.pt","valid_mask.pt")]

    normal,plain=run("normal",1,False)
    same,again=run("normal",1,True)
    assert normal["ingest_signature"]!=same["ingest_signature"]
    assert all(torch.equal(x,y) for x,y in zip(plain,again,strict=True))
    old,before=run("old",4,False)
    new,after=run("new",4,True)
    assert old["rows"]==3 and new["coverage_ending_rows"]==3
    assert new["active_tokens"]-new["base_active_tokens"]>=4*256
    assert old["distinct_sessions"]==new["distinct_sessions"]==3
    assert new["row_doc_ids"][:3]==old["row_doc_ids"]
    assert all(torch.equal(x,y[:3]) for x,y in zip(before,after,strict=True))
    assert not after[1][3:,:64].any() and after[1][3:,64:206].all()
    assert after[2][3:,:206].all() and not after[2][3:,206:].any()
    assert len({tuple(x) for x in after[0].tolist()})==6
