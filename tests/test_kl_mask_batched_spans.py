# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Assistant token spans: the chat prefixes are tokenized in bounded batches, with the spans of one call per prefix."""
from __future__ import annotations

import pytest

from fitq.text import ingest, kl_mask

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


@pytest.fixture(scope="module")
def tok():
    """A small BPE tokenizer whose merges can cross the cut points."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    text = [f"<|im_start|>assistant\nreply {i} checks the tests<|im_end|>\n<|im_start|>user\nstep {i}?<|im_end|>\n" for i in range(50)]
    t.train_from_iterator(text, trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>"], show_progress=False,
                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>")
    fast.chat_template = TEMPLATE
    return fast


def _chat(replies: int, *, end_with_user: bool):
    msgs = []
    for i in range(replies):
        msgs += [{"role": "user", "content": f"step {i}?"}, {"role": "assistant", "content": f"reply {i} checks the tests"}]
    return [*msgs, {"role": "user", "content": "thanks"}] if end_with_user else msgs


def _expected(tok, msgs, full: str, ids: list[int]) -> list[tuple[int, int]]:
    """The definition: how many tokens of the whole chat survive when it is cut before / after each reply."""
    def kept(text: str) -> int:
        n = 0
        for a, b in zip(ids, tok.encode(text, add_special_tokens=False)):
            if a != b:
                break
            n += 1
        return n

    out, pos = [], 0
    for m in msgs:
        head = f"<|im_start|>{m['role']}\n"
        end = pos + len(head) + len(m["content"]) + len("<|im_end|>\n")
        if m["role"] == "assistant":
            out.append((kept(full[:pos + len(head)]), len(ids) if end == len(full) else kept(full[:end])))
        pos = end
    assert pos == len(full)
    return out


def _render(tok, msgs):
    full = tok.apply_chat_template(msgs, tokenize=False)
    return full, tok.encode(full, add_special_tokens=False)


@pytest.mark.parametrize("group_chars", [1, 300, None])
@pytest.mark.parametrize("end_with_user", [False, True])
def test_spans_match_one_call_per_prefix(tok, end_with_user, group_chars, monkeypatch):
    if group_chars is not None:
        monkeypatch.setattr(kl_mask, "SPAN_ENCODE_GROUP_CHARS", group_chars)
    msgs = _chat(12, end_with_user=end_with_user)
    full, ids = _render(tok, msgs)
    want = _expected(tok, msgs, full, ids)
    assert len(want) == 12
    assert kl_mask.find_assistant_token_spans(msgs, tok, full, ids) == want
    # Planted fault: tokens that differ from the third reply on must move the later spans.
    bad = [*ids[:want[2][0]], *([-1] * (len(ids) - want[2][0]))]
    assert kl_mask.find_assistant_token_spans(msgs, tok, full, bad) != want


def test_prefixes_are_batched_within_the_size_limit(tok, monkeypatch):
    batches, singles = [], []
    real = ingest._encode_batch
    monkeypatch.setattr(ingest, "_encode_batch", lambda t, texts: batches.append([len(x) for x in texts]) or real(t, texts))
    monkeypatch.setattr(ingest, "_encode_tokens", lambda t, text: singles.append(text) or t.encode(text, add_special_tokens=False))
    monkeypatch.setattr(kl_mask, "SPAN_ENCODE_GROUP_CHARS", 2000)
    msgs = _chat(20, end_with_user=True)
    full, ids = _render(tok, msgs)
    assert len(full) < 2000
    kl_mask.find_assistant_token_spans(msgs, tok, full, ids)
    assert singles == []
    assert sum(map(len, batches)) == 40   # both ends of 20 replies, each cut once
    assert 1 < len(batches) < 40
    assert all(sum(b) <= 2000 for b in batches)


def test_a_prefix_above_the_limit_still_gets_its_own_batch(tok, monkeypatch):
    batches = []
    real = ingest._encode_batch
    monkeypatch.setattr(ingest, "_encode_batch", lambda t, texts: batches.append(len(texts)) or real(t, texts))
    monkeypatch.setattr(kl_mask, "SPAN_ENCODE_GROUP_CHARS", 1)
    msgs = _chat(3, end_with_user=True)
    kl_mask.find_assistant_token_spans(msgs, tok, *_render(tok, msgs))
    assert batches == [1] * 6
