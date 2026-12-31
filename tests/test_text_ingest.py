# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for public dataset and JSONL text ingestion schemas."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fitq.text import ingest


class _ChatTemplateTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        assert add_generation_prompt is False
        return "|".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs)


class _PlainTok:
    """Tokenizer without apply_chat_template (exercises fallback rendering)."""


def test_render_record_text_all_public_schemas_with_chat_template():
    tok = _ChatTemplateTok()

    # Plain text / content / raw completion / standalone code
    assert ingest._render_record_text({"text": "hello world"}, tok) == "hello world"
    assert ingest._render_record_text({"content": "body text"}, tok) == "body text"
    assert ingest._render_record_text({"prompt": "def f():\n", "completion": "    return 1"}, tok) == "def f():\n    return 1"
    assert ingest._render_record_text({"code": "print(42)"}, tok) == "print(42)"

    # Chat messages
    assert (
        ingest._render_record_text(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
            tok,
        )
        == "<user>hi</user>|<assistant>hello</assistant>"
    )

    # ShareGPT conversations (from/value role normalization)
    assert (
        ingest._render_record_text(
            {
                "conversations": [
                    {"from": "system", "value": "Be brief."},
                    {"from": "human", "value": "2+2?"},
                    {"from": "gpt", "value": "4"},
                    {"from": "observation", "value": "ok"},
                ]
            },
            tok,
        )
        == "<system>Be brief.</system>|<user>2+2?</user>|<assistant>4</assistant>|<tool>ok</tool>"
    )

    # Alpaca instruction (+ optional input) + output
    assert (
        ingest._render_record_text(
            {"instruction": "Summarize", "input": "A long doc.", "output": "Short."},
            tok,
        )
        == "<user>Summarize\n\nA long doc.</user>|<assistant>Short.</assistant>"
    )
    assert (
        ingest._render_record_text({"instruction": "Say hi", "input": "", "output": "Hi!"}, tok)
        == "<user>Say hi</user>|<assistant>Hi!</assistant>"
    )

    # GSM8K / QA / MATH / MBPP pairs
    assert (
        ingest._render_record_text({"question": "1+1?", "answer": "2"}, tok)
        == "<user>1+1?</user>|<assistant>2</assistant>"
    )
    assert (
        ingest._render_record_text({"problem": "Solve x=1", "solution": "x=1"}, tok)
        == "<user>Solve x=1</user>|<assistant>x=1</assistant>"
    )
    assert (
        ingest._render_record_text({"prompt": "Write add(a,b)", "code": "def add(a,b): return a+b"}, tok)
        == "<user>Write add(a,b)</user>|<assistant>def add(a,b): return a+b</assistant>"
    )
    assert (
        ingest._render_record_text({"prompt": "Hello?", "response": "World!"}, tok)
        == "<user>Hello?</user>|<assistant>World!</assistant>"
    )


def test_render_record_text_fallback_and_empty_rejection():
    tok = _PlainTok()

    # Fallback rendering without chat template
    assert (
        ingest._render_record_text({"question": "What is 3*3?", "answer": "9"}, tok)
        == "user: What is 3*3?\nassistant: 9"
    )
    assert (
        ingest._render_record_text(
            {"conversations": [{"from": "human", "value": "ping"}, {"from": "model", "value": "pong"}]},
            tok,
        )
        == "user: ping\nassistant: pong"
    )

    # Blank text field falls through to chat messages
    assert (
        ingest._render_record_text(
            {"text": "   ", "question": "q", "answer": "a"},
            tok,
        )
        == "user: q\nassistant: a"
    )

    # Incomplete or unknown schemas return empty string cleanly
    assert ingest._render_record_text({}, tok) == ""
    assert ingest._render_record_text({"question": "only question", "answer": "   "}, tok) == ""
    assert ingest._render_record_text({"instruction": "only instr"}, tok) == ""
    assert ingest._render_record_text({"foo": "bar"}, tok) == ""


def test_read_jsonl_and_hf_domain_specs(tmp_path: Path):
    p = tmp_path / "mixed.jsonl"
    rows = [
        {"question": "2+2?", "answer": "4", "category": "math"},
        {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]},
        {"foo": "ignored"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    docs = ingest._read_jsonl_file(p, "general", _ChatTemplateTok())
    assert docs == [
        ("math", "<user>2+2?</user>|<assistant>4</assistant>"),
        ("general", "<user>hi</user>|<assistant>yo</assistant>"),
    ]

    specs = ingest.parse_text_specs([
        "prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:test",
        "chat=hf:HuggingFaceH4/ultrachat_200k::test_sft",
    ])
    assert specs == [
        ("prose", "hf:Salesforce/wikitext:wikitext-2-raw-v1:test"),
        ("chat", "hf:HuggingFaceH4/ultrachat_200k::test_sft"),
    ]
    assert all(ingest.is_hf_dataset_spec(src) for _, src in specs)
    assert not ingest.is_hf_dataset_spec("data/heldout.jsonl")


class _AsciiTok:
    eos_token_id = 2
    vocab_size = 256

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 200) for c in s]


def test_ingest_single_doc_no_stitch_and_pack_mode_refused(tmp_path: Path):
    import torch

    tok = _AsciiTok()
    # Mix of 4 long single-char docs (each 40 tokens >= seq_len=32) and 4 short docs (each 10 tokens < 32)
    mixed_p = tmp_path / "mixed_len.jsonl"
    records = [
        {"text": "A" * 40},
        {"text": "B" * 40},
        {"text": "C" * 40},
        {"text": "D" * 40},
        {"text": "w" * 10},
        {"text": "x" * 10},
        {"text": "y" * 10},
        {"text": "z" * 10},
    ]
    mixed_p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # 1. Default single-doc mode emits pure single-document rows with zero cross-doc EOS stitching
    out_unb = tmp_path / "out_unbroken"
    res = ingest.ingest_calibration_text(
        [str(mixed_p)],
        tmp_path,
        out_unb,
        rows=4,
        seq_len=32,
        pack_mode="single-doc",
        target_tokens=0,
        tokenizer=tok,
    )
    ids = torch.load(Path(res["dir"]) / "tokens.pt", weights_only=True)
    vm = torch.load(Path(res["dir"]) / "valid_mask.pt", weights_only=True)
    assert ids.shape == (4, 32)
    assert vm.shape == (4, 32)
    assert res["manifest"]["pack_mode"] == "single-doc"
    assert res["manifest"]["stitched_rows"] == 0
    row_lens = res["manifest"]["row_lengths"]
    for r in range(4):
        rl = int(row_lens[r])
        assert bool(vm[r, :rl].all()) and not bool(vm[r, rl:].any())
        active = ids[r, :rl].tolist()
        uniq = set(active)
        assert tok.eos_token_id not in uniq, f"row {r} stitched across EOS boundary: {uniq}"
        assert len(uniq) == 1, f"row {r} mixed tokens from multiple documents: {uniq}"

    # 2. Legacy pack_mode="pack" is refused loudly
    with pytest.raises(ingest.IngestError, match="unsupported pack_mode"):
        ingest.ingest_calibration_text(
            [str(mixed_p)],
            tmp_path,
            tmp_path / "out_pack_fail",
            rows=2,
            seq_len=32,
            pack_mode="pack",
            tokenizer=tok,
        )


class _ThinkingAwareTok:
    """Stub tokenizer simulating a thinking-capable chat_template with an enable_thinking switch."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        msgs,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        self.calls.append(
            {
                "roles": [m["role"] for m in msgs],
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
            }
        )
        parts = []
        if enable_thinking and (not msgs or msgs[0]["role"] != "system"):
            parts.append("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        for m in msgs:
            role = m["role"]
            content = m["content"]
            if role == "assistant":
                rc = m.get("reasoning_content", "")
                if rc:
                    parts.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)


def test_chat_template_enable_thinking_matches_reasoning_presence():
    tok = _ThinkingAwareTok()

    # 1. Non-reasoning messages MUST pass enable_thinking=False (no high-effort reasoning system prompt injected!)
    plain_chat = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
    }
    rendered_plain = ingest._render_record_text(plain_chat, tok)
    assert tok.calls[-1]["enable_thinking"] is False
    assert "Reasoning effort" not in rendered_plain
    assert rendered_plain.count("<|im_start|>system") == 0

    # 2. Record with reasoning_content MUST preserve reasoning_content and keep enable_thinking=True
    rc_chat = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "reasoning_content": "Two plus two equals four.", "content": "4"},
        ]
    }
    rendered_rc = ingest._render_record_text(rc_chat, tok)
    assert tok.calls[-1]["enable_thinking"] is True
    assert "Reasoning effort" in rendered_rc
    assert "Two plus two equals four." in rendered_rc

    # 3. Record with inline <think> tag MUST keep enable_thinking=True
    tag_chat = {
        "messages": [
            {"role": "user", "content": "What is 3+3?"},
            {"role": "assistant", "content": "<think>3+3=6</think>6"},
        ]
    }
    rendered_tag = ingest._render_record_text(tag_chat, tok)
    assert tok.calls[-1]["enable_thinking"] is True
    assert "<think>3+3=6</think>6" in rendered_tag

    # 4. Duplicate leading system messages are merged cleanly into a single system turn
    dup_sys = {
        "messages": [
            {"role": "system", "content": "Rule A."},
            {"role": "system", "content": "Rule B."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    }
    rendered_sys = ingest._render_record_text(dup_sys, tok)
    assert tok.calls[-1]["enable_thinking"] is False
    assert tok.calls[-1]["roles"] == ["system", "user", "assistant"]
    assert rendered_sys.count("<|im_start|>system") == 1
    assert "Rule A.\n\nRule B." in rendered_sys


def test_user_defined_txt_jsonl_tool_calls_diversity_and_sensitivity_priority(tmp_path: Path, capsys):
    """User-supplied .txt, tool-call JSONL, mixed-length docs, and quantize --no-stitch all avoid stitching & drop bugs."""
    import torch
    from fitq import quantize
    from fitq.text.schema import stratified_row_indices

    tok = _AsciiTok()

    # 1. User .txt with many paragraph breaks (\n\n): MUST stay continuous & unbroken (no paragraph shattering/shuffling!)
    txt_p = tmp_path / "book.txt"
    paras = [f"{chr(65 + i) * 18}" for i in range(12)]  # 12 paragraphs separated by \n\n (total > 230 chars)
    txt_p.write_text("\n\n".join(paras), encoding="utf-8")
    res_txt = ingest.ingest_calibration_text(
        [str(txt_p)],
        tmp_path,
        tmp_path / "out_txt",
        rows=4,
        seq_len=32,
        tokenizer=tok,
        no_stitch=True,
    )
    man_txt = res_txt["manifest"]
    assert man_txt["rows"] == 4
    assert man_txt["unbroken_rows"] == 4
    assert man_txt["stitched_rows"] == 0
    assert man_txt["base_unbroken_rows"] == 4
    assert man_txt["base_stitched_rows"] == 0
    assert man_txt["row_is_unbroken"] == [True, True, True, True]
    ids_txt = torch.load(Path(res_txt["dir"]) / "tokens.pt", weights_only=True)
    assert tok.eos_token_id not in set(ids_txt.flatten().tolist())

    # 2. Document-diverse unbroken packing: 1 giant doc + 3 normal docs with rows=4 -> ALL 4 distinct docs represented!
    div_p = tmp_path / "diverse.jsonl"
    div_records = [
        {"text": "G" * 200},  # 6 windows of 32
        {"text": "X" * 40},
        {"text": "Y" * 40},
        {"text": "Z" * 40},
    ]
    div_p.write_text("\n".join(json.dumps(r) for r in div_records) + "\n", encoding="utf-8")
    res_div = ingest.ingest_calibration_text(
        [str(div_p)],
        tmp_path,
        tmp_path / "out_div",
        rows=4,
        seq_len=32,
        tokenizer=tok,
        no_stitch=True,
    )
    ids_div = torch.load(Path(res_div["dir"]) / "tokens.pt", weights_only=True)
    row_tok_sets = [set(ids_div[r].tolist()) for r in range(4)]
    assert all(len(s) == 1 for s in row_tok_sets)
    represented = {next(iter(s)) for s in row_tok_sets}
    assert represented == {10 + (ord(c) % 200) for c in "GXYZ"}

    # 3. User JSONL with tool_calls (empty assistant content), thinking alias, and both text + messages fields
    tc_rec = {
        "text": "preview text that must not shadow structured messages",
        "messages": [
            {"role": "user", "content": "Check Sydney weather"},
            {
                "role": "assistant",
                "content": "",
                "thinking": "Need to call get_weather.",
                "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Sydney"}'}}],
            },
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1", "content": "22C sunny"},
            {"role": "assistant", "content": "It is 22C and sunny in Sydney."},
        ],
    }
    msgs_out, plain_out = ingest._extract_record_chat_or_text(tc_rec)
    assert plain_out == ""
    assert msgs_out is not None and len(msgs_out) == 4
    assert msgs_out[1]["role"] == "assistant"
    assert msgs_out[1]["reasoning_content"] == "Need to call get_weather."
    assert msgs_out[1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert msgs_out[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Sydney"}
    assert msgs_out[2]["name"] == "get_weather"
    assert msgs_out[2]["tool_call_id"] == "call_1"
    assert ingest._has_reasoning_trace(msgs_out) is True
    assert ingest._has_reasoning_trace([{"role": "assistant", "content": "<|begin_of_thought|>step 1<|end_of_thought|>42"}]) is True
    # Fallback plain tokenizer still preserves tool_calls JSON instead of blank assistant turn
    rendered_fb = ingest._render_record_text(tc_rec, _PlainTok())
    assert "get_weather" in rendered_fb
    assert "Need to call get_weather." in rendered_fb

    # 4. stratified_row_indices prioritizes unbroken rows ahead of stitched rows within each domain
    chosen = stratified_row_indices(
        ["chat", "chat", "code", "code"],
        max_rows=2,
        is_unbroken=[False, True, False, True],
    )
    assert chosen == [1, 3]


class _ToolsAwareTok:
    """Stub tokenizer supporting both enable_thinking= and tools= in apply_chat_template."""

    eos_token_id = 2

    def __init__(self, *, accept_enable_thinking: bool = True, fail_on_tools: type[Exception] | None = None) -> None:
        self.accept_enable_thinking = accept_enable_thinking
        self.fail_on_tools = fail_on_tools
        self.calls: list[dict] = []

    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = False, **kwargs) -> str:
        if "enable_thinking" in kwargs and not self.accept_enable_thinking:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        if "tools" in kwargs and self.fail_on_tools is not None:
            raise self.fail_on_tools("template does not support tools")
        self.calls.append({"kwargs": dict(kwargs), "msgs": msgs})
        parts: list[str] = []
        tools = kwargs.get("tools")
        if tools:
            names = ",".join(t.get("function", {}).get("name", t.get("name", "?")) for t in tools)
            parts.append(f"<tools>{names}</tools>")
        for m in msgs:
            role = m["role"]
            body = m.get("content", "")
            if m.get("tool_calls"):
                body = f"{body}<tool_call>{json.dumps(m['tool_calls'], sort_keys=True)}</tool_call>"
            if role == "tool" and m.get("name"):
                parts.append(f"<tool name={m['name']}>{body}</tool>")
            else:
                parts.append(f"<{role}>{body}</{role}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "|".join(parts)

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in s]


def test_chat_template_native_tools_rendering_fallback_and_byte_identity(tmp_path: Path):
    """Native tools= rendering passes tool schemas to supporting templates, falls back cleanly when
    rejected (TypeError or TemplateError), preserves structured tool_calls/tool messages, and leaves
    records without tools byte-identical."""
    from fitq.eval import _load_eval_tokens

    tool_schema = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    tool_rec = {
        "category": "tools",
        "tools": tool_schema,
        "messages": [
            {"role": "user", "content": "Weather in Tokyo?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}],
            },
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1", "content": "18C clear"},
            {"role": "assistant", "content": "It is 18C and clear in Tokyo."},
        ],
    }

    # (a) Tokenizer supporting tools= receives and renders the tool schema (+ tool_calls + role=tool)
    tok_full = _ToolsAwareTok(accept_enable_thinking=True)
    rendered_full = ingest._render_record_text(tool_rec, tok_full)
    assert tok_full.calls[-1]["kwargs"]["tools"] == tool_schema
    assert "<tools>get_weather</tools>" in rendered_full
    assert '<tool_call>[{"function": {"arguments": {"city": "Tokyo"}, "name": "get_weather"}, "type": "function"}]</tool_call>' in rendered_full
    assert "<tool name=get_weather>18C clear</tool>" in rendered_full

    # Also works when tokenizer accepts tools= but NOT enable_thinking=, and when tools is a JSON string
    tok_tools_only = _ToolsAwareTok(accept_enable_thinking=False)
    rec_str_tools = {**tool_rec, "tools": json.dumps(tool_schema)}
    rendered_to = ingest._render_record_text(rec_str_tools, tok_tools_only)
    assert tok_tools_only.calls[-1]["kwargs"] == {"tools": tool_schema}
    assert "<tools>get_weather</tools>" in rendered_to

    # Also verify fitq eval preserves tools= and aligns assistant-only spans accurately
    eval_jsonl = tmp_path / "tools_eval.jsonl"
    eval_jsonl.write_text(json.dumps(tool_rec) + "\n", encoding="utf-8")
    ids_e, _, smask_e, info_e = _load_eval_tokens(
        [str(eval_jsonl)], tmp_path, max_rows=4, seq_len=512, score_tokens="assistant", tokenizer=tok_full
    )
    assert info_e["rows"] == 1
    full_eval_txt = "".join(chr(x) for x in ids_e[0].tolist())
    assert "<tools>get_weather</tools>" in full_eval_txt
    scored_txt = "".join(chr(int(ids_e[0, p + 1])) for p in range(ids_e.shape[1] - 1) if bool(smask_e[0, p]))
    assert "Tokyo" in scored_txt
    assert "<tools>get_weather</tools>" not in scored_txt

    # (b) Tokenizer rejecting tools= (TypeError or Jinja TemplateError/RuntimeError) falls back cleanly
    fb_before = ingest._CHAT_TEMPLATE_TOOLS_FALLBACKS
    tok_no_tools_kw = _ChatTemplateTok()
    rendered_te = ingest._render_record_text(tool_rec, tok_no_tools_kw)
    assert rendered_te.startswith("<user>Weather in Tokyo?</user>|")
    assert ingest._CHAT_TEMPLATE_TOOLS_FALLBACKS == fb_before + 1

    class _FakeTemplateError(Exception):
        pass

    tok_jinja_err = _ToolsAwareTok(accept_enable_thinking=True, fail_on_tools=_FakeTemplateError)
    rendered_je = ingest._render_record_text(tool_rec, tok_jinja_err)
    assert "<tools>" not in rendered_je
    assert "<user>Weather in Tokyo?</user>" in rendered_je
    assert "<tool name=get_weather>18C clear</tool>" in rendered_je
    assert ingest._CHAT_TEMPLATE_TOOLS_FALLBACKS == fb_before + 2

    # (c) Records without "tools" (or with empty "tools": []) remain byte-identical and never pass tools=
    plain_rec = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
    }
    tok_cmp = _ToolsAwareTok(accept_enable_thinking=True)
    out_no_tools = ingest._render_record_text(plain_rec, tok_cmp)
    assert "tools" not in tok_cmp.calls[-1]["kwargs"]
    out_empty_tools = ingest._render_record_text({**plain_rec, "tools": []}, tok_cmp)
    assert "tools" not in tok_cmp.calls[-1]["kwargs"]
    assert out_no_tools == out_empty_tools == "<user>What is 2+2?</user>|<assistant>4</assistant>"
    assert ingest._render_record_text(plain_rec, _PlainTok()) == "user: What is 2+2?\nassistant: 4"


def test_sub_lang_stratified_packing_and_unstratified_identity(tmp_path: Path):
    """sub_lang round-robin stratification balances languages evenly at any small draw count,
    while unstratified or single-group inputs remain byte-identical to uniform rng.shuffle."""
    import random
    from collections import Counter
    import torch

    tok = _AsciiTok()
    langs = ["python", "cpp", "rust", "typescript", "go", "sql_shell", "java"]
    # Assign each language a distinct ASCII character so we can decode each packed row's exact sub_lang
    lang_char = {lang: chr(ord("A") + i) for i, lang in enumerate(langs)}
    tok_to_lang = {10 + (ord(ch) % 200): lang for lang, ch in lang_char.items()}

    # Build 28 unbroken docs (4 per language, clustered contiguously by language in input order)
    jsonl_p = tmp_path / "code_7langs.jsonl"
    recs = []
    for lang in langs:
        for j in range(4):
            recs.append({"category": "code", "sub_lang": lang, "text": lang_char[lang] * (40 + j)})
    jsonl_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    # 1. Exact round-robin balance at rows=7 (1 per language) and rows=14 (2 per language)
    for draw_rows, want_each in ((7, 1), (14, 2)):
        res = ingest.ingest_calibration_text(
            [str(jsonl_p)],
            tmp_path,
            tmp_path / f"out_{draw_rows}",
            rows=draw_rows,
            seq_len=32,
            tokenizer=tok,
            seed=42,
            no_stitch=True,
        )
        ids = torch.load(Path(res["dir"]) / "tokens.pt", weights_only=True)
        assert ids.shape == (draw_rows, 32)
        seen = Counter(tok_to_lang[int(ids[r, 0].item())] for r in range(draw_rows))
        assert set(seen.keys()) == set(langs), f"missing sub_langs for rows={draw_rows}: {seen}"
        assert all(v == want_each for v in seen.values()), f"unbalanced sub_langs for rows={draw_rows}: {seen}"

    # 2. Unstratified (sub_langs=None) and single-group (<2 distinct sub_langs) match plain rng.shuffle identically
    for sub_langs_case in (None, [None] * 12, ["python"] * 12):
        rng_a = random.Random(123)
        order_a, keys_a = ingest._stratified_doc_order(12, sub_langs_case, rng_a)
        rng_b = random.Random(123)
        order_b = list(range(12))
        rng_b.shuffle(order_b)
        assert keys_a is None
        assert order_a == order_b


def test_proportional_sub_domain_and_sub_lang_preserves_pool_ratios(tmp_path: Path):
    """Unequal sub_domain and sub_lang pools must preserve their pool shares instead of
    inflating tiny minority tags to equal 1:1 quotas."""
    from collections import Counter

    tok = _AsciiTok()
    jsonl_p = tmp_path / "unequal_pool.jsonl"
    recs: list[dict[str, str]] = []
    # Dominant English sub-domain (80 docs) + secondary (40 docs) + 4 tiny minority tags (2 docs each = 6.25% total)
    for j in range(80):
        recs.append({"category": "chat", "sub_domain": "chat_en_main", "text": "A" * (40 + (j % 5))})
    for j in range(40):
        recs.append({"category": "chat", "sub_domain": "chat_en_extra", "text": "B" * (40 + (j % 5))})
    for tag, ch in (("rare_1", "C"), ("rare_2", "D"), ("rare_3", "E"), ("rare_4", "F")):
        for j in range(2):
            recs.append({"category": "chat", "sub_domain": tag, "text": ch * (40 + j)})
    jsonl_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    res = ingest.ingest_calibration_text(
        [str(jsonl_p)],
        tmp_path,
        tmp_path / "out_prop_sd",
        rows=20,
        seq_len=32,
        tokenizer=tok,
        seed=42,
        no_stitch=True,
    )
    man = json.loads((Path(res["dir"]) / "manifest.json").read_text(encoding="utf-8"))
    sd_counts = Counter(man["row_sub_domains"])
    assert sd_counts["chat_en_main"] >= 11, f"dominant sub_domain starved: {sd_counts}"
    assert sd_counts["chat_en_extra"] >= 5, f"secondary sub_domain starved: {sd_counts}"
    rare_total = sum(sd_counts[t] for t in ("rare_1", "rare_2", "rare_3", "rare_4"))
    assert rare_total <= 3, f"tiny 2-doc sub_domains were inflated: {sd_counts}"

    # Unequal sub_lang inside one sub_domain (e.g. CJK-primary 40 zh + 40 ja vs 4 es + 4 fr + 4 ru)
    jsonl_ml = tmp_path / "unequal_lang.jsonl"
    ml_recs: list[dict[str, str]] = []
    for lang, n_docs, ch in (("zh", 40, "Z"), ("ja", 40, "J"), ("es", 4, "S"), ("fr", 4, "F"), ("ru", 4, "R")):
        for j in range(n_docs):
            ml_recs.append({"category": "chat", "sub_domain": "multilingual_chat", "sub_lang": lang, "text": ch * (40 + (j % 5))})
    jsonl_ml.write_text("\n".join(json.dumps(r) for r in ml_recs) + "\n", encoding="utf-8")
    res_ml = ingest.ingest_calibration_text(
        [str(jsonl_ml)],
        tmp_path,
        tmp_path / "out_prop_sl",
        rows=20,
        seq_len=32,
        tokenizer=tok,
        seed=42,
        no_stitch=True,
    )
    man_ml = json.loads((Path(res_ml["dir"]) / "manifest.json").read_text(encoding="utf-8"))
    sl_counts = Counter(man_ml["row_sub_langs"])
    cjk_rows = sl_counts["zh"] + sl_counts["ja"]
    other_rows = sl_counts["es"] + sl_counts["fr"] + sl_counts["ru"]
    assert cjk_rows >= 15 and other_rows <= 5, f"CJK-primary sub_lang ratio distorted: {sl_counts}"


def test_bundled_default_calib_v4_manifest_sub_langs_and_zero_leak():
    """Bundled default_calib.jsonl.gz (v5 7-domain) matches default_corpora_manifest.json exactly,
    has 7 canonical equal-weight domains (Core 6 + crossed-task multilingual), 100% permissive
    licenses, and has zero document overlap against default_eval.jsonl.gz (with planted-leak control)."""
    import gzip
    import hashlib
    from collections import Counter
    from fitq.text.schema import CANONICAL_V5_DOMAINS

    text_dir = ingest.DEFAULT_CALIB_PATH.parent
    man = json.loads((text_dir / "default_corpora_manifest.json").read_text(encoding="utf-8"))
    assert man["version"] == 5

    # 1. Exact file SHA-256 and byte size match for both bundled partitions
    bundled_map = {
        "calib": text_dir / "default_calib.jsonl.gz",
        "eval": text_dir / "default_eval.jsonl.gz",
    }
    for sec, p in bundled_map.items():
        assert p.is_file(), f"missing bundled corpus: {p}"
        raw = p.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == man[sec]["sha256"]
        assert len(raw) == man[sec]["bytes"]

    def _body(obj: dict) -> str:
        if isinstance(obj.get("messages"), list):
            parts = []
            for m in obj["messages"]:
                if not isinstance(m, dict) or m.get("role") == "system":
                    continue
                rc = m.get("reasoning_content")
                if isinstance(rc, str) and rc.strip():
                    parts.append(rc)
                tc = m.get("tool_calls")
                if tc:
                    parts.append(json.dumps(tc, ensure_ascii=False, sort_keys=True))
                c = str(m.get("content") or "")
                if c.strip() and not c.lstrip().startswith("<environment_context>"):
                    parts.append(c)
            return "\n".join(parts).strip()
        return str(obj.get("text") or "").strip()

    def _norm(s: str) -> str:
        return " ".join(s.split()).lower()

    # 2. Verify calib v5 counts, 7 domains, permissive licenses, and exact manifest parity
    calib_cats: Counter[str] = Counter()
    calib_sds: Counter[str] = Counter()
    calib_norms: set[str] = set()
    allowed_lics = {"Apache-2.0", "MIT", "MIT-0", "BSD-3-Clause", "BSD-2-Clause", "ISC", "CC-BY-4.0", "CC-BY-3.0", "Public Domain", "CC0-1.0", "Unlicense"}
    with gzip.open(ingest.DEFAULT_CALIB_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            cat = obj["category"]
            calib_cats[cat] += 1
            if obj.get("sub_domain"):
                calib_sds[obj["sub_domain"]] += 1
            assert obj.get("license") in allowed_lics, f"non-permissive license in calib: {obj.get('license')!r}"
            calib_norms.add(_norm(_body(obj)))

    assert sum(calib_cats.values()) == man["calib"]["records"] == 3211
    assert set(calib_cats.keys()) == set(CANONICAL_V5_DOMAINS)
    assert dict(calib_cats) == man["calib"]["records_by_domain"]
    assert dict(sorted(calib_sds.items())) == man["calib"]["records_by_sub_domain"]
    assert calib_cats["raw_anchor"] == 123
    assert calib_cats["multilingual"] == 802

    # 3. Strict zero-overlap check vs default_eval.jsonl.gz + planted-leak control
    eval_bodies: list[str] = []
    with gzip.open(ingest.DEFAULT_EVAL_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            assert obj.get("license") in allowed_lics, f"non-permissive license in eval: {obj.get('license')!r}"
            eval_bodies.append(_body(obj))
    assert len(eval_bodies) == man["eval"]["records"] == 288

    exact_hits = sum(1 for b in eval_bodies if _norm(b) in calib_norms)
    assert exact_hits == 0, f"exact overlap between default_calib and default_eval: {exact_hits}"

    # Planted-leak control MUST fire on a real eval document
    probe = next(b for b in eval_bodies if len(_norm(b)) >= 200)
    planted_norms = calib_norms | {_norm(probe)}
    assert sum(1 for b in eval_bodies if _norm(b) in planted_norms) >= 1


def test_bundled_corpora_short_prompt_leak_ci_guard():
    """Permanent CI guard: 0 normalized user-prompt (>= 20 chars, excl. harness env wrapper) leaks across
    bundled default_eval and default_calib (with planted 25-char fault control verified RED)."""
    import gzip
    import hashlib

    text_dir = ingest.DEFAULT_CALIB_PATH.parent
    eval_path = text_dir / "default_eval.jsonl.gz"
    calib_path = text_dir / "default_calib.jsonl.gz"
    man = json.loads((text_dir / "default_corpora_manifest.json").read_text(encoding="utf-8"))

    # default_eval.jsonl.gz matches manifest SHA-256 exactly
    assert hashlib.sha256(eval_path.read_bytes()).hexdigest() == man["eval"]["sha256"]

    def _norm_user_prompts(obj: dict, *, min_chars: int = 20) -> list[str]:
        msgs = obj.get("messages")
        if not isinstance(msgs, list):
            return []
        out: list[str] = []
        for m in msgs:
            if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "user":
                c = m.get("content")
                if isinstance(c, str):
                    u = " ".join(c.lower().split())
                    if len(u) >= min_chars and not u.startswith("<environment_context>"):
                        out.append(u)
        return out

    def _load(p: Path) -> list[dict]:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _assert_clean(eval_recs: list[dict], calib_recs: list[dict]) -> None:
        eval_u = {u for o in eval_recs for u in _norm_user_prompts(o)}
        calib_u = {u for o in calib_recs for u in _norm_user_prompts(o)}
        assert len(eval_u) > 0 and len(calib_u) > 0

        cal_vs_eval = [o.get("id") for o in calib_recs if any(u in eval_u for u in _norm_user_prompts(o))]
        assert not cal_vs_eval, f"short-prompt (>=20 char) leak calib vs eval: {cal_vs_eval[:5]}"

    eval_recs = _load(eval_path)
    calib_recs = _load(calib_path)
    assert len(eval_recs) == 288
    assert len(calib_recs) == 3211

    # 1. Clean bundled corpora MUST PASS
    _assert_clean(eval_recs, calib_recs)

    # 2. Planted-fault control: inserting a 25-char duplicate from default_eval into calib MUST FAIL RED
    short_eval_prompt = "Explain TCP congestion 25"
    assert len(short_eval_prompt) == 25
    planted_eval = [*eval_recs, {"id": "ev_25", "messages": [{"role": "user", "content": short_eval_prompt}]}]
    planted_calib = [*calib_recs, {"id": "cal_25", "messages": [{"role": "user", "content": "  EXPLAIN   tcp congestion 25  "}]}]
    with pytest.raises(AssertionError, match="calib vs eval"):
        _assert_clean(planted_eval, planted_calib)


def test_v4_default_weights_explicit_and_omitted_text_and_v3_legacy_compat(tmp_path: Path):
    """Locked 7-domain v5 equal weights apply by default while external v4/v3 files keep their canonical weights."""
    from fitq.text.schema import (
        DEFAULT_V3_CALIB_DOMAIN_WEIGHTS,
        DEFAULT_V4_CALIB_DOMAIN_WEIGHTS,
        DEFAULT_V5_CALIB_DOMAIN_WEIGHTS,
    )

    assert ingest.DEFAULT_CALIB_DOMAIN_WEIGHTS == DEFAULT_V5_CALIB_DOMAIN_WEIGHTS
    tok = _AsciiTok()

    # 1. External v4 7-domain file with sparse long_context documents (3 long docs vs 30 docs each in 6 other domains):
    #    passing domain_weights=None MUST apply exact 7-domain weights (long_context=12%, NOT ~1-3%!)
    v4_p = tmp_path / "external_v4.jsonl"
    v4_recs = []
    for cat in ("agentic", "code", "chat", "multilingual", "stem", "structured"):
        for i in range(30):
            v4_recs.append({"category": cat, "text": f"{cat}_{i:02d}_" + ("x" * 60)})
    for i in range(3):
        # Each long_context doc yields >= 6 unbroken 32-token windows (>= 18 total rows available)
        v4_recs.append({"category": "long_context", "text": f"long_{i:02d}_" + ("L" * 240)})
    v4_p.write_text("\n".join(json.dumps(r) for r in v4_recs) + "\n", encoding="utf-8")

    res_v4 = ingest.ingest_calibration_text(
        [str(v4_p)],
        tmp_path,
        tmp_path / "out_v4_auto",
        rows=100,
        seq_len=32,
        domain_weights=None,
        tokenizer=tok,
        seed=0,
    )
    assert res_v4["manifest"]["domain_weights"] == DEFAULT_V4_CALIB_DOMAIN_WEIGHTS
    assert res_v4["manifest"]["categories"] == {
        "agentic": 20,
        "code": 16,
        "chat": 15,
        "multilingual": 14,
        "stem": 13,
        "long_context": 12,
        "structured": 10,
    }

    # 2. Legacy 6-domain v3 external file with domain_weights=None keeps backward-compatible v3 weights
    v3_p = tmp_path / "external_v3.jsonl"
    v3_recs = [
        {"category": cat, "text": f"{cat}_{i:02d}_" + ("y" * 60)}
        for cat in ("code", "tools", "math", "multilingual", "chat", "structured")
        for i in range(25)
    ]
    v3_p.write_text("\n".join(json.dumps(r) for r in v3_recs) + "\n", encoding="utf-8")
    res_v3 = ingest.ingest_calibration_text(
        [str(v3_p)],
        tmp_path,
        tmp_path / "out_v3_auto",
        rows=100,
        seq_len=32,
        domain_weights=None,
        tokenizer=tok,
        seed=0,
    )
    assert res_v3["manifest"]["domain_weights"] == DEFAULT_V3_CALIB_DOMAIN_WEIGHTS
    assert res_v3["manifest"]["categories"] == {
        "code": 20,
        "tools": 20,
        "math": 15,
        "multilingual": 15,
        "chat": 15,
        "structured": 15,
    }

    # 3. Non-canonical category set (7 v4 domains + extra custom domain) does NOT drop the extra custom domain
    custom_p = tmp_path / "custom_8dom.jsonl"
    custom_recs = v4_recs + [{"category": "custom_extra", "text": f"custom_{i:02d}_" + ("z" * 60)} for i in range(20)]
    custom_p.write_text("\n".join(json.dumps(r) for r in custom_recs) + "\n", encoding="utf-8")
    res_custom = ingest.ingest_calibration_text(
        [str(custom_p)],
        tmp_path,
        tmp_path / "out_custom8",
        rows=80,
        seq_len=32,
        domain_weights=None,
        tokenizer=tok,
        seed=0,
    )
    assert res_custom["manifest"]["domain_weights"] is None
    assert res_custom["manifest"]["categories"].get("custom_extra", 0) > 0


def test_moe_coverage_topup_keeps_base_onpolicy_dedups_and_refuses_no_coverage_pad(tmp_path: Path, capsys):
    """When custom --text supplies base rows + partial MoE coverage rows:
    1. Base rows stay 100% from --text; user extra coverage rows stay first.
    2. Missing extra coverage rows are padded from bundled default_calib (deduplicated vs --text)
       with an explicit log notice and coverage_padded_rows recorded in manifest.json.
    3. --no-coverage-pad refuses cleanly naming the shortfall, and fitq quantize wires it end-to-end."""
    import torch
    from fitq import quantize

    tok = _AsciiTok()

    # User --text has 10 distinct unbroken docs (chars 'A'..'J', each 40 chars >= seq_len=32 -> exactly 10 rows)
    user_chars = "ABCDEFGHIJ"
    user_tok_ids = {10 + (ord(c) % 200) for c in user_chars}
    user_p = tmp_path / "user_custom_calib.jsonl"
    user_recs = [
        {"category": "code" if i % 2 == 0 else "chat", "text": ch * 40}
        for i, ch in enumerate(user_chars)
    ]
    user_p.write_text("\n".join(json.dumps(r) for r in user_recs) + "\n", encoding="utf-8")

    # Synthetic default_calib with 2 planted duplicates of user docs ('A'*40, 'B'*40) + 12 distinct docs ('M'..'X')
    pad_chars = "MNOPQRSTUVWX"
    pad_tok_ids = {10 + (ord(c) % 200) for c in pad_chars}
    assert user_tok_ids.isdisjoint(pad_tok_ids)
    def_p = tmp_path / "mock_default_calib.jsonl"
    cats6 = ("code", "tools", "math", "multilingual", "chat", "structured")
    def_recs = [
        {"category": "code", "text": "A" * 40},  # planted exact duplicate of user doc!
        {"category": "chat", "text": "B" * 40},  # planted exact duplicate of user doc!
    ] + [
        {"category": cats6[i % 6], "text": ch * 40}
        for i, ch in enumerate(pad_chars)
    ]
    def_p.write_text("\n".join(json.dumps(r) for r in def_recs) + "\n", encoding="utf-8")

    # 1. Default pad_coverage_from_default=True: want base=6, extra=10 (user has 6 base + 4 extra -> pad 6/10!)
    res = ingest.ingest_calibration_text(
        [str(user_p)],
        tmp_path,
        tmp_path / "out_padded",
        rows=6,
        extra_coverage_rows=10,
        seq_len=32,
        tokenizer=tok,
        seed=0,
        no_stitch=True,
        pad_coverage_from_default=True,
        default_coverage_path=def_p,
    )
    err_pad = capsys.readouterr().err
    man = res["manifest"]
    assert man["base_rows"] == 6
    assert man["extra_coverage_rows"] == 10
    assert man["rows"] == 16
    assert man["coverage_padded_rows"] == 6
    assert man["pad_coverage_from_default"] is True
    assert "[fitq] MoE coverage pool: padded 6/10 extra coverage rows from bundled default_calib" in err_pad
    assert "--no-coverage-pad" in err_pad

    ids = torch.load(Path(res["dir"]) / "tokens.pt", weights_only=True)
    assert ids.shape == (16, 32)
    # All 6 base rows MUST be 100% from user --text!
    base_first_toks = [int(ids[r, 0].item()) for r in range(6)]
    assert all(t in user_tok_ids for t in base_first_toks)
    # First 4 extra coverage rows MUST be the remaining 4 user --text rows (zero duplication of base rows!)
    extra_user_toks = [int(ids[r, 0].item()) for r in range(6, 10)]
    assert all(t in user_tok_ids for t in extra_user_toks)
    assert len(set(base_first_toks) | set(extra_user_toks)) == 10
    # Last 6 extra coverage rows MUST come from default_calib with ZERO overlap with user docs (duplicates skipped!)
    extra_pad_toks = [int(ids[r, 0].item()) for r in range(10, 16)]
    assert all(t in pad_tok_ids for t in extra_pad_toks)
    assert len(set(extra_pad_toks)) == 6

    # 2. Verify padding works seamlessly against the REAL bundled default_calib.jsonl.gz v3!
    res_real = ingest.ingest_calibration_text(
        [str(user_p)],
        tmp_path,
        tmp_path / "out_real_default_pad",
        rows=6,
        extra_coverage_rows=10,
        seq_len=32,
        tokenizer=tok,
        seed=0,
        no_stitch=True,
        pad_coverage_from_default=True,
    )
    err_real = capsys.readouterr().err
    assert res_real["manifest"]["base_rows"] == 6
    assert res_real["manifest"]["extra_coverage_rows"] == 10
    assert res_real["manifest"]["coverage_padded_rows"] == 6
    assert "padded 6/10 extra coverage rows from bundled default_calib" in err_real
    ids_real = torch.load(Path(res_real["dir"]) / "tokens.pt", weights_only=True)
    assert all(int(ids_real[r, 0].item()) in user_tok_ids for r in range(6))

    # 3. --no-coverage-pad (pad_coverage_from_default=False) MUST refuse cleanly naming the shortfall!
    with pytest.raises(ingest.IngestError, match=r"shortfall=6 extra coverage row\(s\).*--no-coverage-pad"):
        ingest.ingest_calibration_text(
            [str(user_p)],
            tmp_path,
            tmp_path / "out_nopad_fail",
            rows=6,
            extra_coverage_rows=10,
            seq_len=32,
            tokenizer=tok,
            seed=0,
            no_stitch=True,
            pad_coverage_from_default=False,
        )

    # 4. fitq quantize _run_ingest_stage honors pad_coverage_from_default=False (exit 2) and True (exit 0)
    orig_load = ingest._load_tokenizer
    ingest._load_tokenizer = lambda *a, **kw: tok  # type: ignore[assignment]
    try:
        stage_base = {
            "config": {
                "specs": [str(user_p)],
                "model": str(tmp_path),
                "out": str(tmp_path / "q_nopad"),
                "rows": 6,
                "extra_coverage_rows": 10,
                "seq_len": 32,
                "domain_weights": None,
                "no_stitch": True,
                "pad_coverage_from_default": False,
                "trust_remote_code": False,
            }
        }
        rc_refuse = quantize._run_ingest_stage(stage_base)
        err_q = capsys.readouterr().err
        assert rc_refuse == 2
        assert "shortfall=6" in err_q and "--no-coverage-pad" in err_q

        stage_pad = {"config": {**stage_base["config"], "out": str(tmp_path / "q_pad"), "pad_coverage_from_default": True}}
        rc_ok = quantize._run_ingest_stage(stage_pad)
        out_q = capsys.readouterr()
        assert rc_ok == 0
        assert "coverage_padded=6" in out_q.out
        assert "padded 6/10 extra coverage rows" in out_q.err
    finally:
        ingest._load_tokenizer = orig_load  # type: ignore[assignment]

    # 5. quantize CLI parser accepts --no-coverage-pad cleanly
    args_def = quantize.parser().parse_args(["--model", str(tmp_path), "--out", str(tmp_path / "o")])
    args_np = quantize.parser().parse_args(["--model", str(tmp_path), "--out", str(tmp_path / "o"), "--no-coverage-pad"])
    assert args_def.no_coverage_pad is False
    assert args_np.no_coverage_pad is True


class _EffortOnlyTok:
    """Stub tokenizer with a Hy4-style template: no enable_thinking, reasoning_effort defaults to high."""

    chat_template = "{%- if reasoning_effort is not defined %}{%- set reasoning_effort = 'high' %}{%- elif reasoning_effort not in ['no_think', 'high'] %}"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="high", **ignored) -> str:
        parts = [f"<system>reasoning_effort:{reasoning_effort}</system>"]
        for m in msgs:
            think = f"<think>{m.get('reasoning_content', '')}</think>" if m["role"] == "assistant" else ""
            parts.append(f"<{m['role']}>{think}{m['content']}</{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant><think></think>" if reasoning_effort == "no_think" else "<assistant><think>")
        return "".join(parts)


def test_effort_only_template_renders_chats_without_reasoning_as_no_think():
    from fitq.text.kl_mask import find_assistant_token_spans

    tok = _EffortOnlyTok()
    plain = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    reasoned = [plain[0], {"role": "assistant", "content": "hello", "reasoning_content": "greet back"}]
    assert ingest._render_record_text({"messages": plain}, tok).startswith("<system>reasoning_effort:no_think</system>")
    assert ingest._render_record_text({"messages": reasoned}, tok).startswith("<system>reasoning_effort:high</system>")
    # An explicit setting wins.
    assert "reasoning_effort:high" in ingest._render_chat_messages(plain, tok, reasoning_effort="high")

    # Prefixes get the same header as the whole chat, so the scored span starts right at the answer.
    class _Chars:
        def __call__(self, text, **_):
            return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def encode(self, text, **_):
            return [ord(c) for c in text]

        def decode(self, ids, **_):
            return "".join(map(chr, ids))

    class _CharTok(_EffortOnlyTok, _Chars):
        pass

    full = ingest._render_chat_messages(plain, _CharTok())
    spans = find_assistant_token_spans(plain, _CharTok(), full, [ord(c) for c in full])
    assert [full[a:b] for a, b in spans] == ["hello</assistant>"]


def test_template_with_enable_thinking_gets_no_effort():
    tok = _EffortOnlyTok()
    tok.chat_template = "{%- if enable_thinking %}" + _EffortOnlyTok.chat_template
    assert "reasoning_effort:high" in ingest._render_chat_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], tok)


def test_effort_only_generalizes_to_none_low_strength_and_off_alias():
    from fitq.text.stream import extract_thinking_controls

    plain = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    reasoned = [plain[0], {"role": "assistant", "content": "hello", "reasoning_content": "step"}]

    # 1. Inkling-2 style: double-quoted "none" in effort_map, strict ValueError on unknown effort, default 0.9.
    class _InklingTok:
        chat_template = '{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "high": 0.9} -%}{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}'
        _map = {"none": 0, "minimal": 0.1, "low": 0.2, "high": 0.9}

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=None, **ignored) -> str:
            if reasoning_effort is not None and reasoning_effort not in self._map:
                raise ValueError(f"Unknown reasoning_effort: {reasoning_effort}")
            eff = self._map[reasoning_effort] if reasoning_effort is not None else 0.9
            return f"<sys>effort:{eff}</sys><user>{msgs[0]['content']}</user><asst>{msgs[-1]['content']}</asst>"

    ink = _InklingTok()
    assert ingest._render_record_text({"messages": plain}, ink).startswith("<sys>effort:0</sys>")
    assert ingest._render_record_text({"messages": reasoned}, ink).startswith("<sys>effort:0.9</sys>")
    # Generic "off" reasoning_effort alias translates cleanly to "none" instead of crashing.
    assert ingest._render_record_text({"messages": plain, "reasoning_effort": "off"}, ink).startswith("<sys>effort:0</sys>")
    # Explicit valid effort wins; explicit invalid effort still raises ValueError.
    assert ingest._render_chat_messages(plain, ink, reasoning_effort="high").startswith("<sys>effort:0.9</sys>")
    with pytest.raises(ValueError, match="Unknown reasoning_effort"):
        ingest._render_chat_messages(plain, ink, reasoning_effort="bogus")

    # 2. GLM / Mistral-Large-4 / Muse-Spark style: no explicit off value, defaults to max, lowest is 'low'.
    class _GlmTok:
        chat_template = "{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=None, **ignored) -> str:
            eff = reasoning_effort if reasoning_effort in ("low", "high") else "max"
            return f"<sys>effort:{eff}</sys>{msgs[-1]['content']}"

    glm = _GlmTok()
    assert ingest._render_record_text({"messages": plain}, glm).startswith("<sys>effort:low</sys>")
    assert ingest._render_record_text({"messages": reasoned}, glm).startswith("<sys>effort:max</sys>")

    # 3. Muse-Glimmer style: uses reasoning_strength instead of reasoning_effort.
    class _StrengthTok:
        chat_template = "{%- set s = reasoning_strength if reasoning_strength in ['low', 'medium', 'high', 'xhigh'] else 'high' -%}"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, reasoning_strength="high", **ignored) -> str:
            return f"<sys>strength:{reasoning_strength}</sys>{msgs[-1]['content']}"

    st_tok = _StrengthTok()
    assert ingest._render_record_text({"messages": plain}, st_tok).startswith("<sys>strength:low</sys>")
    assert ingest._render_record_text({"messages": reasoned}, st_tok).startswith("<sys>strength:high</sys>")

    # 4. Template with thinking_mode is NOT treated as effort-only.
    tm_tok = _GlmTok()
    tm_tok.chat_template = "{%- set thinking_mode = 'thinking' -%}" + _GlmTok.chat_template
    assert ingest._render_record_text({"messages": plain}, tm_tok).startswith("<sys>effort:max</sys>")

    # 5. Auto-inferred ValueError falls back cleanly instead of crashing.
    class _RejectLowTok:
        chat_template = "{# note: 'low' is mentioned in comment #}{%- set x = reasoning_effort|default('high') -%}"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=None, **ignored) -> str:
            if reasoning_effort == "low":
                raise ValueError("low not supported")
            return f"<sys>effort:{reasoning_effort or 'high'}</sys>{msgs[-1]['content']}"

    assert ingest._render_record_text({"messages": plain}, _RejectLowTok()).startswith("<sys>effort:high</sys>")

    # 6. stream.extract_thinking_controls recognizes no_think as enable_thinking=False.
    assert extract_thinking_controls({"reasoning_effort": "no_think"}) == ("no_think", None, False)


def _make_jinja_tok(template_src: str, *, vocab_size: int = 256):
    """Build a lightweight offline tokenizer executing a real Jinja2 chat template (raising real TemplateError)."""
    import jinja2

    env = jinja2.Environment()

    def _raise_exception(msg: str):
        raise jinja2.TemplateError(str(msg))

    env.globals["raise_exception"] = _raise_exception
    compiled = env.from_string(template_src)

    class _RealJinjaTok:
        eos_token_id = 2
        pad_token_id = 0

        def __init__(self) -> None:
            self.vocab_size = vocab_size
            self.chat_template = template_src
            self.calls: list[dict] = []

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kwargs) -> str:
            assert tokenize is False
            self.calls.append({"add_generation_prompt": add_generation_prompt, "kwargs": dict(kwargs)})
            return compiled.render(messages=msgs, add_generation_prompt=add_generation_prompt, **kwargs)

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % (self.vocab_size - 16)) for c in s]

        def __call__(self, text, add_special_tokens: bool = False, **kwargs):
            if isinstance(text, list):
                return {"input_ids": [self.encode(t) for t in text]}
            return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return "".join(chr(max(32, min(126, (i - 10) % 95 + 32))) for i in ids)

    return _RealJinjaTok()


_HY4_STRICT_JINJA = """\
{%- if not preserved_thinking is defined -%}
  {%- set preserved_thinking = true if tools else false -%}
{%- endif -%}
{%- if not reasoning_effort is defined -%}
  {%- set reasoning_effort = 'high' -%}
{%- elif reasoning_effort not in ['no_think', 'high'] -%}
  {{- raise_exception('reasoning_effort error : ' ~ reasoning_effort ~ ', should be no_think/high') -}}
{%- endif -%}
{%- set ns = namespace(last_user_index=-1) -%}
{%- for m in messages -%}{%- if m['role'] == 'user' -%}{%- set ns.last_user_index = loop.index0 -%}{%- endif -%}{%- endfor -%}
<|sys|>effort:{{ reasoning_effort }}<|end|>
{%- for m in messages -%}
  {%- if m['role'] == 'assistant' -%}
    {%- set rc = m.get('reasoning_content', '') -%}
    {%- if reasoning_effort != 'no_think' and (preserved_thinking or loop.index0 > ns.last_user_index) and rc -%}
      <|asst|><think>{{ rc }}</think>{{ m['content'] }}<|end|>
    {%- else -%}
      <|asst|><think></think>{{ m['content'] }}<|end|>
    {%- endif -%}
  {%- else -%}
    <|{{ m['role'] }}|>{{ m['content'] }}<|end|>
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {%- if reasoning_effort == 'no_think' -%}<|asst|><think></think>{%- else -%}<|asst|><think>{%- endif -%}
{%- endif -%}
"""


def test_strict_jinja_high_effort_alias_and_preserved_thinking_end_to_end(tmp_path: Path):
    """High-effort alias translation (max -> high/xhigh) and preserved_thinking detection work cleanly
    against real Jinja2 templates raising TemplateError, while bogus values still fail closed."""
    import torch

    tok = _make_jinja_tok(_HY4_STRICT_JINJA)
    multiturn_rec = {
        "id": "mt-reason-1",
        "category": "chat",
        "reasoning_effort": "max",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "Compute 6*7."},
            {"role": "assistant", "reasoning_content": "HISTORY_THINK_6x7", "content": "42"},
            {"role": "user", "content": "Now add 8."},
            {"role": "assistant", "reasoning_content": "FINAL_THINK_42p8", "content": "50"},
        ],
    }

    # 1. Direct rendering maps 'max' -> 'high' and 'preserve_thinking' -> 'preserved_thinking'
    rendered = ingest._render_record_text(multiturn_rec, tok)
    assert rendered.startswith("<|sys|>effort:high<|end|>")
    assert "<think>HISTORY_THINK_6x7</think>42" in rendered
    assert "<think>FINAL_THINK_42p8</think>50" in rendered
    assert "user: " not in rendered
    assert tok.calls[-1]["kwargs"].get("reasoning_effort") == "high"
    assert tok.calls[-1]["kwargs"].get("preserved_thinking") is True
    assert "preserve_thinking" not in tok.calls[-1]["kwargs"]

    # Record-level "preserved_thinking" alias is also parsed by extract_thinking_controls
    rec_d_alias = {k: v for k, v in multiturn_rec.items() if k != "preserve_thinking"}
    rec_d_alias["preserved_thinking"] = True
    assert "<think>HISTORY_THINK_6x7</think>42" in ingest._render_record_text(rec_d_alias, tok)

    # 2. Full ingest_calibration_text (unstreamed AND explicit stream='base') preserves thinking & KL-scores it
    for mode_name, extra_fields in (("unstreamed", {}), ("streamed", {"stream": "base", "ordinal": 0})):
        p = tmp_path / f"hy4_{mode_name}.jsonl"
        rec_m = {**multiturn_rec, **extra_fields}
        p.write_text(json.dumps(rec_m) + "\n", encoding="utf-8")
        out_dir = tmp_path / f"out_{mode_name}"
        res = ingest.ingest_calibration_text(
            [str(p)], tmp_path, out_dir, rows=1, seq_len=256, target_tokens=0, tokenizer=tok,
        )
        man = res["manifest"]
        km = torch.load(out_dir / "kl_mask.pt", weights_only=True)
        rl = int(man["row_lengths"][0])
        assert int(km[0, :rl].sum().item()) > len("HISTORY_THINK_6x7") + len("FINAL_THINK_42p8")
        stats = man["chat_template_stats"]
        assert stats["has_chat_template"] is True
        assert stats["chat_docs"] == 1
        assert stats["template_rendered"] == 1
        assert stats["plain_fallbacks"] == 0
        assert stats["reasoning_expected_docs"] == 1
        assert stats["reasoning_rendered_docs"] == 1
        assert stats["preserved_reasoning_expected_docs"] == 1
        assert stats["preserved_reasoning_rendered_docs"] == 1

    # 3. Generalization: Qwen-style (max -> xhigh, medium -> high), reasoning_strength (max -> xhigh),
    #    enable_thinking + effort explicit off -> none, and candidate retry past non-comment error literal
    qwen_tok = _make_jinja_tok(
        "{%- if enable_thinking is defined %}{%- endif -%}"
        "{%- if reasoning_effort is defined and reasoning_effort not in ['xhigh', 'high', 'low'] -%}"
        "{{- raise_exception('bad effort: ' ~ reasoning_effort) -}}{%- endif -%}"
        "eff={{ reasoning_effort | default('xhigh') }}:{{ messages[-1]['content'] }}"
    )
    plain_msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    assert ingest._render_chat_messages(plain_msgs, qwen_tok, reasoning_effort="max") == "eff=xhigh:ok"
    assert ingest._render_chat_messages(plain_msgs, qwen_tok, reasoning_effort="medium") == "eff=high:ok"

    strength_tok = _make_jinja_tok(
        "{%- if reasoning_strength is defined and reasoning_strength not in ['low', 'medium', 'high', 'xhigh'] -%}"
        "{{- raise_exception('bad strength') -}}{%- endif -%}"
        "str={{ reasoning_strength | default('high') }}:{{ messages[-1]['content'] }}"
    )
    assert ingest._render_chat_messages(plain_msgs, strength_tok, reasoning_effort="max") == "str=xhigh:ok"
    assert ingest._render_chat_messages(plain_msgs, strength_tok, reasoning_effort="high") == "str=high:ok"

    both_tok = _make_jinja_tok(
        "{%- if enable_thinking is defined %}{%- endif -%}"
        "{%- if reasoning_effort is defined and reasoning_effort not in ['none', 'low', 'high'] -%}"
        "{{- raise_exception('bad effort: ' ~ reasoning_effort) -}}{%- endif -%}"
        "eff={{ reasoning_effort | default('high') }}:{{ messages[-1]['content'] }}"
    )
    assert ingest._render_chat_messages(plain_msgs, both_tok, reasoning_effort="off") == "eff=none:ok"

    retry_tok = _make_jinja_tok(
        "{%- if reasoning_effort is defined and reasoning_effort not in ['medium'] -%}"
        "{{- raise_exception(\"only 'medium' supported, not 'high'\") -}}{%- endif -%}"
        "eff={{ reasoning_effort }}:{{ messages[-1]['content'] }}"
    )
    assert ingest._render_chat_messages(plain_msgs, retry_tok, reasoning_effort="max") == "eff=medium:ok"

    # 4. Genuinely bogus reasoning_effort MUST still fail closed (even with tools present, without falsely bumping tools fallbacks)
    fb_before = ingest._CHAT_TEMPLATE_TOOLS_FALLBACKS
    bogus_rec = {
        **multiturn_rec,
        "reasoning_effort": "bogus_effort",
        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
    }
    with pytest.raises(ingest.IngestError, match=r"TemplateError.*bogus_effort"):
        ingest._render_record_text(bogus_rec, tok)
    assert ingest._CHAT_TEMPLATE_TOOLS_FALLBACKS == fb_before


def test_chat_template_silent_fallback_guard_and_base_model_compat(tmp_path: Path, capsys):
    """Tokenizers with a chat_template fail closed on template errors or 100%-dropped reasoning traces,
    while template-less base models and non-reasoning instruct models continue rendering cleanly."""
    from fitq import quantize

    plain_rec = {
        "category": "chat",
        "reasoning_effort": "max",
        "preserve_thinking": True,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning_content": "THINK_TRACE_ALPHA", "content": "World"},
        ],
    }

    # 1. Planted-fault RED: template raising TemplateError refuses silent plain-text fallback
    broken_tok = _make_jinja_tok("{{- raise_exception('template boom: unsupported schema') -}}")
    with pytest.raises(ingest.IngestError, match=r"TemplateError.*template boom.*refusing silent plain-text fallback"):
        ingest._render_record_text(plain_rec, broken_tok)

    p_bad = tmp_path / "bad_tmpl.jsonl"
    p_bad.write_text(json.dumps(plain_rec) + "\n", encoding="utf-8")
    with pytest.raises(ingest.IngestError, match=r"TemplateError.*template boom"):
        ingest.ingest_calibration_text([str(p_bad)], tmp_path, tmp_path / "out_bad", rows=1, seq_len=64, tokenizer=broken_tok)

    # quantize._run_ingest_stage catches IngestError cleanly and exits with code 2
    orig_load = ingest._load_tokenizer
    ingest._load_tokenizer = lambda *a, **kw: broken_tok  # type: ignore[assignment]
    try:
        rc = quantize._run_ingest_stage({
            "config": {
                "specs": [str(p_bad)], "model": str(tmp_path), "out": str(tmp_path / "q_bad"),
                "rows": 1, "extra_coverage_rows": 0, "seq_len": 64, "domain_weights": None,
                "trust_remote_code": False,
            }
        })
        assert rc == 2
        assert "template boom" in capsys.readouterr().err
    finally:
        ingest._load_tokenizer = orig_load  # type: ignore[assignment]

    # 2. Planted-fault RED: non-empty template rendering whitespace/empty for non-empty messages refuses silent fallback
    empty_tok = _make_jinja_tok("{%- if false -%}never{%- endif -%}   ")
    with pytest.raises(ingest.IngestError, match=r"rendered empty output.*refusing silent plain-text fallback"):
        ingest._render_record_text(plain_rec, empty_tok)

    # 3. Planted-fault RED: dict-valued chat_template raising TemplateError also fails closed
    dict_broken = _make_jinja_tok("{{- raise_exception('dict template broken') -}}")
    dict_broken.chat_template = {"default": "{{- raise_exception('dict template broken') -}}"}
    with pytest.raises(ingest.IngestError, match=r"dict template broken"):
        ingest._render_record_text(plain_rec, dict_broken)

    # 4. Planted-fault RED: reasoning-capable template that drops 100% of reasoning_content fails loudly
    drop_think_tok = _make_jinja_tok(
        "{%- for m in messages -%}"
        "{%- if m['role'] == 'assistant' -%}"
        "{%- if custom_unknown_flag is defined and custom_unknown_flag and m.get('reasoning_content') -%}"
        "<think>{{ m['reasoning_content'] }}</think>"
        "{%- endif -%}"
        "<asst>{{ m['content'] }}</asst>"
        "{%- else -%}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{%- endif -%}"
        "{%- endfor -%}"
    )
    with pytest.raises(ingest.IngestError, match=r"dropped reasoning_content on all 1/1"):
        ingest.ingest_calibration_text([str(p_bad)], tmp_path, tmp_path / "out_drop_rc", rows=1, seq_len=64, tokenizer=drop_think_tok)

    # 5. Planted-fault RED: preserve_thinking-aware template that drops 100% of historical reasoning fails loudly
    drop_hist_tok = _make_jinja_tok(
        "{%- set ns = namespace(last_u=-1) -%}"
        "{%- for m in messages -%}{%- if m['role'] == 'user' -%}{%- set ns.last_u = loop.index0 -%}{%- endif -%}{%- endfor -%}"
        "{%- for m in messages -%}"
        "{%- if m['role'] == 'assistant' -%}"
        "{%- if (wrong_preserve_var is defined and wrong_preserve_var or loop.index0 > ns.last_u) and m.get('reasoning_content') -%}"
        "<think>{{ m['reasoning_content'] }}</think>"
        "{%- endif -%}"
        "<asst>{{ m['content'] }}</asst>{%- if preserve_thinking is defined %}{%- endif -%}"
        "{%- else -%}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{%- endif -%}"
        "{%- endfor -%}"
    )
    mt_hist_p = tmp_path / "mt_hist.jsonl"
    mt_hist_p.write_text(
        json.dumps({
            "category": "chat",
            "preserve_thinking": True,
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "reasoning_content": "HIST_DROPPED_TRACE", "content": "a1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "reasoning_content": "FINAL_KEPT_TRACE", "content": "a2"},
            ],
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ingest.IngestError, match=r"stripped historical reasoning_content on all 1/1"):
        ingest.ingest_calibration_text([str(mt_hist_p)], tmp_path, tmp_path / "out_drop_hist", rows=1, seq_len=128, tokenizer=drop_hist_tok)

    # 6. Positive control: plain non-reasoning instruct template (does not reference reasoning_content) succeeds cleanly
    plain_instruct_tok = _make_jinja_tok(
        "{%- for m in messages -%}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{%- endfor -%}"
    )
    res_inst = ingest.ingest_calibration_text(
        [str(p_bad)], tmp_path, tmp_path / "out_plain_inst", rows=1, seq_len=64, target_tokens=0, tokenizer=plain_instruct_tok,
    )
    assert res_inst["manifest"]["chat_template_stats"]["template_rendered"] == 1
    assert res_inst["manifest"]["chat_template_stats"]["plain_fallbacks"] == 0
    assert res_inst["manifest"]["chat_template_stats"]["reasoning_rendered_docs"] == 0

    # 7. Positive control: template-less base model (chat_template=None, apply_chat_template raises ValueError) works cleanly
    class _BaseModelTok:
        eos_token_id = 2
        vocab_size = 256
        chat_template = None

        def apply_chat_template(self, msgs, **kwargs):
            raise ValueError("Cannot use chat template functions because tokenizer.chat_template is not set!")

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 200) for c in s]

    res_base = ingest.ingest_calibration_text(
        [str(p_bad)], tmp_path, tmp_path / "out_base", rows=1, seq_len=128, target_tokens=0, tokenizer=_BaseModelTok(),
    )
    base_stats = res_base["manifest"]["chat_template_stats"]
    assert base_stats["has_chat_template"] is False
    assert base_stats["template_rendered"] == 0
    assert base_stats["plain_fallbacks"] == 1

    # 8. Prefix-probe safety: template rejecting a system-only prefix still aligns assistant spans without crashing
    sys_prefix_strict_tok = _make_jinja_tok(
        "{%- if messages | selectattr('role', 'equalto', 'user') | list | length == 0 -%}"
        "{{- raise_exception('must contain a user turn') -}}{%- endif -%}"
        "{%- for m in messages -%}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{%- endfor -%}"
    )
    sys_asst_p = tmp_path / "sys_asst.jsonl"
    sys_asst_p.write_text(
        json.dumps({
            "category": "chat",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "assistant", "content": "Greeting."},
                {"role": "user", "content": "Ping"},
                {"role": "assistant", "content": "Pong"},
            ],
        }) + "\n",
        encoding="utf-8",
    )
    res_sp = ingest.ingest_calibration_text(
        [str(sys_asst_p)], tmp_path, tmp_path / "out_sp", rows=1, seq_len=128, target_tokens=0, tokenizer=sys_prefix_strict_tok,
    )
    assert res_sp["manifest"]["kl_scored_tokens"] > 0
    assert res_sp["manifest"]["chat_template_stats"]["plain_fallbacks"] == 0


def test_effort_only_missing_off_guardrail_warns_once_and_tracks_stats(tmp_path, monkeypatch, capsys):
    """Effort-only templates lacking any off/low literal warn loudly once on enable_thinking=False and record stats."""
    import warnings
    from fitq.text import chat as fq_chat

    monkeypatch.setattr(fq_chat, "_WARNED_EFFORT_ONLY_NO_OFF", set())
    plain = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}]
    reasoned = [
        {"role": "user", "content": "Solve 2+2"},
        {"role": "assistant", "reasoning_content": "Two plus two is four.", "content": "4"},
    ]

    # 1. Effort-only template with ONLY 'high'/'max' (no enable_thinking, no recognized off/low literal)
    no_off_tmpl = (
        "{%- set eff = reasoning_effort if (reasoning_effort is defined and reasoning_effort in ['high', 'max']) else 'high' -%}"
        "EFF={{ eff }}|"
        "{%- for m in messages -%}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{%- endfor -%}"
    )
    no_off_tok = _make_jinja_tok(no_off_tmpl)
    assert fq_chat._effort_only_missing_off_kwarg(no_off_tok) == "reasoning_effort"

    # First enable_thinking=False call emits UserWarning + stderr warning
    with pytest.warns(UserWarning, match="reasoning_effort"):
        rendered1, _ = fq_chat._apply_chat_template_impl(no_off_tok, plain, enable_thinking=False)
    assert rendered1 is not None and "EFF=high|" in rendered1
    err1 = capsys.readouterr().err
    assert "[fitq chat] WARNING:" in err1 and "reasoning_effort" in err1

    # Second call with same template is deduplicated (no duplicate warning!)
    with warnings.catch_warnings(record=True) as rec_second:
        warnings.simplefilter("always")
        fq_chat._apply_chat_template_impl(no_off_tok, plain, enable_thinking=False)
    assert not rec_second
    assert capsys.readouterr().err == ""

    # End-to-end ingest records effort_only_missing_off_docs counter cleanly without breaking ingestion
    p_mix = tmp_path / "mix.jsonl"
    p_mix.write_text(
        json.dumps({"category": "chat", "messages": plain}) + "\n"
        + json.dumps({"category": "chat", "messages": plain}) + "\n"
        + json.dumps({"category": "chat", "messages": reasoned}) + "\n",
        encoding="utf-8",
    )
    res_no_off = ingest.ingest_calibration_text(
        [str(p_mix)], tmp_path, tmp_path / "out_no_off", rows=3, seq_len=128, target_tokens=0, tokenizer=no_off_tok,
    )
    st_no_off = res_no_off["manifest"]["chat_template_stats"]
    assert st_no_off["chat_docs"] == 3
    assert st_no_off["effort_only_missing_off_docs"] == 2
    assert st_no_off["plain_fallbacks"] == 0

    # 2. Templates with enable_thinking OR a valid off/low literal stay completely silent (0 warnings, counter == 0)
    et_tok = _make_jinja_tok(
        "{%- set eff = 'high' if (enable_thinking is defined and enable_thinking) else 'none' -%}"
        "EFF={{ eff }}|{%- for m in messages -%}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{%- endfor -%}"
    )
    off_lit_tok = _make_jinja_tok(
        "{%- set eff = reasoning_effort if (reasoning_effort is defined and reasoning_effort in ['none', 'high']) else 'high' -%}"
        "EFF={{ eff }}|{%- for m in messages -%}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{%- endfor -%}"
    )
    low_lit_tok = _make_jinja_tok(
        "{%- set eff = reasoning_effort if (reasoning_effort is defined and reasoning_effort in ['low', 'high']) else 'high' -%}"
        "EFF={{ eff }}|{%- for m in messages -%}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{%- endfor -%}"
    )
    for quiet_tok in (et_tok, off_lit_tok, low_lit_tok):
        assert fq_chat._effort_only_missing_off_kwarg(quiet_tok) is None
        with warnings.catch_warnings(record=True) as rec_q:
            warnings.simplefilter("always")
            fq_chat._apply_chat_template_impl(quiet_tok, plain, enable_thinking=False)
        assert not rec_q
        assert capsys.readouterr().err == ""

    res_ok = ingest.ingest_calibration_text(
        [str(p_mix)], tmp_path, tmp_path / "out_ok", rows=3, seq_len=128, target_tokens=0, tokenizer=off_lit_tok,
    )
    assert res_ok["manifest"]["chat_template_stats"]["effort_only_missing_off_docs"] == 0

