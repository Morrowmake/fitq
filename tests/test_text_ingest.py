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


def test_ingest_prefer_unbroken_and_no_stitch_guard(tmp_path: Path):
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

    # 1. prefer_unbroken=True (default): all 4 rows must be pure single-document unbroken rows (zero EOS stitching!)
    out_unb = tmp_path / "out_unbroken"
    res = ingest.ingest_calibration_text(
        [str(mixed_p)],
        tmp_path,
        out_unb,
        rows=4,
        seq_len=32,
        pack_mode="pack",
        tokenizer=tok,
        prefer_unbroken=True,
        no_stitch=False,
    )
    ids = torch.load(Path(res["dir"]) / "tokens.pt", weights_only=True)
    assert ids.shape == (4, 32)
    assert res["manifest"]["prefer_unbroken"] is True
    assert res["manifest"]["no_stitch"] is False
    for r in range(4):
        uniq = set(ids[r].tolist())
        assert tok.eos_token_id not in uniq, f"row {r} stitched across EOS boundary: {uniq}"
        assert len(uniq) == 1, f"row {r} mixed tokens from multiple documents: {uniq}"

    # 2. no_stitch=True on short-only corpus MUST refuse (never silently concatenate unrelated short docs!)
    short_p = tmp_path / "short_only.jsonl"
    short_p.write_text(
        "\n".join(json.dumps({"text": ch * 12}) for ch in "abcdefgh") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ingest.IngestError, match="no_stitch=True"):
        ingest.ingest_calibration_text(
            [str(short_p)],
            tmp_path,
            tmp_path / "out_nostitch_fail",
            rows=2,
            seq_len=32,
            pack_mode="pack",
            tokenizer=tok,
            no_stitch=True,
        )

    # 3. prefer_unbroken=True with no_stitch=False still falls back to stitching when all docs < seq_len
    res_fb = ingest.ingest_calibration_text(
        [str(short_p)],
        tmp_path,
        tmp_path / "out_fallback",
        rows=2,
        seq_len=32,
        pack_mode="pack",
        tokenizer=tok,
        prefer_unbroken=True,
        no_stitch=False,
    )
    ids_fb = torch.load(Path(res_fb["dir"]) / "tokens.pt", weights_only=True)
    assert ids_fb.shape == (2, 32)
    assert tok.eos_token_id in ids_fb.tolist()[0]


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
    from fitq.budget import auto_sensitivity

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

    # 4. auto_sensitivity prioritizes unbroken rows ahead of stitched rows within each domain
    chosen = auto_sensitivity._stratified_row_indices(
        ["chat", "chat", "code", "code"],
        max_rows=2,
        is_unbroken=[False, True, False, True],
    )
    assert chosen == [1, 3]

    # 5. quantize _run_ingest_stage warns on stderr when user text forces stitching, and refuses under --no-stitch
    short_p = tmp_path / "short_user.jsonl"
    short_p.write_text("\n".join(json.dumps({"text": ch * 12}) for ch in "abcdefgh") + "\n", encoding="utf-8")
    stage_warn = {
        "config": {
            "specs": [str(short_p)],
            "model": str(tmp_path),
            "out": str(tmp_path / "q_warn_out"),
            "rows": 2,
            "extra_coverage_rows": 0,
            "seq_len": 32,
            "domain_weights": None,
            "pack_mode": "pack",
            "no_stitch": False,
            "trust_remote_code": False,
        }
    }
    # Monkeypatch _load_tokenizer cleanly by passing tokenizer via direct call check + stage check via stub
    orig_load = ingest._load_tokenizer
    ingest._load_tokenizer = lambda *a, **kw: tok  # type: ignore[assignment]
    try:
        rc_w = quantize._run_ingest_stage(stage_warn)
        err_w = capsys.readouterr().err
        assert rc_w == 0
        assert "WARNING:" in err_w and "stitched" in err_w

        stage_refuse = {"config": {**stage_warn["config"], "out": str(tmp_path / "q_ref_out"), "no_stitch": True}}
        rc_r = quantize._run_ingest_stage(stage_refuse)
        err_r = capsys.readouterr().err
        assert rc_r == 2
        assert "no_stitch=True" in err_r
    finally:
        ingest._load_tokenizer = orig_load  # type: ignore[assignment]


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

    # 3. Legacy stitched path (prefer_unbroken=False) still packs cleanly with sub_lang tags
    rows_stitched = ingest._pack_category_rows(
        [r["text"] for r in recs],
        tok,
        seq_len=32,
        rng=random.Random(7),
        eos_id=tok.eos_token_id,
        max_rows=7,
        prefer_unbroken=False,
        sub_langs=[r["sub_lang"] for r in recs],
    )
    assert len(rows_stitched) == 7 and all(len(r) == 32 for r in rows_stitched)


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
    """Bundled default_calib.jsonl.gz (v4) matches default_corpora_manifest.json exactly,
    has 7 canonical domains / 21 sub-domains, balanced code/multilingual sub_langs + native
    agentic OpenAI tools schemas, and has zero overlap against default_eval.jsonl.gz
    (verified with a planted-leak control)."""
    import gzip
    import hashlib
    from collections import Counter
    from fitq.text.schema import CANONICAL_V4_DOMAINS, CANONICAL_V4_SUB_DOMAINS

    text_dir = ingest.DEFAULT_CALIB_PATH.parent
    man = json.loads((text_dir / "default_corpora_manifest.json").read_text(encoding="utf-8"))
    assert man["version"] == 4

    # 1. Exact file SHA-256 and byte size match for all three bundled v4 partitions
    bundled_map = {
        "calib": text_dir / "default_calib.jsonl.gz",
        "eval": text_dir / "default_eval.jsonl.gz",
        "self_calib_seeds": text_dir / "self_calib_seeds.jsonl.gz",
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
                if c.strip():
                    parts.append(c)
            return "\n".join(parts).strip()
        return str(obj.get("text") or "").strip()

    def _norm(s: str) -> str:
        return " ".join(s.split()).lower()

    def _shingles(s: str, k: int = 150, stride: int = 25) -> set[str]:
        ns = _norm(s)
        if len(ns) < k:
            return set()
        return {ns[i : i + k] for i in range(0, len(ns) - k + 1, stride)}

    # 2. Verify calib v4 counts, 7 domains, 21 sub-domains, sub_langs, and native OpenAI tools schema coverage
    calib_cats: Counter[str] = Counter()
    calib_sds: Counter[str] = Counter()
    code_sl: Counter[str] = Counter()
    multi_sl: Counter[str] = Counter()
    agentic_tools_valid = 0
    calib_norms: set[str] = set()
    calib_shingles: set[str] = set()
    with gzip.open(ingest.DEFAULT_CALIB_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            cat = obj["category"]
            calib_cats[cat] += 1
            if obj.get("sub_domain"):
                calib_sds[obj["sub_domain"]] += 1
            if cat == "code":
                code_sl[obj.get("sub_lang", "")] += 1
            elif cat == "multilingual":
                multi_sl[obj.get("sub_lang", "")] += 1
            elif cat == "agentic":
                if isinstance(obj.get("tools"), list) and obj["tools"] and isinstance(obj.get("messages"), list):
                    agentic_tools_valid += 1
            b = _body(obj)
            calib_norms.add(_norm(b))
            calib_shingles.update(_shingles(b))

    assert sum(calib_cats.values()) == man["calib"]["records"] == 6947
    assert set(calib_cats.keys()) == set(CANONICAL_V4_DOMAINS)
    assert dict(calib_cats) == man["calib"]["records_by_domain"]
    assert dict(sorted(calib_sds.items())) == man["calib"]["records_by_sub_domain"]
    assert len(calib_sds) == sum(len(v) for v in CANONICAL_V4_SUB_DOMAINS.values()) == 21
    assert set(code_sl.keys()) == {"python", "cpp", "rust", "typescript", "go", "sql_shell", "java"}
    assert set(multi_sl.keys()) == {"zh", "ja", "ko", "es", "fr", "de", "ru", "ar", "hi", "pt"}
    assert agentic_tools_valid == calib_cats["agentic"] == 1049
    assert calib_cats["long_context"] == 116

    # 3. Strict zero-overlap check vs default_eval.jsonl.gz + planted-leak control
    eval_bodies: list[str] = []
    with gzip.open(ingest.DEFAULT_EVAL_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            eval_bodies.append(_body(json.loads(line)))
    assert len(eval_bodies) == man["eval"]["records"] == 1131

    exact_hits = sum(1 for b in eval_bodies if _norm(b) in calib_norms)
    shingle_hits = sum(1 for b in eval_bodies if _shingles(b) & calib_shingles)
    assert exact_hits == 0, f"exact overlap between default_calib and default_eval: {exact_hits}"
    assert shingle_hits == 0, f"150-char shingle overlap between default_calib and default_eval: {shingle_hits}"

    # Planted-leak control MUST fire on a real eval document
    probe = next(b for b in eval_bodies if len(_norm(b)) >= 200)
    planted_norms = calib_norms | {_norm(probe)}
    planted_shingles = calib_shingles | _shingles(probe)
    assert sum(1 for b in eval_bodies if _norm(b) in planted_norms) >= 1
    assert sum(1 for b in eval_bodies if _shingles(b) & planted_shingles) >= 1


def test_bundled_corpora_short_prompt_leak_and_seed_uniqueness_ci_guard():
    """Permanent CI guard: 0 normalized user-prompt (>= 20 chars) leaks across bundled
    default_eval / default_calib / self_calib_seeds and 0 internal duplicate user prompts
    across records in self_calib_seeds (with planted 25-char fault controls verified RED)."""
    import gzip
    import hashlib

    text_dir = ingest.DEFAULT_CALIB_PATH.parent
    eval_path = text_dir / "default_eval.jsonl.gz"
    calib_path = text_dir / "default_calib.jsonl.gz"
    seeds_path = text_dir / "self_calib_seeds.jsonl.gz"

    # default_eval.jsonl.gz is frozen and immutable
    assert hashlib.sha256(eval_path.read_bytes()).hexdigest() == (
        "2d41f469d90e76b053fc2a9c330445da1a740b1ac565633d4df950d88593ccd8"
    )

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
                    if len(u) >= min_chars:
                        out.append(u)
        return out

    def _load(p: Path) -> list[dict]:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _assert_clean(eval_recs: list[dict], calib_recs: list[dict], seed_recs: list[dict]) -> None:
        eval_u = {u for o in eval_recs for u in _norm_user_prompts(o)}
        calib_u = {u for o in calib_recs for u in _norm_user_prompts(o)}
        assert len(eval_u) > 0 and len(calib_u) > 0

        cal_vs_eval = [o.get("id") for o in calib_recs if any(u in eval_u for u in _norm_user_prompts(o))]
        assert not cal_vs_eval, f"short-prompt (>=20 char) leak calib vs eval: {cal_vs_eval[:5]}"

        seeds_vs_eval = [o.get("id") for o in seed_recs if any(u in eval_u for u in _norm_user_prompts(o))]
        assert not seeds_vs_eval, f"short-prompt (>=20 char) leak seeds vs eval: {seeds_vs_eval[:5]}"

        seeds_vs_calib = [o.get("id") for o in seed_recs if any(u in calib_u for u in _norm_user_prompts(o))]
        assert not seeds_vs_calib, f"short-prompt (>=20 char) leak seeds vs calib: {seeds_vs_calib[:5]}"

        seen_seed_u: dict[str, str] = {}
        internal_dups: list[tuple[str, str]] = []
        for o in seed_recs:
            rid = str(o.get("id") or "")
            for u in set(_norm_user_prompts(o)):
                if u in seen_seed_u:
                    internal_dups.append((seen_seed_u[u], rid))
                else:
                    seen_seed_u[u] = rid
        assert not internal_dups, f"internal duplicate user prompt in self_calib_seeds: {internal_dups[:5]}"

    eval_recs = _load(eval_path)
    calib_recs = _load(calib_path)
    seed_recs = _load(seeds_path)
    assert len(eval_recs) == 1131
    assert len(calib_recs) == 6947
    assert len(seed_recs) == 2091

    # 1. Clean bundled corpora MUST PASS
    _assert_clean(eval_recs, calib_recs, seed_recs)

    # 2. Planted-fault control A: inserting a 25-char duplicate from default_eval into calib MUST FAIL RED
    short_eval_prompt = "Explain TCP congestion 25"
    assert len(short_eval_prompt) == 25
    planted_eval = [*eval_recs, {"id": "ev_25", "messages": [{"role": "user", "content": short_eval_prompt}]}]
    planted_calib = [*calib_recs, {"id": "cal_25", "messages": [{"role": "user", "content": "  EXPLAIN   tcp congestion 25  "}]}]
    with pytest.raises(AssertionError, match="calib vs eval"):
        _assert_clean(planted_eval, planted_calib, seed_recs)

    # 3. Planted-fault control B: inserting a real short (<40-char) prompt from default_eval into seeds MUST FAIL RED
    real_short_eval = next(u for o in eval_recs for u in _norm_user_prompts(o) if 20 <= len(u) < 40)
    planted_seeds_ev = [*seed_recs, {"id": "sd_leak_ev", "messages": [{"role": "user", "content": real_short_eval}]}]
    with pytest.raises(AssertionError, match="seeds vs eval"):
        _assert_clean(eval_recs, calib_recs, planted_seeds_ev)

    # 4. Planted-fault control C: inserting an internal 25-char duplicate into self_calib_seeds MUST FAIL RED
    dup_25 = "Unique seed prompt 25 chr"
    assert len(dup_25) == 25
    planted_seeds_dup = [
        *seed_recs,
        {"id": "sd_dup_a", "messages": [{"role": "user", "content": dup_25}]},
        {"id": "sd_dup_b", "messages": [{"role": "user", "content": dup_25.upper()}]},
    ]
    with pytest.raises(AssertionError, match="internal duplicate"):
        _assert_clean(eval_recs, calib_recs, planted_seeds_dup)


def test_v4_default_weights_explicit_and_omitted_text_and_v3_legacy_compat(tmp_path: Path):
    """Locked 7-domain v4 weights apply both when --text is omitted AND when passing an external v4
    7-domain file without --domain-weights (never underweighting sparse-doc long_context), while
    legacy 6-domain files keep v3 weights and custom category sets keep natural proportions."""
    from fitq.text.schema import DEFAULT_V3_CALIB_DOMAIN_WEIGHTS, DEFAULT_V4_CALIB_DOMAIN_WEIGHTS

    assert ingest.DEFAULT_CALIB_DOMAIN_WEIGHTS == {
        "agentic": 0.20,
        "code": 0.16,
        "chat": 0.15,
        "multilingual": 0.14,
        "stem": 0.13,
        "long_context": 0.12,
        "structured": 0.10,
    }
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
    user_p = tmp_path / "user_self_calib.jsonl"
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
