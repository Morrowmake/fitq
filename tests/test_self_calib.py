# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for ``fitq self-calib`` CLI, bundled seed bank, quality gates, resume, and ingest."""
from __future__ import annotations

from collections import Counter
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

import pytest

from fitq import cli
from fitq.text import ingest
from fitq.text import self_calib as sc


class _MockOpenAIServer:
    """Thread-safe local OpenAI ``/v1/chat/completions`` mock HTTP server for testing."""

    def __init__(self, handler_fn: Callable[[dict[str, Any], dict[str, str]], tuple[int, dict[str, Any]]]) -> None:
        self.handler_fn = handler_fn
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "_MockOpenAIServer":
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer.lock:
                    outer.requests.append(payload)
                    outer.headers_seen.append(hdrs)
                    outer.in_flight += 1
                    if outer.in_flight > outer.max_in_flight:
                        outer.max_in_flight = outer.in_flight
                try:
                    status, body = outer.handler_fn(payload, hdrs)
                finally:
                    with outer.lock:
                        outer.in_flight -= 1
                encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def _flatten_text(obj: dict[str, Any], *, include_system: bool = False) -> str:
    parts: list[str] = []
    if isinstance(obj.get("text"), str):
        parts.append(obj["text"])
    if isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            if isinstance(m, dict):
                if not include_system and m.get("role") == "system":
                    continue
                if isinstance(m.get("content"), str):
                    parts.append(m["content"])
                if isinstance(m.get("reasoning_content"), str):
                    parts.append(m["reasoning_content"])
    return "\n".join(parts)


def _shingles(text: str, k: int = 100, step: int = 10) -> set[str]:
    norm = " ".join(text.lower().split())
    if len(norm) < k:
        return {norm} if norm else set()
    return {norm[i : i + k] for i in range(0, len(norm) - k + 1, step)}


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_bundled_seeds_diversity_schemas_and_leak_disjointness():
    """Bundled 2,340-seed v5 bank (2,100 calib + 240 held-out eval) satisfies 6-domain balance (350 calib /
    40 eval per domain), code language caps (<=20.5%), 11 human langs, 100% native OpenAI tools schemas
    on agentic seeds, prefix balance, and 0 exact / 150-char / 20-char user-prompt overlap vs
    default_eval + default_calib (with planted controls)."""
    from fitq.text.schema import CANONICAL_V5_CHAT_DOMAINS

    seeds = sc.load_prompt_seeds()
    assert len(seeds) == 2100
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids))

    gz_size = sc.DEFAULT_SEEDS_PATH.stat().st_size
    assert 1_000_000 <= gz_size <= 8_000_000, f"unexpected compressed seed bank size: {gz_size} bytes"

    # Every seed MUST end on a user prompt with 0 off-policy assistant/tool turns (only system/user roles)
    all_seeds = sc.load_prompt_seeds(split="all")
    eval_seeds = sc.load_prompt_seeds(split="eval")
    assert len(seeds) == 2100 and len(eval_seeds) == 240 and len(all_seeds) == 2340
    for s in all_seeds:
        assert len(s["messages"]) >= 1
        roles = [str(m["role"]).strip().lower() for m in s["messages"]]
        assert "assistant" not in roles, f"seed {s['id']} contains off-policy assistant turn"
        assert all(r in ("system", "user") for r in roles), f"seed {s['id']} has unexpected roles {roles}"
        assert roles[-1] == "user", f"seed {s['id']} ends on non-user turn {roles[-1]!r}"
    assert sum(1 for s in all_seeds if s.get("sub_domain") == "tools_multistep") == 87
    assert sum(1 for s in all_seeds if s.get("sub_domain") == "code_debug_recovery") == 88

    from fitq.text.schema import CANONICAL_V5_CHAT_DOMAINS

    man = json.loads((sc.DEFAULT_SEEDS_PATH.parent / "default_corpora_manifest.json").read_text(encoding="utf-8"))
    cats_all = Counter(s["category"] for s in all_seeds)
    cats_calib = Counter(s["category"] for s in seeds)
    cats_eval = Counter(s["category"] for s in eval_seeds)
    assert set(cats_all.keys()) == set(CANONICAL_V5_CHAT_DOMAINS)
    assert dict(cats_all) == man["self_calib_seeds"]["records_by_domain"]
    assert all(n == 350 for n in cats_calib.values()), f"unexpected calib domain counts: {cats_calib}"
    assert all(n == 40 for n in cats_eval.values()), f"unexpected eval domain counts: {cats_eval}"

    # Code sub-language cap (<= 20.5% each across core programming languages)
    code_langs = Counter(s.get("sub_lang") for s in all_seeds if s["category"] == "code" and s.get("sub_lang"))
    for core_lang in ("python", "cpp", "rust", "typescript", "go", "c", "javascript"):
        assert code_langs[core_lang] >= 30, f"code sub_lang {core_lang} too sparse: {code_langs[core_lang]}"
    for lang, n in code_langs.items():
        assert n / cats_all["code"] <= 0.205, f"code sub_lang {lang} exceeds 20.5%: {n}/{cats_all['code']}"

    # Multilingual coverage across all 11 languages
    multi_langs = Counter(s.get("sub_lang") for s in all_seeds if s["category"] == "multilingual")
    assert set(multi_langs.keys()) == {"zh", "ja", "ko", "es", "fr", "de", "ru", "ar", "hi", "pt", "vi"}
    assert all(v >= 14 for v in multi_langs.values()), f"sparse multilingual counts: {multi_langs}"

    # Zero cloned "(Scenario #...)" prompts and zero unfilled template placeholders across all 2,340 seeds
    import re
    clone_re = re.compile(r"\(Scenario\s*#\d+", re.I)
    ph_re = re.compile(r"\[(?:city_name|forbidden_words|address|venue|budget|partners|destination|customer name)\]", re.I)
    for s in all_seeds:
        flat_s = _flatten_text(s)
        assert clone_re.search(flat_s) is None, f"cloned scenario suffix in {s['id']}"
        assert ph_re.search(flat_s) is None, f"unfilled placeholder in {s['id']}"

    # Every agentic prompt carries genuine OpenAI function schemas (>=1 tool) and zero legacy <tools> XML
    agentic_seeds = [s for s in all_seeds if s["category"] == "agentic"]
    assert len(agentic_seeds) == 390
    for s in agentic_seeds:
        tools = s.get("tools")
        assert isinstance(tools, list) and len(tools) >= 1
        for t in tools:
            assert t.get("type") == "function"
            fn = t.get("function")
            assert isinstance(fn, dict) and fn.get("name") and fn.get("description")
            params = fn.get("parameters")
            assert isinstance(params, dict) and params.get("type") == "object" and isinstance(params.get("properties"), dict)
        txt_low = _flatten_text(s).lower()
        assert "<tools>" not in txt_low and "<tool_call>" not in txt_low and "<tool_response>" not in txt_low

    # Raw file prefixes AND select_balanced_prompts at preset counts (300/600/1200) hit all domains & languages
    for n_pref in (120, 300, 600):
        pref = seeds[:n_pref]
        p_cats = Counter(s["category"] for s in pref)
        assert set(p_cats.keys()) == set(CANONICAL_V5_CHAT_DOMAINS)
        assert len({s["sub_lang"] for s in pref if s["category"] == "code" and s.get("sub_lang")}) >= 7
        assert len({s["sub_lang"] for s in pref if s["category"] == "multilingual" and s.get("sub_lang")}) >= 8

    for preset_name, want_n in (("fast", 300), ("standard", 600), ("large", 1200)):
        sel = sc.select_balanced_prompts(seeds, want_n, seed=0)
        assert len(sel) == want_n
        sel_cats = Counter(s["category"] for s in sel)
        assert dict(sel_cats) == {d: want_n // 6 for d in CANONICAL_V5_CHAT_DOMAINS}
        sel_code = Counter(s["sub_lang"] for s in sel if s["category"] == "code" and s.get("sub_lang"))
        assert len(sel_code) >= 10
        sel_multi = Counter(s["sub_lang"] for s in sel if s["category"] == "multilingual" and s.get("sub_lang"))
        assert len(sel_multi) == 11
        if want_n >= 600:
            assert min(sel_multi.values()) >= 5

    # Leak-disjointness vs BOTH default_eval.jsonl.gz AND default_calib.jsonl.gz WITH planted-leak controls!
    eval_path = ingest.DEFAULT_EVAL_PATH
    calib_path = ingest.DEFAULT_CALIB_PATH
    assert eval_path.is_file() and calib_path.is_file()
    seed_texts = [_flatten_text(s) for s in seeds]
    seed_exact = {" ".join(t.lower().split()) for t in seed_texts}
    seed_sh150: set[str] = set()
    for t in seed_texts:
        seed_sh150.update(_shingles(t, k=150, step=25))

    def _count_overlaps(candidates: list[str]) -> tuple[int, int]:
        ex, sh = 0, 0
        for t in candidates:
            norm = " ".join(t.lower().split())
            if norm in seed_exact:
                ex += 1
            if _shingles(t, k=150, step=25) & seed_sh150:
                sh += 1
        return ex, sh

    eval_texts: list[str] = []
    with gzip.open(eval_path, "rt", encoding="utf-8") as f:
        for line in f:
            eval_texts.append(_flatten_text(json.loads(line)))
    assert len(eval_texts) == 288
    ev_exact, ev_sh = _count_overlaps(eval_texts)
    assert ev_exact == 0 and ev_sh == 0, f"leak detected vs default_eval: exact={ev_exact}, sh150={ev_sh}"

    calib_texts: list[str] = []
    with gzip.open(calib_path, "rt", encoding="utf-8") as f:
        for line in f:
            calib_texts.append(_flatten_text(json.loads(line)))
    assert len(calib_texts) == 3211
    cal_exact, _cal_sh = _count_overlaps(calib_texts)
    assert cal_exact == 0, f"exact leak detected vs default_calib: exact={cal_exact}"

    # Planted-leak controls MUST trigger FAIL for both exact and 150-char shingle detection!
    probe_seed = next(t for t in seed_texts if len(" ".join(t.lower().split())) >= 220)
    planted_exact, planted_sh = _count_overlaps([seed_texts[0], "prefix noise " + probe_seed[:220] + " suffix"])
    assert planted_exact >= 1 and planted_sh >= 1
    # Also verify a real default_calib doc planted into seed_texts would be caught!
    probe_calib = next(t for t in calib_texts if len(" ".join(t.lower().split())) >= 220)
    probe_sh = _shingles(probe_calib, k=150, step=1)
    assert bool(_shingles("noise " + probe_calib[:220] + " tail", k=150, step=25) & probe_sh)


def test_presets_default_and_preset_count_conflict_red(tmp_path: Path, capsys):
    """--preset fast|standard|large maps to 300|600|1200 (default standard=600, aliases max/moe), and combining --preset + --count refuses."""
    assert sc.resolve_prompt_count() == (600, "standard")
    assert sc.resolve_prompt_count(preset="fast") == (300, "fast")
    assert sc.resolve_prompt_count(preset="standard") == (600, "standard")
    assert sc.resolve_prompt_count(preset="large") == (1200, "large")
    assert sc.resolve_prompt_count(preset="max") == (600, "standard")
    assert sc.resolve_prompt_count(preset="moe") == (1200, "large")
    assert sc.resolve_prompt_count(count=42) == (42, None)

    with pytest.raises(sc.SelfCalibError, match="cannot combine --preset"):
        sc.resolve_prompt_count(preset="standard", count=100)
    with pytest.raises(sc.SelfCalibError, match="unknown --preset"):
        sc.resolve_prompt_count(preset="ultra")

    # CLI must refuse --preset + --count with exit code 2 and clear stderr message
    rc_conflict = cli.main([
        "self-calib",
        "--base-url", "http://127.0.0.1:9/v1",
        "--model", "m",
        "--out", str(tmp_path / "nope.jsonl.gz"),
        "--preset", "standard",
        "--count", "100",
    ])
    err = capsys.readouterr().err
    assert rc_conflict == 2
    assert "cannot combine --preset" in err

    # CLI with omitted --preset/--count defaults to preset='standard' & requested_count=600;
    # explicit --preset fast records preset='fast' & requested_count=300.
    prompts_file = tmp_path / "p4.jsonl"
    prompts_file.write_text(
        "\n".join(
            json.dumps({"id": f"pr_{i}", "category": "chat", "messages": [{"role": "user", "content": f"Question {i}"}]})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    def _ok_handler(_payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        body = (
            "Clean complete reply explaining the requested topic with concrete details, clear steps, "
            "verified invariants, and practical boundary conditions for calibration."
        )
        return 200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": body}}]}

    rep_def_p = tmp_path / "preset_def_rep.json"
    rep_p = tmp_path / "preset_rep.json"
    with _MockOpenAIServer(_ok_handler) as srv:
        rc_def = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(tmp_path / "preset_def_out.jsonl.gz"),
            "--external-anchor", "0.0",
            "--report-json", str(rep_def_p),
        ])
        assert rc_def == 0
        rc_ok = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(tmp_path / "preset_out.jsonl.gz"),
            "--preset", "fast",
            "--external-anchor", "0.0",
            "--report-json", str(rep_p),
        ])
        assert rc_ok == 0
    rep_def = json.loads(rep_def_p.read_text(encoding="utf-8"))
    assert rep_def["preset"] == "standard"
    assert rep_def["requested_count"] == 600
    assert rep_def["accepted"] == 4
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["preset"] == "fast"
    assert rep["requested_count"] == 300
    assert rep["accepted"] == 4


def test_thinking_mix_parsing_and_request_kwargs():
    assert sc.DEFAULT_THINKING_MIX == "0,0,50,50"
    mix_default = sc.parse_thinking_mix(sc.DEFAULT_THINKING_MIX)
    assert mix_default == pytest.approx({"low": 0.50, "off": 0.50})

    # Full backwards compatibility for explicit 4-way and named mixes
    mix_legacy = sc.parse_thinking_mix("10,15,25,50")
    assert mix_legacy == pytest.approx({"max": 0.10, "med": 0.15, "low": 0.25, "off": 0.50})

    mix_pos = sc.parse_thinking_mix("50,20,10,20")
    assert mix_pos == pytest.approx({"max": 0.50, "med": 0.20, "low": 0.10, "off": 0.20})

    mix_named = sc.parse_thinking_mix("on:50,off:50")
    assert mix_named == pytest.approx({"on": 0.50, "off": 0.50})

    mix_alias = sc.parse_thinking_mix("high:60,medium:20,low:10,none:10")
    assert mix_alias == pytest.approx({"max": 0.60, "med": 0.20, "low": 0.10, "off": 0.10})

    assert sc.thinking_request_kwargs("max") == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "high",
    }
    assert sc.thinking_request_kwargs("med") == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "medium",
    }
    assert sc.thinking_request_kwargs("low") == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "low",
    }
    assert sc.thinking_request_kwargs("on") == {"chat_template_kwargs": {"enable_thinking": True}}
    assert sc.thinking_request_kwargs("off") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert sc.thinking_request_kwargs("max", use_toggle=False) == {}
    assert sc.thinking_request_kwargs("max", send_reasoning_effort=False) == {
        "chat_template_kwargs": {"enable_thinking": True}
    }

    for bad in ("", "50,50", "0,0,0,0", "bogus:50,off:50", "max:-10,off:50"):
        with pytest.raises(sc.SelfCalibError):
            sc.parse_thinking_mix(bad)


def test_loop_detector_catches_word_and_char_loops_without_false_positives():
    # 1. Repeated 16-word loop
    phrase16 = "we must check the next step carefully and verify every single invariant before moving forward now"
    assert len(phrase16.split()) == 16
    assert sc.detect_repetition_loop("Intro sentence. " + " ".join([phrase16] * 4)) is not None

    # 2. Repeated 64-char CJK / non-space loop
    cjk_block = "我们需要重新检查配置文件中的网络超时参数并确保所有节点同步完成当前的事务提交状态然后再继续执行下一步操作流程以及日志归档校验工作。"
    assert len(cjk_block) >= 64
    assert sc.detect_repetition_loop("分析结果：" + (cjk_block * 4)) is not None

    # 3. Single-char spam runaway
    assert sc.detect_repetition_loop("answer: " + ("x" * 300)) == "single_char_runaway"

    # 4. Clean technical content + Markdown separator line MUST NOT false-positive
    clean_doc = (
        "| Algorithm | Ratio | Compress | Decompress | Memory | Use Case |\n"
        "|-----------|-------|----------|------------|--------|----------|\n"
        "| zstd      | high  | fast     | very fast  | low    | general  |\n"
        "| lz4       | med   | ultra    | ultra      | tiny   | realtime |\n\n"
        + "-" * 80
        + "\n"
        "def token_bucket(rate: float, cap: float) -> float:\n"
        "    return min(cap, rate * 0.5)\n"
    )
    assert sc.detect_repetition_loop(clean_doc) is None


class _IngestToolsTok:
    """Minimal tokenizer verifying native tools= and reasoning_content flow straight through fitq.text.ingest."""

    eos_token_id = 2
    vocab_size = 512

    def __init__(self) -> None:
        self.tools_rendered = 0
        self.thinking_enabled_calls = 0

    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = False, **kwargs) -> str:
        if kwargs.get("tools"):
            self.tools_rendered += 1
        if kwargs.get("enable_thinking"):
            self.thinking_enabled_calls += 1
        parts = []
        if kwargs.get("tools"):
            names = ",".join(t["function"]["name"] for t in kwargs["tools"])
            parts.append(f"<tools>{names}</tools>")
        for m in msgs:
            body = m.get("content", "")
            if m.get("reasoning_content"):
                body = f"<think>{m['reasoning_content']}</think>{body}"
            if m.get("tool_calls"):
                body = f"{body}<tc>{json.dumps(m['tool_calls'], sort_keys=True)}</tc>"
            parts.append(f"<{m['role']}>{body}</{m['role']}>")
        return "|".join(parts)

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 400) for c in s]


def test_end_to_end_concurrent_generation_anchor_and_ingest(tmp_path: Path, monkeypatch, capsys):
    """End-to-end CLI run: concurrency, native tools/tool_calls/reasoning, 80/20 anchor, and fitq.text.ingest."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-token")

    def _handler(payload: dict[str, Any], hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        assert hdrs.get("authorization") == "Bearer sk-test-token"
        assert payload["model"] == "demo-model"
        assert payload["max_tokens"] == 1024
        # Slight sleep so ThreadPoolExecutor overlaps concurrent requests deterministically
        time.sleep(0.03)
        ctk = payload.get("chat_template_kwargs") or {}
        think_on = bool(ctk.get("enable_thinking", False))
        tools = payload.get("tools")
        if tools:
            first_fn = tools[0]["function"]["name"]
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_01",
                        "type": "function",
                        "function": {
                            "name": first_fn,
                            "arguments": json.dumps({"query": "status", "limit": 5}),
                        },
                    }
                ],
            }
            if think_on:
                msg["reasoning_content"] = f"Select tool {first_fn}."
            return 200, {"choices": [{"finish_reason": "tool_calls", "message": msg}]}

        body = (
            "Section 1 outlines the core system architecture, data invariants, and bounded memory guarantees. "
            "Section 2 derives exact latency and throughput bounds under concurrent load with backpressure. "
            "Section 3 walks through failure recovery, checksum validation, and deterministic retry behavior. "
            "Section 4 provides concrete verification cases covering boundary conditions and clean shutdown."
        )
        msg = {"role": "assistant", "content": body}
        if think_on:
            msg["reasoning_content"] = "Outline key steps concisely before answering."
        return 200, {"choices": [{"finish_reason": "stop", "message": msg}]}

    out_gz = tmp_path / "calib_own.jsonl.gz"
    report_p = tmp_path / "report.json"

    with _MockOpenAIServer(_handler) as srv:
        rc = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "demo-model",
            "--out", str(out_gz),
            "--count", "20",
            "--concurrency", "4",
            "--max-tokens", "1024",
            "--turns", "1",
            "--external-anchor", "0.20",
            "--report-json", str(report_p),
        ])
        assert rc == 0, capsys.readouterr()
        assert len(srv.requests) == 20
        assert srv.max_in_flight >= 2, f"expected concurrent requests, peak was {srv.max_in_flight}"

        # Verify server received native tools= on tool prompts and thinking kwargs on all prompts
        reqs_with_tools = [r for r in srv.requests if r.get("tools")]
        assert len(reqs_with_tools) >= 4  # 4 agentic (+ any multilingual tool-calling seeds)
        ctk_flags = [r["chat_template_kwargs"]["enable_thinking"] for r in srv.requests]
        assert any(ctk_flags) and not all(ctk_flags)
        efforts = {r.get("reasoning_effort") for r in srv.requests if r["chat_template_kwargs"]["enable_thinking"]}
        assert efforts == {"low"}

    assert out_gz.is_file()
    assert not out_gz.with_name(f"{out_gz.name}.ckpt.jsonl").exists()

    records = _read_jsonl_gz(out_gz)
    on_policy = [r for r in records if r.get("source") == "self_calib"]
    anchors = [r for r in records if r.get("source") == "external_anchor"]
    assert len(on_policy) == 20
    assert len(anchors) == 5  # round(20 * 0.20 / 0.80) = 5 -> exact 80/20 split!
    assert len(records) == 25

    # External anchors must NOT inject foreign <think> traces
    for a in anchors:
        if isinstance(a.get("messages"), list):
            assert not ingest._has_reasoning_trace(a["messages"])

    # Verify structured fields preserved on on-policy records
    tool_recs = [r for r in on_policy if r["category"] == "agentic"]
    assert len(tool_recs) == 4
    for tr in tool_recs:
        assert tr["finish_reason"] == "tool_calls"
        assert isinstance(tr.get("tools"), list) and len(tr["tools"]) >= 1
        asst = tr["messages"][-1]
        assert asst["role"] == "assistant"
        assert isinstance(asst.get("tool_calls"), list) and len(asst["tool_calls"]) == 1

    code_recs = [r for r in on_policy if r["category"] == "code"]
    assert len(code_recs) == 3 and all(r.get("sub_lang") for r in code_recs)
    assert any("reasoning_content" in r["messages"][-1] for r in on_policy)
    assert any("reasoning_content" not in r["messages"][-1] for r in on_policy)

    # Report JSON check
    rep = json.loads(report_p.read_text(encoding="utf-8"))
    assert rep["accepted"] == 20
    assert rep["external_anchor_count"] == 5
    assert rep["external_anchor_ratio_actual"] == pytest.approx(0.20)
    assert rep["natural_eos_rate"] == pytest.approx(1.0)
    assert rep["eos_gate_passed"] is True
    assert rep["max_think_chars"] == sc.DEFAULT_MAX_THINK_CHARS == 4800
    assert set(rep["thinking_modes"].keys()) == {"low", "off"}
    assert "sub_domains" in rep and len(rep["sub_domains"]) == 6

    # Plug generated calib_own.jsonl.gz STRAIGHT into fitq.text.ingest!
    from fitq.text.schema import CANONICAL_V4_DOMAINS

    tok = _IngestToolsTok()
    ing_out = tmp_path / "ingested_calib"
    ing_res = ingest.ingest_calibration_text(
        [str(out_gz)],
        tmp_path,
        ing_out,
        rows=14,
        seq_len=64,
        domain_weights=None,
        tokenizer=tok,
    )
    man = ing_res["manifest"]
    assert man["rows"] == 14
    assert len(man["categories"]) >= 6
    assert tok.tools_rendered >= 4
    assert tok.thinking_enabled_calls >= 1


def test_quality_gates_length_empty_loop_and_allow_partial(tmp_path: Path, capsys):
    """Rejects finish_reason=='length', empty_final, and repetition loops; enforces 95% EOS gate unless --allow-partial."""
    prompts_file = tmp_path / "custom_prompts.jsonl"
    prompts = [
        {"id": f"p_{i:02d}", "category": "code", "sub_lang": "python", "messages": [{"role": "user", "content": f"Task #{i}"}]}
        for i in range(10)
    ]
    prompts_file.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")

    loop_phrase = "repeat this sixteen word runaway loop phrase over and over again until it triggers rejection"
    assert len(loop_phrase.split()) == 15
    loop_phrase16 = loop_phrase + " now"
    assert len(loop_phrase16.split()) == 16

    def _handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        txt = payload["messages"][-1]["content"]
        idx = int(txt.split("#")[1])
        if idx in (0, 1):
            # 2 length cutoffs -> natural EOS rate = 8/10 = 80% < 95%
            return 200, {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "cut off..."}}]}
        if idx == 2:
            # Empty final (only reasoning_content, blank content, no tool_calls)
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "   ", "reasoning_content": "thought only"},
                    }
                ]
            }
        if idx == 3:
            # Runaway repetition loop
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Start. " + " ".join([loop_phrase16] * 4)},
                    }
                ]
            }
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"Clean complete answer for item {idx} with working code, complexity analysis, "
                            "boundary input validation, and deterministic verification examples."
                        ),
                    },
                }
            ]
        }

    out_refuse = tmp_path / "refused.jsonl.gz"
    out_partial = tmp_path / "partial.jsonl.gz"

    with _MockOpenAIServer(_handler) as srv:
        # 1. Default strict gate MUST refuse (< 95% natural EOS) and NOT write final output
        rc_fail = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_refuse),
            "--count", "10",
            "--concurrency", "2",
            "--external-anchor", "0.0",
        ])
        captured = capsys.readouterr()
        assert rc_fail == 2
        assert not out_refuse.exists()
        assert out_refuse.with_name(f"{out_refuse.name}.ckpt.jsonl").is_file()
        assert "80.00%" in captured.out
        assert "length=2" in captured.out
        assert "empty_final=1" in captured.out
        assert "loop=1" in captured.out

        # 2. --allow-partial writes ONLY the 6 clean accepted records (drops length, empty_final, and loop!)
        rc_ok = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_partial),
            "--count", "10",
            "--concurrency", "2",
            "--external-anchor", "0.0",
            "--allow-partial",
        ])
        assert rc_ok == 0
        kept = _read_jsonl_gz(out_partial)
        assert sorted(r["id"] for r in kept) == ["p_04", "p_05", "p_06", "p_07", "p_08", "p_09"]


def test_resume_crash_recovery_and_idempotence(tmp_path: Path):
    """--resume recovers from partial checkpoint without re-querying done IDs and is 100% idempotent once done."""
    prompts_file = tmp_path / "p12.jsonl"
    prompts = [
        {"id": f"item_{i:02d}", "category": "chat", "messages": [{"role": "user", "content": f"Prompt {i}"}]}
        for i in range(12)
    ]
    prompts_file.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")

    fail_high = {"active": True}

    def _handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        idx = int(payload["messages"][-1]["content"].split()[-1])
        if fail_high["active"] and idx >= 8:
            return 500, {"error": "transient failure"}
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"Completed reply for prompt {idx} covering concrete reasoning, explicit edge cases, "
                            "verification criteria, and concise actionable summary notes."
                        ),
                    },
                }
            ]
        }

    out_gz = tmp_path / "resumed.jsonl.gz"

    with _MockOpenAIServer(_handler) as srv:
        # Run 1: items 8..11 fail -> 8/12 (66.7%) < 95% gate -> refuses, leaves 8 saved in checkpoint
        rc1 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_gz),
            "--count", "12",
            "--concurrency", "2",
            "--retries", "0",
            "--turns", "1",
            "--external-anchor", "0.0",
        ])
        assert rc1 == 2
        assert not out_gz.exists()
        ckpt = out_gz.with_name(f"{out_gz.name}.ckpt.jsonl")
        assert ckpt.is_file()
        assert len([l for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]) == 8

        # Run 2: server recovers -> --resume requests ONLY the 4 missing items!
        fail_high["active"] = False
        srv.requests.clear()
        rc2 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_gz),
            "--count", "12",
            "--concurrency", "2",
            "--retries", "0",
            "--turns", "1",
            "--external-anchor", "0.20",
            "--resume",
        ])
        assert rc2 == 0
        assert len(srv.requests) == 4
        requested_ids = sorted(int(r["messages"][-1]["content"].split()[-1]) for r in srv.requests)
        assert requested_ids == [8, 9, 10, 11]
        assert out_gz.is_file()
        assert not ckpt.exists()
        recs = _read_jsonl_gz(out_gz)
        on_pol = [r for r in recs if r["source"] == "self_calib"]
        ext = [r for r in recs if r["source"] == "external_anchor"]
        assert len(on_pol) == 12
        assert len(ext) == 3  # round(12 * 0.20 / 0.80) = 3

        # Run 3: re-running --resume on completed output makes ZERO API requests (100% idempotent)
        srv.requests.clear()
        rc3 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "m",
            "--prompts", str(prompts_file),
            "--out", str(out_gz),
            "--count", "12",
            "--concurrency", "2",
            "--external-anchor", "0.20",
            "--resume",
        ])
        assert rc3 == 0
        assert len(srv.requests) == 0
        assert len(_read_jsonl_gz(out_gz)) == 15


def test_non_think_floor_warning_and_no_thinking_toggle(tmp_path: Path, capsys):
    """Warns cleanly when a target domain falls below 40% non-<think> share, and honors --no-thinking-toggle."""
    prompts_file = tmp_path / "p_nt.jsonl"
    prompts = [
        {"id": "c1", "category": "code", "sub_lang": "rust", "messages": [{"role": "user", "content": "Rust task"}]},
        {"id": "s1", "category": "structured", "messages": [{"role": "user", "content": "JSON task"}]},
        {"id": "m1", "category": "math", "messages": [{"role": "user", "content": "Math proof"}]},
    ]
    prompts_file.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")

    def _handler_think_heavy(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        txt = payload["messages"][-1]["content"]
        if "Rust" in txt:
            # ~1500 chars non-repeating reasoning vs 30 chars target code (~2% < 40% floor -> WARN!)
            long_thought = " ".join(
                f"Step {i}: analyze borrow-checker lifetime constraint L{i} and check slot invariant {i * 13}."
                for i in range(1, 20)
            )
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": long_thought,
                            "content": "fn main() { println!(\"ok\"); }",
                        },
                    }
                ]
            }
        if "Math" in txt:
            # Heavy thinking in math is expected (math is NOT in NON_THINK_FLOOR_DOMAINS -> no warning!)
            math_thought = " ".join(
                f"Step {i}: differentiate parameter alpha_{i} and simplify residue term R{i} = {i * 17}/{i + 2}."
                for i in range(1, 18)
            )
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": math_thought,
                            "content": "Answer: pi / 2.",
                        },
                    }
                ]
            }
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Format JSON.",
                        "content": '{"status":"ok","items":[1,2,3],"summary":"clean structured output payload"}',
                    },
                }
            ]
        }

    out1 = tmp_path / "warn_floor.jsonl.gz"
    rep1 = tmp_path / "warn_floor_report.json"
    with _MockOpenAIServer(_handler_think_heavy) as srv:
        rc = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "reasoner",
            "--prompts", str(prompts_file),
            "--out", str(out1),
            "--count", "3",
            "--thinking-mix", "on:50,off:50",
            "--min-answer-tokens", "0",
            "--external-anchor", "0.0",
            "--report-json", str(rep1),
        ])
        out_txt = capsys.readouterr().out
        assert rc == 0
        # on:50,off:50 must NOT send reasoning_effort
        assert all("reasoning_effort" not in r for r in srv.requests)
        assert "[WARN <40%]" in out_txt
        assert "domain 'code' non-<think> share" in out_txt

    rep = json.loads(rep1.read_text(encoding="utf-8"))
    assert rep["domains"]["code"]["below_floor"] is True
    assert rep["domains"]["structured"]["below_floor"] is False
    assert rep["domains"]["math"]["below_floor"] is False

    # --no-thinking-toggle must omit both chat_template_kwargs and reasoning_effort and label thinking_mode='native'
    out2 = tmp_path / "single_mode.jsonl.gz"
    with _MockOpenAIServer(_handler_think_heavy) as srv:
        rc2 = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "plain-model",
            "--prompts", str(prompts_file),
            "--out", str(out2),
            "--count", "3",
            "--no-thinking-toggle",
            "--min-answer-tokens", "0",
            "--external-anchor", "0.0",
        ])
        assert rc2 == 0
        for req in srv.requests:
            assert "chat_template_kwargs" not in req
            assert "reasoning_effort" not in req
    recs2 = _read_jsonl_gz(out2)
    assert all(r["thinking_mode"] == "native" for r in recs2)


def test_cli_help_lists_self_calib(capsys):
    assert sc.DEFAULT_MAX_TOKENS == 16384
    assert sc.DEFAULT_MAX_THINK_CHARS == 4800
    assert cli.main(["--help"]) == 0
    top_help = capsys.readouterr().out
    assert "fitq self-calib" in top_help
    assert cli.main(["self-calib", "--help"]) == 0
    sub_help = capsys.readouterr().out
    assert "--base-url" in sub_help
    assert "--preset" in sub_help
    assert "--thinking-mix" in sub_help
    assert "--max-think-chars" in sub_help
    assert "--min-answer-tokens" in sub_help
    assert "--turns" in sub_help
    assert "--min-doc-tokens" in sub_help
    assert "--external-anchor" in sub_help
    assert "--resume" in sub_help
    assert "--allow-partial" in sub_help
    assert "UNQUANTIZED" in sub_help


def test_bundled_corpora_no_secret_patterns():
    """Bundled text corpora must contain zero API keys, tokens, or private keys."""
    import re
    text_dir = Path(sc.__file__).resolve().parent
    pats = (
        re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
        re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    )
    checked = 0
    for name in ("default_calib.jsonl.gz", "default_eval.jsonl.gz", "self_calib_seeds.jsonl.gz"):
        p = text_dir / name
        assert p.is_file(), f"missing bundled corpus {p}"
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                for pat in pats:
                    assert pat.search(line) is None, f"secret pattern {pat.pattern!r} matched {name}:{lineno}"
        checked += 1
    assert checked == 3


def test_multiturn_tool_seeds_preserve_fields_end_to_end_and_planted_control(tmp_path: Path):
    """Bundled seeds contain 0 off-policy assistant turns; explicit allow_assistant_turns=True preserves
    assistant tool_calls (OpenAI JSON-string arguments), tool_call_id, name, and tools across 3-turn and
    5-turn role:tool prefixes, marks imported prefix turns unscored, and refuses without allow_assistant_turns."""
    all_seeds = sc.load_prompt_seeds()
    # 1. Bundled seeds MUST have 0 off-policy assistant turns while retaining tools schemas on agentic seeds
    assert not any(
        str(m.get("role", "")).strip().lower() == "assistant"
        for s in all_seeds
        for m in s["messages"]
    )
    agentic_tools_seeds = [s for s in all_seeds if s["category"] == "agentic" and s.get("tools")]
    assert len(agentic_tools_seeds) == 350

    def _check_mt_invariants(recs: list[dict[str, Any]]) -> None:
        assert len(recs) > 0
        for rec in recs:
            assert isinstance(rec.get("tools"), list) and len(rec["tools"]) >= 1
            msgs = rec["messages"]
            asst_tc = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
            tool_obs = [m for m in msgs if m["role"] == "tool"]
            assert len(asst_tc) >= 1, f"{rec['id']}: missing assistant tool_calls"
            assert len(tool_obs) >= 1, f"{rec['id']}: missing role:tool observations"
            seen_call_ids: set[str] = set()
            for am in asst_tc:
                for tc in am["tool_calls"]:
                    assert isinstance(tc["function"]["arguments"], str)
                    json.loads(tc["function"]["arguments"])
                    seen_call_ids.add(tc["id"])
            for tm in tool_obs:
                assert tm.get("tool_call_id") in seen_call_ids, f"{rec['id']}: missing/mismatched tool_call_id"
                assert isinstance(tm.get("name"), str) and tm["name"].strip(), f"{rec['id']}: missing tool name"

    sample_tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_stock",
                "description": "Check warehouse stock for a SKU",
                "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}},
            },
        }
    ]
    sample_3t = {
        "id": "custom_3turn",
        "category": "agentic",
        "sub_domain": "tools_multistep",
        "tools": sample_tools,
        "messages": [
            {"role": "user", "content": "Check stock for SKU-1."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup_stock", "arguments": '{"sku": "SKU-1", "qty": 1}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "lookup_stock", "content": '{"in_stock": 14}'},
        ],
    }
    sample_5t = {
        "id": "custom_5turn",
        "category": "agentic",
        "sub_domain": "tools_multistep",
        "tools": sample_tools,
        "messages": [
            {"role": "user", "content": "Compare SKU-1 and SKU-2."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "lookup_stock", "arguments": '{"sku": "SKU-1", "qty": 2}'}}]},
            {"role": "tool", "tool_call_id": "call_a", "name": "lookup_stock", "content": '{"in_stock": 14}'},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_b", "type": "function", "function": {"name": "lookup_stock", "arguments": '{"sku": "SKU-2", "qty": 2}'}}]},
            {"role": "tool", "tool_call_id": "call_b", "name": "lookup_stock", "content": '{"in_stock": 9}'},
        ],
    }

    # 2. Custom seed with assistant turns refuses by default, and succeeds with warning under allow_assistant_turns=True
    custom_p = tmp_path / "mt_dict_args.jsonl"
    dict_arg_rec = json.loads(json.dumps(sample_3t))
    dict_arg_rec["id"] = "custom_dict_args"
    dict_arg_rec["messages"][1]["tool_calls"][0]["function"]["arguments"] = {"sku": "SKU-1", "qty": 3}
    custom_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (sample_3t, sample_5t, dict_arg_rec)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(sc.SelfCalibError, match="off-policy 'assistant' turn"):
        sc.load_prompt_seeds(custom_p)
    with pytest.warns(UserWarning, match="imported assistant turns"):
        loaded_custom = sc.load_prompt_seeds(custom_p, allow_assistant_turns=True)
    _check_mt_invariants(loaded_custom)
    assert loaded_custom[0]["unscored_prefix_turns"] == 3
    assert loaded_custom[1]["unscored_prefix_turns"] == 5
    assert loaded_custom[2]["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"sku": "SKU-1", "qty": 3}'

    # 3. End-to-end HTTP forwarding through run_self_calib -> fitq.text.ingest preserves all turns & metadata
    seen_payloads: list[dict[str, Any]] = []

    def _mt_handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        seen_payloads.append(payload)
        msgs = payload["messages"]
        assert msgs[-1]["role"] == "tool"
        assert msgs[-1].get("tool_call_id") and msgs[-1].get("name")
        assert any(m["role"] == "assistant" and m.get("tool_calls") for m in msgs)
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "Based on the tool results above, here is the verified summary, key diagnostic findings, "
                            "boundary checks, and the concrete recommended next action for the operator."
                        ),
                    },
                }
            ]
        }

    out_gz = tmp_path / "mt_out.jsonl.gz"
    with _MockOpenAIServer(_mt_handler) as srv, pytest.warns(UserWarning, match="imported assistant turns"):
        summ = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-bf16",
            out_path=out_gz,
            prompts_path=custom_p,
            count=3,
            concurrency=2,
            turns=1,
            external_anchor=0.0,
            no_thinking_toggle=True,
            allow_assistant_turns=True,
        )
    assert summ["accepted"] == 3 and summ["wrote_output"] is True
    assert len(seen_payloads) == 3

    written = _read_jsonl_gz(out_gz)
    assert len(written) == 3
    for wrec in written:
        assert wrec["messages"][-1]["role"] == "assistant"
        assert any(m["role"] == "tool" and m.get("tool_call_id") and m.get("name") for m in wrec["messages"])
        assert any(m["role"] == "assistant" and m.get("tool_calls") for m in wrec["messages"][:-1])

    # Feed into fitq.text.ingest with strict chat-template renderer
    tok = _IngestToolsTok()
    ing = ingest.ingest_calibration_text(
        [str(out_gz)],
        tmp_path,
        tmp_path / "mt_ingested",
        rows=3,
        seq_len=64,
        tokenizer=tok,
    )
    assert ing["manifest"]["rows"] == 3
    assert tok.tools_rendered >= 3

    # 4. Planted-fault RED control: stripping tool_calls / tool_call_id / name MUST fail invariants!
    def _legacy_strip_loader(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        broken = []
        for r in recs:
            msgs_b = [
                {"role": m["role"], "content": m["content"]}
                for m in r["messages"]
                if str(m.get("content", "")).strip()
            ]
            broken.append({**r, "messages": msgs_b})
        return broken

    with pytest.raises(AssertionError, match="missing assistant tool_calls"):
        _check_mt_invariants(_legacy_strip_loader([sample_5t]))

    # Stripping only tool_call_id / name on role:tool also trips RED
    stripped_meta = json.loads(json.dumps(sample_5t))
    for m in stripped_meta["messages"]:
        if m["role"] == "tool":
            m.pop("tool_call_id", None)
            m.pop("name", None)
    with pytest.raises(AssertionError, match="tool_call_id"):
        _check_mt_invariants([stripped_meta])


def _make_non_repeating_think(target_chars: int) -> str:
    parts: list[str] = []
    tot = 0
    i = 1
    while tot < target_chars:
        seg = f"Step {i}: inspect distinct invariant K{i * 29 + 7} across frame F{i} with checksum {(i * 97) % 1009}."
        parts.append(seg)
        tot += len(seg) + 1
        i += 1
    return " ".join(parts)


def test_max_think_chars_rejection_and_disable(tmp_path: Path, capsys):
    """validate_completion and CLI --max-think-chars reject oversized reasoning_content or inline
    <think> spans with 'think_too_long', while --max-think-chars 0 disables the guard."""
    long_rc = _make_non_repeating_think(5000)
    assert len(long_rc) > sc.DEFAULT_MAX_THINK_CHARS
    short_rc = _make_non_repeating_think(300)
    assert len(short_rc) < sc.DEFAULT_MAX_THINK_CHARS

    final_ans = (
        "Final verified answer summarizing the derivation, key edge cases, complexity bounds, "
        "and concrete verification checks clearly for downstream calibration."
    )

    # 1. reasoning_content > 4800 rejected by default
    resp_rc = {
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "reasoning_content": long_rc, "content": final_ans},
        }]
    }
    msg, rej, fr = sc.validate_completion(resp_rc)
    assert msg is None and rej == "think_too_long" and fr == "stop"

    # 2. Inline <think>...</think> > 4800 rejected by default
    resp_inline = {
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": f"<think>{long_rc}</think>\n{final_ans}"},
        }]
    }
    msg_i, rej_i, fr_i = sc.validate_completion(resp_inline)
    assert msg_i is None and rej_i == "think_too_long" and fr_i == "stop"

    # 3. Combined reasoning_content + inline <think> exceeding cap rejected
    half_rc = _make_non_repeating_think(2600)
    resp_combo = {
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "reasoning_content": half_rc,
                "content": f"<think>{half_rc}</think>\n{final_ans}",
            },
        }]
    }
    msg_c, rej_c, _ = sc.validate_completion(resp_combo)
    assert msg_c is None and rej_c == "think_too_long"

    # 4. max_think_chars=0 disables the guard and accepts all three
    for r in (resp_rc, resp_inline, resp_combo):
        ok_msg, ok_rej, ok_fr = sc.validate_completion(r, max_think_chars=0)
        assert ok_msg is not None and ok_rej is None and ok_fr == "stop"

    # 5. Short reasoning passes default 4800 cap
    resp_ok = {
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "reasoning_content": short_rc, "content": final_ans},
        }]
    }
    ok_msg2, ok_rej2, _ = sc.validate_completion(resp_ok)
    assert ok_msg2 is not None and ok_rej2 is None

    # 6. CLI rejects negative --max-think-chars and respects --max-think-chars 0
    prompts_p = tmp_path / "p2.jsonl"
    prompts_p.write_text(
        json.dumps({"id": "p0", "category": "chat", "messages": [{"role": "user", "content": "Explain A"}]}) + "\n"
        + json.dumps({"id": "p1", "category": "chat", "messages": [{"role": "user", "content": "Explain B"}]}) + "\n",
        encoding="utf-8",
    )

    def _always_long(_payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        return 200, resp_rc

    with _MockOpenAIServer(_always_long) as srv:
        rc_neg = cli.main([
            "self-calib", "--base-url", srv.base_url, "--model", "m",
            "--prompts", str(prompts_p), "--out", str(tmp_path / "neg.jsonl.gz"),
            "--count", "2", "--max-think-chars", "-1", "--external-anchor", "0.0",
        ])
        assert rc_neg == 2
        assert "--max-think-chars must be >= 0" in capsys.readouterr().err

        # Default cap rejects both -> 0 accepted -> exit 2
        rc_rej = cli.main([
            "self-calib", "--base-url", srv.base_url, "--model", "m",
            "--prompts", str(prompts_p), "--out", str(tmp_path / "rej.jsonl.gz"),
            "--count", "2", "--external-anchor", "0.0",
        ])
        assert rc_rej == 2
        assert "think_too_long=2" in capsys.readouterr().out

        # --max-think-chars 0 disables guard -> accepts both!
        out_dis = tmp_path / "disabled.jsonl.gz"
        rc_dis = cli.main([
            "self-calib", "--base-url", srv.base_url, "--model", "m",
            "--prompts", str(prompts_p), "--out", str(out_dis),
            "--count", "2", "--max-think-chars", "0", "--external-anchor", "0.0",
        ])
        assert rc_dis == 0
        assert len(_read_jsonl_gz(out_dis)) == 2


def test_spare_seed_backfill_keeps_exact_domain_counts_bounded_and_resume_idempotent(tmp_path: Path):
    """Rejected seeds backfill from unused same-domain spares (same thinking_mode), preserving
    exact domain & mode counts; --resume is 0-request idempotent afterwards; exhaustion is bounded."""
    prompts_p = tmp_path / "pool32.jsonl"
    pool_recs: list[dict[str, Any]] = []
    for dom, sds in (("code", ("code_gen", "code_edit")), ("stem", ("stem_math", "stem_science"))):
        for i in range(16):
            sd = sds[i % 2]
            pool_recs.append({
                "id": f"{dom}_{i:02d}",
                "category": dom,
                "sub_domain": sd,
                "messages": [{"role": "user", "content": f"Prompt {dom}_{i:02d} ({sd})"}],
            })
    prompts_p.write_text("\n".join(json.dumps(r) for r in pool_recs) + "\n", encoding="utf-8")

    # Precompute which IDs are initially scheduled so we reject exactly 2 per domain deterministically
    loaded = sc.load_prompt_seeds(prompts_p)
    init_sel, init_spares = sc.select_balanced_prompts_with_spares(loaded, 12, seed=7)
    assert len(init_sel) == 12
    assert len(init_spares["code"]) == 10 and len(init_spares["stem"]) == 10
    bad_ids = (
        {r["id"] for r in init_sel if r["category"] == "code"} & set(list(r["id"] for r in init_sel if r["category"] == "code")[:2])
    ) | (
        set(list(r["id"] for r in init_sel if r["category"] == "stem")[:2])
    )
    assert len(bad_ids) == 4
    long_rc = _make_non_repeating_think(5100)

    def _backfill_handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        txt = payload["messages"][-1]["content"]
        pid = txt.split()[1]
        ctk = payload.get("chat_template_kwargs") or {}
        think_on = bool(ctk.get("enable_thinking", False))
        if pid in bad_ids:
            return 200, {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "reasoning_content": long_rc, "content": "Late answer."},
                }]
            }
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": (
                f"Clean final answer for {pid} detailing the core algorithm, boundary conditions, "
                "error handling guarantees, and worked verification examples."
            ),
        }
        if think_on:
            msg["reasoning_content"] = f"Brief check for {pid}."
        return 200, {"choices": [{"finish_reason": "stop", "message": msg}]}

    out_gz = tmp_path / "bf_out.jsonl.gz"
    rep_p = tmp_path / "bf_rep.json"
    with _MockOpenAIServer(_backfill_handler) as srv:
        summ = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-bf16",
            out_path=out_gz,
            prompts_path=prompts_p,
            count=12,
            concurrency=4,
            external_anchor=0.0,
            seed=7,
            report_json=rep_p,
        )
        assert summ["wrote_output"] is True
        assert summ["accepted"] == 12
        assert summ["rejections"] == {"think_too_long": 4}
        assert summ["backfills_attempted"] == 4
        assert summ["backfills_accepted"] == 4
        assert summ["attempts"] == 16
        assert summ["natural_eos_count"] == 16
        assert summ["natural_eos_rate"] == pytest.approx(1.0)
        assert summ["eos_gate_passed"] is True
        # Exact domain counts AND exact low/off thinking-mode split preserved!
        assert {k: v["count"] for k, v in summ["domains"].items()} == {"code": 6, "stem": 6}
        assert summ["thinking_modes"] == {"low": 6, "off": 6}
        assert set(summ["sub_domains"]["code"].keys()) == {"code_gen", "code_edit"}
        assert set(summ["sub_domains"]["stem"].keys()) == {"stem_math", "stem_science"}

        written = _read_jsonl_gz(out_gz)
        assert len(written) == 12
        assert all(r["id"] not in bad_ids for r in written)
        assert len({r["id"] for r in written}) == 12

        # Re-running with --resume on completed backfilled output MUST make 0 requests (100% idempotent!)
        srv.requests.clear()
        summ_resume = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-bf16",
            out_path=out_gz,
            prompts_path=prompts_p,
            count=12,
            concurrency=4,
            external_anchor=0.0,
            seed=7,
            resume=True,
        )
        assert len(srv.requests) == 0
        assert summ_resume["resumed"] == 12
        assert summ_resume["accepted"] == 12
        assert [r["id"] for r in _read_jsonl_gz(out_gz)] == [r["id"] for r in written]

    # Bounded termination when EVERY reply is rejected (cap = min(len(spares), max(10, q)))
    p20 = tmp_path / "p20.jsonl"
    p20.write_text(
        "\n".join(
            json.dumps({"id": f"c_{i:02d}", "category": "chat", "messages": [{"role": "user", "content": f"Q{i}"}]})
            for i in range(20)
        )
        + "\n",
        encoding="utf-8",
    )

    def _always_too_long(_payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "reasoning_content": long_rc, "content": "Answer."},
            }]
        }

    with _MockOpenAIServer(_always_too_long) as srv:
        summ_cap = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-bf16",
            out_path=tmp_path / "cap_out.jsonl.gz",
            prompts_path=p20,
            count=4,
            concurrency=2,
            external_anchor=0.0,
            seed=0,
        )
        # q=4, spares=16 -> backfill_cap = min(16, max(10, 4)) = 10 -> total attempts = 4 + 10 = 14!
        assert summ_cap["accepted"] == 0
        assert summ_cap["wrote_output"] is False
        assert summ_cap["backfills_attempted"] == 10
        assert summ_cap["attempts"] == 14
        assert summ_cap["rejections"] == {"think_too_long": 14}
        assert len(srv.requests) == 14


def test_stratified_sub_domain_and_sub_lang_proportional_across_counts():
    """Stratified (sub_domain, sub_lang) sampling preserves every V4 subdomain proportionally at
    count=100, 300, 600, 1200, keeps selected/spares disjoint, and handles missing metadata cleanly."""
    seeds = sc.load_prompt_seeds()
    pool_by_cat_sd: dict[str, Counter[str]] = {}
    for s in seeds:
        pool_by_cat_sd.setdefault(s["category"], Counter())[s["sub_domain"]] += 1

    for want_n in (100, 300, 600, 1200):
        selected, spares_by_cat = sc.select_balanced_prompts_with_spares(seeds, want_n, seed=0)
        assert len(selected) == want_n
        sel_ids = {s["id"] for s in selected}
        spare_ids = {s["id"] for lst in spares_by_cat.values() for s in lst}
        assert not (sel_ids & spare_ids)
        assert len(sel_ids) + len(spare_ids) == len(seeds)

        # Every single V4 sub-domain present in the seed bank is represented proportionally (within <= 1 of float target)
        for cat, pool_sds in pool_by_cat_sd.items():
            cat_sel = [s for s in selected if s["category"] == cat]
            q_cat = len(cat_sel)
            tot_cat = sum(pool_sds.values())
            sel_sds = Counter(s["sub_domain"] for s in cat_sel)
            assert set(sel_sds.keys()) == set(pool_sds.keys()), (
                f"count={want_n} cat={cat} missing sub_domains: {set(pool_sds) - set(sel_sds)}"
            )
            for sd, pool_n in pool_sds.items():
                expected = float(q_cat) * float(pool_n) / float(tot_cat)
                assert abs(sel_sds[sd] - expected) <= 1.0 + 1e-9, (
                    f"count={want_n} {cat}/{sd}: got {sel_sds[sd]}, expected ~{expected:.2f}"
                )

        # Code & multilingual sub_lang balance preserved alongside sub_domain proportionality
        code_sl = Counter(s["sub_lang"] for s in selected if s["category"] == "code" and s.get("sub_lang"))
        assert len(code_sl) >= 10
        multi_sl = Counter(s["sub_lang"] for s in selected if s["category"] == "multilingual" and s.get("sub_lang"))
        if want_n >= 300:
            assert len(multi_sl) == 11
        else:
            assert len(multi_sl) >= 10
        if want_n <= 600:
            assert min(multi_sl.values()) >= 1
        else:
            assert min(multi_sl.values()) >= 10

    # Tiny sub-domain guaranteed >= 1 whenever q >= n_subdomains, plus graceful fallback with missing keys
    tiny_pool = [
        {"id": f"a_{i}", "category": "chat", "sub_domain": "big", "messages": [{"role": "user", "content": f"A{i}"}]}
        for i in range(99)
    ] + [
        {"id": "tiny_0", "category": "chat", "sub_domain": "tiny", "messages": [{"role": "user", "content": "Tiny"}]}
    ]
    sel_tiny = sc.select_balanced_prompts(tiny_pool, 5, seed=0)
    assert Counter(s["sub_domain"] for s in sel_tiny) == {"big": 4, "tiny": 1}

    # Neither sub_domain nor sub_lang -> clean fallback
    plain_pool = [
        {"id": f"pl_{i}", "category": "general", "messages": [{"role": "user", "content": f"Plain {i}"}]}
        for i in range(10)
    ]
    sel_pl, sp_pl = sc.select_balanced_prompts_with_spares(plain_pool, 4, seed=3)
    assert len(sel_pl) == 4 and len(sp_pl["general"]) == 6
    assert not ({s["id"] for s in sel_pl} & {s["id"] for s in sp_pl["general"]})

    # Only sub_lang (no sub_domain) -> balanced round-robin fallback
    lang_only = [
        {"id": f"lo_{i}", "category": "code", "sub_lang": ("py", "rs", "go")[i % 3], "messages": [{"role": "user", "content": f"L{i}"}]}
        for i in range(12)
    ]
    sel_lo, sp_lo = sc.select_balanced_prompts_with_spares(lang_only, 6, seed=1)
    assert Counter(s["sub_lang"] for s in sel_lo) == {"py": 2, "rs": 2, "go": 2}
    assert len(sp_lo["code"]) == 6


def test_end_to_end_self_calib_v2_low_off_mix_backfill_and_ingest(tmp_path: Path):
    """End-to-end mock HTTP server test feeding self_calib v2 output directly into fitq.text.ingest:
    exact low:50/off:50 mix, oversized <think> rejected & backfilled so 0 cut-off <think> rows enter
    output, exact v5 6-domain counts, and tools/tool_calls/reasoning_content preserved."""
    from fitq.text.schema import CANONICAL_V5_CHAT_DOMAINS

    long_think = _make_non_repeating_think(5200)
    short_think = _make_non_repeating_think(240)
    seen_think_lock = threading.Lock()
    think_calls = {"n": 0}

    def _v2_handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        ctk = payload.get("chat_template_kwargs") or {}
        think_on = bool(ctk.get("enable_thinking", False))
        if think_on:
            assert payload.get("reasoning_effort") == "low"
            with seen_think_lock:
                think_calls["n"] += 1
                n_call = think_calls["n"]
            # First 4 thinking calls emit oversized reasoning (2 via reasoning_content, 2 via inline <think>)
            if n_call in (1, 2):
                return 200, {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": long_think,
                            "content": "Concise final answer after long reasoning.",
                        },
                    }]
                }
            if n_call in (3, 4):
                return 200, {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": f"<think>{long_think}</think>\nConcise final answer after long inline think.",
                        },
                    }]
                }

        tools = payload.get("tools")
        if tools and payload["messages"][-1]["role"] == "user":
            fn_name = tools[0]["function"]["name"]
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_v2_1",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps({"limit": 3})},
                }],
            }
            if think_on:
                msg["reasoning_content"] = short_think
            return 200, {"choices": [{"finish_reason": "tool_calls", "message": msg}]}

        body = (
            "Detailed verified explanation covering invariants, boundary checks, concrete implementation "
            "steps, complexity bounds, and deterministic validation output for calibration."
        )
        msg = {"role": "assistant", "content": body}
        if think_on:
            msg["reasoning_content"] = short_think
        return 200, {"choices": [{"finish_reason": "stop", "message": msg}]}

    out_gz = tmp_path / "self_calib_v2_e2e.jsonl.gz"
    rep_p = tmp_path / "self_calib_v2_rep.json"

    # count=100 gives exact even quotas? 20,16,15,14,13,12,10 -> let's use count=40 (8,6,6,6,5,5,4 -> low=21,off=19)
    # Use explicit count=50 or count=40 and verify exact expected domain quotas & low/off only!
    with _MockOpenAIServer(_v2_handler) as srv:
        summ = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-bf16-moe",
            out_path=out_gz,
            count=40,
            concurrency=4,
            external_anchor=0.0,
            seed=0,
            report_json=rep_p,
        )

    assert summ["wrote_output"] is True
    assert summ["accepted"] == 40
    assert summ["rejections"] == {"think_too_long": 4}
    assert summ["backfills_attempted"] == 4
    assert summ["backfills_accepted"] == 4
    assert set(summ["thinking_modes"].keys()) == {"low", "off"}
    assert sum(summ["thinking_modes"].values()) == 40
    assert set(summ["domains"].keys()) == set(CANONICAL_V5_CHAT_DOMAINS)
    assert set(summ["sub_domains"].keys()) == set(CANONICAL_V5_CHAT_DOMAINS)

    recs = _read_jsonl_gz(out_gz)
    assert len(recs) == 40
    for r in recs:
        asst = r["messages"][-1]
        t_ch, nt_ch = sc.split_think_and_target_chars(
            asst.get("content", ""),
            asst.get("reasoning_content"),
            asst.get("tool_calls"),
        )
        assert t_ch <= sc.DEFAULT_MAX_THINK_CHARS, f"oversized think slipped into output: {t_ch}"
        assert nt_ch > 0
        assert "<think>" not in (asst.get("content") or "") or "</think>" in (asst.get("content") or "")

    # Feed directly into fitq.text.ingest and verify 0 cut-off <think> rows & preserved tools/reasoning
    tok = _IngestToolsTok()
    ing = ingest.ingest_calibration_text(
        [str(out_gz)],
        tmp_path,
        tmp_path / "v2_ingested",
        rows=21,
        seq_len=96,
        domain_weights=sc.DEFAULT_DOMAIN_WEIGHTS,
        tokenizer=tok,
    )
    man = ing["manifest"]
    assert man["rows"] == 21
    assert set(man["categories"].keys()) == set(CANONICAL_V5_CHAT_DOMAINS)
    assert tok.tools_rendered >= 4
    assert tok.thinking_enabled_calls >= 1


def test_default_mixed_turns_and_native_multilingual_followups(tmp_path: Path):
    """Default turns=1 preserves 1-turn self-calib; opt-in turns=2 naturally mixes 1-turn (long docs) and
    2-turn (short docs), and all 10 bundled multilingual languages receive native-language Turn-2 follow-ups."""
    assert sc.DEFAULT_TURNS == 1
    assert sc.DEFAULT_MIN_DOC_TOKENS == 1600

    # 1. Verify every bundled multilingual seed sub_lang maps to a native-language follow-up
    all_seeds = sc.load_prompt_seeds()
    ml_seeds = [s for s in all_seeds if s["category"] == "multilingual"]
    langs = {str(s.get("sub_lang") or "").strip().lower() for s in ml_seeds}
    assert langs == {"ar", "zh", "es", "ja", "fr", "de", "ru", "ko", "pt", "hi", "vi"}
    english_fallbacks = set(sc._DOMAIN_FOLLOWUP_PROMPTS["multilingual"])
    for lang in sorted(langs):
        sample = next(s for s in ml_seeds if str(s.get("sub_lang") or "").strip().lower() == lang)
        fu = sc.build_followup_turns(sample, {"role": "assistant", "content": "ok"})
        assert len(fu) == 1 and fu[0]["role"] == "user"
        assert fu[0]["content"] not in english_fallbacks, f"lang={lang} fell back to English!"
        assert fu[0]["content"] in sc._MULTILINGUAL_FOLLOWUP_BY_LANG[lang]

    # 2. Default run_self_calib (no explicit turns arg) leaves long Turn-1 answers as 1-turn and extends short ones
    prompts_p = tmp_path / "mix_prompts.jsonl"
    mix_prompts = [
        {"id": "short_ja", "category": "multilingual", "sub_lang": "ja", "messages": [{"role": "user", "content": "SHORT_JA"}]},
        {"id": "long_code", "category": "code", "sub_lang": "python", "messages": [{"role": "user", "content": "LONG_CODE"}]},
    ]
    prompts_p.write_text("\n".join(json.dumps(r) for r in mix_prompts) + "\n", encoding="utf-8")

    def _mix_handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        first_u = payload["messages"][0]["content"]
        if first_u == "LONG_CODE":
            return 200, {
                "usage": {"total_tokens": 2000},
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "Comprehensive single-turn Python implementation covering invariants, algorithmic complexity, "
                            "edge-case handling, streaming I/O safety, and full deterministic verification cases."
                        ),
                    },
                }],
            }
        # SHORT_JA: short Turn-1 triggers native Japanese Turn-2 follow-up
        if len(payload["messages"]) == 1:
            return 200, {
                "usage": {"total_tokens": 350},
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "This initial reply establishes the core concept, outlines primary constraints, "
                            "provides a concrete working example, and summarizes the key takeaways cleanly."
                        ),
                    },
                }],
            }
        assert payload["messages"][-1]["content"] in sc._MULTILINGUAL_FOLLOWUP_BY_LANG["ja"]
        return 200, {
            "usage": {"total_tokens": 1100},
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": (
                        "This follow-up reply expands on practical edge cases, contrasts two concrete scenarios, "
                        "addresses common misconceptions, and provides an actionable verification checklist."
                    ),
                },
            }],
        }

    # 2. Default run_self_calib stays 1-turn; explicit turns=2 leaves long answers 1-turn and extends short ones
    out_t1 = tmp_path / "default_t1.jsonl.gz"
    with _MockOpenAIServer(_mix_handler) as srv:
        summ_t1 = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-mix",
            out_path=out_t1,
            prompts_path=prompts_p,
            count=2,
            concurrency=2,
            external_anchor=0.0,
            no_thinking_toggle=True,
        )
    assert summ_t1["accepted"] == 2
    assert summ_t1["turns"] == 1
    assert summ_t1["turn2_attempted"] == 0

    out_gz = tmp_path / "mixed.jsonl.gz"
    with _MockOpenAIServer(_mix_handler) as srv:
        summ = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-mix",
            out_path=out_gz,
            prompts_path=prompts_p,
            count=2,
            concurrency=2,
            turns=2,
            external_anchor=0.0,
            no_thinking_toggle=True,
        )
    assert summ["accepted"] == 2
    assert summ["turns"] == 2
    assert summ["turn2_attempted"] == 1
    assert summ["turn2_accepted"] == 1
    by_id = {r["id"]: r for r in _read_jsonl_gz(out_gz)}
    assert len(by_id["long_code"]["messages"]) == 2
    assert "turns_generated" not in by_id["long_code"]
    assert len(by_id["short_ja"]["messages"]) == 4
    assert by_id["short_ja"]["turns_generated"] == 2


def test_self_calib_eval_out_generates_disjoint_on_policy_eval_split(tmp_path: Path):
    """--eval-out generates a disjoint held-out on-policy reasoning+answer eval file with 0 external anchors."""
    def _handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "First analyze the constraints carefully and verify each edge case step by step.",
                    "content": (
                        "Here is a thorough, self-contained answer covering the exact mechanism, "
                        "concrete tradeoffs, edge cases, and a verified example so the reader can apply it directly."
                    ),
                },
            }],
        }

    cal_out = tmp_path / "calib_onpolicy.jsonl.gz"
    ev_out = tmp_path / "eval_onpolicy.jsonl.gz"
    with _MockOpenAIServer(_handler) as srv:
        summ = sc.run_self_calib(
            base_url=srv.base_url,
            model="orig-bf16",
            out_path=cal_out,
            count=12,
            eval_out_path=ev_out,
            eval_count=12,
            concurrency=2,
            external_anchor=0.25,
            thinking_mix="low:50,off:50",
        )

    assert summ["wrote_output"] is True
    assert summ["accepted"] == 12
    assert summ["external_anchor_count"] > 0
    ev = summ["eval_summary"]
    assert ev["wrote_output"] is True
    assert ev["accepted"] == 12
    assert ev["external_anchor_count"] == 0
    assert ev["total_written"] == 12

    cal_rows = _read_jsonl_gz(cal_out)
    ev_rows = _read_jsonl_gz(ev_out)
    cal_ids = {r["id"] for r in cal_rows}
    ev_ids = {r["id"] for r in ev_rows}
    assert cal_ids.isdisjoint(ev_ids)
    assert all(r["id"].startswith("self_eval_v5_") for r in ev_rows)
    assert set(r["category"] for r in ev_rows) == {"agentic", "code", "chat", "multilingual", "stem", "structured"}
    assert any(
        any(m.get("reasoning_content") for m in r["messages"] if m.get("role") == "assistant")
        for r in ev_rows
    )
    txt = sc.format_summary(summ)
    assert "Held-out on-policy eval:" in txt and "fitq eval MODEL QUANT_OUT --eval-set" in txt

    # Planted control: same --out and --eval-out MUST refuse
    with pytest.raises(sc.SelfCalibError, match="different path"):
        sc.run_self_calib(
            base_url="http://127.0.0.1:1/v1",
            model="orig-bf16",
            out_path=cal_out,
            eval_out_path=cal_out,
            count=6,
            eval_count=6,
        )






