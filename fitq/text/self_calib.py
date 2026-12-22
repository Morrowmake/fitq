# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""On-policy self-calibration text generator (``fitq self-calib``).

Generates model-matched calibration corpora against any OpenAI-compatible
``/v1/chat/completions`` server, enforcing quality and diversity gates:

  - Balanced v5 6-domain interactive prompt mix (equal weight across agentic,
    code, chat, multilingual, stem, structured — with long-context prompts
    folded into their natural domains and raw_anchor supplied by external
    anchor blending) from bundled leak-disjoint v5 prompt seeds or a custom
    JSONL/JSONL.GZ prompt file.
  - Optional held-out on-policy evaluation generation (``--eval-out``) drawn
    from the disjoint ``self_eval_v5`` split (0 overlap with calib seeds and
    0 external anchors) for scoring the model's own reasoning + answers.
  - Native OpenAI ``tools`` schema forwarding and full preservation of
    ``reasoning_content``, ``tool_calls``, ``tools``, ``category``,
    ``sub_domain``, ``sub_lang``, ``thinking_mode``, and ``finish_reason``.
  - Configurable reasoning-effort / thinking-mode mix (default ``0,0,50,50`` =
    ``low:50,off:50``; also supports ``10,15,25,50`` or ``on:50,off:50``) with
    ``--no-thinking-toggle`` for single-mode models.
  - Automatic rejection of truncated replies (``finish_reason == "length"``),
    oversized reasoning traces (``--max-think-chars``, default ``4800``; ``0``
    disables), empty final answers, and runaway repetition loops (16-word /
    64-char trailing n-gram checks), with spare-seed backfill per domain and a
    95% natural-EOS quality gate.
  - Per-domain non-``<think>`` target-content share reporting (warning if
    ``code``, ``tools``, ``multilingual``, or ``structured`` drops below 40%).
  - Optional external-anchor blending (default 20% diverse non-thinking
    documents from the bundled default calibration corpus) to prevent
    external-text drift.
  - Durable fsync checkpointing and idempotent ``--resume`` by prompt ID.

Output ``.jsonl.gz`` plugs directly into ``fitq convert MODEL OUT --bpw 3.5 --calib <out>``.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import warnings
import time
from typing import Any
import urllib.error
import urllib.request

from fitq.convert.runtime.atomic import atomic_write_json
from fitq.text.ingest import (
    DEFAULT_CALIB_DOMAIN_WEIGHTS,
    DEFAULT_CALIB_PATH,
    _extract_message_content,
    _extract_reasoning_text,
    _extract_record_tools,
    _has_reasoning_trace,
)
from fitq.text.schema import (
    CANONICAL_V4_DOMAINS,
    CANONICAL_V5_DOMAINS,
    DEFAULT_THINK_BLOCK_RE as _THINK_BLOCK_RE,
    DEFAULT_UNCLOSED_THINK_RE as _UNCLOSED_THINK_RE,
    DEFAULT_V5_CHAT_DOMAIN_WEIGHTS,
    NON_THINK_FLOOR_DOMAINS,
    allocate_counts as _schema_allocate_counts,
    compile_think_patterns as _compile_think_patterns,
    default_calib_domain_weights_for,
    iter_jsonl_objects,
    open_text_maybe_gz as _open_text_auto,
)

DEFAULT_SEEDS_PATH = Path(__file__).resolve().parent / "self_calib_seeds.jsonl.gz"
DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_V5_CHAT_DOMAIN_WEIGHTS)
PRESET_COUNTS: dict[str, int] = {
    "fast": 300,
    "standard": 600,
    "large": 1200,
}
_PRESET_ALIASES: dict[str, str] = {
    "max": "standard",
    "moe": "large",
}
DEFAULT_PRESET = "standard"
DEFAULT_COUNT = PRESET_COUNTS[DEFAULT_PRESET]
DEFAULT_EVAL_COUNT = 180
DEFAULT_CONCURRENCY = 8
DEFAULT_MAX_TOKENS = 16384
DEFAULT_MAX_THINK_CHARS = 4800
DEFAULT_MIN_ANSWER_TOKENS = 32
DEFAULT_TURNS = 1
DEFAULT_MIN_DOC_TOKENS = 1600
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_THINKING_MIX = "0,0,50,50"
DEFAULT_EXTERNAL_ANCHOR = 0.35
_NO_THINK_DOMAINS = frozenset({"multilingual", "prose", "raw_anchor"})
_CANONICAL_INTERLEAVE_DOMAINS: tuple[str, ...] = tuple(
    dict.fromkeys((*CANONICAL_V4_DOMAINS, *CANONICAL_V5_DOMAINS, "tools", "math"))
)
_CHAT_GENERAL_MAX_THINK_SHARE = 0.15

NATURAL_EOS_FLOOR = 0.95
NON_THINK_FLOOR_RATIO = 0.40

NATURAL_EOS_REASONS = frozenset({"stop", "tool_calls", "function_call", "end_turn", "eos"})
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})
MULTITURN_ELIGIBLE_DOMAINS = frozenset({"agentic", "tools", "chat", "code", "structured", "stem", "math", "multilingual"})

_DOMAIN_FOLLOWUP_PROMPTS: dict[str, tuple[str, ...]] = {
    "code": (
        "Walk through the edge cases, failure modes, and time/space complexity of your solution, then add unit tests covering boundary inputs.",
        "Review your implementation for production robustness: handle malformed or extreme inputs explicitly and show worked input/output examples.",
        "Refactor the core logic for clarity and maintainability without changing behavior, then explain what changed and why.",
        "How would this behave under high concurrency or very large inputs? Identify bottlenecks and show an optimized variant.",
        "Write a concise debugging guide for the three most likely bugs a caller could introduce when integrating this code.",
        "Compare this approach against one alternative design, explaining the trade-offs and when you would switch.",
        "Add strict input validation and typed error handling, then show example tests verifying both success and error paths.",
        "Trace your code step-by-step on a tricky non-trivial example and verify every intermediate state.",
    ),
    "structured": (
        "Validate this structured output against strict edge cases (missing optional fields, nulls, escaping, boundary types) and add a second valid record.",
        "Extend the structured output with explicit status/error handling fields and a contrasting realistic example explaining each rule.",
        "Show one subtly invalid version of this structure, explain why it violates the schema, and provide the corrected version.",
        "Convert the same payload into a stricter normalized representation (consistent types, explicit units/defaults) and document each constraint.",
        "Add a second example representing an unusual corner case and verify both examples against a concise validation checklist.",
        "Write a compact query or transformation over this structure that extracts summary fields and handles missing entries safely.",
        "Compare two schema design choices here (strict vs extensible fields) and show how versioning should be represented.",
        "Audit the output for ambiguity, precision loss, or quoting/delimiter traps, then tighten any weak fields.",
    ),
    "agentic": (
        "Verify the key assumptions behind that answer: outline concrete verification checks, a rollback plan if a tool returns stale data, and an operator summary.",
        "Detail what follow-up diagnostic checks and recovery actions to take if the primary dependency degrades or times out.",
        "Suppose the first check returns an unexpected partial error — walk through your exact branching decision tree and next actions.",
        "List the minimum permissions, preconditions, and idempotency checks needed before executing those steps safely in production.",
        "Summarize what telemetry or logs would prove the action succeeded versus silently failed, and how to detect drift.",
        "Propose a dry-run validation plan that tests the workflow end-to-end without mutating live state.",
        "Identify the highest-risk step in your plan, explain how it could fail, and add an explicit safeguard.",
        "Rewrite the operational handoff as a concise runbook with clear stop conditions and escalation triggers.",
    ),
    "chat": (
        "Go deeper on the practical trade-offs and edge cases involved, illustrate with two concrete examples, and close with an actionable checklist.",
        "Address the strongest counterarguments and common pitfalls with this approach, then give a clear step-by-step guide.",
        "How would your recommendation change for a beginner versus an experienced practitioner? Contrast both briefly.",
        "Give a realistic scenario where this advice would backfire and explain how to recognize it early.",
        "Distill the core principles into a short decision framework someone can apply under time pressure.",
        "Compare two concrete real-world cases where different choices make sense, highlighting the decisive factors.",
        "What misconceptions do people most often have about this topic, and how would you correct each one clearly?",
        "Turn the main takeaways into a practical one-week plan with measurable checkpoints.",
    ),
    "stem": (
        "Double-check the derivation using an independent method or limiting-case sanity check, and verify all units/dimensions.",
        "Test your result on two concrete numerical boundary cases and explain what happens at the extremes.",
        "What assumptions were required for this derivation to hold, and how does the conclusion change when one assumption is relaxed?",
        "Provide a clear physical or geometric intuition for why the result takes this form, plus one related follow-up problem with its solution.",
        "Check for subtle sign, domain, or convergence pitfalls in the proof and tighten any hand-waved step.",
        "Generalize the problem by one degree (or parameter) and derive how the answer scales.",
        "Walk through a common mistake students make on this type of problem and prove why that shortcut fails.",
        "Summarize the key theorem/principle used and apply it to a fresh analogous example.",
    ),
    "multilingual": (
        "Reply in the exact same language as your previous answer: expand on the nuances, give two concrete examples, and summarize the key points.",
        "Reply in the exact same language as your previous answer: address likely counterarguments or exceptions and provide practical guidance.",
        "Reply in the exact same language as your previous answer: illustrate the idea with a realistic dialogue or everyday scenario.",
        "Reply in the exact same language as your previous answer: explain common misunderstandings and clarify each one concisely.",
        "Reply in the exact same language as your previous answer: compare two contrasting perspectives and conclude with a balanced takeaway.",
        "Reply in the exact same language as your previous answer: rewrite the main explanation for a non-specialist audience with clear analogies.",
        "Reply in the exact same language as your previous answer: outline step-by-step next actions and potential pitfalls to avoid.",
        "Reply in the exact same language as your previous answer: provide a deeper historical or cultural context relevant to the topic.",
    ),
}

_MULTILINGUAL_FOLLOWUP_BY_LANG: dict[str, tuple[str, ...]] = {
    "ar": (
        "توسّع في التفاصيل العملية والاستثناءات المحتملة مع مثالين واقعيين وملخص واضح للنقاط الأساسية.",
        "ناقش أبرز الاعتراضات الشائعة على هذا الطرح وقدّم خطوات عملية لتطبيقه بدقة.",
        "اشرح المفاهيم الخاطئة الأكثر شيوعاً حول هذا الموضوع وصحّح كل منها بأسلوب مبسّط.",
        "قارن بين زاويتين مختلفتين لهذه المسألة ثم اختم بخلاصة متوازنة وعملية.",
    ),
    "zh": (
        "请进一步分析其中的实际权衡和边界情况，结合两个具体例子说明，并给出简洁的行动清单。",
        "请针对这一方案最常见的反驳意见和误区逐一回应，并给出可落地的分步建议。",
        "请用通俗易懂的语言和生活化类比重新阐释核心观点，并说明不同场景下的适用条件。",
        "请对比两种不同的处理思路，分析各自优缺点，并总结做出选择的关键依据。",
    ),
    "es": (
        "Profundiza en las ventajas, desventajas y casos límite prácticos, incluye dos ejemplos concretos y cierra con una lista de verificación.",
        "Responde a las objeciones y errores más comunes sobre este enfoque y ofrece una guía clara paso a paso.",
        "Explica los malentendidos más frecuentes sobre este tema y aclara cada uno con ejemplos cotidianos.",
        "Compara dos perspectivas distintas sobre esta cuestión y concluye con una recomendación equilibrada.",
    ),
    "ja": (
        "実用上のトレードオフや例外ケースをさらに掘り下げ、具体例を二つ挙げて要点を簡潔にまとめてください。",
        "このアプローチに対する代表的な反論や陥りやすい落とし穴を取り上げ、実践的な手順を示してください。",
        "専門外の読者にも伝わるように身近な例えを使って説明し直し、注意すべきポイントを整理してください。",
        "対照的な二つの視点を比較し、状況に応じた判断基準とバランスの取れた結論を述べてください。",
    ),
    "fr": (
        "Approfondis les compromis pratiques et les cas limites avec deux exemples concrets, puis résume les points clés en une liste d'actions.",
        "Réponds aux principales objections et erreurs courantes concernant cette approche, puis propose un guide clair étape par étape.",
        "Clarifie les idées reçues les plus fréquentes sur ce sujet en illustrant chaque point par un exemple simple.",
        "Compare deux points de vue contrastés sur cette question et conclus par une synthèse équilibrée.",
    ),
    "de": (
        "Geh näher auf praktische Zielkonflikte und Grenzfälle ein, nenne zwei konkrete Beispiele und schließe mit einer kompakten Checkliste ab.",
        "Gehe auf die häufigsten Gegenargumente und typischen Stolpersteine ein und skizziere einen klaren Schritt-für-Schritt-Plan.",
        "Erkläre die verbreitetsten Missverständnisse zu diesem Thema und stelle jedes kurz und verständlich richtig.",
        "Vergleiche zwei unterschiedliche Perspektiven auf diese Frage und fasse die wichtigsten Entscheidungskriterien zusammen.",
    ),
    "ru": (
        "Разбери подробнее практические компромиссы и пограничные случаи, приведи два конкретных примера и заверши кратким чек-листом.",
        "Ответь на основные возражения и типичные ошибки при таком подходе, а затем дай понятный пошаговый план.",
        "Объясни самые распространённые заблуждения по этой теме и кратко проясни каждое на понятных примерах.",
        "Сравни две разные точки зрения на этот вопрос и сформулируй взвешенный практический вывод.",
    ),
    "ko": (
        "실무에서의 장단점과 예외 상황을 더 깊이 설명하고, 구체적인 사례 두 가지와 핵심 체크리스트로 정리해 주세요.",
        "이 접근법에 대한 대표적인 반론과 흔한 실수를 짚어 보고, 단계별 실행 가이드를 제시해 주세요.",
        "이 주제에 대해 자주 생기는 오해를 정리하고, 비전문가도 이해하기 쉬운 비유로 각각 바로잡아 주세요.",
        "서로 다른 두 가지 관점을 비교한 뒤, 상황에 따라 선택할 기준과 균형 잡힌 결론을 제시해 주세요.",
    ),
    "pt": (
        "Aprofunde os trade-offs práticos e casos extremos com dois exemplos concretos e finalize com uma lista de verificação objetiva.",
        "Aborde as objeções e armadilhas mais comuns dessa abordagem e apresente um guia claro passo a passo.",
        "Esclareça os equívocos mais frequentes sobre esse tema usando analogias simples do dia a dia.",
        "Compare duas perspectivas contrastantes sobre a questão e conclua com critérios práticos de decisão.",
    ),
    "hi": (
        "इसके व्यावहारिक फायदे-नुकसान और सीमांत स्थितियों को विस्तार से समझाइए, दो ठोस उदाहरण दीजिए और मुख्य बिंदुओं की संक्षिप्त सूची बनाइए।",
        "इस दृष्टिकोण पर उठने वाली प्रमुख आपत्तियों और आम गलतियों का उत्तर दीजिए तथा चरण-दर-चरण व्यावहारिक मार्गदर्शन प्रस्तुत कीजिए।",
        "इस विषय से जुड़ी सबसे आम गलतफहमियों को सरल भाषा और रोज़मर्रा के उदाहरणों के साथ स्पष्ट कीजिए।",
        "इस मुद्दे पर दो भिन्न दृष्टिकोणों की तुलना कीजिए और संतुलित, व्यावहारिक निष्कर्ष प्रस्तुत कीजिए।",
    ),
    "vi": (
        "Hãy phân tích sâu hơn các đánh đổi thực tế và trường hợp biên, nêu hai ví dụ cụ thể rồi tóm tắt các điểm chính thành danh sách ngắn gọn.",
        "Hãy phản hồi những ý kiến phản biện và lỗi thường gặp nhất đối với cách tiếp cận này, kèm hướng dẫn thực hiện từng bước.",
        "Hãy giải thích những hiểu lầm phổ biến nhất về chủ đề này bằng ngôn ngữ dễ hiểu và ví dụ đời thực.",
        "Hãy so sánh hai góc nhìn trái chiều về vấn đề này và rút ra kết luận thực tế, cân bằng.",
    ),
}

_MODE_ALIASES = {
    "max": "max",
    "high": "max",
    "xhigh": "max",
    "med": "med",
    "medium": "med",
    "mid": "med",
    "low": "low",
    "off": "off",
    "none": "off",
    "disabled": "off",
    "on": "on",
    "enabled": "on",
}
_REASONING_EFFORT_MAP = {
    "max": "high",
    "med": "medium",
    "low": "low",
}
_CANONICAL_MODE_ORDER = ("max", "med", "low", "on", "off")


class SelfCalibError(ValueError):
    """Hard refusal error for invalid configuration, inputs, or quality gates."""


def resolve_prompt_count(
    *,
    preset: str | None = None,
    count: int | None = None,
) -> tuple[int, str | None]:
    """Resolve ``(--preset, --count)`` into ``(prompt_count, resolved_preset_or_None)``.

    Refuses combining both ``--preset`` and ``--count`` explicitly. When neither is supplied,
    defaults to ``--preset standard`` (600 prompts). Accepts legacy aliases ``max`` (-> ``standard``)
    and ``moe`` (-> ``large``).
    """
    if preset is not None and count is not None:
        raise SelfCalibError(
            f"cannot combine --preset {preset!r} and --count {count}; "
            "pass either --preset fast|standard|large or an explicit --count N"
        )
    if count is not None:
        if int(count) < 1:
            raise SelfCalibError(f"--count must be >= 1, got {count}")
        return int(count), None
    raw_preset = DEFAULT_PRESET if preset is None else str(preset).strip().lower()
    eff_preset = _PRESET_ALIASES.get(raw_preset, raw_preset)
    if eff_preset not in PRESET_COUNTS:
        valid = ", ".join(PRESET_COUNTS)
        raise SelfCalibError(f"unknown --preset {preset!r} (expected one of: {valid})")
    return PRESET_COUNTS[eff_preset], eff_preset


def _normalize_completions_url(base_url: str) -> str:
    raw = str(base_url).strip().rstrip("/")
    if not raw:
        raise SelfCalibError("--base-url must not be empty")
    if not (raw.startswith("http://") or raw.startswith("https://")):
        raise SelfCalibError(f"--base-url must start with http:// or https://, got {base_url!r}")
    if raw.endswith("/chat/completions"):
        return raw
    return f"{raw}/chat/completions"


def parse_thinking_mix(raw: str) -> dict[str, float]:
    """Parse ``--thinking-mix`` into normalized positive mode weights.

    Accepts either:
      - Positional 4-tuple ``max,med,low,off`` (e.g. ``0,0,50,50`` or ``10,15,25,50``)
      - Named pairs ``mode:weight,...`` or ``mode=weight,...`` (e.g. ``low:50,off:50``, ``on:50,off:50``)
    """
    s = str(raw).strip()
    if not s:
        raise SelfCalibError("--thinking-mix must not be empty")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise SelfCalibError("--thinking-mix must contain at least one entry")

    weights: dict[str, float] = {}
    is_named = any((":" in p or "=" in p) for p in parts)
    if not is_named:
        if len(parts) != 4:
            raise SelfCalibError(
                f"positional --thinking-mix expects 4 values (max,med,low,off), got {len(parts)}: {raw!r}"
            )
        pos_names = ("max", "med", "low", "off")
        for name, token in zip(pos_names, parts):
            try:
                val = float(token)
            except ValueError:
                raise SelfCalibError(f"invalid numeric weight in --thinking-mix: {token!r}") from None
            if not math.isfinite(val) or val < 0.0:
                raise SelfCalibError(f"--thinking-mix weight for {name!r} must be finite and >= 0, got {val}")
            if val > 0.0:
                weights[name] = weights.get(name, 0.0) + val
    else:
        for p in parts:
            if ":" in p:
                k, v = p.split(":", 1)
            elif "=" in p:
                k, v = p.split("=", 1)
            else:
                raise SelfCalibError(f"mixed positional and named entries in --thinking-mix: {raw!r}")
            canon = _MODE_ALIASES.get(k.strip().lower())
            if canon is None:
                raise SelfCalibError(
                    f"unknown thinking mode {k.strip()!r} (expected one of: max, med, low, on, off)"
                )
            try:
                val = float(v.strip())
            except ValueError:
                raise SelfCalibError(f"invalid numeric weight in --thinking-mix entry {p!r}") from None
            if not math.isfinite(val) or val < 0.0:
                raise SelfCalibError(f"--thinking-mix weight for {canon!r} must be finite and >= 0, got {val}")
            if val > 0.0:
                weights[canon] = weights.get(canon, 0.0) + val

    tot = sum(weights.values())
    if tot <= 0.0:
        raise SelfCalibError("--thinking-mix weights must sum to > 0")
    return {k: weights[k] / tot for k in _CANONICAL_MODE_ORDER if k in weights}


def resolve_effort_map(effort_values: Any = None) -> dict[str, str]:
    """Resolve canonical ``{'max', 'med', 'low'}`` -> API ``reasoning_effort`` map.

    Defaults to OpenAI-standard ``{'max': 'high', 'med': 'medium', 'low': 'low'}``. When a model
    spec declares ``xhigh`` and ``high`` without ``medium``, maps ``{'max': 'xhigh', 'med': 'high', 'low': 'low'}``
    so invalid ``'medium'`` is never emitted.
    """
    if effort_values:
        vals = {str(v).strip().lower() for v in effort_values if v is not None}
        if "xhigh" in vals and "high" in vals and "medium" not in vals:
            return {"max": "xhigh", "med": "high", "low": "low"}
    return dict(_REASONING_EFFORT_MAP)


def thinking_request_kwargs(
    mode: str, *, use_toggle: bool = True, send_reasoning_effort: bool = True,
    preserve_thinking: bool | None = None, effort_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build OpenAI request extra fields for a thinking mode."""
    if not use_toggle or mode == "native":
        return {}
    emap = _REASONING_EFFORT_MAP if effort_map is None else effort_map
    pt_extra = {"preserve_thinking": bool(preserve_thinking)} if preserve_thinking is not None else {}
    if mode == "off":
        return {"chat_template_kwargs": {"enable_thinking": False, **pt_extra}}
    if mode == "on":
        return {"chat_template_kwargs": {"enable_thinking": True, **pt_extra}}
    if mode in emap:
        out: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": True, **pt_extra}}
        if send_reasoning_effort:
            out["reasoning_effort"] = emap[mode]
        return out
    raise SelfCalibError(f"unsupported thinking mode: {mode!r}")


def _allocate_counts(avail: dict[str, int], target: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder water-filling integer allocation respecting availability caps."""
    return _schema_allocate_counts(avail, target, weights, strict_missing=False)


def _serialize_openai_tool_calls(tc: list[Any]) -> list[Any]:
    """Preserve OpenAI-compatible ``tool_calls`` objects with JSON-string ``function.arguments``."""
    out: list[Any] = []
    for item in tc:
        if not isinstance(item, dict):
            out.append(item)
            continue
        item_c = dict(item)
        fn = item_c.get("function")
        if isinstance(fn, dict):
            fn_c = dict(fn)
            args = fn_c.get("arguments")
            if isinstance(args, (dict, list)):
                fn_c["arguments"] = json.dumps(args, ensure_ascii=False)
            elif args is not None and not isinstance(args, str):
                fn_c["arguments"] = str(args)
            item_c["function"] = fn_c
        out.append(item_c)
    return out


_SEED_SPLIT_ALIASES: dict[str, frozenset[str]] = {
    "calib": frozenset({"self_calib_v5", "calib", "train"}),
    "eval": frozenset({"self_eval_v5", "eval", "test", "holdout"}),
}


def load_prompt_seeds(
    path: Path | str | None = None,
    *,
    allow_assistant_turns: bool = False,
    split: str = "calib",
) -> list[dict[str, Any]]:
    """Load prompt seed records from a ``.jsonl`` or ``.jsonl.gz`` file.

    When the file contains ``split`` tags (such as the bundled v5 bank's ``self_calib_v5``
    and ``self_eval_v5`` splits), ``split`` selects ``"calib"`` (default), ``"eval"``, or ``"all"``.
    Custom untagged prompt files ignore ``split="calib"``/``"all"`` and load all records.
    Refuses records containing off-policy ``assistant`` turns unless ``allow_assistant_turns=True``
    (in which case a warning is emitted and imported prefix turns are tagged ``unscored_prefix_turns``).
    """
    split_mode = str(split).strip().lower()
    if split_mode not in ("calib", "eval", "all"):
        raise SelfCalibError(f"unsupported seed split {split!r} (expected 'calib', 'eval', or 'all')")
    src = Path(path) if path is not None else DEFAULT_SEEDS_PATH
    if not src.is_file():
        raise SelfCalibError(f"prompt seed file not found: {src}")

    seeds: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    imported_asst_records = 0
    for lineno, obj in iter_jsonl_objects(
        src, strict=True, error_cls=SelfCalibError, io_error_prefix="failed to read prompt seed file",
    ):
        msgs_raw = obj.get("messages")
        messages: list[dict[str, Any]] = []
        if isinstance(msgs_raw, list) and msgs_raw:
            for m in msgs_raw:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "user").strip() or "user"
                content = _extract_message_content(m.get("content"))
                rc_s = _extract_reasoning_text(m)
                tc = m.get("tool_calls")
                has_tc = isinstance(tc, list) and len(tc) > 0
                fc = m.get("function_call")
                has_fc = isinstance(fc, dict) and len(fc) > 0
                if content.strip() or rc_s is not None or has_tc or has_fc:
                    entry: dict[str, Any] = {"role": role, "content": content}
                    if rc_s is not None:
                        entry["reasoning_content"] = rc_s
                    if has_tc:
                        entry["tool_calls"] = _serialize_openai_tool_calls(tc)
                    if has_fc:
                        entry["function_call"] = fc
                    for meta_k in ("tool_call_id", "name"):
                        mv = m.get(meta_k)
                        if isinstance(mv, str) and mv.strip():
                            entry[meta_k] = mv.strip()
                    messages.append(entry)
        else:
            for key in ("prompt", "question", "instruction", "problem", "text"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    inp = obj.get("input")
                    if key == "instruction" and isinstance(inp, str) and inp.strip():
                        val = f"{val.strip()}\n\n{inp.strip()}"
                    messages = [{"role": "user", "content": val.strip()}]
                    break
        if not messages:
            raise SelfCalibError(f"{src}:{lineno}: record has no usable 'messages' or prompt text")
        has_asst_turn = any(str(m.get("role", "")).strip().lower() == "assistant" for m in messages)
        if has_asst_turn:
            if not allow_assistant_turns:
                raise SelfCalibError(
                    f"{src}:{lineno}: prompt seed contains off-policy 'assistant' turn "
                    "(strip assistant turns from seeds or pass allow_assistant_turns=True)"
                )
            imported_asst_records += 1

        raw_id = obj.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            pid = raw_id.strip()
        else:
            pid = f"prompt_{lineno:05d}"
        if pid in seen_ids:
            raise SelfCalibError(f"{src}:{lineno}: duplicate prompt id {pid!r}")
        seen_ids.add(pid)

        cat = str(obj.get("category") or obj.get("kind") or "general").strip() or "general"
        rec: dict[str, Any] = {
            "id": pid,
            "category": cat,
            "messages": messages,
        }
        for meta_k in ("split", "sub_domain", "sub_lang", "sub_type", "turn_pattern"):
            mv = obj.get(meta_k)
            if isinstance(mv, str) and mv.strip():
                rec[meta_k] = mv.strip()
        tools = _extract_record_tools(obj)
        if tools:
            rec["tools"] = tools
        if has_asst_turn:
            rec["unscored_prefix_turns"] = len(messages)
        seeds.append(rec)

    if not seeds:
        raise SelfCalibError(f"{src}: prompt seed file contains 0 records")
    if split_mode != "all":
        has_split_tags = any("split" in r for r in seeds)
        if has_split_tags:
            allowed_tags = _SEED_SPLIT_ALIASES[split_mode]
            seeds = [r for r in seeds if str(r.get("split", "")).strip().lower() in allowed_tags]
            if not seeds:
                raise SelfCalibError(f"{src}: prompt seed file contains 0 records for split={split_mode!r}")
        elif split_mode == "eval":
            raise SelfCalibError(
                f"{src}: requested split='eval' but prompt file has no split tags; "
                "use the bundled v5 seed bank or tag eval rows with split='eval'"
            )
    if imported_asst_records > 0:
        warnings.warn(
            f"{src}: {imported_asst_records} prompt seed(s) contain imported assistant turns; "
            "they will be marked unscored in kl_mask.",
            UserWarning,
            stacklevel=2,
        )
    return seeds


def _allocate_sub_domain_quotas(sd_avail: dict[str, int], k: int) -> dict[str, int]:
    """Allocate ``k`` prompts proportionally across sub-domains via largest-remainder.

    Guarantees at least 1 prompt per non-empty sub-domain whenever ``k >= len(non_empty)``.
    """
    non_empty = {sd: n for sd, n in sd_avail.items() if n > 0}
    if k <= 0 or not non_empty:
        return {sd: 0 for sd in sd_avail}
    tot = sum(non_empty.values())
    target = min(int(k), tot)
    weights = {sd: float(n) / float(tot) for sd, n in non_empty.items()}
    quotas = _allocate_counts(non_empty, target, weights)
    if target >= len(non_empty):
        zeros = [sd for sd in sorted(non_empty) if quotas.get(sd, 0) == 0]
        for z in zeros:
            donors = [sd for sd, q in quotas.items() if q > 1]
            if not donors:
                break
            donor = max(donors, key=lambda sd: (float(quotas[sd]) - float(target) * weights[sd], quotas[sd], sd))
            quotas[donor] -= 1
            quotas[z] = 1
    return {sd: quotas.get(sd, 0) for sd in sd_avail}


def _interleave_buckets(buckets: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Round-robin interleave non-empty buckets ordered largest-first."""
    order = sorted((k for k, v in buckets.items() if v), key=lambda k: (-len(buckets[k]), k))
    out: list[dict[str, Any]] = []
    pos = 0
    total = sum(len(buckets[k]) for k in order)
    while len(out) < total:
        progressed = False
        for k in order:
            lst = buckets[k]
            if pos < len(lst):
                out.append(lst[pos])
                progressed = True
        if not progressed:
            break
        pos += 1
    return out


def _stratified_sample_with_spares(
    items: list[dict[str, Any]],
    k: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select ``k`` items stratified by ``(sub_domain, sub_lang)`` and return ``(chosen, spares)``.

    Preserves proportional sub-domain weights (with >= 1 per non-empty sub-domain whenever
    ``k >= n_subdomains``) and balances ``sub_lang`` across sub-domains within the domain.
    Remaining ``len(items) - k`` unused items are returned in a deterministic stratified spare queue.
    """
    if not items:
        return [], []
    eff_k = max(0, min(int(k), len(items)))
    has_sd = any(bool(x.get("sub_domain")) for x in items)
    has_lang = any(bool(x.get("sub_lang")) for x in items)

    if not has_sd and not has_lang:
        pool = list(items)
        rng.shuffle(pool)
        return pool[:eff_k], pool[eff_k:]

    sd_groups: dict[str, list[dict[str, Any]]] = {}
    if has_sd:
        for item in items:
            sd = str(item.get("sub_domain") or "_other")
            sd_groups.setdefault(sd, []).append(item)
    else:
        sd_groups["_all"] = list(items)

    sd_quotas = _allocate_sub_domain_quotas({sd: len(v) for sd, v in sd_groups.items()}, eff_k)

    all_langs = sorted({str(x.get("sub_lang") or "_other") for x in items})
    rng.shuffle(all_langs)
    lang_rank = {lk: i for i, lk in enumerate(all_langs)}
    domain_lang_picked: Counter[str] = Counter()

    sd_keys = sorted(sd_groups)
    rng.shuffle(sd_keys)
    chosen_by_sd: dict[str, list[dict[str, Any]]] = {}
    spares_by_sd: dict[str, list[dict[str, Any]]] = {}

    for sd in sd_keys:
        grp = sd_groups[sd]
        sd_q = sd_quotas.get(sd, 0)
        sd_has_lang = any(bool(x.get("sub_lang")) for x in grp)
        if not sd_has_lang:
            buf = list(grp)
            rng.shuffle(buf)
            chosen_by_sd[sd] = buf[:sd_q]
            spares_by_sd[sd] = buf[sd_q:]
            continue

        by_lang: dict[str, list[dict[str, Any]]] = {}
        for item in grp:
            lk = str(item.get("sub_lang") or "_other")
            by_lang.setdefault(lk, []).append(item)
        for lk in sorted(by_lang):
            rng.shuffle(by_lang[lk])
        lang_pos = {lk: 0 for lk in by_lang}

        sd_chosen: list[dict[str, Any]] = []
        for _ in range(sd_q):
            avail_lks = [lk for lk, lst in by_lang.items() if lang_pos[lk] < len(lst)]
            if not avail_lks:
                break
            best_lk = min(avail_lks, key=lambda lk: (domain_lang_picked[lk], lang_rank[lk]))
            sd_chosen.append(by_lang[best_lk][lang_pos[best_lk]])
            lang_pos[best_lk] += 1
            domain_lang_picked[best_lk] += 1
        chosen_by_sd[sd] = sd_chosen

        spare_lang_picked = Counter(domain_lang_picked)
        sd_spares: list[dict[str, Any]] = []
        while True:
            avail_lks = [lk for lk, lst in by_lang.items() if lang_pos[lk] < len(lst)]
            if not avail_lks:
                break
            best_lk = min(avail_lks, key=lambda lk: (spare_lang_picked[lk], lang_rank[lk]))
            sd_spares.append(by_lang[best_lk][lang_pos[best_lk]])
            lang_pos[best_lk] += 1
            spare_lang_picked[best_lk] += 1
        spares_by_sd[sd] = sd_spares

    return _interleave_buckets(chosen_by_sd), _interleave_buckets(spares_by_sd)


def _round_robin_by_sub_lang(items: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Backwards-compatible alias for ``_stratified_sample_with_spares(...)[0]``."""
    return _stratified_sample_with_spares(items, k, rng)[0]


def select_balanced_prompts_with_spares(
    seeds: list[dict[str, Any]],
    count: int,
    *,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Deterministically select up to ``count`` prompts stratified by domain, ``sub_domain``, and ``sub_lang``,
    and return ``(selected_prompts, spares_by_domain)`` for rejection backfill."""
    if count < 1:
        raise SelfCalibError(f"--count must be >= 1, got {count}")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for s in seeds:
        by_cat.setdefault(s["category"], []).append(s)

    avail = {c: len(v) for c, v in by_cat.items()}
    target = min(int(count), len(seeds))

    auto_w = default_calib_domain_weights_for(avail)
    if auto_w is not None:
        weights = auto_w
    else:
        tot = float(sum(avail.values()))
        weights = {c: float(n) / tot for c, n in avail.items()}

    quotas = _allocate_counts(avail, target, weights)
    rng = random.Random(seed)
    selected_by_cat: dict[str, list[dict[str, Any]]] = {}
    spares_by_cat: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(quotas):
        q = quotas[cat]
        chosen, spares = _stratified_sample_with_spares(by_cat[cat], q, rng)
        if chosen:
            selected_by_cat[cat] = chosen
        spares_by_cat[cat] = spares

    # Interleave domains round-robin so partial/interrupted runs stay balanced across domains
    cat_order = [c for c in _CANONICAL_INTERLEAVE_DOMAINS if c in selected_by_cat]
    cat_order.extend(c for c in sorted(selected_by_cat) if c not in cat_order)
    interleaved: list[dict[str, Any]] = []
    pos = 0
    while len(interleaved) < sum(len(v) for v in selected_by_cat.values()):
        progressed = False
        for cat in cat_order:
            lst = selected_by_cat[cat]
            if pos < len(lst):
                interleaved.append(lst[pos])
                progressed = True
        if not progressed:
            break
        pos += 1
    return interleaved, spares_by_cat


def select_balanced_prompts(
    seeds: list[dict[str, Any]],
    count: int,
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically select up to ``count`` prompts balanced across domains, ``sub_domain``, and ``sub_lang``."""
    selected, _ = select_balanced_prompts_with_spares(seeds, count, seed=seed)
    return selected


def assign_thinking_modes(
    prompts: list[dict[str, Any]],
    mix: dict[str, float] | None,
    *,
    use_toggle: bool = True,
    seed: int = 0,
) -> list[tuple[dict[str, Any], str]]:
    """Stratify thinking-mode assignments per domain according to ``mix``.

    When ``"off"`` is present in ``mix``, disables thinking on ``multilingual`` prompts
    (avoiding ASCII-English ``<think>`` contamination inside non-English replies) and caps
    thinking share on ``chat_general`` at ``<= 15%``, while preserving the full mix on
    reasoning/technical domains (``stem``, ``code``, ``agentic``, ``structured``, ``long_context``).
    """
    if not use_toggle or not mix:
        return [(p, "native") for p in prompts]

    rng = random.Random(seed + 104729)
    has_off = "off" in mix and mix["off"] > 0.0
    by_grp_indices: dict[tuple[str, str], list[int]] = {}
    for idx, p in enumerate(prompts):
        cat = str(p["category"])
        sd = str(p.get("sub_domain") or "")
        grp = (cat, "chat_general") if (has_off and sd == "chat_general") else (cat, "")
        by_grp_indices.setdefault(grp, []).append(idx)

    assigned = ["native"] * len(prompts)
    mode_keys = list(mix.keys())
    think_keys = [m for m in mode_keys if m != "off"]
    for cat, sub_grp in sorted(by_grp_indices):
        idxs = by_grp_indices[(cat, sub_grp)]
        if has_off and cat in _NO_THINK_DOMAINS:
            mode_pool = ["off"] * len(idxs)
        elif has_off and sub_grp == "chat_general" and think_keys:
            think_cap = int(math.floor(len(idxs) * _CHAT_GENERAL_MAX_THINK_SHARE))
            t_quotas = _allocate_counts(
                {m: len(idxs) for m in think_keys},
                think_cap,
                {m: mix[m] for m in think_keys},
            ) if think_cap > 0 else {}
            mode_pool = []
            for m in think_keys:
                mode_pool.extend([m] * t_quotas.get(m, 0))
            mode_pool.extend(["off"] * (len(idxs) - len(mode_pool)))
        else:
            avail_modes = {m: len(idxs) for m in mode_keys}
            quotas = _allocate_counts(avail_modes, len(idxs), mix)
            mode_pool = []
            for m in mode_keys:
                mode_pool.extend([m] * quotas.get(m, 0))
        rng.shuffle(mode_pool)
        for i, m in zip(idxs, mode_pool):
            assigned[i] = m

    return list(zip(prompts, assigned))


def detect_repetition_loop(text: str) -> str | None:
    """Detect runaway trailing repetition loops using 16-word and 64-char n-gram checks.

    Returns a short diagnostic reason string if a runaway loop is detected, else ``None``.
    """
    if not text:
        return None
    s = text.rstrip()
    if not s:
        return None

    # 1. Single-character spam runaway (e.g. >= 256 identical non-space chars at tail)
    if len(s) >= 256:
        last_ch = s[-1]
        if not last_ch.isspace() and s.endswith(last_ch * 256):
            return "single_char_runaway"

    # 2. 16-word trailing & trailing-window n-gram repetition check
    words = s.split()
    if len(words) >= 48:
        tail_words = words[-256:]
        tail16 = tuple(tail_words[-16:])
        n_tail = len(tail_words)
        tail_hits = 0
        for i in range(0, n_tail - 15):
            if tuple(tail_words[i : i + 16]) == tail16:
                tail_hits += 1
        if tail_hits >= 3:
            return "trailing_16word_loop"

        win_words = words[-160:]
        seen_16: Counter[tuple[str, ...]] = Counter()
        for i in range(0, len(win_words) - 15):
            ng = tuple(win_words[i : i + 16])
            seen_16[ng] += 1
            if seen_16[ng] >= 3:
                return "window_16word_loop"

    # 3. 64-character trailing n-gram repetition check (skipping trivial low-entropy borders like '----')
    window = s[-2048:]
    if len(window) >= 192:
        tail_slice = window[-1024:]
        tail64 = window[-64:]
        if len(set(tail64)) >= 4 and tail_slice.count(tail64) >= 3:
            return "trailing_64char_loop"
        for shift in (16, 32, 48):
            if len(window) >= 64 + shift:
                blk = window[-64 - shift : -shift]
                if len(set(blk)) >= 4 and tail_slice.count(blk) >= 3:
                    return "periodic_64char_loop"

    return None


def strip_think_text(content: str, *, st: Any = None) -> str:
    """Return ``content`` with all closed and unclosed ``<think>`` blocks removed."""
    block_re, unclosed_re = _compile_think_patterns(st) if st is not None else (_THINK_BLOCK_RE, _UNCLOSED_THINK_RE)
    rem = block_re.sub("", content or "")
    unclosed = unclosed_re.search(rem)
    if unclosed is not None:
        rem = rem[: unclosed.start()]
    return rem.strip()


def estimate_token_count(text: str) -> int:
    """Tokenizer-free deterministic token count estimate (works across Latin, CJK, Cyrillic, Arabic, code, JSON)."""
    s = (text or "").strip()
    if not s:
        return 0
    return max(1, int(math.ceil(len(s.encode("utf-8")) / 3.8)))


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Estimate total conversation tokens including chat framing, reasoning, tool calls, and tool schemas."""
    tot = 0
    if isinstance(tools, list) and tools:
        tot += estimate_token_count(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
    for m in messages:
        if not isinstance(m, dict):
            continue
        tot += 8  # role / template framing overhead per turn
        c = _extract_message_content(m.get("content"))
        if c:
            tot += estimate_token_count(c)
        rc = _extract_response_reasoning(m)
        if rc:
            tot += estimate_token_count(rc)
        tc = m.get("tool_calls") or m.get("function_call")
        if tc:
            tot += estimate_token_count(json.dumps(tc, ensure_ascii=False, separators=(",", ":")))
    return tot


def split_think_and_target_chars(
    content: str,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    *,
    st: Any = None,
) -> tuple[int, int]:
    """Return ``(think_chars, non_think_target_chars)`` for an assistant reply."""
    think_chars = len(reasoning_content.strip()) if isinstance(reasoning_content, str) and reasoning_content.strip() else 0
    block_re, unclosed_re = _compile_think_patterns(st) if st is not None else (_THINK_BLOCK_RE, _UNCLOSED_THINK_RE)

    rem = content or ""
    for m in block_re.finditer(rem):
        think_chars += len(m.group(0).strip())
    rem = block_re.sub("", rem)

    unclosed = unclosed_re.search(rem)
    if unclosed is not None:
        think_chars += len(unclosed.group(0).strip())
        rem = rem[: unclosed.start()]

    non_think_chars = len(rem.strip())
    if isinstance(tool_calls, list) and tool_calls:
        non_think_chars += len(json.dumps(tool_calls, ensure_ascii=False, separators=(",", ":")))
    return think_chars, non_think_chars


_extract_response_reasoning = _extract_reasoning_text


def validate_completion(
    resp: dict[str, Any],
    *,
    max_think_chars: int = DEFAULT_MAX_THINK_CHARS,
    min_answer_tokens: int = DEFAULT_MIN_ANSWER_TOKENS,
) -> tuple[dict[str, Any] | None, str | None, str]:
    """Validate an OpenAI ``/v1/chat/completions`` JSON response.

    Returns ``(assistant_message_or_None, reject_reason_or_None, finish_reason)``.
    """
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None, "malformed_response", "missing"

    choice = choices[0]
    raw_fr = choice.get("finish_reason")
    finish_reason = str(raw_fr).strip().lower() if raw_fr is not None else "missing"
    if not finish_reason:
        finish_reason = "missing"

    if finish_reason in TRUNCATED_FINISH_REASONS:
        return None, "length", finish_reason
    if finish_reason not in NATURAL_EOS_REASONS:
        return None, f"finish_reason:{finish_reason}", finish_reason

    msg = choice.get("message")
    if not isinstance(msg, dict):
        return None, "malformed_message", finish_reason

    content = _extract_message_content(msg.get("content"))
    reasoning = _extract_response_reasoning(msg)
    raw_tc = msg.get("tool_calls")
    tool_calls = raw_tc if isinstance(raw_tc, list) and len(raw_tc) > 0 else None
    raw_fc = msg.get("function_call")
    function_call = raw_fc if isinstance(raw_fc, dict) and len(raw_fc) > 0 else None

    think_chars, non_think_chars = split_think_and_target_chars(content, reasoning, tool_calls)
    if non_think_chars == 0 and function_call is None:
        return None, "empty_final", finish_reason
    if int(max_think_chars) > 0 and think_chars > int(max_think_chars):
        return None, "think_too_long", finish_reason

    if int(min_answer_tokens) > 0 and tool_calls is None and function_call is None:
        non_think_text = strip_think_text(content)
        ans_tokens = estimate_token_count(non_think_text)
        if think_chars == 0:
            usage = resp.get("usage")
            if isinstance(usage, dict):
                ct = usage.get("completion_tokens")
                if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                    ans_tokens = ct
        if ans_tokens < int(min_answer_tokens):
            return None, "answer_too_short", finish_reason

    loop_hit = detect_repetition_loop(content)
    if loop_hit is None and reasoning is not None:
        loop_hit = detect_repetition_loop(reasoning)
    if loop_hit is not None:
        return None, f"loop:{loop_hit}", finish_reason

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": content,
    }
    if reasoning is not None:
        assistant_msg["reasoning_content"] = reasoning
    if tool_calls is not None:
        assistant_msg["tool_calls"] = tool_calls
    if function_call is not None:
        assistant_msg["function_call"] = function_call
    return assistant_msg, None, finish_reason


def _simulate_tool_observation(fn_name: str, raw_args: Any) -> str:
    parsed_args: Any = raw_args
    if isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
        except json.JSONDecodeError:
            parsed_args = raw_args
    obs = {
        "status": "ok",
        "tool": fn_name,
        "request": parsed_args if isinstance(parsed_args, (dict, list)) else {"raw": str(parsed_args or "")},
        "result": {
            "summary": f"Completed {fn_name} query with 2 matching records.",
            "items": [
                {"id": "rec-01", "state": "active", "verified": True, "score": 0.94},
                {"id": "rec-02", "state": "pending", "verified": True, "score": 0.87},
            ],
            "total_count": 2,
            "truncated": False,
        },
    }
    return json.dumps(obs, ensure_ascii=False, separators=(",", ":"))


def build_followup_turns(prompt_rec: dict[str, Any], asst_msg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic Turn-2 follow-up message(s): simulated ``role:tool`` observations for tool calls,
    or a domain-appropriate follow-up ``role:user`` prompt for ``agentic``/``chat``/``code``/``structured``."""
    tc = asst_msg.get("tool_calls")
    if isinstance(tc, list) and tc:
        obs_msgs: list[dict[str, Any]] = []
        for idx, item in enumerate(tc, 1):
            if not isinstance(item, dict):
                continue
            call_id = str(item.get("id") or f"call_sim_{idx}").strip() or f"call_sim_{idx}"
            fn = item.get("function") if isinstance(item.get("function"), dict) else {}
            fn_name = str(fn.get("name") or item.get("name") or "tool").strip() or "tool"
            raw_args = fn.get("arguments")
            obs_msgs.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": fn_name,
                "content": _simulate_tool_observation(fn_name, raw_args),
            })
        if obs_msgs:
            return obs_msgs

    fc = asst_msg.get("function_call")
    if isinstance(fc, dict) and fc:
        fn_name = str(fc.get("name") or "tool").strip() or "tool"
        return [{
            "role": "tool",
            "tool_call_id": "call_sim_1",
            "name": fn_name,
            "content": _simulate_tool_observation(fn_name, fc.get("arguments")),
        }]

    raw_cat = str(prompt_rec.get("category") or "chat").strip().lower()
    if raw_cat == "tools":
        dom_key = "agentic"
    elif raw_cat == "math":
        dom_key = "stem"
    else:
        dom_key = raw_cat if raw_cat in _DOMAIN_FOLLOWUP_PROMPTS else "chat"
    if dom_key == "multilingual":
        lang = str(prompt_rec.get("sub_lang") or "").strip().lower().split("-")[0].split("_")[0]
        options = _MULTILINGUAL_FOLLOWUP_BY_LANG.get(lang, _DOMAIN_FOLLOWUP_PROMPTS["multilingual"])
    else:
        options = _DOMAIN_FOLLOWUP_PROMPTS[dom_key]
    pid = str(prompt_rec.get("id") or "")
    pick = hashlib.sha256(pid.encode("utf-8")).digest()[0] % len(options)
    return [{"role": "user", "content": options[pick]}]


def _post_chat_completion(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 300.0,
    retries: int = 2,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(max(0, int(retries)) + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise SelfCalibError("server returned non-object JSON response")
                return parsed
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(8.0, 0.5 * (2**attempt)))
                continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = RuntimeError(str(exc))
            if attempt < retries:
                time.sleep(min(8.0, 0.5 * (2**attempt)))
                continue
            raise last_err from None
    raise last_err or RuntimeError("request failed")


def sample_external_anchor(
    n_onpolicy: int,
    ratio: float,
    *,
    anchor_path: Path | str | None = None,
    seed: int = 0,
    onpolicy_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Sample diverse non-thinking external anchor records from ``default_calib.jsonl.gz`` with sub-domain gap-filling.

    With ``ratio = 0.35``, returns ``round(n_onpolicy * 0.35 / 0.65)`` records so the
    final blended corpus is 65% on-policy and 35% external anchor, water-filling
    underrepresented or zero-coverage sub-domains within each domain.
    """
    if ratio <= 0.0 or n_onpolicy <= 0:
        return []
    if not math.isfinite(ratio) or ratio >= 1.0:
        raise SelfCalibError(f"--external-anchor must be in [0.0, 1.0), got {ratio}")

    n_anchor = int(round(float(n_onpolicy) * float(ratio) / (1.0 - float(ratio))))
    if n_anchor <= 0:
        return []

    src = Path(anchor_path) if anchor_path is not None else DEFAULT_CALIB_PATH
    if not src.is_file():
        raise SelfCalibError(
            f"external anchor corpus not found: {src} (pass --external-anchor 0.0 to disable blending)"
        )

    text_by_cat_sd: dict[str, dict[str, list[dict[str, Any]]]] = {}
    msg_by_cat_sd: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for _lineno, obj in iter_jsonl_objects(
        src, strict=False, error_cls=SelfCalibError, io_error_prefix="failed to read external anchor corpus",
    ):
        cat = str(obj.get("category") or obj.get("kind") or "general").strip() or "general"
        sd = str(obj.get("sub_domain") or "_other").strip() or "_other"
        msgs = obj.get("messages")
        if isinstance(msgs, list) and msgs:
            # Never inject off-policy foreign <think> traces from external anchor records
            if _has_reasoning_trace(msgs):
                continue
            msg_by_cat_sd.setdefault(cat, {}).setdefault(sd, []).append(obj)
        elif isinstance(obj.get("text"), str) and obj["text"].strip():
            text_by_cat_sd.setdefault(cat, {}).setdefault(sd, []).append(obj)

    rng = random.Random(seed + 7919)
    pool_by_cat_sd: dict[str, dict[str, list[dict[str, Any]]]] = {}
    all_cats = sorted(set(text_by_cat_sd) | set(msg_by_cat_sd))
    for cat in all_cats:
        all_sds = sorted(set(text_by_cat_sd.get(cat, {})) | set(msg_by_cat_sd.get(cat, {})))
        sd_map: dict[str, list[dict[str, Any]]] = {}
        for sd in all_sds:
            texts = list(text_by_cat_sd.get(cat, {}).get(sd, []))
            msgs = list(msg_by_cat_sd.get(cat, {}).get(sd, []))
            rng.shuffle(texts)
            rng.shuffle(msgs)
            # Prefer prose/code documents ahead of chat turns WITHIN the same sub-domain
            sd_map[sd] = texts + msgs
        pool_by_cat_sd[cat] = sd_map

    avail = {c: sum(len(v) for v in sd_map.values()) for c, sd_map in pool_by_cat_sd.items() if sd_map}
    if not avail:
        raise SelfCalibError(f"external anchor corpus {src} contained 0 eligible non-thinking records")

    auto_w = default_calib_domain_weights_for(avail)
    if auto_w is not None:
        weights = auto_w
    else:
        tot = float(sum(avail.values()))
        weights = {c: float(n) / tot for c, n in avail.items()}

    on_sd_counts: dict[str, Counter[str]] = {}
    for rec in onpolicy_records or ():
        rcat = str(rec.get("category") or rec.get("kind") or "general").strip() or "general"
        rsd = str(rec.get("sub_domain") or "_other").strip() or "_other"
        on_sd_counts.setdefault(rcat, Counter())[rsd] += 1

    quotas = _allocate_counts(avail, n_anchor, weights)
    anchors: list[dict[str, Any]] = []
    idx_counter = 0
    for cat in sorted(quotas):
        q_cat = quotas[cat]
        sd_map = pool_by_cat_sd[cat]
        cur_c = on_sd_counts.get(cat, Counter())
        taken: Counter[str] = Counter()
        for _ in range(q_cat):
            cands = [sd for sd in sd_map if taken[sd] < len(sd_map[sd])]
            if not cands:
                break
            best_sd = min(cands, key=lambda sd: (cur_c.get(sd, 0) + taken[sd], sd))
            taken[best_sd] += 1
        for sd in sorted(taken):
            k_sd = taken[sd]
            if k_sd <= 0:
                continue
            grp = sd_map[sd]
            picked = _stratified_sample_with_spares(grp, k_sd, rng)[0] if any(bool(x.get("sub_lang")) for x in grp) else grp[:k_sd]
            for rec in picked:
                idx_counter += 1
                copied = dict(rec)
                copied["source"] = "external_anchor"
                copied.setdefault("id", f"ext_anchor_{cat}_{idx_counter:04d}")
                anchors.append(copied)
    return anchors


def _load_resumed_records(out_path: Path, ckpt_path: Path) -> dict[str, dict[str, Any]]:
    """Load already-completed on-policy records by prompt ID from existing output and checkpoint."""
    resumed: dict[str, dict[str, Any]] = {}
    for src in (out_path, ckpt_path):
        if not src.is_file():
            continue
        for _lineno, obj in iter_jsonl_objects(src, strict=False, ignore_io_errors=True):
            if obj.get("source") == "external_anchor":
                continue
            pid = obj.get("id")
            if isinstance(pid, str) and pid.strip():
                resumed[pid.strip()] = obj
    return resumed


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically write JSONL or gzipped JSONL via per-PID temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    is_gz = path.name.lower().endswith(".gz")
    try:
        if is_gz:
            with open(tmp, "wb") as raw_f:
                with gzip.GzipFile(filename=path.stem, mode="wb", fileobj=raw_f, compresslevel=6, mtime=0) as gz:
                    for rec in records:
                        gz.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                raw_f.flush()
                os.fsync(raw_f.fileno())
        else:
            with open(tmp, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def compute_non_think_domain_stats(records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Compute per-domain non-``<think>`` character share and floor warnings across on-policy records."""
    think_by_cat: Counter[str] = Counter()
    non_think_by_cat: Counter[str] = Counter()
    count_by_cat: Counter[str] = Counter()

    for rec in records:
        if rec.get("source") == "external_anchor":
            continue
        cat = str(rec.get("category") or "general")
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or not msgs:
            continue
        # Score generated assistant turn(s) (last 1 turn by default, or last turns_generated when multi-turn)
        want_turns = max(1, int(rec.get("turns_generated") or 1))
        gen_assts: list[dict[str, Any]] = []
        for m in reversed(msgs):
            if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "assistant":
                gen_assts.append(m)
                if len(gen_assts) >= want_turns:
                    break
        if not gen_assts:
            continue
        for am in gen_assts:
            content = _extract_message_content(am.get("content"))
            reasoning = _extract_response_reasoning(am)
            tc = am.get("tool_calls") if isinstance(am.get("tool_calls"), list) else None
            t_ch, nt_ch = split_think_and_target_chars(content, reasoning, tc)
            think_by_cat[cat] += t_ch
            non_think_by_cat[cat] += nt_ch
        count_by_cat[cat] += 1

    stats: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for cat in sorted(count_by_cat):
        t_ch = int(think_by_cat[cat])
        nt_ch = int(non_think_by_cat[cat])
        tot = t_ch + nt_ch
        share = float(nt_ch) / float(tot) if tot > 0 else 0.0
        below_floor = cat in NON_THINK_FLOOR_DOMAINS and share < NON_THINK_FLOOR_RATIO
        stats[cat] = {
            "count": int(count_by_cat[cat]),
            "think_chars": t_ch,
            "non_think_chars": nt_ch,
            "non_think_share": share,
            "below_floor": below_floor,
        }
        if below_floor:
            warnings.append(
                f"domain {cat!r} non-<think> share is {share * 100.0:.1f}% "
                f"(< {NON_THINK_FLOOR_RATIO * 100.0:.0f}% target-token floor)"
            )
    return stats, warnings


def _pop_spare_for_prompt(spares_q: list[dict[str, Any]], rejected: dict[str, Any]) -> dict[str, Any]:
    """Pop the best matching unused spare seed from ``spares_q`` (preferring same sub_domain/sub_lang)."""
    rej_sd = rejected.get("sub_domain")
    rej_sl = rejected.get("sub_lang")
    if rej_sd and rej_sl:
        for i, cand in enumerate(spares_q):
            if cand.get("sub_domain") == rej_sd and cand.get("sub_lang") == rej_sl:
                return spares_q.pop(i)
    if rej_sd:
        for i, cand in enumerate(spares_q):
            if cand.get("sub_domain") == rej_sd:
                return spares_q.pop(i)
    if rej_sl:
        for i, cand in enumerate(spares_q):
            if cand.get("sub_lang") == rej_sl:
                return spares_q.pop(i)
    return spares_q.pop(0)


def run_self_calib(
    *,
    base_url: str,
    model: str,
    out_path: str | Path,
    prompts_path: str | Path | None = None,
    count: int | None = None,
    preset: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    temperature: float | None = DEFAULT_TEMPERATURE,
    top_p: float | None = DEFAULT_TOP_P,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_think_chars: int = DEFAULT_MAX_THINK_CHARS,
    min_answer_tokens: int = DEFAULT_MIN_ANSWER_TOKENS,
    turns: int = DEFAULT_TURNS,
    min_doc_tokens: int = DEFAULT_MIN_DOC_TOKENS,
    api_key: str | None = None,
    thinking_mix: str = DEFAULT_THINKING_MIX, no_thinking_toggle: bool = False,
    no_reasoning_effort: bool = False, preserve_thinking: bool | None = None,
    effort_map: dict[str, str] | None = None, external_anchor: float = DEFAULT_EXTERNAL_ANCHOR,
    external_anchor_path: str | Path | None = None,
    resume: bool = False,
    allow_partial: bool = False,
    seed: int = 0,
    timeout: float = 300.0,
    retries: int = 2,
    report_json: str | Path | None = None,
    allow_assistant_turns: bool = False,
    seed_split: str = "calib",
    eval_out_path: str | Path | None = None,
    eval_count: int = DEFAULT_EVAL_COUNT,
) -> dict[str, Any]:
    """Execute on-policy self-calibration generation with full quality & hygiene gates."""
    url = _normalize_completions_url(base_url)
    model_id = str(model).strip()
    if not model_id:
        raise SelfCalibError("--model must not be empty")
    eff_count, eff_preset = resolve_prompt_count(preset=preset, count=count)
    if eval_out_path is not None:
        if Path(eval_out_path).resolve() == Path(out_path).resolve():
            raise SelfCalibError("--eval-out must be a different path from --out")
        if int(eval_count) < 1:
            raise SelfCalibError(f"--eval-count must be >= 1, got {eval_count}")
    if concurrency < 1:
        raise SelfCalibError(f"--concurrency must be >= 1, got {concurrency}")
    if max_tokens < 16:
        raise SelfCalibError(f"--max-tokens must be >= 16, got {max_tokens}")
    if int(max_think_chars) < 0:
        raise SelfCalibError(f"--max-think-chars must be >= 0, got {max_think_chars}")
    if int(min_answer_tokens) < 0:
        raise SelfCalibError(f"--min-answer-tokens must be >= 0, got {min_answer_tokens}")
    if int(turns) not in (1, 2):
        raise SelfCalibError(f"--turns must be 1 or 2, got {turns}")
    if int(min_doc_tokens) < 0:
        raise SelfCalibError(f"--min-doc-tokens must be >= 0, got {min_doc_tokens}")
    if not math.isfinite(external_anchor) or external_anchor < 0.0 or external_anchor >= 1.0:
        raise SelfCalibError(f"--external-anchor must be in [0.0, 1.0), got {external_anchor}")

    parsed_mix = None if no_thinking_toggle else parse_thinking_mix(thinking_mix)
    seeds = load_prompt_seeds(prompts_path, allow_assistant_turns=allow_assistant_turns, split=seed_split)
    if eff_count > len(seeds):
        print(
            f"[fitq self-calib] WARNING: requested count {eff_count} exceeds available prompts ({len(seeds)}); "
            f"using all {len(seeds)} prompts without duplication.",
            file=sys.stderr,
        )
    selected, spares_by_cat = select_balanced_prompts_with_spares(seeds, eff_count, seed=seed)
    scheduled = assign_thinking_modes(
        selected,
        parsed_mix,
        use_toggle=not no_thinking_toggle,
        seed=seed,
    )
    orig_spare_order: dict[str, list[str]] = {
        cat: [s["id"] for s in lst] for cat, lst in spares_by_cat.items()
    }
    domain_target: Counter[str] = Counter(p["category"] for p, _ in scheduled)
    scheduled_id_set = {p["id"] for p, _ in scheduled}
    spare_id_set = {sid for lst in orig_spare_order.values() for sid in lst}

    out_p = Path(out_path)
    ckpt_p = out_p.with_name(f"{out_p.name}.ckpt.jsonl")
    eff_api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")

    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        prior = _load_resumed_records(out_p, ckpt_p)
        valid_ids = scheduled_id_set | spare_id_set
        for pid, rec in prior.items():
            if pid in valid_ids:
                completed_by_id[pid] = rec
        for cat in list(spares_by_cat):
            spares_by_cat[cat] = [s for s in spares_by_cat[cat] if s["id"] not in completed_by_id]
    else:
        ckpt_p.unlink(missing_ok=True)

    # Determine remaining needed slots per domain & mode (idempotent even after backfills)
    target_modes_by_cat: dict[str, Counter[str]] = {}
    for p, mode in scheduled:
        target_modes_by_cat.setdefault(p["category"], Counter())[mode] += 1

    need_by_cat: dict[str, int] = {}
    rem_modes_by_cat: dict[str, Counter[str]] = {}
    for cat, q_cat in domain_target.items():
        done_cat = [r for r in completed_by_id.values() if r.get("category") == cat]
        need_by_cat[cat] = max(0, q_cat - len(done_cat))
        done_modes = Counter(str(r.get("thinking_mode", "native")) for r in done_cat)
        rem_modes_by_cat[cat] = Counter(
            {m: max(0, target_modes_by_cat[cat][m] - done_modes[m]) for m in target_modes_by_cat[cat]}
        )

    pending: list[tuple[dict[str, Any], str]] = []
    for p, mode in scheduled:
        if p["id"] in completed_by_id:
            continue
        cat = p["category"]
        if need_by_cat.get(cat, 0) <= 0:
            continue
        eff_mode = mode
        if rem_modes_by_cat[cat].get(mode, 0) > 0:
            rem_modes_by_cat[cat][mode] -= 1
        else:
            alt = next((m for m, n in rem_modes_by_cat[cat].items() if n > 0), None)
            if alt is not None:
                eff_mode = alt
                rem_modes_by_cat[cat][alt] -= 1
        pending.append((p, eff_mode))
        need_by_cat[cat] -= 1

    n_resumed = len(completed_by_id)
    backfill_cap: dict[str, int] = {
        cat: min(len(spares_by_cat.get(cat, [])), max(10, q_cat))
        for cat, q_cat in domain_target.items()
    }
    backfills_used: Counter[str] = Counter()
    backfills_attempted = 0
    backfills_accepted = 0

    ckpt_lock = threading.Lock()
    rejections: Counter[str] = Counter()
    turn2_rejections: Counter[str] = Counter()
    turn2_attempted = 0
    turn2_accepted = 0
    n_attempted_new = 0
    natural_eos_new = 0
    new_accepted: dict[str, dict[str, Any]] = {}

    if pending:
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        # Ensure resumed records from out_p are preserved in ckpt_p if we crash mid-run
        if resume and completed_by_id and not ckpt_p.exists():
            with open(ckpt_p, "w", encoding="utf-8") as cf:
                for rec in completed_by_id.values():
                    cf.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                cf.flush()
                os.fsync(cf.fileno())

        def _make_payload(prompt_rec: dict[str, Any], msgs: list[dict[str, Any]], mode: str) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": msgs,
                "max_tokens": int(max_tokens),
            }
            if temperature is not None:
                payload["temperature"] = float(temperature)
            if top_p is not None:
                payload["top_p"] = float(top_p)
            if top_k is not None:
                payload["top_k"] = int(top_k)
            if presence_penalty is not None:
                payload["presence_penalty"] = float(presence_penalty)
            if "tools" in prompt_rec:
                payload["tools"] = prompt_rec["tools"]
            payload.update(thinking_request_kwargs(
                mode, use_toggle=not no_thinking_toggle, send_reasoning_effort=not no_reasoning_effort,
                preserve_thinking=preserve_thinking, effort_map=_REASONING_EFFORT_MAP if effort_map is None else effort_map,
            ))
            return payload

        def _worker(
            item: tuple[dict[str, Any], str],
        ) -> tuple[str, dict[str, Any] | None, str | None, bool, bool, bool, str | None]:
            prompt_rec, mode = item
            payload = _make_payload(prompt_rec, prompt_rec["messages"], mode)
            try:
                resp = _post_chat_completion(
                    url,
                    payload,
                    api_key=eff_api_key,
                    timeout=timeout,
                    retries=retries,
                )
            except Exception as exc:
                return prompt_rec["id"], None, f"api_error:{exc}", False, False, False, None

            asst_msg, reject_reason, finish_reason = validate_completion(
                resp,
                max_think_chars=int(max_think_chars),
                min_answer_tokens=int(min_answer_tokens),
            )
            is_nat_eos = finish_reason in NATURAL_EOS_REASONS
            if reject_reason is not None or asst_msg is None:
                return prompt_rec["id"], None, reject_reason or "rejected", is_nat_eos, False, False, None

            out_messages: list[dict[str, Any]] = [*prompt_rec["messages"], asst_msg]
            out_fr = finish_reason
            turns_gen = 1
            t2_tried = False
            t2_ok = False
            t2_rej: str | None = None

            if (
                int(turns) >= 2
                and str(prompt_rec.get("category", "")).strip().lower() in MULTITURN_ELIGIBLE_DOMAINS
            ):
                usage = resp.get("usage")
                total_tok = None
                if isinstance(usage, dict):
                    ut = usage.get("total_tokens")
                    if isinstance(ut, int) and not isinstance(ut, bool) and ut > 0:
                        total_tok = ut
                doc_tokens_t1 = (
                    total_tok if total_tok is not None else estimate_messages_tokens(out_messages, prompt_rec.get("tools"))
                )
                if doc_tokens_t1 < int(min_doc_tokens):
                    t2_tried = True
                    followups = build_followup_turns(prompt_rec, asst_msg)
                    msgs_req2 = [*out_messages, *followups]
                    payload2 = _make_payload(prompt_rec, msgs_req2, mode)
                    try:
                        resp2 = _post_chat_completion(
                            url,
                            payload2,
                            api_key=eff_api_key,
                            timeout=timeout,
                            retries=retries,
                        )
                        asst_msg2, rej2, fr2 = validate_completion(
                            resp2,
                            max_think_chars=int(max_think_chars),
                            min_answer_tokens=int(min_answer_tokens),
                        )
                        if rej2 is None and asst_msg2 is not None:
                            out_messages = [*msgs_req2, asst_msg2]
                            out_fr = fr2
                            turns_gen = 2
                            t2_ok = True
                        else:
                            t2_rej = rej2 or "rejected"
                    except Exception as exc:
                        t2_rej = f"api_error:{exc}"

            out_rec: dict[str, Any] = {
                "id": prompt_rec["id"],
                "source": "self_calib",
                "model": model_id,
                "category": prompt_rec["category"],
                "thinking_mode": mode,
                "finish_reason": out_fr,
                "messages": out_messages,
            }
            if turns_gen > 1:
                out_rec["turns_generated"] = turns_gen
            if not no_thinking_toggle:
                eff_emap = _REASONING_EFFORT_MAP if effort_map is None else effort_map
                if mode in eff_emap and not no_reasoning_effort:
                    out_rec["reasoning_effort"] = eff_emap[mode]
                elif mode == "off":
                    out_rec["reasoning_effort"] = "off"
                if preserve_thinking is not None:
                    out_rec["preserve_thinking"] = bool(preserve_thinking)
            for meta_k in ("sub_domain", "sub_lang", "sub_type", "turn_pattern"):
                if meta_k in prompt_rec:
                    out_rec[meta_k] = prompt_rec[meta_k]
            if "tools" in prompt_rec:
                out_rec["tools"] = prompt_rec["tools"]
            if prompt_rec.get("unscored_prefix_turns", 0) > 0:
                out_rec["unscored_prefix_turns"] = int(prompt_rec["unscored_prefix_turns"])
            return prompt_rec["id"], out_rec, None, is_nat_eos, t2_tried, t2_ok, t2_rej

        work_queue: deque[tuple[dict[str, Any], str, bool]] = deque((p, m, False) for p, m in pending)
        in_flight: dict[
            Future[tuple[str, dict[str, Any] | None, str | None, bool, bool, bool, str | None]],
            tuple[dict[str, Any], str, bool],
        ] = {}

        with open(ckpt_p, "a", encoding="utf-8") as ckpt_f:
            with ThreadPoolExecutor(max_workers=int(concurrency)) as pool:
                def _submit_available() -> None:
                    while work_queue and len(in_flight) < int(concurrency):
                        p_rec, m_str, is_bf = work_queue.popleft()
                        fut = pool.submit(_worker, (p_rec, m_str))
                        in_flight[fut] = (p_rec, m_str, is_bf)

                _submit_available()
                while in_flight:
                    done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    for fut in done:
                        prompt_rec, mode, is_bf = in_flight.pop(fut)
                        pid, rec, rej, is_nat_eos, t2_tried, t2_ok, t2_rej = fut.result()
                        n_attempted_new += 1
                        if is_nat_eos:
                            natural_eos_new += 1
                        if t2_tried:
                            turn2_attempted += 1
                            if t2_ok:
                                turn2_accepted += 1
                            elif t2_rej:
                                t2_b = (
                                    "api_error"
                                    if t2_rej.startswith("api_error:")
                                    else ("loop" if t2_rej.startswith("loop:") else t2_rej)
                                )
                                turn2_rejections[t2_b] += 1
                        if rej is not None or rec is None:
                            bucket = (
                                "api_error"
                                if (rej or "").startswith("api_error:")
                                else ("loop" if (rej or "").startswith("loop:") else (rej or "rejected"))
                            )
                            rejections[bucket] += 1
                            if bucket != "api_error":
                                cat = prompt_rec["category"]
                                spares_q = spares_by_cat.get(cat)
                                if spares_q and backfills_used[cat] < backfill_cap.get(cat, 0):
                                    spare = _pop_spare_for_prompt(spares_q, prompt_rec)
                                    backfills_used[cat] += 1
                                    backfills_attempted += 1
                                    work_queue.append((spare, mode, True))
                            continue
                        if is_bf:
                            backfills_accepted += 1
                        with ckpt_lock:
                            new_accepted[pid] = rec
                            ckpt_f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                            ckpt_f.flush()
                            os.fsync(ckpt_f.fileno())
                    _submit_available()

    all_accepted_map = {**completed_by_id, **new_accepted}
    ordered_onpolicy = [all_accepted_map[p["id"]] for p, _ in scheduled if p["id"] in all_accepted_map]
    # Append accepted backfill spares in deterministic domain-interleaved order
    spare_buckets: dict[str, list[dict[str, Any]]] = {}
    for cat, sids in orig_spare_order.items():
        acc_spares = [all_accepted_map[sid] for sid in sids if sid in all_accepted_map]
        if acc_spares:
            spare_buckets[cat] = acc_spares
    if spare_buckets:
        cat_order = [c for c in _CANONICAL_INTERLEAVE_DOMAINS if c in spare_buckets]
        cat_order.extend(c for c in sorted(spare_buckets) if c not in cat_order)
        pos = 0
        spare_total = sum(len(v) for v in spare_buckets.values())
        added_spares = 0
        while added_spares < spare_total:
            progressed = False
            for cat in cat_order:
                lst = spare_buckets[cat]
                if pos < len(lst):
                    ordered_onpolicy.append(lst[pos])
                    added_spares += 1
                    progressed = True
            if not progressed:
                break
            pos += 1

    n_scheduled = len(scheduled)
    n_accepted = len(ordered_onpolicy)
    n_attempts_total = n_resumed + n_attempted_new
    n_natural_eos_total = n_resumed + natural_eos_new
    natural_eos_rate = float(n_natural_eos_total) / float(max(1, n_attempts_total))

    domain_stats, non_think_warnings = compute_non_think_domain_stats(ordered_onpolicy)
    mode_counts = Counter(str(r.get("thinking_mode", "native")) for r in ordered_onpolicy)
    sub_domain_counts: dict[str, dict[str, int]] = {}
    sub_lang_counts: dict[str, dict[str, int]] = {}
    for r in ordered_onpolicy:
        cat = str(r.get("category", "general"))
        sd = r.get("sub_domain")
        if isinstance(sd, str) and sd:
            sub_domain_counts.setdefault(cat, {})
            sub_domain_counts[cat][sd] = sub_domain_counts[cat].get(sd, 0) + 1
        sl = r.get("sub_lang")
        if isinstance(sl, str) and sl:
            sub_lang_counts.setdefault(cat, {})
            sub_lang_counts[cat][sl] = sub_lang_counts[cat].get(sl, 0) + 1
    sub_domain_counts = {c: dict(sorted(v.items())) for c, v in sorted(sub_domain_counts.items())}
    sub_lang_counts = {c: dict(sorted(v.items())) for c, v in sorted(sub_lang_counts.items())}

    eos_gate_passed = (n_accepted > 0) and (natural_eos_rate >= NATURAL_EOS_FLOOR)
    anchors: list[dict[str, Any]] = []
    wrote_output = False
    if n_accepted > 0 and (eos_gate_passed or allow_partial):
        if external_anchor > 0.0:
            anchors = sample_external_anchor(
                n_accepted,
                external_anchor,
                anchor_path=external_anchor_path,
                seed=seed,
                onpolicy_records=ordered_onpolicy,
            )
        final_records = ordered_onpolicy + anchors
        _atomic_write_jsonl(out_p, final_records)
        ckpt_p.unlink(missing_ok=True)
        wrote_output = True

    summary: dict[str, Any] = {
        "format": "fitq-self-calib/1",
        "model": model_id,
        "base_url": url,
        "out": str(out_p),
        "preset": eff_preset,
        "requested_count": eff_count,
        "max_think_chars": int(max_think_chars),
        "min_answer_tokens": int(min_answer_tokens),
        "turns": int(turns),
        "min_doc_tokens": int(min_doc_tokens),
        "wrote_output": wrote_output,
        "scheduled": n_scheduled,
        "attempts": n_attempts_total,
        "resumed": n_resumed,
        "requested": len(pending),
        "backfills_attempted": backfills_attempted,
        "backfills_accepted": backfills_accepted,
        "turn2_attempted": turn2_attempted,
        "turn2_accepted": turn2_accepted,
        "accepted": n_accepted,
        "external_anchor_count": len(anchors),
        "total_written": (n_accepted + len(anchors)) if wrote_output else 0,
        "external_anchor_ratio_actual": (
            float(len(anchors)) / float(n_accepted + len(anchors)) if (wrote_output and (n_accepted + len(anchors)) > 0) else 0.0
        ),
        "natural_eos_count": n_natural_eos_total,
        "natural_eos_rate": natural_eos_rate,
        "natural_eos_floor": NATURAL_EOS_FLOOR,
        "eos_gate_passed": eos_gate_passed,
        "allow_partial": bool(allow_partial),
        "rejections": dict(sorted(rejections.items())),
        "thinking_modes": dict(sorted(mode_counts.items())),
        "domains": domain_stats,
        "sub_domains": sub_domain_counts,
        "sub_langs": sub_lang_counts,
        "warnings": list(non_think_warnings),
    }
    if turn2_rejections:
        summary["turn2_rejections"] = dict(sorted(turn2_rejections.items()))
    if not eos_gate_passed:
        summary["warnings"].append(
            f"natural-EOS rate {natural_eos_rate * 100.0:.2f}% is below {NATURAL_EOS_FLOOR * 100.0:.0f}% gate "
            f"(length cutoffs: {rejections.get('length', 0)}, think_too_long: {rejections.get('think_too_long', 0)}, "
            f"answer_too_short: {rejections.get('answer_too_short', 0)}, "
            f"empty: {rejections.get('empty_final', 0)}, loops: {rejections.get('loop', 0)}, "
            f"api_errors: {rejections.get('api_error', 0)})"
        )

    if eval_out_path is not None and wrote_output:
        eval_summary = run_self_calib(
            base_url=base_url,
            model=model,
            out_path=eval_out_path,
            prompts_path=prompts_path,
            count=int(eval_count),
            preset=None,
            concurrency=concurrency,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            max_tokens=max_tokens,
            max_think_chars=max_think_chars,
            min_answer_tokens=min_answer_tokens,
            turns=turns,
            min_doc_tokens=min_doc_tokens,
            api_key=api_key,
            thinking_mix=thinking_mix,
            no_thinking_toggle=no_thinking_toggle,
            no_reasoning_effort=no_reasoning_effort,
            preserve_thinking=preserve_thinking,
            effort_map=effort_map,
            external_anchor=0.0,
            resume=resume,
            allow_partial=allow_partial,
            seed=seed,
            timeout=timeout,
            retries=retries,
            report_json=None,
            allow_assistant_turns=allow_assistant_turns,
            seed_split="eval",
            eval_out_path=None,
        )
        summary["eval_summary"] = eval_summary

    if report_json is not None:
        atomic_write_json(report_json, summary, indent=2, sort_keys=True, trailing_newline=True)

    return summary


def format_summary(summary: dict[str, Any]) -> str:
    """Format a human-readable quality & coverage report for ``fitq self-calib``."""
    preset_tag = f" preset={summary['preset']}" if summary.get("preset") else ""
    attempts = summary.get("attempts", summary["scheduled"])
    bf_att = int(summary.get("backfills_attempted", 0))
    bf_acc = int(summary.get("backfills_accepted", 0))
    bf_tag = f" backfills={bf_acc}/{bf_att}" if bf_att > 0 else ""
    t2_att = int(summary.get("turn2_attempted", 0))
    t2_acc = int(summary.get("turn2_accepted", 0))
    t2_tag = f" turn2={t2_acc}/{t2_att}" if t2_att > 0 else ""
    lines = [
        f"[fitq self-calib] model={summary['model']}{preset_tag} out={summary['out']}",
        (
            f"  Prompts: scheduled={summary['scheduled']} resumed={summary['resumed']} "
            f"accepted={summary['accepted']}{bf_tag}{t2_tag} external_anchor={summary['external_anchor_count']} "
            f"total_written={summary['total_written']}"
        ),
        (
            f"  Natural EOS: {summary['natural_eos_count']}/{attempts} "
            f"({summary['natural_eos_rate'] * 100.0:.2f}%, gate >= {summary['natural_eos_floor'] * 100.0:.0f}%)"
        ),
    ]
    rejs = summary.get("rejections") or {}
    if rejs:
        rej_str = ", ".join(f"{k}={v}" for k, v in sorted(rejs.items()))
        lines.append(f"  Rejected: {rej_str}")
    modes = summary.get("thinking_modes") or {}
    if modes:
        mode_str = ", ".join(f"{k}={v}" for k, v in sorted(modes.items()))
        lines.append(f"  Thinking modes: {mode_str}")

    domains = summary.get("domains") or {}
    if domains:
        lines.append("  By domain (non-<think> target share):")
        for cat in sorted(domains):
            d = domains[cat]
            flag = " [WARN <40%]" if d.get("below_floor") else ""
            lines.append(
                f"    {cat:<14} n={d['count']:>4}  non_think={d['non_think_share'] * 100.0:5.1f}%  "
                f"target_chars={d['non_think_chars']}  think_chars={d['think_chars']}{flag}"
            )
    for w in summary.get("warnings") or []:
        lines.append(f"  WARNING: {w}")
    if summary.get("wrote_output"):
        lines.append(f"  Ready for conversion: fitq convert MODEL OUT --bpw 3.5 --calib {summary['out']}")
    ev = summary.get("eval_summary")
    if isinstance(ev, dict):
        lines.append(
            f"  Held-out on-policy eval: out={ev['out']} accepted={ev['accepted']} "
            f"natural_eos={ev['natural_eos_rate'] * 100.0:.2f}%"
        )
        if ev.get("wrote_output"):
            lines.append(f"  Ready for evaluation: fitq eval MODEL QUANT_OUT --text {ev['out']}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq self-calib",
        description=(
            "Generate on-policy FITQ calibration text via an OpenAI-compatible /v1/chat/completions endpoint. "
            "IMPORTANT: always point --base-url / --model at the UNQUANTIZED original model (BF16/FP16) using "
            "its model-card sampling settings — NEVER a quantized checkpoint."
        ),
        epilog=(
            "IMPORTANT: Always generate self-calibration corpora from the unquantized original model (BF16/FP16) "
            "using its recommended model-card sampling settings (--temperature, --top-p, --top-k, "
            "--presence-penalty). Never point fitq self-calib at a quantized checkpoint."
        ),
    )
    p.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible API base URL serving the UNQUANTIZED original model (e.g. http://127.0.0.1:8000/v1)",
    )
    p.add_argument("--model", required=True, help="Unquantized original model ID served by the endpoint")
    p.add_argument("--out", required=True, help="Output .jsonl.gz (or .jsonl) calibration file path")
    p.add_argument(
        "--eval-out",
        default=None,
        help="Optional output .jsonl.gz path for a disjoint held-out on-policy evaluation split (0 external anchors)",
    )
    p.add_argument(
        "--eval-count",
        type=int,
        default=DEFAULT_EVAL_COUNT,
        help=f"Number of held-out on-policy eval prompts when --eval-out is set (default: {DEFAULT_EVAL_COUNT})",
    )
    p.add_argument(
        "--prompts",
        default=None,
        help="Optional custom prompt .jsonl/.jsonl.gz (default: bundled leak-disjoint v5 seed bank)",
    )
    p.add_argument(
        "--preset",
        choices=tuple(PRESET_COUNTS.keys()) + tuple(_PRESET_ALIASES.keys()),
        metavar="{fast,standard,large}",
        default=None,
        help=(
            "Prompt volume preset (cannot be combined with --count; default: standard): "
            "fast=300 (quick / dense models), "
            "standard=600 (default — dense models & <=256-expert MoEs), "
            "large=1200 (sparse 512+-expert MoEs)"
        ),
    )
    p.add_argument(
        "--count",
        type=int,
        default=None,
        help=(
            f"Explicit number of on-policy prompts to generate across the v5 domains "
            f"(cannot be combined with --preset; default: --preset {DEFAULT_PRESET} = {DEFAULT_COUNT})"
        ),
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Concurrent HTTP worker threads (default: {DEFAULT_CONCURRENCY})",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
    p.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        help=f"Nucleus sampling top-p (default: {DEFAULT_TOP_P})",
    )
    p.add_argument("--top-k", type=int, default=None, help="Optional top-k sampling parameter")
    p.add_argument("--presence-penalty", type=float, default=None, help="Optional presence_penalty parameter")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help=f"Maximum completion tokens per reply (default: {DEFAULT_MAX_TOKENS})")
    p.add_argument("--max-think-chars", type=int, default=DEFAULT_MAX_THINK_CHARS,
                   help=f"Max reasoning/think chars before 'think_too_long' backfill (default: {DEFAULT_MAX_THINK_CHARS}; 0 disables)")
    p.add_argument("--min-answer-tokens", type=int, default=DEFAULT_MIN_ANSWER_TOKENS,
                   help=f"Min non-<think> answer tokens before 'answer_too_short' backfill (default: {DEFAULT_MIN_ANSWER_TOKENS}; 0 disables)")
    p.add_argument("--turns", type=int, choices=(1, 2), default=DEFAULT_TURNS,
                   help="Assistant turns per prompt (default: 1; set 2 for follow-up/tool turn below --min-doc-tokens)")
    p.add_argument("--min-doc-tokens", type=int, default=DEFAULT_MIN_DOC_TOKENS,
                   help=f"Doc token threshold below which --turns 2 generates a second turn (default: {DEFAULT_MIN_DOC_TOKENS})")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key (falls back to OPENAI_API_KEY)")
    p.add_argument("--thinking-mix", default=DEFAULT_THINKING_MIX,
                   help=f"Reasoning-effort mix 'max,med,low,off' or named pairs (default: {DEFAULT_THINKING_MIX})")
    p.add_argument("--no-thinking-toggle", action="store_true",
                   help="Disable chat_template_kwargs/reasoning_effort injection (for single-mode non-reasoning models)")
    p.add_argument("--no-reasoning-effort", action="store_true",
                   help="Send chat_template_kwargs.enable_thinking without the reasoning_effort field")
    p.add_argument("--preserve-thinking", action=argparse.BooleanOptionalAction, default=None,
                   help="Optional chat_template_kwargs.preserve_thinking control (--preserve-thinking / --no-preserve-thinking)")
    p.add_argument("--external-anchor", type=float, default=DEFAULT_EXTERNAL_ANCHOR,
                   help=f"External anchor blend fraction (default: {DEFAULT_EXTERNAL_ANCHOR}; 0.0 disables)")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run by skipping saved prompt IDs")
    p.add_argument("--allow-partial", action="store_true",
                   help="Write accepted records even when natural-EOS rate drops below 95%% (default refuses)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic prompt/anchor sampling seed (default: 0)")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default: 300)")
    p.add_argument("--retries", type=int, default=2, help="Transient HTTP retry count (default: 2)")
    p.add_argument("--report", "--report-json", dest="report_json", default=None, metavar="REPORT.json",
                   help="Optional path to write the machine-readable JSON summary (alias: --report-json)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_self_calib(
            base_url=args.base_url, model=args.model, out_path=args.out, prompts_path=args.prompts,
            count=args.count, preset=args.preset, concurrency=args.concurrency,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            presence_penalty=args.presence_penalty, max_tokens=args.max_tokens,
            max_think_chars=args.max_think_chars, min_answer_tokens=args.min_answer_tokens,
            turns=args.turns, min_doc_tokens=args.min_doc_tokens, api_key=args.api_key,
            thinking_mix=args.thinking_mix, no_thinking_toggle=args.no_thinking_toggle,
            no_reasoning_effort=args.no_reasoning_effort, preserve_thinking=args.preserve_thinking,
            external_anchor=args.external_anchor, resume=args.resume, allow_partial=args.allow_partial,
            seed=args.seed, timeout=args.timeout, retries=args.retries, report_json=args.report_json,
            eval_out_path=args.eval_out, eval_count=args.eval_count,
        )
    except SelfCalibError as exc:
        print(f"[fitq self-calib] ERROR: {exc}", file=sys.stderr)
        return 2

    print(format_summary(summary))
    if summary["accepted"] == 0:
        print("[fitq self-calib] ERROR: 0 accepted replies; refusing to write an empty file.", file=sys.stderr)
        return 2
    if not summary["eos_gate_passed"] and not args.allow_partial:
        print(
            "[fitq self-calib] ERROR: natural-EOS rate fell below 95%; raise --max-tokens and re-run with "
            "--resume, or pass --allow-partial to keep accepted records.",
            file=sys.stderr,
        )
        return 2
    ev = summary.get("eval_summary")
    if isinstance(ev, dict):
        if ev["accepted"] == 0:
            print("[fitq self-calib] ERROR: 0 accepted replies in --eval-out split.", file=sys.stderr)
            return 2
        if not ev["eos_gate_passed"] and not args.allow_partial:
            print(
                "[fitq self-calib] ERROR: --eval-out natural-EOS rate fell below 95%; raise --max-tokens "
                "and re-run with --resume, or pass --allow-partial.",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
