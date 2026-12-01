"""Calls to the model providers. Owner: Member 3.

chat(model_id, messages) -> (text, input_tokens, output_tokens, latency_s). Raises on any failure; the caller
(llm/__init__.py) turns every failure into the fallback answer plus "API connection error".
"""
from __future__ import annotations

import re
import time

import config
from llm.models import BY_ID

BASE_URLS = {"groq": "https://api.groq.com/openai/v1",
             "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/"}
TIMEOUT_S = 20
THINK = re.compile(r"<think>.*?</think>", re.S)


class MissingKey(RuntimeError):
    pass


class IncompleteAnswer(RuntimeError):
    """The model stopped before finishing (token limit, content filter, or a cut-off sentence)."""


COMPLETE_END = re.compile(r"[.!?)\"\u201d']$")


KEY_NAMES = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}


def has_key(provider: str) -> bool:
    return bool(getattr(config, KEY_NAMES[provider], ""))


def _client(provider: str):
    key = getattr(config, KEY_NAMES[provider], "")
    if not key:
        raise MissingKey(f"no API key for {provider}: add {KEY_NAMES[provider]} to milestone3/.env")
    from openai import OpenAI
    return OpenAI(base_url=BASE_URLS[provider], api_key=key, timeout=TIMEOUT_S, max_retries=1)


def chat(model_id: str, messages: list[dict], max_tokens: int = 400) -> tuple[str, int, int, float]:
    model = BY_ID[model_id]
    extra = {}
    if model_id.startswith("openai/gpt-oss"):
        extra = {"reasoning_effort": "low"}          # keep the reasoning model's hidden thinking short
        max_tokens += 800                            # its reasoning tokens count against the limit
    elif model["provider"] == "gemini":
        extra = {"reasoning_effort": "low"}          # Gemini 3 thinking cannot be switched off, only kept low
        max_tokens += 2000                           # its thinking tokens count against the limit
    t0 = time.time()
    resp = _client(model["provider"]).chat.completions.create(
        model=model_id, messages=messages, temperature=0, max_tokens=max_tokens, extra_body=extra or None)
    latency = time.time() - t0
    choice = resp.choices[0]
    text = " ".join(THINK.sub("", choice.message.content or "").split())   # one paragraph
    if not text:
        raise IncompleteAnswer(f"empty completion (finish_reason={choice.finish_reason})")
    if choice.finish_reason not in (None, "stop") or not COMPLETE_END.search(text):
        raise IncompleteAnswer(f"cut off (finish_reason={choice.finish_reason}): ...{text[-60:]}")
    usage = resp.usage
    return text, int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0), latency
