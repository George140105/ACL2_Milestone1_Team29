"""Member 3: language-model layer (spec 3, 4.c).

answer(question, retrieval, model_id, few_shot, entities, version, previous) -> LLMAnswer   grounded answer (v1/v2/v3)
explain(prediction, model_id) -> LLMAnswer                              plain-language prediction explanation
Never raises: a missing key, timeout or provider error returns the fallback reading with error=API_ERROR.
"""
from __future__ import annotations

from contracts import API_ERROR, Entities, LLMAnswer, PredictionResult, RetrievalResult
from llm import fallback, prompts, providers
from llm.models import COMPARED, MODEL_IDS, MODELS  # noqa: F401

LAST_ERROR: str | None = None   # reason of the most recent failure, for evaluation/check_llm.py


def _prompt_text(messages: list[dict]) -> str:
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


def _call(messages: list[dict], model_id: str, fallback_text: str, max_tokens: int) -> LLMAnswer:
    global LAST_ERROR
    prompt = _prompt_text(messages)
    try:
        text, tin, tout, latency = providers.chat(model_id, messages, max_tokens=max_tokens)
    except Exception as exc:  # any failure: show the data, flag the error
        LAST_ERROR = f"{type(exc).__name__}: {exc}"[:300]
        return LLMAnswer(text=fallback_text, model=model_id, prompt=prompt, error=API_ERROR)
    return LLMAnswer(text=text, model=model_id, prompt=prompt, latency_s=round(latency, 3),
                     input_tokens=tin, output_tokens=tout)


def answer(question: str, retrieval: RetrievalResult, model_id: str, few_shot: bool = True,
           entities: Entities | None = None, version: str = prompts.PROMPT_VERSION,
           previous: str | None = None) -> LLMAnswer:
    """previous: the question a follow-up continues ("And in 2015?" after "How many wins did Rosberg get in 2016?")."""
    msgs = prompts.answer_messages(question, retrieval, entities, few_shot=few_shot, version=version,
                                   previous=previous)
    return _call(msgs, model_id, fallback.answer_text(retrieval), max_tokens=300)


def explain(prediction: PredictionResult, model_id: str) -> LLMAnswer:
    return _call(prompts.explain_messages(prediction), model_id, fallback.explain_text(prediction), max_tokens=400)
