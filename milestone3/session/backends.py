"""One switch point between the stubs and the real modules. Owner: Member 4.

Each part listed in config.STUB_PARTS is served by session/stubs.py; every other part is imported from its
own package. When a branch merges, remove its name from STUB_PARTS and nothing else changes.
"""
from __future__ import annotations

import config
from contracts import (Entities, Extraction, IntentPrediction, LLMAnswer, PredictionResult,
                       RetrievalResult)
from session import stubs


def _stub(part: str) -> bool:
    return part in config.STUB_PARTS


def classify(text: str, method: str = "embedding") -> IntentPrediction:
    if _stub("preprocessing"):
        return stubs.classify(text, method)
    import preprocessing
    return preprocessing.classify(text, method=method)


def extract(text: str) -> Extraction:
    if _stub("preprocessing"):
        return stubs.extract(text)
    import preprocessing
    return preprocessing.extract(text)


def run_retrieval(intent: str, entities: Entities, question: str = "") -> RetrievalResult:
    if _stub("retrieval"):
        return stubs.run_retrieval(intent, entities, question)
    import retrieval
    return retrieval.run(intent, entities, question)


def predict(entities: Entities, overrides: dict | None = None) -> PredictionResult:
    if _stub("prediction"):
        return stubs.predict(entities, overrides)
    import prediction
    return prediction.predict(entities, overrides)


def answer(question: str, retrieval_result: RetrievalResult, model_id: str, few_shot: bool = True,
           entities: Entities | None = None, previous: str | None = None) -> LLMAnswer:
    if _stub("llm"):
        return stubs.answer(question, retrieval_result, model_id, few_shot, entities, previous)
    import llm
    return llm.answer(question, retrieval_result, model_id, few_shot=few_shot, entities=entities, previous=previous)


def explain(prediction_result: PredictionResult, model_id: str) -> LLMAnswer:
    if _stub("llm"):
        return stubs.explain(prediction_result, model_id)
    import llm
    return llm.explain(prediction_result, model_id)


def available_models() -> list[str]:
    if _stub("llm"):
        return list(stubs.STUB_MODELS)
    from llm import models
    return list(models.MODEL_IDS)


def feature_spec() -> list[dict]:
    """Form description for the prediction view (prediction.FEATURE_SPEC, Member 2)."""
    if _stub("prediction"):
        return list(stubs.STUB_FEATURE_SPEC)
    import prediction
    return list(prediction.FEATURE_SPEC)


def prefill(entities: Entities) -> dict:
    """{feature: {"value": v, "source": "chat" | "data" | "default"}} (prediction.prefill, Member 2)."""
    if _stub("prediction"):
        return stubs.prefill(entities)
    import prediction
    return prediction.prefill(entities)
