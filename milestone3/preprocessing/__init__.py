"""Member 1: intent classification (rule-based and neural) and entity extraction.

The two functions the rest of the app calls:
    classify(text, method=DEFAULT_METHOD) -> IntentPrediction     method: "rules" | "embedding"
    extract(text) -> Extraction
"""
from __future__ import annotations

from contracts import Extraction, IntentPrediction

from .entities import extract, resolve_race

# Which classifier the app uses by default. Set from evaluation/eval_intent.py results (see evaluation/results/).
DEFAULT_METHOD = "rules"


def classify(text: str, method: str = DEFAULT_METHOD, extraction: Extraction | None = None) -> IntentPrediction:
    """Intent of one message. Pass the message's Extraction if you already have it, to avoid extracting twice."""
    extraction = extraction if extraction is not None else extract(text)
    if method == "rules":
        from .intent_rules import classify_rules
        return classify_rules(text, extraction)
    if method == "embedding":
        from .intent_embed import classify_embed
        return classify_embed(text, extraction)
    raise ValueError(f"unknown method {method!r}: use 'rules' or 'embedding'")


__all__ = ["classify", "extract", "resolve_race", "DEFAULT_METHOD"]
