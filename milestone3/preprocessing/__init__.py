"""Member 1: intent classification (rule-based and neural) and entity extraction.

The two functions the rest of the app calls:
    classify(text, method=DEFAULT_METHOD) -> IntentPrediction     method: "rules" | "embedding" | "hybrid"
    extract(text) -> Extraction
"""
from __future__ import annotations

from contracts import Extraction, IntentPrediction

from .entities import extract, resolve_race

# Which classifier the app uses by default. Set from evaluation/eval_intent.py results (see evaluation/results/):
# hybrid (the rules decide when they match, the embedding classifier only when the rules are unsure) had the highest
# accuracy with the lowest UNSURE rate, and the integration test showed embedding alone sending complete questions
# ("Who won the German Grand Prix 2019", "How many retirements did Ferrari have in 2022?") to "please rephrase".
# The two approaches the spec compares stay selectable in the app.
DEFAULT_METHOD = "hybrid"
DEPLOYABLE = ["rules", "embedding", "hybrid"]


def classify(text: str, method: str = DEFAULT_METHOD, extraction: Extraction | None = None) -> IntentPrediction:
    """Intent of one message. Pass the message's Extraction if you already have it, to avoid extracting twice."""
    extraction = extraction if extraction is not None else extract(text)
    if method == "rules":
        from .intent_rules import classify_rules
        return classify_rules(text, extraction)
    if method == "embedding":
        from .intent_embed import classify_embed
        return classify_embed(text, extraction)
    if method == "hybrid":
        # deployed: rules first (precise when a pattern matches), embedding only when the rules are unsure
        from dataclasses import replace

        from contracts import UNSURE
        first = classify(text, "rules", extraction)
        if first.label != UNSURE:
            return replace(first, method="hybrid")
        return replace(classify(text, "embedding", extraction), method="hybrid")
    raise ValueError(f"unknown method {method!r}: use 'rules', 'embedding' or 'hybrid'")


__all__ = ["classify", "extract", "resolve_race", "DEFAULT_METHOD", "DEPLOYABLE"]
