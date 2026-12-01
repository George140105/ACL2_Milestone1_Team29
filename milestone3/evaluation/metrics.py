"""Automatic metrics for language-model answers (spec 3.b). Owner: Member 3.

faithfulness  share of the numbers in an answer that appear in what the model was given (results, question,
              prediction context); numbers it was not given are listed as unsupported
coverage      share of the expected key values (from the gold first row) that the answer states
style         sentence count and banned words (rows/Cypher/database in answers, causal wording in explanations)
Numbers written as words ("six") are not caught; the qualitative sheet covers those.
"""
from __future__ import annotations

import re

# no number glued to a word or to a dash after a digit, so "2023-24" is one season, not 2023 and 24
NUM = re.compile(r"(?<![\w.])(?<!\d[-\u2010\u2011\u2013])-?\d+(?:,\d{3})*(?:\.\d+)?")
ANSWER_BANNED = ["row", "rows", "cypher", "query", "database"]
CAUSAL = ["because", "due to", "thanks to", "caused", "led to", "the reason"]


def _norm(tok: str) -> float:
    return round(float(tok.replace(",", "")), 3)


def numbers(text: str) -> list[float]:
    return [_norm(t) for t in NUM.findall(text or "")]


def faithfulness(answer: str, source: str) -> dict:
    # signs are ignored ("-2.1 percentage points" is reported as "lowered it by 2.1"); decimals given in the
    # prompt may be rounded by the model ("82.6%" -> "83%"), so +-0.5 is allowed on them
    given = {abs(n) for n in numbers(source)}
    found = [abs(n) for n in numbers(answer)]
    unsupported = [n for n in found if n not in given and not any(abs(n - g) <= 0.5 and g % 1 for g in given)]
    score = 1.0 if not found else 1 - len(unsupported) / len(found)
    return {"numbers": len(found), "unsupported": unsupported, "faithfulness": round(score, 3)}


def coverage(answer: str, expected: dict | None) -> float | None:
    if not expected:
        return None
    vals = [v for k, v in expected.items() if not k.startswith("_") and isinstance(v, (int, float, str))]
    if not vals:
        return None
    nums, low = set(numbers(answer)), (answer or "").lower()
    hit = sum((_norm(str(v)) in nums) if isinstance(v, (int, float)) else (str(v).lower() in low) for v in vals)
    return round(hit / len(vals), 3)


def sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s])


def banned(text: str, words: list[str]) -> list[str]:
    low = (text or "").lower()
    return [w for w in words if re.search(rf"\b{re.escape(w)}\b", low)]


def score_answer(answer: str, source: str, expected: dict | None = None) -> dict:
    return {**faithfulness(answer, source), "coverage": coverage(answer, expected),
            "sentences": sentences(answer), "banned": banned(answer, ANSWER_BANNED)}


def score_explanation(text: str, source: str) -> dict:
    return {**faithfulness(text, source), "sentences": sentences(text), "causal": banned(text, CAUSAL)}
