"""Automatic metrics for language-model answers (spec 3.b, 6). Owner: Member 3.

The spec's metrics and where they are computed:
  answer correctness   correctness(): share of the gold key values (evaluation/qa_test_set.jsonl) the answer states;
                       names match on the full name or the surname, numbers also as words or ordinals ("nine",
                       "first") and ratios as percentages (0.65 -> 65%)
  faithfulness         faithfulness(): numbers the model was not given; unsupported_names(): drivers, teams and
                       circuits it names that are not in what it was given
  out-of-scope refusal refused(): the answer says the data has nothing, instead of answering from outside knowledge
  explanation fidelity explanation_fidelity(): of the 3 largest local contributions, how many the explanation names;
                       and features it names that it was not given
  latency, tokens      recorded by the provider call
style: sentence count and banned words (rows/Cypher/database in answers, causal wording in explanations).
Heuristics, so the hand-scored qualitative sheet stays the reference; the report should say so.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

# no number glued to a word or to a dash after a digit, so "2023-24" is one season, not 2023 and 24
NUM = re.compile(r"(?<![\w.])(?<!\d[-\u2010\u2011\u2013])-?\d+(?:,\d{3})*(?:\.\d+)?")
ANSWER_BANNED = ["row", "rows", "cypher", "query", "database"]
CAUSAL = ["because", "due to", "thanks to", "caused", "led to", "the reason"]


def _norm(tok: str) -> float:
    return round(float(tok.replace(",", "")), 3)


NOT_FIGURES = re.compile(r"formula\s*(one|1)|\bf1\b", re.I)


def numbers(text: str) -> list[float]:
    return [_norm(t) for t in NUM.findall(NOT_FIGURES.sub(" ", text or ""))]


def faithfulness(answer: str, source: str) -> dict:
    # signs are ignored ("-2.1 percentage points" is reported as "lowered it by 2.1"); decimals given in the
    # prompt may be rounded by the model ("82.6%" -> "83%"), so +-0.5 is allowed on them
    # ratios given as 0.45 may be written as "45%", so their percentages count as given too
    given = {abs(n) for n in numbers(source)}
    given |= {round(g * 100, 3) for g in given if 0 < g < 1}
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
    low = re.sub(r"\b(front|second|third|back) rows?\b", " ", (text or "").lower())   # grid rows are F1 terms
    return [w for w in words if re.search(rf"\b{re.escape(w)}\b", low)]


def score_answer(answer: str, source: str, expected: dict | None = None) -> dict:
    return {**faithfulness(answer, source), "coverage": coverage(answer, expected),
            "sentences": sentences(answer), "banned": banned(answer, ANSWER_BANNED)}


def score_explanation(text: str, source: str) -> dict:
    return {**faithfulness(text, source), "sentences": sentences(text), "causal": banned(text, CAUSAL)}


# --------------------------------------------------------------------------- answer correctness
WORD_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORD_NUM |= {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
                                            "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
                                            "nineteenth twentieth".split())}
WORD_NUM |= {"once": 1, "twice": 2, "pole": 1, "won": 1}


PUNCT = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-",
                       "\u2011": "-", "\u2013": "-", "\u2014": "-", "\u00a0": " ", "\u202f": " "})


def plain_text(text: str) -> str:
    """Lower case, typographic quotes and dashes made plain ("doesn’t" -> "doesn't"), accents removed."""
    text = unicodedata.normalize("NFKD", (text or "").translate(PUNCT))
    return text.encode("ascii", "ignore").decode("ascii").lower()


def _numbers_said(answer: str) -> set[float]:
    found = {abs(n) for n in numbers(answer)}
    found |= {float(v) for w, v in WORD_NUM.items() if re.search(rf"\b{w}\b", plain_text(answer))}
    found |= {float(m) for m in re.findall(r"\bp(\d{1,2})\b", plain_text(answer))}          # "P3"
    return found


def value_stated(answer: str, value) -> bool:
    if isinstance(value, str) and re.fullmatch(r"\d+", value):          # positionText "1"
        value = int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        said = _numbers_said(answer)
        v = abs(float(value))
        if any(abs(v - n) < 1e-6 for n in said):
            return True
        if 0 < v < 1 and any(abs(v * 100 - n) <= 0.5 for n in said):    # 0.65 stated as 65%
            return True
        return v % 1 != 0 and any(abs(v - n) <= 0.05 for n in said)    # 23.813 stated as 23.81
    text, want = plain_text(answer), plain_text(str(value))
    if want in text:
        return True
    parts = want.split()
    return len(parts) > 1 and re.search(rf"\b{re.escape(parts[-1])}\b", text) is not None   # "Rosberg"


def correctness(answer: str, key: list) -> float | None:
    if not key:
        return None
    return round(sum(value_stated(answer, v) for v in key) / len(key), 3)


# --------------------------------------------------------------------------- names the model was not given
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@lru_cache(maxsize=1)
def _known_names() -> dict[str, str]:
    """Lower-case name -> kind, for full driver names, distinctive surnames, teams and circuits."""
    import pandas as pd

    from preprocessing.gazetteer import COMMON_WORDS
    d = pd.read_csv(RAW / "drivers.csv", keep_default_na=False)
    names = {plain_text(f"{a} {b}"): "driver" for a, b in zip(d.forename, d.surname)}
    names |= {plain_text(s): "driver" for s in d.surname if len(s) > 3 and plain_text(s) not in COMMON_WORDS}
    names |= {plain_text(n): "team" for n in pd.read_csv(RAW / "constructors.csv", keep_default_na=False).name
              if len(n) > 3 and plain_text(n) not in COMMON_WORDS}
    names |= {plain_text(n): "circuit" for n in pd.read_csv(RAW / "circuits.csv", keep_default_na=False).name}
    return names


def unsupported_names(answer: str, source: str) -> list[str]:
    """Known names in the answer (capitalised, as names are written) that appear nowhere in the source."""
    src = plain_text(source)
    out = []
    for name in _known_names():
        if name in src:
            continue
        pattern = rf"\b{re.escape(name)}\b"
        hit = re.search(pattern, plain_text(answer))
        if hit and (answer or "")[hit.start():hit.start() + 1].isupper():
            out.append(name)
    return sorted({n for n in out if not any(n != m and n in m for m in out)})   # "hamilton" inside "lewis hamilton"


# --------------------------------------------------------------------------- refusing when there is no data
REFUSAL = re.compile(r"no data|not in the data|nothing (on|about|for)|(does not|doesn't|did not|didn't|do not|don't) "
                     r"(have|include|contain|cover|show|return)|no (information|results|records|figures|details)|"
                     r"(cannot|can't|can not|unable to) (answer|tell|provide|say|find)|not (available|covered)|"
                     r"(has|have|returned) nothing|outside (the|what)|isn't (in|covered)|is not (in|covered)|"
                     r"(don't|do not) have (any )?(data|information|figures)|no ([\w-]+ )?(figures|data|information)")


def refused(answer: str) -> bool:
    return REFUSAL.search(plain_text(answer)) is not None


# --------------------------------------------------------------------------- explanation fidelity
FEATURE_WORDS = {
    "grid_clean": r"\bgrid\b|start(s|ed|ing)? (from|on|in|at) (p\d|pole|\w+ place|the (front|back))|starting "
                  r"(position|spot|slot|place)|pole start|from pole|pole position|([\w]+[- ]place|front[- ]row|"
                  r"back[- ]row) start",
    "pit_lane_start": r"pit ?lane",
    "qual_pos": r"qualif(y|ied|ying) (position|result|in|on|\d|first|second|third|fourth|fifth|sixth|seventh|eighth)"
                r"|qualified|qualifying position|pole qualifying|(first|second|third|\w+-place) qualifying|\bin qualifying\b",
    "q1_gap_pct": r"\bq1\b", "q2_gap_pct": r"\bq2\b", "q3_gap_pct": r"\bq3\b",
    "reached_q2": r"reach(ed|ing)? q2", "reached_q3": r"reach(ed|ing)? q3",
    "grid_minus_qual": r"grid (slot )?minus|penalt",
    "qual_missing": r"no qualifying",
    "drv_podium_rate_5": r"(last|past|recent) (5|five) races",
    # "podium rate" with no window and not tied to a circuit or the team is read as the 20-race rate
    "drv_podium_rate_20": r"(last|past) (20|twenty) races|(?<!team's )(?<!team )podium rate(?! (at|in|over|across) "
                          r"(this|the) (circuit|track|last (5|five)))",
    "drv_avg_finish_5": r"(?<!team's )(?<!team )average finish (of [\d.]+ )?(over|in|across) the (last|past) (5|five)",
    "drv_starts_prior": r"(previous|prior|career) starts(?! at)|experience",
    "con_podium_rate_5": r"team('s)? (recent )?podium", "con_podium_rate_20": r"team('s)? podium rate",
    "con_avg_finish_5": r"team('s)? average", "con_mech_rate_20": r"mechanical|reliab",
    "drv_points_share_before": r"points share|share of the leader\b|share of the leader's|of the leader's points|"
                               r"leader's (points|share)",
    "drv_standing_pos_before": r"championship (position|standing|place|lead)|in the (championship|standings)|"
                               r"leading the (championship|standings)",
    "drv_wins_before": r"wins (so far|this season)",
    "con_points_share_before": r"team('s)? (points )?share|share of the (leading|top) team",
    "con_standing_pos_before": r"constructors'? (position|standing)",
    "season_opener": r"(season )?opener|first race of the season",
    "drv_circuit_podium_rate_prior": r"podium rate at|at this (circuit|track)",
    "drv_circuit_starts_prior": r"starts at (this|the) (circuit|track)", "era_2003_08": r"2003", "era_2009_13": r"2009",
}
# Driver history also reaches the model as pre-race facts written in prose ("6 starts at Hungaroring"), which these
# patterns cannot match in the prompt, so these are never counted as "named but not given".
HISTORY = {"drv_starts_prior", "drv_circuit_starts_prior", "drv_circuit_podium_rate_prior", "drv_avg_finish_5"}


def features_named(text: str) -> set[str]:
    low = plain_text(text)
    return {f for f, pat in FEATURE_WORDS.items() if re.search(pat, low)}


def explanation_fidelity(text: str, shap_top: list[dict], given: list[str] | str) -> dict:
    """shap_top: the prediction's local contributions; given: the features the prompt listed, or the prompt text
    (then every feature it mentions anywhere counts as given: contributions, global importance, pre-race facts)."""
    if isinstance(given, str):
        given = sorted(features_named(given) | {s["feature"] for s in shap_top})
    top3 = [s["feature"] for s in sorted(shap_top, key=lambda s: -abs(s["contribution"]))[:3]]
    named = features_named(text)
    return {"top3": top3, "top3_named": [f for f in top3 if f in named],
            "fidelity": round(sum(f in named for f in top3) / len(top3), 3) if top3 else None,
            "named_not_given": sorted(named - set(given) - HISTORY)}
