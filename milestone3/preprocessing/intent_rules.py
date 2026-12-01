"""Rule-based intent classifier (spec 1.a, approach 1): classify_rules(text, extraction) -> IntentPrediction.

Each intent has keyword/regex patterns with a weight (PATTERNS). A message's score for an intent is the sum of the
weights of its patterns that match, plus a bonus from the shape of the extracted entities (ENTITY_SHAPE):
two drivers lean to head_to_head, a constructor with no driver to constructor_performance, and so on.
The shape bonus only counts once some pattern matched, so a bare follow-up ("And in 2020?", "What about Norris?")
matches no intent: it returns UNSURE with names_intent=False and the app keeps the cached intent.

Out of scope (spec: never decided by similarity alone) is decided here, by rule, before anything else:
  * the message has no F1 entity, no year and no F1 vocabulary ("What is the capital of France?");
  * an F1 topic the graph cannot answer: lap times, tyres, weather, salaries, seasons after 2024, opinions.
oos_signal() is shared with the embedding classifier, which may only say out_of_scope when this rule agrees.
"""
from __future__ import annotations

import re

from contracts import (CONSTRUCTOR_PERFORMANCE, DRIVER_PERFORMANCE, HEAD_TO_HEAD, OUT_OF_SCOPE, PIT_STOPS,
                       PODIUM_PREDICTION, QUALIFYING_GRID, RACE_CIRCUIT_FACTS, RETIREMENTS, SEASON_HISTORY, UNSURE,
                       Extraction, IntentPrediction)

from .entities import F1_WORDS
from .gazetteer import LAST_YEAR, strip_accents, tokens

# (regex, weight). Regexes run on the lower-cased, accent-stripped message.
PATTERNS: dict[str, list[tuple[str, float]]] = {
    DRIVER_PERFORMANCE: [
        (r"\b(?:podiums?|wins|victories|points)\b", 1),
        (r"\bhow many (?:races|starts|grands? prix) did\b", 1),
        (r"\b(?:career|record|results?|stats|statistics)\b", 1),
        (r"\b(?:average|best|worst) (?:finish|finishing position|result)\b", 1.5),
        (r"\bfinish(?:ed)? (?:in|at)\b|\bwhere did .* finish\b", 1),
        (r"\bhow (?:did|well did|good was) .* (?:do|perform|go)\b|\bperform(?:ance|ed)?\b", 1),
        (r"\bfirst (?:and|&) last season\b|\bdebut\b", 1),
    ],
    CONSTRUCTOR_PERFORMANCE: [
        (r"\b(?:team|teams|constructor|constructors)\b", 1),
        (r"\breliab(?:le|ility)\b|\bclassified finish", 2),
        (r"\b(?:raced|drove|driven|drive) for\b|\bdrivers? (?:of|for|at)\b|\bwho drove for\b", 1.5),
        (r"\bentries\b|\bentered\b", 1),
    ],
    HEAD_TO_HEAD: [
        (r"\bvs\.?\b|\bversus\b|\bhead[ -]to[ -]head\b", 2),
        (r"\bcompare[ds]?\b|\bcomparison\b", 2),
        (r"\bahead (?:more|of)\b|\bfinished ahead\b|\bbeat\b|\bout-?(?:qualif|scor|perform)", 2),
        (r"\bmore (?:wins|points|podiums|poles) than\b|\bwho (?:was|did) better\b", 2),
        (r"\bteam-?mates?\b|\bside by side\b", 1),
    ],
    RACE_CIRCUIT_FACTS: [
        (r"\bwho won\b|\bwinner of\b|\bwon the\b", 1.5),
        (r"\bpodium (?:of|at|for) the\b|\bwho (?:was|were|finished) on the podium\b|\btop three\b", 1.5),
        (r"\bwhere is\b|\blocated\b|\bwhich (?:city|country)\b|\blocation\b", 2),
        (r"\bhow many (?:races|grands? prix) (?:were|have been) (?:held|run|raced)\b|\braces (?:held|in|at) (?!(?:the )?\d)", 2),
        (r"\b(?:first|last) (?:race|grand prix) (?:at|held)\b|\bheld at\b|\bhosted\b", 1.5),
        (r"\bmost (?:wins|victories) at\b|\bwon (?:the )?most at\b", 1.5),
        (r"\b(?:circuit|track)\b", 0.5),
    ],
    QUALIFYING_GRID: [
        (r"\bpoles?\b|\bpole position\b|\bpole[- ]?sitter\b|\bfront row\b", 2),
        (r"\bqualif(?:y|ied|ying|ication)\b|\bquali\b|\bq3\b|\bq2\b|\bq1\b", 2),
        (r"\bgrid\b|\bstarting position\b|\bstarted (?:first|from)\b", 1.5),
        (r"\b(?:gained|gain|lost) (?:the most )?(?:places|positions)\b|\bplaces gained\b|\bpositions gained\b", 2.5),
    ],
    PIT_STOPS: [
        (r"\bpit[- ]?stops?\b|\bpit\b|\bpitted\b|\bpitting\b", 3),
        (r"\bstops? per\b|\bnumber of stops\b|\bhow many stops\b|\bstop times?\b", 2),
        (r"\bstrategy\b", 1),
    ],
    SEASON_HISTORY: [
        (r"\bstandings?\b|\bchampionships?\b|\bchampions?\b|\btitles?\b", 2),
        (r"\bcalendar\b|\bschedule\b|\brounds\b|\braces (?:of|in) (?:the )?(?:\d{4} )?season\b", 2),
        (r"\b(?:changed|switched|moved|swapped) teams?\b|\bteam changes\b|\bnew teams?\b", 2.5),
        (r"\bhow many drivers\b|\bnumber of drivers\b", 2),
        (r"\bhow many (?:races|rounds|grands? prix) (?:were there )?in (?:the )?\d{4}\b", 2),
        (r"\bseason\b", 0.5),
    ],
    RETIREMENTS: [
        (r"\bretire[ds]?\b|\bretirements?\b|\bdnfs?\b|\bdid ?n[o']?t finish\b|\bnon-?finish", 3),
        (r"\bmechanical\b|\bengine (?:failure|problem)s?\b|\bgearbox\b|\bcrash(?:ed|es)?\b|\baccidents?\b|\bcollisions?\b", 2),
        (r"\bcauses?\b|\breasons?\b|\bwhy did .* (?:stop|not finish)\b", 1),
        (r"\bclassified finishers?\b|\bfinishers\b", 1.5),
    ],
    PODIUM_PREDICTION: [
        (r"\bpredict(?:ion|ed|s)?\b|\bforecast\b", 3),
        (r"\b(?:chance|chances|probability|odds|likely|likelihood)\b", 2.5),
        (r"\bwill .* (?:finish on|make|get|reach|take) (?:the|a) podium\b|\bwould .* podium\b", 3),
        (r"\bwhat if\b", 1),
    ],
}

# Entity-shape bonuses, applied only when some pattern matched.
ENTITY_SHAPE_BONUS = 1.5

# Out of scope: F1 topics the graph cannot answer, and opinions.
OOS_TOPICS = [
    r"\blap ?times?\b|\bfastest laps?\b|\blap records?\b|\bsector times?\b",
    r"\btyres?\b|\btires?\b|\bcompounds?\b",
    r"\bweather\b|\brain(?:ing|y)?\b|\btemperature\b|\bwet race\b",
    r"\bsalar(?:y|ies)\b|\bpaid\b|\bearn(?:s|ed|ings)?\b|\bnet worth\b|\bcontracts?\b|\bbudget\b|\bsponsors?\b",
    r"\btop speed\b|\bhorsepower\b|\bdownforce\b|\bfuel\b",
    r"\bgreatest\b|\bgoat\b|\bfavou?rite\b|\bover-?rated\b|\bunder-?rated\b|\bmost talented\b",
    r"\bbest (?:f1 )?(?:drivers?|teams?|racers?) (?:ever|of all time|in history)\b|\bbetter driver\b",
    r"\bnext (?:season|year|race|grand prix)\b|\bwho will win\b",
    # requests for writing rather than facts ("write me a poem about Verstappen")
    r"\b(?:poems?|poetry|haikus?|limericks?|lyrics|songs?|stor(?:y|ies)|jokes?|essays?|rap)\b|\bwrite (?:me )?an?\b",
    # other sports: a country or city in the message ("best football team in Spain") must not make it an F1 question
    r"\b(?:football|soccer|basketball|tennis|cricket|rugby|golf|baseball|hockey|volleyball|handball|boxing|ufc|"
    r"nba|nfl|nhl|mlb|motogp|nascar|wrc|rally|premier league|la liga|champions league|world cup|olympics?)\b",
]

# Tie-break order: more specific intents first.
PRIORITY = [PODIUM_PREDICTION, PIT_STOPS, QUALIFYING_GRID, RETIREMENTS, HEAD_TO_HEAD, SEASON_HISTORY,
            RACE_CIRCUIT_FACTS, CONSTRUCTOR_PERFORMANCE, DRIVER_PERFORMANCE]
_COMPILED = {label: [(re.compile(p), w) for p, w in pats] for label, pats in PATTERNS.items()}
_OOS = [re.compile(p) for p in OOS_TOPICS]
_YEAR = re.compile(r"\b(19[5-9]\d|20\d\d)\b")


def _low(text: str) -> str:
    return " ".join(strip_accents(text).lower().split())


def f1_signal(text: str, extraction: Extraction) -> bool:
    """Anything that ties the message to F1: an entity (or ambiguous name), a year, or F1 vocabulary."""
    e = extraction.entities
    return bool(e.drivers or e.constructors or e.circuit or e.race or extraction.ambiguous
                or extraction.named_slots or set(tokens(text)) & F1_WORDS)


def oos_signal(text: str, extraction: Extraction) -> str | None:
    """Why the message is out of scope, or None. Shared with the embedding classifier."""
    low = _low(text)
    if not f1_signal(text, extraction):
        return "no F1 entity or vocabulary"
    for p in _OOS:
        if p.search(low):
            return f"topic the graph cannot answer: {p.search(low).group(0)!r}"
    if any(int(y) > LAST_YEAR for y in _YEAR.findall(low)):
        return f"season after {LAST_YEAR}"
    return None


def scores(text: str, extraction: Extraction) -> dict[str, float]:
    """Pattern score per intent (before the shape bonus); empty when nothing matched."""
    low = _low(text)
    out = {}
    for label, pats in _COMPILED.items():
        s = sum(w for p, w in pats if p.search(low))
        if s:
            out[label] = s
    return out


def _shape_bonus(extraction: Extraction, matched: dict[str, float]) -> None:
    e, amb = extraction.entities, extraction.ambiguous
    n_drivers = len(e.drivers) + (1 if amb.get("drivers") else 0)
    if n_drivers >= 2:
        matched[HEAD_TO_HEAD] = matched.get(HEAD_TO_HEAD, 0) + ENTITY_SHAPE_BONUS
    elif n_drivers == 1 and not e.race:
        matched[DRIVER_PERFORMANCE] = matched.get(DRIVER_PERFORMANCE, 0) + ENTITY_SHAPE_BONUS / 3
    if (e.constructors or amb.get("constructors")) and n_drivers == 0:
        matched[CONSTRUCTOR_PERFORMANCE] = matched.get(CONSTRUCTOR_PERFORMANCE, 0) + ENTITY_SHAPE_BONUS
    if (e.race or e.circuit) and n_drivers == 0 and not e.constructors:
        matched[RACE_CIRCUIT_FACTS] = matched.get(RACE_CIRCUIT_FACTS, 0) + ENTITY_SHAPE_BONUS / 3
    if e.features:
        matched[PODIUM_PREDICTION] = matched.get(PODIUM_PREDICTION, 0) + ENTITY_SHAPE_BONUS


def rank(text: str, extraction: Extraction) -> list[tuple[str, float]]:
    """In-domain intents by rule score, best first (ties by PRIORITY). Empty when no pattern matched."""
    matched = scores(text, extraction)
    if not matched:
        return []
    _shape_bonus(extraction, matched)
    return sorted(matched.items(), key=lambda kv: (-kv[1], PRIORITY.index(kv[0])))


def classify_rules(text: str, extraction: Extraction) -> IntentPrediction:
    ranked = rank(text, extraction)
    names_intent = bool(ranked)
    why_oos = oos_signal(text, extraction)
    if why_oos:
        return IntentPrediction(label=OUT_OF_SCOPE, score=1.0, second=ranked[0][0] if ranked else None,
                                margin=1.0, names_intent=True, method="rules")
    if not ranked:
        return IntentPrediction(label=UNSURE, score=0.0, second=None, margin=0.0, names_intent=False, method="rules")
    best, best_s = ranked[0]
    second, second_s = ranked[1] if len(ranked) > 1 else (None, 0.0)
    return IntentPrediction(label=best, score=1.0, second=second, margin=round((best_s - second_s) / best_s, 3),
                            names_intent=names_intent, method="rules")
