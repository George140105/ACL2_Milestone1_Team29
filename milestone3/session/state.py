"""Session state, entity cache and follow-up rules (spec 1.b). Owner: Member 4.

The cache holds the last identified entities. A new message replaces only the slots it names
(Extraction.named_slots) and keeps everything else:

    "How many wins did Hamilton have at Silverstone before 2020?"  -> driver, circuit, before_year set
    "And in 2020?"                    -> no intent cue: cached intent kept; the time slots replaced
    "What about Norris?"              -> driver replaced, season kept
    "How many points did he score in 2019?" -> new intent cue; "he" points back, so the cached driver is kept
    "And in qualifying?"              -> names no entity: the cached entities are kept
    "Who has won the most races at Spa?" -> a new, complete question: it starts from an empty cache, so a season
                                         or driver left over from an earlier question cannot narrow it
    "What is the capital of France?"  -> out of scope: cache untouched

Time slots (year_from, year_to, before_year) are replaced as a group: a message that names a season
drops a cached "before YEAR" and the reverse, so the two never mix. A race and the circuit/season slots
replace each other too: a race fixes its own circuit and season, and a newly named circuit or season clears
a cached race, so the cache never holds a race that contradicts its circuit or year.
"""
from __future__ import annotations

import copy
import re
import unicodedata
import uuid
from dataclasses import dataclass, field

from contracts import (OUT_OF_SCOPE, UNSURE, Entities, Extraction, IntentPrediction)

TIME_SLOTS = {"year_from", "year_to", "before_year"}
ID_KEY = {"drivers": "driverId", "constructors": "constructorId", "circuit": "circuitId", "race": "raceId"}

# Words that point back to an earlier question ("he", "that race", "there"): a message with one of these keeps the
# cached entities even when it names a new intent.
_REFERS_BACK = re.compile(
    r"\b(?:he|she|him|his|her|hers|they|them|their|it|its|same|"
    r"(?:that|this|the same) (?:driver|team|constructor|race|grand prix|gp|season|year|circuit|track|period))\b"
    r"|(?<!\bwere )(?<!\bwas )(?<!\bis )(?<!\bare )\bthere\b(?! (?:is|are|was|were|been|have|has)\b)")


def refers_back(text: str) -> bool:
    """True when the message points back to entities named earlier."""
    return bool(_REFERS_BACK.search(text.lower()))


# merge() actions
PROCEED = "proceed"              # run retrieval / prediction with MergeResult.entities
ASK_AMBIGUOUS = "ask_ambiguous"  # a name matched several entities: ask which one
ASK_REPHRASE = "ask_rephrase"    # classifier unsure and no follow-up context
REFUSE = "out_of_scope"          # refusal, no retrieval, cache untouched


@dataclass
class PendingClarification:
    """A question the app asked; the user's next message is read as its answer."""
    kind: str                       # "ambiguous" | "missing" | "race_year" (a race named without a season)
    slot: str                       # the slot being asked about
    candidates: list[dict]          # ambiguous: the matching entities; missing: empty
    intent: str                     # intent of the original question
    original_text: str              # the original question, re-run once the slot is filled
    extraction: Extraction          # the original extraction, completed by the answer
    carry: bool = True              # whether the original question kept the cache (re-used on the re-run)
    previous: str | None = None     # the question the original message followed on from, if any


@dataclass
class SessionState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    messages: list[dict] = field(default_factory=list)   # chat items rendered by the UI
    cache: Entities = field(default_factory=Entities)
    last_intent: str | None = None
    last_question: str | None = None                     # the question a follow-up continues (for the LLM prompt)
    pending: PendingClarification | None = None
    changed_slots: set[str] = field(default_factory=set) # slots changed by the last turn (sidebar highlight)
    prediction_request: Entities | None = None           # set by a podium_prediction turn; read by the prediction view
    prediction_result: object | None = None               # last PredictionResult shown in the prediction view
    prediction_explanation: object | None = None          # its LLMAnswer


@dataclass
class MergeResult:
    action: str                     # PROCEED | ASK_AMBIGUOUS | ASK_REPHRASE | REFUSE
    intent: str | None              # resolved intent (cached one for a follow-up)
    entities: Entities              # cache after applying this message
    changed_slots: set[str]
    is_followup: bool = False
    ambiguous_slot: str | None = None
    candidates: list[dict] = field(default_factory=list)
    carried: bool = True            # the cache was kept (follow-up, bare question, or a word pointing back)


def _apply(cache: Entities, extraction: Extraction, carry: bool = True) -> tuple[Entities, set[str]]:
    """Return a new Entities with only the named slots replaced, and the slots whose value changed.

    carry=False starts from an empty Entities instead of the cache (a new, complete question)."""
    new = copy.deepcopy(cache) if carry else Entities()
    named = set(extraction.named_slots)
    if named & TIME_SLOTS:                         # time slots move as a group
        named |= TIME_SLOTS
    if "race" in named:                            # a race fixes its own circuit and season
        named |= {"circuit"} | TIME_SLOTS
    elif named & ({"circuit"} | TIME_SLOTS):       # a new circuit or season no longer matches a cached race
        named.add("race")
    for slot in named:
        setattr(new, slot, copy.deepcopy(getattr(extraction.entities, slot)))
    slots = named if carry else set(vars(new))
    changed = {s for s in slots if getattr(new, s) != getattr(cache, s)}
    return new, changed


def _narrow_by_cached_season(extraction: Extraction, cache: Entities) -> Extraction:
    """A follow-up such as "What about Hamilton?" after a 2014 question: the season it keeps from the cache narrows
    the surname the same way a season in the message would (only Lewis raced in 2014). One match is used; several
    still ask. A season named in the message itself was already applied by the extractor."""
    if extraction.named_slots & TIME_SLOTS or extraction.named_slots & {"race"}:
        return extraction
    if cache.race and cache.race.get("year"):
        lo = hi = cache.race["year"]
    elif cache.year_from is not None:
        lo, hi = cache.year_from, cache.year_to if cache.year_to is not None else cache.year_from
    else:
        return extraction
    cands = extraction.ambiguous["drivers"]
    active = [c for c in cands if c.get("first_year") is not None and c.get("last_year") is not None
              and c["first_year"] <= hi and c["last_year"] >= lo]
    if len(active) != 1:
        if len(active) > 1 and len(active) < len(cands):
            extraction = copy.deepcopy(extraction)
            extraction.ambiguous["drivers"] = active
        return extraction
    extraction = copy.deepcopy(extraction)
    extraction.ambiguous.pop("drivers")
    chosen = {k: v for k, v in active[0].items() if k in ("driverId", "name", "first_year", "last_year")}
    if chosen["driverId"] not in [d["driverId"] for d in extraction.entities.drivers]:
        extraction.entities.drivers.append(chosen)
    extraction.named_slots.add("drivers")
    return extraction


def merge(cache: Entities, last_intent: str | None, extraction: Extraction,
          prediction: IntentPrediction, points_back: bool = False, carry: bool | None = None) -> MergeResult:
    """Apply the follow-up rules. Pure function: the caller stores the result in SessionState.

    The cache is kept for a follow-up (no new intent), for a message that names no entity ("And in qualifying?",
    "Who was on pole?") and for a message that points back (points_back: "he", "that race"). A new question that
    names its own entities starts from an empty cache. `carry` overrides this for the re-run of a clarified question,
    which re-uses the decision made for the original message."""
    followup = (not prediction.names_intent) and last_intent is not None and bool(extraction.named_slots)
    if carry is None:
        carry = followup or not extraction.named_slots or points_back

    if followup:
        intent = last_intent
    elif prediction.label == OUT_OF_SCOPE:
        return MergeResult(REFUSE, OUT_OF_SCOPE, cache, set())
    elif prediction.label == UNSURE:
        return MergeResult(ASK_REPHRASE, None, cache, set())
    else:
        intent = prediction.label

    if carry and extraction.ambiguous.get("drivers"):
        extraction = _narrow_by_cached_season(extraction, cache)
    if extraction.ambiguous:                       # never guess: ask before touching the cache
        slot, candidates = next(iter(extraction.ambiguous.items()))
        return MergeResult(ASK_AMBIGUOUS, intent, cache, set(), followup, slot, candidates, carry)

    entities, changed = _apply(cache, extraction, carry)
    return MergeResult(PROCEED, intent, entities, changed, followup, carried=carry)


# --------------------------------------------------------------------------- clarification answers
def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower().strip()


def pick_candidate(answer: str, candidates: list[dict]) -> dict | None:
    """Match the user's reply to one candidate: by number ("2"), or by a name word ("Michael").

    Returns None when the reply matches zero or several candidates, so the app asks again.
    """
    reply = _norm(answer).rstrip(".!? ")
    if reply.isdigit() and 1 <= int(reply) <= len(candidates):
        return candidates[int(reply) - 1]
    words = set(reply.replace(",", " ").split())
    hits = [c for c in candidates if words & set(_norm(c.get("name", "")).split())]
    if len(hits) > 1:                              # "Schumacher" alone matches all three: prefer full-name matches
        full = [c for c in hits if _norm(c.get("name", "")) in reply]
        hits = full if len(full) == 1 else hits
    return hits[0] if len(hits) == 1 else None


def resolve_ambiguity(pending: PendingClarification, chosen: dict) -> Extraction:
    """Put the chosen entity into the original extraction and clear that ambiguity."""
    ext = copy.deepcopy(pending.extraction)
    slot = pending.slot
    current = getattr(ext.entities, slot)
    if isinstance(current, list):                  # drivers / constructors: add to the list (max 2)
        key = ID_KEY[slot]
        if chosen[key] not in [c[key] for c in current]:
            current.append(chosen)
    else:
        setattr(ext.entities, slot, chosen)
    ext.ambiguous.pop(slot, None)
    ext.named_slots.add(slot)
    return ext


def clarifying_question(slot: str, candidates: list[dict]) -> str:
    """Wording of the clarifying question for an ambiguous name."""
    what = {"drivers": "driver", "constructors": "team", "circuit": "circuit", "race": "race"}.get(slot, slot)
    options = "\n".join(f"{i}. {c.get('label', c.get('name'))}" for i, c in enumerate(candidates, 1))
    return f"That name matches more than one {what}. Which one do you mean?\n\n{options}"
