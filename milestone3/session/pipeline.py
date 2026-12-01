"""One chat turn, end to end (spec 1.b, 3, 5). Owner: Member 4.

run_turn(state, text, settings) appends chat items to state.messages and logs the turn:

1. A pending clarification reads this message as its answer (a candidate or the missing value);
   a message that is clearly a new question instead drops the pending clarification.
2. classify + extract (Member 1), then merge with the cache (session/state.py).
3. Ambiguous name -> ask. Classifier unsure -> ask to rephrase. Out of scope -> fixed refusal, no trace.
4. podium_prediction -> hand off to the prediction view with the entities pre-filled.
5. Retrieve (Member 2). Missing slot -> ask for it. No rows -> fixed "no data" message, no LLM call.
6. One LLM call per selected model (Member 3), shown side by side.

Chat items are plain dicts so the UI can render them and Streamlit can keep them in session state:
    {"role": "user" | "assistant", "kind": ..., "content": str, "answers": [LLMAnswer], "trace": dict | None}
"""
from __future__ import annotations

import copy
import dataclasses
import re
from dataclasses import dataclass, field

from contracts import (NO_DATA_MESSAGE, OUT_OF_SCOPE, OUT_OF_SCOPE_MESSAGE, PODIUM_PREDICTION,
                       REPHRASE_MESSAGE, Entities, Extraction, RetrievalResult)
from session import backends
from session.logger import log_turn
from session.state import (ASK_AMBIGUOUS, ASK_REPHRASE, REFUSE, PendingClarification, SessionState,
                           clarifying_question, merge, pick_candidate, refers_back, resolve_ambiguity)

MISSING_QUESTIONS = {
    "drivers": "Which driver do you mean?",
    "constructors": "Which team do you mean?",
    "circuit": "Which circuit do you mean?",
    "race": "Which race do you mean? Please give the Grand Prix and the year, for example \"2021 Italian Grand Prix\".",
    "year_from": "Which season, or range of seasons, do you mean?",
    "year_to": "Which season, or range of seasons, do you mean?",
}
RACE_YEAR_QUESTION = "Which season do you mean? Please give the year, for example 2019."
PREDICTION_QUESTIONS = {
    "drivers": "Which driver should I predict?",
    "race": "Which race should I predict? Please give the Grand Prix and the year, for example \"2024 Monaco Grand "
            "Prix\". To try your own values instead, open the Prediction view and enter them by hand.",
}
SLOT_WORDS = {"drivers": "the driver", "constructors": "the team", "circuit": "the circuit", "race": "the race",
              "year_from": "the season", "year_to": "the season", "before_year": "the season"}
LAST_SEASON = 2024
_FUTURE_YEAR = re.compile(r"\b(20[3-9]\d|202[5-9])\b")


def refusal_text(text: str, intent: str | None = None) -> str:
    """The fixed refusal, plus one sentence when the reason is a season the graph does not have yet."""
    if not _FUTURE_YEAR.search(text):
        return OUT_OF_SCOPE_MESSAGE
    extra = f" The graph covers the seasons 1950 to {LAST_SEASON}."
    if intent == PODIUM_PREDICTION or re.search(r"\bpredict|\bpodium|\bchance", text.lower()):
        extra += " For a later race you can still enter the pre-race values by hand in the Prediction view."
    return OUT_OF_SCOPE_MESSAGE + extra


def nodata_text(scope: str) -> str:
    """The fixed "no data" message, plus where the template's data starts when its scope says so."""
    scope = scope or ""
    m = re.search(r"data starts in (\d{4})", scope)
    if m:
        topic = "Pit-stop" if "pit" in scope.lower() else "Qualifying" if re.search(r"qualif|pole", scope, re.I) else "This"
        return f"{NO_DATA_MESSAGE} {topic} data starts in {m.group(1)}."
    m = re.search(r"format starts in (\d{4})", scope)
    if m:
        return f"{NO_DATA_MESSAGE} The three-part qualifying format starts in {m.group(1)}."
    return NO_DATA_MESSAGE


def _default_intent_method() -> str:
    from preprocessing import DEFAULT_METHOD     # one source: Member 1's choice from evaluation/eval_intent.py
    return DEFAULT_METHOD


@dataclass
class Settings:
    models: list[str] = field(default_factory=list)   # the two models compared side by side
    few_shot: bool = True
    intent_method: str = field(default_factory=lambda: _default_intent_method())


def _say(state: SessionState, kind: str, content: str, **extra) -> dict:
    item = {"role": "assistant", "kind": kind, "content": content, "answers": [], "trace": None, **extra}
    state.messages.append(item)
    return item


def _trace(intent_pred, entities, retrieval: RetrievalResult | None, followup: bool) -> dict:
    t = {"intent": retrieval.intent if retrieval else None,
         "intent_method": intent_pred.method if intent_pred else None,
         "intent_score": round(intent_pred.score, 3) if intent_pred else None,
         "followup": followup, "entities": entities.to_dict()}
    if retrieval:
        t.update(template_id=retrieval.template_id, cypher=retrieval.cypher, params=retrieval.params,
                 columns=retrieval.columns, rows=retrieval.rows, subgraph=retrieval.subgraph, scope=retrieval.scope)
    return t


def _log(state: SessionState, text: str, kind: str, intent=None, pred=None, followup=False, entities=None,
         retrieval: RetrievalResult | None = None, answers=()):
    log_turn({
        "session_id": state.session_id, "message": text, "kind": kind, "intent": intent,
        "intent_method": pred.method if pred else None, "intent_score": pred.score if pred else None,
        "followup": followup, "entities": entities, "cache": state.cache,
        "template_id": retrieval.template_id if retrieval else None, "cypher": retrieval.cypher if retrieval else None,
        "params": retrieval.params if retrieval else None, "rows": retrieval.rows if retrieval else None,
        "models": [{"model": a.model, "prompt": a.prompt, "answer": a.text, "latency_s": a.latency_s,
                    "input_tokens": a.input_tokens, "output_tokens": a.output_tokens, "error": a.error}
                   for a in answers],
    })


def _answer_pending(state: SessionState, text: str, settings: Settings) -> bool:
    """Try to read `text` as the answer to the pending question. Returns True if it was handled."""
    p = state.pending
    if p.kind == "race_year":
        # a race was named without a season: take the year from the reply and re-run the question with it appended
        # (preprocessing/NOTES.md), so the race resolves like "Who won the German Grand Prix 2019?"
        if backends.classify(text, settings.intent_method).names_intent:   # a new question, not a season
            state.pending = None
            return False
        reply = backends.extract(text).entities
        if reply.year_from is None or reply.year_from != reply.year_to:
            _say(state, "clarify", RACE_YEAR_QUESTION)
            _log(state, text, "clarify")
            return True
        state.pending = None
        question = f"{p.original_text.rstrip(' ?.!')} {reply.year_from}"
        _process(state, question, settings, backends.extract(question), forced_intent=p.intent, log_text=text,
                 carry=p.carry, previous=p.previous)
        return True
    if p.kind == "ambiguous":
        chosen = pick_candidate(text, p.candidates)
        if chosen is None:
            if backends.classify(text, settings.intent_method).names_intent:   # a new question: drop the pending one
                state.pending = None
                return False
            _say(state, "clarify", "Sorry, I didn't catch which one. " + clarifying_question(p.slot, p.candidates))
            _log(state, text, "clarify")
            return True
        ext = resolve_ambiguity(p, chosen)
    else:                                                                       # missing slot
        reply = backends.extract(text)
        slots = [p.slot] + (["year_to"] if p.slot == "year_from" else [])
        if not getattr(reply.entities, p.slot):
            if backends.classify(text, settings.intent_method).names_intent:
                state.pending = None
                return False
            _say(state, "clarify", MISSING_QUESTIONS.get(p.slot, f"Please give the {p.slot}."))
            _log(state, text, "clarify")
            return True
        ext = copy.deepcopy(p.extraction)
        for s in slots + [s for s in reply.named_slots if s not in slots]:
            setattr(ext.entities, s, copy.deepcopy(getattr(reply.entities, s)))
            ext.named_slots.add(s)
    state.pending = None
    _process(state, p.original_text, settings, ext, forced_intent=p.intent, log_text=text, carry=p.carry,
             previous=p.previous)
    return True


def run_turn(state: SessionState, text: str, settings: Settings) -> None:
    state.messages.append({"role": "user", "kind": "text", "content": text, "answers": [], "trace": None})
    if state.pending and _answer_pending(state, text, settings):
        return
    _process(state, text, settings, backends.extract(text))


def _process(state: SessionState, text: str, settings: Settings, extraction: Extraction,
             forced_intent: str | None = None, log_text: str | None = None, carry: bool | None = None,
             previous: str | None = None) -> None:
    """One question through merge, clarification, retrieval and the models. A re-run of a clarified question passes
    carry and previous, the decisions made for the original message."""
    log_text = log_text or text
    pred = backends.classify(text, settings.intent_method)
    if forced_intent:                                     # re-run of a clarified question: keep its intent
        pred = dataclasses.replace(pred, label=forced_intent, names_intent=True)
    m = merge(state.cache, state.last_intent, extraction, pred, points_back=refers_back(text), carry=carry)

    # a continuation ("And in 2015?", "And in qualifying?") is answered with the question it follows on from,
    # so the language model knows what is being asked; a new question becomes the one later turns follow on from
    if forced_intent is None:
        continuation = m.is_followup or not extraction.named_slots
        previous = state.last_question if continuation else None
    continuation = previous is not None

    if m.action == REFUSE:
        _say(state, "refusal", refusal_text(text, pred.second))
        _log(state, log_text, "refusal", OUT_OF_SCOPE, pred)
        state.changed_slots = set()
        return
    if m.action == ASK_REPHRASE:
        _say(state, "clarify", REPHRASE_MESSAGE)
        _log(state, log_text, "rephrase", None, pred)
        return
    if m.action == ASK_AMBIGUOUS:
        state.pending = PendingClarification("ambiguous", m.ambiguous_slot, m.candidates, m.intent, text, extraction,
                                             carry=m.carried, previous=previous)
        _say(state, "clarify", clarifying_question(m.ambiguous_slot, m.candidates))
        _log(state, log_text, "clarify", m.intent, pred, m.is_followup, extraction.entities)
        return

    e = extraction.entities
    if "race" in extraction.named_slots and e.race is None and e.year_from is None:
        state.cache, state.last_intent, state.changed_slots = m.entities, m.intent, m.changed_slots
        state.pending = PendingClarification("race_year", "year_from", [], m.intent, text, extraction,
                                             carry=m.carried, previous=previous)
        _say(state, "clarify", RACE_YEAR_QUESTION)
        _log(state, log_text, "clarify", m.intent, pred, m.is_followup, extraction.entities)
        return

    state.cache, state.last_intent, state.changed_slots = m.entities, m.intent, m.changed_slots
    if not continuation:
        state.last_question = text

    if m.intent == PODIUM_PREDICTION:
        e = m.entities                                    # only what the prediction needs, never stale slots
        missing = "drivers" if not e.drivers else "race" if not e.race else None
        if missing:                                       # a prediction is for one driver at one race: ask
            state.pending = PendingClarification("missing", missing, [], m.intent, text,
                                                 Extraction(entities=copy.deepcopy(e),
                                                            named_slots=set(extraction.named_slots)),
                                                 carry=m.carried, previous=previous)
            _say(state, "clarify", PREDICTION_QUESTIONS[missing])
            _log(state, log_text, "clarify", m.intent, pred, m.is_followup, m.entities)
            return
        state.prediction_request = Entities(drivers=copy.deepcopy(e.drivers[:1]), race=copy.deepcopy(e.race),
                                            features=copy.deepcopy(e.features))
        state.prediction_result = state.prediction_explanation = None     # a new request starts a fresh form
        _say(state, "handoff", "Opening the prediction view with the details from your message.")
        _log(state, log_text, "prediction_handoff", m.intent, pred, m.is_followup, m.entities)
        return

    r = backends.run_retrieval(m.intent, m.entities, text)
    trace = _trace(pred, m.entities, r, m.is_followup)
    if r.missing_slots:
        slot = r.missing_slots[0]
        state.pending = PendingClarification("missing", slot, [], m.intent, text,
                                             Extraction(entities=copy.deepcopy(m.entities),
                                                        named_slots=set(extraction.named_slots)),
                                             carry=m.carried, previous=previous)
        _say(state, "clarify", MISSING_QUESTIONS.get(slot, f"Please give the {slot}."))
        _log(state, log_text, "clarify", m.intent, pred, m.is_followup, m.entities, r)
        return
    if r.empty:
        _say(state, "nodata", nodata_text(r.scope), trace=trace)
        _log(state, log_text, "nodata", m.intent, pred, m.is_followup, m.entities, r)
        return

    answers = [backends.answer(text, r, model_id, settings.few_shot, m.entities, previous=previous)
               for model_id in settings.models]
    _say(state, "answer", "", answers=answers, trace=trace)
    _log(state, log_text, "answer", m.intent, pred, m.is_followup, m.entities, r, answers)
