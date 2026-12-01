"""Tests for the session cache and follow-up rules (spec 1.b). Run from milestone3/:
    python -m pytest evaluation/test_session.py -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts import (DRIVER_PERFORMANCE, OUT_OF_SCOPE, PIT_STOPS, PODIUM_PREDICTION, RACE_CIRCUIT_FACTS, UNSURE,  # noqa: E402
                       Entities,
                       Extraction, IntentPrediction)
from session import stubs  # noqa: E402
from session.state import (ASK_AMBIGUOUS, ASK_REPHRASE, PROCEED, REFUSE, PendingClarification,  # noqa: E402
                           SessionState, clarifying_question, merge, pick_candidate, refers_back,
                           resolve_ambiguity)

HAMILTON = {"driverId": 1, "name": "Lewis Hamilton"}
NORRIS = {"driverId": 846, "name": "Lando Norris"}
SILVERSTONE = {"circuitId": 9, "name": "Silverstone Circuit"}


def pred(label, names_intent=True):
    return IntentPrediction(label=label, score=1.0, names_intent=names_intent)


def ext(named=(), **slots):
    return Extraction(entities=Entities(**slots), named_slots=set(named))


def start_cache():
    """State after 'How many wins did Hamilton have at Silverstone before 2020?'."""
    r = merge(Entities(), None, ext(["drivers", "circuit", "before_year"], drivers=[HAMILTON], circuit=SILVERSTONE,
                                    before_year=2020), pred(DRIVER_PERFORMANCE))
    assert r.action == PROCEED and r.intent == DRIVER_PERFORMANCE
    assert r.changed_slots == {"drivers", "circuit", "before_year"}
    return r.entities


# --------------------------------------------------------------------------- the cache table, row by row
def test_and_in_2020_keeps_intent_and_driver_replaces_time():
    cache = start_cache()
    r = merge(cache, DRIVER_PERFORMANCE, ext(["year_from", "year_to"], year_from=2020, year_to=2020),
              pred(UNSURE, names_intent=False))
    assert r.action == PROCEED and r.is_followup and r.intent == DRIVER_PERFORMANCE
    assert r.entities.drivers == [HAMILTON] and r.entities.circuit == SILVERSTONE
    assert (r.entities.year_from, r.entities.year_to, r.entities.before_year) == (2020, 2020, None)


def test_what_about_norris_replaces_driver_keeps_season():
    cache = Entities(drivers=[HAMILTON], year_from=2021, year_to=2021)
    r = merge(cache, DRIVER_PERFORMANCE, ext(["drivers"], drivers=[NORRIS]), pred(UNSURE, names_intent=False))
    assert r.intent == DRIVER_PERFORMANCE and r.entities.drivers == [NORRIS]
    assert r.entities.year_from == 2021 and r.changed_slots == {"drivers"}


def test_bare_year_reuses_cached_driver():
    cache = Entities(drivers=[NORRIS], year_from=2021, year_to=2021)
    r = merge(cache, DRIVER_PERFORMANCE, ext(["year_from", "year_to"], year_from=2021, year_to=2021),
              pred(UNSURE, names_intent=False))
    assert r.entities.drivers == [NORRIS] and r.changed_slots == set()   # same year: nothing changed


def test_he_in_2019_new_intent_cue_reuses_cached_driver():
    cache = start_cache()
    assert refers_back("How many points did he score in 2019?")
    r = merge(cache, DRIVER_PERFORMANCE, ext(["year_from", "year_to"], year_from=2019, year_to=2019),
              pred(DRIVER_PERFORMANCE), points_back=True)
    assert not r.is_followup and r.entities.drivers == [HAMILTON] and r.entities.year_from == 2019


def test_new_complete_question_starts_from_an_empty_cache():
    # "Who has won the most races at Spa?" after a 2021 question about Mick Schumacher: the season and the driver
    # must not narrow the new question (the integration test found the stale 2021 season in the Spa query)
    spa = {"circuitId": 13, "name": "Circuit de Spa-Francorchamps"}
    cache = Entities(drivers=[HAMILTON], year_from=2021, year_to=2021)
    assert not refers_back("Who has won the most races at Spa?")
    r = merge(cache, DRIVER_PERFORMANCE, ext(["circuit"], circuit=spa), pred(RACE_CIRCUIT_FACTS))
    assert r.action == PROCEED and not r.carried
    assert r.entities.circuit == spa and r.entities.drivers == [] and r.entities.year_from is None
    assert {"drivers", "year_from", "year_to", "circuit"} <= r.changed_slots


def test_refers_back_words():
    assert refers_back("Who won there in 2019?") and refers_back("What about that race?")
    assert refers_back("How did his teammate do?")
    assert not refers_back("How many races were there in 2010?") and not refers_back("Is there a race in Monaco?")
    assert not refers_back("Who has won the most races at Monza?")


def test_out_of_scope_never_clears_cache():
    cache = start_cache()
    r = merge(cache, DRIVER_PERFORMANCE, ext(), pred(OUT_OF_SCOPE))
    assert r.action == REFUSE and r.entities == cache and not r.changed_slots
    # and the next follow-up still works from the untouched cache
    r2 = merge(r.entities, DRIVER_PERFORMANCE, ext(["year_from", "year_to"], year_from=2021, year_to=2021),
               pred(UNSURE, names_intent=False))
    assert r2.entities.drivers == [HAMILTON] and r2.intent == DRIVER_PERFORMANCE


def test_new_intent_reuses_unnamed_slots():
    cache = Entities(drivers=[HAMILTON], year_from=2021, year_to=2021)
    r = merge(cache, DRIVER_PERFORMANCE, ext(), pred(PIT_STOPS))
    assert r.intent == PIT_STOPS and r.entities.drivers == [HAMILTON] and r.entities.year_from == 2021


# --------------------------------------------------------------------------- unsure and ambiguity
def test_unsure_without_context_asks_to_rephrase():
    r = merge(Entities(), None, ext(), pred(UNSURE, names_intent=False))
    assert r.action == ASK_REPHRASE


def test_followup_needs_a_named_slot():
    r = merge(Entities(drivers=[HAMILTON]), DRIVER_PERFORMANCE, ext(), pred(UNSURE, names_intent=False))
    assert r.action == ASK_REPHRASE      # "hmm?" names nothing, so it is not treated as a follow-up


def test_ambiguous_name_asks_and_leaves_cache():
    e = stubs.extract("How many wins did Schumacher get in 2004?")
    cache = Entities(drivers=[HAMILTON])
    r = merge(cache, None, e, stubs.classify("How many wins did Schumacher get in 2004?"))
    assert r.action == ASK_AMBIGUOUS and r.ambiguous_slot == "drivers" and len(r.candidates) == 3
    assert r.entities == cache
    q = clarifying_question(r.ambiguous_slot, r.candidates)
    assert "Michael Schumacher (1991-2012)" in q and "3." in q


def test_clarification_round_trip():
    text = "How many wins did Schumacher get in 2004?"
    e = stubs.extract(text)
    pending = PendingClarification(kind="ambiguous", slot="drivers", candidates=e.ambiguous["drivers"],
                                   intent=DRIVER_PERFORMANCE, original_text=text, extraction=e)
    for reply, expected in [("Michael", 30), ("2", 23), ("Mick Schumacher", 854), ("michael schumacher.", 30)]:
        chosen = pick_candidate(reply, pending.candidates)
        assert chosen and chosen["driverId"] == expected, reply
    assert pick_candidate("Schumacher", pending.candidates) is None      # still ambiguous: ask again
    assert pick_candidate("Senna", pending.candidates) is None
    done = resolve_ambiguity(pending, pick_candidate("Michael", pending.candidates))
    assert not done.ambiguous and done.entities.drivers[0]["driverId"] == 30 and done.entities.year_from == 2004
    r = merge(Entities(), None, done, pred(DRIVER_PERFORMANCE))
    assert r.action == PROCEED and r.entities.drivers[0]["name"] == "Michael Schumacher"


# --------------------------------------------------------------------------- stub chain (spec examples)
def test_spec_followup_chain_with_stubs():
    st = SessionState()
    turns = [
        ("How many wins did Hamilton have at Silverstone before 2020?", DRIVER_PERFORMANCE, "Lewis Hamilton", None, 2020),
        ("And in 2020?", DRIVER_PERFORMANCE, "Lewis Hamilton", 2020, None),
        ("What about Norris?", DRIVER_PERFORMANCE, "Lando Norris", 2020, None),
        ("2021?", DRIVER_PERFORMANCE, "Lando Norris", 2021, None),
        ("How many points did he score in 2019?", DRIVER_PERFORMANCE, "Lando Norris", 2019, None),
        ("What is the capital of France?", OUT_OF_SCOPE, "Lando Norris", 2019, None),
    ]
    for text, intent, driver, year, before in turns:
        r = merge(st.cache, st.last_intent, stubs.extract(text), stubs.classify(text), points_back=refers_back(text))
        assert r.intent == intent, text
        if r.action == PROCEED:
            st.cache, st.last_intent = r.entities, r.intent
        assert st.cache.drivers[0]["name"] == driver, text
        assert st.cache.year_from == year and st.cache.before_year == before, text
    assert st.cache.circuit == SILVERSTONE            # never named again, kept all along


def test_stub_prediction_and_llm_failure_shapes():
    e = stubs.extract("Predict Norris at the 2024 Miami Grand Prix from P3")
    assert stubs.classify("Predict Norris at the 2024 Miami Grand Prix from P3").label == PODIUM_PREDICTION
    assert e.entities.race["raceId"] == 1126 and e.entities.features == {"grid_clean": 3}
    p = stubs.predict(e.entities)
    assert "grid_clean" not in p.defaulted and "qual_pos" in p.defaulted
    rr = stubs.run_retrieval(PIT_STOPS, stubs.extract("fastest pit stop in 2005").entities)
    assert rr.empty
    a = stubs.answer("q", stubs.run_retrieval(DRIVER_PERFORMANCE, Entities(drivers=[HAMILTON])), "stub-large-offline")
    assert a.error == "API connection error" and a.text.startswith("From the knowledge graph")


def test_race_and_circuit_or_season_replace_each_other():
    race = {"raceId": 1020, "name": "German Grand Prix", "year": 2019, "date": "2019-07-28"}
    cache = Entities(drivers=[HAMILTON], circuit=SILVERSTONE, year_from=2021, year_to=2021)
    r = merge(cache, DRIVER_PERFORMANCE, ext(["race"], race=race), pred(UNSURE, names_intent=False))
    assert r.entities.race == race and r.entities.circuit is None and r.entities.year_from is None
    assert r.entities.drivers == [HAMILTON]
    r2 = merge(r.entities, DRIVER_PERFORMANCE, ext(["year_from", "year_to"], year_from=2020, year_to=2020),
               pred(UNSURE, names_intent=False))
    assert r2.entities.race is None and r2.entities.year_from == 2020


def test_cached_season_narrows_an_ambiguous_surname_on_a_follow_up():
    lewis = {"driverId": 1, "name": "Lewis Hamilton", "first_year": 2007, "last_year": 2024}
    duncan = {"driverId": 708, "name": "Duncan Hamilton", "first_year": 1951, "last_year": 1953}
    cache = Entities(drivers=[{"driverId": 3, "name": "Nico Rosberg"}], year_from=2014, year_to=2014)
    follow = Extraction(entities=Entities(), named_slots={"drivers"}, ambiguous={"drivers": [lewis, duncan]})
    r = merge(cache, DRIVER_PERFORMANCE, follow, pred(UNSURE, names_intent=False))
    assert r.action == PROCEED and r.entities.drivers[0]["name"] == "Lewis Hamilton" and r.entities.year_from == 2014
    # no cached season: still asks
    r = merge(Entities(), DRIVER_PERFORMANCE, follow, pred(DRIVER_PERFORMANCE))
    assert r.action == ASK_AMBIGUOUS
