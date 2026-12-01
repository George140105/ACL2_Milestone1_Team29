"""Tests for the question-answering test set and its checker, without Neo4j (spec 6). Run from milestone3/:
    python -m pytest evaluation/test_qa.py -q
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contracts as c  # noqa: E402
from evaluation import check_qa, gold  # noqa: E402
from evaluation.retrieval_cases import CASES  # noqa: E402
from preprocessing import extract  # noqa: E402
from preprocessing.intent_examples import EXAMPLES  # noqa: E402
from retrieval.templates import T  # noqa: E402

ALL = check_qa.load()
ITEMS = [i for i in ALL if "turns" not in i]           # the 40 single questions
DIALOGUES = [i for i in ALL if "turns" in i]
BY_ID = {i["id"]: i for i in ALL}


def test_forty_questions_four_per_intent():
    assert len(ITEMS) == 40 and len(BY_ID) == 46
    for intent in c.INTENTS:
        assert sum(i["intent"] == intent for i in ITEMS) == 4, intent


def test_every_template_once_and_new_questions():
    templates = [i["template"] for i in ITEMS if i["template"]]
    assert sorted(templates) == sorted(T)                       # 32 templates, one question each
    seen = {q.lower() for q, *_ in CASES} | {t.lower() for ts in EXAMPLES.values() for t in ts}
    assert not [i["question"] for i in ITEMS if i["question"].lower() in seen]


def _close(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) < 1e-6
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_close, a, b))
    return a == b


def test_file_is_what_gold_builds():
    built = json.loads(json.dumps(gold.build(), default=str))
    bad = [b["id"] for b, i in zip(built, ALL) if not _close(b, i)]
    assert len(built) == len(ALL) and not bad, bad            # rerun python -m evaluation.gold after edits


def test_gold_entities_match_the_extractor():
    for i in ITEMS:
        if i["intent"] == c.OUT_OF_SCOPE:
            continue
        ok, why = check_qa.entities_ok(check_qa.entity_ids(extract(i["question"]).entities), i["gold_ids"])
        assert ok, (i["id"], why)


def test_gold_spot_checks():
    assert BY_ID["dp1"]["template_key"] == ["Nico Rosberg", 21, 385.0, 9, 16]
    assert BY_ID["dp1"]["key"] == ["Nico Rosberg", 9]                        # what the question asks for
    assert BY_ID["cp1"]["template_key"] == ["Red Bull", 19, 596.0, 13, 24]
    assert BY_ID["cp1"]["key"] == ["Red Bull", 596.0]
    assert BY_ID["rc1"]["key"] == ["Sebastian Vettel", "Lewis Hamilton", "Jenson Button"]
    assert BY_ID["qg2"]["key"] == [15]
    assert BY_ID["ps2"]["empty"] and BY_ID["ps2"]["rows"] == []     # pit-stop data starts in 2011
    assert BY_ID["pp1"]["m1_probability"] == pytest.approx(0.7455, abs=1e-4)
    assert BY_ID["pp2"]["features"] == {"grid_clean": 3} and BY_ID["pp2"]["m1_probability"] is None
    assert all(BY_ID[k]["refusal"] for k in ("oo1", "oo2", "oo3", "oo4"))


def test_every_retrieval_question_says_what_it_asks():
    assert {i["id"] for i in ITEMS if i["template"]} == set(gold.ASKS)
    for i in ITEMS:
        if i["template"] and not i["empty"]:
            assert i["key"], i["id"]


def test_neo4j_rounding_is_half_up():
    assert gold.rnd(0.6505, 3) == 0.651 and gold.rnd(2.675, 2) == 2.68


def test_rows_match():
    rows = BY_ID["cp3"]["rows"]
    assert check_qa.rows_match(rows, rows)[0]
    changed = [dict(rows[0], Races=rows[0]["Races"] + 1)] + rows[1:]
    ok, why = check_qa.rows_match(changed, rows)
    assert not ok and "Races" in why
    assert not check_qa.rows_match(rows[:1], rows)[0]
    names = BY_ID["rc2"]["rows"][0]["RaceNames"]
    assert check_qa.rows_match([dict(BY_ID["rc2"]["rows"][0], RaceNames=list(reversed(names))[:5])],
                               BY_ID["rc2"]["rows"])[0]


@pytest.fixture
def perfect_graph(monkeypatch):
    """The graph returns exactly the gold rows of the template that was run."""
    import retrieval
    by_template = {i["template"]: i["rows"] for i in ITEMS if i["template"]}
    monkeypatch.setattr(retrieval.graph, "run", lambda cypher, params: next(
        rows for tid, rows in by_template.items() if T[tid].cypher.strip() == cypher.strip()))
    monkeypatch.setattr(retrieval.graph, "run_paths", lambda *a, **k: None)
    monkeypatch.setattr(check_qa, "DEFAULT_METHOD", "rules")       # the embedding model is not needed here


def test_check_attributes_stages(perfect_graph):
    ok = check_qa.check(BY_ID["cp1"])
    assert ok["stage"] == "ok" and ok["oracle_rows_ok"] and ok["retrieval"]["rows"][0]["Points"] == 596.0
    assert check_qa.check(BY_ID["oo1"])["refused"]
    wrong_intent = check_qa.check(BY_ID["cp4"])                      # the rules classifier is unsure here
    assert wrong_intent["stage"] == "intent" and wrong_intent["oracle_rows_ok"]
    assert wrong_intent["retrieval"]["template_id"] == "constructor_performance.circuit_wins"


def test_tied_rows_may_come_back_in_any_order():
    rows = BY_ID["ps1"]["rows"]
    assert rows[3]["Seconds"] == rows[4]["Seconds"] == 24.168            # Norris and Latifi, same stop time
    swapped = rows[:3] + [rows[4], rows[3]]
    assert check_qa.rows_match(swapped, rows, "pit_stops.fastest_in_race")[0]
    assert not check_qa.rows_match(swapped, rows)[0]                      # without the template, order is strict
    wrong = rows[:3] + [dict(rows[3], Seconds=25.0), rows[4]]
    assert not check_qa.rows_match(wrong, rows, "pit_stops.fastest_in_race")[0]


def test_conversations_cover_ambiguity_and_follow_ups():
    assert len(DIALOGUES) == 6
    assert sum(d["expect"][0] == "clarify" for d in DIALOGUES) == 2          # ambiguous names the app must ask about
    assert sum(len(d["turns"]) == 2 and d["expect"] == ["answer", "answer"] for d in DIALOGUES) == 3   # follow-ups
    assert all(d["rows"] for d in DIALOGUES)
    assert BY_ID["da1"]["key"][:1] == ["Lewis Hamilton"] and BY_ID["da3"]["gold_ids"]["driverIds"] == [854]


def test_check_conversations(perfect_graph, monkeypatch):
    import retrieval
    recs = {}
    for d in DIALOGUES:                    # the fake graph answers every query of this conversation with its gold rows
        monkeypatch.setattr(retrieval.graph, "run", lambda cypher, params, rows=d["rows"]: rows)
        recs[d["id"]] = check_qa.check_dialogue(d)
    assert recs["da1"]["kinds"] == ["clarify", "answer"] and recs["da1"]["stage"] == "ok"
    assert recs["da3"]["kinds"] == ["answer"] and recs["da3"]["stage"] == "ok"        # the season settles it
    assert recs["df1"]["stage"] == "ok" and recs["df2"]["stage"] == "ok"
    # "What about in qualifying?" after a points comparison: the router now compares the two drivers' qualifying
    assert recs["df3"]["stage"] == "ok" and recs["df3"]["template"] == "head_to_head.quali_compare"


def test_wrong_reply_kinds_are_attributed(perfect_graph, monkeypatch):
    import session.pipeline as sp
    d = BY_ID["df1"]
    monkeypatch.setattr(check_qa, "DEFAULT_METHOD", "rules")
    real = sp.backends.classify
    monkeypatch.setattr(sp.backends, "classify", lambda text, method="rules": __import__("dataclasses").replace(
        real(text, method), label="podium_prediction"))                     # every turn misrouted to prediction
    rec = check_qa.check_dialogue(d)
    assert rec["kinds"] == ["clarify", "clarify"] and rec["stage"] == "intent"   # a prediction asks for the race first
