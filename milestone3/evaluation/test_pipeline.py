"""End-to-end tests of one chat turn on the stubs, plus the turn log. Run from milestone3/:
    python -m pytest evaluation/test_pipeline.py -q
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from contracts import NO_DATA_MESSAGE, OUT_OF_SCOPE_MESSAGE, REPHRASE_MESSAGE  # noqa: E402
from session import logger  # noqa: E402
from session.pipeline import Settings, run_turn  # noqa: E402
from session.state import SessionState  # noqa: E402

SETTINGS = Settings(models=["stub-large", "stub-small"], few_shot=True, intent_method="rules")


@pytest.fixture(autouse=True)
def stubs_and_tmp_log(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STUB_PARTS", {"preprocessing", "retrieval", "prediction", "llm"})
    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "turns.jsonl")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    yield tmp_path / "turns.jsonl"


def last(state):
    return state.messages[-1]


def test_answer_has_two_models_and_trace(stubs_and_tmp_log):
    st = SessionState()
    run_turn(st, "How many wins did Hamilton have at Silverstone before 2020?", SETTINGS)
    item = last(st)
    assert item["kind"] == "answer" and [a.model for a in item["answers"]] == ["stub-large", "stub-small"]
    assert item["trace"]["template_id"] and item["trace"]["cypher"] and item["trace"]["rows"]
    line = json.loads(stubs_and_tmp_log.read_text().splitlines()[-1])
    assert set(logger.FIELDS) <= set(line) and line["kind"] == "answer" and len(line["models"]) == 2
    assert {"prompt", "answer", "latency_s", "input_tokens", "output_tokens"} <= set(line["models"][0])


def test_followups_and_out_of_scope_keep_cache():
    st = SessionState()
    for text in ["How many wins did Hamilton have at Silverstone before 2020?", "And in 2020?", "What about Norris?",
                 "What is the capital of France?"]:
        run_turn(st, text, SETTINGS)
    assert last(st)["kind"] == "refusal" and last(st)["content"] == OUT_OF_SCOPE_MESSAGE
    assert last(st)["trace"] is None                                    # refusals show no trace
    assert st.cache.drivers[0]["name"] == "Lando Norris" and st.cache.year_from == 2020
    run_turn(st, "2021?", SETTINGS)
    assert last(st)["kind"] == "answer" and last(st)["trace"]["params"]["year_from"] == 2021


def test_ambiguous_clarification_round_trip():
    st = SessionState()
    run_turn(st, "How many wins did Schumacher get in 2004?", SETTINGS)
    assert last(st)["kind"] == "clarify" and st.pending and st.pending.kind == "ambiguous"
    run_turn(st, "Schumacher", SETTINGS)                                # still ambiguous: asked again
    assert last(st)["kind"] == "clarify" and st.pending
    run_turn(st, "Michael", SETTINGS)
    assert st.pending is None and last(st)["kind"] == "answer"
    assert st.cache.drivers[0]["driverId"] == 30 and st.cache.year_from == 2004
    assert [m["role"] for m in st.messages].count("user") == 3         # all in one thread


def test_new_question_drops_pending_clarification():
    st = SessionState()
    run_turn(st, "How many wins did Schumacher get in 2004?", SETTINGS)
    run_turn(st, "Who won the 2019 German Grand Prix?", SETTINGS)
    assert st.pending is None and last(st)["kind"] == "answer" and last(st)["trace"]["subgraph"]


def test_missing_slot_round_trip():
    st = SessionState()
    run_turn(st, "What were the championship standings?", SETTINGS)    # season_history needs a season
    assert last(st)["kind"] == "clarify" and st.pending.kind == "missing" and st.pending.slot == "year_from"
    run_turn(st, "2021", SETTINGS)
    assert st.pending is None and last(st)["kind"] == "answer" and last(st)["trace"]["params"]["year_from"] == 2021


def test_empty_result_and_rephrase():
    st = SessionState()
    run_turn(st, "What was the fastest pit stop in 2005?", SETTINGS)
    assert last(st)["kind"] == "nodata" and last(st)["content"] == NO_DATA_MESSAGE and not last(st)["answers"]
    run_turn(SessionState(), "hmm", SETTINGS)
    st2 = SessionState()
    run_turn(st2, "hmm", SETTINGS)
    assert last(st2)["content"] == REPHRASE_MESSAGE


def test_llm_failure_shows_only_api_error_and_rows():
    st = SessionState()
    run_turn(st, "How many wins did Hamilton have in 2019?",
             Settings(models=["stub-large", "stub-large-offline"], intent_method="rules"))
    ok, failed = last(st)["answers"]
    assert ok.error is None and failed.error == "API connection error"
    assert failed.text.startswith("From the knowledge graph")


def test_prediction_handoff_prefills():
    st = SessionState()
    run_turn(st, "Predict Norris at the 2024 Miami Grand Prix from P3", SETTINGS)
    assert last(st)["kind"] == "handoff"
    req = st.prediction_request
    assert req.drivers[0]["driverId"] == 846 and req.race["raceId"] == 1126 and req.features == {"grid_clean": 3}


def test_every_turn_logged(stubs_and_tmp_log):
    st = SessionState()
    for text in ["How many wins did Schumacher get in 2004?", "Michael", "What is the capital of France?", "hmm"]:
        run_turn(st, text, SETTINGS)
    kinds = [json.loads(l)["kind"] for l in stubs_and_tmp_log.read_text().splitlines()]
    assert kinds == ["clarify", "answer", "refusal", "rephrase"]


def test_prediction_request_carries_no_stale_slots():
    st = SessionState()
    run_turn(st, "How many wins did Hamilton have at Silverstone before 2020?", SETTINGS)
    run_turn(st, "Predict Norris at the 2024 Miami Grand Prix from P3", SETTINGS)
    req = st.prediction_request
    assert req.circuit is None and req.before_year is None and req.year_from is None
    assert req.drivers[0]["name"] == "Lando Norris" and req.race["raceId"] == 1126
