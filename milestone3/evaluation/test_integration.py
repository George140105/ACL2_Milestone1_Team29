"""Integration tests: the app on the real parts (spec 1.b, 5), with only the graph and the model provider faked.
Run from milestone3/:   python -m pytest evaluation/test_integration.py -q

The real extractor, rules classifier, router, templates, prediction module and LLM layer run; graph.run returns a
fixed row and providers.chat a fixed sentence, so no Neo4j and no API key is needed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import preprocessing  # noqa: E402
import retrieval  # noqa: E402
from contracts import API_ERROR, OUT_OF_SCOPE_MESSAGE  # noqa: E402
from llm import models, providers  # noqa: E402
from session import logger  # noqa: E402
from session.pipeline import RACE_YEAR_QUESTION, Settings, run_turn  # noqa: E402
from session.state import SessionState  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
ROW = [{"Driver": "Sebastian Vettel", "Wins": 3, "Points": 45.0}]
MODELS = models.COMPARED[:2]


@pytest.fixture(autouse=True)
def real_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STUB_PARTS", set())
    monkeypatch.setattr(preprocessing, "DEFAULT_METHOD", "rules")     # the embedding model is not needed here
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "turns.jsonl")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.setattr(retrieval.graph, "run", lambda cypher, params: [dict(r) for r in ROW])
    monkeypatch.setattr(retrieval.graph, "run_paths", lambda *a, **k: None)
    import prediction.explain_context as ec
    monkeypatch.setattr(ec, "facts", lambda e: [])
    monkeypatch.setattr(providers, "chat", lambda model_id, messages, max_tokens=400:
                        (f"Sebastian Vettel won 3 races ({model_id}).", 100, 10, 0.1))


def chat(*turns, models_=MODELS):
    st, s = SessionState(), Settings(models=list(models_), intent_method="rules")
    for t in turns:
        run_turn(st, t, s)
    return st


# ---------------------------------------------------------------- a race named without a season
def test_race_without_year_asks_for_the_season_then_answers():
    st = chat("Who won the German Grand Prix?")
    assert st.messages[-1]["kind"] == "clarify" and st.messages[-1]["content"] == RACE_YEAR_QUESTION
    assert st.pending.kind == "race_year"
    run_turn(st, "2019", Settings(models=list(MODELS), intent_method="rules"))
    item = st.messages[-1]
    assert item["kind"] == "answer" and item["trace"]["template_id"] == "race_circuit_facts.race_podium"
    assert item["trace"]["entities"]["race"]["year"] == 2019 and st.pending is None


def test_a_range_is_not_a_season_and_a_new_question_drops_the_pending_one():
    st = chat("Who was on pole at the Monaco Grand Prix?", "from 2010 to 2012")
    assert st.messages[-1]["content"] == RACE_YEAR_QUESTION                     # asked again
    run_turn(st, "How many wins did Lando Norris get in 2024?", Settings(models=[], intent_method="rules"))
    trace = st.messages[-1]["trace"]
    assert st.pending is None and trace["template_id"] == "driver_performance.season_summary"


def test_prediction_with_a_race_but_no_year_asks_first():
    st = chat("Predict Norris at the British Grand Prix", "2024")
    assert [m["kind"] for m in st.messages if m["role"] == "assistant"] == ["clarify", "handoff"]
    assert st.prediction_request.race["year"] == 2024 and st.prediction_request.drivers[0]["name"] == "Lando Norris"


def test_routes_fixed_during_integration():
    assert chat("Who won at Monza?").messages[-1]["trace"]["template_id"] == "race_circuit_facts.circuit_winners"
    st = chat("Compare Leclerc and Sainz's points in 2022", "What about in qualifying?")
    assert st.messages[-1]["trace"]["template_id"] == "head_to_head.quali_compare"


# ---------------------------------------------------------------- answers, failures, follow-ups
def test_two_models_answer_side_by_side_with_their_ids():
    item = chat("How many wins did Sebastian Vettel get in 2013?").messages[-1]
    assert [a.model for a in item["answers"]] == MODELS and all(a.error is None for a in item["answers"])
    assert item["trace"]["cypher"] and item["trace"]["rows"] == ROW


def test_failed_calls_show_only_api_error_and_the_figures(monkeypatch):
    def down(*a, **k):
        raise ConnectionError("provider unreachable")
    monkeypatch.setattr(providers, "chat", down)
    item = chat("How many wins did Sebastian Vettel get in 2013?").messages[-1]
    assert [a.error for a in item["answers"]] == [API_ERROR, API_ERROR]
    assert all("Wins: 3" in a.text for a in item["answers"])                # the reading of the retrieved rows


def test_follow_up_uses_the_cache_and_refusals_have_no_trace():
    st = chat("How many wins did Sebastian Vettel get in 2013?", "And in 2012?")
    trace = st.messages[-1]["trace"]
    assert trace["followup"] and trace["entities"]["drivers"][0]["name"] == "Sebastian Vettel"
    assert trace["entities"]["year_from"] == 2012
    run_turn(st, "What is the capital of France?", Settings(models=list(MODELS), intent_method="rules"))
    assert st.messages[-1]["content"] == OUT_OF_SCOPE_MESSAGE and st.messages[-1]["trace"] is None


# ---------------------------------------------------------------- the Streamlit app itself
def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_app_runs_on_the_real_parts():
    at = _app()
    assert not at.exception
    assert not [w for w in at.sidebar.warning if "Stub" in w.value]           # no stub warning any more
    at.chat_input[0].set_value("How many wins did Sebastian Vettel get in 2013?").run()
    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    assert all(f"`{m}`" in captions for m in models.MODEL_IDS[:2])            # each answer labelled with its model
    assert any(e.label == "Retrieval trace" for e in at.expander)


def test_app_refusal_and_api_error(monkeypatch):
    at = _app()
    at.chat_input[0].set_value("What is the capital of France?").run()
    assert not at.exception and not any(e.label == "Retrieval trace" for e in at.expander)

    def down(*a, **k):
        raise ConnectionError("provider unreachable")
    monkeypatch.setattr(providers, "chat", down)
    at.chat_input[0].set_value("How many wins did Sebastian Vettel get in 2013?").run()
    assert not at.exception
    assert [e.value for e in at.error].count(API_ERROR) == 2                 # both columns, nothing else
