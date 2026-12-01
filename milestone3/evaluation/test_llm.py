"""Tests for the language-model layer that need no API key or network (spec 3, 4.c). Run from milestone3/:
    python -m pytest evaluation/test_llm.py -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import llm  # noqa: E402
from contracts import API_ERROR, Entities, PredictionResult, RetrievalResult  # noqa: E402
from evaluation import metrics  # noqa: E402
from llm import fallback, models, prompts, providers  # noqa: E402

LECLERC = Entities(drivers=[{"driverId": 844, "name": "Charles Leclerc"}], year_from=2022, year_to=2022)
ROWS = RetrievalResult(
    intent="driver_performance", template_id="driver_performance.season_summary", cypher="MATCH ...", params={},
    columns=["Driver", "FromSeason", "ToSeason", "Starts", "Points", "Wins", "Podiums"],
    rows=[{"Driver": "Charles Leclerc", "FromSeason": 2022, "ToSeason": 2022, "Starts": 22, "Points": 291.0,
           "Wins": 3, "Podiums": 11}],
    scope="Races in the seasons asked about. Grand Prix points only: sprint-race points are not in the graph.")
PRED = PredictionResult(
    driver={"driverId": 830, "name": "Max Verstappen"}, race={"raceId": 1124, "name": "Japanese Grand Prix", "year": 2024},
    features={}, defaulted=["q1_gap_pct"], probability=0.826, threshold=0.36, predicted_podium=True, actual_finish=7,
    shap_top=[{"feature": "grid_clean", "value": 1, "contribution": 0.21},
              {"feature": "drv_podium_rate_20", "value": 0.8, "contribution": 0.15},
              {"feature": "pit_lane_start", "value": 0, "contribution": -0.01},
              {"feature": "q1_gap_pct", "value": 0.4, "contribution": -0.02}],
    shap_global=[{"feature": "grid_clean", "share": 0.17}, {"feature": "qual_pos", "share": 0.124}],
    graph_facts=[{"fact": "Max Verstappen had 9 starts at Suzuka before this race, with 2 wins."}])


@pytest.fixture
def fake_chat(monkeypatch):
    calls = []

    def chat(model_id, messages, max_tokens=400):
        calls.append((model_id, messages))
        return "Charles Leclerc took 3 wins in 2022.", 120, 12, 0.5
    monkeypatch.setattr(providers, "chat", chat)
    return calls


# ---------------------------------------------------------------- models
def test_three_production_models_of_different_families_and_sizes():
    assert len(models.COMPARED) >= 3
    compared = [models.BY_ID[m] for m in models.COMPARED]
    assert len({m["family"].split()[0] for m in compared}) >= 2 and len({m["size"] for m in compared}) == len(compared)
    assert {m["provider"] for m in models.MODELS} == {"groq", "gemini"}
    assert {models.BY_ID[m]["provider"] for m in models.COMPARED} == {"groq", "gemini"}   # two providers, so one outage leaves models standing
    assert not any("preview" in models.BY_ID[m]["family"] for m in models.COMPARED)
    assert not any(m.startswith("llama-") for m in models.MODEL_IDS)   # shut down on Groq's free tier


# ---------------------------------------------------------------- prompts
def test_answer_prompt_has_persona_context_and_rules():
    msgs = prompts.answer_messages("How did Leclerc do in 2022?", ROWS, LECLERC, few_shot=False)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "PitWall" in msgs[0]["content"] and "Quote every number exactly" in msgs[0]["content"]
    user = msgs[1]["content"]
    for part in ["Question: How did Leclerc do in 2022?", "driver_performance", "driver(s): Charles Leclerc",
                 "season: 2022", "sprint-race points", "Charles Leclerc | 2022 | 2022 | 22 | 291 | 3 | 11"]:
        assert part in user


def test_few_shot_adds_three_worked_examples_before_the_question():
    msgs = prompts.answer_messages("q", ROWS, LECLERC, few_shot=True)
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert msgs[-1]["content"].startswith("Question: q")


def test_few_shot_examples_quote_only_their_own_numbers():
    for ctx, ans in prompts.FEW_SHOT:
        assert metrics.faithfulness(ans, ctx)["faithfulness"] == 1.0, ans
        assert not metrics.banned(ans, metrics.ANSWER_BANNED)


def _season(df, races, driver_id, year):
    r = df[(df.driverId == driver_id) & df.raceId.isin(races[races.year == year].raceId)]
    return {"Starts": r.raceId.nunique(), "Points": float(r.points.sum()), "Wins": int((r.positionOrder == 1).sum()),
            "Podiums": int((r.positionOrder <= 3).sum())}


@pytest.mark.skipif(not (config.RAW_DIR / "results.csv").exists(), reason="raw CSVs not present")
def test_few_shot_examples_use_real_graph_values():
    res, races = pd.read_csv(config.RAW_DIR / "results.csv"), pd.read_csv(config.RAW_DIR / "races.csv")
    assert _season(res, races, 18, 2009) == {"Starts": 17, "Points": 95.0, "Wins": 6, "Podiums": 9}    # Button
    assert _season(res, races, 20, 2010) == {"Starts": 19, "Points": 256.0, "Wins": 5, "Podiums": 10}  # Vettel
    assert _season(res, races, 17, 2010) == {"Starts": 19, "Points": 242.0, "Wins": 4, "Podiums": 10}  # Webber


def test_explain_prompt_has_contributions_defaults_and_facts_but_not_the_result():
    msgs = prompts.explain_messages(PRED)
    user = msgs[-1]["content"]
    assert "Max Verstappen at the 2024 Japanese Grand Prix" in user and "82.6%" in user and "36%" in user
    assert "Starting grid position = 1: +21.0 percentage points" in user
    assert "Gap to the fastest Q1 lap = 0.4 % slower: -2.0 percentage points" in user
    assert "Inputs left at default values: Gap to the fastest Q1 lap" in user
    assert "9 starts at Suzuka" in user
    assert "grid_clean" not in user and "P7" not in user and "finished" not in user.lower()
    assert "Never say an input caused" in msgs[0]["content"]


def test_explain_prompt_handles_no_upward_inputs_and_no_facts():
    p = PredictionResult(**{**PRED.__dict__, "shap_top": [{"feature": "grid_clean", "value": 18, "contribution": -0.1}],
                            "graph_facts": [], "race": None, "driver": {}})
    user = prompts.explain_messages(p)[-1]["content"]
    assert "pushed the probability up:\n- none" in user and "- none available" in user
    assert "a driver entered by hand" in user


# ---------------------------------------------------------------- calls and failures
def test_answer_success_fills_the_contract(fake_chat):
    a = llm.answer("How did Leclerc do?", ROWS, models.COMPARED[0], few_shot=True, entities=LECLERC)
    assert a.error is None and a.text.startswith("Charles Leclerc") and a.model == models.COMPARED[0]
    assert a.input_tokens == 120 and a.output_tokens == 12 and a.latency_s == 0.5
    assert "[system]" in a.prompt and "Charles Leclerc | 2022" in a.prompt
    assert len(fake_chat[0][1]) == 8


def test_zero_shot_sends_no_examples(fake_chat):
    llm.answer("q", ROWS, models.COMPARED[1], few_shot=False)
    assert len(fake_chat[0][1]) == 2


def test_missing_key_falls_back_to_the_figures(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    a = llm.answer("q", ROWS, models.COMPARED[0])
    assert a.error == API_ERROR and "Points: 291;" in a.text and "sprint-race" in a.text
    assert "MissingKey" in llm.LAST_ERROR


def test_provider_exception_falls_back(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("timed out")
    monkeypatch.setattr(providers, "chat", boom)
    a = llm.explain(PRED, models.COMPARED[2])
    assert a.error == API_ERROR and "82.6%" in a.text and "Starting grid position" in a.text
    assert "less certain" in a.text and "TimeoutError" in llm.LAST_ERROR


def test_fallback_caps_long_results():
    many = RetrievalResult(**{**ROWS.__dict__, "rows": ROWS.rows * 15})
    assert "(and 5 more)" in fallback.answer_text(many)


def test_backends_route_to_llm_when_not_stubbed(monkeypatch, fake_chat):
    from session import backends
    monkeypatch.setattr(config, "STUB_PARTS", set())
    a = backends.answer("q", ROWS, models.COMPARED[0], True, LECLERC)
    assert a.error is None and "driver(s): Charles Leclerc" in fake_chat[0][1][-1]["content"]
    assert backends.available_models() == models.MODEL_IDS


# ---------------------------------------------------------------- metrics
def test_metrics_flag_invented_numbers_and_banned_words():
    s = metrics.score_answer("Leclerc won 4 races in 2022 according to the rows.", "2022 22 291.0 3 11",
                             {"Wins": 3, "Podiums": 11})
    assert s["unsupported"] == [4.0] and s["faithfulness"] == 0.5 and s["coverage"] == 0.0 and "rows" in s["banned"]
    e = metrics.score_explanation("Grid 1 added 21 points because of pole.", "+21.0 1")
    assert e["faithfulness"] == 1.0 and e["causal"] == ["because"]
    # a negative contribution reported as a reduction is supported; "narrow" is not the banned word "row"
    s = metrics.score_answer("A narrow edge: starting 8th lowered it by 2.1 points.", "8 -2.1")
    assert s["unsupported"] == [] and s["banned"] == []


def test_provider_strips_thinking_and_joins_lines(monkeypatch):
    from types import SimpleNamespace as NS
    resp = NS(choices=[NS(message=NS(content="<think>plan the answer</think>Verstappen won.  \nHe led 50 laps."),
                          finish_reason="stop")],
              usage=NS(prompt_tokens=10, completion_tokens=5))
    client = NS(chat=NS(completions=NS(create=lambda **k: resp)))
    monkeypatch.setattr(providers, "_client", lambda provider: client)
    text, tin, tout, _ = providers.chat("qwen/qwen3.8-27b", [{"role": "user", "content": "q"}])
    assert text == "Verstappen won. He led 50 laps." and (tin, tout) == (10, 5)


def test_prompt_versions_differ_only_in_the_arithmetic_rule():
    v1 = prompts.answer_messages("q", ROWS, few_shot=False, version="v1")[0]["content"]
    v2 = prompts.answer_messages("q", ROWS, few_shot=False, version="v2")[0]["content"]
    assert "margins" in v2 and "margins" not in v1 and "no greeting" in v2 and "greeting" not in v1
    assert v1.replace("do not compute new totals.", "") != v1
    assert prompts.PROMPT_VERSION == "v3"


def test_v3_scope_in_own_words_whole_numbers_and_follow_up_context():
    v2 = prompts.answer_messages("And in 2015?", ROWS, few_shot=True, version="v2")
    v3 = prompts.answer_messages("And in 2015?", ROWS, few_shot=True, version="v3",
                                 previous="How did Leclerc do in 2022?")
    assert "own words" in v3[0]["content"] and "own words" not in v2[0]["content"]
    assert "| 291.0 |" in v2[-1]["content"] and "| 291 |" in v3[-1]["content"]          # v1/v2 prompts unchanged
    assert "95.0" in v2[1]["content"] and "95.0" not in v3[1]["content"]                 # worked examples too
    assert v3[-1]["content"].startswith("Earlier question (context only, already answered): How did Leclerc do in 2022?")
    assert not v2[-1]["content"].startswith("Earlier question")                         # only when there is one


def test_gemini_key_missing_falls_back_but_groq_still_answers(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    a = llm.answer("q", ROWS, "gemini-3.5-flash-lite")
    assert a.error == API_ERROR and "GEMINI_API_KEY" in llm.LAST_ERROR
    assert not providers.has_key("gemini")


@pytest.mark.parametrize("content,reason", [("Verstappen won the race and", "stop"),
                                            ("Verstappen won.", "length"), ("", "stop")])
def test_cut_off_answers_raise_and_fall_back(monkeypatch, content, reason):
    from types import SimpleNamespace as NS
    resp = NS(choices=[NS(message=NS(content=content), finish_reason=reason)], usage=NS(prompt_tokens=1, completion_tokens=1))
    client = NS(chat=NS(completions=NS(create=lambda **k: resp)))
    monkeypatch.setattr(providers, "_client", lambda provider: client)
    with pytest.raises(providers.IncompleteAnswer):
        providers.chat("gemini-3.5-flash-lite", [{"role": "user", "content": "q"}])
    a = llm.answer("q", ROWS, "gemini-3.5-flash-lite")
    assert a.error == API_ERROR and "IncompleteAnswer" in llm.LAST_ERROR


def test_season_ranges_are_not_counted_as_numbers():
    assert metrics.numbers("47 of 50 entries in 2023\u201124 and 2023-24") == [47, 50, 2023, 2023]


def test_explanation_versions():
    v1, v2 = prompts.explain_messages(PRED, "v1"), prompts.explain_messages(PRED, "v2")
    assert [m["role"] for m in v1] == ["system", "user"]
    assert [m["role"] for m in v2] == ["system", "user", "assistant", "user"]          # one worked example
    assert "never add contributions together" in v2[0]["content"] and "never add" not in v1[0]["content"]
    assert v1[-1]["content"] == v2[-1]["content"] and prompts.EXPLAIN_VERSION == "v2"


def test_explanation_example_follows_its_own_rules():
    from evaluation import metrics
    ctx, ans = prompts.EXPLAIN_EXAMPLE
    assert metrics.faithfulness(ans, ctx)["unsupported"] == [] and not metrics.banned(ans, metrics.CAUSAL)
    assert 4 <= metrics.sentences(ans) <= 6
