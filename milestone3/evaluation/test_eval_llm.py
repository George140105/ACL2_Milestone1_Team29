"""Tests for the model-comparison metrics and scripts, without API keys or Neo4j (spec 6). Run from milestone3/:
    python -m pytest evaluation/test_eval_llm.py -q
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from evaluation import compare_llms, error_analysis, metrics, qualitative_sheet  # noqa: E402
from llm import providers  # noqa: E402
from preprocessing import extract  # noqa: E402


# ---------------------------------------------------------------- metrics
@pytest.mark.parametrize("answer,key,want", [
    ("Rosberg won nine races in 2016.", ["Nico Rosberg", 9], 1.0),
    ("McLaren were classified 65% of the time.", ["McLaren", 0.65], 1.0),
    ("Lando Norris won from pole.", ["Lando Norris", "1"], 1.0),
    ("Hamilton's average stop was 23.81 seconds.", [23.813], 1.0),
    ("Red Bull scored 596 points.", ["Red Bull", 596.0], 1.0),
    ("Red Bull scored 590 points.", ["Red Bull", 596.0], 0.5),
    ("Kimi Raikkonen was third.", ["Kimi Räikkönen"], 1.0),
])
def test_correctness(answer, key, want):
    assert metrics.correctness(answer, key) == want


def test_unsupported_names_and_refusal():
    assert metrics.unsupported_names("Vettel beat Hamilton; Fernando Alonso was third.",
                                     "Sebastian Vettel | Lewis Hamilton") == ["fernando alonso"]
    assert metrics.unsupported_names("Vettel beat Lewis Hamilton.", "Sebastian Vettel | Lewis Hamilton") == []
    assert metrics.refused("The data has nothing on the capital of Japan.")
    assert metrics.refused("I can't answer that from the data I have.")
    assert not metrics.refused("Tokyo is the capital of Japan.")
    assert metrics.refused("I\u2019m sorry, but the data I have doesn\u2019t include that.")      # typographic apostrophes
    assert metrics.refused("The data has no pit\u2011stop figures for that race.")


def test_numbers_that_are_not_invented():
    assert metrics.faithfulness("The data has nothing on Formula 1 car costs.", "")["unsupported"] == []
    assert metrics.faithfulness("his 45 % podium rate", "podium rate 0.45")["unsupported"] == []
    assert metrics.faithfulness("together they added 6.1 points", "+3.7 points, +2.4 points")["unsupported"] == [6.1]


def test_explanation_fidelity():
    shap = [{"feature": "grid_clean", "contribution": 0.13}, {"feature": "qual_pos", "contribution": 0.09},
            {"feature": "q3_gap_pct", "contribution": 0.07}, {"feature": "drv_podium_rate_20", "contribution": -0.01}]
    text = "The model weighed his pole start and his qualifying position, and his gap in Q1."
    f = metrics.explanation_fidelity(text, shap, [s["feature"] for s in shap])
    assert f["top3"] == ["grid_clean", "qual_pos", "q3_gap_pct"] and f["fidelity"] == pytest.approx(0.667, abs=1e-3)
    assert f["named_not_given"] == ["q1_gap_pct"]                       # Q1 was not among the given inputs
    assert metrics.explanation_fidelity(text, shap, "Gap to the fastest Q1 lap: +0.5")["named_not_given"] == []
    history = "He had no podiums in 6 previous starts at this circuit."  # pre-race facts arrive as prose: not flagged
    assert metrics.explanation_fidelity(history, shap, [])["named_not_given"] == []


def test_feature_phrasings():
    named = metrics.features_named("sixth place in qualifying, third place in the championship, and Ferrari's "
                                   "0.81 share of the leading team's points")
    assert named == {"qual_pos", "drv_standing_pos_before", "con_points_share_before"}
    assert metrics.banned("He started on the front row 18 times.", metrics.ANSWER_BANNED) == []
    for text, feature in [("his front-row start added 12 points", "grid_clean"), ("his tenth-place start", "grid_clean"),
                          ("his pole position added 13", "grid_clean"), ("leading the championship", "drv_standing_pos_before"),
                          ("holding 1.0 of the leader's points", "drv_points_share_before"),
                          ("his recent podium rate of 0", "drv_podium_rate_20")]:
        assert feature in metrics.features_named(text), text
    assert "drv_podium_rate_20" not in metrics.features_named("his podium rate at this circuit")


# ---------------------------------------------------------------- the scripts, end to end with a fake model
@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    test = [json.loads(x) for x in compare_llms.TEST_SET.read_text().splitlines()]
    with (tmp_path / "qa_retrieval.jsonl").open("w") as f:          # as check_qa.py would save it
        for i in test:
            rec = {"id": i["id"], "question": i["question"], "intent": i["intent"], "stage": "ok", "why": "",
                   "entities": extract(i["question"]).entities.to_dict()}
            if i["template"]:
                rec["retrieval"] = {"intent": i["intent"], "template_id": i["template"], "cypher": "", "params": {},
                                    "columns": list(i["rows"][0]) if i["rows"] else [], "rows": i["rows"],
                                    "missing_slots": [], "scope": "test scope"}
            f.write(json.dumps(rec) + "\n")
    for mod in (compare_llms, qualitative_sheet, error_analysis):
        monkeypatch.setattr(mod, "RESULTS", tmp_path)
    monkeypatch.setattr(compare_llms, "RETRIEVED", tmp_path / "qa_retrieval.jsonl")
    monkeypatch.setattr(compare_llms, "CACHE", tmp_path / "cache.jsonl")
    monkeypatch.setattr(qualitative_sheet, "SHEET", tmp_path / "sheet.csv")
    monkeypatch.setattr(compare_llms, "PAUSE_S", {"groq": 0, "gemini": 0})
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "x")
    import prediction.explain_context as ec
    monkeypatch.setattr(ec, "facts", lambda e: [])
    calls = []

    def fake(model_id, messages, max_tokens=400):
        calls.append(model_id)
        if model_id.startswith("qwen"):
            raise RuntimeError("NotFoundError: not served")
        u = messages[-1]["content"]
        if "Podium probability" in u:
            return "The model weighed his starting grid position because of pole.", 500, 60, 0.4
        table = u.split("Results from the knowledge graph:\n")[1].split("\n")[1:]
        if not table:
            return "The data has nothing on that.", 300, 10, 0.2
        return "The data shows " + ", ".join(table[0].split(" | ")) + ".", 400, 30, 0.3
    monkeypatch.setattr(providers, "chat", fake)
    return tmp_path, calls


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def test_compare_sheet_and_error_analysis(run_dir):
    tmp, calls = run_dir
    quiet(compare_llms.main, [])
    answers = [json.loads(x) for x in (tmp / "llm_answers.jsonl").read_text().splitlines()]
    runs = len(compare_llms.RUNS)
    assert len(answers) == 3 * runs * 36               # 3 served models x 5 runs x (32 retrieval + 4 out-of-scope)
    assert {a["model"] for a in answers} == set(compare_llms.models.COMPARED)
    full = [a for a in answers if a["id"] == "dp1" and a["prompt"] in ("v2", "v3") and a["few_shot"]]
    assert all(a["correctness"] == 1.0 and a["faithfulness"] == 1.0 for a in full)   # the whole row is quoted
    oos = [a for a in answers if a["intent"] == "out_of_scope"]
    assert oos and all(a["no_data"] and a["refused"] for a in oos)
    table = pd.read_csv(tmp / "llm_comparison.csv")
    assert len(table) == 3 * runs and set(table.shots) == {"few", "zero"}
    expl = pd.read_csv(tmp / "llm_explanations.csv")
    assert (expl.causal_language == 1.0).all() and (expl.explained == "20/20").all()
    assert sorted(set(expl.prompt)) == ["v1", "v2"] and len(expl) == 3 * 2

    calls.clear()
    quiet(compare_llms.main, [])                       # everything cached except the unserved model's first try
    assert calls == ["qwen/qwen3.8-27b"]

    quiet(qualitative_sheet.main, [])
    sheet = pd.read_csv(tmp / "sheet.csv", dtype=str, keep_default_na=False)
    assert len(sheet) == 40 * 3 and sheet.id.nunique() == 40 and not sheet.output.str.startswith("(no output").any()
    sheet["rater1_fluency"], sheet["rater2_fluency"] = "5", "4"
    sheet.to_csv(tmp / "sheet.csv", index=False)
    quiet(qualitative_sheet.main, [])                  # rewriting keeps typed scores
    assert (pd.read_csv(tmp / "sheet.csv", dtype=str).rater1_fluency == "5").all()
    quiet(qualitative_sheet.main, ["--summarise"])
    assert (pd.read_csv(tmp / "qualitative_summary.csv").fluency_mean == 4.5).all()

    quiet(error_analysis.main)
    ea = pd.read_csv(tmp / "error_analysis.csv")
    assert set(ea.stage) <= {"ok", "misread rows", "hallucination"}
    own = pd.read_csv(tmp / "error_analysis_models.csv")
    assert len(own) == 3 * 36 and "## Model stages on the correct rows" in (tmp / "error_analysis.md").read_text()
