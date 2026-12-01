"""Tests for the prediction module (spec 4). No database needed. Run from milestone3/:
    python -m pytest evaluation/test_prediction.py -q
"""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from contracts import Entities  # noqa: E402
from prediction import FEATURE_SPEC, predict, prefill  # noqa: E402
from prediction.feature_spec import FEATURES  # noqa: E402
from prediction.predictor import base_value, global_importance  # noqa: E402
from session.validation import validate  # noqa: E402

TABLE = pd.read_csv(config.M1_OUTPUTS_DIR / "modeling_table.csv")
SAVED = pd.read_csv(config.M1_OUTPUTS_DIR / "test_predictions.csv")
TEST_ROWS = SAVED.sample(10, random_state=0)[["raceId", "driverId", "p_A4"]].itertuples(index=False)


def ents(race_id=None, driver_id=None, **features):
    return Entities(drivers=[{"driverId": driver_id, "name": "?"}] if driver_id else [],
                    race={"raceId": race_id, "name": "?", "year": 0} if race_id else None, features=features)


# --------------------------------------------------------------------------- the spec
def test_spec_shape_and_keys():
    assert [f["name"] for f in FEATURE_SPEC] == FEATURES and len(FEATURES) == 28
    keys = {"name", "label", "group", "kind", "unit", "help", "min", "max", "train_min", "train_max", "default",
            "optional", "derived"}
    for f in FEATURE_SPEC:
        assert keys <= set(f), f["name"]
        assert f["min"] <= f["default"] <= f["max"], f["name"]
        assert f["min"] <= f["train_min"] and f["train_max"] <= f["max"], f["name"]
    assert {f["name"] for f in FEATURE_SPEC if f["derived"]} == {"grid_minus_qual", "qual_missing"}


def test_every_real_row_fits_the_valid_ranges():
    for f in FEATURE_SPEC:
        col = TABLE[f["name"]].dropna()
        assert col.min() >= f["min"] - 1e-9 and col.max() <= f["max"] + 1e-9, f["name"]


# --------------------------------------------------------------------------- reproduction of Milestone 1
@pytest.mark.parametrize("race_id, driver_id, p_saved", list(TEST_ROWS))
def test_probability_matches_milestone1_exactly(race_id, driver_id, p_saved):
    r = predict(ents(race_id, driver_id))
    assert abs(r.probability - p_saved) < 1e-9
    assert r.threshold == pytest.approx(0.36) and r.predicted_podium == (r.probability >= 0.36)
    assert r.defaulted == []                              # every value came from the data


def test_shap_adds_up_to_the_probability():
    race_id, driver_id = 1126, 846                        # Norris, 2024 Miami (his first win)
    r = predict(ents(race_id, driver_id))
    from prediction.predictor import score
    p, base, contributions = score(r.features)
    assert abs(base + sum(c["contribution"] for c in contributions) - p) < 1e-3
    assert abs(base - base_value()) < 1e-12 and r.actual_finish == 1
    assert len(r.shap_top) == 8 and abs(r.shap_top[0]["contribution"]) >= abs(r.shap_top[-1]["contribution"])


def test_global_importance_matches_milestone1():
    g = {x["feature"]: x["share"] for x in global_importance()}
    assert g["grid_clean"] == pytest.approx(0.170, abs=1e-3) and g["qual_pos"] == pytest.approx(0.124, abs=1e-3)
    assert g["q3_gap_pct"] == pytest.approx(0.083, abs=1e-3)


# --------------------------------------------------------------------------- prefill and overrides
def test_prefill_sources():
    filled = prefill(ents(1126, 846, grid_clean=3))
    assert filled["grid_clean"] == {"value": 3, "source": "chat"}
    assert filled["drv_starts_prior"]["source"] == "data"
    assert "grid_minus_qual" not in filled and "qual_missing" not in filled
    manual = prefill(Entities())
    assert all(v["source"] == "default" for v in manual.values())
    race_only = prefill(ents(1126, None))
    assert race_only["season_opener"]["source"] == "data" and race_only["era_2009_13"]["value"] == 0


def test_override_changes_the_score_and_default_tracking():
    base = predict(Entities())
    assert set(base.defaulted) == {f["name"] for f in FEATURE_SPEC if not f["derived"]}
    values = {k: v["value"] for k, v in prefill(Entities()).items()}
    pole = predict(Entities(), overrides={**values, "grid_clean": 1, "qual_pos": 1})
    assert pole.probability > base.probability
    assert "grid_clean" not in pole.defaulted and "drv_starts_prior" in pole.defaulted
    assert pole.features["grid_minus_qual"] == 0 and pole.features["qual_missing"] == 0


def test_empty_optional_inputs_are_scored_as_missing():
    values = {k: v["value"] for k, v in prefill(Entities()).items()}
    r = predict(Entities(), overrides={**values, "qual_pos": None, "q3_gap_pct": None})
    assert math.isnan(r.features["qual_pos"]) and r.features["qual_missing"] == 1
    assert math.isnan(r.features["grid_minus_qual"])
    assert 0 <= r.probability <= 1


# --------------------------------------------------------------------------- the app's validation with the real spec
def test_validation_with_real_spec():
    values = {k: v["value"] for k, v in prefill(Entities()).items()}
    assert validate(values, FEATURE_SPEC) == []
    assert validate({**values, "q3_gap_pct": None, "qual_pos": None}, FEATURE_SPEC) == []   # optional: allowed
    errs = validate({**values, "grid_clean": None}, FEATURE_SPEC)
    assert len(errs) == 1 and "missing" in errs[0]                                         # required: refused
    errs = validate({**values, "grid_clean": 50}, FEATURE_SPEC)
    assert len(errs) == 1 and "between 1 to 34" in errs[0]


# --------------------------------------------------------------------------- the real module inside the app
def test_prediction_view_with_real_module(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(config, "STUB_PARTS", {"preprocessing", "retrieval", "llm"})     # real prediction/
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix from P3").run()
    assert not at.exception and at.sidebar.radio(key="view").value == "Prediction"
    assert at.number_input(key="pf_grid_clean").value == 3                    # stated in chat
    assert at.number_input(key="pf_drv_starts_prior").value > 100             # from the data
    at.button(key="predict").click().run()
    assert not at.exception and not at.error
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Actual finish"] == "P1"                                    # Norris won Miami 2024
    at.number_input(key="pf_grid_clean").set_value(50).run()
    at.button(key="predict").click().run()
    assert any("between 1 to 34" in e.value for e in at.error) and not at.metric


# --------------------------------------------------------------------------- graph facts (no database: queries captured)
def test_graph_facts_use_the_race_date_as_cutoff(monkeypatch):
    import retrieval.graph as g
    from prediction import explain_context
    seen = []

    def fake_run(cypher, params):
        seen.append(dict(params))
        return [{"Driver": "Lando Norris", "Circuit": "Miami", "Starts": 2, "Wins": 0, "Podiums": 1, "AvgFinish": 5.5,
                 "FirstYear": 2022, "LastYear": 2023, "ToSeason": 2024, "Points": 52.0, "Constructor": "McLaren",
                 "Classified": 40, "Entries": 44, "FromSeason": 2023, "Reliability": 0.909}]
    monkeypatch.setattr(g, "run", fake_run)
    out = explain_context.facts(ents(1126, 846))
    assert [f["template_id"] for f in out] == ["driver_performance.circuit_record", "driver_performance.season_summary",
                                               "constructor_performance.reliability"]
    assert all(p["beforeDate"] == "2024-05-05" for p in seen)               # strictly before the Miami race
    assert seen[0]["circuitId"] == 79 and seen[1]["yearFrom"] == seen[1]["yearTo"] == 2024
    assert seen[2]["constructorId"] == 1 and seen[2]["yearFrom"] == 2023
    assert out[0]["fact"].startswith("Before this race, Lando Norris had 2 starts")
    assert explain_context.facts(Entities()) == []                          # manual entry: no facts


def test_graph_facts_survive_an_unreachable_graph(monkeypatch):
    import retrieval.graph as g
    from prediction import explain_context

    def down(*_):
        raise ConnectionError("graph down")
    monkeypatch.setattr(g, "run", down)
    assert explain_context.facts(ents(1126, 846)) == []


def test_explain_cases_file():
    import json
    cases = json.loads((Path(__file__).with_name("explain_cases.json")).read_text())["cases"]
    assert len(cases) >= 5
    kinds = {c["expected"].get("predicted_podium") for c in cases}
    assert True in kinds and False in kinds
