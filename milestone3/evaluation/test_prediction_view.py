"""Tests for manual-input validation and the prediction view (spec 4.a, 5). Run from milestone3/:
    python -m pytest evaluation/test_prediction_view.py -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
APP = str(Path(__file__).resolve().parents[1] / "app.py")

from session.stubs import STUB_FEATURE_SPEC as SPEC  # noqa: E402
from session.validation import validate  # noqa: E402

@pytest.fixture(autouse=True)
def stub_parts(monkeypatch):
    """These UI tests drive the app on the canned stub data (the app itself runs on the real parts)."""
    import config
    monkeypatch.setattr(config, "STUB_PARTS", {"preprocessing", "retrieval", "prediction", "llm"})


GOOD = {"grid_clean": 3, "qual_pos": 3, "reached_q3": 1, "drv_podium_rate_20": 0.4, "con_podium_rate_20": 0.3,
        "drv_standing_pos_before": 4}


# --------------------------------------------------------------------------- validation rules
def test_valid_row_has_no_errors():
    assert validate(GOOD, SPEC) == []


@pytest.mark.parametrize("name, value, words", [
    ("grid_clean", 40, "between 1 to 26"),
    ("grid_clean", 0, "between 1 to 26"),
    ("grid_clean", 2.5, "whole number"),
    ("drv_podium_rate_20", 1.4, "between 0 to 1"),
    ("qual_pos", None, "missing"),
    ("qual_pos", float("nan"), "missing"),
    ("reached_q3", 2, "yes or no"),
    ("drv_standing_pos_before", "fourth", "must be a number"),
])
def test_bad_values_are_refused_with_a_clear_message(name, value, words):
    errors = validate({**GOOD, name: value}, SPEC)
    assert len(errors) == 1 and words in errors[0]
    label = next(f["label"] for f in SPEC if f["name"] == name)
    assert errors[0].startswith(label)


def test_derived_features_are_not_inputs():
    assert validate({k: v for k, v in GOOD.items()}, SPEC) == []          # grid_minus_qual never required


# --------------------------------------------------------------------------- the view, driven through Streamlit
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=30).run()


def test_chat_handoff_prefills_and_predicts():
    at = _app()
    at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix from P3").run()
    assert not at.exception and at.sidebar.radio(key="view").value == "Prediction"
    assert at.number_input(key="pf_grid_clean").value == 3                 # stated in chat
    assert at.number_input(key="pf_drv_standing_pos_before").value == 4    # "from the data" in the stub
    captions = [c.value for c in at.caption]
    assert "from your message" in captions and any("default (training median)" in c for c in captions)
    at.button(key="predict").click().run()                                            # Predict
    assert not at.exception and not at.error
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Predicted class"] in ("Podium", "No podium") and metrics["Actual finish"] == "P3"
    assert metrics["Podium probability"].endswith("%")


def test_out_of_range_value_is_refused_without_a_probability():
    at = _app()
    at.sidebar.radio(key="view").set_value("Prediction").run()
    at.number_input(key="pf_grid_clean").set_value(40).run()
    at.button(key="predict").click().run()
    assert any("Starting grid position must be between 1 to 26" in e.value for e in at.error)
    assert not at.metric                                                   # no probability shown


def test_editing_a_value_changes_its_tag_and_the_result():
    at = _app()
    at.sidebar.radio(key="view").set_value("Prediction").run()
    at.button(key="predict").click().run()
    p_default = {m.label: m.value for m in at.metric}["Podium probability"]
    at.number_input(key="pf_grid_clean").set_value(1).run()
    assert "entered by you" in [c.value for c in at.caption]
    at.button(key="predict").click().run()
    assert {m.label: m.value for m in at.metric}["Podium probability"] != p_default


def test_failed_explanation_model_shows_only_api_error():
    at = _app()
    at.sidebar.radio(key="view").set_value("Prediction").run()
    at.sidebar.selectbox(key="explain_model").set_value("stub-large-offline").run()
    at.button(key="predict").click().run()
    assert [e.value for e in at.error] == ["API connection error"]
    assert at.metric                                                       # the prediction itself still shows
