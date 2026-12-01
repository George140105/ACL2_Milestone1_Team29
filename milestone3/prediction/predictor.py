"""Score one pre-race row with the saved Milestone 1 model and explain it live (spec 4.b). Owner: Member 2.

Nothing is fitted here. The preprocessing (median imputer with missing flags + scaler) and the random forest
(attempt A4) are loaded from models/ exactly as saved by the Milestone 1 run; the class uses the Milestone 1
threshold from model_card.joblib (0.36). The local explanation is SHAP's TreeExplainer on the transformed row,
the setup of Milestone 1 Section 6, with each missing-value flag column added into its base feature.
Contributions are in probability points (they add up to the probability, starting from the base rate).

The Milestone 1 "reduce" mode is deliberately not used: it trains reduced models for unknown inputs, which
the spec forbids inside the application. Unknown inputs use the training median instead.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from contracts import Entities, PredictionResult
from prediction import explain_context
from prediction.features import actual_finish, full_row, prefill, race_info
from prediction.feature_spec import FEATURES

GLOBAL_FILE = Path(__file__).with_name("global_importance.json")
TOP_K = 8


@lru_cache(maxsize=1)
def _model():
    import shap
    card = joblib.load(config.MODELS_DIR / "model_card.joblib")
    pre = joblib.load(config.MODELS_DIR / "preprocessing.joblib")
    rf = joblib.load(config.MODELS_DIR / config.DEPLOYED_MODEL_FILE)
    assert list(card["features"]) == FEATURES, "model_card features differ from the feature spec"
    base_of = [n.replace("missingindicator_", "") for n in card["pre_names"]]
    return pre, rf, float(card["thresholds"][config.DEPLOYED_MODEL]), shap.TreeExplainer(rf), base_of


@lru_cache(maxsize=1)
def global_importance() -> list[dict]:
    return json.loads(GLOBAL_FILE.read_text(encoding="utf-8"))["importance"]


def score(row: dict) -> tuple[float, float, list[dict]]:
    """Probability, SHAP base value and all 28 contributions (sorted by size) for one full row."""
    pre, rf, _, explainer, base_of = _model()
    z = pre.transform(pd.DataFrame([row], columns=FEATURES))
    p = float(rf.predict_proba(z)[0, 1])
    sv = np.asarray(explainer.shap_values(z, check_additivity=False))
    sv = sv[:, :, 1] if sv.ndim == 3 else sv
    contrib = pd.Series(sv[0], index=base_of).groupby(level=0).sum()
    base = float(np.ravel(explainer.expected_value)[-1])
    rows = [{"feature": f, "value": None if math.isnan(row[f]) else row[f], "contribution": round(float(contrib[f]), 4)}
            for f in FEATURES]
    rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
    return p, base, rows


def predict(entities: Entities, overrides: dict | None = None) -> PredictionResult:
    """overrides = the values in the form (all non-derived features); when given they are scored exactly."""
    filled = prefill(entities)
    values = {k: v["value"] for k, v in filled.items()}
    if overrides:
        values.update({k: v for k, v in overrides.items() if k in values})
    defaulted = [k for k, v in filled.items() if v["source"] == "default" and values[k] == v["value"]]

    row = full_row(values)
    p, base, contributions = score(row)
    threshold = _model()[2]
    race_id = entities.race["raceId"] if entities.race else None
    driver = entities.drivers[0] if entities.drivers else {}
    race = race_info(race_id) if race_id is not None else None
    return PredictionResult(
        driver=driver, race=race, features=row, defaulted=defaulted,
        probability=p, threshold=threshold, predicted_podium=p >= threshold,
        actual_finish=actual_finish(race_id, driver.get("driverId")),
        shap_top=contributions[:TOP_K], shap_global=global_importance()[:10],
        graph_facts=explain_context.facts(entities))


def base_value() -> float:
    return float(np.ravel(_model()[3].expected_value)[-1])
