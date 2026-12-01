"""Smoke test for the shared contracts. Run from milestone3/: python -m pytest evaluation/test_contracts.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contracts as c  # noqa: E402


def test_ten_intents_unique():
    assert len(c.INTENTS) == 10 and len(set(c.INTENTS)) == 10
    assert len(c.RETRIEVAL_INTENTS) == 8
    assert c.UNSURE not in c.INTENTS


def test_shapes_build_with_defaults():
    ents = c.Entities(drivers=[{"driverId": 1, "name": "Lewis Hamilton"}], circuit={"circuitId": 9, "name": "Silverstone Circuit"},
                      before_year=2020)
    ex = c.Extraction(entities=ents, named_slots={"drivers", "circuit", "before_year"})
    assert ex.named_slots <= set(c.SLOTS)
    assert ents.to_dict()["drivers"][0]["driverId"] == 1

    r = c.RetrievalResult(intent=c.DRIVER_PERFORMANCE, template_id="driver_performance.circuit_record",
                          cypher="RETURN 1", params={"driverId": 1})
    assert r.empty
    r.missing_slots = ["circuit"]
    assert not r.empty

    a = c.LLMAnswer(text="fallback", model="m", prompt="p", error=c.API_ERROR)
    assert a.error == "API connection error"

    p = c.PredictionResult(driver={"driverId": 846}, race=None, features={}, defaulted=[], probability=0.4,
                           threshold=0.36, predicted_podium=True)
    assert p.predicted_podium and p.shap_top == []
