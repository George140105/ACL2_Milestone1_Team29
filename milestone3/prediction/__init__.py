"""Podium prediction and its explanation inputs (spec 4). Owner: Member 2.

Public interface used by the app (session/backends.py):
    FEATURE_SPEC                         the form description, one dict per feature
    prefill(entities) -> {feature: {"value", "source"}}
    predict(entities, overrides=None) -> PredictionResult
"""
from prediction.feature_spec import FEATURE_SPEC
from prediction.features import prefill
from prediction.predictor import predict

__all__ = ["FEATURE_SPEC", "prefill", "predict"]
