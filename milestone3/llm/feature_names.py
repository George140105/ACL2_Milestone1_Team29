"""Readable feature names and units for explanations (spec 4.c). Owner: Member 3.

The labels live in prediction/feature_spec.py (one source for the form and the explanations), so the app and
the language model always use the same words for a feature.
"""
from prediction.feature_spec import SPEC_BY_NAME


def name(feature: str) -> str:
    return SPEC_BY_NAME[feature]["label"] if feature in SPEC_BY_NAME else feature


def value_text(feature: str, value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "not available"
    spec = SPEC_BY_NAME.get(feature, {})
    if spec.get("kind") == "bool":
        return "yes" if value else "no"
    if spec.get("kind") == "int":
        return f"{int(round(value))}"
    unit = spec.get("unit") or ""
    text = f"{value:.3g}"
    return f"{text} {unit}" if unit and unit != "position" else text
