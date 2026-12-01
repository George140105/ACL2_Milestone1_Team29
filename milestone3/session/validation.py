"""Validation of the manual pre-race feature input (spec 4.a, mode 2). Owner: Member 4.

A value that is missing or outside its valid range is refused with a message naming the feature, its range
and its unit, and no probability is returned. Features marked optional may be left empty (genuinely missing,
as in training); a value inside the valid range but outside the training range only gets a warning. Ranges come from prediction.FEATURE_SPEC (Member 2), which
takes them from the training rows, so the limits are justified by the data.
"""
from __future__ import annotations

import math


def _fmt(x) -> str:
    return f"{x:g}" if isinstance(x, (int, float)) else str(x)


def validate(values: dict, spec: list[dict]) -> list[str]:
    """Return one readable error per bad input; an empty list means the row can be scored."""
    errors = []
    for f in spec:
        if f.get("derived"):
            continue
        name, label, unit = f["name"], f["label"], f.get("unit", "")
        rng = f"{_fmt(f['min'])} to {_fmt(f['max'])}" + (f" ({unit})" if unit else "")
        v = values.get(name)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            if not f.get("optional"):                      # optional = may be genuinely missing (e.g. no Q3 time)
                errors.append(f"{label} is missing. Enter a value from {rng}.")
            continue
        if f["kind"] == "bool":
            if v not in (0, 1, True, False):
                errors.append(f"{label} must be yes or no.")
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number from {rng}; got {v!r}.")
            continue
        if f["kind"] == "int" and not num.is_integer():
            errors.append(f"{label} must be a whole number from {rng}; got {_fmt(num)}.")
        elif not (f["min"] <= num <= f["max"]):
            errors.append(f"{label} must be between {rng}; got {_fmt(num)}.")
    return errors


def extrapolation_warnings(values: dict, spec: list[dict]) -> list[str]:
    """Valid values outside the 2003-2019 training range: accepted, but the model extrapolates."""
    out = []
    for f in spec:
        v = values.get(f["name"])
        if f.get("derived") or v is None or "train_min" not in f or (isinstance(v, float) and math.isnan(v)):
            continue
        if not (f["train_min"] <= float(v) <= f["train_max"]):
            out.append(f"{f['label']} = {_fmt(v)} is outside the range seen in training "
                       f"({_fmt(f['train_min'])} to {_fmt(f['train_max'])}); the prediction extrapolates.")
    return out
