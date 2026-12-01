"""Validation of the manual pre-race feature input (spec 4.a, mode 2). Owner: Member 4.

A value that is missing or outside its valid range is refused with a message naming the feature, its range
and its unit, and no probability is returned. Ranges come from prediction.FEATURE_SPEC (Member 2), which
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
