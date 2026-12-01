"""Pre-race feature values for one driver and race (spec 4.a). Owner: Member 2.

Where the values come from, in order:
1. "data": the driver's row for that race in data/m1_outputs/modeling_table.csv. That table is the output of
   the Milestone 1 feature pipeline on the Milestone 1 CSVs, with its leakage rules (form and standings only
   from earlier races; standings after the previous round), so nothing is recomputed differently and the
   graph schema is not extended for standings.
2. "chat": values the user stated in the message (Entities.features) replace the data.
3. "default": anything else gets the training median, shown in gray by the app.
For a known race, the era flags and season_opener follow from its year and round even without a driver row.
"""
from __future__ import annotations

import math
from functools import lru_cache

import pandas as pd

import config
from contracts import Entities
from prediction.feature_spec import DERIVED, FEATURE_SPEC, FEATURES, SPEC_BY_NAME


@lru_cache(maxsize=1)
def _table() -> pd.DataFrame:
    t = pd.read_csv(config.M1_OUTPUTS_DIR / "modeling_table.csv")
    return t.set_index(["raceId", "driverId"]).sort_index()


@lru_cache(maxsize=1)
def _races() -> pd.DataFrame:
    return pd.read_csv(config.RAW_DIR / "races.csv", usecols=["raceId", "year", "round", "name", "date"]).set_index("raceId")


@lru_cache(maxsize=1)
def _results() -> pd.DataFrame:
    r = pd.read_csv(config.RAW_DIR / "results.csv", usecols=["raceId", "driverId", "positionOrder"])
    return r.drop_duplicates(["raceId", "driverId"]).set_index(["raceId", "driverId"]).sort_index()


def race_info(race_id: int) -> dict | None:
    if race_id not in _races().index:
        return None
    r = _races().loc[race_id]
    return {"raceId": int(race_id), "name": r["name"], "year": int(r["year"]), "round": int(r["round"]), "date": r["date"]}


def actual_finish(race_id: int | None, driver_id: int | None) -> int | None:
    if race_id is None or driver_id is None or (race_id, driver_id) not in _results().index:
        return None
    return int(_results().loc[(race_id, driver_id), "positionOrder"])


def _cast(name: str, value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    kind = SPEC_BY_NAME[name]["kind"]
    return int(round(float(value))) if kind in ("int", "bool") else float(value)   # full precision: scores must match M1


def prefill(entities: Entities) -> dict:
    """{feature: {"value": v or None, "source": "data" | "chat" | "default"}} for every non-derived feature."""
    out = {f["name"]: {"value": f["default"], "source": "default"} for f in FEATURE_SPEC if not f["derived"]}
    race_id = entities.race["raceId"] if entities.race else None
    driver_id = entities.drivers[0]["driverId"] if entities.drivers else None

    info = race_info(race_id) if race_id is not None else None
    if info:
        year = info["year"]
        out["era_2003_08"] = {"value": int(2003 <= year <= 2008), "source": "data"}
        out["era_2009_13"] = {"value": int(2009 <= year <= 2013), "source": "data"}
        out["season_opener"] = {"value": int(info["round"] == 1), "source": "data"}

    if race_id is not None and driver_id is not None and (race_id, driver_id) in _table().index:
        row = _table().loc[(race_id, driver_id)]
        for name in out:
            out[name] = {"value": _cast(name, row[name]), "source": "data"}

    for name, value in (entities.features or {}).items():
        if name in out:
            out[name] = {"value": _cast(name, value), "source": "chat"}
    return out


def full_row(values: dict) -> dict:
    """All 28 model inputs from the form values: empty -> NaN, derived fields computed as in Milestone 1."""
    row = {}
    for name in FEATURES:
        if name in DERIVED:
            continue
        v = values.get(name)
        row[name] = float("nan") if v is None else float(v)
    row["qual_missing"] = float(math.isnan(row["qual_pos"]))
    row["grid_minus_qual"] = row["grid_clean"] - row["qual_pos"]          # NaN when qual_pos is missing
    return {name: row[name] for name in FEATURES}
