"""The 28 pre-race features of the Milestone 1 model, described for the prediction form (spec 4.a). Owner: Member 2.

FEATURE_SPEC is a list with one dict per feature, in the model's feature order:
    name, label, group, kind ("int" | "float" | "bool"), unit, help,
    min, max         valid range = the minimum and maximum over every row of the Milestone 1 modeling table
                     (1950-2024), so every real pre-race row is accepted and impossible values are refused
    train_min, train_max   range of the 2003-2019 training rows; values outside it are accepted with a warning
                     that the model extrapolates (as the Milestone 1 PodiumPredictor did)
    default          training median (Milestone 1 imputer strategy)
    optional         True = may be left empty (genuinely missing, e.g. no Q3 time); the saved imputer then adds
                     its missing flag exactly as in training
    derived          True = computed from other inputs, never typed (grid_minus_qual, qual_missing)

Validation itself belongs to the app (session/validation.py); this module only describes the inputs.
"""
from __future__ import annotations

import math
from functools import lru_cache

import joblib
import pandas as pd

import config

# name: (label, group, kind, unit, optional, help)
_META = {
    "grid_clean": ("Starting grid position", "Grid", "int", "position", False,
                   "The grid slot the driver starts from; 1 = pole. Pit-lane starters count as the back of the grid."),
    "pit_lane_start": ("Starts from the pit lane", "Grid", "bool", "", False,
                       "Yes if the driver starts from the pit lane instead of a grid slot."),
    "qual_pos": ("Qualifying position", "Qualifying", "int", "position", True,
                 "Final qualifying classification. Leave empty if the driver set no qualifying time."),
    "q1_gap_pct": ("Gap to the fastest Q1 lap", "Qualifying", "float", "% slower", True,
                   "How much slower the driver's best Q1 lap was than the fastest Q1 lap, in percent."),
    "q2_gap_pct": ("Gap to the fastest Q2 lap", "Qualifying", "float", "% slower", True,
                   "As above for Q2. Leave empty if the driver did not take part in Q2."),
    "q3_gap_pct": ("Gap to the fastest Q3 lap", "Qualifying", "float", "% slower", True,
                   "As above for Q3. Leave empty if the driver did not take part in Q3."),
    "reached_q2": ("Reached Q2", "Qualifying", "bool", "", True,
                   "Did the driver make it into Q2? Unknown for seasons before the three-part format (2006)."),
    "reached_q3": ("Reached Q3", "Qualifying", "bool", "", True,
                   "Did the driver make the top-ten shoot-out? Unknown before 2006."),
    "grid_minus_qual": ("Grid slot minus qualifying position", "Qualifying", "int", "places", True,
                        "Computed from the two positions: positive means a grid penalty."),
    "qual_missing": ("No qualifying result", "Qualifying", "bool", "", False,
                     "Computed: yes when the qualifying position is empty."),
    "drv_podium_rate_5": ("Driver podium rate, last 5 races", "Driver form", "float", "share 0 to 1", True,
                          "Share of the driver's previous 5 races that ended on the podium. Needs at least 3 earlier races."),
    "drv_podium_rate_20": ("Driver podium rate, last 20 races", "Driver form", "float", "share 0 to 1", True,
                           "Share of the driver's previous 20 races that ended on the podium. Needs at least 3 earlier races."),
    "drv_avg_finish_5": ("Driver average finish, last 5 races", "Driver form", "float", "position", True,
                         "Average finishing position over the driver's previous 5 races. Needs at least 3 earlier races."),
    "drv_starts_prior": ("Driver's previous starts", "Driver form", "int", "races", False,
                         "Number of championship races the driver started before this one."),
    "con_podium_rate_5": ("Team podium rate, last 5 races", "Team form", "float", "share 0 to 1", True,
                          "Average share of the team's cars on the podium over its previous 5 races."),
    "con_podium_rate_20": ("Team podium rate, last 20 races", "Team form", "float", "share 0 to 1", True,
                           "Average share of the team's cars on the podium over its previous 20 races."),
    "con_avg_finish_5": ("Team average finish, last 5 races", "Team form", "float", "position", True,
                         "Average finishing position of the team's cars over its previous 5 races."),
    "con_mech_rate_20": ("Team mechanical-failure rate, last 20 races", "Team form", "float", "share 0 to 1", True,
                         "Share of the team's entries that ended with a mechanical failure over its previous 20 races."),
    "drv_points_share_before": ("Driver points as a share of the leader's", "Standings", "float", "share 0 to 1", False,
                                "Driver's championship points before this race divided by the leader's; 0 at the first race."),
    "drv_standing_pos_before": ("Driver championship position before the race", "Standings", "int", "position", True,
                                "After the previous round of this season. Leave empty at the first race of a season."),
    "drv_wins_before": ("Driver wins so far this season", "Standings", "int", "wins", False,
                        "Race wins this season before this race."),
    "con_points_share_before": ("Team points as a share of the leading team's", "Standings", "float", "share 0 to 1", False,
                                "Team's championship points before this race divided by the leading team's; 0 at the first race."),
    "con_standing_pos_before": ("Team championship position before the race", "Standings", "int", "position", True,
                                "After the previous round of this season. Leave empty at the first race of a season."),
    "season_opener": ("First race of the season", "Standings", "bool", "", False,
                      "Yes for round 1, when there are no standings yet."),
    "drv_circuit_podium_rate_prior": ("Driver podium rate at this circuit", "Circuit history", "float", "share 0 to 1", True,
                                      "Share of the driver's earlier races at this circuit that ended on the podium. Empty on a first visit."),
    "drv_circuit_starts_prior": ("Driver's previous starts at this circuit", "Circuit history", "int", "races", False,
                                 "Number of earlier races the driver started at this circuit."),
    "era_2003_08": ("Season between 2003 and 2008", "Era", "bool", "", False,
                    "Yes for 2003 to 2008. Leave both era answers on No for 2014 onward."),
    "era_2009_13": ("Season between 2009 and 2013", "Era", "bool", "", False,
                    "Yes for 2009 to 2013. Leave both era answers on No for 2014 onward."),
}
DERIVED = {"grid_minus_qual", "qual_missing"}


def _clean(x: float, kind: str):
    if kind in ("int", "bool"):
        return int(round(x))
    return round(float(x), 3)


@lru_cache(maxsize=1)
def build_spec() -> list[dict]:
    card = joblib.load(config.MODELS_DIR / "model_card.joblib")
    support = joblib.load(config.MODELS_DIR / "inference_support.joblib")
    table = pd.read_csv(config.M1_OUTPUTS_DIR / "modeling_table.csv", usecols=card["features"])
    train = support["train_data"]["X_train"]
    spec = []
    for name in card["features"]:
        label, group, kind, unit, optional, helptext = _META[name]
        lo, hi = float(table[name].min()), float(table[name].max())
        tlo, thi = support["train_ranges"][name]
        med = float(train[name].median())
        spec.append({"name": name, "label": label, "group": group, "kind": kind, "unit": unit, "help": helptext,
                     "min": _clean(math.floor(lo) if kind != "float" else math.floor(lo * 1000) / 1000, kind),
                     "max": _clean(math.ceil(hi) if kind != "float" else math.ceil(hi * 1000) / 1000, kind),
                     "train_min": _clean(tlo, kind), "train_max": _clean(thi, kind),
                     "default": _clean(med, kind), "optional": optional, "derived": name in DERIVED})
    assert len(spec) == 28 and set(_META) == {f["name"] for f in spec}
    return spec


FEATURE_SPEC = build_spec()
FEATURES = [f["name"] for f in FEATURE_SPEC]
SPEC_BY_NAME = {f["name"]: f for f in FEATURE_SPEC}
