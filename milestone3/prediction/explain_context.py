"""Pre-race knowledge-graph facts for the prediction explanation (spec 4.c). Owner: Member 2.

The facts come from the Phase 1 Cypher templates, run with $beforeDate = the scored race's date, so every
race they count is strictly before that race (the templates' time filter is r.date < date($beforeDate)):

    driver_performance.circuit_record   the driver's earlier starts, wins, podiums, average finish at this circuit
    driver_performance.season_summary   the driver's points, wins and podiums earlier in the same season
    constructor_performance.reliability the team's classified-finish rate over the previous season and this
                                        season so far

Each fact keeps its template id, parameters and rows (for the trace and the turn log) plus one sentence
written from the rows, never by a language model. If the graph cannot be reached the explanation simply
goes without facts: the prediction itself does not need the graph.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import pandas as pd

import config
from contracts import Entities

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _entries() -> pd.DataFrame:
    """raceId, driverId -> constructorId (the team the driver raced for in that race)."""
    r = pd.read_csv(config.RAW_DIR / "results.csv", usecols=["raceId", "driverId", "constructorId"])
    return r.drop_duplicates(["raceId", "driverId"]).set_index(["raceId", "driverId"]).sort_index()


@lru_cache(maxsize=1)
def _race_rows() -> pd.DataFrame:
    return pd.read_csv(config.RAW_DIR / "races.csv", usecols=["raceId", "circuitId", "year", "date", "name"]).set_index("raceId")


def _n(count, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _sentence(template_id: str, row: dict) -> str:
    if template_id == "driver_performance.circuit_record":
        years = str(row["FirstYear"]) if row["FirstYear"] == row["LastYear"] else f"{row['FirstYear']} to {row['LastYear']}"
        return (f"Before this race, {row['Driver']} had {_n(row['Starts'], 'start')} at {row['Circuit']} "
                f"({years}): {_n(row['Wins'], 'win')}, {_n(row['Podiums'], 'podium')}, average finish {row['AvgFinish']}.")
    if template_id == "driver_performance.season_summary":
        return (f"Earlier in {row['ToSeason']}, {row['Driver']} had {_n(row['Starts'], 'start')}, {row['Points']:g} points, "
                f"{_n(row['Wins'], 'win')} and {_n(row['Podiums'], 'podium')}.")
    if template_id == "constructor_performance.reliability":
        return (f"{row['Constructor']} classified {row['Classified']} of {row['Entries']} entries "
                f"({row['FromSeason']} to {row['ToSeason']}, before this race), a finish rate of {row['Reliability']}.")
    return ", ".join(f"{k}: {v}" for k, v in row.items())


def facts(entities: Entities) -> list[dict]:
    """Facts for the driver and race in `entities`; [] when either is unknown or the graph is unreachable."""
    if not entities.race or not entities.drivers:
        return []
    race_id, driver = entities.race["raceId"], entities.drivers[0]
    if race_id not in _race_rows().index:
        return []
    race = _race_rows().loc[race_id]
    before = {"beforeDate": str(race["date"])}
    team_id = (int(_entries().loc[(race_id, driver["driverId"]), "constructorId"])
               if (race_id, driver["driverId"]) in _entries().index else None)
    year = int(race["year"])

    plan = [
        ("driver_performance.circuit_record", Entities(drivers=[driver], circuit={"circuitId": int(race["circuitId"]), "name": ""})),
        ("driver_performance.season_summary", Entities(drivers=[driver], year_from=year, year_to=year)),
    ]
    if team_id is not None:
        plan.append(("constructor_performance.reliability",
                     Entities(constructors=[{"constructorId": team_id, "name": ""}], year_from=year - 1, year_to=year)))

    from retrieval import run_template
    out = []
    try:
        for template_id, ents in plan:
            r = run_template(template_id, ents, extra=before)
            if r.rows:
                out.append({"fact": _sentence(template_id, r.rows[0]), "template_id": template_id,
                            "params": r.params, "rows": r.rows})
    except Exception as e:  # noqa: BLE001 - the graph is optional context for the explanation
        log.warning("graph facts unavailable: %s", e)
        return []
    return out
