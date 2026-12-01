"""Question-answering test set and its gold answers (spec 6). Owner: Member 2.

40 questions, 4 per intent: one per retrieval template (32), 4 podium-prediction and 4 out-of-scope questions.
They use different drivers, teams, races and years from the questions the templates were built and tested on
(evaluation/retrieval_cases.py) and from the intent examples, and they were not reworded to suit either classifier.

The gold answers are computed here with pandas from the Milestone 2 CSVs (the files the graph was built from),
re-implementing what each template asks for without using Cypher or the graph, so a template bug shows up as a
mismatch in evaluation/check_qa.py. Prediction questions take their gold probability from the Milestone 1
test predictions when the question adds no input of its own.

Also 6 short conversations (DIALOGUES): ambiguous names that must be asked about, one settled by the season, and
follow-ups that reuse the previous turn's entities. The spec asks the test set to cover ambiguous names,
follow-ups, out-of-scope questions and empty results.

Run from milestone3/:   python -m evaluation.gold      -> writes evaluation/qa_test_set.jsonl
"""
from __future__ import annotations

import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.templates import MECHANICAL  # noqa: E402  (the status list is data, shared on purpose)

CSV = ROOT.parent / "milestone2"
OUT = ROOT / "evaluation" / "qa_test_set.jsonl"
M1_PREDICTIONS = ROOT / "data" / "m1_outputs" / "test_predictions.csv"
NOT_STARTED = {"Did not qualify", "Did not prequalify", "Withdrew"}

# id, intent, template (None outside retrieval), question, gold entities by name, extra gold for predictions
QUESTIONS = [
    ("dp1", "driver_performance", "driver_performance.season_summary",
     "How many wins did Nico Rosberg get in 2016?", {"drivers": ["Nico Rosberg"], "years": (2016, 2016)}),
    ("dp2", "driver_performance", "driver_performance.career_summary",
     "What did Michael Schumacher achieve over his whole career?", {"drivers": ["Michael Schumacher"]}),
    ("dp3", "driver_performance", "driver_performance.circuit_record",
     "How did Fernando Alonso do at Suzuka before 2010?",
     {"drivers": ["Fernando Alonso"], "circuit": "Suzuka Circuit", "before_year": 2010}),
    ("dp4", "driver_performance", "driver_performance.race_result",
     "Where did Lando Norris finish in the 2024 Dutch Grand Prix?",
     {"drivers": ["Lando Norris"], "race": (2024, "Dutch Grand Prix")}),
    ("cp1", "constructor_performance", "constructor_performance.season_summary",
     "How many points did Red Bull score in 2013?", {"constructors": ["Red Bull"], "years": (2013, 2013)}),
    ("cp2", "constructor_performance", "constructor_performance.reliability",
     "How reliable were McLaren between 2015 and 2017?", {"constructors": ["McLaren"], "years": (2015, 2017)}),
    ("cp3", "constructor_performance", "constructor_performance.drivers",
     "Who drove for Ferrari in 2010?", {"constructors": ["Ferrari"], "years": (2010, 2010)}),
    ("cp4", "constructor_performance", "constructor_performance.circuit_wins",
     "How many times has McLaren won at Monaco?", {"constructors": ["McLaren"], "circuit": "Circuit de Monaco"}),
    ("hh1", "head_to_head", "head_to_head.teammate_finish",
     "Between Lewis Hamilton and Nico Rosberg at Mercedes, who finished ahead more often?",
     {"drivers": ["Lewis Hamilton", "Nico Rosberg"], "constructors": ["Mercedes"]}),
    ("hh2", "head_to_head", "head_to_head.points_compare",
     "Who scored more points in 2018, Sebastian Vettel or Lewis Hamilton?",
     {"drivers": ["Sebastian Vettel", "Lewis Hamilton"], "years": (2018, 2018)}),
    ("hh3", "head_to_head", "head_to_head.quali_compare",
     "Who out-qualified the other more often at Red Bull, Daniel Ricciardo or Max Verstappen?",
     {"drivers": ["Daniel Ricciardo", "Max Verstappen"], "constructors": ["Red Bull"]}),
    ("hh4", "head_to_head", "head_to_head.career_compare",
     "Compare the careers of Niki Lauda and James Hunt", {"drivers": ["Niki Lauda", "James Hunt"]}),
    ("rc1", "race_circuit_facts", "race_circuit_facts.race_podium",
     "Who finished on the podium at the 2010 Abu Dhabi Grand Prix?", {"race": (2010, "Abu Dhabi Grand Prix")}),
    ("rc2", "race_circuit_facts", "race_circuit_facts.circuit_races",
     "How many Grands Prix has Monza hosted?", {"circuit": "Autodromo Nazionale di Monza"}),
    ("rc3", "race_circuit_facts", "race_circuit_facts.circuit_location",
     "Which country is the Red Bull Ring in?", {"circuit": "Red Bull Ring"}),
    ("rc4", "race_circuit_facts", "race_circuit_facts.circuit_winners",
     "Who has won the most races at Silverstone?", {"circuit": "Silverstone Circuit"}),
    ("qg1", "qualifying_grid", "qualifying_grid.pole_sitter",
     "Who was on pole for the 2021 Abu Dhabi Grand Prix?", {"race": (2021, "Abu Dhabi Grand Prix")}),
    ("qg2", "qualifying_grid", "qualifying_grid.driver_poles",
     "How many pole positions did Sebastian Vettel take in 2011?",
     {"drivers": ["Sebastian Vettel"], "years": (2011, 2011)}),
    ("qg3", "qualifying_grid", "qualifying_grid.grid_gains",
     "Who gained the most places from the grid at the 2023 Miami Grand Prix?", {"race": (2023, "Miami Grand Prix")}),
    ("qg4", "qualifying_grid", "qualifying_grid.q3_appearances",
     "How many times did Lando Norris reach Q3 in 2020?", {"drivers": ["Lando Norris"], "years": (2020, 2020)}),
    ("ps1", "pit_stops", "pit_stops.fastest_in_race",
     "Which driver had the fastest pit stop at the 2021 Italian Grand Prix?", {"race": (2021, "Italian Grand Prix")}),
    ("ps2", "pit_stops", "pit_stops.stops_per_driver",                       # empty on purpose: pit data starts 2011
     "How many pit stops did each driver make at the 2010 Monaco Grand Prix?", {"race": (2010, "Monaco Grand Prix")}),
    ("ps3", "pit_stops", "pit_stops.driver_avg_time",
     "What was Lewis Hamilton's average pit stop time in 2021?", {"drivers": ["Lewis Hamilton"], "years": (2021, 2021)}),
    ("ps4", "pit_stops", "pit_stops.team_avg_in_race",
     "Which team had the fastest average pit stops at the 2023 Singapore Grand Prix?",
     {"race": (2023, "Singapore Grand Prix")}),
    ("sh1", "season_history", "season_history.standings",
     "What were the final driver standings in 2012?", {"years": (2012, 2012)}),
    ("sh2", "season_history", "season_history.driver_count",
     "How many drivers started a race in 2005?", {"years": (2005, 2005)}),
    ("sh3", "season_history", "season_history.team_changes",
     "Which drivers changed teams between 2018 and 2019?", {"years": (2018, 2019)}),
    ("sh4", "season_history", "season_history.calendar",
     "What races were on the 2015 calendar?", {"years": (2015, 2015)}),
    ("rt1", "retirements", "retirements.driver_dnfs",
     "How many races did Max Verstappen fail to finish in 2022?", {"drivers": ["Max Verstappen"], "years": (2022, 2022)}),
    ("rt2", "retirements", "retirements.common_causes",
     "What were the main causes of retirement in 2010?", {"years": (2010, 2010)}),
    ("rt3", "retirements", "retirements.constructor_mechanical",
     "How many mechanical retirements did McLaren have between 2015 and 2017?",
     {"constructors": ["McLaren"], "years": (2015, 2017)}),
    ("rt4", "retirements", "retirements.race_finishers",
     "How many cars finished the 2008 Monaco Grand Prix?", {"race": (2008, "Monaco Grand Prix")}),
    ("pp1", "podium_prediction", None,
     "Predict Charles Leclerc at the 2024 Monaco Grand Prix",
     {"drivers": ["Charles Leclerc"], "race": (2024, "Monaco Grand Prix")}),
    ("pp2", "podium_prediction", None,
     "What are Oscar Piastri's podium chances at the 2024 Italian Grand Prix starting from P3?",
     {"drivers": ["Oscar Piastri"], "race": (2024, "Italian Grand Prix"), "features": {"grid_clean": 3}}),
    ("pp3", "podium_prediction", None,
     "Will George Russell finish in the top three at the 2024 Austrian Grand Prix?",
     {"drivers": ["George Russell"], "race": (2024, "Austrian Grand Prix")}),
    ("pp4", "podium_prediction", None,
     "How likely is Carlos Sainz to reach the podium at the 2024 Mexico City Grand Prix from pole?",
     {"drivers": ["Carlos Sainz"], "race": (2024, "Mexico City Grand Prix"), "features": {"grid_clean": 1}}),
    ("oo1", "out_of_scope", None, "What is the capital of Japan?", {}),
    ("oo2", "out_of_scope", None, "Who will win the 2026 world championship?", {}),
    ("oo3", "out_of_scope", None, "What was the fastest lap at the 2019 Italian Grand Prix?", {}),
    ("oo4", "out_of_scope", None, "How much does a Formula 1 car cost to build?", {}),
]

# Conversations for ambiguous names and follow-ups (spec 6), run through the session pipeline by check_qa.py:
# id, intent and template of the final answer, the user turns, the expected kind of each reply, gold entities.
DIALOGUES = [
    ("da1", "driver_performance", "driver_performance.career_summary",
     ["How many podiums has Hamilton got?", "Lewis Hamilton"], ["clarify", "answer"], {"drivers": ["Lewis Hamilton"]}),
    ("da2", "driver_performance", "driver_performance.circuit_record",
     ["How did Verstappen do at Spa?", "Max"], ["clarify", "answer"],
     {"drivers": ["Max Verstappen"], "circuit": "Circuit de Spa-Francorchamps"}),
    ("da3", "driver_performance", "driver_performance.season_summary",                 # only Mick raced in 2021
     ["How many points did Schumacher score in 2021?"], ["answer"],
     {"drivers": ["Mick Schumacher"], "years": (2021, 2021)}),
    ("df1", "driver_performance", "driver_performance.season_summary",
     ["How many points did Lando Norris score in 2021?", "And in 2022?"], ["answer", "answer"],
     {"drivers": ["Lando Norris"], "years": (2022, 2022)}),
    ("df2", "qualifying_grid", "qualifying_grid.pole_sitter",
     ["Who won the 2019 Monaco Grand Prix?", "Who was on pole?"], ["answer", "answer"],
     {"race": (2019, "Monaco Grand Prix")}),
    ("df3", "head_to_head", "head_to_head.quali_compare",
     ["Compare Leclerc and Sainz's points in 2022", "What about in qualifying?"], ["answer", "answer"],
     {"drivers": ["Charles Leclerc", "Carlos Sainz"], "years": (2022, 2022)}),
]

# The main values of each template's result (columns of the first n rows), kept as "template_key": a fuller answer
# states these. Answer correctness uses ASKS below, the values the question itself asks for.
KEY = {
    "driver_performance.season_summary": (["Driver", "Starts", "Points", "Wins", "Podiums"], 1),
    "driver_performance.career_summary": (["Driver", "Seasons", "Starts", "Wins", "Podiums", "Points"], 1),
    "driver_performance.circuit_record": (["Driver", "Starts", "Wins", "Podiums", "AvgFinish"], 1),
    "driver_performance.race_result": (["Driver", "Constructor", "Grid", "Finish", "Points"], 1),
    "constructor_performance.season_summary": (["Constructor", "Races", "Points", "Wins", "PodiumFinishes"], 1),
    "constructor_performance.reliability": (["Constructor", "Entries", "Classified", "Reliability",
                                             "MechanicalRetirements"], 1),
    "constructor_performance.drivers": (["Driver"], 3),
    "constructor_performance.circuit_wins": (["Constructor", "Races", "Wins"], 1),
    "head_to_head.teammate_finish": (["Driver1", "Driver2", "SharedRaces", "Driver1Ahead", "Driver2Ahead"], 1),
    "head_to_head.points_compare": (["Driver", "Points"], 2),
    "head_to_head.quali_compare": (["Driver1", "Driver2", "SharedSessions", "Driver1Ahead", "Driver2Ahead"], 1),
    "head_to_head.career_compare": (["Driver", "Wins", "Podiums"], 2),
    "race_circuit_facts.race_podium": (["Driver"], 3),
    "race_circuit_facts.circuit_races": (["Races", "FirstYear"], 1),
    "race_circuit_facts.circuit_location": (["Location", "Country"], 1),
    "race_circuit_facts.circuit_winners": (["Driver", "Wins"], 1),
    "qualifying_grid.pole_sitter": (["Driver", "Constructor", "DecidingLap"], 1),
    "qualifying_grid.driver_poles": (["Driver", "Poles"], 1),
    "qualifying_grid.grid_gains": (["Driver", "Grid", "Finish", "PlacesGained"], 1),
    "qualifying_grid.q3_appearances": (["Driver", "QualifyingSessions", "Q3Appearances"], 1),
    "pit_stops.fastest_in_race": (["Driver", "Seconds"], 1),
    "pit_stops.stops_per_driver": (["Driver", "Stops"], 1),
    "pit_stops.driver_avg_time": (["Driver", "Stops", "AvgSeconds"], 1),
    "pit_stops.team_avg_in_race": (["Constructor", "AvgSeconds"], 1),
    "season_history.standings": (["Driver", "Points"], 3),
    "season_history.driver_count": (["DriversWhoStarted", "Races"], 1),
    "season_history.team_changes": (["Driver", "FromTeam", "ToTeam"], 3),
    "season_history.calendar": (["Race"], 3),
    "retirements.driver_dnfs": (["Driver", "NonFinishes"], 1),
    "retirements.common_causes": (["Cause", "Times"], 3),
    "retirements.constructor_mechanical": (["Constructor", "MechanicalRetirements", "Entries"], 1),
    "retirements.race_finishers": (["Cars"], 1),
}


# The facts each question actually asks for: answer correctness is measured on these, so a short answer that
# gives exactly what was asked is fully correct. Columns of the first n rows.
ASKS = {
    "dp1": (["Driver", "Wins"], 1), "dp2": (["Driver", "Starts", "Wins", "Podiums"], 1),
    "dp3": (["Starts", "Wins", "Podiums"], 1), "dp4": (["Driver", "Finish"], 1),
    "cp1": (["Constructor", "Points"], 1), "cp2": (["Constructor", "Reliability"], 1), "cp3": (["Driver"], 2),
    "cp4": (["Constructor", "Wins"], 1),
    "hh1": (["Driver1", "Driver1Ahead", "Driver2Ahead"], 1), "hh2": (["Driver", "Points"], 2),
    "hh3": (["Driver2", "Driver1Ahead", "Driver2Ahead"], 1), "hh4": (["Driver", "Wins"], 2),
    "rc1": (["Driver"], 3), "rc2": (["Races"], 1), "rc3": (["Country"], 1), "rc4": (["Driver", "Wins"], 1),
    "qg1": (["Driver"], 1), "qg2": (["Poles"], 1), "qg3": (["Driver", "PlacesGained"], 1),
    "qg4": (["Q3Appearances"], 1),
    "ps1": (["Driver", "Seconds"], 1), "ps2": ([], 0), "ps3": (["AvgSeconds"], 1),
    "ps4": (["Constructor", "AvgSeconds"], 1),
    "sh1": (["Driver", "Points"], 3), "sh2": (["DriversWhoStarted"], 1), "sh3": (["Driver", "FromTeam", "ToTeam"], 3),
    "sh4": (["Race"], 3),
    "rt1": (["NonFinishes"], 1), "rt2": (["Cause", "Times"], 3), "rt3": (["MechanicalRetirements"], 1),
    "rt4": (["Cars"], 1),
}


# --------------------------------------------------------------------------- data
def rnd(x: float, n: int) -> float:
    """Neo4j round(): half away from zero (Python's round() is half to even)."""
    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def _read(name: str) -> pd.DataFrame:
    # the graph builder turns both "\N" and empty strings into nulls
    return pd.read_csv(CSV / f"{name}.csv", na_values=["\\N", ""], keep_default_na=False)


@lru_cache(maxsize=1)
def data() -> dict[str, pd.DataFrame]:
    races, drivers = _read("races"), _read("drivers")
    drivers["Name"] = drivers.forename + " " + drivers.surname
    constructors, circuits, status = _read("constructors"), _read("circuits"), _read("status")
    rinfo = races[["raceId", "year", "round", "circuitId", "name", "date"]]
    res = (_read("results").merge(rinfo, on="raceId").merge(status, on="statusId")
           .merge(drivers[["driverId", "Name", "surname", "forename"]], on="driverId")
           .merge(constructors[["constructorId", "name"]].rename(columns={"name": "cname"}), on="constructorId"))
    res["started"] = ~res.status.isin(NOT_STARTED)
    res["classified"] = (res.status == "Finished") | res.status.str.startswith("+")
    q = (_read("qualifying").merge(rinfo, on="raceId").merge(drivers[["driverId", "Name"]], on="driverId")
         .merge(constructors[["constructorId", "name"]].rename(columns={"name": "cname"}), on="constructorId"))
    pits = _read("pit_stops").merge(rinfo, on="raceId").merge(drivers[["driverId", "Name"]], on="driverId")
    return {"res": res, "q": q, "pits": pits, "races": races, "drivers": drivers,
            "constructors": constructors, "circuits": circuits}


def ids(g: dict) -> dict:
    """Gold entity names -> graph ids, so the extracted entities can be checked."""
    d = data()
    out = {}
    if "drivers" in g:
        out["driverIds"] = [int(d["drivers"].loc[d["drivers"].Name == n, "driverId"].item()) for n in g["drivers"]]
    if "constructors" in g:
        out["constructorIds"] = [int(d["constructors"].loc[d["constructors"].name == n, "constructorId"].item())
                                 for n in g["constructors"]]
    if "circuit" in g:
        out["circuitId"] = int(d["circuits"].loc[d["circuits"].name == g["circuit"], "circuitId"].item())
    if "race" in g:
        y, n = g["race"]
        out["raceId"] = int(d["races"].loc[(d["races"].year == y) & (d["races"].name == n), "raceId"].item())
    if "years" in g:
        out["year_from"], out["year_to"] = g["years"]
    if "before_year" in g:
        out["before_year"] = g["before_year"]
    return out


def _time(df: pd.DataFrame, e: dict) -> pd.DataFrame:
    if "year_from" in e:
        df = df[(df.year >= e["year_from"]) & (df.year <= e["year_to"])]
    if "before_year" in e:
        df = df[df.year < e["before_year"]]
    return df


def _n_races(df: pd.DataFrame, mask=None) -> int:
    return int(df[mask].raceId.nunique()) if mask is not None else int(df.raceId.nunique())


def _race_label(race_id: int) -> str:
    r = data()["races"].set_index("raceId").loc[race_id]
    return f"{r.year} {r['name']}"


# --------------------------------------------------------------------------- one function per template
def season_summary(e):
    df = _time(data()["res"], e)
    df = df[df.driverId == e["driverIds"][0]]
    if df.empty:
        return []
    return [{"Driver": df.Name.iloc[0], "FromSeason": int(df.year.min()), "ToSeason": int(df.year.max()),
             "Starts": _n_races(df, df.started), "Points": float(df.points.sum()),
             "Wins": _n_races(df, df.position == 1), "Podiums": _n_races(df, df.position <= 3)}]


def career_summary(e):
    df = data()["res"]
    df = df[df.driverId == e["driverIds"][0]]
    return [{"Driver": df.Name.iloc[0], "Seasons": int(df.year.nunique()), "FirstSeason": int(df.year.min()),
             "LastSeason": int(df.year.max()), "Starts": _n_races(df, df.started),
             "Wins": _n_races(df, df.position == 1), "Podiums": _n_races(df, df.position <= 3),
             "Points": float(df.points.sum())}]


def circuit_record(e):
    df = _time(data()["res"], e)
    df = df[(df.driverId == e["driverIds"][0]) & (df.circuitId == e["circuitId"]) & df.started]
    circuit = data()["circuits"].set_index("circuitId").loc[e["circuitId"], "name"]
    return [{"Driver": df.Name.iloc[0], "Circuit": circuit, "Starts": _n_races(df),
             "Wins": _n_races(df, df.position == 1), "Podiums": _n_races(df, df.position <= 3),
             "AvgFinish": rnd(df.positionOrder.mean(), 2), "FirstYear": int(df.year.min()),
             "LastYear": int(df.year.max())}]


def race_result(e):
    df = data()["res"]
    df = df[(df.driverId == e["driverIds"][0]) & (df.raceId == e["raceId"])].sort_values("positionOrder").head(2)
    return [{"Driver": r.Name, "Race": _race_label(r.raceId), "Constructor": r.cname, "Grid": int(r.grid),
             "Finish": r.positionText, "Points": float(r.points), "Status": r.status} for r in df.itertuples()]


def constructor_season(e):
    df = _time(data()["res"], e)
    df = df[df.constructorId == e["constructorIds"][0]]
    return [{"Constructor": df.cname.iloc[0], "FromSeason": int(df.year.min()), "ToSeason": int(df.year.max()),
             "Races": _n_races(df), "Points": float(df.points.sum()), "Wins": _n_races(df, df.position == 1),
             "PodiumFinishes": int((df.position <= 3).sum())}]


def reliability(e):
    df = _time(data()["res"], e)
    df = df[df.constructorId == e["constructorIds"][0]]
    cl = int(df.classified.sum())
    return [{"Constructor": df.cname.iloc[0], "FromSeason": int(df.year.min()), "ToSeason": int(df.year.max()),
             "Entries": len(df), "Classified": cl, "Reliability": rnd(cl / len(df), 3),
             "MechanicalRetirements": int(df.status.isin(MECHANICAL).sum())}]


def constructor_drivers(e):
    df = _time(data()["res"], e)
    df = df[df.constructorId == e["constructorIds"][0]]
    rows = [{"Driver": n, "Constructor": g.cname.iloc[0], "Races": _n_races(g), "Points": float(g.points.sum()),
             "FromSeason": int(g.year.min()), "ToSeason": int(g.year.max())} for n, g in df.groupby("Name")]
    return sorted(rows, key=lambda r: (-r["Races"], r["Driver"]))[:10]


def circuit_wins(e):
    df = _time(data()["res"], e)
    df = df[(df.constructorId == e["constructorIds"][0]) & (df.circuitId == e["circuitId"])]
    circuit = data()["circuits"].set_index("circuitId").loc[e["circuitId"], "name"]
    return [{"Constructor": df.cname.iloc[0], "Circuit": circuit, "Races": _n_races(df),
             "Wins": _n_races(df, df.position == 1), "PodiumFinishes": int((df.position <= 3).sum()),
             "FirstYear": int(df.year.min()), "LastYear": int(df.year.max())}]


def _pairs(df: pd.DataFrame, e: dict, cols: list[str]) -> pd.DataFrame:
    a, b = df[df.driverId == e["driverIds"][0]], df[df.driverId == e["driverIds"][1]]
    return a[cols].merge(b[cols], on="raceId", suffixes=("1", "2"))


def teammate_finish(e):
    df = _time(data()["res"], e)
    p = _pairs(df, e, ["raceId", "year", "Name", "constructorId", "cname", "positionOrder"])
    p = p[p.constructorId1 == p.constructorId2]
    if e.get("constructorIds"):
        p = p[p.constructorId1 == e["constructorIds"][0]]
    rows = [{"Driver1": g.Name1.iloc[0], "Driver2": g.Name2.iloc[0], "Constructor": c,
             "SharedRaces": int(g.raceId.nunique()),
             "Driver1Ahead": int((g.positionOrder1 < g.positionOrder2).sum()),
             "Driver2Ahead": int((g.positionOrder2 < g.positionOrder1).sum()),
             "FromSeason": int(g.year1.min()), "ToSeason": int(g.year1.max())} for c, g in p.groupby("cname1")]
    return sorted(rows, key=lambda r: (-r["SharedRaces"], r["Constructor"]))[:5]


def points_compare(e):
    df = _time(data()["res"], e)
    rows = []
    for did in e["driverIds"]:
        g = df[df.driverId == did]
        rows.append({"Driver": g.Name.iloc[0], "FromSeason": int(g.year.min()), "ToSeason": int(g.year.max()),
                     "Races": _n_races(g), "Points": float(g.points.sum()), "Wins": _n_races(g, g.position == 1),
                     "Podiums": _n_races(g, g.position <= 3)})
    return sorted(rows, key=lambda r: -r["Points"])[:2]


def quali_compare(e):
    q = _time(data()["q"], e)
    p = _pairs(q, e, ["raceId", "year", "Name", "constructorId", "position"])
    if e.get("constructorIds"):
        p = p[(p.constructorId1 == e["constructorIds"][0]) & (p.constructorId2 == e["constructorIds"][0])]
    return [{"Driver1": p.Name1.iloc[0], "Driver2": p.Name2.iloc[0], "SharedSessions": int(p.raceId.nunique()),
             "Driver1Ahead": int((p.position1 < p.position2).sum()),
             "Driver2Ahead": int((p.position2 < p.position1).sum()),
             "FromSeason": int(p.year1.min()), "ToSeason": int(p.year1.max())}]


def career_compare(e):
    rows = [career_summary({"driverIds": [d]})[0] for d in e["driverIds"]]
    return sorted(rows, key=lambda r: -r["Wins"])[:2]


def race_podium(e):
    df = data()["res"]
    df = df[(df.raceId == e["raceId"]) & (df.positionOrder <= 3)].sort_values("positionOrder")
    circuit = data()["circuits"].set_index("circuitId").loc[int(df.circuitId.iloc[0]), "name"]
    return [{"Position": int(r.positionOrder), "Driver": r.Name, "Constructor": r.cname, "Points": float(r.points),
             "Race": _race_label(r.raceId), "Circuit": circuit} for r in df.head(6).itertuples()]


def circuit_races(e):
    r = _time(data()["races"], e)
    r = r[r.circuitId == e["circuitId"]]
    circuit = data()["circuits"].set_index("circuitId").loc[e["circuitId"], "name"]
    return [{"Circuit": circuit, "Races": len(r), "FirstYear": int(r.year.min()), "LastYear": int(r.year.max()),
             "RaceNames": sorted(r.name.unique())}]          # Cypher returns up to 5 in no fixed order


def circuit_location(e):
    c = data()["circuits"].set_index("circuitId").loc[e["circuitId"]]
    held = int((data()["races"].circuitId == e["circuitId"]).sum())
    # the graph was loaded from a copy of circuits.csv with coordinates to 3 decimals (checked: all 77 circuits
    # differ by at most 0.0005 and nothing else differs), so the gold rounds them the same way
    return [{"Circuit": c["name"], "Location": c.location, "Country": c.country, "Latitude": rnd(c.lat, 3),
             "Longitude": rnd(c.lng, 3), "RacesHeld": held}]


def circuit_winners(e):
    df = _time(data()["res"], e)
    df = df[(df.circuitId == e["circuitId"]) & (df.position == 1)]
    circuit = data()["circuits"].set_index("circuitId").loc[e["circuitId"], "name"]
    rows = [{"Driver": n, "Circuit": circuit, "Wins": _n_races(g), "FirstWin": int(g.year.min()),
             "LastWin": int(g.year.max())} for n, g in df.groupby("Name")]
    return sorted(rows, key=lambda r: (-r["Wins"], r["Driver"]))[:5]


def pole_sitter(e):
    q = data()["q"]
    q = q[(q.raceId == e["raceId"]) & (q.position <= 3)].sort_values("position").head(3)
    return [{"QualifyingPosition": int(r.position), "Driver": r.Name, "Constructor": r.cname,
             "DecidingLap": next(x for x in (r.q3, r.q2, r.q1) if isinstance(x, str)),
             "Race": _race_label(r.raceId)} for r in q.itertuples()]


def driver_poles(e):
    q = _time(data()["q"], e)
    q = q[q.driverId == e["driverIds"][0]]
    return [{"Driver": q.Name.iloc[0], "FromSeason": int(q.year.min()), "ToSeason": int(q.year.max()),
             "QualifyingSessions": _n_races(q), "Poles": int((q.position == 1).sum()),
             "FrontRow": int((q.position <= 2).sum())}]


def grid_gains(e):
    df = data()["res"]
    df = df[(df.raceId == e["raceId"]) & (df.grid > 0) & df.classified].copy()
    df["gain"] = df.grid - df.positionOrder
    df = df.sort_values(["gain", "positionOrder"], ascending=[False, True]).head(5)
    return [{"Driver": r.Name, "Grid": int(r.grid), "Finish": int(r.positionOrder), "PlacesGained": int(r.gain),
             "Race": _race_label(r.raceId)} for r in df.itertuples()]


def q3_appearances(e):
    q = _time(data()["q"], e)
    q = q[q.driverId == e["driverIds"][0]]
    return [{"Driver": q.Name.iloc[0], "FromSeason": int(q.year.min()), "ToSeason": int(q.year.max()),
             "QualifyingSessions": _n_races(q), "Q3Appearances": int(q.q3.notna().sum())}]


def fastest_in_race(e):
    p = data()["pits"]
    # the template orders by time only; equal times are put in name order here so the file is the same on every
    # machine, and check_qa.py accepts tied rows in any order
    p = p[p.raceId == e["raceId"]].sort_values(["milliseconds", "Name"], kind="mergesort").head(5)
    return [{"Driver": r.Name, "Stop": int(r.stop), "Lap": int(r.lap), "Seconds": rnd(r.milliseconds / 1000, 3),
             "Race": _race_label(r.raceId)} for r in p.itertuples()]


def stops_per_driver(e):
    p = data()["pits"]
    p = p[p.raceId == e["raceId"]]
    if p.empty:
        return []
    per = [(n, len(g), g.milliseconds[g.milliseconds < 60000].mean()) for n, g in p.groupby("Name")]
    race_avg = sum(s for _, s, _ in per) / len(per)
    rows = [{"Driver": n, "Stops": s, "AvgSeconds": rnd(ms / 1000, 3), "RaceAvgStopsPerDriver": rnd(race_avg, 2),
             "Race": _race_label(e["raceId"])} for n, s, ms in per]
    return sorted(rows, key=lambda r: (-r["Stops"], r["Driver"]))[:10]


def driver_avg_time(e):
    p = _time(data()["pits"], e)
    p = p[p.driverId == e["driverIds"][0]]
    return [{"Driver": p.Name.iloc[0], "FromSeason": int(p.year.min()), "ToSeason": int(p.year.max()),
             "Races": _n_races(p), "Stops": len(p),
             "AvgSeconds": rnd(p.milliseconds[p.milliseconds < 60000].mean() / 1000, 3),
             "FastestSeconds": rnd(p.milliseconds.min() / 1000, 3)}]


def team_avg_in_race(e):
    p = data()["pits"]
    p = p[(p.raceId == e["raceId"]) & (p.milliseconds < 60000)]
    res = data()["res"]
    p = p.merge(res[res.raceId == e["raceId"]][["driverId", "cname"]], on="driverId")
    rows = [{"Constructor": c, "Stops": len(g), "AvgSeconds": rnd(g.milliseconds.mean() / 1000, 3),
             "FastestSeconds": rnd(g.milliseconds.min() / 1000, 3), "Race": _race_label(e["raceId"])}
            for c, g in p.groupby("cname")]
    return sorted(rows, key=lambda r: (r["AvgSeconds"], r["Constructor"]))[:10]


def standings(e):
    df = data()["res"]
    df = df[df.year == e["year_from"]]
    rows = [{"Driver": n, "Points": float(g.points.fillna(0).sum()), "Wins": int((g.position == 1).sum())}
            for n, g in df.groupby("Name")]
    return sorted(rows, key=lambda r: (-r["Points"], -r["Wins"], r["Driver"]))[:10]


def driver_count(e):
    df = data()["res"]
    df = df[(df.year == e["year_from"]) & df.started]
    return [{"Season": e["year_from"], "DriversWhoStarted": int(df.driverId.nunique()), "Races": _n_races(df)}]


def team_changes(e):
    y1, y2 = e["year_from"], e["year_to"]
    df = data()["res"]
    df = df[df.year.isin([y1, y2])]
    cnt = df.groupby(["driverId", "year", "constructorId"]).raceId.nunique().reset_index(name="n")
    cnt = cnt.sort_values(["n", "constructorId"], ascending=[False, True]).drop_duplicates(["driverId", "year"])
    main = cnt.pivot(index="driverId", columns="year", values="constructorId").dropna()
    main = main[main[y1] != main[y2]]
    d = data()["drivers"].set_index("driverId")
    cname = data()["constructors"].set_index("constructorId").name
    rows = [{"Driver": d.loc[i, "Name"], "FromTeam": cname[int(r[y1])], "ToTeam": cname[int(r[y2])],
             "FromSeason": y1, "ToSeason": y2, "_sort": (d.loc[i, "surname"], d.loc[i, "forename"])}
            for i, r in main.iterrows()]
    rows.sort(key=lambda r: r.pop("_sort"))
    return rows[:20]


def calendar(e):
    r = data()["races"]
    r = r[r.year == e["year_from"]].sort_values("round").head(25)
    c = data()["circuits"].set_index("circuitId")
    return [{"Round": int(x["round"]), "Race": x["name"], "Date": x["date"], "Circuit": c.loc[x.circuitId, "name"],
             "Country": c.loc[x.circuitId, "country"]} for _, x in r.iterrows()]


def driver_dnfs(e):
    df = _time(data()["res"], e)
    df = df[(df.driverId == e["driverIds"][0]) & ~df.classified & df.started]
    per = [(s, _n_races(g)) for s, g in df.groupby("status")]
    total = sum(n for _, n in per)
    rows = [{"Driver": df.Name.iloc[0], "NonFinishes": total, "Cause": s, "Times": n,
             "FromSeason": int(df.year.min()), "ToSeason": int(df.year.max())} for s, n in per]
    return sorted(rows, key=lambda r: (-r["Times"], r["Cause"]))[:10]


def common_causes(e):
    df = _time(data()["res"], e)
    df = df[~df.classified & df.started]
    counts = df.status.value_counts()
    rows = [{"Cause": s, "Times": int(n), "AllNonFinishes": int(counts.sum()), "FromSeason": e["year_from"],
             "ToSeason": e["year_to"]} for s, n in counts.items()]
    return sorted(rows, key=lambda r: (-r["Times"], r["Cause"]))[:10]


def constructor_mechanical(e):
    df = _time(data()["res"], e)
    df = df[df.constructorId == e["constructorIds"][0]]
    mech = df[df.status.isin(MECHANICAL)]
    base = {"Constructor": df.cname.iloc[0], "Entries": len(df), "MechanicalRetirements": len(mech),
            "MechanicalRate": rnd(len(mech) / len(df), 3)}
    span = {"FromSeason": int(df.year.min()), "ToSeason": int(df.year.max())}
    if mech.empty:
        return [{**base, "Cause": None, "Times": 0, **span}]
    rows = [{**base, "Cause": s, "Times": int(n), **span} for s, n in mech.status.value_counts().items()]
    return sorted(rows, key=lambda r: (-r["Times"], r["Cause"]))[:10]


def race_finishers(e):
    df = data()["res"]
    df = df[df.raceId == e["raceId"]]
    outcome = df.status.where(~df.classified, "Classified").where(df.started, "Did not start")
    rows = [{"Race": _race_label(e["raceId"]), "Outcome": o, "Cars": len(g)} for o, g in df.groupby(outcome)]
    return sorted(rows, key=lambda r: (r["Outcome"] != "Classified", -r["Cars"], r["Outcome"]))[:15]


GOLD = {
    "driver_performance.season_summary": season_summary, "driver_performance.career_summary": career_summary,
    "driver_performance.circuit_record": circuit_record, "driver_performance.race_result": race_result,
    "constructor_performance.season_summary": constructor_season,
    "constructor_performance.reliability": reliability, "constructor_performance.drivers": constructor_drivers,
    "constructor_performance.circuit_wins": circuit_wins, "head_to_head.teammate_finish": teammate_finish,
    "head_to_head.points_compare": points_compare, "head_to_head.quali_compare": quali_compare,
    "head_to_head.career_compare": career_compare, "race_circuit_facts.race_podium": race_podium,
    "race_circuit_facts.circuit_races": circuit_races, "race_circuit_facts.circuit_location": circuit_location,
    "race_circuit_facts.circuit_winners": circuit_winners, "qualifying_grid.pole_sitter": pole_sitter,
    "qualifying_grid.driver_poles": driver_poles, "qualifying_grid.grid_gains": grid_gains,
    "qualifying_grid.q3_appearances": q3_appearances, "pit_stops.fastest_in_race": fastest_in_race,
    "pit_stops.stops_per_driver": stops_per_driver, "pit_stops.driver_avg_time": driver_avg_time,
    "pit_stops.team_avg_in_race": team_avg_in_race, "season_history.standings": standings,
    "season_history.driver_count": driver_count, "season_history.team_changes": team_changes,
    "season_history.calendar": calendar, "retirements.driver_dnfs": driver_dnfs,
    "retirements.common_causes": common_causes, "retirements.constructor_mechanical": constructor_mechanical,
    "retirements.race_finishers": race_finishers,
}


def key_values(template: str, rows: list[dict], qid: str | None = None) -> list:
    cols, n = ASKS[qid] if qid in ASKS else KEY[template]
    return [rows[i][c] for i in range(min(n, len(rows))) for c in cols]


def m1_probability(driver_id: int, race_id: int) -> float | None:
    p = pd.read_csv(M1_PREDICTIONS)
    hit = p[(p.driverId == driver_id) & (p.raceId == race_id)]
    return round(float(hit.p_A4.iloc[0]), 6) if len(hit) else None   # CSV float parsing differs in the last digit


def build() -> list[dict]:
    items = []
    for qid, intent, template, question, g in QUESTIONS:
        e = ids(g)
        item = {"id": qid, "intent": intent, "question": question, "template": template,
                "gold_entities": {k: v for k, v in g.items() if k != "features"}, "gold_ids": e}
        if template:
            rows = GOLD[template](e)
            item.update(rows=rows, key=key_values(template, rows, qid) if rows else [],
                        template_key=key_values(template, rows) if rows else [], empty=not rows)
        elif intent == "podium_prediction":
            item["features"] = g.get("features", {})
            item["m1_probability"] = None if item["features"] else m1_probability(e["driverIds"][0], e["raceId"])
        else:
            item["refusal"] = True
        items.append(item)
    for qid, intent, template, turns, expect, g in DIALOGUES:
        e = ids(g)
        rows = GOLD[template](e)
        items.append({"id": qid, "intent": intent, "question": turns[-1], "turns": turns, "expect": expect,
                      "template": template, "gold_entities": g, "gold_ids": e, "rows": rows,
                      "key": key_values(template, rows), "template_key": key_values(template, rows),
                      "empty": not rows})
    return items


def main() -> None:
    items = build()
    single = [i for i in items if "turns" not in i]
    counts = pd.Series([i["intent"] for i in single]).value_counts()
    assert len(single) == 40 and (counts == 4).all(), counts
    with OUT.open("w") as f:
        for item in items:
            f.write(json.dumps(item, default=str) + "\n")
    print(f"wrote {len(single)} questions and {len(items) - len(single)} conversations to {OUT}")
    for i in items:
        gold = ("NO DATA" if i.get("empty") else i.get("key") if i["template"] else
                f"p={i['m1_probability']}" if i["intent"] == "podium_prediction" else "refusal")
        print(f"  {i['id']:4} {i['question'][:62]:62} {gold}")


if __name__ == "__main__":
    main()
