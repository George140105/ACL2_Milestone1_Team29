"""Parameterised Cypher templates (spec 2). Owner: Member 2.

Rules every template follows:
- Values come in only as $parameters (never formatted into the string). Every template receives the full
  parameter set below; unused ones are null.
- Labels, relationship types and their directions are the Milestone 2 schema, unchanged.
- Named columns only; every template ends with LIMIT or an aggregation, and groups by a named entity so
  "no matching data" gives zero rows (the app then says the graph has no data).
- "Starts" count distinct races and leave out entries that never started (did not qualify / prequalify,
  withdrew): in the 1950s two drivers sometimes shared one car, so one driver can have two results in a race.
- "Classified" means status Finished or +N Laps (as in Milestone 2 query 2).

Parameters: $driverId $driverId2 $constructorId $circuitId $raceId $yearFrom $yearTo $beforeYear $beforeDate
"""
from __future__ import annotations

from dataclasses import dataclass, field

PARAMS = ["driverId", "driverId2", "constructorId", "circuitId", "raceId", "yearFrom", "yearTo", "beforeYear",
          "beforeDate"]

# Shared Cypher fragments (constant text, no user input).
NOT_STARTED = "['Did not qualify', 'Did not prequalify', 'Withdrew']"
TIME = ("($yearFrom IS NULL OR r.year >= $yearFrom) AND ($yearTo IS NULL OR r.year <= $yearTo) "
        "AND ($beforeYear IS NULL OR r.year < $beforeYear) AND ($beforeDate IS NULL OR r.date < date($beforeDate))")
CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"
DRIVER_NAME = "d.forename + ' ' + d.surname"

# Milestone 1 MECH_CORE status list (section 2.3), reused so "mechanical" means the same thing.
MECHANICAL = ["Engine", "Gearbox", "Suspension", "Transmission", "Electrical", "Brakes", "Clutch", "Fuel system",
              "Turbo", "Hydraulics", "Overheating", "Ignition", "Oil leak", "Throttle", "Halfshaft", "Oil pressure",
              "Fuel pump", "Differential", "Steering", "Radiator", "Power Unit", "Wheel bearing", "Injection",
              "Fuel pressure", "Water leak", "Alternator", "Exhaust", "Chassis", "Mechanical", "Magneto",
              "Driveshaft", "Axle", "Heat shield fire", "Battery", "Power loss", "Distributor", "Oil pump",
              "Oil pipe", "Electronics", "Vibrations", "Water pressure", "Water pump", "Technical", "Pneumatics",
              "ERS", "Supercharger", "Spark plugs", "Fuel pipe", "Water pipe", "Track rod", "Oil line",
              "Drivetrain", "Engine misfire", "Engine fire", "Crankshaft", "CV joint", "Brake duct",
              "Cooling system", "Launch control", "Fuel"]
MECHANICAL_LIST = "[" + ", ".join(f"'{s}'" for s in MECHANICAL) + "]"

GP_POINTS = "Grand Prix points only: sprint-race points are not in the graph, so totals from 2021 on can be lower than the official standings."
DATA_END = "Data covers 1950 to the end of the 2024 season."


@dataclass(frozen=True)
class Template:
    id: str
    intent: str
    description: str            # the question family it answers
    required: tuple             # slot groups: "driver", "driver2", "constructor", "circuit", "race", "year"
    cypher: str
    scope: str
    optional: tuple = ()
    trace_cypher: str | None = None   # graph results only: returns paths for the subgraph drawing
    columns: tuple = field(default_factory=tuple)


T: dict[str, Template] = {}


def _add(t: Template) -> None:
    assert t.id not in T, t.id
    T[t.id] = t


# =========================================================================== driver_performance
_add(Template(
    id="driver_performance.season_summary", intent="driver_performance",
    description="A driver's points, wins, podiums and starts in a season or range of seasons",
    required=("driver", "year"),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE {TIME}
RETURN {DRIVER_NAME} AS Driver,
       min(s.year) AS FromSeason, max(s.year) AS ToSeason,
       count(DISTINCT CASE WHEN NOT st.status IN {NOT_STARTED} THEN r END) AS Starts,
       sum(res.points) AS Points,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS Podiums""",
    scope=f"Races in the seasons asked about. {GP_POINTS}",
    columns=("Driver", "FromSeason", "ToSeason", "Starts", "Points", "Wins", "Podiums")))

_add(Template(
    id="driver_performance.career_summary", intent="driver_performance",
    description="A driver's whole career: seasons, starts, wins, podiums, points",
    required=("driver",),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status)
RETURN {DRIVER_NAME} AS Driver,
       count(DISTINCT s) AS Seasons, min(s.year) AS FirstSeason, max(s.year) AS LastSeason,
       count(DISTINCT CASE WHEN NOT st.status IN {NOT_STARTED} THEN r END) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS Podiums,
       sum(res.points) AS Points""",
    scope=f"Whole career in the data. {GP_POINTS} {DATA_END}",
    columns=("Driver", "Seasons", "FirstSeason", "LastSeason", "Starts", "Wins", "Podiums", "Points")))

_add(Template(
    id="driver_performance.circuit_record", intent="driver_performance",
    description="A driver's starts, wins, podiums and average finish at one circuit (optionally before a year)",
    required=("driver", "circuit"), optional=("year", "before_year"),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}}),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {NOT_STARTED} AND {TIME}
RETURN {DRIVER_NAME} AS Driver, c.circuit_name AS Circuit,
       count(DISTINCT r) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS Podiums,
       round(avg(toFloat(res.positionOrder)), 2) AS AvgFinish,
       min(r.year) AS FirstYear, max(r.year) AS LastYear""",
    scope="Races at this circuit that the driver started, within the period asked about; average finish uses the official finishing order, retirements included.",
    columns=("Driver", "Circuit", "Starts", "Wins", "Podiums", "AvgFinish", "FirstYear", "LastYear")))

_add(Template(
    id="driver_performance.race_result", intent="driver_performance",
    description="A driver's grid slot, finish, points and status in one race",
    required=("driver", "race"),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {{raceId: $raceId}}),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor), (res)-[:HAS_STATUS]->(st:Status)
RETURN {DRIVER_NAME} AS Driver, toString(r.year) + ' ' + r.name AS Race, c.constructor_name AS Constructor,
       res.grid AS Grid, res.positionText AS Finish, res.points AS Points, st.status AS Status
ORDER BY res.positionOrder
LIMIT 2""",
    trace_cypher="""
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId})
MATCH p2 = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
MATCH p3 = (res)-[:HAS_STATUS]->(:Status)
RETURN p, p2, p3 LIMIT 5""",
    scope="One race. Grid 0 means the driver started from the pit lane or did not start. Finish R = retired, D = disqualified, W = withdrew.",
    columns=("Driver", "Race", "Constructor", "Grid", "Finish", "Points", "Status")))

# =========================================================================== constructor_performance
_add(Template(
    id="constructor_performance.season_summary", intent="constructor_performance",
    description="A team's points, wins and podium finishes in a season or range of seasons",
    required=("constructor", "year"),
    cypher=f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {TIME}
RETURN c.constructor_name AS Constructor, min(s.year) AS FromSeason, max(s.year) AS ToSeason,
       count(DISTINCT r) AS Races, sum(res.points) AS Points,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS Wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS PodiumFinishes""",
    scope=f"Points are the sum of the team's race results. {GP_POINTS} Podium finishes count each car, so a double podium counts 2.",
    columns=("Constructor", "FromSeason", "ToSeason", "Races", "Points", "Wins", "PodiumFinishes")))

_add(Template(
    id="constructor_performance.reliability", intent="constructor_performance",
    description="A team's reliability over a period: entries, classified finishes, rate, mechanical retirements",
    required=("constructor", "year"),
    cypher=f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE {TIME}
WITH c, s, res, st
RETURN c.constructor_name AS Constructor, min(s.year) AS FromSeason, max(s.year) AS ToSeason,
       count(res) AS Entries,
       sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS Classified,
       round(toFloat(sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END)) / count(res), 3) AS Reliability,
       sum(CASE WHEN st.status IN {MECHANICAL_LIST} THEN 1 ELSE 0 END) AS MechanicalRetirements""",
    scope="Every car entry in the period. Reliability = classified finishes (Finished or +N Laps) / entries; mechanical retirements use the Milestone 1 status list.",
    columns=("Constructor", "FromSeason", "ToSeason", "Entries", "Classified", "Reliability", "MechanicalRetirements")))

_add(Template(
    id="constructor_performance.drivers", intent="constructor_performance",
    description="The drivers who raced for a team in a season or range",
    required=("constructor", "year"),
    cypher=f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:BY_DRIVER]->(d:Driver)
WHERE {TIME}
RETURN {DRIVER_NAME} AS Driver, c.constructor_name AS Constructor,
       count(DISTINCT r) AS Races, sum(res.points) AS Points, min(s.year) AS FromSeason, max(s.year) AS ToSeason
ORDER BY Races DESC, Driver
LIMIT 10""",
    trace_cypher=f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE {TIME}
WITH c, res, r ORDER BY r.date DESC
MATCH (res)-[:BY_DRIVER]->(d:Driver)
WITH c, d, head(collect(res)) AS last
MATCH p = (c)<-[:FOR_CONSTRUCTOR]-(last)-[:BY_DRIVER]->(d)
RETURN p LIMIT 8""",
    scope=f"Drivers with at least one race entry for the team in the period, most races first (top 10). {GP_POINTS}",
    columns=("Driver", "Constructor", "Races", "Points", "FromSeason", "ToSeason")))

_add(Template(
    id="constructor_performance.circuit_wins", intent="constructor_performance",
    description="A team's races, wins and podium finishes at one circuit (optionally before a year)",
    required=("constructor", "circuit"), optional=("year", "before_year"),
    cypher=f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(ci:Circuit {{circuitId: $circuitId}})
WHERE {TIME}
RETURN c.constructor_name AS Constructor, ci.circuit_name AS Circuit,
       count(DISTINCT r) AS Races,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS Wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS PodiumFinishes,
       min(r.year) AS FirstYear, max(r.year) AS LastYear""",
    scope="Races at this circuit where the team had at least one entry, within the period asked about. Podium finishes count each car.",
    columns=("Constructor", "Circuit", "Races", "Wins", "PodiumFinishes", "FirstYear", "LastYear")))
