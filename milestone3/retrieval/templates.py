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
PIT_CAP = "60000"   # stops longer than 60 s are almost always red-flag stoppages; left out of averages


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
    season_pair: bool = False         # one season Y given -> compare Y-1 with Y (team changes)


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

# =========================================================================== head_to_head
_add(Template(
    id="head_to_head.teammate_finish", intent="head_to_head",
    description="Two drivers as teammates: shared races and who finished ahead (optionally at one team, in a period)",
    required=("driver", "driver2"), optional=("constructor", "year"),
    cypher=f"""
MATCH (d1:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {{driverId: $driverId2}}),
      (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE ($constructorId IS NULL OR c.constructorId = $constructorId) AND {TIME}
RETURN d1.forename + ' ' + d1.surname AS Driver1, d2.forename + ' ' + d2.surname AS Driver2,
       c.constructor_name AS Constructor, count(DISTINCT r) AS SharedRaces,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS Driver1Ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS Driver2Ahead,
       min(r.year) AS FromSeason, max(r.year) AS ToSeason
ORDER BY SharedRaces DESC, Constructor
LIMIT 5""",
    scope="Races where both drove for the same team; 'ahead' compares the official finishing order, retirements included.",
    columns=("Driver1", "Driver2", "Constructor", "SharedRaces", "Driver1Ahead", "Driver2Ahead", "FromSeason", "ToSeason")))

_add(Template(
    id="head_to_head.points_compare", intent="head_to_head",
    description="Two drivers' points, wins and podiums side by side in a season or range",
    required=("driver", "driver2", "year"),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE d.driverId IN [$driverId, $driverId2] AND {TIME}
RETURN {DRIVER_NAME} AS Driver, min(s.year) AS FromSeason, max(s.year) AS ToSeason,
       count(DISTINCT r) AS Races, sum(res.points) AS Points,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS Podiums
ORDER BY Points DESC
LIMIT 2""",
    scope=f"Each driver's races in the period, whichever team they drove for. {GP_POINTS}",
    columns=("Driver", "FromSeason", "ToSeason", "Races", "Points", "Wins", "Podiums")))

_add(Template(
    id="head_to_head.quali_compare", intent="head_to_head",
    description="Who out-qualified whom in the qualifying sessions both took part in (optionally as teammates at one team)",
    required=("driver", "driver2"), optional=("constructor", "year"),
    cypher=f"""
MATCH (d1:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {{driverId: $driverId2}}),
      (q1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), (q2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE ($constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId)) AND {TIME}
RETURN d1.forename + ' ' + d1.surname AS Driver1, d2.forename + ' ' + d2.surname AS Driver2,
       count(DISTINCT r) AS SharedSessions,
       sum(CASE WHEN q1.position < q2.position THEN 1 ELSE 0 END) AS Driver1Ahead,
       sum(CASE WHEN q2.position < q1.position THEN 1 ELSE 0 END) AS Driver2Ahead,
       min(r.year) AS FromSeason, max(r.year) AS ToSeason""",
    scope="Qualifying sessions both drivers took part in; qualifying data starts in 1994.",
    columns=("Driver1", "Driver2", "SharedSessions", "Driver1Ahead", "Driver2Ahead", "FromSeason", "ToSeason")))

_add(Template(
    id="head_to_head.career_compare", intent="head_to_head",
    description="Two drivers' careers side by side: seasons, starts, wins, podiums, points",
    required=("driver", "driver2"),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE d.driverId IN [$driverId, $driverId2]
RETURN {DRIVER_NAME} AS Driver, count(DISTINCT s) AS Seasons, min(s.year) AS FirstSeason, max(s.year) AS LastSeason,
       count(DISTINCT CASE WHEN NOT st.status IN {NOT_STARTED} THEN r END) AS Starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS Podiums,
       sum(res.points) AS Points
ORDER BY Wins DESC
LIMIT 2""",
    scope=f"Whole careers in the data. Points totals are not comparable across eras (the points system changed many times). {GP_POINTS}",
    columns=("Driver", "Seasons", "FirstSeason", "LastSeason", "Starts", "Wins", "Podiums", "Points")))

# =========================================================================== race_circuit_facts
_add(Template(
    id="race_circuit_facts.race_podium", intent="race_circuit_facts",
    description="Winner and podium of one race, with the circuit",
    required=("race",),
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId})-[:AT_CIRCUIT]->(ci:Circuit),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE res.positionOrder <= 3
RETURN res.positionOrder AS Position, d.forename + ' ' + d.surname AS Driver, c.constructor_name AS Constructor,
       res.points AS Points, toString(r.year) + ' ' + r.name AS Race, ci.circuit_name AS Circuit
ORDER BY Position
LIMIT 6""",
    trace_cypher="""
MATCH p = (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId})
WHERE res.positionOrder <= 3
MATCH p2 = (r)-[:AT_CIRCUIT]->(:Circuit)
RETURN p, p2 LIMIT 6""",
    scope="The top three of the official finishing order of that race.",
    columns=("Position", "Driver", "Constructor", "Points", "Race", "Circuit")))

_add(Template(
    id="race_circuit_facts.circuit_races", intent="race_circuit_facts",
    description="How many championship races a circuit has held, and when",
    required=("circuit",), optional=("year", "before_year"),
    cypher=f"""
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}})
WHERE {TIME}
RETURN c.circuit_name AS Circuit, count(r) AS Races, min(r.year) AS FirstYear, max(r.year) AS LastYear,
       collect(DISTINCT r.name)[0..5] AS RaceNames""",
    scope=f"World Championship races at this circuit within the period asked about. {DATA_END}",
    columns=("Circuit", "Races", "FirstYear", "LastYear", "RaceNames")))

_add(Template(
    id="race_circuit_facts.circuit_location", intent="race_circuit_facts",
    description="Where a circuit is: city, country, coordinates, races held",
    required=("circuit",),
    cypher="""
MATCH (c:Circuit {circuitId: $circuitId})
OPTIONAL MATCH (r:Race)-[:AT_CIRCUIT]->(c)
RETURN c.circuit_name AS Circuit, c.circuit_loc AS Location, c.circuit_country AS Country,
       c.lat AS Latitude, c.lng AS Longitude, count(r) AS RacesHeld""",
    trace_cypher="""
MATCH p = (r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
WITH p, r ORDER BY r.date DESC
RETURN p LIMIT 5""",
    scope="Location as recorded in the data set.",
    columns=("Circuit", "Location", "Country", "Latitude", "Longitude", "RacesHeld")))

_add(Template(
    id="race_circuit_facts.circuit_winners", intent="race_circuit_facts",
    description="The drivers with the most wins at a circuit (optionally before a year)",
    required=("circuit",), optional=("year", "before_year"),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}})
WHERE res.position = 1 AND {TIME}
RETURN {DRIVER_NAME} AS Driver, c.circuit_name AS Circuit, count(DISTINCT r) AS Wins,
       min(r.year) AS FirstWin, max(r.year) AS LastWin
ORDER BY Wins DESC, Driver
LIMIT 5""",
    scope="Race wins at this circuit within the period asked about, top 5 drivers.",
    columns=("Driver", "Circuit", "Wins", "FirstWin", "LastWin")))

# =========================================================================== qualifying_grid
_add(Template(
    id="qualifying_grid.pole_sitter", intent="qualifying_grid",
    description="Pole position and the top three in qualifying for one race",
    required=("race",),
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race {raceId: $raceId}),
      (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE q.position <= 3
RETURN q.position AS QualifyingPosition, d.forename + ' ' + d.surname AS Driver, c.constructor_name AS Constructor,
       coalesce(q.q3, q.q2, q.q1) AS DecidingLap, toString(r.year) + ' ' + r.name AS Race
ORDER BY QualifyingPosition
LIMIT 3""",
    trace_cypher="""
MATCH p = (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race {raceId: $raceId})
WHERE q.position <= 3
RETURN p LIMIT 3""",
    scope="Qualifying classification (data starts in 1994); the deciding lap is the driver's time in the last session they reached. The starting grid can differ after penalties.",
    columns=("QualifyingPosition", "Driver", "Constructor", "DecidingLap", "Race")))

_add(Template(
    id="qualifying_grid.driver_poles", intent="qualifying_grid",
    description="A driver's pole positions and front-row starts from qualifying in a season or range",
    required=("driver", "year"),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {TIME}
RETURN {DRIVER_NAME} AS Driver, min(s.year) AS FromSeason, max(s.year) AS ToSeason,
       count(DISTINCT r) AS QualifyingSessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS Poles,
       sum(CASE WHEN q.position <= 2 THEN 1 ELSE 0 END) AS FrontRow""",
    scope="Pole = first in qualifying (data starts in 1994); penalties can change the actual starting grid.",
    columns=("Driver", "FromSeason", "ToSeason", "QualifyingSessions", "Poles", "FrontRow")))

_add(Template(
    id="qualifying_grid.grid_gains", intent="qualifying_grid",
    description="Which drivers gained the most places from their grid slot to the finish in a race",
    required=("race",),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {{raceId: $raceId}}),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE res.grid > 0 AND {CLASSIFIED}
RETURN {DRIVER_NAME} AS Driver, res.grid AS Grid, res.positionOrder AS Finish,
       res.grid - res.positionOrder AS PlacesGained, toString(r.year) + ' ' + r.name AS Race
ORDER BY PlacesGained DESC, Finish
LIMIT 5""",
    scope="Classified finishers with a grid slot (pit-lane starts left out); places gained = grid slot minus finishing position.",
    columns=("Driver", "Grid", "Finish", "PlacesGained", "Race")))

_add(Template(
    id="qualifying_grid.q3_appearances", intent="qualifying_grid",
    description="How often a driver reached Q3 in a season or range",
    required=("driver", "year"),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {TIME}
RETURN {DRIVER_NAME} AS Driver, min(s.year) AS FromSeason, max(s.year) AS ToSeason,
       count(DISTINCT r) AS QualifyingSessions,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS Q3Appearances""",
    scope="A Q3 appearance means a Q3 lap time is recorded; the three-part format starts in 2006.",
    columns=("Driver", "FromSeason", "ToSeason", "QualifyingSessions", "Q3Appearances")))

# =========================================================================== pit_stops
_add(Template(
    id="pit_stops.fastest_in_race", intent="pit_stops",
    description="The fastest pit stops in a race",
    required=("race",),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race {{raceId: $raceId}})
RETURN {DRIVER_NAME} AS Driver, p.stop AS Stop, p.lap AS Lap, round(p.milliseconds / 1000.0, 3) AS Seconds,
       toString(r.year) + ' ' + r.name AS Race
ORDER BY p.milliseconds
LIMIT 5""",
    scope="Pit-lane time from entry to exit, not the stationary time; pit-stop data starts in 2011.",
    columns=("Driver", "Stop", "Lap", "Seconds", "Race")))

_add(Template(
    id="pit_stops.stops_per_driver", intent="pit_stops",
    description="Number of stops per driver in a race, and the race average",
    required=("race",),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race {{raceId: $raceId}})
WITH r, d, count(p) AS stops, avg(CASE WHEN p.milliseconds < {PIT_CAP} THEN p.milliseconds END) AS ms
WITH r, collect({{d: d, stops: stops, ms: ms}}) AS rows, avg(stops) AS raceAvg
UNWIND rows AS x
RETURN x.d.forename + ' ' + x.d.surname AS Driver, x.stops AS Stops, round(x.ms / 1000.0, 3) AS AvgSeconds,
       round(raceAvg, 2) AS RaceAvgStopsPerDriver, toString(r.year) + ' ' + r.name AS Race
ORDER BY Stops DESC, Driver
LIMIT 10""",
    scope="Drivers who made at least one stop (top 10 by stops); averages leave out stops over 60 s, usually red-flag stoppages. Pit-stop data starts in 2011.",
    columns=("Driver", "Stops", "AvgSeconds", "RaceAvgStopsPerDriver", "Race")))

_add(Template(
    id="pit_stops.driver_avg_time", intent="pit_stops",
    description="A driver's pit-stop count and average stop time in a season or range",
    required=("driver", "year"),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {TIME}
RETURN {DRIVER_NAME} AS Driver, min(s.year) AS FromSeason, max(s.year) AS ToSeason,
       count(DISTINCT r) AS Races, count(p) AS Stops,
       round(avg(CASE WHEN p.milliseconds < {PIT_CAP} THEN p.milliseconds END) / 1000.0, 3) AS AvgSeconds,
       round(min(p.milliseconds) / 1000.0, 3) AS FastestSeconds""",
    scope="Pit-lane time per stop; the average leaves out stops over 60 s (usually red-flag stoppages). Pit-stop data starts in 2011.",
    columns=("Driver", "FromSeason", "ToSeason", "Races", "Stops", "AvgSeconds", "FastestSeconds")))

_add(Template(
    id="pit_stops.team_avg_in_race", intent="pit_stops",
    description="Average and fastest pit-stop time per team in a race",
    required=("race",),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race {{raceId: $raceId}}),
      (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE p.milliseconds < {PIT_CAP}
RETURN c.constructor_name AS Constructor, count(p) AS Stops,
       round(avg(p.milliseconds) / 1000.0, 3) AS AvgSeconds, round(min(p.milliseconds) / 1000.0, 3) AS FastestSeconds,
       toString(r.year) + ' ' + r.name AS Race
ORDER BY AvgSeconds
LIMIT 10""",
    scope="A stop counts for the team the driver raced for in that race; stops over 60 s (usually red-flag stoppages) left out. Pit-stop data starts in 2011.",
    columns=("Constructor", "Stops", "AvgSeconds", "FastestSeconds", "Race")))

# =========================================================================== season_history
_add(Template(
    id="season_history.standings", intent="season_history",
    description="The points table of a season: leader and top 10",
    required=("year",),
    cypher="""
MATCH (s:Season {year: $yearFrom})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WITH d, sum(coalesce(res.points, 0.0)) AS Points, sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins
RETURN d.forename + ' ' + d.surname AS Driver, Points, Wins
ORDER BY Points DESC, Wins DESC, Driver
LIMIT 10""",
    scope=f"Sum of race points in that season, top 10. {GP_POINTS} Before 1991 not all results counted towards the title, so this can differ from the official table.",
    columns=("Driver", "Points", "Wins")))

_add(Template(
    id="season_history.driver_count", intent="season_history",
    description="How many drivers started at least one race in a season",
    required=("year",),
    cypher=f"""
MATCH (s:Season {{year: $yearFrom}})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {NOT_STARTED}
RETURN s.year AS Season, count(DISTINCT d) AS DriversWhoStarted, count(DISTINCT r) AS Races""",
    scope="Drivers with at least one start (entries that did not qualify or withdrew are left out).",
    columns=("Season", "DriversWhoStarted", "Races")))

_add(Template(
    id="season_history.team_changes", intent="season_history",
    description="Drivers whose main team changed from one season to another",
    required=("year",), season_pair=True,
    cypher="""
MATCH (r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:IN_SEASON]->(s:Season)
WHERE s.year IN [$yearFrom, $yearTo]
WITH d, s.year AS year, c, count(DISTINCT r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, year, collect(c)[0] AS main
WITH d, collect({year: year, team: main}) AS mains
WHERE size(mains) = 2
WITH d, [m IN mains WHERE m.year = $yearFrom][0].team AS t1, [m IN mains WHERE m.year = $yearTo][0].team AS t2
WHERE t1 <> t2
RETURN d.forename + ' ' + d.surname AS Driver, t1.constructor_name AS FromTeam, t2.constructor_name AS ToTeam,
       $yearFrom AS FromSeason, $yearTo AS ToSeason
ORDER BY d.surname, d.forename
LIMIT 20""",
    trace_cypher="""
MATCH (r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:IN_SEASON]->(s:Season)
WHERE s.year IN [$yearFrom, $yearTo]
WITH d, s.year AS year, c, count(DISTINCT r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, year, collect(c)[0] AS main
WITH d, collect({year: year, team: main}) AS mains
WHERE size(mains) = 2
WITH d, [m IN mains WHERE m.year = $yearFrom][0].team AS t1, [m IN mains WHERE m.year = $yearTo][0].team AS t2
WHERE t1 <> t2
WITH d, t1, t2 ORDER BY d.surname LIMIT 4
WITH [p = (d)<-[:BY_DRIVER]-(x:Result)-[:FOR_CONSTRUCTOR]->(t1) WHERE (x)-[:FOR_RACE]->(:Race {year: $yearFrom}) | p][0] AS p1,
     [p = (d)<-[:BY_DRIVER]-(y:Result)-[:FOR_CONSTRUCTOR]->(t2) WHERE (y)-[:FOR_RACE]->(:Race {year: $yearTo}) | p][0] AS p2
RETURN p1, p2""",
    scope="Main team = the team a driver had the most race entries with in that season; drivers who raced in only one of the two seasons are left out. Asked about one season, it is compared with the season before.",
    columns=("Driver", "FromTeam", "ToTeam", "FromSeason", "ToSeason")))

_add(Template(
    id="season_history.calendar", intent="season_history",
    description="The races of a season in order, with circuits",
    required=("year",),
    cypher="""
MATCH (s:Season {year: $yearFrom})<-[:IN_SEASON]-(r:Race)-[:AT_CIRCUIT]->(c:Circuit)
RETURN r.round AS Round, r.name AS Race, r.date AS Date, c.circuit_name AS Circuit, c.circuit_country AS Country
ORDER BY Round
LIMIT 25""",
    trace_cypher="""
MATCH p = (s:Season {year: $yearFrom})<-[:IN_SEASON]-(r:Race)-[:AT_CIRCUIT]->(:Circuit)
WITH p, r ORDER BY r.round
RETURN p LIMIT 6""",
    scope="World Championship rounds of that season (sprint races are not separate rounds).",
    columns=("Round", "Race", "Date", "Circuit", "Country")))

# =========================================================================== retirements
_add(Template(
    id="retirements.driver_dnfs", intent="retirements",
    description="A driver's non-finishes in a season or range, by cause",
    required=("driver", "year"),
    cypher=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE {TIME} AND NOT {CLASSIFIED} AND NOT st.status IN {NOT_STARTED}
WITH d, st.status AS cause, count(DISTINCT r) AS n, min(s.year) AS y1, max(s.year) AS y2
WITH d, collect({{cause: cause, n: n}}) AS causes, sum(n) AS total, min(y1) AS fromSeason, max(y2) AS toSeason
UNWIND causes AS x
RETURN {DRIVER_NAME} AS Driver, total AS NonFinishes, x.cause AS Cause, x.n AS Times,
       fromSeason AS FromSeason, toSeason AS ToSeason
ORDER BY Times DESC, Cause
LIMIT 10""",
    scope="Races the driver started but was not classified (retirements and disqualifications), grouped by recorded cause. No rows means no non-finishes in the period.",
    columns=("Driver", "NonFinishes", "Cause", "Times", "FromSeason", "ToSeason")))

_add(Template(
    id="retirements.common_causes", intent="retirements",
    description="The most common retirement causes in a season or range",
    required=("year",),
    cypher=f"""
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season), (res)-[:HAS_STATUS]->(st:Status)
WHERE {TIME} AND NOT {CLASSIFIED} AND NOT st.status IN {NOT_STARTED}
WITH st.status AS cause, count(res) AS n
WITH collect({{cause: cause, n: n}}) AS causes, sum(n) AS total
UNWIND causes AS x
RETURN x.cause AS Cause, x.n AS Times, total AS AllNonFinishes, $yearFrom AS FromSeason, $yearTo AS ToSeason
ORDER BY Times DESC, Cause
LIMIT 10""",
    scope="Every car that started but was not classified in the period, grouped by recorded cause (top 10).",
    columns=("Cause", "Times", "AllNonFinishes", "FromSeason", "ToSeason")))

_add(Template(
    id="retirements.constructor_mechanical", intent="retirements",
    description="A team's mechanical retirements in a season or range, by cause",
    required=("constructor", "year"),
    cypher=f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE {TIME}
WITH c, count(res) AS entries, [x IN collect(st.status) WHERE x IN {MECHANICAL_LIST}] AS mech,
     min(s.year) AS fromSeason, max(s.year) AS toSeason
UNWIND (CASE WHEN size(mech) = 0 THEN [null] ELSE mech END) AS cause
WITH c, entries, mech, fromSeason, toSeason, cause, count(cause) AS n
RETURN c.constructor_name AS Constructor, entries AS Entries, size(mech) AS MechanicalRetirements,
       round(toFloat(size(mech)) / entries, 3) AS MechanicalRate, cause AS Cause, n AS Times,
       fromSeason AS FromSeason, toSeason AS ToSeason
ORDER BY Times DESC, Cause
LIMIT 10""",
    scope="Every car entry of the team in the period; mechanical causes use the Milestone 1 status list. A row with no cause means zero mechanical retirements.",
    columns=("Constructor", "Entries", "MechanicalRetirements", "MechanicalRate", "Cause", "Times", "FromSeason", "ToSeason")))

_add(Template(
    id="retirements.race_finishers", intent="retirements",
    description="How many cars were classified in a race, and who retired and why",
    required=("race",),
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {{raceId: $raceId}}), (res)-[:HAS_STATUS]->(st:Status)
WITH r, CASE WHEN {CLASSIFIED} THEN 'Classified'
             WHEN st.status IN {NOT_STARTED} THEN 'Did not start'
             ELSE st.status END AS Outcome, collect({DRIVER_NAME}) AS drivers
RETURN toString(r.year) + ' ' + r.name AS Race, Outcome, size(drivers) AS Cars,
       CASE WHEN Outcome = 'Classified' THEN [] ELSE drivers[0..6] END AS Drivers
ORDER BY CASE WHEN Outcome = 'Classified' THEN 0 ELSE 1 END, Cars DESC, Outcome
LIMIT 15""",
    scope="Every entry of that race: classified finishers (Finished or +N Laps) counted, non-finishers listed by recorded cause.",
    columns=("Race", "Outcome", "Cars", "Drivers")))
