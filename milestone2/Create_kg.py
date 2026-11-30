"""
Milestone 2: build the Formula 1 Knowledge Graph in Neo4j.

Reads the CSV files in the same directory as this script and the Neo4j
credentials from config.txt (KEY=VALUE lines, read by key). Re-running the
script does not create duplicates: every node and relationship is MERGEd on
its unique identifier, and uniqueness constraints back those identifiers.
"""

import csv
import os
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 2000
MISSING = {"\\N", ""}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def read_config(path=os.path.join(BASE_DIR, "config.txt")):
    """Return the config as a dict keyed by name (URI, USERNAME, PASSWORD, ...)."""
    config = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    return config


# ---------------------------------------------------------------------------
# Type conversion. Missing values (\N or empty) return None, and None values
# are dropped from the property map so the property is never stored.
# ---------------------------------------------------------------------------
def to_int(v):
    return None if v in MISSING else int(v)


def to_float(v):
    return None if v in MISSING else float(v)


def to_str(v):
    return None if v in MISSING else v


def to_date(v):
    return None if v in MISSING else date.fromisoformat(v)


def read_rows(filename):
    with open(os.path.join(BASE_DIR, filename), encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def build(filename, spec):
    """spec maps output property name -> (csv column, converter).
    Returns a list of dicts with missing values removed."""
    rows = []
    for raw in read_rows(filename):
        row = {}
        for prop, (col, conv) in spec.items():
            value = conv(raw[col])
            if value is not None:
                row[prop] = value
        rows.append(row)
    return rows


def split(row, keys):
    """Split a row into (relationship keys, node properties)."""
    props = {k: v for k, v in row.items() if k not in keys}
    return {k: row[k] for k in keys}, props


# ---------------------------------------------------------------------------
# Neo4j helpers
# ---------------------------------------------------------------------------
CONSTRAINTS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


def create_constraints(session):
    for label, prop in CONSTRAINTS:
        name = f"{label.lower()}_{prop.lower()}_unique"
        session.run(
            f"CREATE CONSTRAINT {name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
        )


def run_batches(session, query, rows, label):
    for i in range(0, len(rows), BATCH_SIZE):
        session.run(query, rows=rows[i:i + BATCH_SIZE]).consume()
    print(f"  {label}: {len(rows)} rows")


# ---------------------------------------------------------------------------
# Entity nodes
# ---------------------------------------------------------------------------
def load_entities(session):
    drivers = build("drivers.csv", {
        "driverId": ("driverId", to_int),
        "driverRef": ("driverRef", to_str),
        "number": ("number", to_int),
        "code": ("code", to_str),
        "forename": ("forename", to_str),
        "surname": ("surname", to_str),
        "dob": ("dob", to_date),
        "nationality": ("nationality", to_str),
    })
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (d:Driver {driverId: row.driverId})
        SET d += row
    """, drivers, "Driver")

    constructors = build("constructors.csv", {
        "constructorId": ("constructorId", to_int),
        "constructorRef": ("constructorRef", to_str),
        "constructor_name": ("name", to_str),
        "constructor_nationality": ("nationality", to_str),
    })
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (c:Constructor {constructorId: row.constructorId})
        SET c += row
    """, constructors, "Constructor")

    circuits = build("circuits.csv", {
        "circuitId": ("circuitId", to_int),
        "circuitRef": ("circuitRef", to_str),
        "circuit_name": ("name", to_str),
        "circuit_loc": ("location", to_str),
        "circuit_country": ("country", to_str),
        "lat": ("lat", to_float),
        "lng": ("lng", to_float),
        "alt": ("alt", to_int),
    })
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (c:Circuit {circuitId: row.circuitId})
        SET c += row
    """, circuits, "Circuit")

    seasons = build("seasons.csv", {"year": ("year", to_int)})
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (:Season {year: row.year})
    """, seasons, "Season")

    statuses = build("status.csv", {
        "statusId": ("statusId", to_int),
        "status": ("status", to_str),
    })
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (s:Status {statusId: row.statusId})
        SET s += row
    """, statuses, "Status")


def load_races(session):
    rows = []
    for row in build("races.csv", {
        "raceId": ("raceId", to_int),
        "year": ("year", to_int),
        "round": ("round", to_int),
        "name": ("name", to_str),
        "date": ("date", to_date),
        "time": ("time", to_str),
        "circuitId": ("circuitId", to_int),
    }):
        keys, props = split(row, ["circuitId"])
        rows.append({**keys, "raceId": row["raceId"], "year": row["year"], "props": props})
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (r:Race {raceId: row.raceId})
        SET r += row.props
        WITH r, row
        MATCH (c:Circuit {circuitId: row.circuitId})
        MATCH (s:Season {year: row.year})
        MERGE (r)-[:AT_CIRCUIT]->(c)
        MERGE (r)-[:IN_SEASON]->(s)
    """, rows, "Race")


# ---------------------------------------------------------------------------
# Fact nodes
# ---------------------------------------------------------------------------
def load_results(session):
    rows = []
    for row in build("results.csv", {
        "resultId": ("resultId", to_int),
        "number": ("number", to_int),
        "grid": ("grid", to_int),
        "position": ("position", to_int),
        "positionText": ("positionText", to_str),
        "positionOrder": ("positionOrder", to_int),
        "points": ("points", to_float),
        "laps": ("laps", to_int),
        "time": ("time", to_str),
        "milliseconds": ("milliseconds", to_int),
        "fastestLap": ("fastestLap", to_int),
        "rank": ("rank", to_int),
        "fastestLapTime": ("fastestLapTime", to_str),
        "fastestLapSpeed": ("fastestLapSpeed", to_float),
        "raceId": ("raceId", to_int),
        "driverId": ("driverId", to_int),
        "constructorId": ("constructorId", to_int),
        "statusId": ("statusId", to_int),
    }):
        keys, props = split(row, ["raceId", "driverId", "constructorId", "statusId"])
        rows.append({**keys, "resultId": row["resultId"], "props": props})
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (res:Result {resultId: row.resultId})
        SET res += row.props
        WITH res, row
        MATCH (r:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MATCH (c:Constructor {constructorId: row.constructorId})
        MATCH (s:Status {statusId: row.statusId})
        MERGE (res)-[:FOR_RACE]->(r)
        MERGE (res)-[:BY_DRIVER]->(d)
        MERGE (res)-[:FOR_CONSTRUCTOR]->(c)
        MERGE (res)-[:HAS_STATUS]->(s)
    """, rows, "Result")


def load_qualifying(session):
    rows = []
    for row in build("qualifying.csv", {
        "qualifyId": ("qualifyId", to_int),
        "number": ("number", to_int),
        "position": ("position", to_int),
        "q1": ("q1", to_str),
        "q2": ("q2", to_str),
        "q3": ("q3", to_str),
        "raceId": ("raceId", to_int),
        "driverId": ("driverId", to_int),
        "constructorId": ("constructorId", to_int),
    }):
        keys, props = split(row, ["raceId", "driverId", "constructorId"])
        rows.append({**keys, "qualifyId": row["qualifyId"], "props": props})
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (q:Qualifying {qualifyId: row.qualifyId})
        SET q += row.props
        WITH q, row
        MATCH (r:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MATCH (c:Constructor {constructorId: row.constructorId})
        MERGE (q)-[:FOR_RACE]->(r)
        MERGE (q)-[:BY_DRIVER]->(d)
        MERGE (q)-[:FOR_CONSTRUCTOR]->(c)
    """, rows, "Qualifying")


def load_pit_stops(session):
    rows = []
    for row in build("pit_stops.csv", {
        "stop": ("stop", to_int),
        "lap": ("lap", to_int),
        "time": ("time", to_str),
        "duration": ("duration", to_str),
        "milliseconds": ("milliseconds", to_int),
        "raceId": ("raceId", to_int),
        "driverId": ("driverId", to_int),
    }):
        keys, props = split(row, ["raceId", "driverId"])
        event_id = f"{row['raceId']}:{row['driverId']}:{row['stop']}"
        props["eventId"] = event_id
        rows.append({**keys, "eventId": event_id, "props": props})
    run_batches(session, """
        UNWIND $rows AS row
        MERGE (p:PitStop {eventId: row.eventId})
        SET p += row.props
        WITH p, row
        MATCH (r:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MERGE (p)-[:FOR_RACE]->(r)
        MERGE (p)-[:BY_DRIVER]->(d)
    """, rows, "PitStop")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def print_summary(session):
    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print("\nNodes per label:")
    for rec in session.run(
        "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c ORDER BY label"
    ):
        print(f"  {rec['label']}: {rec['c']}")
    print("Relationships per type:")
    for rec in session.run(
        "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS c ORDER BY type"
    ):
        print(f"  {rec['type']}: {rec['c']}")
    print(f"\nTotal nodes: {nodes} (expected 51113)")
    print(f"Total relationships: {rels} (expected 163510)")


def main():
    config = read_config()
    driver = GraphDatabase.driver(
        config["URI"], auth=(config["USERNAME"], config["PASSWORD"])
    )
    driver.verify_connectivity()
    try:
        with driver.session() as session:
            print("Creating constraints...")
            create_constraints(session)
            print("Loading entity nodes...")
            load_entities(session)
            print("Loading races...")
            load_races(session)
            print("Loading fact nodes...")
            load_results(session)
            load_qualifying(session)
            load_pit_stops(session)
            print_summary(session)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
