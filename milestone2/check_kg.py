"""Helper (not a deliverable): run queries.txt and some schema checks, write check_output.txt."""
import os
import re

from neo4j import GraphDatabase

from Create_kg import BASE_DIR, read_config

TYPE_CHECKS = [
    ("Driver", ["driverId", "number", "dob", "forename"]),
    ("Circuit", ["circuitId", "lat", "lng", "alt"]),
    ("Race", ["raceId", "year", "round", "date", "time"]),
    ("Result", ["resultId", "grid", "position", "positionOrder", "points", "milliseconds",
                "fastestLap", "rank", "fastestLapTime", "fastestLapSpeed"]),
    ("Qualifying", ["qualifyId", "number", "position", "q1", "q2", "q3"]),
    ("PitStop", ["eventId", "stop", "lap", "duration", "milliseconds"]),
    ("Season", ["year"]),
]


def main():
    cfg = read_config()
    out = []
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    with driver.session() as s:
        n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        r = s.run("MATCH ()-[x]->() RETURN count(x) AS c").single()["c"]
        out.append(f"NODES {n}  RELS {r}\n")

        out.append("== Property types (valueType, counts) ==")
        for label, props in TYPE_CHECKS:
            for p in props:
                try:
                    rows = s.run(
                        f"MATCH (n:{label}) WHERE n.{p} IS NOT NULL "
                        f"RETURN valueType(n.{p}) AS t, count(*) AS c"
                    ).data()
                    missing = s.run(
                        f"MATCH (n:{label}) WHERE n.{p} IS NULL RETURN count(*) AS c"
                    ).single()["c"]
                    out.append(f"{label}.{p}: {rows}  absent={missing}")
                except Exception as e:  # older Neo4j without valueType()
                    out.append(f"{label}.{p}: check failed ({e.__class__.__name__})")
        bad = s.run("MATCH (n) UNWIND keys(n) AS k WITH n, k WHERE n[k] IN ['\\\\N', ''] "
                    "RETURN count(*) AS c").single()["c"]
        out.append(f"Properties holding '\\N' or '': {bad}\n")

        text = open(os.path.join(BASE_DIR, "queries.txt"), encoding="utf-8").read()
        parts = re.split(r"^//(\d+)\. Query \d+\s*$", text, flags=re.M)
        for i in range(1, len(parts), 2):
            num, q = parts[i], parts[i + 1].strip()
            out.append(f"== Query {num} ==")
            try:
                res = s.run(q)
                out.append(" | ".join(res.keys()))
                for rec in res:
                    out.append(" | ".join(str(v) for v in rec.values()))
            except Exception as e:
                out.append(f"ERROR: {e}")
            out.append("")
    driver.close()
    with open(os.path.join(BASE_DIR, "check_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("Wrote check_output.txt")


if __name__ == "__main__":
    main()
