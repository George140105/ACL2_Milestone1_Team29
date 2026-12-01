"""Run the retrieval test questions against the live Neo4j graph and log everything.

Run from milestone3/ with Neo4j Desktop running:   python evaluation/check_retrieval.py
Writes logs/retrieval_check.log. Expected values come from the Milestone 2 verification queries; everything
else is printed for a one-time check by hand, after which its first row is frozen as an assertion.
"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from retrieval import run  # noqa: E402
from retrieval_cases import CASES, EMPTY, M2_REGRESSION, MISSING  # noqa: E402

LINES, RESULTS = [], []


def log(s=""):
    print(s)
    LINES.append(str(s))


def close(a, b):
    return abs(a - b) < 1e-6 if isinstance(b, float) else a == b


def check(kind, q, intent, ents, expected_template, expected):
    log(f"\n--- [{kind}] {q}")
    try:
        t0 = time.time()
        r = run(intent, ents, q)
        ms = (time.time() - t0) * 1000
        ok = r.template_id == expected_template
        log(f"template {r.template_id} ({'as expected' if ok else 'EXPECTED ' + expected_template}) | "
            f"{len(r.rows)} rows | {ms:.0f} ms | missing {r.missing_slots}")
        for row in r.rows[:10]:
            log("  " + " | ".join(f"{k}={v}" for k, v in row.items()))
        if r.subgraph:
            log(f"  subgraph: {len(r.subgraph['nodes'])} nodes, {len(r.subgraph['edges'])} edges, types "
                f"{sorted({e['type'] for e in r.subgraph['edges']})}")
        if kind == "empty":
            ok = ok and not r.rows
        if expected and r.rows:
            diffs = {k: (r.rows[0].get(k), v) for k, v in expected.items() if k != "_rows" and not close(r.rows[0].get(k), v)}
            if "_rows" in expected and len(r.rows) != expected["_rows"]:
                diffs["_rows"] = (len(r.rows), expected["_rows"])
            ok = ok and not diffs
            log("  expected values match" if not diffs else f"  MISMATCH (got, expected): {diffs}")
        elif expected:
            ok = False
            log("  MISMATCH: no rows")
        RESULTS.append(ok)
        log("  PASS" if ok else "  FAIL")
    except Exception as e:  # noqa: BLE001 - log every failure and keep going
        RESULTS.append(False)
        log(f"  ERROR {type(e).__name__}: {e}")
        LINES.append(traceback.format_exc())


def main():
    log(f"Neo4j {config.NEO4J_URI}")
    for c in CASES:
        check("case", *c)
    for c in M2_REGRESSION:
        check("m2", *c)
    for c in EMPTY:
        check("empty", *c)
    for q, intent, ents, missing in MISSING:
        log(f"\n--- [missing] {q}")
        r = run(intent, ents, q)
        ok = r.missing_slots == missing and not r.rows
        RESULTS.append(ok)
        log(f"  missing {r.missing_slots} (expected {missing}) {'PASS' if ok else 'FAIL'}")
    log(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    config.LOG_DIR.mkdir(exist_ok=True)
    (config.LOG_DIR / "retrieval_check.log").write_text("\n".join(LINES), encoding="utf-8")
    print(f"Wrote {config.LOG_DIR / 'retrieval_check.log'}")


if __name__ == "__main__":
    main()
