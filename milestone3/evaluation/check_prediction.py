"""Run the explanation cases against the saved model and the live graph, and prove the date cutoff.

Run from milestone3/ with Neo4j Desktop running:   python evaluation/check_prediction.py
Writes logs/prediction_check.log.
"""
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from contracts import Entities  # noqa: E402
from prediction import predict, prefill  # noqa: E402
from retrieval import graph  # noqa: E402
from retrieval.templates import TIME  # noqa: E402

# latest race date each fact template could have counted, with the same parameters and time filter
VERIFY = {
    "driver_performance.circuit_record": f"MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) WHERE {TIME} RETURN max(r.date) AS last",
    "driver_performance.season_summary": f"MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(r:Race) WHERE {TIME} RETURN max(r.date) AS last",
    "constructor_performance.reliability": f"MATCH (:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(r:Race) WHERE {TIME} RETURN max(r.date) AS last",
}
LINES, OK = [], []


def log(s=""):
    print(s)
    LINES.append(str(s))


def main():
    cases = json.loads(Path(__file__).with_name("explain_cases.json").read_text())["cases"]
    for c in cases:
        log(f"\n--- {c['id']}: {c['question']}")
        try:
            e = Entities(drivers=[{"driverId": c["driverId"], "name": c["driver"]}] if c["driverId"] else [],
                         race={"raceId": c["raceId"], "name": c["race"], "year": 0} if c["raceId"] else None,
                         features=c["overrides"] if c["driverId"] else {})
            overrides = None
            if not c["driverId"]:                                   # manual entry: form values = defaults + typed values
                overrides = {k: v["value"] for k, v in prefill(e).items()} | c["overrides"]
            r = predict(e, overrides)
            log(f"probability {r.probability:.3f} | class {'podium' if r.predicted_podium else 'no podium'} "
                f"(threshold {r.threshold:.2f}) | actual {r.actual_finish} | defaulted {len(r.defaulted)}")
            for s in r.shap_top[:5]:
                log(f"  SHAP {s['feature']:<30} value={s['value']!s:<8} {100 * s['contribution']:+.1f} pp")
            exp, ok = c["expected"], True
            if "probability" in exp:
                ok &= abs(r.probability - exp["probability"]) < 0.001
            if "predicted_podium" in exp:
                ok &= r.predicted_podium == exp["predicted_podium"]
            ok &= r.actual_finish == exp.get("actual_finish")
            for f in r.graph_facts:
                last = graph.run(VERIFY[f["template_id"]], f["params"])[0]["last"]
                before = last is None or last < f["params"]["beforeDate"]
                ok &= before
                log(f"  FACT {f['fact']}  [latest race counted: {last} < {f['params']['beforeDate']}: {before}]")
            if c["driverId"] and not r.graph_facts:
                ok = False
                log("  no graph facts returned")
            OK.append(ok)
            log("  PASS" if ok else "  FAIL")
        except Exception as ex:  # noqa: BLE001
            OK.append(False)
            log(f"  ERROR {type(ex).__name__}: {ex}")
            LINES.append(traceback.format_exc())
    log(f"\n{sum(OK)}/{len(OK)} cases passed")
    config.LOG_DIR.mkdir(exist_ok=True)
    (config.LOG_DIR / "prediction_check.log").write_text("\n".join(LINES), encoding="utf-8")
    print(f"Wrote {config.LOG_DIR / 'prediction_check.log'}")


if __name__ == "__main__":
    main()
