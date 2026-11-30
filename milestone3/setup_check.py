"""Setup check (not a deliverable): verifies the graph and the saved Milestone 1 model.

Run from milestone3/:  python setup_check.py
Writes logs/setup_check.log so the result can be shared.
"""
import re
import sys
import time
import traceback

import config

LINES = []
OK = []


def log(msg=""):
    print(msg)
    LINES.append(str(msg))


def check(name, passed, detail=""):
    OK.append(passed)
    log(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def check_environment():
    log("== Environment")
    log(f"python {sys.version.split()[0]}")
    import joblib, numpy, pandas, shap, sklearn
    log(f"scikit-learn {sklearn.__version__} | shap {shap.__version__} | numpy {numpy.__version__} "
        f"| pandas {pandas.__version__} | joblib {joblib.__version__}")
    check("scikit-learn matches Kaggle (1.6.1)", sklearn.__version__ == "1.6.1", sklearn.__version__)
    has_pw = config.NEO4J_PASSWORD not in ("", "your_password")
    check(".env password set", has_pw, "" if has_pw else "copy .env.example to .env and set NEO4J_PASSWORD")


# Expected first rows of the five Milestone 2 queries (from milestone2/check_output.txt)
EXPECTED_FIRST = {
    "1": ["Max Verstappen", 388.5, 10],
    "2": ["Mercedes", 320, 298, 0.93125],
    "3": ["Mercedes", 100, 75, 25],
    "4": ["Ayrton Senna", 10, 3.8, 6],
    "5": [6],
}


def check_graph():
    log("\n== Neo4j graph")
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        check("connect", True, config.NEO4J_URI)
        with driver.session() as s:
            n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            r = s.run("MATCH ()-[x]->() RETURN count(x) AS c").single()["c"]
            check("node count 51113", n == 51113, str(n))
            check("relationship count 163510", r == 163510, str(r))
            text = config.M2_QUERIES.read_text(encoding="utf-8")
            parts = re.split(r"^//(\d+)\. Query \d+\s*$", text, flags=re.M)
            for i in range(1, len(parts), 2):
                num, q = parts[i], parts[i + 1].strip()
                t = time.time()
                rows = s.run(q).values()
                got = list(rows[0]) if rows else None
                exp = EXPECTED_FIRST[num]
                same = got is not None and all(
                    (abs(g - e) < 1e-9 if isinstance(e, float) else g == e) for g, e in zip(got, exp))
                check(f"M2 query {num} first row", same, f"{got[:len(exp)] if got else None} "
                      f"({len(rows)} rows, {time.time() - t:.2f}s)")
    finally:
        driver.close()


def check_model():
    log("\n== Saved Milestone 1 model")
    import joblib
    import numpy as np
    import pandas as pd
    import shap
    from sklearn.metrics import average_precision_score, roc_auc_score

    card = joblib.load(config.MODELS_DIR / "model_card.joblib")
    pre = joblib.load(config.MODELS_DIR / "preprocessing.joblib")
    rf = joblib.load(config.MODELS_DIR / "random_forest.joblib")
    thr = card["thresholds"][config.DEPLOYED_MODEL]
    check("threshold RF 0.36", round(thr, 2) == 0.36, f"{thr:.2f}")

    m = pd.read_csv(config.M1_OUTPUTS_DIR / "modeling_table.csv")
    te = m[m["split"] == "test"].reset_index(drop=True)
    p = rf.predict_proba(pre.transform(te[card["features"]]))[:, 1]
    y = te["podium"].to_numpy()
    roc, pr = roc_auc_score(y, p), average_precision_score(y, p)
    check("RF test ROC-AUC 0.9384", abs(roc - 0.9383967) < 1e-6, f"{roc:.4f}")
    check("RF test PR-AUC 0.7198", abs(pr - 0.7197685) < 1e-6, f"{pr:.4f}")

    saved = pd.read_csv(config.M1_OUTPUTS_DIR / "test_predictions.csv")
    mg = te[["resultId"]].assign(p=p).merge(saved[["resultId", "p_A4"]], on="resultId")
    diff = float(np.abs(mg["p"] - mg["p_A4"]).max())
    check("row-level match with Kaggle predictions", diff < 1e-9, f"{len(mg)} rows, max diff {diff:.1e}")

    ex = shap.TreeExplainer(rf)
    z = pre.transform(te[card["features"]].iloc[[0]])
    sv = np.asarray(ex.shap_values(z, check_additivity=False))
    sv = sv[:, :, 1] if sv.ndim == 3 else sv
    total = float(np.ravel(ex.expected_value)[-1] + sv.sum())
    check("live SHAP adds up to the probability", abs(total - p[0]) < 1e-6, f"{total:.4f} vs {p[0]:.4f}")


def main():
    for step in (check_environment, check_graph, check_model):
        try:
            step()
        except Exception as e:
            check(step.__name__, False, f"{type(e).__name__}: {e}")
            LINES.append(traceback.format_exc())
    log(f"\n{sum(OK)}/{len(OK)} checks passed")
    config.LOG_DIR.mkdir(exist_ok=True)
    (config.LOG_DIR / "setup_check.log").write_text("\n".join(LINES), encoding="utf-8")
    print(f"Wrote {config.LOG_DIR / 'setup_check.log'}")


if __name__ == "__main__":
    main()
