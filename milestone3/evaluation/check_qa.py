"""End-to-end check of the question-answering test set (spec 6). Owner: Member 2.

Run from milestone3/ with Neo4j Desktop running:   python -m evaluation.check_qa

Each question goes through the deployed pipeline (entity extraction, the DEFAULT_METHOD intent classifier, the
router, the template on the live graph) and every failure is attributed to the first stage that went wrong:
    intent   the classifier picked the wrong intent (or UNSURE)
    entity   a required entity is missing or wrong
    query    intent and entities are right but the rows differ from the pandas gold (evaluation/gold.py)
Prediction questions also check the prefilled inputs and, when the question adds none, the Milestone 1 probability.
Out-of-scope questions must be refused; no in-domain question may be.
Conversations (ambiguous names, follow-ups) run through the session pipeline with the real parts: every reply must be
of the expected kind (a clarifying question or an answer), and the final answer must use the expected template,
entities and rows. Their first failing stage is one of: clarification, intent, entity, query.

Writes evaluation/results/qa_retrieval.jsonl: per question the stage verdicts and the retrieved result. The model
comparison (Member 3) reads the retrieved results from this file, so every model answers from the same rows.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import OUT_OF_SCOPE, PODIUM_PREDICTION, Entities  # noqa: E402
from preprocessing import DEFAULT_METHOD, classify, extract  # noqa: E402

TEST_SET = ROOT / "evaluation" / "qa_test_set.jsonl"
OUT = ROOT / "evaluation" / "results" / "qa_retrieval.jsonl"
UNORDERED = {"RaceNames", "Drivers"}     # Cypher collect() order is not fixed
# templates whose ORDER BY can tie (equal pit-stop times): rows with the same value may come back in any order
TIE_ORDER = {"pit_stops.fastest_in_race": "Seconds", "pit_stops.team_avg_in_race": "AvgSeconds"}


def load(path: Path = TEST_SET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plain(v):
    """Graph values -> JSON-safe Python values (neo4j dates, floats with representation noise)."""
    if hasattr(v, "iso_format"):
        return v.iso_format()
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, list):
        return [plain(x) for x in v]
    return v


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 1e-6
    return a == b


def _untie(rows: list[dict], col: str) -> list[dict]:
    return sorted(rows, key=lambda r: (plain(r.get(col)), json.dumps({k: plain(v) for k, v in r.items()},
                                                                       sort_keys=True, default=str)))


def rows_match(got: list[dict], gold: list[dict], template: str | None = None) -> tuple[bool, str]:
    if len(got) != len(gold):
        return False, f"{len(got)} rows, gold has {len(gold)}"
    if template in TIE_ORDER:
        got, gold = _untie(got, TIE_ORDER[template]), _untie(gold, TIE_ORDER[template])
    for i, (g, want) in enumerate(zip(got, gold)):
        for col, v in want.items():
            if col == "RaceNames":                    # up to 5 names, any order, all from the gold set
                if not set(g.get(col) or []) <= set(v) or len(g.get(col) or []) != min(5, len(v)):
                    return False, f"row {i} {col}: {g.get(col)}"
            elif col in UNORDERED:
                continue
            elif not same(plain(g.get(col)), v):
                return False, f"row {i} {col}: got {plain(g.get(col))!r}, gold {v!r}"
    return True, ""


def entity_ids(e: Entities) -> dict:
    out = {}
    if e.drivers:
        out["driverIds"] = [d["driverId"] for d in e.drivers]
    if e.constructors:
        out["constructorIds"] = [c["constructorId"] for c in e.constructors]
    if e.circuit:
        out["circuitId"] = e.circuit["circuitId"]
    if e.race:
        out["raceId"] = e.race["raceId"]
    if e.year_from is not None:
        out["year_from"], out["year_to"] = e.year_from, e.year_to
    if e.before_year is not None:
        out["before_year"] = e.before_year
    return out


def entities_ok(got: dict, gold: dict) -> tuple[bool, str]:
    for k, v in gold.items():
        g = got.get(k)
        if isinstance(v, list) and g is not None and sorted(g) == sorted(v):
            continue
        if g != v:
            return False, f"{k}: got {g}, gold {v}"
    return True, ""


def check(item: dict) -> dict:
    import retrieval

    q = item["question"]
    ex = extract(q)
    pred = classify(q, DEFAULT_METHOD, ex)
    got_ids = entity_ids(ex.entities)
    rec = {"id": item["id"], "question": q, "intent": item["intent"], "predicted_intent": pred.label,
           "intent_score": pred.score, "entities": ex.entities.to_dict(), "ambiguous": list(ex.ambiguous),
           "intent_ok": pred.label == item["intent"]}
    ent_ok, ent_why = entities_ok(got_ids, item["gold_ids"])
    rec["entity_ok"] = ent_ok

    if item["intent"] == OUT_OF_SCOPE:
        rec["refused"] = pred.label == OUT_OF_SCOPE
        rec["stage"] = "ok" if rec["refused"] else "intent"
        rec["why"] = "" if rec["refused"] else f"answered as {pred.label}"
        return rec
    rec["refused"] = pred.label == OUT_OF_SCOPE                 # a wrong refusal of an in-domain question

    if item["intent"] == PODIUM_PREDICTION:
        rec["features"] = ex.entities.features
        feat_ok = ex.entities.features == item["features"]
        rec["stage"], rec["why"] = ("intent", f"routed to {pred.label}") if not rec["intent_ok"] else \
            ("entity", ent_why or f"features {ex.entities.features}, gold {item['features']}") if not (ent_ok and feat_ok) \
            else ("ok", "")
        if ent_ok:
            from prediction import predict
            p = predict(ex.entities)
            rec["probability"] = p.probability
            if item.get("m1_probability") is not None and abs(p.probability - item["m1_probability"]) > 1e-3:
                rec["stage"], rec["why"] = "query", f"p={p.probability:.4f}, Milestone 1 {item['m1_probability']:.4f}"
        return rec

    # retrieval questions: the oracle run (gold intent, extracted entities) isolates the template from the classifier
    oracle = retrieval.run_template(item["template"], ex.entities)
    rows_ok, rows_why = (rows_match(oracle.rows, item["rows"], item["template"]) if not oracle.missing_slots
                         else (False, "missing slots"))
    rec["oracle_rows_ok"] = rows_ok
    live = retrieval.run(pred.label, ex.entities, q) if rec["intent_ok"] else None
    used = live or oracle                                        # what the model comparison answers from
    rec["template"] = used.template_id
    rec["template_ok"] = used.template_id == item["template"]
    rec["retrieval"] = {"intent": used.intent, "template_id": used.template_id, "cypher": used.cypher,
                        "params": {k: plain(v) for k, v in used.params.items()}, "columns": used.columns,
                        "rows": [{k: plain(v) for k, v in r.items()} for r in used.rows],
                        "missing_slots": used.missing_slots, "scope": used.scope}
    if not rec["intent_ok"]:
        rec["stage"], rec["why"] = "intent", f"routed to {pred.label}"
    elif not ent_ok or oracle.missing_slots:
        rec["stage"], rec["why"] = "entity", ent_why or f"missing {oracle.missing_slots}"
    elif not rec["template_ok"]:
        rec["stage"], rec["why"] = "query", f"router chose {used.template_id}"
    elif not rows_ok:
        rec["stage"], rec["why"] = "query", rows_why
    else:
        rec["stage"], rec["why"] = "ok", ""
    return rec


def check_dialogue(item: dict) -> dict:
    """Run the conversation through the session pipeline; no language model is called (answers are judged in
    compare_llms.py), so the check covers clarification, the entity cache, intent, template and rows."""
    import config
    from contracts import Entities as E
    from session.pipeline import Settings, run_turn
    from session.state import SessionState

    config.STUB_PARTS = set()                                  # the real parts, whatever the app is set to
    state, settings = SessionState(), Settings(models=[], intent_method=DEFAULT_METHOD)
    kinds = []
    for text in item["turns"]:
        run_turn(state, text, settings)
        kinds.append(state.messages[-1]["kind"])
    trace = state.messages[-1].get("trace") or {}
    rec = {"id": item["id"], "question": " / ".join(item["turns"]), "intent": item["intent"], "dialogue": True,
           "kinds": kinds, "predicted_intent": trace.get("intent"), "template": trace.get("template_id"),
           "refused": False}
    ents = E(**trace["entities"]) if trace.get("entities") else E()
    rec["entities"] = ents.to_dict()
    rec["intent_ok"] = trace.get("intent") == item["intent"]
    rec["entity_ok"], ent_why = entities_ok(entity_ids(ents), item["gold_ids"])
    rows_ok, rows_why = rows_match(trace.get("rows") or [], item["rows"], item["template"])
    wrong_kind = [(k, e) for k, e in zip(kinds, item["expect"]) if k != e]
    routed = state.pending.intent if state.pending else state.last_intent  # the intent the app worked with
    if wrong_kind and routed and routed != item["intent"]:                  # a clarification for the wrong intent
        rec["stage"], rec["why"] = "intent", f"routed to {routed}; replies {kinds}, expected {item['expect']}"
    elif any({k, e} == {"clarify", "answer"} for k, e in wrong_kind):       # asked when it should answer, or not
        rec["stage"], rec["why"] = "clarification", f"replies {kinds}, expected {item['expect']}"
    elif wrong_kind:                     # refused, asked to rephrase or opened the prediction view: wrong intent
        rec["stage"], rec["why"] = "intent", f"replies {kinds}, expected {item['expect']}"
    elif not rec["intent_ok"]:
        rec["stage"], rec["why"] = "intent", f"answered as {trace.get('intent')} ({trace.get('template_id')})"
    elif not rec["entity_ok"]:
        rec["stage"], rec["why"] = "entity", ent_why
    elif trace.get("template_id") != item["template"]:
        rec["stage"], rec["why"] = "query", f"router chose {trace.get('template_id')}"
    elif not rows_ok:
        rec["stage"], rec["why"] = "query", rows_why
    else:
        rec["stage"], rec["why"] = "ok", ""
    return rec


def summary(recs: list[dict]) -> dict:
    dialogues = [r for r in recs if r.get("dialogue")]
    recs = [r for r in recs if not r.get("dialogue")]
    n = len(recs)
    in_domain = [r for r in recs if r["intent"] != OUT_OF_SCOPE]
    oos = [r for r in recs if r["intent"] == OUT_OF_SCOPE]
    retr = [r for r in recs if "oracle_rows_ok" in r]
    stages = {}
    for r in recs:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    return {"questions": n, "end_to_end_ok": stages.get("ok", 0) / n,
            "intent_accuracy": sum(r["intent_ok"] for r in recs) / n,
            "entity_accuracy": sum(r["entity_ok"] for r in in_domain) / len(in_domain),
            "template_rows_ok_given_entities": sum(r["oracle_rows_ok"] for r in retr) / len(retr),
            "oos_refusal_rate": sum(r["refused"] for r in oos) / len(oos),
            "false_refusal_rate": sum(r["refused"] for r in in_domain) / len(in_domain),
            "failures_by_stage": {k: v for k, v in stages.items() if k != "ok"},
            "conversations_ok": f"{sum(r['stage'] == 'ok' for r in dialogues)}/{len(dialogues)}",
            "intent_method": DEFAULT_METHOD}


def main() -> None:
    items = load()
    recs = []
    for item in items:
        rec = check_dialogue(item) if "turns" in item else check(item)
        recs.append(rec)
        mark = "ok " if rec["stage"] == "ok" else rec["stage"][:6]
        print(f"{mark:6} {item['id']:4} {item['question'][:66]:66} {rec.get('why', '')}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for rec in recs:
            f.write(json.dumps(rec, default=str) + "\n")
    s = summary(recs)
    (OUT.parent / "qa_summary.json").write_text(json.dumps(s, indent=2))
    print("\n" + "\n".join(f"  {k}: {v:.1%}" if isinstance(v, float) else f"  {k}: {v}" for k, v in s.items()))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
