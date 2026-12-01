"""Language-model comparison on the question-answering test set (spec 3.a, 6). Owner: Member 3.

Run from milestone3/ after evaluation/check_qa.py, with Neo4j running and the API keys in .env:
    python -m evaluation.compare_llms                 # every run below; answers are cached
    python -m evaluation.compare_llms --report        # only rebuild the tables from the cache

Every model answers from the same prompts and the same rows: the retrieved results check_qa.py saved
(evaluation/results/qa_retrieval.jsonl). When the classifier routed a question wrongly, the saved rows are the ones
the correct template returns, so this comparison measures the language models, not the classifier.

Runs, per model:
    v1 few-shot   the first prompt version (the "before" of the before-and-after note)
    v2 zero-shot  the second version (no arithmetic, no greeting) without the worked examples
    v2 few-shot   the second version
    v3 zero-shot  the deployed prompt without the worked examples
    v3 few-shot   the deployed prompt (scope in the model's own words, whole numbers as integers, follow-up context)
  on the 32 retrieval questions, plus 5 "no data" stress items (the 4 out-of-scope questions and the empty pit-stop
  question given an empty result: the model must say the data has nothing rather than answer from memory), and
  20 prediction explanations (the 6 explanation cases, the 4 prediction questions and 10 more 2024 predictions
  picked with a fixed seed: 5 predicted podiums, 5 not) with explanation prompt v1 (before) and v2 (after).

Answers are cached in evaluation/cache/ (not committed): a rerun only calls the API for what is missing or failed.
Writes evaluation/results/llm_answers.jsonl, llm_explanations.jsonl, llm_comparison.csv and llm_comparison.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import OUT_OF_SCOPE, PODIUM_PREDICTION, Entities, RetrievalResult  # noqa: E402
from evaluation import metrics  # noqa: E402
from evaluation.gold import key_values  # noqa: E402
from llm import models, prompts, providers  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
CACHE = ROOT / "evaluation" / "cache" / "llm_cache.jsonl"
TEST_SET = ROOT / "evaluation" / "qa_test_set.jsonl"
RETRIEVED = RESULTS / "qa_retrieval.jsonl"
RUNS = [("v1", True), ("v2", False), ("v2", True), ("v3", False), ("v3", True)]
DEPLOYED = prompts.PROMPT_VERSION
EXPLAIN_RUNS = ["v1", "v2"]
# 10 more 2024 test-set predictions (driverId, raceId), drawn with seed 29 from Milestone 1's test predictions,
# one per driver and race, not used anywhere else: 5 predicted podiums, then 5 predicted non-podiums
EXTRA_PREDICTIONS = [(815, 1126), (830, 1132), (847, 1142), (832, 1131), (1, 1138),
                     (848, 1127), (817, 1122), (807, 1142), (855, 1125), (858, 1124)]
PAUSE_S = {"groq": 2.2, "gemini": 4.5}        # free-tier requests per minute, per model
NO_DATA_SCOPE = "Nothing was retrieved for this question."
_lock = threading.Lock()


# --------------------------------------------------------------------------- cache
def _key(model_id: str, messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps([model_id, messages], sort_keys=True).encode()).hexdigest()


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, CACHE.read_text().splitlines()) if r.get("text")}


def call(model_id: str, messages: list[dict], cache: dict, max_tokens: int) -> dict:
    k = _key(model_id, messages)
    if k in cache:
        return cache[k] | {"cached": True}
    try:
        text, tin, tout, latency = providers.chat(model_id, messages, max_tokens=max_tokens)
        rec = {"key": k, "text": text, "input_tokens": tin, "output_tokens": tout, "latency_s": round(latency, 3),
               "error": None}
    except Exception as exc:                       # not cached: a rerun tries again
        return {"key": k, "text": None, "error": f"{type(exc).__name__}: {exc}"[:300], "input_tokens": None,
                "output_tokens": None, "latency_s": None, "cached": False}
    with _lock:
        cache[k] = rec
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    time.sleep(PAUSE_S[models.BY_ID[model_id]["provider"]])
    return rec | {"cached": False}


# --------------------------------------------------------------------------- the items
def answer_items() -> list[dict]:
    """The 32 retrieval questions and the 5 no-data items, each with the result every model is given."""
    gold = {i["id"]: i for i in map(json.loads, TEST_SET.read_text().splitlines())}
    if not RETRIEVED.exists():
        sys.exit(f"{RETRIEVED} is missing: run python -m evaluation.check_qa first")
    items = []
    for rec in map(json.loads, RETRIEVED.read_text().splitlines()):
        g = gold[rec["id"]]
        if "turns" in g:                            # conversations are checked in check_qa.py
            continue
        ents = Entities(**rec["entities"])
        if g["template"]:
            r = RetrievalResult(**rec["retrieval"])
        elif g["intent"] == OUT_OF_SCOPE:
            r = RetrievalResult(intent=OUT_OF_SCOPE, template_id="none", cypher="", params={}, scope=NO_DATA_SCOPE)
        else:
            continue                                # predictions are explained, not answered
        # gold facts = what the correct template returned at evaluation time (spec 6); check_qa.py has already
        # compared those rows with the independent pandas gold, so key_matches_pandas is a sanity flag
        key = key_values(g["template"], r.rows, g["id"]) if g["template"] and r.rows else []
        if g["template"] and not rec.get("template_ok", True):   # rows from a wrong template are not the gold
            key = g.get("key", [])
        items.append({"id": g["id"], "intent": g["intent"], "question": g["question"], "retrieval": r,
                      "entities": ents, "key": key, "key_matches_pandas": key == g.get("key", []),
                      "no_data": not r.rows})
    return items


def explain_items() -> list[dict]:
    from prediction import predict, prefill
    cases = json.loads((ROOT / "evaluation" / "explain_cases.json").read_text())["cases"]
    out = []
    for c in cases:
        e = Entities(drivers=[{"driverId": c["driverId"], "name": c["driver"]}] if c["driverId"] else [],
                     race={"raceId": c["raceId"], "name": c["race"], "year": 0} if c["raceId"] else None,
                     features=c["overrides"] if c["driverId"] else {})
        overrides = None if c["driverId"] else {k: v["value"] for k, v in prefill(e).items()} | c["overrides"]
        out.append({"id": c["id"], "question": c["question"], "prediction": predict(e, overrides)})
    for rec in map(json.loads, RETRIEVED.read_text().splitlines()):
        if rec["intent"] == PODIUM_PREDICTION and not rec.get("dialogue"):
            out.append({"id": rec["id"], "question": rec["question"],
                        "prediction": predict(Entities(**rec["entities"]))})
    from evaluation.gold import data
    names = data()["drivers"].set_index("driverId").Name
    races = data()["races"].set_index("raceId")
    for did, rid in EXTRA_PREDICTIONS:
        race = races.loc[rid]
        e = Entities(drivers=[{"driverId": did, "name": names[did]}],
                     race={"raceId": rid, "name": race["name"], "year": int(race.year)})
        out.append({"id": f"x-{did}-{rid}", "question": f"Predict {names[did]} at the {race.year} {race['name']}",
                    "prediction": predict(e)})
    return out


# --------------------------------------------------------------------------- one model
def run_model(model_id: str, answers: list[dict], explains: list[dict], cache: dict, out: list, out_e: list) -> None:
    first = True
    for version, few in RUNS:
        for it in answers:
            msgs = prompts.answer_messages(it["question"], it["retrieval"], it["entities"], few_shot=few,
                                           version=version)
            res = call(model_id, msgs, cache, max_tokens=300)
            if first and res["error"] and "NotFound" in res["error"] and models.BY_ID[model_id]["optional"]:
                print(f"  {model_id}: not served, skipped ({res['error'][:80]})")
                return
            first = False
            given = msgs[-1]["content"]
            text = res["text"] or ""
            m = {"error": res["error"]}
            if res["text"]:
                m |= metrics.faithfulness(text, given)
                m |= {"correctness": metrics.correctness(text, it["key"]) if not it["no_data"] else None,
                      "unsupported_names": metrics.unsupported_names(text, given),
                      "refused": metrics.refused(text), "sentences": metrics.sentences(text),
                      "banned": metrics.banned(text, metrics.ANSWER_BANNED)}
            out.append({"model": model_id, "prompt": version, "few_shot": few, "id": it["id"],
                        "intent": it["intent"], "question": it["question"], "no_data": it["no_data"],
                        "answer": res["text"], "latency_s": res["latency_s"], "input_tokens": res["input_tokens"],
                        "output_tokens": res["output_tokens"], "cached": res["cached"], **m})
    for version in EXPLAIN_RUNS:
        for it in explains:
            p = it["prediction"]
            msgs = prompts.explain_messages(p, version)
            res = call(model_id, msgs, cache, max_tokens=400)
            m = {"error": res["error"]}
            if res["text"]:
                m |= metrics.faithfulness(res["text"], msgs[-1]["content"])
                m |= metrics.explanation_fidelity(res["text"], p.shap_top, msgs[-1]["content"])
                m |= {"causal": metrics.banned(res["text"], metrics.CAUSAL),
                      "sentences": metrics.sentences(res["text"])}
            out_e.append({"model": model_id, "prompt": version, "id": it["id"], "question": it["question"],
                          "probability": p.probability, "explanation": res["text"], "latency_s": res["latency_s"],
                          "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"], **m})


# --------------------------------------------------------------------------- tables
def md_table(df) -> str:
    if df is None or not len(df):
        return "(none)"
    cols = list(df.columns)
    fmt = lambda v: "" if v is None or v != v else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)])


def _col(g, name):
    return g[name].tolist() if name in g else []


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarise(answers: list[dict], explains: list[dict]):
    import pandas as pd
    rows = []
    for (model, prompt, few), g in pd.DataFrame(answers).groupby(["model", "prompt", "few_shot"], sort=False):
        ok = g[g.error.isna()]
        data, empty = ok[~ok.no_data], ok[ok.no_data]
        rows.append({"model": model, "prompt": prompt, "shots": "few" if few else "zero",
                     "answered": f"{len(ok)}/{len(g)}",
                     "correctness": _mean(_col(data, "correctness")),
                     "faithfulness": _mean(_col(ok, "faithfulness")),
                     "answers_with_unsupported_numbers": _mean([float(bool(u)) for u in _col(ok, "unsupported")]),
                     "answers_with_unsupported_names": _mean([float(bool(u)) for u in _col(ok, "unsupported_names")]),
                     "no_data_refusal": _mean([float(r) for r in _col(empty, "refused")]),
                     "banned_words": _mean([float(bool(b)) for b in _col(ok, "banned")]),
                     "mean_latency_s": _mean(_col(ok, "latency_s")),
                     "mean_input_tokens": _mean(_col(ok, "input_tokens")),
                     "mean_output_tokens": _mean(_col(ok, "output_tokens"))})
    table = pd.DataFrame(rows)
    erows = []
    if explains:
        for (model, prompt), g in pd.DataFrame(explains).groupby(["model", "prompt"], sort=False):
            ok = g[g.error.isna()]
            erows.append({"model": model, "prompt": prompt, "explained": f"{len(ok)}/{len(g)}",
                          "answers_with_unsupported_numbers": _mean([float(bool(u)) for u in _col(ok, "unsupported")]),
                          "fidelity_top3": _mean(_col(ok, "fidelity")),
                          "named_features_not_given": _mean([float(bool(x)) for x in _col(ok, "named_not_given")]),
                          "faithfulness": _mean(_col(ok, "faithfulness")),
                          "causal_language": _mean([float(bool(c)) for c in _col(ok, "causal")]),
                          "mean_latency_s": _mean(_col(ok, "latency_s")),
                          "mean_input_tokens": _mean(_col(ok, "input_tokens")),
                          "mean_output_tokens": _mean(_col(ok, "output_tokens"))})
    return table, pd.DataFrame(erows)


def write_report(answers: list[dict], explains: list[dict]) -> None:
    if not answers:
        sys.exit("no answers to report: run without --report first")
    table, etable = summarise(answers, explains)
    table.to_csv(RESULTS / "llm_comparison.csv", index=False)
    etable.to_csv(RESULTS / "llm_explanations.csv", index=False)
    deployed = table[(table.prompt == DEPLOYED) & (table.shots == "few")]
    shots = table[table.prompt == DEPLOYED].sort_values(["model", "shots"])
    before_after = table[table.shots == "few"].sort_values(["model", "prompt"])
    md = ["# Language-model comparison", "",
          f"{len({a['id'] for a in answers if not a['no_data']})} retrieval questions and "
          f"{len({a['id'] for a in answers if a['no_data']})} no-data items per run; same prompts and rows for "
          "every model. Correctness is measured against the rows the correct template returned at evaluation time. "
          "Correctness and faithfulness are means over answered items; the 'answers_with_' columns "
          "and refusal are shares of answers.", "",
          f"## Deployed prompt ({DEPLOYED}, few-shot)", "", md_table(deployed), "",
          f"## Zero-shot vs few-shot (prompt {DEPLOYED})", "", md_table(shots), "",
          "## Before and after: prompt v1 vs v2 vs v3 (few-shot)", "", md_table(before_after), "",
          "## Prediction explanations: prompt v1 (before) vs v2 (after)", "",
          md_table(etable.sort_values(["model", "prompt"]) if len(etable) else etable), ""]
    (RESULTS / "llm_comparison.md").write_text("\n".join(md))
    print("\n".join(md))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true", help="rebuild the tables from the saved answers only")
    ap.add_argument("--models", nargs="+", choices=models.MODEL_IDS, default=models.MODEL_IDS)
    args = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.report:
        read = lambda p: [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []  # noqa: E731
        write_report(read(RESULTS / "llm_answers.jsonl"), read(RESULTS / "llm_explanations.jsonl"))
        return

    answers, explains = answer_items(), explain_items()
    off = [a["id"] for a in answers if not a["no_data"] and not a["key_matches_pandas"]]
    if off:
        print(f"note: template rows differ from the pandas gold for {off}; run check_qa.py to see why")
    cache = load_cache()
    todo = [m for m in args.models if providers.has_key(models.BY_ID[m]["provider"])]
    for m in set(args.models) - set(todo):
        print(f"  {m}: no API key, skipped")
    calls = len(todo) * (len(RUNS) * len(answers) + len(EXPLAIN_RUNS) * len(explains))
    print(f"{len(answers)} answer items x {len(RUNS)} runs + {len(explains)} explanations, {len(todo)} models: "
          f"{calls} answers, {sum(1 for _ in cache)} already cached")
    out, out_e, threads = [], [], []
    for m in todo:                                      # one thread per model: each keeps its own rate limit
        t = threading.Thread(target=run_model, args=(m, answers, explains, cache, out, out_e))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    order = {m: i for i, m in enumerate(models.MODEL_IDS)}
    out.sort(key=lambda a: (order[a["model"]], a["prompt"], not a["few_shot"], a["id"]))
    out_e.sort(key=lambda a: (order[a["model"]], a["prompt"], a["id"]))
    with (RESULTS / "llm_answers.jsonl").open("w") as f:
        f.writelines(json.dumps(a, default=str) + "\n" for a in out)
    with (RESULTS / "llm_explanations.jsonl").open("w") as f:
        f.writelines(json.dumps(a, default=str) + "\n" for a in out_e)
    failed = sum(1 for a in out + out_e if a["error"])
    if failed:
        print(f"\n{failed} calls failed (rate limit or provider error): rerun the same command to fill them in")
    write_report(out, out_e)


if __name__ == "__main__":
    main()
