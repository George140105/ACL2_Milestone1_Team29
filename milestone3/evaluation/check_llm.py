"""Live check of the language-model layer on the real graph and the saved model (spec 3, 4.c).

Run from milestone3/ with Neo4j Desktop running and GROQ_API_KEY in .env:   python evaluation/check_llm.py
Asks every model 4 graph questions (zero-shot and few-shot) and 2 explanations, scores each answer with
evaluation/metrics.py and writes logs/llm_check.log. A model whose key is missing, or an optional model the
provider does not serve, is reported and skipped.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import llm  # noqa: E402
import retrieval  # noqa: E402
from contracts import Entities  # noqa: E402
from evaluation import metrics  # noqa: E402
from evaluation.retrieval_cases import CASES  # noqa: E402
from llm import providers  # noqa: E402
from prediction import predict  # noqa: E402

QUESTIONS = [0, 9, 16, 29]         # season summary, head-to-head, pole sitter, retirement causes (list answer)
EXPLAIN = ["podium-correct", "non-podium-correct"]
PAUSE_S = 2.5                      # stay under Groq's free-tier requests per minute
LINES = []


def log(s=""):
    print(s)
    LINES.append(str(s))


def show(a, score):
    status = a.error or f"{a.latency_s:.2f}s, {a.input_tokens} in / {a.output_tokens} out"
    log(f"    [{status}] {a.text}")
    log(f"    metrics {json.dumps(score)}")
    if a.error:
        log(f"    reason: {llm.LAST_ERROR}")


def main():
    if not config.GROQ_API_KEY:
        sys.exit("GROQ_API_KEY is missing from milestone3/.env")
    retrieved = []
    for i in QUESTIONS:
        question, intent, ents, _, expected = CASES[i]
        retrieved.append((question, ents, retrieval.run(intent, ents, question), expected))
    cases = {c["id"]: c for c in json.loads(Path(__file__).with_name("explain_cases.json").read_text())["cases"]}
    preds = []
    for cid in EXPLAIN:
        c = cases[cid]
        e = Entities(drivers=[{"driverId": c["driverId"], "name": c["driver"]}],
                     race={"raceId": c["raceId"], "name": c["race"], "year": 0})
        preds.append(predict(e))

    unavailable = []
    for model_id in llm.MODEL_IDS:
        log(f"\n=========== {model_id}")
        provider = llm.MODELS[llm.MODEL_IDS.index(model_id)]["provider"]
        if not providers.has_key(provider):
            log(f"  skipped: no {providers.KEY_NAMES[provider]} in milestone3/.env")
            continue
        for n, (question, ents, r, expected) in enumerate(retrieved):
            for few in (False, True):
                a = llm.answer(question, r, model_id, few_shot=few, entities=ents)
                time.sleep(PAUSE_S)
                if n == 0 and not few and a.error and "NotFound" in (llm.LAST_ERROR or "") \
                        and llm.MODELS[llm.MODEL_IDS.index(model_id)]["optional"]:
                    unavailable.append(model_id)
                    log(f"  optional model not served, skipped: {llm.LAST_ERROR}")
                    break
                log(f"  {'few-shot' if few else 'zero-shot'} | {question}")
                show(a, metrics.score_answer(a.text, a.prompt.split("[user]")[-1], expected))
            if model_id in unavailable:
                break
        if model_id in unavailable:
            continue
        for p in preds:
            a = llm.explain(p, model_id)
            time.sleep(PAUSE_S)
            log(f"  explain | {p.driver['name']}, {p.race['year']} {p.race['name']}, p={p.probability:.3f}")
            show(a, metrics.score_explanation(a.text, a.prompt))

    config.LOG_DIR.mkdir(exist_ok=True)
    out = config.LOG_DIR / "llm_check.log"
    out.write_text("\n".join(LINES) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
