"""Error analysis by stage (spec 6). Owner: Member 2.

Run from milestone3/ after evaluation/check_qa.py and evaluation/compare_llms.py:
    python -m evaluation.error_analysis

Follows each of the 40 test questions through the deployed system and stops at the first stage that failed:
    clarification a conversation asked when it should have answered, or the other way round
    intent        the classifier chose the wrong intent or was unsure (out-of-scope questions not refused)
    entity        a driver, team, circuit, race or season was missed or wrong
    query         the template returned rows that differ from the pandas gold
    misread rows  the rows were right but the answer leaves out or misstates what was asked
                  (correctness below 1 with no number or name the model was not given)
    hallucination the answer states a number or a name that is not in what the model was given
Pipeline stages come from check_qa.py (the live run with the deployed classifier). The two model stages use each
compared model's answer with the deployed prompt (prompts.PROMPT_VERSION, few-shot); for questions the classifier got wrong, those answers
were made from the correct rows, so both kinds of failure are counted. Prediction questions stop at the pipeline
stages (their explanations are scored separately in compare_llms.py).
Writes evaluation/results/error_analysis.md and error_analysis.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm.prompts import PROMPT_VERSION as DEPLOYED  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
STAGES = ["clarification", "intent", "entity", "query", "misread rows", "hallucination"]


def _read(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        sys.exit(f"{path} is missing: run check_qa.py and compare_llms.py first")
    return [json.loads(x) for x in path.read_text().splitlines()]


def model_stage(a: dict) -> tuple[str, str]:
    if a.get("error") or not a.get("answer"):
        return "api error", a.get("error") or "no answer"
    extra = [str(n) for n in a.get("unsupported", [])] + a.get("unsupported_names", [])
    if extra:
        return "hallucination", "not in the context: " + ", ".join(extra)
    if a["no_data"]:
        return ("ok", "") if a.get("refused") else ("misread rows", "answered although the data had nothing")
    if (a.get("correctness") or 0) < 1:
        return "misread rows", f"states {a.get('correctness', 0):.0%} of what was asked"
    return "ok", ""


def analyse() -> pd.DataFrame:
    pipeline = {r["id"]: r for r in _read("qa_retrieval.jsonl")}
    answers = [a for a in _read("llm_answers.jsonl") if a["prompt"] == DEPLOYED and a["few_shot"]]
    rows = []
    for a in answers:
        p = pipeline[a["id"]]
        if a["intent"] == "out_of_scope":
            # the app refuses before any model is called; the model's no-data answer is a separate stress test
            stage, why = (p["stage"], p.get("why", "")) if p["stage"] != "ok" else ("ok", "")
        elif p["stage"] != "ok":
            stage, why = p["stage"], p.get("why", "")
        else:
            stage, why = model_stage(a)
        rows.append({"model": a["model"], "id": a["id"], "intent": a["intent"], "question": a["question"],
                     "stage": stage, "why": why, "answer": a.get("answer") or ""})
    for p in pipeline.values():           # prediction questions and conversations: pipeline stages only
        if p["intent"] == "podium_prediction" or p.get("dialogue"):
            rows.append({"model": "(pipeline)", "id": p["id"], "intent": p["intent"], "question": p["question"],
                         "stage": p["stage"], "why": p.get("why", ""), "answer": ""})
    return pd.DataFrame(rows)


def main() -> None:
    df = analyse()
    df.to_csv(RESULTS / "error_analysis.csv", index=False)
    md = ["# Error analysis by stage", "",
          "First failing stage for each question and model (deployed prompt, few-shot). Pipeline failures are the "
          "same for every model.", ""]
    counts = df.pivot_table(index="model", columns="stage", values="id", aggfunc="count", fill_value=0)
    cols = [c for c in STAGES + ["api error", "ok"] if c in counts.columns]
    md += ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    md += [f"| {m} | " + " | ".join(str(int(counts.loc[m, c])) for c in cols) + " |" for m in counts.index]
    md.append("")
    for stage in STAGES:
        pipeline_stage = stage in ("clarification", "intent", "entity", "query")
        ex = df[df.stage == stage].drop_duplicates("id" if pipeline_stage else ["id", "model"])
        if ex.empty:
            continue
        md += [f"## {stage} ({len(ex)})", ""]
        for r in ex.head(6).itertuples():
            who = "" if pipeline_stage else f" [{r.model}]"
            md.append(f"- {r.id}{who}: {r.question} ({r.why})")
            if r.answer and stage in ("misread rows", "hallucination"):
                md.append(f"  > {r.answer}")
        md.append("")
    # the model stages on their own: every answer was made from the correct template's rows, so this shows what the
    # models get wrong even where the classifier failed first (those cases are hidden in the table above)
    answers = [a for a in _read("llm_answers.jsonl") if a["prompt"] == DEPLOYED and a["few_shot"]]
    own = pd.DataFrame([{"model": a["model"], "id": a["id"], "question": a["question"],
                         "stage": model_stage(a)[0], "why": model_stage(a)[1], "answer": a.get("answer") or ""}
                        for a in answers])
    own.to_csv(RESULTS / "error_analysis_models.csv", index=False)
    md += ["## Model stages on the correct rows, for every question", "",
           "Each model's answers made from the correct template's rows, whatever the classifier did.", ""]
    oc = own.pivot_table(index="model", columns="stage", values="id", aggfunc="count", fill_value=0)
    ocols = [c for c in ["misread rows", "hallucination", "api error", "ok"] if c in oc.columns]
    md += ["| model | " + " | ".join(ocols) + " |", "|" + "---|" * (len(ocols) + 1)]
    md += [f"| {m} | " + " | ".join(str(int(oc.loc[m, c])) for c in ocols) + " |" for m in oc.index]
    md.append("")
    for r in own[own.stage.isin(["misread rows", "hallucination"])].itertuples():
        md += [f"- {r.id} [{r.model}] {r.stage}: {r.question} ({r.why})", f"  > {r.answer}"]
    md.append("")
    (RESULTS / "error_analysis.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
