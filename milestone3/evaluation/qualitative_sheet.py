"""Qualitative sheet for two raters (spec 6). Owner: Member 3.

Run from milestone3/ after evaluation/compare_llms.py:
    python -m evaluation.qualitative_sheet               # prints the items, writes results/qualitative_sheet.csv
    python -m evaluation.qualitative_sheet --summarise   # after both raters filled it in: means and agreement

Covers every compared model's answer to the 40 test questions with the deployed prompts (prompts.PROMPT_VERSION, few-shot):
the 32 retrieval answers, the 4 out-of-scope questions (answered with no data, so the model has to say so), and
the 4 prediction questions (their explanations). Each rater scores fluency from 1 (hard to read, robotic or wrong
register) to 5 (reads like a knowledgeable person talking), and flags causal language (an input "caused", "led to"
or was "the reason for" a result). The auto_* columns are the scripts' hints, not scores.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import metrics  # noqa: E402
from llm import models  # noqa: E402
from llm.prompts import EXPLAIN_VERSION, PROMPT_VERSION as DEPLOYED  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
SHEET = RESULTS / "qualitative_sheet.csv"
RUBRIC = """Fluency (1-5): 5 reads like a knowledgeable person talking, precise and natural; 4 natural with a small
awkwardness; 3 understandable but stiff, repetitive or list-like; 2 hard to follow or wrong register; 1 broken.
Causal flag (Y/N): Y when the text says an input caused, led to or was the reason for a result."""
SCORE_COLS = ["rater1_fluency", "rater2_fluency", "rater1_causal", "rater2_causal", "notes"]


def _read(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        sys.exit(f"{path} is missing: run python -m evaluation.compare_llms first")
    return [json.loads(x) for x in path.read_text().splitlines()]


def build() -> pd.DataFrame:
    test = [json.loads(x) for x in (ROOT / "evaluation" / "qa_test_set.jsonl").read_text().splitlines()]
    answers = {(a["model"], a["id"]): a for a in _read("llm_answers.jsonl") if a["prompt"] == DEPLOYED and a["few_shot"]}
    explains = {(e["model"], e["id"]): e for e in _read("llm_explanations.jsonl") if e.get("prompt", EXPLAIN_VERSION) == EXPLAIN_VERSION}
    compared = [m for m in models.MODEL_IDS if any(k[0] == m for k in answers)]
    rows = []
    for item in (t for t in test if "turns" not in t):
        for m in compared:
            rec = explains.get((m, item["id"])) if item["intent"] == "podium_prediction" else answers.get((m, item["id"]))
            text = (rec or {}).get("explanation" if item["intent"] == "podium_prediction" else "answer")
            rows.append({"id": item["id"], "intent": item["intent"], "question": item["question"], "model": m,
                         "output": text or f"(no output: {(rec or {}).get('error') or 'not run'})",
                         "auto_causal": "Y" if text and metrics.banned(text, metrics.CAUSAL) else "",
                         **{c: "" for c in SCORE_COLS}})
    return pd.DataFrame(rows)


def write() -> None:
    df = build()
    if SHEET.exists():                                  # keep scores already typed in
        old = pd.read_csv(SHEET, dtype=str, keep_default_na=False).set_index(["id", "model"])
        for c in SCORE_COLS:
            df[c] = [old[c].get((i, m), "") if c in old else "" for i, m in zip(df.id, df.model)]
    df.to_csv(SHEET, index=False)
    print(RUBRIC + "\n")
    for qid, g in df.groupby("id", sort=False):
        print(f"[{qid}] ({g.intent.iloc[0]}) {g.question.iloc[0]}")
        for r in g.itertuples():
            print(f"   {r.model}: {r.output}")
        print()
    print(f"{len(df)} items ({df.id.nunique()} questions x {df.model.nunique()} models) written to {SHEET}")
    print("Fill in rater1_fluency, rater2_fluency (1-5) and rater1_causal, rater2_causal (Y/N), then --summarise.")


def summarise() -> None:
    df = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    for c in ("rater1_fluency", "rater2_fluency"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    scored = df.dropna(subset=["rater1_fluency", "rater2_fluency"])
    if scored.empty:
        sys.exit("no rows have both fluency scores yet")
    out = []
    for m, g in scored.groupby("model", sort=False):
        both = g[["rater1_causal", "rater2_causal"]].apply(lambda s: s.str.upper().eq("Y"))
        out.append({"model": m, "items": len(g), "fluency_rater1": round(g.rater1_fluency.mean(), 2),
                    "fluency_rater2": round(g.rater2_fluency.mean(), 2),
                    "fluency_mean": round((g.rater1_fluency + g.rater2_fluency).mean() / 2, 2),
                    "raters_agree_exactly": round((g.rater1_fluency == g.rater2_fluency).mean(), 2),
                    "raters_within_1": round(((g.rater1_fluency - g.rater2_fluency).abs() <= 1).mean(), 2),
                    "causal_flag_either_rater": round(both.any(axis=1).mean(), 2)})
    table = pd.DataFrame(out)
    table.to_csv(RESULTS / "qualitative_summary.csv", index=False)
    print(table.to_string(index=False))
    print(f"\n{len(scored)} of {len(df)} items scored by both raters; written to {RESULTS / 'qualitative_summary.csv'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args(argv)
    summarise() if args.summarise else write()


if __name__ == "__main__":
    main()
