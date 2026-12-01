"""What the app shows when no model answers (spec 3.d). Owner: Member 3.

A plain reading of the graph results or of the prediction, so the user still gets the figures, marked by the
caller with "API connection error".
"""
from __future__ import annotations

from contracts import PredictionResult, RetrievalResult
from llm.feature_names import name as fname
from llm.prompts import cell

MAX_ROWS = 10


def answer_text(r: RetrievalResult) -> str:
    if not r.rows:
        return "The knowledge graph returned nothing for this question."
    cols = r.columns or list(r.rows[0])
    lines = ["; ".join(f"{c}: {cell(row.get(c))}" for c in cols) for row in r.rows[:MAX_ROWS]]
    more = f" (and {len(r.rows) - MAX_ROWS} more)" if len(r.rows) > MAX_ROWS else ""
    scope = f" Scope: {r.scope}" if r.scope else ""
    return "From the knowledge graph: " + " | ".join(lines) + more + "." + scope


def explain_text(p: PredictionResult) -> str:
    up = [fname(s["feature"]) for s in p.shap_top if s["contribution"] > 0][:3]
    down = [fname(s["feature"]) for s in p.shap_top if s["contribution"] < 0][:3]
    text = (f"Estimated podium chance: {100 * p.probability:.1f}% "
            f"({'podium' if p.predicted_podium else 'no podium'} at the model's {100 * p.threshold:.0f}% threshold).")
    if up:
        text += f" It weighed {', '.join(up)} toward a podium."
    if down:
        text += f" It weighed {', '.join(down)} against one."
    if p.defaulted:
        text += f" {len(p.defaulted)} input(s) were left at default values, so the estimate is less certain."
    return text
