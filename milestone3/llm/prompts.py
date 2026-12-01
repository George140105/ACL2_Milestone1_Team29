"""Prompts for grounded answers and prediction explanations (spec 3.a, 4.c). Owner: Member 3.

Grounded answer = persona + context (question, intent, entities, results) + task rules, as the spec asks.
Few-shot adds three worked examples (a normal answer, a partial answer, a comparison) built from real graph
values for questions that are in no test set. The explanation prompt gets the local SHAP contributions, the
Milestone 1 global importance and the pre-race graph facts, never the actual race result.
"""
from __future__ import annotations

from contracts import Entities, PredictionResult, RetrievalResult
from llm.feature_names import name as fname
from llm.feature_names import value_text

PERSONA = ("You are PitWall, the data analyst on a Formula 1 team's pit wall. You answer fans' questions using only "
           "the figures your team's knowledge graph returned: precise, friendly and brief.")

# Answer rules by prompt version. v1 is the first version (the "before" in the evaluation); v2 adds the
# no-arithmetic rule after the first live run, where models computed a points margin and lap-time gaps,
# and asks for no greeting (Gemini opened answers with "Hey there!").
ANSWER_RULES_BY_VERSION = {
    "v1": """Rules:
1. Use only the results above. Do not use outside knowledge, even if you believe the results are incomplete or wrong.
2. Quote every number exactly as it appears in the results: no rounding, no unit changes.
3. Do not add any count, name, date or ranking that is not in the results, and do not compute new totals.
4. If the results do not fully answer the question, answer the part they cover and say plainly that the data has nothing on the rest.
5. Work the scope of the figures into one of your sentences as a short clause; never write a separate "Scope:" line.
6. Write 2 to 4 conversational sentences in one paragraph: no lists, no tables, no headings, and never mention "rows", "Cypher", "query" or "database" (say "the data").""",
    "v2": """Rules:
1. Use only the results above. Do not use outside knowledge, even if you believe the results are incomplete or wrong.
2. Quote every number exactly as it appears in the results: no rounding, no unit changes.
3. Do not add any count, name, date or ranking that is not in the results, and do no arithmetic of your own: no new totals, differences, gaps, margins, averages or percentages. Compare figures only by quoting them side by side.
4. If the results do not fully answer the question, answer the part they cover and say plainly that the data has nothing on the rest.
5. Work the scope of the figures into one of your sentences as a short clause; never write a separate "Scope:" line.
6. Start with the answer itself, with no greeting, and write 2 to 4 conversational sentences in one paragraph: no lists, no tables, no headings, and never mention "rows", "Cypher", "query" or "database" (say "the data").""",
}
PROMPT_VERSION = "v2"
ANSWER_RULES = ANSWER_RULES_BY_VERSION[PROMPT_VERSION]


def entities_text(e: Entities | None) -> str:
    if e is None:
        return "none"
    parts = []
    if e.drivers:
        parts.append("driver(s): " + ", ".join(d.get("name", "?") for d in e.drivers))
    if e.constructors:
        parts.append("team(s): " + ", ".join(c.get("name", "?") for c in e.constructors))
    if e.circuit:
        parts.append(f"circuit: {e.circuit.get('name', '?')}")
    if e.race:
        parts.append(f"race: {e.race.get('year', '')} {e.race.get('name', '')}".strip())
    if e.year_from is not None:
        parts.append(f"season: {e.year_from}" if e.year_from == e.year_to else f"seasons: {e.year_from} to {e.year_to}")
    if e.before_year is not None:
        parts.append(f"before: {e.before_year}")
    return "; ".join(parts) or "none"


def rows_table(columns: list[str], rows: list[dict]) -> str:
    cols = columns or (list(rows[0]) if rows else [])
    lines = [" | ".join(cols)] + [" | ".join(str(r.get(c, "")) for c in cols) for r in rows]
    return "\n".join(lines)


def _context(question: str, intent: str, template_id: str, ents: str, scope: str, table: str) -> str:
    return (f"Question: {question}\n"
            f"Detected intent: {intent} (question type {template_id})\n"
            f"Entities: {ents}\n"
            f"Scope of the figures: {scope}\n"
            f"Results from the knowledge graph:\n{table}")


# --------------------------------------------------------------------------- few-shot examples (real values)
FEW_SHOT = [
    (_context("How many races did Jenson Button win in 2009?", "driver_performance", "driver_performance.season_summary",
              "driver(s): Jenson Button; season: 2009",
              "Races in the seasons asked about. Grand Prix points only: sprint-race points are not in the graph.",
              "Driver | FromSeason | ToSeason | Starts | Points | Wins | Podiums\n"
              "Jenson Button | 2009 | 2009 | 17 | 95.0 | 6 | 9"),
     "Jenson Button won 6 races in 2009, from 17 starts. He also finished on the podium 9 times and scored 95.0 "
     "points, counting Grand Prix points only."),
    (_context("How many wins and pole positions did Jenson Button get in 2009?", "driver_performance",
              "driver_performance.season_summary", "driver(s): Jenson Button; season: 2009",
              "Races in the seasons asked about. Grand Prix points only: sprint-race points are not in the graph.",
              "Driver | FromSeason | ToSeason | Starts | Points | Wins | Podiums\n"
              "Jenson Button | 2009 | 2009 | 17 | 95.0 | 6 | 9"),
     "In 2009 Jenson Button won 6 of his 17 races. The data I have for this question covers race results only, "
     "so it has nothing on his pole positions."),
    (_context("Who scored more points in 2010, Webber or Vettel?", "head_to_head", "head_to_head.points_compare",
              "driver(s): Mark Webber, Sebastian Vettel; season: 2010",
              "Each driver's races in the period, whichever team they drove for. Grand Prix points only.",
              "Driver | FromSeason | ToSeason | Races | Points | Wins | Podiums\n"
              "Sebastian Vettel | 2010 | 2010 | 19 | 256.0 | 5 | 10\n"
              "Mark Webber | 2010 | 2010 | 19 | 242.0 | 4 | 10"),
     "Sebastian Vettel came out ahead in 2010 with 256.0 points to Mark Webber's 242.0, counting Grand Prix points "
     "over 19 races each. Vettel also had the edge in wins, 5 to 4, while both reached the podium 10 times."),
]


def answer_messages(question: str, retrieval: RetrievalResult, entities: Entities | None = None,
                    few_shot: bool = True, version: str = PROMPT_VERSION) -> list[dict]:
    system = PERSONA + "\n\n" + ANSWER_RULES_BY_VERSION[version]
    msgs = [{"role": "system", "content": system}]
    if few_shot:
        for ctx, ans in FEW_SHOT:
            msgs += [{"role": "user", "content": ctx}, {"role": "assistant", "content": ans}]
    ctx = _context(question, retrieval.intent, retrieval.template_id, entities_text(entities), retrieval.scope,
                   rows_table(retrieval.columns, retrieval.rows))
    msgs.append({"role": "user", "content": ctx})
    return msgs


# --------------------------------------------------------------------------- explanation
EXPLAIN_RULES = """Rules:
1. Say which inputs pushed the probability up and which pushed it down, and by roughly how much (percentage points).
2. Describe a contribution as something the model relied on or weighed, for example "the model weighed his pole start, which added about 13 percentage points". Never say an input caused, led to or was the reason for a result, and never use the words "because", "due to" or "thanks to".
3. If inputs the model relied on were defaults, say the estimate is less certain for that reason.
4. Use the pre-race facts only to give context, and only as stated.
5. Do not invent any input, value, fact or outcome that is not above.
6. Start with the estimate itself, with no greeting, and write 4 to 6 plain sentences in one paragraph for a Formula 1 fan: no jargon such as "SHAP", "feature" or "log-odds"."""


def explain_messages(p: PredictionResult) -> list[dict]:
    driver = p.driver.get("name") if p.driver else None
    race = f"{p.race['year']} {p.race['name']}" if p.race else None
    up = [s for s in p.shap_top if s["contribution"] > 0][:3]
    down = [s for s in p.shap_top if s["contribution"] < 0][:3]

    def line(s):
        return f"- {fname(s['feature'])} = {value_text(s['feature'], s['value'])}: {100 * s['contribution']:+.1f} percentage points"

    defaults = [fname(f) for f in p.defaulted]
    ctx = [f"Prediction for: {driver or 'a driver entered by hand'}" + (f" at the {race}" if race else ""),
           f"Podium probability: {100 * p.probability:.1f}% (predicted {'podium' if p.predicted_podium else 'no podium'}; "
           f"the model calls a podium at {100 * p.threshold:.0f}% or more)",
           "Inputs that pushed the probability up:", *(line(s) for s in up or []),
           "Inputs that pushed the probability down:", *(line(s) for s in down or []),
           f"Inputs left at default values: {', '.join(defaults) if defaults else 'none'}",
           "What the model relies on most across all races: "
           + "; ".join(fname(g["feature"]) for g in p.shap_global[:5]),
           "Pre-race facts from the knowledge graph (races before this one only):",
           *(f"- {f['fact']}" for f in p.graph_facts or [])]
    if not p.graph_facts:
        ctx.append("- none available")
    if not up:
        ctx.insert(3, "- none among the inputs with the largest effect")
    if not down:
        ctx.insert(ctx.index("Inputs that pushed the probability down:") + 1,
                   "- none among the inputs with the largest effect")
    return [{"role": "system", "content": PERSONA + " Here you explain a podium-prediction model's estimate to a fan.\n\n"
             + EXPLAIN_RULES},
            {"role": "user", "content": "\n".join(ctx)}]
