"""Prompts for grounded answers and prediction explanations (spec 3.a, 4.c). Owner: Member 3.

Grounded answer = persona + context (question, intent, entities, results) + task rules, as the spec asks.
Few-shot adds three worked examples (a normal answer, a partial answer, a comparison) built from real graph
values for questions that are in no test set. The explanation prompt gets the local SHAP contributions, the
Milestone 1 global importance and the pre-race graph facts, never the actual race result.
"""
from __future__ import annotations

import re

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
# v3, after the integration test in the app: Gemini copied the scope note word for word ("Covering races in the
# seasons asked about..."), and a bare follow-up ("And in 2015?") made gpt-oss-120b answer about the drivers of a
# worked example. v3 asks for the scope in the model's own words, says the worked examples are only examples, and the
# context of a follow-up names the question it continues.
ANSWER_RULES_BY_VERSION["v3"] = (ANSWER_RULES_BY_VERSION["v2"]
    .replace('5. Work the scope of the figures into one of your sentences as a short clause; never write a separate "Scope:" line.',
             '5. Work the scope of the figures into one of your sentences as a short clause in your own words, keeping only the '
             'part that matters for this answer (for example "counting Grand Prix points only"); never copy the scope text '
             'word for word and never write a separate "Scope:" line.')
    + "\n7. If the context shows an earlier question, the question is a follow-up of it: it asks the same kind of thing "
      "for the entities and results given now. Answer only the current question and never mention the earlier one or "
      "what the results do not cover about it. Earlier worked examples are only examples: never mention their "
      "drivers, teams or figures.")
PROMPT_VERSION = "v3"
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


def cell(value) -> str:
    """A result value as text: a whole-number float reads as an integer (385.0 -> 385), as a fan would write it."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def rows_table(columns: list[str], rows: list[dict], whole: bool = False) -> str:
    """The results as a pipe table. whole=True (prompt v3) writes whole-number floats as integers; v1 and v2 keep the
    graph's own text, so their evaluation prompts stay unchanged."""
    cols = columns or (list(rows[0]) if rows else [])
    show = cell if whole else str
    lines = [" | ".join(cols)] + [" | ".join(show(r.get(c, "")) for c in cols) for r in rows]
    return "\n".join(lines)


def _context(question: str, intent: str, template_id: str, ents: str, scope: str, table: str,
             previous: str | None = None) -> str:
    follow = f"Earlier question (context only, already answered): {previous}\n" if previous else ""
    return (f"{follow}Question: {question}\n"
            f"Detected intent: {intent} (question type {template_id})\n"
            f"Entities: {ents}\n"
            f"Scope of the figures: {scope}\n"
            f"Results from the knowledge graph:\n{table}")


_WHOLE = re.compile(r"\b(\d+)\.0\b")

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
                    few_shot: bool = True, version: str = PROMPT_VERSION, previous: str | None = None) -> list[dict]:
    system = PERSONA + "\n\n" + ANSWER_RULES_BY_VERSION[version]
    msgs = [{"role": "system", "content": system}]
    whole = version not in ("v1", "v2")
    if few_shot:
        for ctx, ans in FEW_SHOT:
            if whole:                                  # v3 writes whole numbers as integers, examples included
                ctx, ans = _WHOLE.sub(r"\1", ctx), _WHOLE.sub(r"\1", ans)
            msgs += [{"role": "user", "content": ctx}, {"role": "assistant", "content": ans}]
    ctx = _context(question, retrieval.intent, retrieval.template_id, entities_text(entities), retrieval.scope,
                   rows_table(retrieval.columns, retrieval.rows, whole=whole), previous)
    msgs.append({"role": "user", "content": ctx})
    return msgs


# --------------------------------------------------------------------------- explanation
# Explanation rules by version. v1 is the first version (the "before"); v2, after the first full comparison found
# models adding contributions together and inventing reasons, forbids both and adds one worked example.
EXPLAIN_RULES_BY_VERSION = {
    "v1": """Rules:
1. Say which inputs pushed the probability up and which pushed it down, and by roughly how much (percentage points).
2. Describe a contribution as something the model relied on or weighed, for example "the model weighed his pole start, which added about 13 percentage points". Never say an input caused, led to or was the reason for a result, and never use the words "because", "due to" or "thanks to".
3. If inputs the model relied on were defaults, say the estimate is less certain for that reason.
4. Use the pre-race facts only to give context, and only as stated.
5. Do not invent any input, value, fact or outcome that is not above.
6. Start with the estimate itself, with no greeting, and write 4 to 6 plain sentences in one paragraph for a Formula 1 fan: no jargon such as "SHAP", "feature" or "log-odds".""",
    "v2": """Rules:
1. Say which inputs pushed the probability up and which pushed it down, and by roughly how much (percentage points). Give each input's figure on its own: never add contributions together or give a combined total.
2. Describe a contribution as something the model relied on or weighed, for example "the model weighed his pole start, which added about 13 percentage points". Never say an input caused, led to or was the reason for a result, and never use the words "because", "due to" or "thanks to".
3. If inputs the model relied on were defaults, say the estimate is less certain for that reason.
4. Use the pre-race facts only to give context, and only as stated.
5. Do not invent any input, value, fact, outcome or reason that is not above, and do not guess why the model weighs an input the way it does.
6. Start with the estimate itself, with no greeting, and write 4 to 6 plain sentences in one paragraph for a Formula 1 fan: no jargon such as "SHAP", "feature" or "log-odds".""",
}
EXPLAIN_VERSION = "v2"
EXPLAIN_RULES = EXPLAIN_RULES_BY_VERSION[EXPLAIN_VERSION]

# Worked example for v2: a real prediction (Leclerc, 2024 Hungarian Grand Prix) that is in no evaluation set,
# with its pre-race facts as the app phrases them.
EXPLAIN_EXAMPLE = ("""Prediction for: Charles Leclerc at the 2024 Hungarian Grand Prix
Podium probability: 25.4% (predicted no podium; the model calls a podium at 36% or more)
Inputs that pushed the probability up:
- Driver podium rate, last 20 races = 0.4 share 0 to 1: +3.9 percentage points
- Driver championship position before the race = 3: +3.0 percentage points
- Team points as a share of the leading team's = 0.81 share 0 to 1: +2.6 percentage points
Inputs that pushed the probability down:
- Starting grid position = 6: -2.6 percentage points
- Qualifying position = 6: -1.8 percentage points
Inputs left at default values: none
What the model relies on most across all races: Starting grid position; Qualifying position; Gap to the fastest Q3 lap; \
Driver podium rate, last 20 races; Driver championship position before the race
Pre-race facts from the knowledge graph (races before this one only):
- Before this race, Charles Leclerc had 6 starts at Hungaroring (2018 to 2023): 0 wins, 0 podiums, average finish 11.0.
- Earlier in 2024, Charles Leclerc had 12 starts, 136 points, 1 win and 5 podiums.
- Ferrari classified 58 of 68 entries (2023 to 2024, before this race), a finish rate of 0.853.""",
                   "The model gives Charles Leclerc a 25.4% chance of a podium at the 2024 Hungarian Grand Prix, below "
                   "the 36% it needs to call one. It weighed his recent form in his favour: a podium rate of 0.4 over "
                   "the last 20 races added about 3.9 percentage points, third place in the championship added about "
                   "3.0, and Ferrari's 0.81 share of the leading team's points added about 2.6. Against that, it weighed "
                   "his sixth place on the grid, which took off about 2.6 percentage points, and sixth place in "
                   "qualifying, which took off about 1.8. All of these inputs are real values, not defaults. For "
                   "context, he had not reached the podium in 6 previous starts at Hungaroring, with an average finish "
                   "of 11.0.")


def explain_messages(p: PredictionResult, version: str = EXPLAIN_VERSION) -> list[dict]:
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
    msgs = [{"role": "system", "content": PERSONA + " Here you explain a podium-prediction model's estimate to a fan.\n\n"
             + EXPLAIN_RULES_BY_VERSION[version]}]
    if version != "v1":
        msgs += [{"role": "user", "content": EXPLAIN_EXAMPLE[0]}, {"role": "assistant", "content": EXPLAIN_EXAMPLE[1]}]
    return msgs + [{"role": "user", "content": "\n".join(ctx)}]
