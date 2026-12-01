"""Stand-ins for the other members' modules, used while config.USE_STUBS is True. Owner: Member 4.

Same signatures and return types as the real functions (see contracts.py), canned data only. They exist so
the session layer and the UI can be built and demoed before preprocessing/, retrieval/, prediction/ and
llm/ are merged. Everything they return is labelled as stub data; none of it comes from the graph.

Scenarios they cover (handy for manual testing of the app):
    "How many wins did Hamilton have at Silverstone before 2020?"  normal answer
    "And in 2020?" / "What about Norris?" / "How many points did he score in 2019?"   follow-ups
    "How many wins did Schumacher get?"                ambiguous driver -> clarifying question
    "What was the fastest pit stop in 2005?"           empty result
    "Who won the 2019 German Grand Prix?"              graph result (subgraph drawing)
    "What is the capital of France?"                   out of scope
    "Predict Norris at the 2024 Miami Grand Prix from P3"   prediction hand-off
    model id ending in "-offline"                       LLM failure -> "API connection error"
"""
from __future__ import annotations

import re

from contracts import (API_ERROR, CONSTRUCTOR_PERFORMANCE, DRIVER_PERFORMANCE, HEAD_TO_HEAD, OUT_OF_SCOPE,
                       PIT_STOPS, PODIUM_PREDICTION, QUALIFYING_GRID, RACE_CIRCUIT_FACTS, RETIREMENTS,
                       SEASON_HISTORY, UNSURE, Entities, Extraction, IntentPrediction, LLMAnswer,
                       PredictionResult, RetrievalResult)

STUB_SCOPE = "STUB DATA for interface testing; not from the knowledge graph."

# --------------------------------------------------------------------------- classify
_CUES = [  # (intent, regex); first match wins
    (OUT_OF_SCOPE, r"\b(capital|weather|recipe|football|salary|tyres?|tires?|lap times?)\b"),
    (PODIUM_PREDICTION, r"\b(predict|prediction|chances?)\b"),
    (HEAD_TO_HEAD, r"\b(ahead more often|versus|vs\.?|teammate|compared?)\b"),
    (PIT_STOPS, r"\b(pit ?stops?|stops?)\b"),
    (QUALIFYING_GRID, r"\b(pole|qualif\w*|grid|q3)\b"),
    (RETIREMENTS, r"\b(retire\w*|dnfs?|did not finish|didn't finish)\b"),
    (RACE_CIRCUIT_FACTS, r"\b(who won|winner|podium of|located|where is)\b"),
    (SEASON_HISTORY, r"\b(champion\w*|standings|changed teams|how many drivers)\b"),
    (CONSTRUCTOR_PERFORMANCE, r"\b(reliab\w*|constructor|team)\b"),
    (DRIVER_PERFORMANCE, r"\b(wins?|points|podiums?|score[ds]?|finish\w*)\b"),
]


def classify(text: str, method: str = "rules") -> IntentPrediction:
    t = text.lower()
    for label, pattern in _CUES:
        if re.search(pattern, t):
            return IntentPrediction(label=label, score=1.0, second=None, margin=1.0, names_intent=True, method=f"stub-{method}")
    return IntentPrediction(label=UNSURE, score=0.0, second=None, margin=0.0, names_intent=False, method=f"stub-{method}")


# --------------------------------------------------------------------------- extract
_DRIVERS = {  # surname -> candidates (real graph IDs)
    "hamilton": [{"driverId": 1, "name": "Lewis Hamilton"}],
    "norris": [{"driverId": 846, "name": "Lando Norris"}],
    "leclerc": [{"driverId": 844, "name": "Charles Leclerc"}],
    "ricciardo": [{"driverId": 817, "name": "Daniel Ricciardo"}],
    "verstappen": [{"driverId": 830, "name": "Max Verstappen"}],
    "schumacher": [{"driverId": 30, "name": "Michael Schumacher", "label": "Michael Schumacher (1991-2012)"},
                   {"driverId": 23, "name": "Ralf Schumacher", "label": "Ralf Schumacher (1997-2007)"},
                   {"driverId": 854, "name": "Mick Schumacher", "label": "Mick Schumacher (2021-2022)"}],
}
_CONSTRUCTORS = {"mclaren": {"constructorId": 1, "name": "McLaren"},
                 "red ?bull": {"constructorId": 9, "name": "Red Bull"},
                 "mercedes": {"constructorId": 131, "name": "Mercedes"}}
_CIRCUITS = {"silverstone": {"circuitId": 9, "name": "Silverstone Circuit"},
             "monza": {"circuitId": 14, "name": "Autodromo Nazionale di Monza"}}
_RACES = {r"2024 miami grand prix|miami 2024": {"raceId": 1126, "name": "Miami Grand Prix", "year": 2024, "date": "2024-05-05"},
          r"2019 german grand prix|german grand prix 2019": {"raceId": 1020, "name": "German Grand Prix", "year": 2019,
                                                             "date": "2019-07-28"}}


def extract(text: str) -> Extraction:
    t = text.lower()
    ents, named, ambiguous = Entities(), set(), {}

    for surname, cands in _DRIVERS.items():
        if re.search(rf"\b{surname}\b", t):
            exact = [c for c in cands if c["name"].lower() in t]
            if len(cands) == 1 or len(exact) == 1:
                ents.drivers.append((exact or cands)[0])
            else:
                ambiguous["drivers"] = cands
            named.add("drivers")
    for pattern, con in _CONSTRUCTORS.items():
        if re.search(rf"\b{pattern}\b", t):
            ents.constructors.append(con)
            named.add("constructors")
    for pattern, circ in _CIRCUITS.items():
        if re.search(rf"\b{pattern}\b", t):
            ents.circuit = circ
            named.add("circuit")

    race_hit = False
    for pattern, race in _RACES.items():
        if re.search(pattern, t):
            ents.race, race_hit = race, True
            named.add("race")
    if not race_hit:
        if m := re.search(r"\b(?:between|from)\s+(19\d\d|20\d\d)\s+(?:and|to)\s+(19\d\d|20\d\d)\b|\b(19\d\d|20\d\d)\s*-\s*(19\d\d|20\d\d)\b", t):
            a, b = [int(x) for x in m.groups() if x]
            ents.year_from, ents.year_to = a, b
            named |= {"year_from", "year_to"}
        elif m := re.search(r"\bbefore\s+(19\d\d|20\d\d)\b", t):
            ents.before_year = int(m.group(1))
            named.add("before_year")
        elif m := re.search(r"\b(19\d\d|20\d\d)\b", t):
            ents.year_from = ents.year_to = int(m.group(1))
            named |= {"year_from", "year_to"}

    if m := re.search(r"\b(?:from|starting|start(?:s|ed)? from)\s+p(\d{1,2})\b|\bfrom pole\b", t):
        ents.features["grid_clean"] = int(m.group(1)) if m.group(1) else 1
        named.add("features")
    return Extraction(entities=ents, named_slots=named, ambiguous=ambiguous)


# --------------------------------------------------------------------------- retrieval
_REQUIRED = {DRIVER_PERFORMANCE: ["drivers"], HEAD_TO_HEAD: ["drivers"], CONSTRUCTOR_PERFORMANCE: ["constructors"],
             SEASON_HISTORY: ["year_from"]}


def run_retrieval(intent: str, entities: Entities, question: str = "") -> RetrievalResult:
    params = {k: v for k, v in entities.to_dict().items() if v not in (None, [], {})}
    missing = [s for s in _REQUIRED.get(intent, []) if not getattr(entities, s)]
    base = dict(intent=intent, template_id=f"{intent}.stub", params=params, scope=STUB_SCOPE,
                cypher="// stub: no Cypher was run\nRETURN $params AS params LIMIT 1")
    if missing:
        return RetrievalResult(**base, missing_slots=missing)

    if intent == PIT_STOPS and (entities.year_to or 2024) < 2011:          # pit-stop data starts in 2011
        return RetrievalResult(**base, columns=["Driver", "Duration"], rows=[])

    if intent == RACE_CIRCUIT_FACTS and entities.race:
        rows = [{"Position": 1, "Driver": "Max Verstappen", "Constructor": "Red Bull"},
                {"Position": 2, "Driver": "Sebastian Vettel", "Constructor": "Ferrari"},
                {"Position": 3, "Driver": "Daniil Kvyat", "Constructor": "Toro Rosso"}]
        nodes = [{"id": "race", "label": "Race", "name": f"{entities.race['year']} {entities.race['name']}"}]
        edges = []
        for i, r in enumerate(rows, 1):
            nodes += [{"id": f"res{i}", "label": "Result", "name": f"P{r['Position']}"},
                      {"id": f"drv{i}", "label": "Driver", "name": r["Driver"]}]
            edges += [{"source": f"res{i}", "target": "race", "type": "FOR_RACE"},
                      {"source": f"res{i}", "target": f"drv{i}", "type": "BY_DRIVER"}]
        return RetrievalResult(**base, columns=list(rows[0]), rows=rows, subgraph={"nodes": nodes, "edges": edges})

    if intent == SEASON_HISTORY:
        rows = [{"Driver": "Max Verstappen", "Points": 388.5, "Wins": 10},
                {"Driver": "Lewis Hamilton", "Points": 385.5, "Wins": 8},
                {"Driver": "Valtteri Bottas", "Points": 219.0, "Wins": 1}]
        return RetrievalResult(**base, columns=list(rows[0]), rows=rows)

    who = entities.drivers[0]["name"] if entities.drivers else (entities.constructors[0]["name"] if entities.constructors else "n/a")
    when = (f"before {entities.before_year}" if entities.before_year else
            f"{entities.year_from}" if entities.year_from == entities.year_to and entities.year_from else
            f"{entities.year_from}-{entities.year_to}" if entities.year_from else "all seasons")
    rows = [{"Name": who, "Period": when, "Starts": 12, "Wins": 3, "Podiums": 7, "Points": 201.0}]
    return RetrievalResult(**base, columns=list(rows[0]), rows=rows)


# --------------------------------------------------------------------------- prediction
def predict(entities: Entities, overrides: dict | None = None) -> PredictionResult:
    feats = {k: v["value"] for k, v in prefill(entities).items()}
    feats.update(entities.features or {})
    feats.update(overrides or {})
    stated = set(entities.features or {}) | set(overrides or {})
    p = max(0.02, min(0.97, 0.9 - 0.05 * feats["grid_clean"] + 0.5 * feats["drv_podium_rate_20"]))
    return PredictionResult(
        driver=(entities.drivers or [{"driverId": 846, "name": "Lando Norris"}])[0], race=entities.race,
        features=feats, defaulted=[f for f in feats if f not in stated],
        probability=p, threshold=0.36, predicted_podium=p >= 0.36, actual_finish=3 if entities.race else None,
        shap_top=[{"feature": "grid_clean", "value": feats["grid_clean"], "contribution": round(0.3 - 0.03 * feats["grid_clean"], 3)},
                  {"feature": "drv_podium_rate_20", "value": feats["drv_podium_rate_20"], "contribution": round(0.4 * feats["drv_podium_rate_20"] - 0.04, 3)},
                  {"feature": "qual_pos", "value": feats["qual_pos"], "contribution": -0.03},
                  {"feature": "con_podium_rate_20", "value": feats["con_podium_rate_20"], "contribution": -0.02}],
        shap_global=[{"feature": "grid_clean", "share": 0.170}, {"feature": "qual_pos", "share": 0.124}],
        graph_facts=[{"fact": "stub: 3 starts at this circuit before the race, best finish P2"}])


# --------------------------------------------------------------------------- llm
def _reading(r: RetrievalResult) -> str:
    if not r.rows:
        return "No rows."
    lines = ["; ".join(f"{k}: {v}" for k, v in row.items()) for row in r.rows]
    return "From the knowledge graph: " + " | ".join(lines) + f" ({r.scope})"


def answer(question: str, retrieval: RetrievalResult, model_id: str, few_shot: bool = True,
           entities: Entities | None = None, previous: str | None = None) -> LLMAnswer:
    prompt = f"[stub prompt, few_shot={few_shot}] {question}" + (f" (follows on from: {previous})" if previous else "")
    if model_id.endswith("-offline"):
        return LLMAnswer(text=_reading(retrieval), model=model_id, prompt=prompt, error=API_ERROR)
    style = "few-shot" if few_shot else "zero-shot"
    return LLMAnswer(text=f"[{model_id}, {style}] {_reading(retrieval)}", model=model_id, prompt=prompt,
                     latency_s=0.01, input_tokens=len(prompt.split()), output_tokens=20)


def explain(prediction: PredictionResult, model_id: str) -> LLMAnswer:
    up = [s["feature"] for s in prediction.shap_top if s["contribution"] > 0]
    down = [s["feature"] for s in prediction.shap_top if s["contribution"] < 0]
    text = (f"[{model_id}] Stub explanation: the model relied most on {', '.join(up)} to raise the estimate "
            f"and on {', '.join(down) or 'nothing'} to lower it.")
    if model_id.endswith("-offline"):
        return LLMAnswer(text=text, model=model_id, prompt="[stub]", error=API_ERROR)
    return LLMAnswer(text=text, model=model_id, prompt="[stub]", latency_s=0.01)


STUB_MODELS = ["stub-large", "stub-small", "stub-large-offline"]


# --------------------------------------------------------------------------- prediction form (placeholder)
# Same shape as prediction.FEATURE_SPEC (Member 2). Only 6 of the 28 features, with placeholder ranges;
# the real spec takes its ranges from the training rows in models/inference_support.joblib.
STUB_FEATURE_SPEC = [
    {"name": "grid_clean", "label": "Starting grid position", "group": "Grid", "kind": "int", "unit": "position",
     "min": 1, "max": 26, "default": 12, "help": "Where the driver starts the race; 1 = pole.", "derived": False},
    {"name": "qual_pos", "label": "Qualifying position", "group": "Qualifying", "kind": "int", "unit": "position",
     "min": 1, "max": 26, "default": 11, "help": "Final qualifying classification.", "derived": False},
    {"name": "reached_q3", "label": "Reached Q3", "group": "Qualifying", "kind": "bool", "unit": "",
     "min": 0, "max": 1, "default": 0, "help": "Did the driver make the top-10 shoot-out?", "derived": False},
    {"name": "drv_podium_rate_20", "label": "Driver podium rate, last 20 races", "group": "Driver form",
     "kind": "float", "unit": "share 0 to 1", "min": 0.0, "max": 1.0, "default": 0.05,
     "help": "Share of the driver's previous 20 races that ended on the podium.", "derived": False},
    {"name": "con_podium_rate_20", "label": "Team podium rate, last 20 races", "group": "Constructor form",
     "kind": "float", "unit": "share 0 to 1", "min": 0.0, "max": 1.0, "default": 0.05,
     "help": "Share of the team's previous 20 entries that ended on the podium.", "derived": False},
    {"name": "drv_standing_pos_before", "label": "Championship position before the race", "group": "Standings",
     "kind": "int", "unit": "position", "min": 1, "max": 60, "default": 12,
     "help": "Driver's championship position after the previous round.", "derived": False},
    {"name": "grid_minus_qual", "label": "Grid minus qualifying position", "group": "Grid", "kind": "int",
     "unit": "places", "min": -20, "max": 20, "default": 0, "help": "Computed from the two positions.", "derived": True},
]


def prefill(entities: Entities) -> dict:
    """Initial form values with their source: "chat" (stated in the message), "data" or "default"."""
    out = {f["name"]: {"value": f["default"], "source": "default"} for f in STUB_FEATURE_SPEC if not f["derived"]}
    if entities.race and entities.drivers:                # pretend the race row is in the data
        out["drv_podium_rate_20"] = {"value": 0.35, "source": "data"}
        out["drv_standing_pos_before"] = {"value": 4, "source": "data"}
    for name, value in (entities.features or {}).items():
        if name in out:
            out[name] = {"value": value, "source": "chat"}
    return out
