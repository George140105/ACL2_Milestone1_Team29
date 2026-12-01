"""Shared contracts for Milestone 3: the labels and data shapes every part passes to the others.

Owner: Member 4 (integration). Any change here needs a message to the whole team first, because all four
parts import this file. Spec references: section 1 (preprocessing), 2 (retrieval), 3 (LLM), 4 (prediction).

Flow of one chat turn (session/pipeline.py):
    text -> classify() -> IntentPrediction          (Member 1)
         -> extract()  -> Extraction                (Member 1)
         -> merge with the session cache            (Member 4)
         -> retrieval.run() -> RetrievalResult      (Member 2)   or   prediction.predict() -> PredictionResult
         -> llm.answer() / llm.explain() -> LLMAnswer   (Member 3)
         -> log the turn                            (Member 4)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

# --------------------------------------------------------------------------- intent labels (spec 1.a, 2.a)
DRIVER_PERFORMANCE = "driver_performance"
CONSTRUCTOR_PERFORMANCE = "constructor_performance"
HEAD_TO_HEAD = "head_to_head"
RACE_CIRCUIT_FACTS = "race_circuit_facts"
QUALIFYING_GRID = "qualifying_grid"
PIT_STOPS = "pit_stops"
SEASON_HISTORY = "season_history"
RETIREMENTS = "retirements"            # the extra intent we defined
PODIUM_PREDICTION = "podium_prediction"
OUT_OF_SCOPE = "out_of_scope"

RETRIEVAL_INTENTS = [
    DRIVER_PERFORMANCE, CONSTRUCTOR_PERFORMANCE, HEAD_TO_HEAD, RACE_CIRCUIT_FACTS,
    QUALIFYING_GRID, PIT_STOPS, SEASON_HISTORY, RETIREMENTS,
]
INTENTS = RETRIEVAL_INTENTS + [PODIUM_PREDICTION, OUT_OF_SCOPE]

# Classifier output meaning "not sure": the app asks the user to rephrase instead of guessing.
UNSURE = "unsure"

# Entity slot names, used in Extraction.named_slots and RetrievalResult.missing_slots.
SLOTS = ["drivers", "constructors", "circuit", "race", "year_from", "year_to", "before_year", "features"]

# --------------------------------------------------------------------------- fixed user-facing wording
OUT_OF_SCOPE_MESSAGE = "I don't have the knowledge to answer that from the Formula 1 knowledge graph."
NO_DATA_MESSAGE = "The knowledge graph has no data for that question."
REPHRASE_MESSAGE = "I'm not sure what you're asking. Could you rephrase the question?"
API_ERROR = "API connection error"     # the only error text the UI may show for a failed LLM call


# --------------------------------------------------------------------------- Member 1 -> Member 4
@dataclass
class IntentPrediction:
    label: str                      # one of INTENTS, or UNSURE
    score: float                    # best score (cosine similarity, or 1.0 for a rule hit)
    second: str | None = None       # runner-up label
    margin: float = 0.0             # best score minus runner-up score
    names_intent: bool = True       # False = no intent cue in the text, so a follow-up keeps the cached intent
    method: str = "rules"           # "rules" | "embedding" | "llm"


# --------------------------------------------------------------------------- Member 1 -> Members 2, 3, 4
@dataclass
class Entities:
    """Values passed into the Cypher templates. IDs are the graph's (same as data/raw/*.csv)."""
    drivers: list[dict] = field(default_factory=list)       # [{"driverId": 830, "name": "Max Verstappen"}], max 2
    constructors: list[dict] = field(default_factory=list)  # [{"constructorId": 9, "name": "Red Bull"}], max 2
    circuit: dict | None = None     # {"circuitId": 14, "name": "Autodromo Nazionale di Monza"}
    race: dict | None = None        # {"raceId": 1063, "name": "Italian Grand Prix", "year": 2021, "date": "2021-09-12"}
    year_from: int | None = None    # a single season has year_from == year_to
    year_to: int | None = None
    before_year: int | None = None  # "before 2020" -> races with year < 2020
    features: dict = field(default_factory=dict)  # prediction only, stated pre-race values: {"grid_clean": 3}

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Extraction:
    entities: Entities
    named_slots: set[str] = field(default_factory=set)      # slots THIS message named; the cache replaces only these
    ambiguous: dict[str, list[dict]] = field(default_factory=dict)  # {"drivers": [candidate, ...]} -> ask the user


# --------------------------------------------------------------------------- Member 2 -> Members 3, 4
@dataclass
class RetrievalResult:
    intent: str
    template_id: str                # e.g. "driver_performance.season_summary"
    cypher: str
    params: dict
    columns: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)          # small: every template ends in LIMIT or an aggregation
    subgraph: dict | None = None    # {"nodes": [{"id", "label", "name"}], "edges": [{"source", "target", "type"}]}
    missing_slots: list[str] = field(default_factory=list)  # non-empty = nothing was run, ask the user
    scope: str = ""                 # one line: what the figures cover and exclude

    @property
    def empty(self) -> bool:
        return not self.missing_slots and not self.rows


# --------------------------------------------------------------------------- Member 2 -> Members 3, 4
@dataclass
class PredictionResult:
    driver: dict
    race: dict | None
    features: dict                  # all 28 values actually scored (NaN where genuinely missing)
    defaulted: list[str]            # features filled with training medians, shown in gray
    probability: float
    threshold: float                # 0.36 for the deployed random forest
    predicted_podium: bool
    actual_finish: int | None = None                         # positionOrder, when the race is in the data
    shap_top: list[dict] = field(default_factory=list)       # [{"feature", "value", "contribution"}], by |contribution|
    shap_global: list[dict] = field(default_factory=list)    # Milestone 1 global importance: [{"feature", "share"}]
    graph_facts: list[dict] = field(default_factory=list)    # pre-race facts, only races strictly before race["date"]


# --------------------------------------------------------------------------- Member 3 -> Member 4
@dataclass
class LLMAnswer:
    text: str                       # the model's answer, or the fallback reading of the rows
    model: str
    prompt: str
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None        # API_ERROR or None
