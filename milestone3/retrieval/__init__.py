"""Graph retrieval layer (spec 2). Owner: Member 2.

    run(intent, entities, question="") -> RetrievalResult

Picks the template (router.py), checks its required slots, runs it with the entities as parameters and,
for graph results, runs its trace query for the subgraph drawing. Nothing is run when a required slot is
missing: the result lists missing_slots and the app asks the user. The language model never sees or writes
Cypher; user text never reaches a query except as a parameter value.
"""
from __future__ import annotations

from contracts import Entities, RetrievalResult

from retrieval import graph, router
from retrieval.templates import PARAMS, T, Template

# required slot group -> (check, the slot name the app asks about)
_SLOT_CHECKS = {
    "driver": (lambda e: len(e.drivers) >= 1, "drivers"),
    "driver2": (lambda e: len(e.drivers) >= 2, "drivers"),
    "constructor": (lambda e: len(e.constructors) >= 1, "constructors"),
    "circuit": (lambda e: e.circuit is not None, "circuit"),
    "race": (lambda e: e.race is not None, "race"),
    "year": (lambda e: e.year_from is not None, "year_from"),
}


def params_for(e: Entities, extra: dict | None = None) -> dict:
    """Every template gets the full parameter set; unused values are None."""
    p = dict.fromkeys(PARAMS)
    if e.drivers:
        p["driverId"] = e.drivers[0]["driverId"]
    if len(e.drivers) > 1:
        p["driverId2"] = e.drivers[1]["driverId"]
    if e.constructors:
        p["constructorId"] = e.constructors[0]["constructorId"]
    if e.circuit:
        p["circuitId"] = e.circuit["circuitId"]
    if e.race:
        p["raceId"] = e.race["raceId"]
    p["yearFrom"] = e.year_from
    p["yearTo"] = e.year_to if e.year_to is not None else e.year_from
    p["beforeYear"] = e.before_year
    p.update(extra or {})
    return p


def missing_for(t: Template, e: Entities) -> list[str]:
    out = []
    for group in t.required:
        ok, slot = _SLOT_CHECKS[group]
        if not ok(e) and slot not in out:
            out.append(slot)
    return out


def run_template(template_id: str, entities: Entities, extra: dict | None = None) -> RetrievalResult:
    t = T[template_id]
    params = params_for(entities, extra)
    if t.season_pair and params["yearFrom"] is not None and params["yearFrom"] == params["yearTo"]:
        params["yearFrom"] = params["yearTo"] - 1          # "changed teams in 2021" = 2020 -> 2021
    base = dict(intent=t.intent, template_id=t.id, cypher=t.cypher.strip(), params=params, scope=t.scope)
    missing = missing_for(t, entities)
    if missing:
        return RetrievalResult(**base, missing_slots=missing)
    rows = graph.run(t.cypher, params)
    subgraph = graph.run_paths(t.trace_cypher, params) if (t.trace_cypher and rows) else None
    return RetrievalResult(**base, columns=list(t.columns), rows=rows, subgraph=subgraph)


def run(intent: str, entities: Entities, question: str = "") -> RetrievalResult:
    return run_template(router.select(intent, entities, question), entities)
