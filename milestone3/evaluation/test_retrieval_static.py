"""Retrieval checks that need no database: router choices, template rules, parameter safety.
Run from milestone3/:  python -m pytest evaluation/test_retrieval_static.py -q
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from contracts import INTENTS, Entities  # noqa: E402
from retrieval import missing_for, params_for, router  # noqa: E402
from retrieval.templates import PARAMS, T  # noqa: E402
from retrieval_cases import CASES, EMPTY, M2_REGRESSION, MISSING  # noqa: E402

SCHEMA_LABELS = {"Driver", "Constructor", "Circuit", "Season", "Status", "Race", "Result", "Qualifying", "PitStop"}
SCHEMA_RELS = {"AT_CIRCUIT", "IN_SEASON", "FOR_RACE", "BY_DRIVER", "FOR_CONSTRUCTOR", "HAS_STATUS"}


@pytest.mark.parametrize("q, intent, ents, expected, _", CASES + M2_REGRESSION + EMPTY)
def test_router_picks_expected_template(q, intent, ents, expected, _):
    assert router.select(intent, ents, q) == expected


@pytest.mark.parametrize("q, intent, ents, missing", MISSING)
def test_missing_slots_are_reported(q, intent, ents, missing):
    assert missing_for(T[router.select(intent, ents, q)], ents) == missing


def test_every_template_intent_is_known():
    assert {t.intent for t in T.values()} <= set(INTENTS)


@pytest.mark.parametrize("tid", sorted(T))
def test_template_rules(tid):
    t = T[tid]
    for cypher in filter(None, [t.cypher, t.trace_cypher]):
        # parameters only from the agreed set
        assert set(re.findall(r"\$(\w+)", cypher)) <= set(PARAMS), tid
        # no leftover Python formatting such as {TIME} or {{
        assert not re.search(r"\{[A-Z_]+\}|\{\{|\}\}", cypher), tid
        # schema unchanged: only Milestone 2 labels and relationship types
        assert set(re.findall(r":([A-Z][A-Za-z]+)\b", cypher)) <= SCHEMA_LABELS, tid
        assert set(re.findall(r"\[:([A-Z_]+)\]", cypher)) <= SCHEMA_RELS, tid
    # small results: LIMIT or an aggregation
    assert re.search(r"\bLIMIT\b", t.cypher) or re.search(r"\b(count|sum|avg|min|max|collect)\(", t.cypher), tid
    assert t.scope and t.columns and t.required


def test_params_carry_ids_only_never_text():
    nasty = {"driverId": 1, "name": "x'}) MATCH (n) DETACH DELETE n //"}
    p = params_for(Entities(drivers=[nasty], year_from=2020, year_to=2020))
    assert set(p) == set(PARAMS) and p["driverId"] == 1
    assert all(not isinstance(v, str) or v.isdigit() for v in p.values() if v is not None)


def test_single_season_sets_both_bounds():
    p = params_for(Entities(year_from=2021))
    assert p["yearFrom"] == p["yearTo"] == 2021
