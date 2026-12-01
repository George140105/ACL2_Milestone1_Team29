"""Neo4j access for the retrieval layer. Owner: Member 2.

run() executes a parameterised template and returns plain rows; run_paths() executes a template's
trace query (which returns paths) and turns it into the subgraph shape the app draws:
    {"nodes": [{"id", "label", "name"}], "edges": [{"source", "target", "type"}]}
"""
from __future__ import annotations

from neo4j import GraphDatabase
from neo4j.graph import Node, Path, Relationship
from neo4j.time import Date, DateTime

import config

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD))
    return _driver


def _plain(value):
    if isinstance(value, (Date, DateTime)):
        return value.iso_format()
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def run(cypher: str, params: dict) -> list[dict]:
    with get_driver().session() as s:
        return [{k: _plain(v) for k, v in rec.items()} for rec in s.run(cypher, params)]


def node_name(n: Node) -> str:
    """Short human-readable name for a node, by label."""
    label = next(iter(n.labels), "")
    p = dict(n)
    if label == "Driver":
        return f"{p.get('forename', '')} {p.get('surname', '')}".strip()
    if label == "Constructor":
        return p.get("constructor_name", "")
    if label == "Circuit":
        return p.get("circuit_name", "")
    if label == "Race":
        return f"{p.get('year', '')} {p.get('name', '')}".strip()
    if label == "Season":
        return str(p.get("year", ""))
    if label == "Status":
        return p.get("status", "")
    if label == "Result":
        return f"P{p.get('positionText', p.get('positionOrder', '?'))}"
    if label == "Qualifying":
        return f"Q{p.get('position', '?')}"
    if label == "PitStop":
        return f"stop {p.get('stop', '?')}, lap {p.get('lap', '?')}"
    return label


def run_paths(cypher: str, params: dict, max_nodes: int = 25) -> dict:
    nodes, edges = {}, {}

    def add_node(n: Node):
        if n.element_id not in nodes and len(nodes) < max_nodes:
            nodes[n.element_id] = {"id": n.element_id, "label": next(iter(n.labels), ""), "name": node_name(n)}

    def add_rel(r: Relationship):
        add_node(r.start_node)
        add_node(r.end_node)
        if r.start_node.element_id in nodes and r.end_node.element_id in nodes:
            edges[r.element_id] = {"source": r.start_node.element_id, "target": r.end_node.element_id, "type": r.type}

    with get_driver().session() as s:
        for rec in s.run(cypher, params):
            for v in rec.values():
                if isinstance(v, Path):
                    for n in v.nodes:
                        add_node(n)
                    for r in v.relationships:
                        add_rel(r)
                elif isinstance(v, Relationship):
                    add_rel(v)
                elif isinstance(v, Node):
                    add_node(v)
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}
