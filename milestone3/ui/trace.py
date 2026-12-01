"""Retrieval trace for an in-domain answer (spec 5, chat view item 3). Owner: Member 4.

Shows the detected intent and entities, the Cypher and its parameters, and the raw results. A graph result
(nodes and edges) also gets a drawing, a node table, an edge table and relationship statements such as
(Result)-[:BY_DRIVER]->(Driver); a single value (a count, an average) is shown as that value.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

LABEL_COLOURS = {"Driver": "#dbeafe", "Constructor": "#dcfce7", "Race": "#fef3c7", "Circuit": "#fce7f3",
                 "Season": "#ede9fe", "Result": "#f3f4f6", "Qualifying": "#f3f4f6", "PitStop": "#f3f4f6",
                 "Status": "#fee2e2"}


def _q(text) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def subgraph_dot(subgraph: dict) -> str:
    """Graphviz DOT for st.graphviz_chart."""
    lines = ['digraph G {', 'rankdir=LR;', 'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];',
             'edge [fontname="Helvetica", fontsize=9, color="#6b7280"];']
    for n in subgraph.get("nodes", []):
        colour = LABEL_COLOURS.get(n.get("label"), "#ffffff")
        lines.append(f'"{_q(n["id"])}" [label="{_q(n.get("label", ""))}\\n{_q(n.get("name", ""))}", fillcolor="{colour}"];')
    for e in subgraph.get("edges", []):
        lines.append(f'"{_q(e["source"])}" -> "{_q(e["target"])}" [label="{_q(e["type"])}"];')
    lines.append("}")
    return "\n".join(lines)


def statements(subgraph: dict) -> list[str]:
    nodes = {n["id"]: n for n in subgraph.get("nodes", [])}
    out = []
    for e in subgraph.get("edges", []):
        a, b = nodes.get(e["source"], {}), nodes.get(e["target"], {})
        out.append(f"({a.get('label', '?')} {{name: '{a.get('name', '')}'}})-[:{e['type']}]->"
                   f"({b.get('label', '?')} {{name: '{b.get('name', '')}'}})")
    return out


def _entities_view(entities: dict) -> dict:
    return {k: v for k, v in entities.items() if v not in (None, [], {})}


def render_trace(trace: dict) -> None:
    with st.expander("Retrieval trace", expanded=False):
        follow = " (follow-up: intent and unnamed slots taken from the cache)" if trace.get("followup") else ""
        st.markdown(f"**Intent:** `{trace.get('intent')}` via {trace.get('intent_method')}, "
                    f"score {trace.get('intent_score')}{follow}")
        st.markdown("**Entities**")
        st.json(_entities_view(trace.get("entities", {})), expanded=True)

        st.markdown(f"**Template:** `{trace.get('template_id')}`")
        st.code(trace.get("cypher", ""), language="cypher")
        st.markdown("**Parameters**")
        st.json(trace.get("params", {}), expanded=True)

        rows, sub = trace.get("rows") or [], trace.get("subgraph")
        if sub:
            st.markdown("**Subgraph**")
            st.graphviz_chart(subgraph_dot(sub), width="content")
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Nodes")
                nodes = pd.DataFrame(sub.get("nodes", []))        # the internal element id is left out
                nodes = nodes[[c for c in ["label", "name"] if c in nodes] + [c for c in nodes if c not in ("id", "label", "name")]]
                st.dataframe(nodes, hide_index=True, width="stretch")
            with c2:
                names = {n["id"]: n.get("name", n["id"]) for n in sub.get("nodes", [])}
                st.caption("Edges")
                st.dataframe(pd.DataFrame([{"source": names.get(e["source"]), "relationship": e["type"],
                                            "target": names.get(e["target"])} for e in sub.get("edges", [])]),
                             hide_index=True, width="stretch")
            st.caption("Relationship statements")
            st.code("\n".join(statements(sub)), language="text")
        elif len(rows) == 1 and len(rows[0]) == 1:          # a single value: show just the value
            (col, val), = rows[0].items()
            st.metric(col, val)

        st.markdown("**Raw results**")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.write("No rows.")
        if trace.get("scope"):
            st.caption(f"Scope: {trace['scope']}")
