"""Chat view (spec 5). Owner: Member 4.

Conversation history with clarifying questions in the same thread, two models side by side, the retrieval
trace for in-domain answers, no trace for refusals, and the entity cache in the sidebar.
"""
from __future__ import annotations

import streamlit as st

from llm.feature_names import name as feature_label
from llm.feature_names import value_text
from session.backends import available_models
from session.pipeline import SLOT_WORDS, Settings, run_turn
from session.state import SessionState
from ui.trace import render_trace


def _slot_text(slot: str, value) -> str | None:
    if value in (None, [], {}):
        return None
    if slot in ("drivers", "constructors"):
        return ", ".join(v.get("name", "?") for v in value)
    if slot == "circuit":
        return value.get("name")
    if slot == "race":
        return f"{value.get('year')} {value.get('name')}"
    if slot == "features":
        return ", ".join(f"{feature_label(k)} = {value_text(k, v)}" for k, v in value.items())
    return str(value)


def render_cache(state: SessionState) -> None:
    st.sidebar.subheader("Entity cache")
    c = state.cache
    season = None
    if c.year_from is not None:
        season = str(c.year_from) if c.year_from == c.year_to else f"{c.year_from} to {c.year_to}"
    rows = [("Intent", state.last_intent, False),
            ("Driver(s)", _slot_text("drivers", c.drivers), "drivers" in state.changed_slots),
            ("Team(s)", _slot_text("constructors", c.constructors), "constructors" in state.changed_slots),
            ("Circuit", _slot_text("circuit", c.circuit), "circuit" in state.changed_slots),
            ("Race", _slot_text("race", c.race), "race" in state.changed_slots),
            ("Season(s)", season, bool({"year_from", "year_to"} & state.changed_slots)),
            ("Before", c.before_year, "before_year" in state.changed_slots),
            ("Pre-race values", _slot_text("features", c.features), "features" in state.changed_slots)]
    shown = False
    for name, value, changed in rows:
        if value in (None, ""):
            continue
        shown = True
        mark = " :orange[(changed)]" if changed else ""
        st.sidebar.markdown(f"**{name}:** {value}{mark}")
    if not shown:
        st.sidebar.caption("Empty. Ask a question to fill it.")
    if state.pending:
        st.sidebar.caption(f"Waiting for your answer about {SLOT_WORDS.get(state.pending.slot, state.pending.slot)}")


def render_sidebar(state: SessionState) -> Settings:
    models = available_models()
    st.sidebar.subheader("Models to compare")
    a = st.sidebar.selectbox("Model A", models, index=0, key="model_a")
    b = st.sidebar.selectbox("Model B", models, index=min(1, len(models) - 1), key="model_b")
    few = st.sidebar.toggle("Few-shot prompt", value=True, key="few_shot")
    from preprocessing import DEFAULT_METHOD, DEPLOYABLE
    method = st.sidebar.radio("Intent classifier", DEPLOYABLE, index=DEPLOYABLE.index(DEFAULT_METHOD),
                              horizontal=True, key="intent_method")
    render_cache(state)
    if st.sidebar.button("New conversation"):
        st.session_state.sess = SessionState()
        st.rerun()
    return Settings(models=[a, b], few_shot=few, intent_method=method)


def render_item(item: dict) -> None:
    with st.chat_message(item["role"]):
        if item["kind"] == "answer":
            cols = st.columns(len(item["answers"]))
            for col, ans in zip(cols, item["answers"]):
                with col:
                    st.caption(f"Model: `{ans.model}`")
                    if ans.error:
                        st.error(ans.error)
                    st.markdown(ans.text)
        else:
            st.markdown(item["content"])
        if item.get("trace") and item["kind"] in ("answer", "nodata"):
            render_trace(item["trace"])


def render(state: SessionState, settings: Settings) -> None:
    st.title("F1 Graph-RAG Assistant")
    st.caption("Answers come only from the Formula 1 knowledge graph (seasons 1950 to 2024).")
    for item in state.messages:
        render_item(item)
    # A sent message is answered in the next run, with the input disabled, so a second message cannot interrupt the
    # first one's answer (Streamlit restarts the script on every new input).
    queued = st.session_state.get("queued_text")
    text = st.chat_input("Ask about drivers, teams, races, qualifying, pit stops or retirements",
                         disabled=queued is not None)
    if text and queued is None:
        st.session_state.queued_text = text
        st.rerun()
    if queued is not None:
        with st.chat_message("user"):
            st.markdown(queued)
        try:
            with st.chat_message("assistant"), st.spinner("Looking it up..."):
                run_turn(state, queued, settings)
        finally:
            st.session_state.pop("queued_text", None)
        if state.prediction_request is not None and state.messages[-1]["kind"] == "handoff":
            st.session_state.goto_view = "Prediction"
        st.rerun()
