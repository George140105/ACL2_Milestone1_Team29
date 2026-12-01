"""Prediction view (spec 4 and 5). Owner: Member 4.

Two ways in: from the chat (a podium_prediction turn pre-fills the form with what the message stated) or by
entering the pre-race features by hand. Every input shows its label, unit, help text and valid range; values
not given by the user are tagged in gray with where they came from (the data for that race, or the training
median). Pressing Predict validates first: a missing or out-of-range value is refused with a message and no
probability is shown. A valid row shows the podium probability, the predicted class at the Milestone 1
threshold, the actual finish when the race is in the data, and the local SHAP plot beside the language-model
explanation. Feature contributions are described as what the model relied on, never as causes.
"""
from __future__ import annotations

import streamlit as st

from contracts import Entities
from session import backends
from session.state import SessionState
from session.validation import extrapolation_warnings, validate

SOURCE_TEXT = {"data": "from the data for this race", "default": "default (training median)", "chat": "from your message"}


def _key(name: str) -> str:
    return f"pf_{name}"


def _init_form(req: Entities, spec: list[dict]) -> None:
    """Load the form values once per prediction request (a new chat hand-off reloads them)."""
    sig = repr(req.to_dict())
    if st.session_state.get("pf_sig") == sig:
        return
    filled = backends.prefill(req)
    st.session_state.pf_sources = {n: v["source"] for n, v in filled.items()}
    st.session_state.pf_initial = {n: v["value"] for n, v in filled.items()}
    for f in spec:
        if not f.get("derived") and f["name"] in filled:
            st.session_state[_key(f["name"])] = filled[f["name"]]["value"]
    st.session_state.pf_sig = sig


def render_sidebar(state: SessionState) -> str:
    st.sidebar.subheader("Explanation model")
    model = st.sidebar.selectbox("Language model", backends.available_models(), key="explain_model")
    if st.sidebar.button("Clear and enter features by hand"):
        state.prediction_request, state.prediction_result, state.prediction_explanation = None, None, None
        st.session_state.pop("pf_sig", None)
        st.rerun()
    return model


def _input(f: dict) -> None:
    unit = f" ({f['unit']})" if f.get("unit") else ""
    rng = f"Valid range: {f['min']:g} to {f['max']:g}{unit}."
    helptext = f"{f.get('help', '')} {rng}".strip()
    key = _key(f["name"])
    if f.get("optional"):
        helptext += " May be left empty."
    if f["kind"] == "bool":
        options = [None, 0, 1] if f.get("optional") else [0, 1]
        st.radio(f["label"], options, format_func=lambda v: {None: "Unknown", 0: "No", 1: "Yes"}[v],
                 horizontal=True, key=key, help=helptext)
    elif f["kind"] == "int":
        st.number_input(f"{f['label']}{unit}", step=1, format="%d", key=key, help=helptext)
    else:
        st.number_input(f"{f['label']}{unit}", step=0.01, format="%.3f", key=key, help=helptext)
    source = st.session_state.pf_sources.get(f["name"], "default")
    unchanged = st.session_state.get(key) == st.session_state.pf_initial.get(f["name"])
    if unchanged and source in ("data", "default"):
        st.caption(f":gray[{SOURCE_TEXT[source]}]")
    elif unchanged and source == "chat":
        st.caption(SOURCE_TEXT["chat"])
    else:
        st.caption("entered by you")


def _shap_chart(result, labels: dict):
    """Horizontal bars of the local SHAP contributions, in percentage points, largest at the top.

    Built as a plain matplotlib Figure (no pyplot): Streamlit runs the script outside the main thread, where
    pyplot's GUI backends (for example the macOS one) refuse to create figures.
    """
    from matplotlib.figure import Figure
    items = sorted(result.shap_top, key=lambda s: abs(s["contribution"]))
    names = [f"{labels.get(s['feature'], s['feature'])} = {s['value']:.3g}" if isinstance(s["value"], (int, float))
             else f"{labels.get(s['feature'], s['feature'])} (empty)" for s in items]
    pp = [100 * s["contribution"] for s in items]
    fig = Figure(figsize=(6, 0.55 * len(items) + 1.1))
    ax = fig.subplots()
    ax.barh(names, pp, color=["#2563eb" if v >= 0 else "#dc2626" for v in pp])
    ax.axvline(0, color="#6b7280", linewidth=0.8)
    for y, v in enumerate(pp):
        ax.text(v, y, f" {v:+.1f}" if v >= 0 else f"{v:+.1f} ", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_xlabel("Contribution to podium probability (percentage points)")
    lo, hi = min(pp + [0]), max(pp + [0])
    pad = 0.25 * (hi - lo or 1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    return fig


def _render_result(state: SessionState, spec: list[dict]) -> None:
    res, exp = state.prediction_result, state.prediction_explanation
    labels = {f["name"]: f["label"] for f in spec}
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Podium probability", f"{100 * res.probability:.1f}%")
    c2.metric("Predicted class", "Podium" if res.predicted_podium else "No podium",
              help=f"Podium when the probability is at least {100 * res.threshold:.0f}% (the Milestone 1 threshold).")
    c3.metric("Actual finish", f"P{res.actual_finish}" if res.actual_finish else "Not in the data")
    left, right = st.columns(2)
    with left:
        st.subheader("What the model relied on")
        st.pyplot(_shap_chart(res, labels), clear_figure=True)
        st.caption(":blue[Blue] raised the estimate, :red[red] lowered it.")
        st.caption("Local SHAP values for this row. A long bar means the model relied heavily on that input; "
                   "it does not mean the input caused the result.")
        if res.defaulted:
            st.caption(":gray[Filled with defaults: " + ", ".join(labels.get(f, f) for f in res.defaulted) + "]")
    with right:
        st.subheader("Explanation")
        st.caption(f"Model: `{exp.model}`")
        if exp.error:
            st.error(exp.error)
        st.markdown(exp.text)
        if res.graph_facts:
            with st.expander("Pre-race facts from the knowledge graph"):
                for fact in res.graph_facts:
                    st.markdown("- " + (fact.get("fact") or ", ".join(f"{k}: {v}" for k, v in fact.items())))


def render(state: SessionState, model_id: str) -> None:
    st.title("Podium prediction")
    spec = backends.feature_spec()
    req = state.prediction_request or Entities()
    driver = req.drivers[0]["name"] if req.drivers else None
    race = f"{req.race['year']} {req.race['name']}" if req.race else None
    if driver or race:
        if driver and race:
            what = f"**{driver}** at the **{race}**"
        elif driver:
            what = f"**{driver}**, with no race named, so every value starts at its default"
        else:
            what = f"the **{race}**, with no driver named"
        st.info(f"From the chat: {what}. Check the values below, change any of them, then press Predict.")
    else:
        st.info("Enter the pre-race values below and press Predict. Or ask in the chat, for example "
                "\"Predict Norris at the 2024 Miami Grand Prix from P3\".")

    _init_form(req, spec)
    groups: dict[str, list[dict]] = {}
    for f in spec:
        if not f.get("derived"):
            groups.setdefault(f["group"], []).append(f)
    for group, feats in groups.items():
        st.subheader(group)
        cols = st.columns(2)
        for i, f in enumerate(feats):
            with cols[i % 2]:
                _input(f)

    if st.button("Predict", type="primary", key="predict"):
        values = {f["name"]: st.session_state.get(_key(f["name"])) for f in spec if not f.get("derived")}
        errors = validate(values, spec)
        for w in ([] if errors else extrapolation_warnings(values, spec)):
            st.warning(w)
        if errors:
            state.prediction_result, state.prediction_explanation = None, None
            for e in errors:
                st.error(e)
            st.warning("No prediction was made. Fix the values above and press Predict again.")
        else:
            state.prediction_result = backends.predict(req, overrides=values)
            state.prediction_explanation = backends.explain(state.prediction_result, model_id)
    if state.prediction_result is not None:
        _render_result(state, spec)
