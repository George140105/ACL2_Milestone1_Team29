"""Prediction view (spec 4, 5). Owner: Member 4. Placeholder until step (c).

Step (c) adds the grouped feature form from prediction/feature_spec.py, gray defaults, validation, the
probability, class and actual finish, and the SHAP plot beside the LLM explanation.
"""
from __future__ import annotations

import streamlit as st

from session.state import SessionState


def render(state: SessionState) -> None:
    st.title("Podium prediction")
    req = state.prediction_request
    if req is None:
        st.info("Ask in the chat, for example \"Predict Norris at the 2024 Miami Grand Prix from P3\", "
                "or enter the pre-race features here (form coming in step c).")
        return
    st.success("Details taken from your chat message (the full form arrives in step c):")
    st.json({k: v for k, v in req.to_dict().items() if v not in (None, [], {})}, expanded=True)
