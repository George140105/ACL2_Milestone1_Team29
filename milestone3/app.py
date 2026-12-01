"""Streamlit entry point. Run from milestone3/:  streamlit run app.py   Owner: Member 4."""
import streamlit as st

import config
from session.state import SessionState
from ui import chat_view, prediction_view

st.set_page_config(page_title="F1 Graph-RAG Assistant", layout="wide")

if "sess" not in st.session_state:
    st.session_state.sess = SessionState()
if "goto_view" in st.session_state:                 # a podium_prediction turn asked to switch views
    st.session_state.view = st.session_state.pop("goto_view")

state: SessionState = st.session_state.sess
view = st.sidebar.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
if config.STUB_PARTS:
    st.sidebar.warning("Stub data for: " + ", ".join(sorted(config.STUB_PARTS)))

if view == "Chat":
    settings = chat_view.render_sidebar(state)
    chat_view.render(state, settings)
else:
    explain_model = prediction_view.render_sidebar(state)
    prediction_view.render(state, explain_model)
