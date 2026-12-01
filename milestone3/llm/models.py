"""Language models compared in Milestone 3 (spec 3.a). Owner: Member 3.

Groq (GROQ_API_KEY) serves the GPT-OSS models and the Qwen preview; Google's Gemini API (GEMINI_API_KEY)
serves Gemini. Both keys live in milestone3/.env and both use the OpenAI-compatible API.
Groq shut down its Llama models for free-tier accounts on 16 August 2026. COMPARED holds only production
models (three sizes, two families); the optional preview model joins the evaluation when served.
gemini-3.8-flash was tried and dropped: the free tier answered every call with 429 (no quota).
"""
MODELS = [
    {"id": "openai/gpt-oss-120b", "provider": "groq", "family": "OpenAI GPT-OSS", "size": "120B", "optional": False},
    {"id": "gemini-3.5-flash-lite", "provider": "gemini", "family": "Google Gemini 3.5 Flash-Lite", "size": "undisclosed", "optional": False},
    {"id": "openai/gpt-oss-20b", "provider": "groq", "family": "OpenAI GPT-OSS", "size": "20B", "optional": False},
    {"id": "qwen/qwen3.8-27b", "provider": "groq", "family": "Alibaba Qwen 3.8 (preview)", "size": "27B", "optional": True},
]
MODEL_IDS = [m["id"] for m in MODELS]                      # shown in the app's selectors
COMPARED = [m["id"] for m in MODELS if not m["optional"]]  # always in the written evaluation
BY_ID = {m["id"]: m for m in MODELS}
