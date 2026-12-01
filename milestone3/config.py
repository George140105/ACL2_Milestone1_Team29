"""Shared settings for Milestone 3. Secrets come from milestone3/.env, which is never committed."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Neo4j (the Milestone 2 graph, unchanged)
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# Paths
MODELS_DIR = ROOT / "models"          # saved Milestone 1 files, loaded as-is
RAW_DIR = ROOT / "data" / "raw"       # Kaggle CSVs for pre-race features
M1_OUTPUTS_DIR = ROOT / "data" / "m1_outputs"
LOG_DIR = ROOT / "logs"
M2_QUERIES = ROOT.parent / "milestone2" / "queries.txt"

# Prediction: the random forest (attempt A4) recommended in Milestone 1
DEPLOYED_MODEL = "RF"
DEPLOYED_MODEL_FILE = "random_forest.joblib"

# Integration: parts served by session/stubs.py instead of the real modules. Every part is merged, so the app runs
# on the real ones; tests that need canned data set this themselves.
STUB_PARTS: set[str] = set()

# Language models (Member 3): Groq and Google's Gemini API, both on their free tiers
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
