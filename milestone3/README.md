# Milestone 3: Graph-RAG Formula 1 Assistant

Work in progress. Code is organised by owner:

| Folder | Owner | Spec section |
|---|---|---|
| `preprocessing/` | Member 1 | 1.a intent classification, 1.b entity extraction |
| `retrieval/` | Member 2 | 2 question types and Cypher templates |
| `prediction/` | Member 2 | 4 podium prediction and explanation |
| `llm/` | Member 3 | 3 LLM layer |
| `session/`, `ui/`, `app.py` | Member 4 | 1.b session cache, 5 Streamlit app |
| `evaluation/` | Members 1-3 | 6 experiments and test sets |

## Setup

From `milestone3/`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set NEO4J_PASSWORD (and LLM keys later)
python setup_check.py       # graph + saved-model checks, writes logs/setup_check.log
```

Neo4j Desktop must be running with the Milestone 2 graph loaded.
