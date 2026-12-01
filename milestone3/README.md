# Milestone 3: Graph-RAG Formula 1 Assistant (Team 29)

A Streamlit assistant that answers Formula 1 questions from the Milestone 2 Neo4j knowledge graph and explains the
Milestone 1 podium model's predictions. A question goes through intent classification and entity extraction, a
Cypher template on the graph, and a language model that phrases the retrieved rows; podium questions go to a
separate prediction view that scores the saved Milestone 1 model and explains it with SHAP.

| Folder | Owner | Spec section |
|---|---|---|
| `preprocessing/` | Member 1 | 1.a intent classification (rules, embedding, and the deployed hybrid of the two), 1.b entity extraction |
| `retrieval/` | Member 2 | 2 question types and the 32 Cypher templates |
| `prediction/` | Member 2 | 4 podium prediction, SHAP, pre-race graph facts |
| `llm/` | Member 3 | 3 grounded-answer and explanation prompts, model providers, fallback |
| `session/`, `ui/`, `app.py` | Member 4 | 1.b session cache and clarifications, 5 Streamlit app, turn log |
| `evaluation/` | Members 1-3 | 6 test sets, evaluation scripts, results |

## Setup

Requirements: Python 3.12, Neo4j Desktop running with the Milestone 2 graph loaded (see `../milestone2/`).

```bash
cd milestone3
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in NEO4J_PASSWORD, GROQ_API_KEY and GEMINI_API_KEY
python setup_check.py         # checks the graph and the saved model, writes logs/setup_check.log
```

`.env` is never committed. Free keys: Groq (console.groq.com) serves the GPT-OSS models and Qwen; Google AI
Studio serves Gemini. Without a key the app still answers, with the retrieved figures and "API connection error".

## Run the application

```bash
streamlit run app.py          # opens http://localhost:8501
```

- **Chat view**: ask a question; two models chosen in the sidebar answer side by side, each labelled with its model
  id. Every in-domain answer has a retrieval trace (intent, entities, template, Cypher and parameters, raw rows, and
  a subgraph drawing with node and edge tables when the result is a graph). The sidebar shows the entity cache, so a
  follow-up such as "And in 2020?" visibly reuses the previous driver or team. A follow-up keeps the cached intent
  and replaces only the slots it names; a message that names no entity ("And in qualifying?") or points back ("he",
  "that race") keeps the cache too, while a new, complete question ("Who has won the most races at Spa?") starts from
  an empty cache so an old season cannot narrow it. Ambiguous names ("Hamilton") and races named without a season
  ("the German Grand Prix") get a clarifying question in the same thread. The intent classifier is chosen in the
  sidebar: hybrid (deployed: the rules decide when a pattern matches, the embedding classifier only when the rules
  are unsure), or either approach alone.
- **Prediction view**: opened from the chat ("Predict Norris at the 2024 Miami Grand Prix from P3") with the fields
  pre-filled, or filled in by hand. Shows the podium probability, the predicted class at the Milestone 1 threshold
  (0.36), the actual finish when the race is in the data, the SHAP chart and the language-model explanation.

Every turn is logged to `logs/turns.jsonl`: message, intent, entities, template, Cypher, rows, prompt, answer,
model, latency and token counts.

## Question types

| Intent | Needs | Example |
|---|---|---|
| driver_performance | driver; season(s), circuit or race optional | How many wins did Nico Rosberg get in 2016? |
| constructor_performance | team; season(s) or circuit optional | How reliable were McLaren between 2015 and 2017? |
| head_to_head | two drivers; team or season(s) optional | Who scored more points in 2018, Vettel or Hamilton? |
| race_circuit_facts | race, or circuit | Who finished on the podium at the 2010 Abu Dhabi Grand Prix? |
| qualifying_grid | race, or driver and season(s) | Who was on pole for the 2021 Abu Dhabi Grand Prix? |
| pit_stops | race, or driver and season(s) (data from 2011) | Which driver had the fastest pit stop at the 2021 Italian GP? |
| season_history | season(s) | Which drivers changed teams between 2018 and 2019? |
| retirements | season(s), driver, team or race | How many cars finished the 2008 Monaco Grand Prix? |
| podium_prediction | driver and race (pre-race values optional) | Predict Charles Leclerc at the 2024 Monaco Grand Prix |
| out_of_scope | | refused, see below |

`retrieval/templates.py` holds the 32 templates (4 per in-domain intent); `retrieval/router.py` picks one from the
intent, the entities and a few cue words. A query that returns no rows is reported as "no data", never guessed.

## Questions that are refused

Refusal is decided by rule (`preprocessing/intent_rules.py`), never by similarity alone, and a refusal shows no
retrieval trace:

- anything outside Formula 1 ("What is the capital of France?", restaurants, other sports such as "What is the
  best football team in Spain?", even when the message names a country with a circuit);
- Formula 1 questions the graph cannot answer: lap times and fastest laps, tyres and strategy, weather, salaries,
  contracts and budgets, car performance (top speed, fuel), opinions ("greatest driver"), and the future
  (next season, "who will win", seasons after 2024; the refusal then adds that the graph covers 1950 to 2024 and, for a
  prediction, that a later race can still be entered by hand in the Prediction view).

Sprint-race points are not in the graph, so points totals from 2021 on are Grand Prix points only; answers say so.
A query that returns no rows gets "The knowledge graph has no data for that question.", plus the template's note on
where its data starts when it has one (pit stops from 2011, qualifying from 1994).

## The knowledge graph is unchanged

Milestone 3 uses the Milestone 2 graph as it is: the same nodes (Driver, Constructor, Circuit, Season, Status, Race,
Result, Qualifying, PitStop), relationships and properties, built by `../milestone2/Create_kg.py`. No node, property
or relationship was added; everything the assistant needs is computed by the Cypher templates at query time.

## How the pre-race features are computed

The podium model is the saved Milestone 1 random forest with its full preprocessing (`models/`), loaded from file
and never refitted. Its 28 features (`prediction/feature_spec.py`) are filled in this order (`prediction/features.py`):

1. **From the data**: the driver's row for that race in `data/m1_outputs/modeling_table.csv`, the output of the
   Milestone 1 feature pipeline with its leakage rules: form, standings and circuit history come only from races
   before the scored one (standings after the previous round).
2. **From the chat**: values the user states ("from P3") replace the data.
3. **Defaults**: anything still missing gets the training median, shown in gray in the form.

Manual entry is validated (`session/validation.py`): each feature has a type, a valid range taken from every row of
the Milestone 1 data (1950 to 2024), a unit and help text; a missing or out-of-range value is refused with a message
and no probability is returned. SHAP values are computed live for the scored row with the Milestone 1 explainer
setup. The explanation prompt also gets pre-race graph facts from the templates, restricted to races strictly
before the scored race's date.

## Evaluation

All scripts run from `milestone3/`; results go to `evaluation/results/`.

```bash
python -m pytest evaluation/ -q              # offline tests, no Neo4j or API key needed
python -m evaluation.eval_intent             # intent classifiers on the 60 labelled questions
python -m evaluation.eval_intent --data holdout   # and on the 100-question holdout set
python -m evaluation.check_qa                # 40 questions and 6 conversations end to end (needs Neo4j)
python -m evaluation.compare_llms            # model comparison (needs Neo4j and the API keys; answers cached)
python -m evaluation.qualitative_sheet       # the sheet for the two raters; --summarise once they have scored it
python -m evaluation.error_analysis          # failures by stage
python evaluation/check_prediction.py        # the explanation cases on the live graph
```

| Script | What it measures |
|---|---|
| `eval_intent.py` | accuracy, UNSURE rate and confusion matrices for the rule, embedding and hybrid classifiers |
| `gold.py`, `qa_test_set.jsonl` | 40 questions (4 per intent) and 6 conversations; gold rows recomputed with pandas |
| `check_qa.py` | each question through the deployed pipeline; failures by stage (intent, entity, query) |
| `compare_llms.py` | 4 models, prompt v1/v2/v3 (v3 deployed), zero- vs few-shot: correctness, faithfulness, no-data refusal, explanation fidelity, latency, tokens |
| `qualitative_sheet.py` | fluency (1-5, two raters) and causal-language flags for every model's 40 answers |
| `error_analysis.py` | first failing stage per question, plus model mistakes on the correct rows |

## Report

The written report is in `report/`.
