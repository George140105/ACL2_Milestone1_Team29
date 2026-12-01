# Error analysis by stage

First failing stage for each question and model (deployed prompt, few-shot). Pipeline failures are the same for every model.

| model | intent | api error | ok |
|---|---|---|---|
| (pipeline) | 1 | 0 | 9 |
| gemini-3.5-flash-lite | 3 | 0 | 33 |
| openai/gpt-oss-120b | 3 | 0 | 33 |
| openai/gpt-oss-20b | 3 | 1 | 32 |
| qwen/qwen3.8-27b | 3 | 9 | 24 |

## intent (4)

- oo4: How much does a Formula 1 car cost to build? (answered as constructor_performance)
- rt1: How many races did Max Verstappen fail to finish in 2022? (routed to driver_performance)
- rt4: How many cars finished the 2008 Monaco Grand Prix? (routed to race_circuit_facts)
- pp3: Will George Russell finish in the top three at the 2024 Austrian Grand Prix? (routed to race_circuit_facts)

## Model stages on the correct rows, for every question

Each model's answers made from the correct template's rows, whatever the classifier did.

| model | api error | ok |
|---|---|---|
| gemini-3.5-flash-lite | 0 | 36 |
| openai/gpt-oss-120b | 0 | 36 |
| openai/gpt-oss-20b | 1 | 35 |
| qwen/qwen3.8-27b | 15 | 21 |

