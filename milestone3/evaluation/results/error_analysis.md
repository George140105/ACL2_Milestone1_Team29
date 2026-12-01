# Error analysis by stage

First failing stage for each question and model (deployed prompt v2, few-shot). Pipeline failures are the same for every model.

| model | intent | ok |
|---|---|---|
| (pipeline) | 1 | 9 |
| gemini-3.5-flash-lite | 12 | 24 |
| openai/gpt-oss-120b | 12 | 24 |
| openai/gpt-oss-20b | 12 | 24 |
| qwen/qwen3.8-27b | 12 | 24 |

## intent (13)

- dp3: How did Fernando Alonso do at Suzuka before 2010? (routed to race_circuit_facts)
- dp4: Where did Lando Norris finish in the 2024 Dutch Grand Prix? (routed to race_circuit_facts)
- oo4: How much does a Formula 1 car cost to build? (answered as constructor_performance)
- qg1: Who was on pole for the 2021 Abu Dhabi Grand Prix? (routed to race_circuit_facts)
- qg2: How many pole positions did Sebastian Vettel take in 2011? (routed to driver_performance)
- qg3: Who gained the most places from the grid at the 2023 Miami Grand Prix? (routed to unsure)

## Model stages on the correct rows, for every question

Each model's answers made from the correct template's rows, whatever the classifier did.

| model | misread rows | hallucination | ok |
|---|---|---|---|
| gemini-3.5-flash-lite | 0 | 0 | 36 |
| openai/gpt-oss-120b | 1 | 0 | 35 |
| openai/gpt-oss-20b | 0 | 0 | 36 |
| qwen/qwen3.8-27b | 0 | 1 | 35 |

- rt1 [openai/gpt-oss-120b] misread rows: How many races did Max Verstappen fail to finish in 2022? (states 0% of what was asked)
  > In 2022 the data shows Max Verstappen recorded a non‑finish for a “Fuel leak” (1 time) and another non‑finish for “Fuel pressure” (1 time). The data has nothing else on additional retirements.
- rt4 [qwen/qwen3.8-27b] hallucination: How many cars finished the 2008 Monaco Grand Prix? (not in the context: 6.0)
  > Fourteen cars finished the 2008 Monaco Grand Prix, classified as either finishing or running +N Laps. The data also lists 6 non-finishers: 3 from accidents (Nico Rosberg, Nelson Piquet Jr., David Coulthard), 2 from collisions (Adrian Sutil, Sébastien Bourdais), and 1 from a gearbox issue (Giancarlo Fisichella).
