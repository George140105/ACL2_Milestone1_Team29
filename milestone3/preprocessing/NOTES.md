# Member 1 notes (preprocessing)

Problems hit and how they were fixed. Feeds the report's Improvements and Limitations sections.

## Slot quirks to tell the team (post in the chat with the pull request)

- **Ambiguous names**: `Extraction.ambiguous["drivers" | "constructors" | "circuit" | "race"]` lists every candidate,
  with `first_year`/`last_year`, and the slot stays empty. A season in the same message narrows first
  ("Schumacher in 2021" -> Mick, "Hamilton in 2020" -> Lewis). Otherwise a shared surname always asks, even when
  one namesake is far more famous ("Hamilton" -> Lewis or Duncan?), as spec 1.b requires; a full name never asks.
- **Race with no year**: "Who won the German Grand Prix?" gives `race=None` but `"race"` in `named_slots`.
  The app asks for the season and re-runs the original text with the year appended.
- **Circuit + one season**: "Monza 2021" fills `race` (Italian GP 2021) and keeps `circuit`; the year is consumed
  by the race, so `year_from`/`year_to` stay empty. Same for "2019 German Grand Prix".
  After a follow-up "And in 2020?", `preprocessing.resolve_race(2020, circuit_id=...)` re-resolves the race.
- **Two races at one circuit in one season** (Silverstone 2020, Bahrain 2020, Austria 2020/2021): `ambiguous["race"]`.
- **Countries**: "Italy" only counts as a circuit in a message that is clearly about F1, and asks when several.
- **Team vs driver with the same name** ("Prost", "Brabham"): curated team alias wins; otherwise team words
  ("team", "constructor", "reliable") vs driver words ("driver", "he", "teammate"); otherwise more race starts.
- **Follow-ups**: messages with no intent cue ("And in 2020?", "What about Norris?") return `UNSURE` with
  `names_intent=False`: keep the cached intent instead of asking to rephrase.
- **Features** (`grid_clean`, `qual_pos`) are filled from "from P3", "starting 3rd", "from pole", "qualified 2nd"
  in any message; only the prediction path should read them.

## Problems and fixes

- Driver surnames that are ordinary words ("Pace", "Love", "Said", "George", "Lewis", "Martin") matched in normal
  sentences. Fix: a stop-word list in `gazetteer.py`; full names still match, and "Lewis" is a curated alias for Hamilton.
- The circuit ref "villeneuve" (Montreal) and "george" (Prince George) collided with drivers. Fix: those refs are skipped;
  the circuits still match by name and city.

## Intent comparison (evaluation/eval_intent.py, 60 labelled questions, 6 per intent)

| | rules | embedding | hybrid (deployed) |
|---|---|---|---|
| accuracy (UNSURE counted wrong) | 66.7% | **70.0%** | 76.7% |
| accuracy on answered questions | 87.0% | 76.4% | 79.3% |
| UNSURE rate | 23.3% | 8.3% | 3.3% |
| time per question | 0.02 ms | 3.8 ms | 1.0 ms |

Per-class recall: embedding is far better on pit stops (83% vs 33%) and podium prediction (100% vs 83%), where people
use words the rules have no pattern for ("in the pits"); rules are better on constructor performance, qualifying and
retirements. Both are weakest on race facts (50%).

**Deployed: hybrid** (`DEFAULT_METHOD = "hybrid"`). The rules decide whenever one of their patterns matches; the
embedding classifier is asked only when the rules are unsure. It had the highest accuracy (76.7% on the 60 labelled
questions) with the lowest UNSURE rate (3.3%), because the two approaches fail on different questions: the rules ask
to rephrase when no keyword matches, the embedding classifier misroutes. The integration test in the app settled it:
embedding alone sent complete questions to "please rephrase" ("Who won the German Grand Prix 2019" scored 0.446,
"How many retirements did Ferrari have in 2022?" fell under the margin), which the rules answer. Out of scope is still
decided by rule only. The rules and embedding classifiers stay selectable in the app for the comparison.
Earlier draft (when embedding was deployed): embedding answered more questions correctly than the rules (70.0% vs
66.7%) and asked to rephrase less often (8% vs 23%), but the rules were more precise when they answered (87% vs 76%).

**Before and after (embedding).** The first version scored 73.3% (84.6% on answered, 13.3% UNSURE) but got only 6 of
the spec's 10 example questions right: "How many podiums did Leclerc get in 2022?" went to podium prediction, and
three others fell just under the margin. Its leave-one-out tuning had also set the minimum score to 0.10, the bottom
of the search range, which switches the spec's minimum-score cut-off off. Two changes: the search now starts at
`MIN_SCORE_FLOOR = 0.30` (no labelled question scored below 0.30, so this costs nothing), and four example phrasings
were added (season podium counts under driver performance, reliability, grid gains, retirements). Result: 8+ of 10
spec examples, but 70.0% on the labelled set: two questions moved the wrong way ("How many podiums has Ferrari scored
at Monza since 2010?" and "How many times did Hamilton not finish a race in 2016?" now go to driver performance), and
the classifier guesses more often instead of asking.

**Hybrid.** Rules first, embedding only when the rules are UNSURE: 76.7% with 3.3% UNSURE. The thresholds were looked
at on this same labelled set, so the 100-question holdout and the end-to-end test set (40 new questions) give the
unbiased numbers.

Limitations to mention: the labelled set, the rules and the embedding examples were all written by the same team,
which likely flatters both methods; 60 questions is small (one question = 1.7 points). The rules were not tuned on the
labelled set. Example errors for the report: "How much money does Lewis Hamilton make?" (salary question: the
out-of-scope rule lists "salary"/"earn" but not "money", so embedding answered driver_performance); "Sainz against
Leclerc in qualifying 2023" (head-to-head read as qualifying by both).

- An early version picked the far more famous driver for a shared surname ("Hamilton" -> Lewis, "Piquet" -> Nelson
  Sr.), affecting 17 surnames. The spec says to ask instead of guessing, so the rule now applies to circuits only;
  drivers are narrowed only by a season the user names.
