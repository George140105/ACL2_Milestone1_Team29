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

| | rules | embedding |
|---|---|---|
| accuracy (UNSURE counted wrong) | 66.7% | **73.3%** |
| accuracy on answered questions | 87.0% | 84.6% |
| UNSURE rate | 23.3% | 13.3% |
| time per question | 0.1 ms | 11 ms |

Per-class recall: embedding is far better on pit stops (100% vs 33%) and retirements (83% vs 67%), where people use
words the rules have no pattern for ("in the pits", "failed to finish"); rules are better on constructor performance
and qualifying (83% vs 67%). Both are weakest on driver performance and race facts (50%).

**Deployed: embedding** (`DEFAULT_METHOD = "embedding"`). Draft for the report: *We deploy the embedding classifier
because it answers more questions correctly overall (73.3% vs 66.7%) while asking the user to rephrase half as often
(13% vs 23%); the rule classifier is slightly more precise when it does answer (87% vs 85%), but it fails on any
phrasing outside its keyword lists, which the embedding model generalises over.*

Limitations to mention: the labelled set, the rules and the embedding examples were all written by the same person,
which likely flatters both methods; 60 questions is small (one question = 1.7 points). The rules were not tuned on the
labelled set. Example errors for the report: "How much money does Lewis Hamilton make?" (salary question: the
out-of-scope rule lists "salary"/"earn" but not "money", so embedding answered driver_performance); "Sainz against
Leclerc in qualifying 2023" (head-to-head read as qualifying by both).

- An early version picked the far more famous driver for a shared surname ("Hamilton" -> Lewis, "Piquet" -> Nelson
  Sr.), affecting 17 surnames. The spec says to ask instead of guessing, so the rule now applies to circuits only;
  drivers are narrowed only by a season the user names.
