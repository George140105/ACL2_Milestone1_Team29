# Member 1 notes (preprocessing)

Problems hit and how they were fixed. Feeds the report's Improvements and Limitations sections.

## Slot quirks to tell the team (post in the chat with the pull request)

- **Ambiguous names**: `Extraction.ambiguous["drivers" | "constructors" | "circuit" | "race"]` lists every candidate,
  with `first_year`/`last_year`, and the slot stays empty. A season in the same message narrows first
  ("Schumacher in 2021" -> Mick). A driver or circuit with >= 5x the starts of all namesakes combined is taken
  ("Hamilton" -> Lewis); Schumacher, Verstappen, Hill, Rosberg, Villeneuve and "Lotus" always ask.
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
