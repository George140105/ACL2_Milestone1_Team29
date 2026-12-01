"""Choose the Cypher template for an intent (spec 2). Owner: Member 2.

Entity shape decides first (which slots are filled); keyword cues in the question only break ties between
templates that need the same slots. When the slots fit no template, the intent's default template is
returned, and run() then reports its missing slots so the app can ask for them.

    driver_performance       driver+race -> race_result; driver+circuit -> circuit_record;
                             driver+season(s) -> season_summary; driver only -> career_summary
    constructor_performance  team+circuit -> circuit_wins; team+season(s): "reliable/finish/retire" ->
                             reliability, "driver/line-up" -> drivers, else season_summary
    head_to_head             2 drivers: "qualif" -> quali_compare; team named or "teammate/ahead" ->
                             teammate_finish; season(s) -> points_compare; else career_compare
    race_circuit_facts       one driver + race (not "who won") -> driver race_result; race -> race_podium; circuit: "where/located/country" -> circuit_location,
                             "most wins/won/winners" -> circuit_winners, else circuit_races
    qualifying_grid          race: "gain/places" -> grid_gains, else pole_sitter; two drivers -> head_to_head
                             quali_compare; driver+season(s): "Q3" -> q3_appearances, else driver_poles
    pit_stops                race: "team" -> team_avg_in_race, "fastest/quickest" -> fastest_in_race,
                             else stops_per_driver; driver+season(s) -> driver_avg_time
    season_history           two seasons or "changed/switched teams" -> team_changes; "how many drivers" ->
                             driver_count; "calendar/races/rounds" -> calendar; else standings
    retirements              race -> race_finishers; team+season(s) -> constructor_mechanical;
                             driver+season(s) -> driver_dnfs; season(s) only -> common_causes
"""
from __future__ import annotations

import re

from contracts import Entities


def _has(q: str, pattern: str) -> bool:
    return re.search(pattern, q) is not None


def select(intent: str, e: Entities, question: str = "") -> str:
    q = (question or "").lower()
    driver, two = len(e.drivers) >= 1, len(e.drivers) >= 2
    team, circuit, race = bool(e.constructors), e.circuit is not None, e.race is not None
    season = e.year_from is not None
    two_seasons = season and e.year_to is not None and e.year_to != e.year_from

    if intent == "driver_performance":
        if driver and race:
            return "driver_performance.race_result"
        if driver and circuit:
            return "driver_performance.circuit_record"
        if season:
            return "driver_performance.season_summary"
        return "driver_performance.career_summary"

    if intent == "constructor_performance":
        if circuit:
            return "constructor_performance.circuit_wins"
        if _has(q, r"reliab|finish|retire|dnf|classified|break ?down"):
            return "constructor_performance.reliability"
        if _has(q, r"\bdrivers?\b|line-?up|who (drove|raced)"):
            return "constructor_performance.drivers"
        return "constructor_performance.season_summary"

    if intent == "head_to_head":
        if _has(q, r"qualif|out-?qualif|grid"):
            return "head_to_head.quali_compare"
        if team or _has(q, r"teammate|team-?mate|ahead|finished (in front|higher)"):
            return "head_to_head.teammate_finish"
        if season:
            return "head_to_head.points_compare"
        return "head_to_head.career_compare"

    if intent == "race_circuit_facts":
        # one driver at one race ("What happened to Leclerc at the 2022 French Grand Prix?") is that driver's result,
        # unless the question asks for the winner or the podium
        if race and driver and not two and not _has(q, r"who won|winner|podium|top three|who finished|\bwon\b"):
            return "driver_performance.race_result"
        if race:
            return "race_circuit_facts.race_podium"
        if _has(q, r"\bwhere\b|located|location|country|city"):
            return "race_circuit_facts.circuit_location"
        if _has(q, r"most (wins|successful|victories)|won the most|best record|\bwon\b|\bwinners?\b|\bvictor"):
            return "race_circuit_facts.circuit_winners"
        return "race_circuit_facts.circuit_races"

    if intent == "qualifying_grid":
        if race:
            if _has(q, r"gain|gained|places|positions|climb|overtak"):
                return "qualifying_grid.grid_gains"
            return "qualifying_grid.pole_sitter"
        if len(e.drivers) >= 2:                # "What about in qualifying?" after comparing two drivers
            return "head_to_head.quali_compare"
        if _has(q, r"\bq3\b|top[- ]ten shoot|final qualifying"):
            return "qualifying_grid.q3_appearances"
        return "qualifying_grid.driver_poles"

    if intent == "pit_stops":
        if race:
            if _has(q, r"\bteams?\b|constructor"):
                return "pit_stops.team_avg_in_race"
            if _has(q, r"fastest|quickest|shortest"):
                return "pit_stops.fastest_in_race"
            return "pit_stops.stops_per_driver"
        return "pit_stops.driver_avg_time"

    if intent == "season_history":
        if two_seasons or _has(q, r"chang\w* teams?|switch\w* teams?|moved (to|teams)|new teams?"):
            return "season_history.team_changes"
        if _has(q, r"how many drivers|number of drivers"):
            return "season_history.driver_count"
        if _has(q, r"calendar|schedule|how many races|which races|rounds"):
            return "season_history.calendar"
        return "season_history.standings"

    if intent == "retirements":
        if race:
            return "retirements.race_finishers"
        if team:
            return "retirements.constructor_mechanical"
        if driver:
            return "retirements.driver_dnfs"
        return "retirements.common_causes"

    raise ValueError(f"no templates for intent {intent!r}")
