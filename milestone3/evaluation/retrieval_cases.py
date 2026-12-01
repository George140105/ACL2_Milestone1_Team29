"""Shared test questions for the retrieval layer. Owner: Member 2.

4 different questions per intent, one empty-result case per intent, missing-slot cases, and the Milestone 2
verification queries the templates generalise. Expected first-row values were computed independently from
the CSVs with pandas and then confirmed on the live graph; "_rows" checks the number of rows.
Used by test_retrieval_static.py (router choices, no database) and check_retrieval.py (live graph).
"""
from contracts import Entities

D = {  # graph driverIds
    "hamilton": 1, "alonso": 4, "vettel": 20, "senna": 102, "prost": 117, "perez": 815, "ricciardo": 817,
    "bottas": 822, "verstappen": 830, "sainz": 832, "leclerc": 844, "norris": 846, "russell": 847,
}
NAMES = {1: "Lewis Hamilton", 4: "Fernando Alonso", 20: "Sebastian Vettel", 102: "Ayrton Senna", 117: "Alain Prost",
         815: "Sergio Pérez", 817: "Daniel Ricciardo", 822: "Valtteri Bottas", 830: "Max Verstappen",
         832: "Carlos Sainz", 844: "Charles Leclerc", 846: "Lando Norris", 847: "George Russell"}
C = {"mclaren": {"constructorId": 1, "name": "McLaren"}, "williams": {"constructorId": 3, "name": "Williams"},
     "ferrari": {"constructorId": 6, "name": "Ferrari"}, "mercedes": {"constructorId": 131, "name": "Mercedes"}}
CIRCUIT = {"monaco": {"circuitId": 6, "name": "Circuit de Monaco"}, "silverstone": {"circuitId": 9, "name": "Silverstone Circuit"},
           "monza": {"circuitId": 14, "name": "Autodromo Nazionale di Monza"}, "baku": {"circuitId": 73, "name": "Baku City Circuit"},
           "vegas": {"circuitId": 80, "name": "Las Vegas Strip Street Circuit"}}


def race(race_id, name, year):
    return {"raceId": race_id, "name": name, "year": year}


RACE = {"german2019": race(1020, "German Grand Prix", 2019), "monaco2005": race(76, "Monaco Grand Prix", 2005),
        "brazil2016": race(967, "Brazilian Grand Prix", 2016), "british2021": race(1061, "British Grand Prix", 2021),
        "italy2021": race(1065, "Italian Grand Prix", 2021), "saopaulo2021": race(1071, "São Paulo Grand Prix", 2021),
        "monaco2023": race(1104, "Monaco Grand Prix", 2023), "qatar2023": race(1115, "Qatar Grand Prix", 2023)}


def drv(*keys):
    return [{"driverId": D[k], "name": NAMES[D[k]]} for k in keys]


def season(y1, y2=None):
    return {"year_from": y1, "year_to": y2 if y2 is not None else y1}


# (question, intent, entities, expected template, expected first-row values or None)
CASES = [
    # ---- driver_performance
    ("How many podiums did Leclerc get in 2022?", "driver_performance",
     Entities(drivers=drv("leclerc"), **season(2022)), "driver_performance.season_summary",
     {"Starts": 22, "Points": 291.0, "Wins": 3, "Podiums": 11}),
    ("Give me a summary of Fernando Alonso's career", "driver_performance",
     Entities(drivers=drv("alonso")), "driver_performance.career_summary",
     {"Seasons": 21, "FirstSeason": 2001, "LastSeason": 2024, "Starts": 402, "Wins": 32, "Podiums": 106}),
    ("How many wins did Hamilton have at Silverstone before 2020?", "driver_performance",
     Entities(drivers=drv("hamilton"), circuit=CIRCUIT["silverstone"], before_year=2020),
     "driver_performance.circuit_record", {"Starts": 13, "Wins": 6, "Podiums": 9, "AvgFinish": 3.46}),
    ("Where did Hamilton finish in the 2019 German Grand Prix?", "driver_performance",
     Entities(drivers=drv("hamilton"), race=RACE["german2019"]), "driver_performance.race_result",
     {"Grid": 1, "Finish": "9", "Points": 2.0, "Constructor": "Mercedes"}),
    # ---- constructor_performance
    ("How many points did Mercedes score in 2020?", "constructor_performance",
     Entities(constructors=[C["mercedes"]], **season(2020)), "constructor_performance.season_summary",
     {"Races": 17, "Points": 573.0, "Wins": 13, "PodiumFinishes": 25}),
    ("How reliable was Williams between 2014 and 2021?", "constructor_performance",
     Entities(constructors=[C["williams"]], **season(2014, 2021)), "constructor_performance.reliability",
     {"Entries": 320, "Classified": 266, "Reliability": 0.831, "MechanicalRetirements": 23}),   # = M2 query 2
    ("Who drove for McLaren in 2021?", "constructor_performance",
     Entities(constructors=[C["mclaren"]], **season(2021)), "constructor_performance.drivers",
     {"Driver": "Daniel Ricciardo", "Races": 22, "_rows": 2}),
    ("How many times has Ferrari won at Monza?", "constructor_performance",
     Entities(constructors=[C["ferrari"]], circuit=CIRCUIT["monza"]), "constructor_performance.circuit_wins",
     {"Races": 74, "Wins": 20, "PodiumFinishes": 75}),
    # ---- head_to_head
    ("Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head",
     Entities(drivers=drv("norris", "ricciardo"), constructors=[C["mclaren"]]), "head_to_head.teammate_finish",
     {"SharedRaces": 44, "Driver1Ahead": 32, "Driver2Ahead": 12}),
    ("Compare Hamilton's and Verstappen's points in 2021", "head_to_head",
     Entities(drivers=drv("hamilton", "verstappen"), **season(2021)), "head_to_head.points_compare",
     {"Driver": "Max Verstappen", "Points": 388.5, "Wins": 10, "_rows": 2}),
    ("Who out-qualified the other more often at Ferrari, Leclerc or Sainz?", "head_to_head",
     Entities(drivers=drv("leclerc", "sainz"), constructors=[C["ferrari"]]), "head_to_head.quali_compare",
     {"SharedSessions": 89, "Driver1Ahead": 57, "Driver2Ahead": 32}),
    ("Compare the careers of Senna and Prost", "head_to_head",
     Entities(drivers=drv("senna", "prost")), "head_to_head.career_compare",
     {"Driver": "Alain Prost", "Starts": 200, "Wins": 51, "Podiums": 106, "_rows": 2}),
    # ---- race_circuit_facts
    ("Who won the 2019 German Grand Prix?", "race_circuit_facts",
     Entities(race=RACE["german2019"]), "race_circuit_facts.race_podium",
     {"Position": 1, "Driver": "Max Verstappen", "Constructor": "Red Bull", "_rows": 3}),
    ("How many Grands Prix has Silverstone hosted?", "race_circuit_facts",
     Entities(circuit=CIRCUIT["silverstone"]), "race_circuit_facts.circuit_races",
     {"Races": 59, "FirstYear": 1950, "LastYear": 2024}),
    ("Where is the Baku City Circuit located?", "race_circuit_facts",
     Entities(circuit=CIRCUIT["baku"]), "race_circuit_facts.circuit_location",
     {"Location": "Baku", "Country": "Azerbaijan", "RacesHeld": 8}),
    ("Which driver has the most wins at Monaco?", "race_circuit_facts",
     Entities(circuit=CIRCUIT["monaco"]), "race_circuit_facts.circuit_winners", {"Driver": "Ayrton Senna", "Wins": 6}),
    # ---- qualifying_grid
    ("Who took pole at the 2023 Monaco Grand Prix?", "qualifying_grid",
     Entities(race=RACE["monaco2023"]), "qualifying_grid.pole_sitter",
     {"QualifyingPosition": 1, "Driver": "Max Verstappen", "_rows": 3}),
    ("How many poles did Leclerc get in 2022?", "qualifying_grid",
     Entities(drivers=drv("leclerc"), **season(2022)), "qualifying_grid.driver_poles",
     {"QualifyingSessions": 22, "Poles": 9, "FrontRow": 15}),
    ("Which driver gained the most places from the grid at Monza in 2021?", "qualifying_grid",
     Entities(race=RACE["italy2021"]), "qualifying_grid.grid_gains",
     {"Driver": "Valtteri Bottas", "Grid": 19, "Finish": 3, "PlacesGained": 16}),
    ("How many times did Russell reach Q3 in 2021?", "qualifying_grid",
     Entities(drivers=drv("russell"), **season(2021)), "qualifying_grid.q3_appearances",
     {"QualifyingSessions": 22, "Q3Appearances": 4}),
    # ---- pit_stops
    ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "pit_stops",
     Entities(race=RACE["qatar2023"]), "pit_stops.fastest_in_race", {"Driver": "Oscar Piastri", "Seconds": 27.489}),
    ("How many stops did each driver make at the 2021 British Grand Prix?", "pit_stops",
     Entities(race=RACE["british2021"]), "pit_stops.stops_per_driver",
     {"Driver": "Sergio Pérez", "Stops": 4, "RaceAvgStopsPerDriver": 2.16}),
    ("What was Verstappen's average pit stop time in 2023?", "pit_stops",
     Entities(drivers=drv("verstappen"), **season(2023)), "pit_stops.driver_avg_time",
     {"Races": 22, "Stops": 48, "AvgSeconds": 22.971, "FastestSeconds": 16.369}),
    ("Which team had the quickest average stops at the 2021 São Paulo Grand Prix?", "pit_stops",
     Entities(race=RACE["saopaulo2021"]), "pit_stops.team_avg_in_race",
     {"Constructor": "Alpine F1 Team", "AvgSeconds": 20.073}),
    # ---- season_history
    ("Who led the championship in 2021?", "season_history",
     Entities(**season(2021)), "season_history.standings", {"Driver": "Max Verstappen", "Points": 388.5, "Wins": 10}),  # = M2 query 1
    ("How many drivers raced in 2021?", "season_history",
     Entities(**season(2021)), "season_history.driver_count", {"DriversWhoStarted": 21, "Races": 22}),
    ("Which drivers changed teams between 2020 and 2021?", "season_history",
     Entities(**season(2020, 2021)), "season_history.team_changes",
     {"Driver": "Esteban Ocon", "_rows": 6}),                                                      # = M2 query 5
    ("What was the race calendar in 2023?", "season_history",
     Entities(**season(2023)), "season_history.calendar", {"Round": 1, "Race": "Bahrain Grand Prix", "_rows": 22}),
    # ---- retirements
    ("How many times did Alonso retire in 2015?", "retirements",
     Entities(drivers=drv("alonso"), **season(2015)), "retirements.driver_dnfs",
     {"NonFinishes": 7, "Cause": "Gearbox", "Times": 2}),
    ("What were the most common retirement causes in 2021?", "retirements",
     Entities(**season(2021)), "retirements.common_causes", {"Cause": "Collision", "Times": 20, "AllNonFinishes": 59}),
    ("How many mechanical retirements did Williams have between 2014 and 2021?", "retirements",
     Entities(constructors=[C["williams"]], **season(2014, 2021)), "retirements.constructor_mechanical",
     {"Entries": 320, "MechanicalRetirements": 23, "MechanicalRate": 0.072, "Cause": "Brakes", "Times": 6}),
    ("How many cars finished the 2016 Brazilian Grand Prix?", "retirements",
     Entities(race=RACE["brazil2016"]), "retirements.race_finishers", {"Outcome": "Classified", "Cars": 16}),
]

# Milestone 2 queries 3 and 4 through templates (1, 2 and 5 are covered in CASES above)
M2_REGRESSION = [
    ("Who finished ahead more often as teammates, Hamilton or Bottas?", "head_to_head",
     Entities(drivers=drv("hamilton", "bottas")), "head_to_head.teammate_finish",
     {"Constructor": "Mercedes", "SharedRaces": 100, "Driver1Ahead": 75, "Driver2Ahead": 25}),
    ("Senna's record at Monaco before 2020", "driver_performance",
     Entities(drivers=drv("senna"), circuit=CIRCUIT["monaco"], before_year=2020), "driver_performance.circuit_record",
     {"Starts": 10, "AvgFinish": 3.8, "Wins": 6}),
    ("Which drivers changed teams in 2021?", "season_history",                                  # one season -> 2020 vs 2021
     Entities(**season(2021)), "season_history.team_changes", {"Driver": "Esteban Ocon", "FromSeason": 2020, "_rows": 6}),
]

# no rows expected, one per intent
EMPTY = [
    ("How many points did Leclerc score in 1990?", "driver_performance",
     Entities(drivers=drv("leclerc"), **season(1990)), "driver_performance.season_summary", None),
    ("How many points did Mercedes score in 1990?", "constructor_performance",
     Entities(constructors=[C["mercedes"]], **season(1990)), "constructor_performance.season_summary", None),
    ("Who finished ahead more often as teammates, Hamilton or Senna?", "head_to_head",
     Entities(drivers=drv("hamilton", "senna")), "head_to_head.teammate_finish", None),
    ("Who has the most wins at the Las Vegas Strip circuit before 2020?", "race_circuit_facts",
     Entities(circuit=CIRCUIT["vegas"], before_year=2020), "race_circuit_facts.circuit_winners", None),
    ("How many poles did Senna get in 1988?", "qualifying_grid",
     Entities(drivers=drv("senna"), **season(1988)), "qualifying_grid.driver_poles", None),          # data from 1994
    ("What was the fastest pit stop at the 2005 Monaco Grand Prix?", "pit_stops",
     Entities(race=RACE["monaco2005"]), "pit_stops.fastest_in_race", None),                         # data from 2011
    ("Who led the championship in 1949?", "season_history",
     Entities(**season(1949)), "season_history.standings", None),
    ("How many times did Hamilton retire in 2019?", "retirements",
     Entities(drivers=drv("hamilton"), **season(2019)), "retirements.driver_dnfs", None),          # he finished every race
]

# required slot missing: nothing is run, the app asks
MISSING = [
    ("How many points did he score?", "driver_performance", Entities(), ["drivers"]),
    ("How reliable was Williams?", "constructor_performance", Entities(constructors=[C["williams"]]), ["year_from"]),
    ("Who was faster, Norris or someone else?", "head_to_head", Entities(drivers=drv("norris")), ["drivers"]),
    ("What was the average pit stop time?", "pit_stops", Entities(), ["drivers", "year_from"]),
]
