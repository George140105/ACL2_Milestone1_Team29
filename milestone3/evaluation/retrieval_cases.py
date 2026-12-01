"""Shared test questions for the retrieval layer: 4 different questions per intent, empty-result and
missing-slot cases, and the Milestone 2 queries the templates generalise. Used by test_retrieval_static.py
(router choices, no database) and check_retrieval.py (live graph). Owner: Member 2.
"""
from contracts import Entities

D = {  # graph driverIds
    "hamilton": {"driverId": 1, "name": "Lewis Hamilton"}, "alonso": {"driverId": 4, "name": "Fernando Alonso"},
    "senna": {"driverId": 102, "name": "Ayrton Senna"}, "leclerc": {"driverId": 844, "name": "Charles Leclerc"},
}
C = {"mclaren": {"constructorId": 1, "name": "McLaren"}, "williams": {"constructorId": 3, "name": "Williams"},
     "ferrari": {"constructorId": 6, "name": "Ferrari"}, "mercedes": {"constructorId": 131, "name": "Mercedes"}}
CIRCUIT = {"monaco": {"circuitId": 6, "name": "Circuit de Monaco"}, "silverstone": {"circuitId": 9, "name": "Silverstone Circuit"},
           "monza": {"circuitId": 14, "name": "Autodromo Nazionale di Monza"}}
RACE = {"german2019": {"raceId": 1020, "name": "German Grand Prix", "year": 2019, "date": "2019-07-28"}}


def season(y1, y2=None):
    return {"year_from": y1, "year_to": y2 if y2 is not None else y1}


# (question, intent, entities, expected template, expected first-row values or None)
CASES = [
    # driver_performance
    ("How many podiums did Leclerc get in 2022?", "driver_performance",
     Entities(drivers=[D["leclerc"]], **season(2022)), "driver_performance.season_summary", None),
    ("Give me a summary of Fernando Alonso's career", "driver_performance",
     Entities(drivers=[D["alonso"]]), "driver_performance.career_summary", None),
    ("How many wins did Hamilton have at Silverstone before 2020?", "driver_performance",
     Entities(drivers=[D["hamilton"]], circuit=CIRCUIT["silverstone"], before_year=2020),
     "driver_performance.circuit_record", None),
    ("Where did Hamilton finish in the 2019 German Grand Prix?", "driver_performance",
     Entities(drivers=[D["hamilton"]], race=RACE["german2019"]), "driver_performance.race_result", None),
    # constructor_performance
    ("How many points did Mercedes score in 2020?", "constructor_performance",
     Entities(constructors=[C["mercedes"]], **season(2020)), "constructor_performance.season_summary", None),
    ("How reliable was Williams between 2014 and 2021?", "constructor_performance",
     Entities(constructors=[C["williams"]], **season(2014, 2021)), "constructor_performance.reliability",
     {"Entries": 320, "Classified": 266, "Reliability": 0.831}),                      # = Milestone 2 query 2
    ("Who drove for McLaren in 2021?", "constructor_performance",
     Entities(constructors=[C["mclaren"]], **season(2021)), "constructor_performance.drivers", None),
    ("How many times has Ferrari won at Monza?", "constructor_performance",
     Entities(constructors=[C["ferrari"]], circuit=CIRCUIT["monza"]), "constructor_performance.circuit_wins", None),
]

# Milestone 2 query 4 through the circuit_record template: Senna at Monaco, races before 2020
M2_REGRESSION = [
    ("Senna's record at Monaco before 2020", "driver_performance",
     Entities(drivers=[D["senna"]], circuit=CIRCUIT["monaco"], before_year=2020), "driver_performance.circuit_record",
     {"Starts": 10, "AvgFinish": 3.8, "Wins": 6}),
]

# no rows expected: Leclerc's first season was 2018
EMPTY = [
    ("How many points did Leclerc score in 1990?", "driver_performance",
     Entities(drivers=[D["leclerc"]], **season(1990)), "driver_performance.season_summary", None),
]

# required slot missing: nothing is run, the app asks
MISSING = [
    ("How many points did he score?", "driver_performance", Entities(), ["drivers"]),
    ("How reliable was Williams?", "constructor_performance", Entities(constructors=[C["williams"]]), ["year_from"]),
]
