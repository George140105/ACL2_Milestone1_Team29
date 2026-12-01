"""Lookup tables for entity extraction (spec 1.b), built once from data/raw/*.csv.

The CSVs are byte-identical to the Neo4j graph's source tables, so every ID here is a graph ID.
No database access is needed.

Each entity (driver, constructor, circuit) is indexed under several normalised keys:

    drivers       "max verstappen" (full name), "verstappen" (surname), "max_verstappen" -> "max verstappen" (driverRef),
                  3-letter codes such as VER / HAM (matched only when typed in capitals, see entities.py)
    constructors  name, constructorRef and the curated aliases in CONSTRUCTOR_ALIASES ("redbull", "merc", ...)
    circuits      name, circuitRef, city (location), the common names in CIRCUIT_ALIASES ("spa", "cota", ...)
                  and the country (a weak key: only used when the message is clearly about F1)
    races         by (name, year) and (circuitId, year); race names are also indexed with "gp" for "grand prix"

A key can point at several entities ("schumacher" -> Michael, Ralf, Mick). entities.py decides what to do with that:
narrow by a season named in the same message, otherwise report every candidate as ambiguous.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

FIRST_YEAR, LAST_YEAR = 1950, 2024   # seasons covered by the data

# How strongly a key identifies its entity. When one phrase matches several kinds of key, the strongest wins.
STRENGTH = {"full": 3, "alias": 3, "name": 3, "race": 3, "ref": 2, "code": 2, "location": 2, "surname": 1, "country": 0}

# --------------------------------------------------------------------------- normalisation


def strip_accents(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalise(text: str) -> str:
    """Lower case, accents stripped, punctuation turned into spaces: "Räikkönen's" -> "raikkonen s"."""
    text = strip_accents(str(text)).lower().replace("&amp;", "&")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    return normalise(text).split()


# --------------------------------------------------------------------------- curated alias lists

# Constructor aliases -> constructorId(s). Several IDs = ambiguous on purpose (the app asks).
CONSTRUCTOR_ALIASES: dict[str, list[int]] = {
    "red bull": [9], "redbull": [9], "red bull racing": [9], "rbr": [9],
    "mercedes": [131], "mercedes amg": [131], "merc": [131], "mercedes amg petronas": [131],
    "ferrari": [6], "scuderia ferrari": [6],
    "mclaren": [1],
    "williams": [3],
    "aston": [117], "aston martin": [117],
    "alphatauri": [213], "alpha tauri": [213],
    "toro rosso": [5], "tororosso": [5],
    "racing bulls": [215], "visa cash app rb": [215], "rb f1": [215],
    "alpine": [214],
    "haas": [210],
    "sauber": [15], "kick sauber": [15], "stake": [15],
    "alfa romeo": [51], "alfa": [51],
    "racing point": [211],
    "force india": [10],
    "renault": [4],
    "brawn": [23], "brawn gp": [23],
    "lotus": [32, 205, 208],          # Team Lotus, Lotus Racing, Lotus F1: always ask
    "team lotus": [32], "lotus racing": [205], "lotus f1": [208],
}

# Circuit common names -> circuitId(s). These replace the automatic city/country keys for the same text.
CIRCUIT_ALIASES: dict[str, list[int]] = {
    "spa": [13], "spa francorchamps": [13], "francorchamps": [13],
    "cota": [69], "circuit of the americas": [69], "austin": [69],
    "interlagos": [18], "sao paulo": [18],
    "yas marina": [24], "yas": [24], "abu dhabi": [24],
    "silverstone": [9], "monza": [14], "imola": [21], "suzuka": [22], "monaco": [6], "monte carlo": [6],
    "albert park": [1], "melbourne": [1],
    "marina bay": [15], "singapore": [15],
    "sepang": [2], "sakhir": [3], "bahrain": [3],
    "barcelona": [4], "catalunya": [4], "catalonia": [4], "montmelo": [4],
    "hockenheim": [10], "hockenheimring": [10],
    "nurburgring": [20], "nurburg": [20],
    "hungaroring": [11], "budapest": [11],
    "zandvoort": [39],
    "red bull ring": [70], "spielberg": [70], "osterreichring": [70],
    "baku": [73], "jeddah": [77], "losail": [78], "lusail": [78], "qatar": [78],
    "miami": [79],
    "las vegas": [44, 80], "vegas": [44, 80],   # two Las Vegas circuits: a season decides
    "montreal": [7], "circuit gilles villeneuve": [7],
    "mexico city": [32], "hermanos rodriguez": [32],
    "paul ricard": [34], "le castellet": [34],
    "portimao": [75], "algarve": [75],
    "mugello": [76], "istanbul": [5], "istanbul park": [5], "sochi": [71], "shanghai": [17], "fuji": [16],
    "magny cours": [8], "estoril": [27], "kyalami": [30], "adelaide": [29],
    "indianapolis": [19], "indy": [19], "watkins glen": [46], "long beach": [43],
    "valencia": [12], "yeongam": [35], "buddh": [68],
}

# Words that are also somebody's surname or a circuit/constructor ref but almost always mean something else in a
# question. They are never matched on their own (a full name such as "George Russell" still matches).
COMMON_WORDS = set("""
a about after again against ago all also am an and any are as at average back be been before best between both but
by can car cars career change changed changes circuit circuits compare could count date did do does driver drivers
during each ever fast fastest few finish finished finishes first for from gain gained gave get go good got grand
grid had has have he her him his how in is it its last lap laps lead led less long many march may more most much my
new next no not number of off on once one or other out over own pit place places pole points position prix race
raced races record result results retire retired rose same score scored season seasons second set she should show
since so some start started starts stop stops street team teams than that the their them then there these they this
three time times title to top total track two up us very was way we were what when where which who whose why will
win winner wins with won would year years you young
ball cannon courage craft cross force gamble gaze george green grim hall james jean lewis love lovely marsh martin mass
miles monarch oliver owen pace palm prophet rosa ruby said sharp simon south speed stuck terra tingle trimmer ward wilds
""".split())

# First names and nicknames people use on their own. Added after the stop-word filter, so "lewis" works here.
DRIVER_ALIASES: dict[str, list[int]] = {
    "lewis": [1], "checo": [815], "kimi": [8], "seb vettel": [20], "nando": [4], "schumi": [30],
}

# circuitRef values that would clash with a driver's name or an ordinary word; the circuit still matches by name.
SKIP_CIRCUIT_REFS = {"george", "americas", "villeneuve", "rodriguez", "galvez", "vegas", "essarts", "charade"}

# Upper-case tokens that look like driver codes but are ordinary abbreviations.
NOT_CODES = {"USA", "UAE", "DNF", "DNS", "DSQ", "FIA", "GPS", "THE", "AND", "WHO", "HOW", "NOT", "TOP", "MAX", "ALL",
             "COT", "RBR", "AMG", "STR", "API", "POS"}

# Race-name variants: a GP that changed name between eras.
RACE_NAME_GROUPS = [
    {"brazilian grand prix", "sao paulo grand prix"},
    {"mexican grand prix", "mexico city grand prix"},
    {"united states grand prix", "us grand prix", "usa grand prix", "american grand prix"},
    {"emilia romagna grand prix", "imola grand prix"},
]


# --------------------------------------------------------------------------- data classes


@dataclass(frozen=True)
class KeyRef:
    kind: str      # "driver" | "constructor" | "circuit"
    id: int
    how: str       # which kind of key matched: full, surname, ref, code, alias, name, location, country

    @property
    def strength(self) -> int:
        return STRENGTH[self.how]


@dataclass
class Gazetteer:
    drivers: dict[int, dict]                       # driverId -> {"driverId", "name", "starts", "first_year", "last_year"}
    constructors: dict[int, dict]                  # constructorId -> {"constructorId", "name", "entries", ...}
    circuits: dict[int, dict]                      # circuitId -> {"circuitId", "name", "races", ...}
    races: dict[int, dict]                         # raceId -> {"raceId", "name", "year", "date", "circuitId"}
    phrase_index: dict[str, set[KeyRef]]           # normalised phrase -> entities it names
    codes: dict[str, set[int]]                     # "VER" -> {830}
    race_names: dict[str, set[str]]                # normalised race-name key ("german gp") -> canonical race names
    races_by_name_year: dict[tuple[str, int], list[int]]
    races_by_circuit_year: dict[tuple[int, int], list[int]]
    years_active: dict[tuple[str, int], set[int]] = field(default_factory=dict)  # (kind, id) -> seasons
    max_key_len: int = 1

    # ---- helpers used by entities.py

    def weight(self, kind: str, eid: int) -> int:
        table = {"driver": (self.drivers, "starts"), "constructor": (self.constructors, "entries"),
                 "circuit": (self.circuits, "races")}[kind]
        return table[0][eid][table[1]]

    def public(self, kind: str, eid: int) -> dict:
        """The dict that goes into Entities: ID and display name only."""
        if kind == "driver":
            return {"driverId": eid, "name": self.drivers[eid]["name"]}
        if kind == "constructor":
            return {"constructorId": eid, "name": self.constructors[eid]["name"]}
        return {"circuitId": eid, "name": self.circuits[eid]["name"]}

    def candidate(self, kind: str, eid: int) -> dict:
        """The dict that goes into Extraction.ambiguous: adds active seasons so the app can list them."""
        info = {"driver": self.drivers, "constructor": self.constructors, "circuit": self.circuits}[kind][eid]
        out = self.public(kind, eid)
        out["first_year"], out["last_year"] = info["first_year"], info["last_year"]
        return out

    def race_public(self, race_id: int) -> dict:
        r = self.races[race_id]
        return {"raceId": race_id, "name": r["name"], "year": r["year"], "date": r["date"]}

    def active_in(self, kind: str, eid: int, years: set[int]) -> bool:
        return bool(self.years_active.get((kind, eid), set()) & years)


# --------------------------------------------------------------------------- building


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / name, na_values="\\N", keep_default_na=False)


def _add(index: dict[str, set[KeyRef]], key: str, ref: KeyRef) -> None:
    key = normalise(key)
    if not key:
        return
    if " " not in key and (key in COMMON_WORDS or len(key) < 3 or key.isdigit()):
        return
    index.setdefault(key, set()).add(ref)


@lru_cache(maxsize=1)
def load() -> Gazetteer:
    """Build every lookup table once per process (about a second)."""
    drivers_df, constructors_df = _read("drivers.csv"), _read("constructors.csv")
    circuits_df, races_df, results_df = _read("circuits.csv"), _read("races.csv"), _read("results.csv")

    results = results_df.merge(races_df[["raceId", "year"]], on="raceId")
    years_active: dict[tuple[str, int], set[int]] = {}
    for did, ys in results.groupby("driverId")["year"]:
        years_active[("driver", int(did))] = set(int(y) for y in ys)
    for cid, ys in results.groupby("constructorId")["year"]:
        years_active[("constructor", int(cid))] = set(int(y) for y in ys)
    for cid, ys in races_df.groupby("circuitId")["year"]:
        years_active[("circuit", int(cid))] = set(int(y) for y in ys)

    starts = results.groupby("driverId")["raceId"].nunique().to_dict()
    entries = results.groupby("constructorId")["raceId"].nunique().to_dict()
    hosted = races_df.groupby("circuitId")["raceId"].nunique().to_dict()

    def span(kind: str, eid: int) -> tuple[int | None, int | None]:
        ys = years_active.get((kind, eid))
        return (min(ys), max(ys)) if ys else (None, None)

    index: dict[str, set[KeyRef]] = {}
    codes: dict[str, set[int]] = {}

    drivers: dict[int, dict] = {}
    for row in drivers_df.itertuples(index=False):
        did = int(row.driverId)
        full = f"{row.forename} {row.surname}"
        y0, y1 = span("driver", did)
        drivers[did] = {"driverId": did, "name": full, "starts": int(starts.get(did, 0)),
                        "first_year": y0, "last_year": y1}
        _add(index, full, KeyRef("driver", did, "full"))
        surname = normalise(row.surname)
        _add(index, surname, KeyRef("driver", did, "surname"))
        if surname.endswith((" jr", " sr")):                # "Piquet Jr." is also just "Piquet"
            _add(index, surname[:-3], KeyRef("driver", did, "surname"))
        _add(index, row.driverRef.replace("_", " "), KeyRef("driver", did, "ref"))
        code = str(row.code or "").strip().upper()
        if len(code) == 3 and code.isalpha() and code not in NOT_CODES:
            codes.setdefault(code, set()).add(did)
    for alias, ids in DRIVER_ALIASES.items():
        for did in ids:
            index.setdefault(normalise(alias), set()).add(KeyRef("driver", did, "alias"))

    constructors: dict[int, dict] = {}
    for row in constructors_df.itertuples(index=False):
        cid = int(row.constructorId)
        name = str(row.name).replace("&amp;", "&")
        y0, y1 = span("constructor", cid)
        constructors[cid] = {"constructorId": cid, "name": name, "entries": int(entries.get(cid, 0)),
                             "first_year": y0, "last_year": y1}
        _add(index, name, KeyRef("constructor", cid, "name"))
        _add(index, re.sub(r"[_-]", " ", row.constructorRef), KeyRef("constructor", cid, "ref"))
    for alias, ids in CONSTRUCTOR_ALIASES.items():
        key = normalise(alias)
        index[key] = {r for r in index.get(key, set()) if r.kind != "constructor"}   # the alias list is the truth
        for cid in ids:
            index[key].add(KeyRef("constructor", cid, "alias"))

    circuits: dict[int, dict] = {}
    by_country: dict[str, set[int]] = {}
    for row in circuits_df.itertuples(index=False):
        cid = int(row.circuitId)
        y0, y1 = span("circuit", cid)
        circuits[cid] = {"circuitId": cid, "name": row.name, "races": int(hosted.get(cid, 0)),
                         "location": row.location, "country": row.country, "first_year": y0, "last_year": y1}
        _add(index, row.name, KeyRef("circuit", cid, "name"))
        if row.circuitRef not in SKIP_CIRCUIT_REFS:
            _add(index, row.circuitRef.replace("_", " "), KeyRef("circuit", cid, "ref"))
        _add(index, row.location, KeyRef("circuit", cid, "location"))
        by_country.setdefault(normalise(row.country), set()).add(cid)
    for country in ("usa", "united states"):          # the data spells the US both ways
        by_country.setdefault("united states", set()).update(by_country.get(country, set()))
    by_country["usa"] = by_country["united states"]
    by_country.setdefault("uk", set())
    by_country["united kingdom"] = by_country["great britain"] = by_country["britain"] = by_country["uk"]
    for country, ids in by_country.items():
        for cid in ids:
            _add(index, country, KeyRef("circuit", cid, "country"))
    for alias, ids in CIRCUIT_ALIASES.items():
        key = normalise(alias)
        index[key] = {r for r in index.get(key, set()) if r.kind != "circuit"}
        for cid in ids:
            index[key].add(KeyRef("circuit", cid, "alias"))
    index = {k: v for k, v in index.items() if v}

    races: dict[int, dict] = {}
    race_names: dict[str, set[str]] = {}
    by_name_year: dict[tuple[str, int], list[int]] = {}
    by_circuit_year: dict[tuple[int, int], list[int]] = {}
    for row in races_df.itertuples(index=False):
        rid, year, name = int(row.raceId), int(row.year), normalise(row.name)
        races[rid] = {"raceId": rid, "name": row.name, "year": year, "date": str(row.date), "circuitId": int(row.circuitId)}
        by_name_year.setdefault((name, year), []).append(rid)
        by_circuit_year.setdefault((int(row.circuitId), year), []).append(rid)
        race_names.setdefault(name, set()).add(name)
    real_names = set(race_names)
    for group in RACE_NAME_GROUPS:
        for key in group:
            race_names.setdefault(key, set()).update(group & real_names)
    for key in list(race_names):
        if key.endswith(" grand prix"):
            race_names.setdefault(key[: -len("grand prix")] + "gp", set()).update(race_names[key])

    max_key_len = max(len(k.split()) for k in list(index) + list(race_names))
    return Gazetteer(drivers, constructors, circuits, races, index, codes, race_names, by_name_year, by_circuit_year,
                     years_active, max_key_len)


if __name__ == "__main__":        # python -m preprocessing.gazetteer : print the alias lists for review
    g = load()
    print(f"{len(g.drivers)} drivers, {len(g.constructors)} constructors, {len(g.circuits)} circuits, "
          f"{len(g.races)} races, {len(g.phrase_index)} phrase keys, {len(g.codes)} codes")
    shared = {k: v for k, v in g.phrase_index.items() if len({r.id for r in v if r.kind == 'driver'}) > 1}
    print(f"{len(shared)} driver keys shared by more than one driver, e.g.:")
    for key in ["schumacher", "verstappen", "hill", "rosberg", "villeneuve", "hamilton"]:
        print(" ", key, "->", sorted({g.drivers[r.id]["name"] for r in g.phrase_index.get(key, ()) if r.kind == "driver"}))
    print("constructor aliases:", {k: [g.constructors[i]["name"] for i in v] for k, v in CONSTRUCTOR_ALIASES.items()})
    print("circuit aliases:", {k: [g.circuits[i]["name"] for i in v] for k, v in CIRCUIT_ALIASES.items()})
