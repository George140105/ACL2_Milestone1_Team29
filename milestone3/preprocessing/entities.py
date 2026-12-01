"""Entity extraction (spec 1.b): extract(text) -> Extraction, with graph IDs from data/raw/*.csv.

What is extracted, in this order:
  1. Years: ranges ("2014-2021", "between 2014 and 2021", "from 2014 to 2021"), "since 2015", "after 2015",
     "before 2020" / "prior to 2020" (before_year=2020), "up to 2019" / "until 2019" (includes 2019: before_year=2020),
     and single seasons (year_from == year_to). Years after 2024 are kept, so the intent classifier can refuse them.
  2. Races: a Grand Prix name plus a single year ("2019 German Grand Prix", "German GP 2019"), or a circuit plus a
     single year ("Monza 2021"). The year used for a race is consumed (it does not also become a season).
     A GP name with no year leaves race=None but puts "race" in named_slots: the slot was named but is missing,
     so retrieval reports it missing and the app asks for the season. Never a guess.
  3. Drivers (max 2), constructors (max 2) and one circuit, by longest phrase match against the gazetteer,
     then 3-letter driver codes typed in capitals (VER, HAM), then rapidfuzz for typos (cutoff 90).
  4. Stated pre-race values for podium_prediction: "from P3" / "starting 3rd" / "from pole" -> grid_clean,
     "qualified 2nd" / "qualified on pole" -> qual_pos. Only what the message states.

Ambiguity (spec): a name that matches several entities goes into Extraction.ambiguous with every candidate
(including first_year/last_year so the app can list them); the slot stays empty. Two narrowing rules apply first:
  * a season named in the same message keeps only candidates active that season
    ("Schumacher in 2021" -> Mick, the only Schumacher who raced in 2021);
  * circuits only: one circuit that hosted at least 5x the races of all the others combined is taken
    ("Barcelona" style city names). Drivers are never picked this way (spec 1.b): "Hamilton" alone asks
    "Lewis or Duncan Hamilton?" unless a season in the message leaves one of them.
A bare country ("Italy") matches its circuits only in a message that is clearly about F1, and asks when several.

When one word is both a team and a driver surname ("Prost", "Brabham", "Stewart"), a curated team alias wins
("McLaren", "Williams"); otherwise team words in the message ("team", "constructor", "reliable") pick the team,
driver words ("driver", "he", "teammate") pick the driver, and failing that the one with more race starts wins.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from rapidfuzz import fuzz, process

from contracts import Entities, Extraction

from .gazetteer import COMMON_WORDS, LAST_YEAR, Gazetteer, KeyRef, load, strip_accents, tokens

FUZZY_CUTOFF = 90
DOMINANCE = 5          # circuits only: one with >= 5x the races of all others combined is taken without asking
MAX_DRIVERS = MAX_CONSTRUCTORS = 2

# Words that mark a message as being about Formula 1. Also used by the intent rules.
F1_WORDS = set("""
f1 formula grand prix gp race races raced racing driver drivers team teams constructor constructors podium podiums
pole poles win wins won winner winners victory victories points championship championships champion title titles
season seasons qualifying qualified quali grid pit pitstop pitstops stop stops lap laps circuit circuits track
retire retired retirement retirements dnf dnfs finish finished finishes finisher standings teammate teammates
fastest reliable reliability mechanical overtake overtook started starts start
""".split())
TEAM_CONTEXT = {"team", "teams", "constructor", "constructors", "reliable", "reliability", "entries", "car", "cars",
                "chassis", "engine", "manufacturer"}
DRIVER_CONTEXT = {"driver", "drivers", "he", "his", "him", "teammate", "teammates", "born", "nationality"}

YEAR = r"(19[5-9]\d|20\d\d)"
SLOT = {"driver": "drivers", "constructor": "constructors", "circuit": "circuit"}


@dataclass
class _Match:
    start: int
    end: int
    refs: set[KeyRef]


# --------------------------------------------------------------------------- years


def _years(low: str) -> tuple[dict, list[int]]:
    """Returns ({year_from, year_to, before_year} for ranges and bounds, [single years in text order])."""
    out: dict = {}
    taken: list[tuple[int, int]] = []

    def free(m: re.Match) -> bool:
        return all(m.end() <= a or m.start() >= b for a, b in taken)

    m = re.search(rf"\b(?:from\s+|between\s+)?{YEAR}\s*(?:-|–|—|to|and|until|till|through|thru)\s*{YEAR}\b", low)
    if m:
        y1, y2 = sorted((int(m.group(1)), int(m.group(2))))
        out.update(year_from=y1, year_to=y2)
        taken.append(m.span())
    for pattern, kind in [(rf"\b(?:since|from)\s+{YEAR}\b", "since"), (rf"\bafter\s+{YEAR}\b", "after"),
                          (rf"\b(?:before|prior\s+to|pre)\s+{YEAR}\b", "before"),
                          (rf"\b(?:up\s+to|until|till|through)\s+(?:and\s+including\s+)?{YEAR}\b", "upto")]:
        for m in re.finditer(pattern, low):
            if not free(m):
                continue
            y = int(m.group(1))
            if kind == "since" and "year_from" not in out:
                out.update(year_from=y, year_to=max(y, LAST_YEAR))
            elif kind == "after" and "year_from" not in out:
                out.update(year_from=y + 1, year_to=max(y + 1, LAST_YEAR))
            elif kind == "before":
                out["before_year"] = y
            elif kind == "upto":
                out["before_year"] = y + 1           # "up to 2019" includes 2019
            taken.append(m.span())
    singles = [int(m.group(1)) for m in re.finditer(rf"\b{YEAR}\b", low) if free(m)]
    return out, singles


# --------------------------------------------------------------------------- pre-race features (prediction)

_POS = r"(?:p\s?|position\s+|place\s+)?(\d{1,2})(?:st|nd|rd|th)?"
_GRID_PATTERNS = [
    rf"\b(?:start(?:s|ing|ed)?|lin(?:e|es|ing)\s+up)\s+(?:from\s+|in\s+|on\s+|at\s+)?(?:the\s+)?{_POS}\b",
    r"\bfrom\s+(?:p\s?(\d{1,2})|(\d{1,2})(?:st|nd|rd|th))\b",
    rf"\bgrid\s+(?:position|slot|spot)?\s*(?:of\s+)?{_POS}\b",
]
_QUALI_PATTERNS = [
    rf"\bqualif(?:y|ies|ied|ying)\s+(?:in\s+|on\s+|at\s+|as\s+)?(?:the\s+)?{_POS}\b",
    rf"\bquali\s+{_POS}\b",
]


def _features(low: str) -> dict:
    feats: dict = {}
    if re.search(r"\bqualif(?:y|ies|ied|ying)\s+on\s+pole\b", low):
        feats["qual_pos"] = 1
    else:
        for p in _QUALI_PATTERNS:
            m = re.search(p, low)
            if m and 1 <= int(m.group(1)) <= 30:
                feats["qual_pos"] = int(m.group(1))
                break
    if re.search(r"\b(?:start(?:s|ing|ed)?\s+(?:from\s+|on\s+)?|from\s+)(?:the\s+)?pole\b", low):
        feats["grid_clean"] = 1
    else:
        for p in _GRID_PATTERNS:
            m = re.search(p, low)
            if m:
                n = int(next(g for g in m.groups() if g))
                if 1 <= n <= 30:
                    feats["grid_clean"] = n
                    break
    return feats


# --------------------------------------------------------------------------- phrase matching


def _scan(toks: list[str], used: list[bool], keys: dict, max_len: int) -> list[tuple[int, int, str]]:
    """Longest-first, non-overlapping exact matches of token n-grams against `keys`."""
    found, i = [], 0
    while i < len(toks):
        for n in range(min(max_len, len(toks) - i), 0, -1):
            if any(used[i:i + n]):
                continue
            key = " ".join(toks[i:i + n])
            if key in keys:
                found.append((i, i + n, key))
                for j in range(i, i + n):
                    used[j] = True
                i += n
                break
        else:
            i += 1
    return found


@lru_cache(maxsize=1)
def _fuzzy_keys() -> tuple[list[str], list[str]]:
    g = load()
    ok = [k for k, v in g.phrase_index.items() if any(r.how not in ("country", "code") for r in v)]
    return [k for k in ok if " " not in k and len(k) >= 5], [k for k in ok if k.count(" ") == 1]


def _fuzzy(toks: list[str], used: list[bool]) -> list[tuple[int, int, str]]:
    """Typo tolerance ("Verstapen"): only for words that matched nothing and are not ordinary words."""
    singles, pairs = _fuzzy_keys()
    out = []

    def candidate(t: str) -> bool:
        return t.isalpha() and t not in COMMON_WORDS and t not in F1_WORDS

    for i in range(len(toks) - 1):
        if not used[i] and not used[i + 1] and candidate(toks[i]) and candidate(toks[i + 1]):
            hit = process.extractOne(f"{toks[i]} {toks[i + 1]}", pairs, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF)
            if hit:
                out.append((i, i + 2, hit[0]))
                used[i] = used[i + 1] = True
    for i, t in enumerate(toks):
        if not used[i] and len(t) >= 5 and candidate(t):
            hit = process.extractOne(t, singles, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF)
            if hit:
                out.append((i, i + 1, hit[0]))
                used[i] = True
    return out


def _choose_kind(refs: set[KeyRef], words: set[str], g: Gazetteer) -> str:
    kinds = {r.kind for r in refs}
    if len(kinds) == 1:
        return kinds.pop()
    by_kind = {k: [r for r in refs if r.kind == k] for k in kinds}
    if "constructor" in kinds and any(r.how == "alias" for r in by_kind["constructor"]):
        return "constructor"
    if "constructor" in kinds and words & TEAM_CONTEXT:
        return "constructor"
    if "driver" in kinds and words & DRIVER_CONTEXT:
        return "driver"

    def rank(k: str) -> tuple[int, int]:
        return (max(r.strength for r in by_kind[k]) if k == "circuit" else 0,
                sum(g.weight(k, i) for i in {r.id for r in by_kind[k]}))
    return max(kinds, key=rank)


def _resolve(kind: str, ids: set[int], years: set[int], g: Gazetteer) -> tuple[int | None, list[int]]:
    """(resolved id or None, remaining candidates sorted by weight)."""
    cands = sorted(ids, key=lambda i: -g.weight(kind, i))
    if len(cands) > 1 and years:
        active = [i for i in cands if g.active_in(kind, i, years)]
        if active:
            cands = active
    if len(cands) > 1 and kind == "circuit":                 # never for drivers: the spec says ask, not guess
        top, rest = g.weight(kind, cands[0]), sum(g.weight(kind, i) for i in cands[1:])
        if top >= DOMINANCE * max(rest, 1):
            cands = cands[:1]
    return (cands[0] if len(cands) == 1 else None), cands


# --------------------------------------------------------------------------- races


def resolve_race(year: int, name: str | None = None, circuit_id: int | None = None) -> list[dict]:
    """Races matching a GP name (any spelling the gazetteer knows) or a circuit, in one season.

    Also meant for the session layer: after "And in 2020?" it can re-resolve a cached race for the new season.
    """
    g = load()
    ids: list[int] = []
    if name is not None:
        for canonical in sorted(g.race_names.get(" ".join(tokens(name)), {" ".join(tokens(name))})):
            ids += g.races_by_name_year.get((canonical, year), [])
    elif circuit_id is not None:
        ids = g.races_by_circuit_year.get((circuit_id, year), [])
    return [g.race_public(i) for i in sorted(set(ids))]


# --------------------------------------------------------------------------- main entry point


def extract(text: str) -> Extraction:
    g = load()
    low = strip_accents(text).lower()
    toks = tokens(text)
    words = set(toks)
    used = [False] * len(toks)
    ents = Entities()
    named: set[str] = set()
    ambiguous: dict[str, list[dict]] = {}

    # 1. years
    bounds, singles = _years(low)

    # 2a. Grand Prix names (before entities, so "Monaco Grand Prix" is a race, not the Monaco circuit)
    gp_hits = _scan(toks, used, g.race_names, g.max_key_len)

    # 3. driver codes typed in capitals, then names, then typos
    code_refs: list[tuple[int, set[KeyRef]]] = []
    for m in re.finditer(r"\b[A-Z]{3}\b", text):
        ids = g.codes.get(m.group(0))
        if ids:
            pos = next((i for i, t in enumerate(toks) if t == m.group(0).lower() and not used[i]), None)
            if pos is not None:
                used[pos] = True
                code_refs.append((pos, {KeyRef("driver", i, "code") for i in ids}))
    hits = [(s, g.phrase_index[k]) for s, _, k in _scan(toks, used, g.phrase_index, g.max_key_len)]
    hits += [(s, g.phrase_index[k]) for s, _, k in _fuzzy(toks, used)]
    hits += code_refs
    hits.sort(key=lambda h: h[0])

    f1_context = bool(words & F1_WORDS) or bool(gp_hits) or any(
        any(r.how != "country" for r in refs) for _, refs in hits)

    year_set = set(range(bounds["year_from"], bounds["year_to"] + 1)) if "year_from" in bounds else set(singles)
    drivers: list[int] = []
    constructors: list[int] = []
    circuit: int | None = None
    for _, refs in hits:
        if all(r.how == "country" for r in refs) and not f1_context:
            continue
        refs = {r for r in refs if r.how != "country"} or refs
        kind = _choose_kind(refs, words, g)
        ids = {r.id for r in refs if r.kind == kind}
        rid, cands = _resolve(kind, ids, year_set, g)
        slot = SLOT[kind]
        named.add(slot)
        if rid is None:
            ambiguous.setdefault(slot, [])
            ambiguous[slot] += [g.candidate(kind, i) for i in cands if g.candidate(kind, i) not in ambiguous[slot]]
        elif kind == "driver" and rid not in drivers:
            drivers.append(rid)
        elif kind == "constructor" and rid not in constructors:
            constructors.append(rid)
        elif kind == "circuit" and circuit is None:
            circuit = rid

    ents.drivers = [g.public("driver", i) for i in drivers[:MAX_DRIVERS]]
    ents.constructors = [g.public("constructor", i) for i in constructors[:MAX_CONSTRUCTORS]]
    ents.circuit = g.public("circuit", circuit) if circuit is not None else None

    # 2b. races: GP name + one season, or circuit + one season
    single = singles[0] if len(set(singles)) == 1 and not bounds else None
    races: list[dict] = []
    if gp_hits:
        named.add("race")
        if single is not None:
            races = resolve_race(single, name=gp_hits[0][2])
            singles = []                              # the season belongs to the race
    elif circuit is not None and single is not None:
        races = resolve_race(single, circuit_id=circuit)
        if races:
            named.add("race")
            singles = []
    if len(races) == 1:
        ents.race = races[0]
    elif len(races) > 1:
        ambiguous["race"] = races                     # e.g. Silverstone 2020: British GP and 70th Anniversary GP

    # 1b. seasons
    if "year_from" in bounds:
        ents.year_from, ents.year_to = bounds["year_from"], bounds["year_to"]
    elif singles:
        ents.year_from, ents.year_to = min(singles), max(singles)
    if ents.year_from is not None:
        named |= {"year_from", "year_to"}
    if "before_year" in bounds:
        ents.before_year = bounds["before_year"]
        named.add("before_year")

    # 4. stated pre-race values
    ents.features = _features(low)
    if ents.features:
        named.add("features")

    return Extraction(entities=ents, named_slots=named, ambiguous=ambiguous)


# --------------------------------------------------------------------------- masking (for the embedding classifier)

_MASK_WORD = {"driver": "driver", "constructor": "team", "circuit": "circuit"}


def mask(text: str) -> str:
    """The message with names and years replaced by their type, so an intent classifier sees only the wording:
    "Hamilton versus Rosberg in 2016" -> "driver versus driver in season",
    "Who won the 2019 German Grand Prix?" -> "who won the season grand prix"."""
    g = load()
    toks = tokens(text)
    words = set(toks)
    used = [False] * len(toks)
    repl: dict[int, tuple[int, str]] = {}
    for s, e, _ in _scan(toks, used, g.race_names, g.max_key_len):
        repl[s] = (e, "grand prix")
    for m in re.finditer(r"\b[A-Z]{3}\b", text):
        if m.group(0) in g.codes:
            pos = next((i for i, t in enumerate(toks) if t == m.group(0).lower() and not used[i]), None)
            if pos is not None:
                used[pos] = True
                repl[pos] = (pos + 1, "driver")
    for s, e, key in _scan(toks, used, g.phrase_index, g.max_key_len) + _fuzzy(toks, used):
        refs = g.phrase_index[key]
        if all(r.how == "country" for r in refs):
            repl[s] = (e, "country")
        else:
            repl[s] = (e, _MASK_WORD[_choose_kind({r for r in refs if r.how != "country"}, words, g)])
    for i, t in enumerate(toks):
        if not used[i] and re.fullmatch(r"(?:19[5-9]\d|20\d\d)", t):
            repl[i] = (i + 1, "season")
    out, i = [], 0
    while i < len(toks):
        if i in repl:
            end, word = repl[i]
            out.append(word)
            i = end
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)
