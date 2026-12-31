"""
Typed values of facts. The extraction prompts ask the LLM to write a date or a
quantity in one fixed, language-independent form; this module only parses that
form and compares values. The same form and the same comparison serve a date
that is the object of a fact and a date that is the time of a fact.

  date (a point)       YYYY-MM-DD-hh:mm SEASON PART MOD, every part the text
                       does not state as X:
                         "1907-X-X-X:X X X X"          1907
                         "1907-12-12-17:20 X X X"      17:20, 12 December 1907
                         "1972-12-18-X:X X NIGHT X"    the night of 18/12/1972
                         "1967-X-X-X:X X X LATE"       late 1967
                       SEASON: SPRING, SUMMER, AUTUMN, WINTER, DRY, RAINY, or two
                       adjacent seasons of one cycle in time order (WINTER-SPRING,
                       AUTUMN-WINTER; DRY-RAINY). PART of the day: MORNING, NOON,
                       AFTERNOON, EVENING, NIGHT. MOD: EARLY, MID, LATE (of the
                       finest part given). Also read: YYYY-MM-DD[ hh:mm], the
                       older forms without MOD or without the slots.
  date (an interval)   POINT/POINT ("1967-X-X-X:X WINTER X X/1968-X-X-X:X SPRING X X");
                       an end year written with two digits after a four-digit
                       start is read in full ("1946.../47..." -> 1947).
  duration             ISO 8601 ("P170D", "P3M", "PT45M", "PT1H")
  number               NUMBER|UNIT ("1200|khoảng quân"), an interval
                       NUMBER/NUMBER|UNIT ("600/1400|khoảng quân"); a number that
                       can be read two ways keeps both, the usual one first
                       ("1500~1.5|km": "1.500 km" / "1,500 km").

Comparison (decide: True = compatible, False = they differ, None = code cannot
tell, the SLM is asked):
  points     every numeric part both give is equal (one may be more specific);
             a season matches itself and a transition that contains it, not
             another season of its cycle (the 4 seasons and DRY / RAINY are not
             compared with each other); a part of the day only itself; MOD only
             when both give one for the same finest part ("early 1967" / "late
             1967" differ, "late 1967" / "December 1967" are not compared). In
             decide a season is not compared with a month (nor a part of the day
             with an hour); the direction of that shift is time_shift's.
  intervals  start with start, end with end.
  a point and an interval   compatible when the point matches an end or lies
             inside, they differ when it lies outside; years needed (else None).
  numbers    the same unit only (other units: None). Point / point equal,
             interval / interval same ends, point / interval inside. Equal in the
             usual reading -> True; differ in every reading -> False; equal only
             in the other reading of an ambiguous number -> None.
  time_shift (original -> revised, a month on one side and only a season on
             the other, everything else compatible):
             month -> season   the month lies in the season: "paraphrase", no
                               label ("tháng 12/1974" -> "mùa khô 1974"); outside
                               it: "conflict" ("tháng 12/1974" -> "mùa mưa 1974");
             season -> month   "info_loss": the revision states a month the
                               original did not give ("mùa khô" -> "tháng 11").
             Months of a season (SEASON_MONTHS): DRY 11-4, RAINY 5-10, SPRING 1-3,
             SUMMER 4-7, AUTUMN 8-10, WINTER 11-12; a transition: both seasons.
             The year is compared as usual: another year differs.
  durations  after the exact ISO unit relations only (1 W = 7 D, 1 Y = 12 M,
             1 H = 60 min, 1 min = 60 s); months and days are not converted.
"""
from __future__ import annotations

import itertools
import re

_DATE = re.compile(r"^([0-9X]{4})-([0-9X]{2})-([0-9X]{2})(?:[ T]([0-9X]{2}):([0-9X]{2}))?$")
_DUR = re.compile(r"^P(?:(\d+(?:\.\d+)?)Y)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)W)?(?:(\d+(?:\.\d+)?)D)?"
                  r"(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?$")
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_PART = r"(X+|\d{1,2})"
_DATE_FORM = re.compile(r"^(X+|\d{1,4})-" + _PART + "-" + _PART + "-" + _PART + ":" + _PART + "$")
SEASONS = ("SPRING", "SUMMER", "AUTUMN", "WINTER")          # the cycle of the year, in order
WET_DRY = ("DRY", "RAINY")                                  # the tropical cycle
DAY_PARTS = ("MORNING", "NOON", "AFTERNOON", "EVENING", "NIGHT")
MODS = ("EARLY", "MID", "LATE")
SEASON_MONTHS = {"SPRING": {1, 2, 3}, "SUMMER": {4, 5, 6, 7}, "AUTUMN": {8, 9, 10}, "WINTER": {11, 12},
                 "DRY": {11, 12, 1, 2, 3, 4}, "RAINY": {5, 6, 7, 8, 9, 10}}


# --------------------------------------------------------------------------- #
# dates
# --------------------------------------------------------------------------- #
def _season(names: list[str]) -> tuple | None:
    """One season, or two adjacent seasons of one cycle in time order: {SPRING,
    WINTER} -> (WINTER, SPRING) (đông xuân), {SUMMER, SPRING} -> (SPRING, SUMMER);
    DRY / RAINY as written. Anything else -> None (no season)."""
    ws = list(dict.fromkeys(names))
    if len(ws) == 1:
        return (ws[0],)
    if len(ws) != 2:
        return None
    a, b = ws
    if a in SEASONS and b in SEASONS:
        i, j = SEASONS.index(a), SEASONS.index(b)
        if (j - i) % 4 == 1:
            return a, b
        if (i - j) % 4 == 1:
            return b, a
        return None
    if a in WET_DRY and b in WET_DRY:
        return a, b
    return None


def _point(s: str) -> tuple | None:
    """(Y, M, D, h, m, season, part, mod) of one point, None for what is not stated;
    None when the text is not a date."""
    s = re.sub(r"(?<=[A-Z])\s*-\s*(?=[A-Z])", "-", s.strip().upper())   # "AUTUMN - WINTER"
    toks = s.split()
    if not toks:
        return None
    m, rest = None, toks
    if len(toks) >= 2 and ":" in toks[1] and _DATE.match(f"{toks[0]} {toks[1]}"):
        m, rest = _DATE.match(f"{toks[0]} {toks[1]}"), toks[2:]
    elif _DATE_FORM.match(toks[0]) or _DATE.match(toks[0]):
        m, rest = _DATE_FORM.match(toks[0]) or _DATE.match(toks[0]), toks[1:]
    seasons, part, mod, unknown = [], None, None, False
    for t in rest:
        ws = t.split("-")
        if all(w in SEASONS + WET_DRY for w in ws):
            seasons += ws
        elif t in DAY_PARTS and part is None:
            part = t
        elif t in MODS and mod is None:
            mod = t
        elif set(t) != {"X"}:
            unknown = True                                    # a word the form does not know: that slot is X
    if m is None and (unknown or not (seasons or part or mod)):
        return None                                           # no date: a name, a number, a duration
    nums = tuple(None if (p is None or "X" in p) else int(p) for p in m.groups()) if m else (None,) * 5
    p = nums + (_season(seasons) if seasons else None, part, mod)
    return p if any(x is not None for x in p) else None


def _full_year(a: tuple, b: tuple) -> tuple:
    """"1946–47": an end year written with two digits after a four-digit start year."""
    if a[0] is not None and b[0] is not None and a[0] >= 1000 and b[0] < 100:
        y = a[0] // 100 * 100 + b[0]
        return (y + 100 if y < a[0] else y,) + b[1:]
    return b


def _date(s: str) -> tuple | None:
    """(start, end) of a date: a point is start == end."""
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return None
        a, b = _point(parts[0]), _point(parts[1])
        if not a or not b:
            return None
        return a, _full_year(a, b)
    p = _point(s)
    return (p, p) if p else None


def _point_form(p: tuple) -> str:
    y, mo, d, h, mi, season, part, mod = p
    two = lambda x: "X" if x is None else f"{x:02d}"
    return (f"{'X' if y is None else y}-{two(mo)}-{two(d)}-{two(h)}:{two(mi)} "
            f"{'-'.join(season) if season else 'X'} {part or 'X'} {mod or 'X'}")


def date_numbers(value) -> list[int] | None:
    """The known numbers of a date value (years, months, days, hours, minutes of
    both ends); [] for a date with only a season, a part of the day or a MOD."""
    if not value or value[0] != "date":
        return None
    a, b = value[1]
    return list(dict.fromkeys(x for p in (a, b) for x in p[:5] if x is not None))


def date_tagged(value) -> bool:
    """A date with a season, a part of the day or a MOD: written in English in the
    fixed form, so these words cannot be found in the text."""
    return bool(value and value[0] == "date" and any(p[5] or p[6] or p[7] for p in value[1]))


def _finest(p: tuple) -> int:
    return max((i for i in range(5) if p[i] is not None), default=-1)


def _season_ok(sa, sb) -> bool:
    if not sa or not sb:
        return True
    if (sa[0] in WET_DRY) != (sb[0] in WET_DRY):
        return True                                           # two cycles: not compared
    return set(sa) <= set(sb) or set(sb) <= set(sa)


def _point_cmp(a: tuple, b: tuple) -> bool:
    if any(x is not None and y is not None and x != y for x, y in zip(a[:5], b[:5])):
        return False
    if not _season_ok(a[5], b[5]):
        return False
    if a[6] and b[6] and a[6] != b[6]:
        return False
    if a[7] and b[7] and a[7] != b[7] and _finest(a) == _finest(b):
        return False
    return True


_LOW, _HIGH = (0, 1, 1, 0, 0), (0, 12, 31, 23, 59)


def _bounds(p: tuple, year: int | None = None) -> tuple:
    y = p[0] if p[0] is not None else year
    lo = (y,) + tuple(p[i] if p[i] is not None else _LOW[i] for i in range(1, 5))
    hi = (y,) + tuple(p[i] if p[i] is not None else _HIGH[i] for i in range(1, 5))
    return lo, hi


def _date_cmp(a: tuple, b: tuple) -> bool | None:
    (a1, a2), (b1, b2) = a, b
    pa, pb = a1 == a2, b1 == b2
    if pa and pb:
        return _point_cmp(a1, b1)
    if not pa and not pb:
        return _point_cmp(a1, b1) and _point_cmp(a2, b2)
    (p, _), (s, e) = (a, b) if pa else (b, a)
    if _point_cmp(p, s) or _point_cmp(p, e):
        return True
    years = [x[0] for x in (p, s, e)]
    if all(y is None for y in years):
        fill = 0                                              # no year anywhere: one and the same year
    elif any(y is None for y in years):
        return None                                           # cannot be ordered
    else:
        fill = None
    (plo, phi), (slo, _), (_, ehi) = _bounds(p, fill), _bounds(s, fill), _bounds(e, fill)
    return not (phi < slo or plo > ehi)


def _shift(old: tuple, new: tuple) -> str | None:
    """One point: a month without a season on one side, a season without a month
    on the other."""
    if old[1] is not None and old[5] is None and new[1] is None and new[5]:
        months = set().union(*(SEASON_MONTHS[x] for x in new[5]))
        return "paraphrase" if old[1] in months else "conflict"
    if old[5] and old[1] is None and new[1] is not None and new[5] is None:
        return "info_loss"
    return None


def time_shift(old, new) -> str | None:
    """A date written with a month in one revision and with a season in the other
    (original -> revised): "paraphrase" (month -> a season that holds it: the
    same, no label), "conflict" (month -> a season that does not hold it),
    "info_loss" (season -> month: the month has no ground in the original), None
    (no such shift: decide compares). Points with points and intervals with
    intervals, end by end; the other parts must be compatible (another year:
    None, decide says they differ)."""
    if not old or not new or old[0] != "date" or new[0] != "date" or _date_cmp(old[1], new[1]) is False:
        return None
    (a1, a2), (b1, b2) = old[1], new[1]
    if (a1 == a2) != (b1 == b2):
        return None
    shifts = [_shift(a1, b1)] + ([_shift(a2, b2)] if a1 != a2 else [])
    for verdict in ("info_loss", "conflict"):
        if verdict in shifts:
            return verdict
    return "paraphrase" if "paraphrase" in shifts else None


def canonical_date(s) -> str | None:
    """A date in the fixed form, written one way only (two digits, a single X per
    unknown part, all three slots, seasons in time order, an interval as
    POINT/POINT): "1972-5-3-XX:XX" -> "1972-05-03-X:X X X X". None if not a date."""
    v = parse_value(s)
    if not v or v[0] != "date":
        return None
    a, b = v[1]
    return _point_form(a) if a == b else f"{_point_form(a)}/{_point_form(b)}"


# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #
# ---- a year the text does not state is not kept (applied to every extracted date) ----
# The LM fills in a year that the passage does not write ("ngày 4 tháng 3" ->
# "1972-03-04-..."): from the examples of the prompt, from what it knows of the
# event, or from another year of the passage. Code keeps a year only when one
# sentence of the passage the request saw writes it together with the date's month
# and day (when the date has them); else the year becomes X. A short year at the
# end of a range counts ("1946–47" -> 1947).
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")
_RANGE_YEAR = re.compile(r"(\d{2})(\d{2})\s*[–—-]\s*(\d{2})(?!\d)")


def _years_in(sentence: str) -> set:
    ys = {int(n) for n in re.findall(r"(?<!\d)\d{4}(?!\d)", sentence)}
    ys |= {int(c + e) for c, _, e in _RANGE_YEAR.findall(sentence)}
    return ys


def _year_stated(p: tuple, sentences: list) -> bool:
    y, mo, d = p[0], p[1], p[2]
    for sent, nums, years in sentences:
        if y in years and (mo is None or mo in nums) and (d is None or d in nums):
            return True
    return False


def ground_years(date: str | None, source: str) -> tuple[str | None, int]:
    """(the date with every year the passage does not state as X, years dropped).
    None when nothing is left of the date (it only held an invented year)."""
    v = parse_value(date)
    if not v or v[0] != "date":
        return date, 0
    sentences = []
    for sent in _SENT_SPLIT.split(source or ""):
        sentences.append((sent, {int(n) for n in re.findall(r"\d+", sent)}, _years_in(sent)))
    point = v[1][0] == v[1][1]
    out, dropped = [], 0
    for p in v[1][:1] if point else v[1]:
        if p[0] is not None and not _year_stated(p, sentences):
            p, dropped = (None, *p[1:]), dropped + 1
        out.append(p)
    a, b = (out[0], out[0]) if point else out
    if all(x is None for x in a) and all(x is None for x in b):
        return None, dropped
    if not dropped:
        return date, 0
    return (_point_form(a) if a == b else f"{_point_form(a)}/{_point_form(b)}"), dropped


_NUMBER_IN = re.compile(r"(?<![\w.,])(\d{1,3}(?:([.,])\d{3})(?:\2\d{3})*|\d+(?:[.,]\d+)?)(?![\w]|[.,]\d)")
_UNIT_WORD = re.compile(r"\w+|[^\w\s.,;:!?()\[\]{}\"'\-–—/~]", flags=re.UNICODE)   # words and symbols (%, °)
_AMBIGUOUS = re.compile(r"(\d{1,3})[.,](\d{3})")     # "1.500" / "1,500": thousands, or a decimal


def plain_number(s: str) -> str | None:
    """A number as the text writes it, in plain digits: "." or "," followed by
    groups of exactly 3 digits separates thousands ("1.200", "1,200,000"), any
    other "." or "," is the decimal mark ("2,5", "1.5"); None when not a number.
    In the 65 HKGC articles every "." or "," followed by exactly 3 digits is a
    thousands separator; a decimal has 1 or 2 digits after the mark."""
    s = str(s or "").strip()
    m = re.fullmatch(r"-?\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*", s)
    if m:
        return s.replace(m.group(1), "")
    if re.fullmatch(r"-?\d+(?:[.,]\d+)?", s):
        return s.replace(",", ".")
    return None


def _short(num: str) -> str:
    x = float(num)
    return str(int(x)) if x == int(x) else repr(x)


def _endpoint(raw: str, alt: bool = True) -> str | None:
    """One number of a quantity in plain digits; with ``alt``, a number with a
    single separator and 3 digits after it keeps its other reading after "~"
    ("1.500" -> "1500~1.5"): code decides only what holds in every reading."""
    num = plain_number(raw)
    if num is None:
        return None
    out = _short(num)
    m = _AMBIGUOUS.fullmatch(raw.strip())
    if alt and m:
        out += "~" + _short(f"{m.group(1)}.{m.group(2)}")
    return out


def _quantity(nums: list[str], unit_text: str, alt: bool) -> str | None:
    ends = [_endpoint(n, alt) for n in nums]
    if any(e is None for e in ends):
        return None
    if len(ends) == 2 and ends[0] == ends[1]:
        ends = ends[:1]
    unit = " ".join(w.casefold() for w in _UNIT_WORD.findall(unit_text))
    num = "/".join(ends)
    return f"{num}|{unit}" if unit else num


def number_value(text, alt: bool = True) -> str | None:
    """The number written in a quantity, with the rest of its text as the unit
    ("khoảng 1.200 quân" -> "1200~1.2|khoảng quân", "2,5 km" -> "2.5|km"), or two
    numbers joined by a dash as an interval ("~600-1,400" -> "600/1400"), in the
    form parse_value reads; None otherwise (then names are compared)."""
    text = str(text or "")
    found = list(_NUMBER_IN.finditer(text))
    if len(found) == 2 and re.fullmatch(r"\s*[-–—]\s*", text[found[0].end():found[1].start()]):
        rest = text[:found[0].start()] + " " + text[found[1].end():]
        return _quantity([found[0].group(1), found[1].group(1)], rest, alt)
    if len(found) != 1:
        return None
    m = found[0]
    return _quantity([m.group(1)], text[:m.start()] + " " + text[m.end():], alt)


_QUANTITY_FORM = re.compile(r"^\s*(\d[\d.,]*)\s*(?:[/–—-]\s*(\d[\d.,]*))?\s*\|(.*)$")


def quantity_form(text, alt: bool = True) -> str | None:
    """A quantity the LM wrote in the fixed form NUMBER|UNIT or NUMBER/NUMBER|UNIT,
    in one spelling: "1.200 | Quân" -> "1200~1.2|quân" ("1200|quân" without
    ``alt``: the name shown), "2,50|km" -> "2.5|km", "600/1,400|khoảng quân" ->
    "600/1400|khoảng quân". None when not in that form."""
    m = _QUANTITY_FORM.match(str(text or ""))
    if not m:
        return None
    return _quantity([n for n in (m.group(1), m.group(2)) if n], m.group(3), alt)


def strip_alt(value: str) -> str:
    """A quantity value without the other readings: "1500~1.5|km" -> "1500|km"."""
    return re.sub(r"~[^/|]*", "", str(value))


def _readings(num: str) -> list | None:
    """(low, high) readings of NUMBER[/NUMBER], each number possibly "a~b"; the
    usual reading first."""
    ends = num.split("/")
    if len(ends) > 2:
        return None
    alts = []
    for e in ends:
        xs = [x.strip() for x in e.split("~")]
        if not all(_NUM.match(x) for x in xs):
            return None
        alts.append([float(x) for x in xs])
    if len(alts) == 1:
        return [(x, x) for x in dict.fromkeys(alts[0])]        # a point: each reading on its own
    return list(dict.fromkeys(itertools.product(alts[0], alts[1])))


def _num_cmp(a: tuple, b: tuple) -> bool:
    (a1, a2), (b1, b2) = a, b
    if a1 == a2 and b1 == b2:
        return a1 == b1
    if a1 != a2 and b1 != b2:
        return a == b
    p, (lo, hi) = (a1, b) if a1 == a2 else (b1, a)
    return min(lo, hi) <= p <= max(lo, hi)


# --------------------------------------------------------------------------- #
# parsing and comparison
# --------------------------------------------------------------------------- #
def parse_value(v) -> tuple | None:
    """("date", (start, end)) with each point (Y, M, D, h, m, season, part, mod),
    None for unknown parts (a point: start == end); ("duration", (months, days,
    seconds)); ("number", readings, unit or None) with readings a list of (low,
    high), the usual one first; or None (not a typed value)."""
    if v is None:
        return None
    s = str(v).strip().upper()
    if not s or s == "NULL":
        return None
    d = _date(s)
    if d:
        return "date", d
    m = _DUR.match(s)
    if m and s not in ("P", "PT") and not s.endswith("T"):
        y, mo, w, dd, h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return "duration", (y * 12 + mo, w * 7 + dd, h * 3600 + mi * 60 + sec)
    num, _, unit = s.partition("|")
    rs = _readings(num.strip())
    if rs:
        return "number", rs, (" ".join(unit.split()) or None)
    return None


def entity_value(name, typ: str | None) -> str | None:
    """The typed value of an entity, found by code (the LM writes no value): a date
    in the fixed form, or the number(s) and unit of a QUANTITY entity: from the
    fixed form the prompt asks for, else read from the text by number_value."""
    d = canonical_date(name)
    if d:
        return d
    if str(typ or "").upper() != "QUANTITY":
        return None
    return quantity_form(name) or number_value(name)


def date_value(obj) -> str | None:
    """The object itself when it is a date (dates are written in the object, not in
    "value"), in its canonical form."""
    return canonical_date(obj)


def _units_differ(a: tuple, b: tuple) -> bool:
    return bool(a[2] and b[2] and a[2] != b[2])


def decide(a: tuple | None, b: tuple | None) -> bool | None:
    """Can code tell whether two typed values say the same? True (compatible),
    False (they differ), None (code cannot tell: a value is missing, the kinds
    differ, two quantities have different units ("3 ngày" / "3 tháng", "1.200
    quân" / "1.200 lính"), equal only in the other reading of an ambiguous
    number, or a point and an interval without years)."""
    if a is None or b is None or a[0] != b[0]:
        return None
    if a[0] == "number":
        if _units_differ(a, b):
            return None
        if _num_cmp(a[1][0], b[1][0]):
            return True
        if any(_num_cmp(x, y) for x in a[1] for y in b[1]):
            return None
        return False
    if a[0] == "date":
        return _date_cmp(a[1], b[1])
    return a[1] == b[1]


def compatible(a: tuple | None, b: tuple | None) -> bool:
    """Same kind and possibly the same value (dates: decide is True; numbers: equal
    in some reading, with the same unit when both write one)."""
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == "number":
        return not _units_differ(a, b) and any(_num_cmp(x, y) for x in a[1] for y in b[1])
    if a[0] == "date":
        return _date_cmp(a[1], b[1]) is True
    return a[1] == b[1]
