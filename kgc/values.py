"""
Typed values of facts. The extraction prompts ask the LLM to write the value
of a date, a time of day, a duration or a number in one fixed, language-
independent form; this module only parses that form and compares values.

  date / time of day   YYYY-MM-DD-hh:mm, unknown parts as X (the form the
                       prompts ask for, in the object and in time:
                       "1907-X-X-X:X", "1907-12-X-X:X", "1907-12-12-17:20");
                       also YYYY-MM-DD[ hh:mm] ("1968-07-15", "XXXX-07-15").
                       Then two slots: the season (one, or two adjacent ones
                       for a transition) and the part of the day, X when the
                       text does not state it: "1907-X-X-X:X AUTUMN-WINTER X",
                       "1907-12-12-X:X X NIGHT", "X-X-X-X:X SPRING X".
  duration             ISO 8601 ("P170D", "P3M", "PT45M", "PT1H")
  number               plain decimal ("1500", "2.5"), with the rest of the
                       quantity's text as its unit ("1200|KHOẢNG QUÂN")

Two dates are compatible when every part both give is equal (one may be more
specific): a season is compatible with the same season or a transition that
contains it ("AUTUMN" / "AUTUMN-WINTER"), not with another one; a part of the
day only with the same part. A season is not compared with a month, nor a part
of the day with an hour (the text may count them differently): unknown. Durations are compared after the exact ISO unit relations only
(1 W = 7 D, 1 Y = 12 M, 1 H = 60 min, 1 min = 60 s); months and days are not
converted into each other.
"""
from __future__ import annotations

import re

_DATE = re.compile(r"^([0-9X]{4})-([0-9X]{2})-([0-9X]{2})(?:[ T]([0-9X]{2}):([0-9X]{2}))?$")
_DUR = re.compile(r"^P(?:(\d+(?:\.\d+)?)Y)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)W)?(?:(\d+(?:\.\d+)?)D)?"
                  r"(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?$")
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_PART = r"(X+|\d{1,2})"
_DATE_FORM = re.compile(r"^(X+|\d{1,4})-" + _PART + "-" + _PART + "-" + _PART + ":" + _PART + "$")
SEASONS = ("SPRING", "SUMMER", "AUTUMN", "WINTER")          # in the order of the year
DAY_PARTS = ("MORNING", "NOON", "AFTERNOON", "EVENING", "NIGHT")
_TAGS = re.compile(r"\s+(X+|" + "|".join(SEASONS + DAY_PARTS) + r")(?:\s*-\s*(" + "|".join(SEASONS) + r"))?\s*$")


def _split_tags(s: str) -> tuple[str, tuple | None, str | None]:
    """"1950-X-X-X:X AUTUMN-WINTER X" -> ("1950-X-X-X:X", ("AUTUMN", "WINTER"), None).
    The season and part-of-day slots follow the date; X = not stated (a missing slot
    is read the same way). Two seasons must be adjacent (a transition); otherwise
    no season."""
    season, part, n_x = None, None, 0
    s = " " + s
    while True:
        m = _TAGS.search(s)
        if not m:
            break
        a, b = m.group(1), m.group(2)
        if set(a) == {"X"} and b is None and n_x < 2:
            n_x += 1                                          # an empty slot
        elif a in DAY_PARTS and b is None and part is None:
            part = a
        elif a in SEASONS and season is None:
            names = {a} | ({b} if b else set())
            i = sorted(SEASONS.index(x) for x in names)
            if len(i) == 1 or (i[1] - i[0]) in (1, 3):            # adjacent, WINTER-SPRING included
                season = tuple(x for x in SEASONS if x in names)
        else:
            break
        s = s[:m.start()]
    return s.strip(), season, part


def parse_value(v) -> tuple | None:
    """("date", (Y, M, D, h, m, season, part of day)) with None for unknown parts, ("duration",
    (months, days, seconds)), ("number", float, unit or None), or None (not a typed value)."""
    if v is None:
        return None
    s = str(v).strip().upper()
    if not s or s == "NULL":
        return None
    base, season, part = _split_tags(s)
    m = _DATE_FORM.match(base) or _DATE.match(base)
    if not m and " " in base:
        # a slot the form does not know ("1950-X-X-X:X AUTUMN thu"): only that slot is X
        words = base.split()
        for n in (2, 1):
            head = " ".join(words[:n])
            if len(words) > n and (_DATE_FORM.match(head) or _DATE.match(head)):
                known = [w for w in s.split()[n:] if _TAGS.fullmatch(" " + w)]
                base, season, part = _split_tags(" ".join([head] + known))
                m = _DATE_FORM.match(base) or _DATE.match(base)
                break
    if m or (not base and (season or part)):
        parts = tuple(None if (p is None or "X" in p) else int(p) for p in m.groups()) if m else (None,) * 5
        parts = parts + (season, part)
        return ("date", parts) if any(p is not None for p in parts) else None
    m = _DUR.match(s)
    if m and s not in ("P", "PT") and not s.endswith("T"):
        y, mo, w, d, h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return "duration", (y * 12 + mo, w * 7 + d, h * 3600 + mi * 60 + sec)
    num, _, unit = s.partition("|")
    if _NUM.match(num.strip()):
        return "number", float(num.strip()), (" ".join(unit.split()) or None)
    return None


def canonical_date(s) -> str | None:
    """A date in the fixed form, rewritten one way only (two digits, a single X per
    unknown part, both slots written): "1972-5-3-XX:XX" -> "1972-05-03-X:X X X".
    None if not a date."""
    v = parse_value(s)
    if not v or v[0] != "date":
        return None
    y, mo, d, h, mi, season, part = v[1]
    two = lambda p: "X" if p is None else f"{p:02d}"
    return (f"{'X' if y is None else y}-{two(mo)}-{two(d)}-{two(h)}:{two(mi)} "
            f"{'-'.join(season) if season else 'X'} {part or 'X'}")


_NUMBER_IN = re.compile(r"(?<![\w.,])(\d{1,3}(?:([.,])\d{3})(?:\2\d{3})*|\d+(?:[.,]\d+)?)(?![\w]|[.,]\d)")


_UNIT_WORD = re.compile(r"\w+|[^\w\s.,;:!?()\[\]{}\"'\-–—/]", flags=re.UNICODE)   # words and symbols (%, °), no punctuation


def number_value(text) -> str | None:
    """The one number written in a quantity with the rest of its text as the unit
    ("khoảng 1.200 quân" -> "1200|khoảng quân", "2,5 km" -> "2.5|km", "1,500
    troops" -> "1500|troops"), in the form parse_value reads; None when the text
    holds no number or more than one (then names are compared). The unit is not
    interpreted: two quantities are compared by code only when their units are
    written the same (kgc/values.py decide)."""
    text = str(text or "")
    found = list(_NUMBER_IN.finditer(text))
    if len(found) != 1:
        return None
    m = found[0]
    s, sep = m.group(1), m.group(2)
    num = s.replace(sep, "") if sep else s.replace(",", ".")     # 1.200 / 1,500: thousands; 2,5: decimal
    unit = " ".join(w.casefold() for w in _UNIT_WORD.findall(text[:m.start()] + " " + text[m.end():]))
    return f"{num}|{unit}" if unit else num


def entity_value(name, typ: str | None) -> str | None:
    """The typed value of an entity, found by code (the LM writes no value): a date
    in the fixed form, or the number of a QUANTITY entity."""
    d = canonical_date(name)
    if d:
        return d
    return number_value(name) if str(typ or "").upper() == "QUANTITY" else None


def date_value(obj) -> str | None:
    """The object itself when it is a date (dates are written in the object, not in
    "value"), in its canonical form."""
    return canonical_date(obj)


def decide(a: tuple | None, b: tuple | None) -> bool | None:
    """Can code tell whether two typed values say the same? True (compatible),
    False (they differ), None (code cannot tell: a value is missing, the kinds
    differ, or two quantities are written with different units: "3 ngày" /
    "3 tháng", "1.200 quân" / "1.200 lính")."""
    if a is None or b is None or a[0] != b[0]:
        return None
    if a[0] == "number" and a[2] and b[2] and a[2] != b[2]:
        return None
    return compatible(a, b)


def compatible(a: tuple | None, b: tuple | None) -> bool:
    """Same kind and the same value (dates: every part both give is equal; numbers:
    the same number, and the same unit when both write one)."""
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == "number":
        return a[1] == b[1] and (not a[2] or not b[2] or a[2] == b[2])
    if a[0] == "date":
        *na, sa, pa = a[1]
        *nb, sb, pb = b[1]
        return (all(x is None or y is None or x == y for x, y in zip(na, nb))
                and (sa is None or sb is None or set(sa) <= set(sb) or set(sb) <= set(sa))
                and (pa is None or pb is None or pa == pb))
    return a[1] == b[1]
