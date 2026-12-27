"""
Typed values of facts. The extraction prompts ask the LLM to write the value
of a date, a time of day, a duration or a number in one fixed, language-
independent form; this module only parses that form and compares values.

  date / time of day   YYYY-MM-DD, optionally " hh:mm"; unknown parts as X
                       ("1968-07-15", "XXXX-07-15", "1968-XX-XX", "XXXX-XX-XX 17:00")
  duration             ISO 8601 ("P170D", "P3M", "PT45M", "PT1H")
  number               plain decimal ("1500", "2.5")

Two dates are compatible when every part both give is equal (one may be more
specific). Durations are compared after the exact ISO unit relations only
(1 W = 7 D, 1 Y = 12 M, 1 H = 60 min, 1 min = 60 s); months and days are not
converted into each other.
"""
from __future__ import annotations

import re

_DATE = re.compile(r"^([0-9X]{4})-([0-9X]{2})-([0-9X]{2})(?:[ T]([0-9X]{2}):([0-9X]{2}))?$")
_DUR = re.compile(r"^P(?:(\d+(?:\.\d+)?)Y)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)W)?(?:(\d+(?:\.\d+)?)D)?"
                  r"(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?$")
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")


def parse_value(v) -> tuple | None:
    """("date", (Y, M, D, h, m)) with None for unknown parts, ("duration",
    (months, days, seconds)), ("number", float), or None (not a typed value)."""
    if v is None:
        return None
    s = str(v).strip().upper()
    if not s or s == "NULL":
        return None
    m = _DATE.match(s)
    if m:
        parts = tuple(None if (p is None or "X" in p) else int(p) for p in m.groups())
        return ("date", parts) if any(p is not None for p in parts) else None
    m = _DUR.match(s)
    if m and s not in ("P", "PT") and not s.endswith("T"):
        y, mo, w, d, h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return "duration", (y * 12 + mo, w * 7 + d, h * 3600 + mi * 60 + sec)
    if _NUM.match(s):
        return "number", float(s)
    return None


def compatible(a: tuple | None, b: tuple | None) -> bool:
    """Same kind and the same value (dates: every part both give is equal)."""
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == "date":
        return all(x is None or y is None or x == y for x, y in zip(a[1], b[1]))
    return a[1] == b[1]
