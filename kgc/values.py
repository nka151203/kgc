"""
Typed literal values for the KG: dates and numbers are rewritten into
canonical tokens, so that the same value written two ways is one value.

  "15 tháng 7 năm 1968", "15/7/1968", "ngày 15-7-1968"  -> dt_1968_07_15
  "tháng 7/1968", "7/1968"                              -> dt_1968_07_xx
  "15 tháng 7"                                          -> dt_xxxx_07_15
  "năm 1968", "1968"                                    -> dt_1968_xx_xx
  "1.500", "1500"                                       -> nm_1500
  "1,5 vạn", "15 nghìn", "15.000"                       -> nm_15000
  "170 ngày đêm", "17h", "45 phút"                       -> du_170_ngày_đêm, du_17_h, du_45_phút

Two date tokens are *compatible* when every part they both give is equal
("năm 1968" vs "tháng 7 năm 1968": more / less specific, not a conflict).
"""
from __future__ import annotations

import re

from .graph import _CITE

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SEP = r"\s*[/.\-]\s*"
_DATE_PATTERNS = [   # (regex, (year group, month group, day group)), most specific first
    (re.compile(rf"(?:ngày\s+)?(\d{{1,2}})\s*(?:tháng\s*|{_SEP})(\d{{1,2}})\s*(?:,?\s*năm\s*|{_SEP})(\d{{4}})\b"), (3, 2, 1)),
    (re.compile(rf"tháng\s*(\d{{1,2}})\s*(?:,?\s*năm\s*|{_SEP})(\d{{4}})\b"), (2, 1, None)),
    (re.compile(r"(?:ngày\s+)?(\d{1,2})\s*tháng\s*(\d{1,2})\b"), (None, 2, 1)),
    (re.compile(r"\b(\d{1,2})/(\d{4})\b"), (2, 1, None)),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})\b"), (None, 2, 1)),
    (re.compile(r"tháng\s*(\d{1,2})\b"), (None, 1, None)),
    (re.compile(r"năm\s*(\d{4})\b"), (1, None, None)),
    (re.compile(r"(?<![\d.,])\b(1[5-9]\d\d|20[0-4]\d)\b(?![.,]\d)"), (1, None, None)),
]
# a number before a time unit is a duration (HKGC: TIME = date, period or duration)
_DURATION = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(ngày đêm|ngày|đêm|giờ|h|tiếng|phút|tuần|tháng|năm|thế kỷ)\b")
_CLOCK = re.compile(r"(?<![\w.,])(\d{1,2})\s*(?::|h|giờ)\s*(\d{2})\b(?:\s*giờ\b)?")   # 16:00, 16h30, 16 giờ 00
_UNIT = {"h": "giờ", "tiếng": "giờ"}
_MULT = {"trăm": 100, "nghìn": 1_000, "ngàn": 1_000, "vạn": 10_000, "triệu": 1_000_000, "tỷ": 1_000_000_000,
         "tỉ": 1_000_000_000}
_NUMBER = re.compile(r"(?<![\w])(\d+(?:[.,]\d+)*)(?:\s*(trăm|nghìn|ngàn|vạn|triệu|tỷ|tỉ)\b)?")


def _date_token(y, m, d) -> str | None:
    try:
        m_i, d_i = (int(m) if m else None), (int(d) if d else None)
    except ValueError:
        return None
    if (m_i is not None and not 1 <= m_i <= 12) or (d_i is not None and not 1 <= d_i <= 31):
        return None
    month = f"{m_i:02d}" if m_i else "xx"
    day = f"{d_i:02d}" if d_i else "xx"
    return f" dt_{y or 'xxxx'}_{month}_{day} "


def _number_value(digits: str, mult: str | None) -> str:
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", digits):          # 1.000 / 15.000.000: thousands separators
        value = float(re.sub(r"[.,]", "", digits))
    elif re.fullmatch(r"\d+[.,]\d+", digits):                    # 1,5 / 2.5: decimal
        value = float(digits.replace(",", "."))
    elif re.fullmatch(r"\d+", digits):
        value = float(digits)
    else:                                                       # 1.2.3 (a list / an id): keep the digits
        return " " + " ".join(f"nm_{x}" for x in re.split(r"[.,]", digits)) + " "
    value *= _MULT.get(mult or "", 1)
    shown = str(int(value)) if value == int(value) else str(value).replace(".", "p")   # survives punctuation removal
    return f" nm_{shown} "


def canon(text: str) -> str:
    """Lower-cased text with citation markers dropped, dates and numbers as tokens."""
    text = _CITE.sub(" ", text or "").casefold()
    for rx, (gy, gm, gd) in _DATE_PATTERNS:
        def repl(m):
            tok = _date_token(m.group(gy) if gy else None, m.group(gm) if gm else None, m.group(gd) if gd else None)
            return tok if tok else m.group(0)
        text = rx.sub(repl, text)
    text = _CLOCK.sub(lambda m: f" du_{int(m.group(1))}_giờ{'' if m.group(2) == '00' else '_' + m.group(2)} ", text)
    text = _DURATION.sub(lambda m: f" du_{m.group(1).replace(',', 'p').replace('.', 'p')}_"
                                   f"{_UNIT.get(m.group(2), m.group(2)).replace(' ', '_')} ", text)
    text = _NUMBER.sub(lambda m: _number_value(m.group(1), m.group(2)), text)
    text = _PUNCT.sub(" ", text)          # "_" is a word character: the tokens survive
    return re.sub(r"\s+", " ", text).strip()


def ctokens(text: str) -> list[str]:
    return canon(text).split()


def is_date(tok: str) -> bool:
    return tok.startswith("dt_")


def is_number(tok: str) -> bool:
    return tok.startswith("nm_")


def is_duration(tok: str) -> bool:
    return tok.startswith("du_")


def is_typed(tok: str) -> bool:
    return tok[:3] in ("dt_", "nm_", "du_")


def tok_eq(a: str, b: str) -> bool:
    """Equal tokens, or compatible dates (every part both give is equal)."""
    if a == b:
        return True
    if is_date(a) and is_date(b):
        return all(x == y or "x" in x or "x" in y for x, y in zip(a[3:].split("_"), b[3:].split("_")))
    return False


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(all(tok_eq(x, y) for x, y in zip(seq[i:i + n], sub)) for i in range(len(seq) - n + 1))


def values_differ(a: str, b: str) -> bool:
    """Like graph.strings_differ, on canonical tokens: equal or more / less
    specific (one a contiguous token sequence of the other) is not a change."""
    ta, tb = ctokens(a), ctokens(b)
    if not ta or not tb:
        return False
    if len(ta) == len(tb) and all(tok_eq(x, y) for x, y in zip(ta, tb)):
        return False
    if _contains(ta, tb) or _contains(tb, ta):
        # more / less specific is no change, unless what is added or dropped is
        # a date, a duration or a number (a new fact, not more wording)
        longer, shorter = (ta, tb) if len(ta) >= len(tb) else (tb, ta)
        extra = list(longer)
        for t in shorter:
            for k, x in enumerate(extra):
                if tok_eq(x, t):
                    del extra[k]
                    break
        return any(map(is_typed, extra))
    return True


def contains_value(text: str, value: str) -> bool:
    """``value`` is stated in ``text`` (canonical, date-compatible)."""
    return _contains(ctokens(text), ctokens(value))
