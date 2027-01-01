"""
Fact extraction (the old KGC representation, kgc/extraction/prompts.py EXTRACT_PROMPT) as
the input of the MiniRAG-style graph (kgc/graph/entity_graph.py EntityGraph).

The small LM lists atomic facts as JSON, one call per chunk, seven fields:
  {"subject", "subject_type", "relation", "object", "object_type", "time", "location"}
relation in English, subject / object in the text's language, a date in the fixed
form YYYY-MM-DD-hh:mm SEASON PART MOD (an interval START/END), a quantity in the
fixed form NUMBER|UNIT (a range LOW/HIGH|UNIT). time / location = when and where
the action of the relation took place (qualifiers of the relation), "X" when not
stated. No "evidence" or "value": they cost output tokens.
Code finds what they gave: the typed value of an entity (kgc/graph/values.py
entity_value: a date in the fixed form, the number of a QUANTITY) and the sentence
of a statement in the hunk (kgc/ablations/rules/graphdiff.py).
Code turns each fact into graph records:
  subject  -> entity node of subject_type, with its value
  object   -> entity node of object_type, with its value
  relation -> edge subject -- object (description = relation)
  time     -> TIME node with its value, a qualifier of that statement
  location -> LOCATION node, a qualifier of that statement
Everything after this (MiniRAG merge, section nodes, aliases, graph diff) is
unchanged.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from common.llm_json import parse_json_object
from kgc.extraction.prompts import FORM_RULES, EXTRACT_PROMPT, FACT_TYPES, type_definitions
from kgc.graph.values import canonical_date, entity_value, ground_years, quantity_form

UNIT_KIND = "part of a section (text, and tables in markdown)"


def build_prompt(title: str, section: str, text: str) -> str:
    """The old KGC prompt for one unit of text."""
    return EXTRACT_PROMPT.format(title=title, section=section, kind=UNIT_KIND, text=text,
                                 types=type_definitions(short=True), date_rule=FORM_RULES)


def _null(v) -> str | None:
    s = str(v).strip() if v is not None else ""
    return None if s.lower() in ("", "null", "none") else s


def _qualifier(v) -> str | None:
    """A time or location field: None when the LM wrote "X" (not stated)."""
    s = _null(v)
    return None if s is None or set(s.upper()) <= {"X", " ", "-"} else s


_PLACEHOLDERS = {"true", "false", "n/a", "na", "unknown"}


def _entity(v) -> str | None:
    """A subject or object: None when the LM wrote no entity but a placeholder ("X", "-", "TRUE", "unknown")."""
    s = _qualifier(v)
    return None if s is None or s.lower() in _PLACEHOLDERS else s


# years the passage does not state, set to X (kgc/graph/values.py ground_years); read by kgc/run.py
YEAR_STATS = Counter()


def _ground(date: str | None, source: str | None) -> str | None:
    if source is None or date is None:
        return date
    out, n = ground_years(date, source)
    YEAR_STATS["dates"] += 1
    YEAR_STATS["years_dropped"] += n
    YEAR_STATS["dates_with_year_dropped"] += bool(n)
    YEAR_STATS["dates_emptied"] += out is None
    return out


def _fact(f, source: str | None = None) -> dict | None:
    """One fact of the LM. ``source``: the passage the request saw (changed and
    context sentences); a year of a date it does not state becomes X, and a fact
    whose subject or object was only an invented year is dropped."""
    if not isinstance(f, dict):
        return None
    subj, obj = _entity(f.get("subject")), _entity(f.get("object"))
    if not subj or not obj:
        return None
    def typ(key):
        t = str(f.get(key) or "OTHER").strip().upper()
        return t if t in FACT_TYPES else "OTHER"
    subj, obj = canonical_date(subj) or subj, canonical_date(obj) or obj   # one spelling per date: one node
    if canonical_date(subj):
        subj = _ground(subj, source)
    if canonical_date(obj):
        obj = _ground(obj, source)
    if not subj or not obj:
        return None
    st, ot = typ("subject_type"), typ("object_type")
    # one spelling per quantity written in the fixed form NUMBER|UNIT ("1.200| Quân" -> "1200|quân");
    # the value keeps the other reading of an ambiguous number, the name does not
    sv, ov = entity_value(subj, st), entity_value(obj, ot)
    subj = (quantity_form(subj, alt=False) or subj) if st == "QUANTITY" else subj
    obj = (quantity_form(obj, alt=False) or obj) if ot == "QUANTITY" else obj
    time, loc = _qualifier(f.get("time")), _qualifier(f.get("location"))
    time = canonical_date(time) or time
    if canonical_date(time):
        time = _ground(time, source)
    return {"subject": subj, "subject_type": st, "relation": _null(f.get("relation")) or "", "object": obj,
            "object_type": ot, "time": time, "location": loc,
            # found by code, not written by the LM: a date in the fixed form, the number of a quantity
            "subject_value": sv, "object_value": ov, "time_value": canonical_date(time)}


def _salvage(text: str) -> list:
    """Complete fact objects of a response cut off by max_tokens (the JSON as a
    whole does not parse): every balanced {...} that holds a subject."""
    out, start = [], text.find("{", text.find("[") + 1 if "[" in text else 0)
    while start != -1:
        depth, in_str, esc, end = 0, False, False, None
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            break
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict) and "subject" in obj:
                out.append(obj)
        except Exception:
            pass
        start = text.find("{", end + 1)
    return out


def parse_facts(response: str, source: str | None = None) -> tuple[list[dict], bool]:
    """(facts, salvaged): salvaged is True when the JSON did not parse whole and
    the complete facts were recovered one by one. ``source``: the passage the
    request saw (years it does not state are dropped)."""
    text = re.sub(r"<think>.*?</think>", "", response or "", flags=re.DOTALL)
    obj = parse_json_object(text)
    if isinstance(obj, dict) and isinstance(obj.get("facts"), list):
        raw, salvaged = obj["facts"], False
    else:
        raw, salvaged = _salvage(text), True
    seen, facts = set(), []
    for f in (_fact(x, source) for x in raw):
        if f is None:
            continue
        k = (f["subject"], f["relation"], f["object"], f["time"], f["location"])
        if k not in seen:                  # repeated facts (a looping model) count once
            seen.add(k)
            facts.append(f)
    return facts, salvaged


def facts_to_records(facts: list[dict]) -> tuple[list[dict], list[dict]]:
    """(entities, relationships) for EntityGraph.add."""
    ents, rels = [], []
    for f in facts:
        ents.append({"name": f["subject"], "type": f["subject_type"].lower(), "description": "",
                     "value": f["subject_value"]})
        ents.append({"name": f["object"], "type": f["object_type"].lower(), "description": "",
                     "value": f["object_value"]})
        if f.get("time"):
            ents.append({"name": f["time"], "type": "time", "description": "", "value": f.get("time_value")})
        if f.get("location"):
            ents.append({"name": f["location"], "type": "location", "description": "", "value": None})
        rels.append({"source": f["subject"], "target": f["object"], "description": f["relation"], "keywords": "",
                     "time": f.get("time"), "location": f.get("location")})
    return ents, rels


def parse_response(response: str, source: str | None = None) -> tuple[list[dict], list[dict], bool]:
    facts, salvaged = parse_facts(response, source)
    return (*facts_to_records(facts), salvaged)
