"""
Fact extraction (the old KGC representation, kgc/prompts.py EXTRACT_PROMPT) as
the input of the MiniRAG-style graph (kgc/minirag.py EntityGraph).

The small LM lists atomic facts as JSON, one call per chunk:
  {"subject", "relation", "object", "value", "type", "time", "evidence"}
Code turns each fact into graph records:
  subject  -> entity node, no type of its own (typed by the votes it gets as the
              object of other facts, in the edit and in the article's KG)
  object   -> entity node of the fact's type, with its typed value
  relation -> edge subject -- object (description = relation, evidence kept)
  time     -> when it is not the object itself, a time node linked to the
              subject by the same relation
Everything after this (MiniRAG merge, section nodes, aliases, graph diff) is
unchanged.
"""
from __future__ import annotations

import json
import re

from common.llm_json import parse_json_object
from .prompts import EXTRACT_PROMPT, FACT_TYPES, INFOBOX_CONTEXT, VALUE_RULES, type_definitions
from .values import parse_value

UNIT_KIND = "part of a section (text, and tables in markdown)"


def build_prompt(title: str, section: str, text: str, context: str | None = None) -> str:
    """The old KGC prompt; with ``context`` (the infobox of the revision) placed
    before the unit, as context only: facts come from the unit."""
    prompt = EXTRACT_PROMPT.format(title=title, section=section, kind=UNIT_KIND, text=text,
                                   types=type_definitions(), value_rules=VALUE_RULES)
    if context:
        prompt = prompt.replace('Unit:\n"""', INFOBOX_CONTEXT.format(context=context) + 'Unit:\n"""', 1)
    return prompt


def _null(v) -> str | None:
    s = str(v).strip() if v is not None else ""
    return None if s.lower() in ("", "null", "none") else s


def _fact(f) -> dict | None:
    if not isinstance(f, dict):
        return None
    subj, obj = _null(f.get("subject")), _null(f.get("object"))
    if not subj or not obj:
        return None
    ftype = str(f.get("type") or "OTHER").strip().upper()
    return {"subject": subj, "relation": _null(f.get("relation")) or "", "object": obj,
            "value": _null(f.get("value")), "type": ftype if ftype in FACT_TYPES else "OTHER",
            "time": _null(f.get("time")), "evidence": _null(f.get("evidence")) or ""}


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


def parse_facts(response: str) -> tuple[list[dict], bool]:
    """(facts, salvaged): salvaged is True when the JSON did not parse whole and
    the complete facts were recovered one by one."""
    text = re.sub(r"<think>.*?</think>", "", response or "", flags=re.DOTALL)
    obj = parse_json_object(text)
    if isinstance(obj, dict) and isinstance(obj.get("facts"), list):
        raw, salvaged = obj["facts"], False
    else:
        raw, salvaged = _salvage(text), True
    seen, facts = set(), []
    for f in map(_fact, raw):
        if f is None:
            continue
        k = (f["subject"], f["relation"], f["object"], f["time"])
        if k not in seen:                  # repeated facts (a looping model) count once
            seen.add(k)
            facts.append(f)
    return facts, salvaged


def facts_to_records(facts: list[dict]) -> tuple[list[dict], list[dict]]:
    """(entities, relationships) for EntityGraph.add."""
    ents, rels = [], []
    for f in facts:
        ents.append({"name": f["subject"], "type": None, "description": "", "value": None})
        ents.append({"name": f["object"], "type": f["type"].lower(), "description": "", "value": f["value"]})
        rels.append({"source": f["subject"], "target": f["object"], "description": f["relation"],
                     "keywords": "", "evidence": f["evidence"]})
        t = f["time"]
        if t and parse_value(t) and parse_value(t) != parse_value(f["value"]):
            ents.append({"name": t, "type": "time", "description": "", "value": t})
            rels.append({"source": f["subject"], "target": t, "description": f["relation"],
                         "keywords": "", "evidence": f["evidence"]})
    return ents, rels


def parse_response(response: str) -> tuple[list[dict], list[dict], bool]:
    facts, salvaged = parse_facts(response)
    return (*facts_to_records(facts), salvaged)
