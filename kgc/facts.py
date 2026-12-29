"""
Fact extraction (the old KGC representation, kgc/prompts.py EXTRACT_PROMPT) as
the input of the MiniRAG-style graph (kgc/minirag.py EntityGraph).

The small LM lists atomic facts as JSON, one call per chunk, five fields:
  {"subject", "subject_type", "relation", "object", "object_type"}
relation in English, subject / object in the text's language, a date in the fixed
form YYYY-MM-DD-hh:mm. No "evidence", "value" or "time": they cost output tokens.
Code finds what they gave: the typed value of an entity (kgc/values.py
entity_value: a date in the fixed form, the number of a QUANTITY) and the sentence
of a statement in the hunk (kgc/graphdiff.py).
Code turns each fact into graph records:
  subject  -> entity node of subject_type, with its value
  object   -> entity node of object_type, with its value
  relation -> edge subject -- object (description = relation)
Everything after this (MiniRAG merge, section nodes, aliases, graph diff) is
unchanged.
"""
from __future__ import annotations

import json
import re

from common.llm_json import parse_json_object
from .prompts import DATE_RULE, EXTRACT_PROMPT, FACT_TYPES, INFOBOX_CONTEXT, type_definitions
from .values import canonical_date, entity_value

UNIT_KIND = "part of a section (text, and tables in markdown)"


def build_prompt(title: str, section: str, text: str, context: str | None = None) -> str:
    """The old KGC prompt; with ``context`` (the infobox of the revision) placed
    before the unit, as context only: facts come from the unit."""
    prompt = EXTRACT_PROMPT.format(title=title, section=section, kind=UNIT_KIND, text=text,
                                   types=type_definitions(), date_rule=DATE_RULE)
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
    def typ(key):
        t = str(f.get(key) or "OTHER").strip().upper()
        return t if t in FACT_TYPES else "OTHER"
    subj, obj = canonical_date(subj) or subj, canonical_date(obj) or obj   # one spelling per date: one node
    st, ot = typ("subject_type"), typ("object_type")
    return {"subject": subj, "subject_type": st, "relation": _null(f.get("relation")) or "", "object": obj,
            "object_type": ot,
            # found by code, not written by the LM: a date in the fixed form, the number of a quantity
            "subject_value": entity_value(subj, st), "object_value": entity_value(obj, ot)}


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
        k = (f["subject"], f["relation"], f["object"])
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
        rels.append({"source": f["subject"], "target": f["object"], "description": f["relation"], "keywords": ""})
    return ents, rels


def parse_response(response: str) -> tuple[list[dict], list[dict], bool]:
    facts, salvaged = parse_facts(response)
    return (*facts_to_records(facts), salvaged)
