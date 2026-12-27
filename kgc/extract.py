"""Fact extraction: one LLM call per extraction unit (paragraph or table)."""
from __future__ import annotations

from common.llm_json import parse_json_object
from .prompts import EXTRACT_PROMPT, FACT_TYPES, VALUE_RULES, type_definitions


def build_extract_prompt(title: str, unit: dict) -> str:
    return EXTRACT_PROMPT.format(title=title, section=unit["section"], kind=unit["kind"], text=unit["text"],
                                 types=type_definitions(), value_rules=VALUE_RULES)


def parse_facts(response: str, unit: dict) -> list[dict] | None:
    """Validate the model's facts; returns None if the response is not usable JSON."""
    obj = parse_json_object(response)
    if not isinstance(obj, dict) or not isinstance(obj.get("facts"), list):
        return None
    facts = []
    for f in obj["facts"]:
        if not isinstance(f, dict):
            continue
        subj, obj_ = str(f.get("subject") or "").strip(), str(f.get("object") or "").strip()
        if not subj or not obj_:
            continue
        ftype = str(f.get("type") or "OTHER").strip().upper()
        facts.append({
            "subject": subj,
            "relation": str(f.get("relation") or "").strip(),
            "object": obj_,
            "value": (str(f["value"]).strip() if f.get("value") not in (None, "", "null") else None),
            "type": ftype if ftype in FACT_TYPES else "OTHER",
            "time": (str(f["time"]).strip() if f.get("time") not in (None, "", "null") else None),
            "evidence": str(f.get("evidence") or "").strip(),
            "loc": unit["loc"],
            "para_idx": unit["para_idx"],
            "kind": unit["kind"],
            "section": unit["section"],
        })
    return facts
