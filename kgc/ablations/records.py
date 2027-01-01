"""
MiniRAG records (--extract records, ablation; https://github.com/HKUDS/MiniRAG, minirag/prompt.py
and minirag/operate.py): one call per chunk, the model lists entities and relationships as
delimited records (not JSON), so a broken record is skipped and the rest is kept (MiniRAG's
_handle_single_entity_extraction / _handle_single_relationship_extraction):
    ("entity"<|>name<|>type<|>description<|>value)
    ("relationship"<|>source<|>target<|>description<|>keywords)
Entity types are the label categories of the taxonomy (+ other); "value" is our addition:
dates, durations and numbers in the typed form of kgc/graph/values.py. The records feed the
same graph as facts (kgc/graph/entity_graph.py EntityGraph).
"""
from __future__ import annotations

import re

from kgc.graph.entity_graph import ENTITY_TYPES


TUPLE, RECORD, COMPLETE = "<|>", "##", "<|COMPLETE|>"

EXTRACT_PROMPT = """-Goal-
Given a text from the Wikipedia article "{title}" (section "{section}") and a list of entity types, identify all entities of those types in the text and all relationships among the identified entities.

-Entity types-
A detail has type T when changing it would be a T_CONFLICT:
{types}
  other = anything else.

-Steps-
1. Identify all entities. For each entity extract:
- entity_name: the name exactly as written in the text, in the language of the text. Dates, durations and numbers are entities too (types time and quantity), named as written.
- entity_type: one of [{entity_types}]
- entity_description: a short description of the entity in this text (one clause)
- entity_value: {value_rule}
Format each entity as ("entity"{t}<entity_name>{t}<entity_type>{t}<entity_description>{t}<entity_value>)

2. From the entities of step 1, identify all pairs (source_entity, target_entity) that are *clearly related* in the text. For each pair extract:
- source_entity, target_entity: names as in step 1
- relationship_description: what the text says relates them (one clause)
- relationship_keywords: one or more key words for the nature of the relationship
Format each relationship as ("relationship"{t}<source_entity>{t}<target_entity>{t}<relationship_description>{t}<relationship_keywords>)

3. Return all entities and relationships of steps 1 and 2 as one list, using {r} as the list delimiter. When finished, output {c}

-Example-
Text: The garrison of Fort A, about 1,200 men under Colonel B, surrendered on 3 May 1901.
Output:
("entity"{t}Fort A{t}location{t}fort held by the garrison{t}null){r}
("entity"{t}Colonel B{t}person{t}commander of the garrison{t}null){r}
("entity"{t}about 1,200 men{t}quantity{t}strength of the garrison{t}1200){r}
("entity"{t}3 May 1901{t}time{t}date of the surrender{t}1901-05-03){r}
("relationship"{t}Colonel B{t}Fort A{t}Colonel B commanded the garrison of Fort A{t}command){r}
("relationship"{t}about 1,200 men{t}Fort A{t}the garrison of Fort A numbered about 1,200 men{t}strength){r}
("relationship"{t}3 May 1901{t}Fort A{t}the garrison of Fort A surrendered on 3 May 1901{t}surrender, date){c}

-Real data-
Text: {text}
Output:
"""

VALUE_RULE = ('for a time or quantity entity, its value in a fixed form: date "YYYY-MM-DD" with unknown parts '
              'as X (e.g. "XXXX-07-15", "1968-XX-XX"), plus " hh:mm" for a time of day; duration in ISO 8601 '
              '(e.g. "P3M", "P45D", "PT2H"); number as plain digits (e.g. "1500"); otherwise null')


def type_definitions() -> str:
    from common.labels import CONFLICT_TYPES, label_definitions
    defs = label_definitions()
    return "\n".join(f"  {t.lower()} = {defs[t + '_CONFLICT']}" for t in CONFLICT_TYPES)


def build_prompt(title: str, section: str, text: str) -> str:
    return EXTRACT_PROMPT.format(title=title, section=section, text=text, types=type_definitions(),
                                 entity_types=", ".join(ENTITY_TYPES), value_rule=VALUE_RULE,
                                 t=TUPLE, r=RECORD, c=COMPLETE)


# --------------------------------------------------------------------------- #
# parsing (MiniRAG: split records, then each record on its own)
# --------------------------------------------------------------------------- #
def _clean(s: str) -> str:
    return s.strip().strip('"').strip("'").strip()


def parse_records(response: str) -> tuple[list[dict], list[dict]]:
    """(entities, relationships); malformed records are skipped."""
    ents, rels = [], []
    text = (response or "").replace(COMPLETE, RECORD)
    for record in text.split(RECORD):
        m = re.search(r"\((.*)\)", record, flags=re.DOTALL)
        if not m:
            continue
        attrs = [_clean(a) for a in m.group(1).split(TUPLE)]
        kind = attrs[0].lower() if attrs else ""
        if kind == "entity" and len(attrs) >= 4 and attrs[1]:
            etype = attrs[2].lower()
            value = attrs[4] if len(attrs) >= 5 and attrs[4].lower() not in ("", "null", "none") else None
            ents.append({"name": attrs[1], "type": etype if etype in ENTITY_TYPES else "other",
                         "description": attrs[3], "value": value})
        elif kind == "relationship" and len(attrs) >= 4 and attrs[1] and attrs[2]:
            rels.append({"source": attrs[1], "target": attrs[2], "description": attrs[3],
                         "keywords": attrs[4] if len(attrs) >= 5 else ""})
    return ents, rels
