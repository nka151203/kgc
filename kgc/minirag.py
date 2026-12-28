"""
MiniRAG-style extraction and graph (https://github.com/HKUDS/MiniRAG,
minirag/prompt.py and minirag/operate.py): the small LM only *extracts*.

  chunking    as MiniRAG (kgc/chunking.py): 1200-token windows with 100 tokens
              of overlap, cut per section so a chunk belongs to one section
  extraction  one call per chunk; the model lists entities and relationships as
              delimited records (not JSON), so a broken record is skipped and the
              rest is kept (MiniRAG's _handle_single_entity_extraction /
              _handle_single_relationship_extraction):
                ("entity"<|>name<|>type<|>description<|>value)
                ("relationship"<|>source<|>target<|>description<|>keywords)
              Entity types are the label categories of the taxonomy (+ other);
              "value" is our addition: dates, durations and numbers in the
              typed form of kgc/values.py.
  graph       built by code only (MiniRAG's _merge_nodes_then_upsert /
              _merge_edges_then_upsert): entities with the same name are one
              node whose type is the majority vote over every mention; edges are
              merged per endpoint pair, keeping all descriptions and keywords;
              entity nodes and edges are linked to the *section* nodes that
              mention them (MiniRAG links them to chunks; here the chunk is only
              the unit read by the model). Beyond MiniRAG: aliases are merged by embedding similarity, and
              entities with the same typed value are one node.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .graph import _dot, _initials, _unit, norm
from .values import parse_value

TUPLE, RECORD, COMPLETE = "<|>", "##", "<|COMPLETE|>"
ENTITY_TYPES = ("person", "location", "event", "time", "quantity", "other")
TYPE_TO_LABEL = {"person": "PERSON", "location": "LOCATION", "event": "EVENT", "time": "TIME",
                 "quantity": "QUANTITY"}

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


# --------------------------------------------------------------------------- #
# graph (MiniRAG merge rules + alias / value merging)
# --------------------------------------------------------------------------- #
def _new_edge() -> dict:
    return {"description": set(), "keywords": set(), "evidence": set(), "sections": set()}


def value_key(value) -> tuple | None:
    v = parse_value(value)
    return ("value",) + (v[0], v[1]) if v else None


class EntityGraph:
    """Entity nodes (majority-vote type, typed value, descriptions) linked to the
    section nodes that mention them, and relationship edges (descriptions,
    keywords, sections)."""

    def __init__(self):
        self.names: dict[str, str] = {}                     # node -> display name
        self.votes: dict[str, Counter] = defaultdict(Counter)
        self.values: dict[str, str] = {}
        self.desc: dict[str, set] = defaultdict(set)
        self.secs: dict[str, set] = defaultdict(set)        # entity node -> section nodes
        self.edges: dict[tuple, dict] = {}
        self.alias: dict[str, str] = {}                     # key -> node

    @staticmethod
    def key(ent: dict) -> str:
        vk = value_key(ent.get("value"))
        return repr(vk) if vk else norm(ent["name"])

    def add(self, ents: list[dict], rels: list[dict], section: str) -> None:
        """Records of one chunk of ``section``."""
        local = {}
        for e in ents:
            k = self.key(e)
            if not k:
                continue
            local[norm(e["name"])] = k
            self.names.setdefault(k, e["name"])
            if e.get("type"):                                 # untyped (a fact's subject): no vote
                self.votes[k][e["type"]] += 1
            else:
                self.votes[k]
            if e.get("value"):
                self.values.setdefault(k, e["value"])
            if e.get("description"):
                self.desc[k].add(e["description"])
            self.secs[k].add(section)
        for r in rels:
            a = local.get(norm(r["source"])) or norm(r["source"])
            b = local.get(norm(r["target"])) or norm(r["target"])
            if not a or not b or a == b:
                continue
            for k, name in ((a, r["source"]), (b, r["target"])):
                if k not in self.names:                       # MiniRAG: endpoint without entity -> UNKNOWN
                    self.names[k] = name
                    self.votes[k]["other"] += 0
                self.secs[k].add(section)
            e = self.edges.setdefault(tuple(sorted((a, b))), _new_edge())
            if r["description"]:
                e["description"].add(r["description"])
            if r["keywords"]:
                e["keywords"].add(r["keywords"])
            if r.get("evidence"):
                e["evidence"].add(r["evidence"])
            e["sections"].add(section)

    def canonicalize(self, embed_fn=None, threshold: float = 0.9) -> None:
        """Merge aliases (embedding cosine >= threshold; only names sharing a
        word or initials of each other are compared). Values are never merged
        by name: only identical typed values are one node."""
        keys = [k for k in self.names if not k.startswith("('value'")]
        parent = {k: k for k in self.names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        if embed_fn is not None and len(keys) > 1:
            vecs = {k: _unit(v) for k, v in zip(keys, embed_fn(keys))}
            toks = {k: set(k.split()) for k in keys}
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    if (toks[a] & toks[b] or _initials(a, b)) and _dot(vecs[a], vecs[b]) >= threshold:
                        parent[find(b)] = find(a)
        self.alias = {k: find(k) for k in self.names}
        if all(k == v for k, v in self.alias.items()):
            return
        merged = EntityGraph()
        for k, node in self.alias.items():
            merged.names.setdefault(node, self.names[node])
            merged.votes[node].update(self.votes[k])
            if k in self.values:
                merged.values.setdefault(node, self.values[k])
            merged.desc[node] |= self.desc[k]
            merged.secs[node] |= self.secs[k]
        for (a, b), e in self.edges.items():
            na, nb = self.alias[a], self.alias[b]
            if na == nb:
                continue
            m = merged.edges.setdefault(tuple(sorted((na, nb))), _new_edge())
            for f in m:
                m[f] |= e[f]
        merged.alias = self.alias
        self.__dict__.update(merged.__dict__)

    def node_type(self, node: str | None) -> str | None:
        """Majority vote over every mention (MiniRAG); None if never typed."""
        votes = self.votes.get(node) if node else None
        if not votes:
            return None
        typed = [(t, n) for t, n in votes.most_common() if n > 0]
        return typed[0][0] if typed else None

    def neighbors(self, node: str) -> set[str]:
        return {b if a == node else a for a, b in self.edges if node in (a, b)}

    def edge(self, a: str, b: str) -> dict | None:
        return self.edges.get(tuple(sorted((a, b))))

    def sections(self, node: str, exclude: set = frozenset()) -> list[str]:
        return sorted(self.secs.get(node, set()) - set(exclude))

    def stats(self) -> dict:
        return {"entity_nodes": len(self.names), "relationship_edges": len(self.edges),
                "section_nodes": len(set().union(*self.secs.values())) if self.secs else 0,
                "entity_section_links": sum(len(v) for v in self.secs.values()),
                "entities_in_several_sections": sum(1 for v in self.secs.values() if len(v) > 1)}
