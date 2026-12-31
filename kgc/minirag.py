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
              the unit read by the model). A node is keyed by its normalized
              name (canon_name); nothing is merged by embedding, by value or by
              the LM. Fuzzy merging of normalized names (> 0.95) is in
              kgc/graphdiff.py.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import unicodedata

from .values import parse_value, strip_alt

_CITE = re.compile(r"\[\^\d+\]")
_PUNCT = re.compile(r"[^\w\s]|_", flags=re.UNICODE)


def canon_name(text: str) -> str:
    """The normalized name a node is known by: Unicode NFC, citation markers
    and punctuation / symbols removed, whitespace collapsed, upper case.
    Vietnamese tone marks are kept ("Hà" and "Hạ" are different names)."""
    text = unicodedata.normalize("NFC", text or "")
    text = _PUNCT.sub(" ", _CITE.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip().upper()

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
# graph (MiniRAG merge rules; name-only merging)
# --------------------------------------------------------------------------- #
def _new_edge() -> dict:
    """items: every statement on the edge as (source node, relation); origins: the
    hunks (indexes of the sentence diff) each statement was extracted from; quals:
    the (time node, location node) each statement was stated with, None for a
    qualifier not stated (one statement may be stated several times: an attack on
    two dates)."""
    return {"description": set(), "keywords": set(), "sections": set(), "items": set(), "origins": {},
            "quals": {}}


class EntityGraph:
    """Entity nodes (majority-vote type, typed value) linked to the section
    nodes that mention them, and relationship edges (statements, sections)."""

    def __init__(self):
        self.names: dict[str, str] = {}                     # node -> display name
        self.votes: dict[str, Counter] = defaultdict(Counter)
        self.values: dict[str, str] = {}
        self.desc: dict[str, set] = defaultdict(set)
        self.secs: dict[str, set] = defaultdict(set)        # entity node -> section nodes
        self.origins: dict[str, set] = {}                   # entity node -> hunks it was extracted from
        self.edges: dict[tuple, dict] = {}
        self.citations: dict[str, set] = {}                 # citation node "[^N]" -> hunks it is in (kgc/run.py)

    @staticmethod
    def key(ent: dict) -> str:
        """The normalized name (canon_name): the same name is the same node. A
        quantity with a number is known by its value instead ("1200" + its unit
        words), so that one number written two ways is one node: "1.200 quân",
        "1,200 quân" and "1200 quân" -> "1200 QUÂN" (canon_name alone would
        give "1 200 QUÂN" / "1200 QUÂN"). The unit words are not interpreted:
        "1200 lính" stays another node, compared later (graph diff)."""
        v = parse_value(ent.get("value"))
        if v and v[0] == "number":
            num = strip_alt(str(ent["value"]).partition("|")[0].strip())   # "1500~1.5" -> "1500"
            return f"{num} {canon_name(v[2] or '')}".strip()
        return canon_name(ent["name"])

    def _origin(self, k: str, origin) -> None:
        if origin is not None:
            self.origins.setdefault(k, set()).update(origin)

    def add(self, ents: list[dict], rels: list[dict], section: str, origin=None) -> None:
        """Records of one chunk of ``section``; ``origin``: the hunks (sentence diff
        indexes) the chunk's text came from, kept for every node and statement."""
        local = {}
        for e in ents:
            k = self.key(e)
            if not k:
                continue
            local[canon_name(e["name"])] = k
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
            self._origin(k, origin)
        for r in rels:
            a = local.get(canon_name(r["source"])) or canon_name(r["source"])
            b = local.get(canon_name(r["target"])) or canon_name(r["target"])
            if not a or not b or a == b:
                continue
            for k, name in ((a, r["source"]), (b, r["target"])):
                if k not in self.names:                       # MiniRAG: endpoint without entity -> UNKNOWN
                    self.names[k] = name
                    self.votes[k]["other"] += 0
                self.secs[k].add(section)
                self._origin(k, origin)
            e = self.edges.setdefault(tuple(sorted((a, b))), _new_edge())
            if r["description"]:
                e["description"].add(r["description"])
                e["items"].add((a, r["description"]))
                if origin is not None:
                    e["origins"].setdefault((a, r["description"]), set()).update(origin)
                q = tuple(local.get(canon_name(r[f])) if r.get(f) else None for f in ("time", "location"))
                e["quals"].setdefault((a, r["description"]), set()).add(q)
            if r["keywords"]:
                e["keywords"].add(r["keywords"])
            e["sections"].add(section)

    def remap(self, mapping: dict) -> "EntityGraph":
        """A copy with nodes merged by ``mapping`` (node -> representative)."""
        g = EntityGraph()
        for k, name in self.names.items():
            m = mapping.get(k, k)
            g.names.setdefault(m, name)
            g.votes[m].update(self.votes[k])
            if k in self.values:
                g.values.setdefault(m, self.values[k])
            g.desc[m] |= self.desc[k]
            g.secs[m] |= self.secs[k]
            if k in self.origins:
                g.origins.setdefault(m, set()).update(self.origins[k])
        for (a, b), e in self.edges.items():
            ma, mb = mapping.get(a, a), mapping.get(b, b)
            if ma == mb:
                continue
            m = g.edges.setdefault(tuple(sorted((ma, mb))), _new_edge())
            for f in ("description", "keywords", "sections"):
                m[f] |= e[f]
            m["items"] |= {(mapping.get(src, src), rel) for src, rel in e["items"]}
            for (src, rel), o in e.get("origins", {}).items():
                m["origins"].setdefault((mapping.get(src, src), rel), set()).update(o)
            for (src, rel), qs in e.get("quals", {}).items():
                m["quals"].setdefault((mapping.get(src, src), rel), set()).update(
                    tuple(mapping.get(x, x) if x else None for x in q) for q in qs)
        g.citations = {m: set(hs) for m, hs in self.citations.items()}
        return g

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
