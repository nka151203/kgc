"""
The small graph of one side of an edit, in the style of MiniRAG (https://github.com/HKUDS/MiniRAG,
minirag/operate.py _merge_nodes_then_upsert / _merge_edges_then_upsert): built by code only.

Entities with the same normalized name (canon_name) are one node, whose type is the majority
vote over every mention; a quantity node is keyed by its value, a date by its fixed form. Edges
are merged per endpoint pair, keeping every statement, its relation, the hunks it was extracted
from (origins) and its time / location qualifiers. Entity nodes and edges are linked to the
*section* nodes that mention them. Nothing is merged by embedding, by value or by the LM.
Input: facts of kgc/extraction/facts.py (facts_to_records), or MiniRAG records
(kgc/ablations/records.py, ablation).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import unicodedata

from kgc.graph.values import parse_value, strip_alt

_CITE = re.compile(r"\[\^\d+\]")
_PUNCT = re.compile(r"[^\w\s]|_", flags=re.UNICODE)


def canon_name(text: str) -> str:
    """The normalized name a node is known by: Unicode NFC, citation markers
    and punctuation / symbols removed, whitespace collapsed, upper case.
    Vietnamese tone marks are kept ("Hà" and "Hạ" are different names)."""
    text = unicodedata.normalize("NFC", text or "")
    text = _PUNCT.sub(" ", _CITE.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip().upper()


ENTITY_TYPES = ("person", "location", "event", "time", "quantity", "other")
TYPE_TO_LABEL = {"person": "PERSON", "location": "LOCATION", "event": "EVENT", "time": "TIME",
                 "quantity": "QUANTITY"}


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
