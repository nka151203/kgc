"""
Document knowledge graph of facts, in the style of MiniRAG's heterogeneous
graph: two kinds of nodes.

  entity nodes  canonical entity strings (fact subjects, and objects of
                entity-like types); aliases merged by embedding similarity
  chunk nodes   the units of the article the facts come from (a paragraph,
                the infobox, a table), each with its section

  entity -relation-> entity/value   a fact; facts stated identically in
                                    several chunks are merged into one edge
                                    that keeps all its sources
  entity -mentioned_in-> chunk      every chunk (hence section) that mentions
                                    the entity, so one entity links all the
                                    sections it is repeated in

Entity nodes are typed (PERSON / LOCATION) by the roles they play in the facts
of the whole article, not by one sentence.

kgc/compare.py queries it for the context of an edit.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

ENTITY_OBJECT_TYPES = {"PERSON", "LOCATION"}
_CITE = re.compile(r"\[\^\d+\]")
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)


def norm(text: str) -> str:
    text = _CITE.sub(" ", text or "").casefold()     # [^N]: the Markdown footnote format of the input
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> set[str]:
    return set(norm(text).split())


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def strings_differ(a: str, b: str) -> bool:
    """Values differ unless equal after normalization or one is a contiguous
    *word* sequence of the other (more / less specific). Word level, so that
    "1" vs "12" or "sư đoàn 1" vs "sư đoàn 12" do differ."""
    ta, tb = norm(a).split(), norm(b).split()
    if not ta or not tb or ta == tb:
        return False
    return not (_contains(ta, tb) or _contains(tb, ta))


def _unit(v) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else []


def _dot(u, v) -> float:
    return sum(a * b for a, b in zip(u, v)) if u and v else 0.0


def _initials(a: str, b: str) -> bool:
    """One name is the initials of the other ("qgp" / "quân giải phóng")."""
    for x, y in ((a, b), (b, a)):
        if " " not in x and " " in y and x == "".join(w[0] for w in y.split()):
            return True
    return False


class DocKG:
    def __init__(self, facts: list[dict]):
        self.facts = facts
        for i, f in enumerate(facts):
            f["id"] = i
        self.alias: dict[str, str] = {}          # normalized string -> canonical node
        self.node_facts: dict[str, set[int]] = defaultdict(set)
        self.key_vec: dict[int, list[float]] = {}

    # ---- canonicalization --------------------------------------------------
    def canonicalize(self, embed_fn=None, threshold: float = 0.9) -> None:
        names = sorted({norm(f["subject"]) for f in self.facts}
                       | {norm(f["object"]) for f in self.facts if f["type"] in ENTITY_OBJECT_TYPES})
        names = [n for n in names if n]
        parent = {n: n for n in names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        if embed_fn is not None and len(names) > 1:
            vecs = {n: _unit(v) for n, v in zip(names, embed_fn(names))}
            toks = {n: set(n.split()) for n in names}
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    # blocking: only names sharing a word, or initials of each other
                    if not (toks[a] & toks[b] or _initials(a, b)):
                        continue
                    if _dot(vecs[a], vecs[b]) >= threshold:
                        parent[find(b)] = find(a)
        self.alias = {n: find(n) for n in names}
        self.type_votes: dict[str, Counter] = defaultdict(Counter)
        for f in self.facts:
            f["subject_node"] = self.alias.get(norm(f["subject"]))
            f["object_node"] = self.alias.get(norm(f["object"])) if f["type"] in ENTITY_OBJECT_TYPES else None
            for node in (f["subject_node"], f["object_node"]):
                if node:
                    self.node_facts[node].add(f["id"])
            if f["object_node"]:          # an entity is typed by the roles it plays across the article
                self.type_votes[f["object_node"]][f["type"]] += 1

    def node_type(self, node: str | None) -> str | None:
        """PERSON / LOCATION if the article uses the entity that way (majority of
        the facts it is the object of, over all sections), else None."""
        votes = self.type_votes.get(node) if node else None
        return votes.most_common(1)[0][0] if votes else None

    # ---- merge across sections (MiniRAG-style entity <-> chunk links) ----
    def merge(self) -> None:
        """Call after canonicalize. Builds the chunk nodes and entity->chunk links,
        and merges facts that state the same thing in several chunks into one
        edge with all its sources. ``self.facts`` becomes the merged facts."""
        self.chunks: dict[str, dict] = {}                     # loc -> {"section", "kind", "nodes"}
        self.mentions: dict[str, dict[str, str]] = defaultdict(dict)   # node -> {loc: section}
        groups: dict[tuple, dict] = {}
        for f in self.facts:
            chunk = self.chunks.setdefault(f["loc"], {"section": f["section"], "kind": f["kind"], "nodes": set()})
            for node in (f["subject_node"], f["object_node"]):
                if node:
                    chunk["nodes"].add(node)
                    self.mentions[node][f["loc"]] = f["section"]
            key = (f["subject_node"] or norm(f["subject"]), norm(f["relation"]),
                   f["object_node"] or norm(f["object"]), norm(f.get("time") or ""))
            src = {"loc": f["loc"], "section": f["section"], "kind": f["kind"], "evidence": f.get("evidence") or ""}
            g = groups.get(key)
            if g is None:
                g = {k: f.get(k) for k in ("subject", "relation", "object", "value", "type", "time",
                                           "subject_node", "object_node")}
                g["sources"] = []
                groups[key] = g
            if src["loc"] not in {x["loc"] for x in g["sources"]}:
                g["sources"].append(src)
        self.n_raw_facts = len(self.facts)
        self.facts = list(groups.values())
        self.node_facts = defaultdict(set)
        for i, g in enumerate(self.facts):
            g["id"] = i
            for node in (g["subject_node"], g["object_node"]):
                if node:
                    self.node_facts[node].add(i)
        self.key_vec = {}

    def node_sections(self, node: str, exclude_locs: set = frozenset()) -> list[str]:
        """Sections the entity is mentioned in (each once, in article order)."""
        return list(dict.fromkeys(sec for loc, sec in self.mentions.get(node, {}).items()
                                  if loc not in exclude_locs))

    def stats(self) -> dict:
        multi = [n for n in self.mentions if len(set(self.mentions[n].values())) >= 2]
        return {"entity_nodes": len(set(self.alias.values())), "chunk_nodes": len(self.chunks),
                "mentioned_in_edges": sum(len(v) for v in self.mentions.values()),
                "raw_facts": self.n_raw_facts, "merged_facts": len(self.facts),
                "facts_in_several_chunks": sum(1 for g in self.facts if len(g["sources"]) > 1),
                "entities_in_several_sections": len(multi)}

    def embed_keys(self, embed_fn) -> None:
        """Embed 'subject | relation' of every fact (used to rank candidates)."""
        if embed_fn is None or not self.facts:
            return
        keys = [f"{f['subject']} | {f['relation']}" for f in self.facts]
        for f, v in zip(self.facts, embed_fn(keys)):
            self.key_vec[f["id"]] = _unit(v)

