"""
Document knowledge graph and candidate retrieval.

Nodes are canonical entity strings (fact subjects, and objects of entity-like
types). Each fact is an edge subject -relation-> object carrying its type,
time and provenance (location, section). Aliases are merged by embedding
similarity when an embedder is available.

Candidate retrieval (the "hidden information" step): for a fact in a paragraph,
look in its 1-hop neighbourhood (facts that share a canonical node with it)
and among facts with a lexically/semantically similar subject+relation, for
facts in a *different* location of the same type whose value differs. These
pairs are what the LLM verifies; the rest of the document is never sent.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

ENTITY_OBJECT_TYPES = {"PERSON", "LOCATION"}
_CITE = re.compile(r"\[\^\d+\]")
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)


def norm(text: str) -> str:
    text = _CITE.sub(" ", text or "").casefold()
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)   # 1.000 / 1,000 -> 1000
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


def _maybe_acronym(name: str) -> bool:
    return " " not in name and 2 <= len(name) <= 6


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
                    # blocking: only names sharing a word, or a possible acronym
                    if not (toks[a] & toks[b] or _maybe_acronym(a) or _maybe_acronym(b)):
                        continue
                    if _dot(vecs[a], vecs[b]) >= threshold:
                        parent[find(b)] = find(a)
        self.alias = {n: find(n) for n in names}
        for f in self.facts:
            f["subject_node"] = self.alias.get(norm(f["subject"]))
            f["object_node"] = self.alias.get(norm(f["object"])) if f["type"] in ENTITY_OBJECT_TYPES else None
            for node in (f["subject_node"], f["object_node"]):
                if node:
                    self.node_facts[node].add(f["id"])

    def embed_keys(self, embed_fn) -> None:
        """Embed 'subject | relation' of every fact (used to rank candidates)."""
        if embed_fn is None or not self.facts:
            return
        keys = [f"{f['subject']} | {f['relation']}" for f in self.facts]
        for f, v in zip(self.facts, embed_fn(keys)):
            self.key_vec[f["id"]] = _unit(v)

    # ---- retrieval ----------------------------------------------------------
    def neighbours(self, f: dict) -> set[int]:
        out = set()
        for node in (f.get("subject_node"), f.get("object_node")):
            if node:
                out |= self.node_facts[node]
        out.discard(f["id"])
        return out

    def _similarity(self, f: dict, g: dict) -> float:
        if f["id"] in self.key_vec and g["id"] in self.key_vec:
            return _dot(self.key_vec[f["id"]], self.key_vec[g["id"]])
        return jaccard(tokens(f["subject"] + " " + f["relation"]), tokens(g["subject"] + " " + g["relation"]))

    @staticmethod
    def values_differ(f: dict, g: dict, field: str = "object") -> bool:
        return strings_differ(f.get(field) or "", g.get(field) or "")

    def candidate_pairs(self, top_k: int = 3, max_pairs: int = 80, sim_threshold: float = 0.5) -> list[tuple]:
        """Return [(i, j, score, via)] with i a paragraph fact, j another location."""
        by_type = defaultdict(list)
        for g in self.facts:
            if g["type"] != "OTHER":
                by_type[g["type"]].append(g)
        scored: dict[tuple, tuple] = {}
        for f in self.facts:
            if f["type"] == "OTHER" or f["kind"] != "paragraph":
                continue
            neigh = self.neighbours(f)
            options = []
            for g in by_type[f["type"]]:
                if g["loc"] == f["loc"] or not self.values_differ(f, g):
                    continue
                sim = self._similarity(f, g)
                linked = g["id"] in neigh
                if linked or sim >= sim_threshold:
                    options.append((sim + (0.5 if linked else 0.0), g["id"], "graph" if linked else "similarity"))
            for score, j, via in sorted(options, reverse=True)[:top_k]:
                key = tuple(sorted((f["id"], j)))
                if key not in scored or scored[key][0] < score:
                    scored[key] = (score, via)
        pairs = sorted(((i, j, s, via) for (i, j), (s, via) in scored.items()), key=lambda x: -x[2])
        return pairs[:max_pairs]

    def support(self, f: dict) -> int:
        """Other facts in the neighbourhood that state the same value as f."""
        v = norm(f["object"])
        return sum(1 for j in self.neighbours(f)
                   if self.facts[j]["loc"] != f["loc"] and norm(self.facts[j]["object"]) == v)
