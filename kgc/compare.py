"""
Fact pairs of the edit + context from the article's knowledge graph.

  1. parse_pairs: the LLM extracts aligned (old fact, new fact) pairs from the
     sentence diff of a paragraph (common/diff.py), in one call for both sides,
     so the two facts of a pair are about the same detail by construction.
  2. candidates: every field is compared (subject, relation, object, time) at
     word level (graph.strings_differ). A pair with no differing field is
     dropped; old only -> "removal"; new only -> "addition".
  3. ContextKG: the knowledge graph of the original article (graph.DocKG:
     entity nodes linked to the chunks / sections that mention them, facts
     merged across sections). For each candidate it returns the sections its
     entities are mentioned in, and the facts elsewhere in the article that
     share a canonical node with it, state one of the edited values (old or
     new), or have a similar subject+relation: the context the verifier gets.
"""
from __future__ import annotations

from common.llm_json import parse_json_object

from .graph import DocKG, ENTITY_OBJECT_TYPES, _contains, _dot, _maybe_acronym, _unit, jaccard, norm, strings_differ, tokens
from .prompts import FACT_TYPES

FIELDS = ("subject", "relation", "object", "time")


def _fact(x) -> dict | None:
    if not isinstance(x, dict):
        return None
    f = {k: str(x.get(k) or "").strip() for k in ("subject", "relation", "object")}
    t = x.get("time")
    f["time"] = str(t).strip() if t not in (None, "", "null") else ""
    return f if (f["subject"] or f["object"]) else None


def parse_pairs(response: str) -> list[dict] | None:
    """[{"type", "old": fact|None, "new": fact|None}]; None if not usable JSON."""
    obj = parse_json_object(response)
    if not isinstance(obj, dict) or not isinstance(obj.get("pairs"), list):
        return None
    out = []
    for p in obj["pairs"]:
        if not isinstance(p, dict):
            continue
        old, new = _fact(p.get("old")), _fact(p.get("new"))
        if old is None and new is None:
            continue
        ftype = str(p.get("type") or "OTHER").strip().upper()
        out.append({"type": ftype if ftype in FACT_TYPES else "OTHER", "old": old, "new": new})
    return out


def candidates(pairs: list[dict], max_candidates: int = 12, differ=None) -> list[dict]:
    """Pairs that differ in at least one field, changes first. ``differ(field,
    old, new)`` decides whether a field changed (default: word level)."""
    differ = differ or (lambda field, a, b: strings_differ(a, b))
    changes, removals, additions = [], [], []
    for p in pairs:
        o, n = p["old"], p["new"]
        if o and n:
            fields = [f for f in FIELDS if differ(f, o[f], n[f])]
            if fields:
                changes.append(dict(p, kind="change", fields=fields))
        elif o:
            removals.append(dict(p, kind="removal", fields=[]))
        else:
            additions.append(dict(p, kind="addition", fields=[]))
    return (changes + removals + additions)[:max_candidates]


def table_facts(title: str, unit: dict) -> list[dict]:
    """Rule-based facts of a table / infobox unit ('key: value' lines), no LLM."""
    out = []
    for line in unit["text"].split("\n"):
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        out.append({"subject": title, "relation": key.strip(), "object": value.strip(), "type": "OTHER",
                    "time": None, "evidence": line.strip(), "loc": unit["loc"], "para_idx": None,
                    "kind": unit["kind"], "section": unit["section"]})
    return out


class ContextKG:
    """Knowledge graph of the original article, queried by the facts of an edit."""

    def __init__(self, facts: list[dict], embed_fn=None, alias_threshold: float = 0.9):
        self.kg = DocKG([dict(f) for f in facts])
        self.kg.canonicalize(embed_fn, alias_threshold)
        self.kg.merge()                       # chunk nodes + facts merged across sections
        self.kg.embed_keys(embed_fn)
        self.embed_fn = embed_fn
        self.alias_threshold = alias_threshold
        self.names = list(self.kg.alias)
        self.name_vec = ({n: _unit(v) for n, v in zip(self.names, embed_fn(self.names))}
                         if embed_fn is not None and self.names else {})

    def node_of(self, name: str) -> str | None:
        key = norm(name)
        if not key:
            return None
        if key in self.kg.alias:
            return self.kg.alias[key]
        if not self.name_vec:
            return None
        vec = _unit(self.embed_fn([key])[0])
        toks = set(key.split())
        best, best_sim = None, self.alias_threshold
        for n in self.names:          # same blocking as DocKG.canonicalize
            if not (toks & set(n.split()) or _maybe_acronym(n) or _maybe_acronym(key)):
                continue
            sim = _dot(vec, self.name_vec[n])
            if sim >= best_sim:
                best, best_sim = n, sim
        return self.kg.alias[best] if best else None

    def related(self, query: dict, ftype: str, exclude_locs: set, top_k: int = 3,
                sim_threshold: float = 0.5, values: tuple = ()) -> list[dict]:
        """Facts elsewhere in the article about the same thing as ``query``, or
        stating one of ``values`` (the edited values, old and new). Each returned
        fact carries its sources outside ``exclude_locs`` (the edited text)."""
        vals = [v for v in (norm(x).split() for x in values) if len(" ".join(v)) >= 3]
        nodes = {self.node_of(query["subject"])}
        if ftype in ENTITY_OBJECT_TYPES:
            nodes.add(self.node_of(query["object"]))
        linked = set()
        for node in nodes - {None}:
            linked |= self.kg.node_facts.get(node, set())
        qvec = None
        if self.kg.key_vec and self.embed_fn is not None:
            qvec = _unit(self.embed_fn([f"{query['subject']} | {query['relation']}"])[0])
        qtok = tokens(query["subject"] + " " + query["relation"])
        scored, sources = [], {}
        for g in self.kg.facts:
            srcs = [x for x in g["sources"] if x["loc"] not in exclude_locs]
            if not srcs:
                continue
            sources[g["id"]] = srcs
            sim = (_dot(qvec, self.kg.key_vec[g["id"]]) if qvec is not None and g["id"] in self.kg.key_vec
                   else jaccard(qtok, tokens(g["subject"] + " " + g["relation"])))
            is_linked = g["id"] in linked
            gv = norm(g["object"]).split()
            has_value = len(" ".join(gv)) >= 3 and any(_contains(gv, v) or _contains(v, gv) for v in vals)
            if is_linked or has_value or sim >= sim_threshold:
                scored.append((sim + (0.5 if is_linked else 0.0) + (0.5 if has_value else 0.0), g["id"]))
        return [dict(self.kg.facts[j], sources=sources[j]) for _, j in sorted(scored, reverse=True)[:top_k]]

    def entities_in(self, toks: list[str]) -> list[tuple[int, int, str]]:
        """Entity nodes whose name (or alias) is a word sequence of ``toks``
        (normalized words): [(start, end, node)], longest first, no overlaps."""
        found = []
        for name, node in self.kg.alias.items():
            nt = name.split()
            if len(name) < 3 or len(nt) > len(toks):
                continue
            for i in range(len(toks) - len(nt) + 1):
                if toks[i:i + len(nt)] == nt:
                    found.append((i, i + len(nt), node))
        out, used = [], set()
        for i, j, node in sorted(found, key=lambda x: x[0] - x[1]):
            if not used & set(range(i, j)):
                used |= set(range(i, j))
                out.append((i, j, node))
        return out

    def value_places(self, value: str, exclude_locs: set) -> list[str]:
        """Sections (outside the edited text) whose facts state ``value``
        (canonical, date-compatible)."""
        from .values import contains_value
        if len(norm(value)) < 2:
            return []
        secs = []
        for g in self.kg.facts:
            if contains_value(g["object"], value) or contains_value(g["subject"], value):
                secs += [x["section"] for x in g["sources"] if x["loc"] not in exclude_locs]
        return list(dict.fromkeys(secs))

    def mentions(self, query: dict, ftype: str, exclude_locs: set) -> dict[str, list[str]]:
        """{entity name: sections it is mentioned in, outside the edited text}."""
        names = [query["subject"]] + ([query["object"]] if ftype in ENTITY_OBJECT_TYPES else [])
        out = {}
        for name in names:
            node = self.node_of(name)
            if node:
                secs = self.kg.node_sections(node, exclude_locs)
                if secs:
                    out[name] = secs
        return out


def embed_strings_for_pairs(cands: list[dict]) -> list[str]:
    out = []
    for c in cands:
        for side in ("old", "new"):
            f = c.get(side)
            if f:
                out += [norm(f["subject"]), norm(f["object"]), f"{f['subject']} | {f['relation']}"]
    return [s for s in out if s]


def edited_values(c: dict, window: int = 2) -> tuple:
    """Values the edit touched, on both sides: each changed field's full value and,
    inside it, the changed words with up to ``window`` preceding words
    ("8 tháng 5 - 15 tháng 7" -> also "15 tháng 7"). Whole claim if removed/added."""
    import difflib
    fields = c["fields"] or ["object"]
    out = [c[side][k] for side in ("old", "new") if c[side] for k in fields if c[side].get(k)]
    if c["old"] and c["new"]:
        for k in fields:
            ta, tb = norm(c["old"][k]).split(), norm(c["new"][k]).split()
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes():
                if op != "equal":
                    out += [" ".join(ta[max(0, i1 - window):i2]), " ".join(tb[max(0, j1 - window):j2])]
    return tuple(dict.fromkeys(v for v in out if v))
