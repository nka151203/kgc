"""
Labels from a graph diff (--label kg): no LLM decides anything here.

For one changed section, the small LM has extracted (kgc/facts.py, or MiniRAG
records with --extract records: kgc/minirag.py) a graph of
the original section (G_old) and one of the revised section (G_new), or of the
changed sentences only (--edit-scope hunks); the article's graph (KG, every unit of v0) resolves and types them.

  1. resolve : every entity of G_old / G_new is mapped to a KG node (same name,
               alias by embedding) or kept local; typed values (dates,
               durations, numbers) are compared as values
  2. type    : majority vote over every mention, in the edit and in the whole
               article (MiniRAG); a date value -> time, a number -> quantity
  3. align   : old and new entities are the same when they resolve to the same
               node, have compatible values, or are aliases of each other
  4. anchor  : only entities whose words the sentence diff marks as changed
               can make a finding; the rest of the section is context
               (neighbours, relationships, type votes)
  5. findings, by graph operation:
       substitution  an old entity is gone and a new entity of the same type
                     (or untyped on one side: a fact's subject) takes its place (same neighbours in the graph, or the same
                     changed sentence)              -> {TYPE}_CONFLICT
       removal       an old entity is gone and nothing takes its place, and the
                     new section no longer mentions it        -> INFO_LOSS
       citation      a [^N] marker of the original is gone (the taxonomy's
                     INFO_LOSS definition names citation markers) -> INFO_LOSS
       relation      two entities kept on both sides, their relationship in a
                     changed sentence no longer means the same (embedding of
                     description + keywords < --relation-threshold) -> EVENT_CONFLICT
       addition      a new entity whose relationship to a kept entity says
                     something the KG states with a different entity of the
                     same type                       -> {TYPE}_CONFLICT
     no finding -> NO_CHANGE (paraphrase)
"""
from __future__ import annotations

import difflib
import re

from .graph import _dot, _initials, _unit, norm
from .minirag import TYPE_TO_LABEL, EntityGraph
from .values import compatible, parse_value

_WORD = re.compile(r"\[\^\d+\]|\w+", flags=re.UNICODE)
_MARKER = re.compile(r"\[\^\d+\]")


def words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text or "")]


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


class Resolver:
    """Maps entity names to KG nodes (exact key, then nearest alias by embedding)."""

    def __init__(self, kg: EntityGraph | None, embed_fn=None, threshold: float = 0.9):
        self.kg, self.embed_fn, self.threshold = kg, embed_fn, threshold
        self.keys = [k for k in (kg.alias if kg else {}) if not k.startswith("('value'")]
        self.vec = ({k: _unit(v) for k, v in zip(self.keys, embed_fn(self.keys))}
                    if kg is not None and embed_fn is not None and self.keys else {})

    def similar(self, a: str, b: str) -> bool:
        if not a or not b or self.embed_fn is None or not (set(a.split()) & set(b.split()) or _initials(a, b)):
            return False
        va, vb = (_unit(v) for v in self.embed_fn([a, b]))
        return _dot(va, vb) >= self.threshold

    def node(self, name: str) -> str | None:
        if self.kg is None:
            return None
        k = norm(name)
        if k in self.kg.alias:
            return self.kg.alias[k]
        if not self.vec or not k:
            return None
        q = _unit(self.embed_fn([k])[0])
        toks = set(k.split())
        best, best_sim = None, self.threshold
        for n in self.keys:
            if toks & set(n.split()) or _initials(n, k):
                s = _dot(q, self.vec[n])
                if s >= best_sim:
                    best, best_sim = n, s
        return self.kg.alias[best] if best else None


def _entities(g: EntityGraph, res: Resolver) -> dict[str, dict]:
    out = {}
    for node, name in g.names.items():
        value = parse_value(g.values.get(node))
        kg_node = None if value else res.node(name)
        votes = g.votes[node].copy()
        if kg_node is not None:
            votes.update(res.kg.votes[kg_node])
        typ = {"date": "time", "number": "quantity"}.get(value[0]) if value else None
        if typ is None:
            typed = [(t, n) for t, n in votes.most_common() if n > 0]
            typ = typed[0][0] if typed else None
        out[node] = {"node": node, "name": name, "value": value, "kg": kg_node, "type": typ,
                     "words": words(name)}
    return out


def _same(a: dict, b: dict, res: Resolver) -> bool:
    if a["value"] or b["value"]:
        return compatible(a["value"], b["value"])
    if a["kg"] and a["kg"] == b["kg"]:
        return True
    na, nb = norm(a["name"]), norm(b["name"])
    return na == nb or res.similar(na, nb)


def _changed_words(hunks: list[dict]) -> list[tuple[set, set]]:
    out = []
    for h in hunks:
        a, b = words(h["old"]), words(h["new"])
        so, sn = set(), set()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if op != "equal":
                so |= set(a[i1:i2])
                sn |= set(b[j1:j2])
        out.append((so, sn))
    return out


def _hunks_of(e: dict, hunks: list[dict], changed: list[tuple[set, set]], side: str) -> set[int]:
    """Changed sentences (hunk ids) where the entity is mentioned and its words changed."""
    k = 0 if side == "old" else 1
    return {i for i, h in enumerate(hunks)
            if _contains(words(h[side]), e["words"]) and set(e["words"]) & changed[i][k]}


def _edge_text(e: dict) -> str:
    """What the edge says: relation phrases (facts) or descriptions | keywords (MiniRAG records)."""
    text = "; ".join(sorted(e["description"]))
    return text + " | " + ", ".join(sorted(e["keywords"])) if e["keywords"] else text


def diff(g_old: EntityGraph, g_new: EntityGraph, kg: EntityGraph | None, res: Resolver, hunks: list[dict],
         new_text: str, rel_threshold: float = 0.8) -> list[dict]:
    """Findings of one changed section: [{"rule", "label", "old", "new", "hunks"}]."""
    changed = _changed_words(hunks)
    eo, en = _entities(g_old, res), _entities(g_new, res)
    match = {}                                             # old node -> new node
    for a in eo.values():
        b = next((b for b in en.values() if b["node"] not in match.values() and _same(a, b, res)), None)
        if b is not None:
            match[a["node"]] = b["node"]
    gone = {k: _hunks_of(e, hunks, changed, "old") for k, e in eo.items() if k not in match}
    gone = {k: h for k, h in gone.items() if h}
    came = {k: _hunks_of(e, hunks, changed, "new") for k, e in en.items() if k not in match.values()}
    came = {k: h for k, h in came.items() if h}
    findings = []

    # substitution: same type, same neighbours (through the alignment) or same changed sentence
    def neigh_old(k):
        return {match[x] for x in g_old.neighbors(k) if x in match}

    def pair_type(ta, tb):
        t = ta or tb                       # a fact's subject has no type of its own
        return t if t in TYPE_TO_LABEL and (ta in (None, t)) and (tb in (None, t)) else None

    pairs = []
    for a, ha in gone.items():
        for b, hb in came.items():
            t = pair_type(eo[a]["type"], en[b]["type"])
            if t:
                shared = len(neigh_old(a) & g_new.neighbors(b))
                if shared or ha & hb:
                    pairs.append((shared, len(ha & hb), a, b, t))
    used_o, used_n = set(), set()
    for shared, same_h, a, b, t in sorted(pairs, reverse=True):
        if a in used_o or b in used_n:
            continue
        used_o.add(a)
        used_n.add(b)
        findings.append({"rule": "substitution", "label": f"{TYPE_TO_LABEL[t]}_CONFLICT",
                         "old": eo[a]["name"], "new": en[b]["name"], "type": t,
                         "shared_neighbours": shared, "hunks": sorted(gone[a] & came[b] or gone[a])})

    # removal: gone, not replaced, not mentioned any more in the new section
    new_words = words(new_text)
    new_values = [e["value"] for e in en.values() if e["value"]]
    for a in gone:
        if a in used_o:
            continue
        e = eo[a]
        still = (any(compatible(e["value"], v) for v in new_values) if e["value"]
                 else _contains(new_words, e["words"]))
        if not still:
            findings.append({"rule": "removal", "label": "INFO_LOSS", "old": e["name"], "new": None,
                             "type": e["type"], "hunks": sorted(gone[a])})

    # citation markers of the original that are gone
    for i, h in enumerate(hunks):
        for m in dict.fromkeys(_MARKER.findall(h["old"])):
            if m not in new_text:
                findings.append({"rule": "citation", "label": "INFO_LOSS", "old": m, "new": None, "type": None,
                                 "hunks": [i]})

    # relation: kept endpoints, relationship changed in a changed sentence
    ent_words = {w for e in list(eo.values()) + list(en.values()) for w in e["words"]}
    rel_jobs = []
    for (a, b), e_old in g_old.edges.items():
        if a not in match or b not in match:
            continue
        e_new = g_new.edge(match[a], match[b])
        if e_new is None:
            continue
        hs = [i for i, h in enumerate(hunks)
              if _contains(words(h["old"]), eo[a]["words"]) and _contains(words(h["old"]), eo[b]["words"])
              and (changed[i][0] | changed[i][1]) - ent_words]
        if hs:
            rel_jobs.append((a, b, e_old, e_new, hs))
    if rel_jobs and res.embed_fn is not None:
        texts = [t for _, _, eo_, en_, _ in rel_jobs for t in (_edge_text(eo_), _edge_text(en_))]
        vecs = [_unit(v) for v in res.embed_fn(texts)]
        for k, (a, b, e_old, e_new, hs) in enumerate(rel_jobs):
            sim = _dot(vecs[2 * k], vecs[2 * k + 1])
            if sim < rel_threshold:
                findings.append({"rule": "relation", "label": "EVENT_CONFLICT",
                                 "old": f"{eo[a]['name']} — {_edge_text(e_old)} — {eo[b]['name']}",
                                 "new": f"{en[match[a]]['name']} — {_edge_text(e_new)} — {en[match[b]]['name']}",
                                 "type": "event", "similarity": round(sim, 3), "hunks": hs})

    # addition: a new entity contradicts what the KG states for a kept neighbour
    if kg is not None and res.embed_fn is not None:
        for b in came:
            if b in used_n or en[b]["type"] not in TYPE_TO_LABEL:
                continue
            for n in g_new.neighbors(b):
                kn = en.get(n, {}).get("kg")
                if not kn:
                    continue
                e_new = g_new.edge(b, n)
                others = [w for w in kg.neighbors(kn) if kg.node_type(w) == en[b]["type"]
                          and not _same(_entities_one(kg, w, res), en[b], res)]
                if not others:
                    continue
                vecs = [_unit(v) for v in res.embed_fn([_edge_text(e_new)] + [_edge_text(kg.edge(kn, w))
                                                                               for w in others])]
                best = max(range(1, len(vecs)), key=lambda j: _dot(vecs[0], vecs[j]))
                if _dot(vecs[0], vecs[best]) >= rel_threshold:
                    w = others[best - 1]
                    findings.append({"rule": "addition", "label": f"{TYPE_TO_LABEL[en[b]['type']]}_CONFLICT",
                                     "old": f"{kg.names[w]} (KG: {', '.join(kg.sections(w))})",
                                     "new": en[b]["name"], "type": en[b]["type"], "hunks": sorted(came[b])})
                    break
    return findings


def _entities_one(g: EntityGraph, node: str, res: Resolver) -> dict:
    value = parse_value(g.values.get(node))
    return {"node": node, "name": g.names[node], "value": value, "kg": None if value else node,
            "type": g.node_type(node), "words": words(g.names[node])}


def section_labels(findings: list[dict]) -> list[str]:
    return list(dict.fromkeys(f["label"] for f in findings))
