"""
Labels from the knowledge graph (--label kg).

The edit is read as an edit of the article's KG: the fact pairs of the changed
sentences replace facts of the original. Each candidate (old fact -> new fact)
is resolved against the KG of v0 before any LLM sees it. Nothing here is
specific to a language, a domain or the dataset: names are compared through
the KG's entity nodes, values through the typed form the extractor writes
(kgc/values.py), and the only label knowledge is the taxonomy's own mapping
(a date -> TIME, a number -> QUANTITY, a person / place -> PERSON / LOCATION).

  1. compare : a field differs only if it still differs after the KG resolves
               it: subject / object naming the same entity node (aliases merged
               over the whole article) are the same; typed values are the same
               when compatible ("1968-XX-XX" ~ "1968-07-15")
  2. pair up : a removed fact and an added fact with the same subject (entity
               node) and the same relation are one change
  3. anchor  : the words the sentence diff marks as changed must fall inside the
               candidate's changed values, otherwise the candidate is extraction
               noise ("same"); the overlap ranks the candidates
  4. type    : changed span inside an entity of the article -> the entity's
               type over the whole article (KG); a date -> TIME; a number ->
               QUANTITY. Durations are listed under both TIME and QUANTITY in
               the taxonomy, so the LLM types them; otherwise the type the
               extractor gave
  5. decide  : certain by rule when the KG settles it, for a fact with the same
               subject and relation on both sides:
                 entity replaced by another entity of the article -> conflict
                 date / number replaced by an incompatible one   -> conflict
               a removed fact still stated in the new section    -> same
               everything else is "ambiguous" and goes to the LLM with what the
               KG knows about the old and the new value
  6. label   : every label of the section (multi-label, like WikiSTAR), ranked
"""
from __future__ import annotations

import difflib
import re

from .compare import FIELDS, candidates as make_candidates
from .graph import ENTITY_OBJECT_TYPES, _contains, norm, strings_differ
from .values import compatible, parse_value

CONFLICT_TYPES = ("TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT")
VALUE_TYPE = {"date": "TIME", "number": "QUANTITY"}       # the taxonomy's TIME / QUANTITY definitions
_WORD = re.compile(r"\[\^\d+\]|\w+", flags=re.UNICODE)    # words, and [^N] footnote markers of the input
_FIELD_ORDER = {"object": 0, "subject": 1, "time": 2, "relation": 3}
_KIND_ORDER = {"change": 0, "removal": 1, "addition": 2}


def words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text or "")]


# --------------------------------------------------------------------------- #
# 1-2. candidates resolved against the KG
# --------------------------------------------------------------------------- #
def _same_entity(kg, a: str, b: str) -> bool:
    if norm(a) == norm(b):
        return True
    if kg is None or not a or not b:
        return False
    na = kg.node_of(a)
    return bool(na and na == kg.node_of(b))


def kg_differ(kg):
    """differ(field, old_fact, new_fact) for compare.candidates."""
    def differ(field, o, n):
        a, b = o[field], n[field]
        if field == "relation":
            return norm(a) != norm(b)
        if field == "time":
            ta, tb = parse_value(a), parse_value(b)
            if ta and tb:
                return not compatible(ta, tb)
            return strings_differ(a, b)
        if field == "object":
            va, vb = parse_value(o.get("value")), parse_value(n.get("value"))
            if va and vb:
                return not compatible(va, vb)
        if _same_entity(kg, a, b):
            return False
        return strings_differ(a, b)
    return differ


def _same_claim(kg, o: dict, n: dict) -> bool:
    """Same subject (entity node) and same relation: the two facts are about the same detail."""
    return _same_entity(kg, o["subject"], n["subject"]) and norm(o["relation"]) == norm(n["relation"])


def kg_candidates(pairs: list[dict], kg, max_candidates: int = 12) -> list[dict]:
    """compare.candidates with the KG differ, then a removal and an addition of
    the same claim (same subject node and relation) merged into one change."""
    differ = kg_differ(kg)
    cands = make_candidates(pairs, len(pairs) + 1, differ)
    removals = [c for c in cands if c["kind"] == "removal"]
    additions = [c for c in cands if c["kind"] == "addition"]
    used, merged = set(), []
    for r in removals:
        k = next((k for k, a in enumerate(additions) if k not in used and _same_claim(kg, r["old"], a["new"])), None)
        if k is None:
            continue
        used.add(k)
        a = additions[k]
        r["merged"] = True
        fields = [f for f in FIELDS if differ(f, r["old"], a["new"])]
        if fields:
            ftype = r["type"] if r["type"] in CONFLICT_TYPES else a["type"]
            merged.append({"type": ftype, "old": r["old"], "new": a["new"], "kind": "change", "fields": fields,
                           "paired_from": "removal+addition"})
    changes = [c for c in cands if c["kind"] == "change"] + merged
    rest_r = [c for c in removals if not c.get("merged")]
    rest_a = [a for k, a in enumerate(additions) if k not in used]
    return (changes + rest_r + rest_a)[:max_candidates]


# --------------------------------------------------------------------------- #
# 3. anchor in the sentence diff
# --------------------------------------------------------------------------- #
def _diff_ops(a: list[str], b: list[str]):
    return [op for op in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if op[0] != "equal"]


def changed_tokens(hunks: list[dict]) -> tuple[set, set]:
    """Words the diff marks as removed (old side) / inserted (new side)."""
    old, new = set(), set()
    for h in hunks:
        a, b = words(h["old"]), words(h["new"])
        for _, i1, i2, j1, j2 in _diff_ops(a, b):
            old |= set(a[i1:i2])
            new |= set(b[j1:j2])
    return old, new


def _changed(a: str, b: str) -> tuple[list[str], set[int], list[str], set[int]]:
    """Normalized words of two values and the positions that changed."""
    ta, tb = norm(a).split(), norm(b).split()
    ia, ib = set(), set()
    for _, i1, i2, j1, j2 in _diff_ops(ta, tb):
        ia |= set(range(i1, i2))
        ib |= set(range(j1, j2))
    return ta, ia, tb, ib


def _touch(a: str, b: str, chg_old: set, chg_new: set) -> int:
    wa, wb = words(a), words(b)
    t = 0
    for _, i1, i2, j1, j2 in _diff_ops(wa, wb):
        t += len(set(wa[i1:i2]) & chg_old) + len(set(wb[j1:j2]) & chg_new)
    return t


def _entity_at(kg, toks: list[str], positions: set[int]):
    """Entity node of the article covering the changed words, if any."""
    if kg is None or not positions:
        return None
    for i, j, node in kg.entities_in(toks):
        if positions & set(range(i, j)):
            return node
    return None


# --------------------------------------------------------------------------- #
# 4-5. type and decision of one candidate
# --------------------------------------------------------------------------- #
def _ambiguous(typ, rule):
    return {"verdict": "ambiguous", "type": typ, "rule": rule}


def _decide_field(kg, field: str, o: dict, n: dict, ptype: str | None, same_claim: bool) -> dict:
    if field == "relation":
        return _ambiguous(ptype, "relation_changed")
    if field == "time":
        ta, tb = parse_value(o["time"]), parse_value(n["time"])
        if ta and tb and ta[0] == tb[0] == "date":
            return ({"verdict": "conflict", "type": "TIME", "rule": "date_replaced"} if same_claim
                    else _ambiguous("TIME", "date_changed"))
        return _ambiguous(ptype, "time_changed")
    if field == "object":
        va, vb = parse_value(o.get("value")), parse_value(n.get("value"))
        if va and vb and va[0] == vb[0]:
            typ = VALUE_TYPE.get(va[0])
            if typ is None:                          # duration: TIME or QUANTITY in the taxonomy
                return _ambiguous(ptype, "duration_changed")
            rule = "date" if va[0] == "date" else "number"
            return ({"verdict": "conflict", "type": typ, "rule": f"{rule}_replaced"} if same_claim
                    else _ambiguous(typ, f"{rule}_changed"))
    ta, ia, tb, ib = _changed(o[field], n[field])
    node_o, node_n = _entity_at(kg, ta, ia), _entity_at(kg, tb, ib)
    etype = kg.kg.node_type(node_o or node_n) if kg is not None else None
    if etype in ENTITY_OBJECT_TYPES:                 # typed by the roles the entity plays in the article
        if node_o and node_n and node_o != node_n and same_claim:
            return {"verdict": "conflict", "type": etype, "rule": "entity_swapped"}
        return _ambiguous(etype, "entity_changed")
    return _ambiguous(ptype, "value_changed")


def decide(c: dict, kg, chg_old: set, chg_new: set, old_text: str, new_text: str) -> dict:
    """Decision for one candidate: {"verdict": conflict|removed|same|ambiguous,
    "type", "rule", "touch", "certain"}."""
    o, n = c["old"], c["new"]
    ptype = c["type"] if c["type"] in CONFLICT_TYPES else None
    if c["kind"] == "removal":
        w = words(o["object"]) or words(o["subject"])
        touch = len(set(w) & chg_old)
        if not touch:
            return {"verdict": "same", "type": None, "rule": "no_touch", "touch": 0, "certain": True}
        if _contains(words(new_text), w):
            return {"verdict": "same", "type": None, "rule": "still_stated", "touch": touch, "certain": True}
        return dict(_ambiguous(None, "claim_gone"), touch=touch, certain=False)
    if c["kind"] == "addition":
        touch = len(set(words(n["object"]) or words(n["subject"])) & chg_new)
        if not touch:
            return {"verdict": "same", "type": None, "rule": "no_touch", "touch": 0, "certain": True}
        return dict(_ambiguous(ptype, "claim_added"), touch=touch, certain=False)
    same_claim = _same_claim(kg, o, n)
    per_field, touch = [], 0
    for f in sorted(c["fields"], key=_FIELD_ORDER.get):
        t = _touch(o[f], n[f], chg_old, chg_new)
        if t:
            touch += t
            per_field.append(_decide_field(kg, f, o, n, ptype, same_claim))
    if not per_field:
        return {"verdict": "same", "type": None, "rule": "no_touch", "touch": 0, "certain": True}
    sure = [d for d in per_field if d["verdict"] == "conflict"]
    return dict((sure or per_field)[0], touch=touch, certain=bool(sure))


# --------------------------------------------------------------------------- #
# KG note for the LLM (ambiguous candidates)
# --------------------------------------------------------------------------- #
def kg_note(c: dict, kg, exclude_locs: set) -> str:
    """What the KG of the original article knows about the edited values."""
    if kg is None:
        return "(no knowledge graph)"
    parts = []
    for side, label in (("old", "original"), ("new", "revised")):
        f = c.get(side)
        if not f:
            continue
        for k in (c["fields"] or ["object"]):
            if k == "relation" or not f.get(k):
                continue
            v = f[k]
            typed = parse_value(f.get("value") if k == "object" else f.get(k))
            node = kg.node_of(v) if typed is None else None
            if node:
                secs = kg.kg.node_sections(node, exclude_locs)
                typ = kg.kg.node_type(node)
                parts.append(f'{label} {k} "{v}" is {"a " + typ if typ else "an"} entity of the article'
                             f'{", mentioned in " + ", ".join(secs) if secs else ", mentioned nowhere else"}')
            else:
                secs = kg.value_places(f, k, exclude_locs)
                parts.append(f'{label} {k} "{v}" is ' + (f"stated elsewhere in {', '.join(secs)}" if secs
                                                         else "stated nowhere else in the original article"))
    return "; ".join(parts) or "(nothing found)"


# --------------------------------------------------------------------------- #
# 6. section label
# --------------------------------------------------------------------------- #
def rank(cands: list[dict]) -> list[dict]:
    """Non-"same" candidates with a label, best first: diff overlap, then rule-certain,
    then change > removal > addition."""
    live = [c for c in cands if c.get("verdict") in ("conflict", "removed") and
            (c["verdict"] == "removed" or c.get("type") in CONFLICT_TYPES)]
    return sorted(live, key=lambda c: (-c.get("touch", 0), not c.get("certain"), _KIND_ORDER[c["kind"]]))


def section_labels(cands: list[dict]) -> list[str]:
    out = []
    for c in rank(cands):
        lab = "INFO_LOSS" if c["verdict"] == "removed" else f"{c['type']}_CONFLICT"
        if lab not in out:
            out.append(lab)
    return out
