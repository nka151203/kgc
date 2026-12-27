"""
Labels from the knowledge graph (--label kg).

The edit is read as an edit of the article's KG: the fact pairs of the changed
sentences replace facts of the original. Each candidate (old fact -> new fact)
is resolved against the KG of v0 before any LLM sees it:

  1. compare : a field differs only if it still differs after the KG resolves
               it: subject / object naming the same entity node (aliases merged
               over the whole article) are the same; dates and numbers are
               compared as typed values (kgc/values.py), so "15/7/1968" =
               "15 tháng 7 năm 1968" and "năm 1968" ~ "tháng 7 năm 1968"
  2. pair up : a removed fact and an added fact about the same entity node are
               one change, not a loss plus an addition
  3. anchor  : the words the sentence diff marks as changed must fall inside the
               candidate's changed values, otherwise the candidate is extraction
               noise ("same"); the overlap ranks the candidates
  4. type    : from the KG, not from one sentence:
                 changed span inside an entity of the article -> the entity's
                 type over the whole article (PERSON / LOCATION); a name the
                 KG cannot type -> its head noun ("Sư đoàn 304" -> PERSON,
                 "Đồi C2" -> LOCATION), so a number inside a name is no QUANTITY
                 changed span is a date -> TIME; a number -> QUANTITY
                 time field -> TIME; relation only -> EVENT
  5. decide  : certain by rule when the KG settles it
                 entity swapped for another entity of the article -> conflict
                 date / number replaced by an incompatible one, the rest
                 of the two values the same (a tight pair)       -> conflict
                 citation marker gone from the section           -> removed
                 removed fact still stated in the new section    -> same
               everything else is "ambiguous" and goes to the LLM with what the
               KG knows about the old and the new value
  6. label   : one label per section = the top-ranked non-"same" candidate
               (with --single-label), or all of them in rank order
"""
from __future__ import annotations

import difflib
import re

from .compare import FIELDS, candidates as make_candidates
from .graph import ENTITY_OBJECT_TYPES, jaccard, norm, tokens
from .values import contains_value, ctokens, is_date, is_duration, is_number, is_typed, tok_eq, values_differ

CONFLICT_TYPES = ("TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT")
_MARKER = re.compile(r"\[\^\d+\]")
_FIELD_ORDER = {"object": 0, "subject": 1, "time": 2, "relation": 3}
_KIND_ORDER = {"change": 0, "removal": 1, "addition": 2}


# --------------------------------------------------------------------------- #
# 1-2. candidates resolved against the KG
# --------------------------------------------------------------------------- #
def kg_differ(kg):
    """differ(field, old, new) for compare.candidates: entity nodes and typed values."""
    def differ(field, a, b):
        if field in ("subject", "object") and kg is not None and a and b:
            na, nb = kg.node_of(a), kg.node_of(b)
            if na and na == nb:
                return False
        if field == "relation":
            ta, tb = norm(a).split(), norm(b).split()
            return bool(ta and tb and ta != tb)
        return values_differ(a, b)
    return differ


def _same_entity(kg, a: str, b: str) -> bool:
    if norm(a) == norm(b):
        return True
    if kg is None:
        return False
    na = kg.node_of(a)
    return bool(na and na == kg.node_of(b))


def kg_candidates(pairs: list[dict], kg, max_candidates: int = 12) -> list[dict]:
    """compare.candidates with the KG differ, then removal + addition about the
    same entity node (and a similar relation) merged into one change."""
    differ = kg_differ(kg)
    cands = make_candidates(pairs, 10 ** 6, differ)
    removals = [c for c in cands if c["kind"] == "removal"]
    additions = [c for c in cands if c["kind"] == "addition"]
    used, merged = set(), []
    for r in removals:
        best, best_sim = None, 0.3
        for k, a in enumerate(additions):
            if k in used or not _same_entity(kg, r["old"]["subject"], a["new"]["subject"]):
                continue
            sim = jaccard(tokens(r["old"]["relation"]), tokens(a["new"]["relation"]))
            if sim >= best_sim or not (r["old"]["relation"] or a["new"]["relation"]):
                best, best_sim = k, sim
        if best is None:
            continue
        used.add(best)
        a = additions[best]
        fields = [f for f in FIELDS if differ(f, r["old"][f], a["new"][f])]
        r["merged"] = True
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
def changed_tokens(hunks: list[dict]) -> tuple[set, set]:
    """Canonical tokens the diff marks as removed (old side) / inserted (new side)."""
    old, new = set(), set()
    for h in hunks:
        a, b = ctokens(h["old"]), ctokens(h["new"])
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if op != "equal":
                old |= set(a[i1:i2])
                new |= set(b[j1:j2])
    return old, new


def _spans(a: str, b: str) -> tuple[list[str], list[str]]:
    """Changed canonical tokens of a field value, old side and new side."""
    ta, tb = ctokens(a), ctokens(b)
    so, sn = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes():
        if op != "equal":
            so += ta[i1:i2]
            sn += tb[j1:j2]
    return so, sn


def _norm_changed(a: str, b: str) -> tuple[list[str], set[int], list[str], set[int]]:
    """Normalized words of both values and the positions that changed."""
    ta, tb = norm(a).split(), norm(b).split()
    ia, ib = set(), set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes():
        if op != "equal":
            ia |= set(range(i1, i2))
            ib |= set(range(j1, j2))
    return ta, ia, tb, ib


# Head nouns of names (fallback when the KG has no type for the entity). HKGC:
# PERSON = who did it (person, commander, unit, faction); LOCATION = where.
_HEADS = {
    "PERSON": ["sư đoàn", "trung đoàn", "tiểu đoàn", "lữ đoàn", "quân đoàn", "đại đoàn", "binh đoàn", "chiến đoàn",
               "liên đoàn", "đại đội", "trung đội", "tiểu đội", "bộ tư lệnh", "lực lượng", "quân đội", "quân",
               "tướng", "đại tướng", "trung tướng", "thiếu tướng", "chuẩn tướng", "đại tá", "thượng tá", "trung tá",
               "thiếu tá", "đại úy", "trung úy", "thiếu úy", "đô đốc", "tư lệnh", "tổng thống", "thống đốc",
               "thủ tướng", "chủ tịch", "vua", "hoàng đế", "tổng đốc", "tuần phủ", "đề đốc", "lãnh binh"],
    "LOCATION": ["quân khu", "quốc lộ", "đường", "tỉnh", "huyện", "xã", "làng", "thôn", "ấp", "bản", "mường",
                 "thị trấn", "thị xã", "thành phố", "thành", "sông", "núi", "đồi", "đèo", "cao điểm", "điểm cao",
                 "sân bay", "căn cứ", "cứ điểm", "đồn", "khu", "vùng", "đảo", "bán đảo", "cửa", "cầu", "biên giới",
                 "vĩ tuyến", "tây nguyên"],
}
_HEAD_LIST = sorted(((h.split(), t) for t, hs in _HEADS.items() for h in hs), key=lambda x: -len(x[0]))


def _proper(value: str) -> set[str]:
    """Words of ``value`` written as a name (capitalized, or containing a digit)."""
    from .graph import _CITE
    return {w.casefold() for w in re.findall(r"\w+", _CITE.sub(" ", value)) if w[0].isupper() or
            any(ch.isdigit() for ch in w)}


def _head_type(value: str, toks: list[str], positions: set[int]) -> str | None:
    """PERSON / LOCATION when the changed words are a name (or a number inside a
    name) whose head noun is in the lexicon: "Sư đoàn [304]", "Đồi [C2]"."""
    if not positions:
        return None
    proper = _proper(value)
    changed = [toks[i] for i in sorted(positions)]
    if not all(w in proper or any(ch.isdigit() for ch in w) for w in changed):
        return None
    p = min(positions)
    numeric = all(any(ch.isdigit() for ch in w) for w in changed)
    for head, typ in _HEAD_LIST:
        n = len(head)
        if numeric:     # "Sư đoàn [304]": the head right before; "[3] tiểu đoàn" is a count
            if toks[max(0, p - n):p] == head:
                return typ
        else:           # a proper name: head among the 3 words before ("Tổng thống Mỹ [Nixon]") or in it
            window = toks[max(0, p - 3):p + 1]
            if any(window[i:i + n] == head for i in range(len(window) - n + 1)):
                return typ
    return None


def _entity_at(kg, toks: list[str], positions: set[int]):
    """(node, type) of the article entity covering the changed words, if any."""
    if kg is None or not positions:
        return None, None
    for i, j, node in kg.entities_in(toks):
        if positions & set(range(i, j)):
            return node, kg.kg.node_type(node)
    return None, None


# --------------------------------------------------------------------------- #
# 4-5. type and decision of one candidate
# --------------------------------------------------------------------------- #
def _decide_field(kg, field: str, a: str, b: str, ftype: str) -> dict:
    """{"verdict": conflict|ambiguous, "type", "rule"} for one changed field."""
    if field == "relation":
        return {"verdict": "ambiguous", "type": "EVENT", "rule": "relation_changed"}
    so, sn = _spans(a, b)
    ta_c, tb_c = ctokens(a), ctokens(b)
    # a tight pair: apart from the typed values, the two values say the same
    # (otherwise the pair may be misaligned and the LLM judges it)
    untyped_changed = [t for t in so + sn if not is_typed(t)]
    rest_o, rest_n = set(ta_c) - set(so), set(tb_c) - set(sn)
    tight = len(untyped_changed) <= 2 and (jaccard(rest_o, rest_n) >= 0.6 or not (rest_o or rest_n))
    # a typed value counts as changed only if it is really gone from the other side
    # (a rewrite that moves "năm 1968" around changes no value)
    so = [t for t in so if not any(tok_eq(t, x) for x in tb_c)]
    sn = [t for t in sn if not any(tok_eq(t, x) for x in ta_c)]
    dates_o = any(is_date(t) or is_duration(t) for t in so)       # durations are TIME in HKGC
    dates_n = any(is_date(t) or is_duration(t) for t in sn)
    nums_o, nums_n = any(map(is_number, so)), any(map(is_number, sn))
    if field == "time":
        if dates_o and dates_n and tight:
            return {"verdict": "conflict", "type": "TIME", "rule": "date_replaced"}
        return {"verdict": "ambiguous", "type": "TIME", "rule": "time_changed"}
    ta, ia, tb, ib = _norm_changed(a, b)
    node_o, type_o = _entity_at(kg, ta, ia)
    node_n, type_n = _entity_at(kg, tb, ib)
    etype = type_o or type_n                                   # type of the entity over the whole article
    head = None if etype else (_head_type(a, ta, ia) or _head_type(b, tb, ib))
    if etype in ENTITY_OBJECT_TYPES:
        if node_o and node_n and node_o != node_n:
            return {"verdict": "conflict", "type": etype, "rule": "entity_swapped"}
        return {"verdict": "ambiguous", "type": etype, "rule": "entity_changed"}
    if head:                                                   # a name: its number is not a quantity
        return {"verdict": "ambiguous", "type": head, "rule": "name_changed"}
    if (node_o or node_n) and not (dates_o or dates_n):        # inside an untyped entity of the article
        return {"verdict": "ambiguous", "type": ftype if ftype in CONFLICT_TYPES else "EVENT",
                "rule": "untyped_entity_changed"}
    if dates_o and dates_n and tight:
        return {"verdict": "conflict", "type": "TIME", "rule": "date_replaced"}
    if nums_o and nums_n and tight and rest_o & rest_n:   # "1.200 lính" -> "1.500 lính"; a bare "5" -> "3" is unclear
        return {"verdict": "conflict", "type": "QUANTITY", "rule": "number_replaced"}
    if dates_o or dates_n:
        return {"verdict": "ambiguous", "type": "TIME", "rule": "date_changed"}
    if nums_o or nums_n:
        return {"verdict": "ambiguous", "type": "QUANTITY", "rule": "number_changed"}
    return {"verdict": "ambiguous", "type": ftype if ftype in CONFLICT_TYPES else "EVENT", "rule": "value_changed"}


def decide(c: dict, kg, chg_old: set, chg_new: set, old_text: str, new_text: str) -> dict:
    """Decision for one candidate: {"verdict": conflict|removed|same|ambiguous,
    "type", "rule", "touch", "certain"}."""
    o, n = c["old"], c["new"]
    if c["kind"] == "removal":
        markers = _MARKER.findall(o["object"]) + _MARKER.findall(o["subject"])
        if markers or o["relation"].strip().lower() == "cited by":
            gone = [m for m in markers if m in old_text and m not in new_text]
            return ({"verdict": "removed", "type": None, "rule": "citation_removed", "touch": 1, "certain": True}
                    if gone else {"verdict": "same", "type": None, "rule": "citation_kept", "touch": 0,
                                  "certain": True})
        touch = len(set(ctokens(o["object"])) & chg_old)
        if not touch:
            return {"verdict": "same", "type": None, "rule": "no_touch", "touch": 0, "certain": True}
        if contains_value(new_text, o["object"]):
            return {"verdict": "same", "type": None, "rule": "still_stated", "touch": touch, "certain": True}
        return {"verdict": "ambiguous", "type": None, "rule": "claim_gone", "touch": touch, "certain": False}
    if c["kind"] == "addition":
        touch = len(set(ctokens(n["object"])) & chg_new)
        if not touch:
            return {"verdict": "same", "type": None, "rule": "no_touch", "touch": 0, "certain": True}
        return {"verdict": "ambiguous", "type": c["type"] if c["type"] in CONFLICT_TYPES else "EVENT",
                "rule": "claim_added", "touch": touch, "certain": False}
    # change
    per_field, touch = [], 0
    for f in sorted(c["fields"], key=_FIELD_ORDER.get):
        so, sn = _spans(o[f], n[f])
        t = len(set(so) & chg_old) + len(set(sn) & chg_new)
        if f == "relation" and not t:
            continue
        touch += t
        if t:
            per_field.append(_decide_field(kg, f, o[f], n[f], c["type"]))
    if not per_field:
        return {"verdict": "same", "type": None, "rule": "no_touch", "touch": 0, "certain": True}
    sure = [d for d in per_field if d["verdict"] == "conflict"]
    d = (sure or per_field)[0]
    return dict(d, touch=touch, certain=bool(sure))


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
        fields = c["fields"] or ["object"]
        for k in fields:
            if k == "relation" or not f.get(k):
                continue
            v = f[k]
            node = kg.node_of(v)
            if node:
                secs = kg.kg.node_sections(node, exclude_locs)
                typ = kg.kg.node_type(node)
                parts.append(f'{label} {k} "{v}" is {"a " + typ if typ else "an"} entity of the article'
                             f'{", mentioned in " + ", ".join(secs[:5]) if secs else ", mentioned nowhere else"}')
            else:
                secs = kg.value_places(v, exclude_locs)
                parts.append(f'{label} {k} "{v}" is ' + (f"stated elsewhere in {', '.join(secs[:5])}" if secs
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
