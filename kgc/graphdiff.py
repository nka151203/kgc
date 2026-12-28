"""
Labels from the diff of two small graphs (--label kg).

For one changed section, the small LM has extracted (kgc/facts.py, or MiniRAG
records with --extract records) a graph of the original side G_old (the old
section) and one of the revised side G_new (the new section). The infobox of
each revision is only context in the extraction prompt; no fact comes from it.

  1. merge nodes   on the facts only, no embedding and no LM: a node is its
                   normalized name (kgc/minirag.py canon_name: NFC, no
                   punctuation, collapsed spaces, upper case); two names merge
                   when fuzzy_score (difflib ratio) > --node-merge-threshold
                   (0.95), except that a time name merges only when identical
                   and a name holding numbers only with the same numbers
                   ("SƯ ĐOÀN 304" / "SƯ ĐOÀN 308" stay two nodes). The same
                   merging holds inside a graph and between the two graphs.
  2. merge edges   the only use of embeddings: between two kept nodes,
                   statements of the same direction whose relations are equal
                   after normalization or have cosine > --edge-merge-threshold
                   (0.9) merge; with --edge-ask-threshold (0.8) < cosine <= 0.9
                   one yes/no question to the SLM decides ("same meaning?");
                   lower cosine or another direction: they stay apart.
  3. read the diff, only where the sentence diff changed words:
     substitution  an old-only node T and a new-only node U hang on the same
                   kept node by the same relation (cosine > 0.9): U took T's
                   place. Code compares typed values (dates, numbers,
                   durations): compatible -> the same fact reworded; else
                   -> {TYPE}_CONFLICT (type of T / U)
     statements    two kept nodes with an original statement and a revised one
                   still apart after edge merging -> EVENT_CONFLICT
     removal       an old-only node not replaced, which the new section no
                   longer mentions, or a [^N] marker gone -> INFO_LOSS
     nothing       -> NO_CHANGE (PARAPHRASE)
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

from . import config as C
from .graph import _dot, _unit
from .minirag import TYPE_TO_LABEL, EntityGraph, canon_name
from .prompts import SAME_RELATION_PROMPT
from .values import compatible, parse_value

_WORD = re.compile(r"\[\^\d+\]|\w+", flags=re.UNICODE)
_MARKER = re.compile(r"\[\^\d+\]")
_NUMBER = re.compile(r"\d+")
_UNTYPED = (None, "other")
_YESNO = re.compile(r"\b(yes|no|có|không)\b", flags=re.IGNORECASE)


def words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text or "")]


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def fuzzy_score(a: str, b: str) -> float:
    """Character similarity of two normalized names (difflib ratio, 0..1)."""
    m = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return m.ratio()


def parse_yes_no(text: str) -> bool | None:
    """True = yes (same meaning), False = no, None = no answer found."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    m = _YESNO.search(text)
    return None if m is None else m.group(1).casefold() in ("yes", "có")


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


def _is_time(g_votes: Counter, value) -> bool:
    v = parse_value(value)
    return (v is not None and v[0] == "date") or (bool(g_votes) and g_votes.most_common(1)[0][0] == "time")


def merge_nodes(graphs: list[EntityGraph], threshold: float = C.NODE_MERGE_THRESHOLD) -> dict:
    """node -> representative, over every node of ``graphs`` (fuzzy > threshold
    on normalized names; time names only identical; numbers must be equal)."""
    values, info = {}, {}
    for g in graphs:
        for k in g.names:
            info.setdefault(k, Counter()).update(g.votes.get(k, Counter()))
            if k in g.values:
                values.setdefault(k, g.values[k])
    keys = sorted(info)
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    is_time = {k: _is_time(Counter({t: n for t, n in info[k].items() if n > 0}), values.get(k)) for k in keys}
    nums = {k: Counter(_NUMBER.findall(k)) for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if is_time[a] or is_time[b] or nums[a] != nums[b]:
                continue
            m = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
            if m.real_quick_ratio() > threshold and m.quick_ratio() > threshold and m.ratio() > threshold:
                parent[find(b)] = find(a)
    return {k: find(k) for k in keys}


def _node(g: EntityGraph, k: str) -> dict:
    value = parse_value(g.values.get(k))
    typ = {"date": "time", "number": "quantity"}.get(value[0]) if value else None
    return {"node": k, "name": g.names[k], "value": value, "type": typ or g.node_type(k),
            "words": words(g.names[k]), "numbers": Counter(_NUMBER.findall(k))}


def _pair_type(ta, tb):
    """(compatible, type of the pair)."""
    a = None if ta in _UNTYPED else ta
    b = None if tb in _UNTYPED else tb
    if a and b and a != b:
        return False, None
    return True, a or b


class SectionDiff:
    """The graph diff of one changed section: edge_prompts() ->
    set_edge_answers() -> findings()."""

    def __init__(self, g_old: EntityGraph, g_new: EntityGraph, old_section: str, new_section: str,
                 hunks: list[dict], new_text: str, embed_fn,
                 node_merge_threshold: float = C.NODE_MERGE_THRESHOLD,
                 edge_merge_threshold: float = C.EDGE_MERGE_THRESHOLD,
                 edge_ask_threshold: float = C.EDGE_ASK_THRESHOLD):
        self.hunks, self.new_text, self.new_section = hunks, new_text, new_section
        self.embed_fn, self.edge_merge_threshold, self.edge_ask_threshold = \
            embed_fn, edge_merge_threshold, edge_ask_threshold
        self.changed = _changed_words(hunks)
        # 1. merge nodes (inside and between the graphs), on normalized names
        mapping = merge_nodes([g_old, g_new], node_merge_threshold)
        self.n_fuzzy_merges = sum(1 for k, m in mapping.items() if k != m)
        self.go, self.gn = g_old.remap(mapping), g_new.remap(mapping)
        self.eo = {k: _node(self.go, k) for k in self.go.names}
        self.en = {k: _node(self.gn, k) for k in self.gn.names}
        self.kept = set(self.eo) & set(self.en)
        self.touch_o = {k: self._touched(e["words"], "old") for k, e in self.eo.items()}
        self.touch_n = {k: self._touched(e["words"], "new") for k, e in self.en.items()}
        self._vec = self._embed_relations()
        self.substitutions = self._substitutions()
        self.edge_jobs, self.n_multi_edges, self._edge_groups = [], 0, []

    # ---- helpers ----
    def _touched(self, ws: list[str], side: str) -> bool:
        k = 0 if side == "old" else 1
        return any(_contains(words(h[side]), ws) and set(ws) & self.changed[i][k] for i, h in enumerate(self.hunks))

    def _embed_relations(self) -> dict:
        if self.embed_fn is None:
            return {}
        rels = list(dict.fromkeys(rel for g in (self.go, self.gn) for e in g.edges.values()
                                  for _, rel, _ in e["items"]))
        return {r: _unit(v) for r, v in zip(rels, self.embed_fn(rels))} if rels else {}

    def same_relation(self, r1: str, r2: str) -> float:
        if canon_name(r1) == canon_name(r2):
            return 1.0
        return _dot(self._vec[r1], self._vec[r2]) if self._vec else 0.0

    @staticmethod
    def _statements(g: EntityGraph, side: str):
        """(x, y, source, relation, evidence) for every statement of every edge (x, y)."""
        for (x, y), e in g.edges.items():
            for src, rel, ev in e["items"]:
                yield x, y, src, rel, ev

    # ---- substitution: same kept node, same relation, another end ----
    def _substitutions(self) -> list[dict]:
        old_only, new_only = set(self.eo) - self.kept, set(self.en) - self.kept
        by_kept_new: dict[str, list] = {}
        for x, y, src, rel, ev in self._statements(self.gn, "new"):
            for u, kpt in ((x, y), (y, x)):
                if u in new_only and kpt in self.kept:
                    by_kept_new.setdefault(kpt, []).append((u, rel, src == u))
        cands = []
        for x, y, src, rel, ev in self._statements(self.go, "old"):
            for t, kpt in ((x, y), (y, x)):
                if t not in old_only or kpt not in self.kept:
                    continue
                for u, rel2, u_is_src in by_kept_new.get(kpt, []):
                    if (src == t) != u_is_src:
                        continue
                    if not (self.touch_o[t] or self.touch_n[u]):
                        continue                                   # not an edit
                    ok, typ = _pair_type(self.eo[t]["type"], self.en[u]["type"])
                    if not ok:
                        continue
                    s = self.same_relation(rel, rel2)
                    if s > self.edge_merge_threshold:
                        cands.append((s, t, u, typ, kpt, rel, rel2))
        out, used_t, used_u = [], set(), set()
        for s, t, u, typ, kpt, rel, rel2 in sorted(cands, key=lambda c: (-c[0], c[1], c[2])):
            if t in used_t or u in used_u:
                continue
            used_t.add(t)
            used_u.add(u)
            a, b = self.eo[t], self.en[u]
            same = (compatible(a["value"], b["value"]) if a["value"] and b["value"] else False)
            out.append({"old": t, "new": u, "type": typ, "same": same, "via": kpt, "relation": [rel, rel2],
                        "relation_similarity": round(s, 3)})
        return out

    # ---- statements between two kept nodes ----
    # cosine > edge_merge_threshold -> merged; edge_ask_threshold < cosine <=
    # edge_merge_threshold -> one yes/no question (yes: merged); lower -> apart.
    # Original and revised statements still apart at the end -> EVENT_CONFLICT.
    def edge_prompts(self, title: str) -> list[str]:
        groups: dict[tuple, list] = {}
        for side, g in (("old", self.go), ("new", self.gn)):
            for x, y, src, rel, ev in self._statements(g, side):
                if x in self.kept and y in self.kept:
                    other = y if src == x else x
                    groups.setdefault((x, y), []).append(
                        {"side": side, "src": src, "rel": rel, "evidence": ev,
                         "names": (g.names[src], g.names[other])})
        self._edge_groups, jobs = [], []
        for items in groups.values():
            if not {i["side"] for i in items} >= {"old", "new"}:
                continue
            grp = {"items": items, "parent": list(range(len(items)))}
            self._edge_groups.append(grp)
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    if items[i]["src"] == items[j]["src"] and \
                            self.same_relation(items[i]["rel"], items[j]["rel"]) > self.edge_merge_threshold:
                        self._union(grp, i, j)
            old_only, new_only = self._apart(grp)
            for o in old_only:
                best = None
                for n in new_only:
                    s = self._group_similarity(grp, o, n)
                    if self.edge_ask_threshold < s <= self.edge_merge_threshold and (best is None or s > best[0]):
                        best = (s, n)
                if best is None:
                    continue
                if not (self._group_touched(grp, o, "old") or self._group_touched(grp, best[1], "new")):
                    continue                                   # not an edit
                jobs.append({"group": grp, "old": o, "new": best[1], "similarity": round(best[0], 3), "same": None})
        self.edge_jobs = jobs
        return [SAME_RELATION_PROMPT.format(section=self.new_section, title=title,
                                            old=self._statement(j["group"]["items"][j["old"]]),
                                            new=self._statement(j["group"]["items"][j["new"]])) for j in jobs]

    @staticmethod
    def _find(grp: dict, i: int) -> int:
        parent = grp["parent"]
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(self, grp: dict, i: int, j: int) -> None:
        grp["parent"][self._find(grp, j)] = self._find(grp, i)

    def _members(self, grp: dict) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i in range(len(grp["items"])):
            out.setdefault(self._find(grp, i), []).append(i)
        return out

    def _apart(self, grp: dict) -> tuple[list[int], list[int]]:
        """Roots of the merged statements that only the original / only the revision has."""
        items, old_only, new_only = grp["items"], [], []
        for root, ms in self._members(grp).items():
            sides = {items[i]["side"] for i in ms}
            if sides == {"old"}:
                old_only.append(root)
            elif sides == {"new"}:
                new_only.append(root)
        return old_only, new_only

    def _group_similarity(self, grp: dict, a: int, b: int, same_direction: bool = True) -> float:
        items, ms = grp["items"], self._members(grp)
        return max((self.same_relation(items[i]["rel"], items[j]["rel"]) for i in ms[a] for j in ms[b]
                    if not same_direction or items[i]["src"] == items[j]["src"]), default=-1.0)

    def _group_touched(self, grp: dict, root: int, side: str) -> bool:
        return any(self._edge_touched(grp["items"][i], side) for i in self._members(grp)[root])

    @staticmethod
    def _statement(it: dict) -> str:
        s = f"{it['names'][0]} — {it['rel']} — {it['names'][1]}"
        return s + (f' (text: "{it["evidence"]}")' if it["evidence"] else "")

    def _edge_touched(self, it: dict, side: str) -> bool:
        ev = words(it["evidence"])
        a, b = (words(n) for n in it["names"])
        for i, h in enumerate(self.hunks):
            if not (self.changed[i][0] | self.changed[i][1]):
                continue
            hw = words(h[side])
            if (ev and _contains(hw, ev)) or (_contains(hw, a) and _contains(hw, b)):
                return True
        return False

    def set_edge_answers(self, answers: list) -> None:
        """yes -> the two statements are merged; no -> they stay apart."""
        for j, ans in zip(self.edge_jobs, answers):
            j["same"] = True if ans is None else ans
            j["unanswered"] = ans is None
            if j["same"]:
                self._union(j["group"], j["old"], j["new"])

    def _relation_conflicts(self) -> list[tuple]:
        """(group, old root, new root) for original statements still apart from every revised one."""
        out, self.n_multi_edges = [], 0
        for grp in getattr(self, "_edge_groups", []):
            if len(self._members(grp)) > 1:
                self.n_multi_edges += 1
            old_only, new_only = self._apart(grp)
            if not old_only or not new_only:
                continue
            for o in old_only:
                n = max(new_only, key=lambda r: self._group_similarity(grp, o, r, same_direction=False))
                if self._group_touched(grp, o, "old") or self._group_touched(grp, n, "new"):
                    out.append((grp, o, n))
        return out

    # ---- labels ----
    def findings(self) -> list[dict]:
        out = []
        for s in self.substitutions:
            if s["same"]:
                continue
            label = f"{TYPE_TO_LABEL[s['type']]}_CONFLICT" if s["type"] in TYPE_TO_LABEL else None
            out.append({"rule": "substitution" if label else "substitution_untyped", "label": label,
                        "old": self.eo[s["old"]]["name"], "new": self.en[s["new"]]["name"], "type": s["type"],
                        "via": self.eo[s["via"]]["name"], "relation": s["relation"]})
        replaced = {s["old"] for s in self.substitutions}
        new_words = words(self.new_text)
        new_values = [e["value"] for e in self.en.values() if e["value"]]
        for k, e in self.eo.items():
            if k in self.kept or k in replaced or not self.touch_o[k]:
                continue
            still = (e["value"] is not None and any(compatible(e["value"], v) for v in new_values)) \
                or _contains(new_words, e["words"])
            if not still:
                out.append({"rule": "removal", "label": "INFO_LOSS", "old": e["name"], "new": None,
                            "type": e["type"]})
        for h in self.hunks:
            for m in dict.fromkeys(_MARKER.findall(h["old"])):
                if m not in self.new_text:
                    out.append({"rule": "citation", "label": "INFO_LOSS", "old": m, "new": None, "type": None})
        asked = {(id(j["group"]), j["old"], j["new"]): j for j in self.edge_jobs}
        for grp, o, n in self._relation_conflicts():
            j = asked.get((id(grp), o, n))
            out.append({"rule": "relation_slm" if j else "relation", "label": "EVENT_CONFLICT",
                        "old": self._statement(grp["items"][o]), "new": self._statement(grp["items"][n]),
                        "type": "event", "similarity": round(self._group_similarity(grp, o, n, False), 3)})
        return out

    def stats(self) -> dict:
        return {"old_nodes": len(self.eo), "new_nodes": len(self.en), "kept_nodes": len(self.kept),
                "fuzzy_merges": self.n_fuzzy_merges, "substitutions": len(self.substitutions),
                "substitutions_same_value": sum(bool(s["same"]) for s in self.substitutions),
                "multi_edge_pairs": self.n_multi_edges, "slm_edge_checks": len(self.edge_jobs),
                "unanswered": sum(bool(j.get("unanswered")) for j in self.edge_jobs)}


def section_labels(findings: list[dict]) -> list[str]:
    return list(dict.fromkeys(f["label"] for f in findings if f["label"]))
