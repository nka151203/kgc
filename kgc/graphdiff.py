"""
Labels from the diff of two small graphs (--label kg).

For one changed section, the small LM has extracted (kgc/facts.py, or MiniRAG
records with --extract records) a graph of the original side G_old (the old
section) and one of the revised side G_new (the new section). The infobox of
each revision is only context in the extraction prompt; no fact comes from it.

  1. merge nodes   on the names first, no embedding and no LM: a node is its
                   normalized name (kgc/minirag.py canon_name: NFC, no
                   punctuation, collapsed spaces, upper case); two names merge
                   when fuzzy_score (difflib ratio) > --node-merge-threshold
                   (0.95), except that a time name merges only when identical
                   and a name holding numbers only with the same numbers
                   ("SƯ ĐOÀN 304" / "SƯ ĐOÀN 308" stay two nodes). The same
                   merging holds inside a graph and between the two graphs.
  1b. align nodes  graph alignment: an original-only and a revised-only node
                   (not time: dates are compared by value; compatible types;
                   numbers equal or shortened, "47" / "1947") whose names have
                   an embedding cosine > --node-ask-threshold (0.7), the best
                   --node-ask-top-k (2) per original node -> one yes/no SLM
                   question ("same entity, only worded differently?"). Yes
                   answers are matched 1:1, best cosine first, and merged.
  2. merge edges   between two kept nodes,
                   statements of the same direction whose relations are equal
                   after normalization or have cosine > --edge-merge-threshold
                   (0.95) merge; with --edge-ask-threshold (0.75) < cosine <= 0.95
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
from collections import Counter, defaultdict

from . import config as C
from .graph import _dot, _unit
from .minirag import TYPE_TO_LABEL, EntityGraph, canon_name
from common.diff import split_sentences
from .prompts import SAME_ENTITY_PROMPT, SAME_RELATION_PROMPT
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


def _numbers_compatible(a: str, b: str) -> bool:
    """Two names may be the same entity as far as their numbers go: each number of
    one equals a number of the other or is its shortened form ("47" / "1947", at
    least two digits). "SƯ ĐOÀN 304" / "SƯ ĐOÀN 308" never are."""
    na, nb = _NUMBER.findall(a), _NUMBER.findall(b)

    def covered(xs, ys):
        return all(any(x == y or (min(len(x), len(y)) >= 2 and (x.endswith(y) or y.endswith(x))) for y in ys)
                   for x in xs)
    return covered(na, nb) and covered(nb, na)


def _date_parts(value) -> list[int] | None:
    """The known numbers of a date value (year, month, day, hour, minute); [] for a
    date with only a season or a part of the day."""
    return [p for p in value[1][:5] if p is not None] if value and value[0] == "date" else None


def _date_tagged(value) -> bool:
    """A date with a season or a part of the day: written in English in the fixed
    form, so its words cannot be found in the text."""
    return bool(value and value[0] == "date" and (value[1][5] or value[1][6]))


def _mentioned(seq: list[str], ws: list[str], date: list[int] | None) -> bool:
    """A name is in a text: its words in a row, or, for a date written in the fixed
    form (not as the text writes it), every known number of it ("3", "5", "1972"
    of "1972-05-03-X:X" in "ngày 3/5/1972" or "3 tháng 5 năm 1972")."""
    if date is not None:
        have = set(seq)
        return all(str(p) in have or f"{p:02d}" in have for p in date)
    return _contains(seq, ws)


def _hit_words(ws: list[str], date: list[int] | None) -> set:
    """The words of a name that a changed-word set can hit."""
    return {v for p in date for v in (str(p), f"{p:02d}")} if date is not None else set(ws)


def _node(g: EntityGraph, k: str) -> dict:
    value = parse_value(g.values.get(k))
    typ = {"date": "time", "number": "quantity"}.get(value[0]) if value else None
    return {"node": k, "name": g.names[k], "value": value, "type": typ or g.node_type(k),
            "words": words(g.names[k]), "date": _date_parts(value), "tagged": _date_tagged(value),
            "numbers": Counter(_NUMBER.findall(k))}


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
                 edge_ask_threshold: float = C.EDGE_ASK_THRESHOLD,
                 node_ask_threshold: float = C.NODE_ASK_THRESHOLD, node_ask_top_k: int = C.NODE_ASK_TOP_K):
        self.hunks, self.new_text, self.new_section = hunks, new_text, new_section
        self.embed_fn, self.edge_merge_threshold, self.edge_ask_threshold = \
            embed_fn, edge_merge_threshold, edge_ask_threshold
        self.node_ask_threshold, self.node_ask_top_k = node_ask_threshold, node_ask_top_k
        self.changed = _changed_words(hunks)
        self._raw = (g_old, g_new)
        # 1. merge nodes (inside and between the graphs), on normalized names
        self._mapping = merge_nodes([g_old, g_new], node_merge_threshold)
        self.n_fuzzy_merges = sum(1 for k, m in self._mapping.items() if k != m)
        self.node_jobs, self.n_slm_node_merges = [], 0
        self._build()

    # ---- graph alignment: original-only / revised-only nodes the SLM says are the same ----
    # Candidates: not time (dates are compared by value), compatible types and
    # numbers, name cosine > node_ask_threshold, the best node_ask_top_k per
    # original-only node. Yes answers are matched 1:1, best cosine first.
    def node_prompts(self, title: str) -> list[str]:
        self.node_jobs = []
        if self.embed_fn is None:
            return []
        old_only = [k for k in self.eo if k not in self.kept and self.eo[k]["type"] != "time"]
        new_only = [k for k in self.en if k not in self.kept and self.en[k]["type"] != "time"]
        if not old_only or not new_only:
            return []
        names = list(dict.fromkeys([self.eo[k]["name"] for k in old_only] + [self.en[k]["name"] for k in new_only]))
        vec = {n: _unit(v) for n, v in zip(names, self.embed_fn(names))}
        for a in old_only:
            cands = []
            for b in new_only:
                if not _pair_type(self.eo[a]["type"], self.en[b]["type"])[0] or not _numbers_compatible(a, b):
                    continue
                s = _dot(vec[self.eo[a]["name"]], vec[self.en[b]["name"]])
                if s > self.node_ask_threshold:
                    cands.append((s, b))
            for s, b in sorted(cands, key=lambda c: (-c[0], c[1]))[:self.node_ask_top_k]:
                self.node_jobs.append({"old": a, "new": b, "similarity": round(s, 3), "same": None})
        return [SAME_ENTITY_PROMPT.format(section=self.new_section, title=title, old=self.eo[j["old"]]["name"],
                                          new=self.en[j["new"]]["name"]) for j in self.node_jobs]

    def set_node_answers(self, answers: list) -> None:
        for j, a in zip(self.node_jobs, answers):
            j["same"] = a
            j["unanswered"] = a is None
        extra, used_o, used_n = {}, set(), set()
        for j in sorted((j for j in self.node_jobs if j["same"]), key=lambda j: (-j["similarity"], j["old"], j["new"])):
            if j["old"] in used_o or j["new"] in used_n:
                continue
            used_o.add(j["old"])
            used_n.add(j["new"])
            extra[j["new"]] = j["old"]                        # the revised node takes the original's key
        self.n_slm_node_merges = len(extra)
        if extra:
            self._mapping = {k: extra.get(m, m) for k, m in self._mapping.items()}
            self._build()

    def _build(self) -> None:
        g_old, g_new = self._raw
        mapping = self._mapping
        self.go, self.gn = g_old.remap(mapping), g_new.remap(mapping)
        self.eo = {k: _node(self.go, k) for k in self.go.names}
        self.en = {k: _node(self.gn, k) for k in self.gn.names}
        self.kept = set(self.eo) & set(self.en)
        self.touch_o = {k: self._touched(e["words"], "old", e["date"], e["tagged"]) for k, e in self.eo.items()}
        self.touch_n = {k: self._touched(e["words"], "new", e["date"], e["tagged"]) for k, e in self.en.items()}
        self._vec = self._embed_relations()
        self.substitutions = self._substitutions()
        self.substitutions += self._pairings()
        self.edge_jobs, self.n_multi_edges, self._edge_groups = [], 0, []

    # ---- helpers ----
    def _touched(self, ws: list[str], side: str, date: list[int] | None = None, tagged: bool = False) -> bool:
        return bool(self._touched_hunks(ws, side, date, tagged))

    def _touched_hunks(self, ws: list[str], side: str, date: list[int] | None = None,
                       tagged: bool = False) -> set:
        """Indexes of the hunks where the name is written and has changed words. A
        date with a season or a part of the day: its numbers are in the hunk and the
        hunk has changed words (the season / part words are not looked up)."""
        k = 0 if side == "old" else 1
        return {i for i, h in enumerate(self.hunks)
                if _mentioned(words(h[side]), ws, date)
                and (_hit_words(ws, date) & self.changed[i][k] or (tagged and self.changed[i][k]))}

    def _embed_relations(self) -> dict:
        if self.embed_fn is None:
            return {}
        rels = list(dict.fromkeys(rel for g in (self.go, self.gn) for e in g.edges.values()
                                  for _, rel in e["items"]))
        return {r: _unit(v) for r, v in zip(rels, self.embed_fn(rels))} if rels else {}

    def same_relation(self, r1: str, r2: str) -> float:
        if canon_name(r1) == canon_name(r2):
            return 1.0
        return _dot(self._vec[r1], self._vec[r2]) if self._vec else 0.0

    @staticmethod
    def _statements(g: EntityGraph, side: str):
        """(x, y, source, relation) for every statement of every edge (x, y)."""
        for (x, y), e in g.edges.items():
            for src, rel in e["items"]:
                yield x, y, src, rel

    # ---- substitution: same kept node, same relation, another end ----
    def _substitutions(self) -> list[dict]:
        old_only, new_only = set(self.eo) - self.kept, set(self.en) - self.kept
        by_kept_new: dict[str, list] = {}
        for x, y, src, rel in self._statements(self.gn, "new"):
            for u, kpt in ((x, y), (y, x)):
                if u in new_only and kpt in self.kept:
                    by_kept_new.setdefault(kpt, []).append((u, rel, src == u))
        cands = []
        for x, y, src, rel in self._statements(self.go, "old"):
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

    # ---- pairing: replaced nodes with no kept node between them ----
    # When a changed sentence replaces both ends of a statement ("Sư đoàn 304 có
    # 1.200 quân" -> "Sư đoàn 308 có 1.500 quân") no kept node anchors a
    # substitution. Inside one hunk, an old-only node and a new-only node of the
    # same type that nothing else explains are the same detail: one of each ->
    # paired; several -> paired by the most similar statements (same role, relation
    # cosine > edge_merge_threshold). Then compared like a substitution.
    def _pairings(self) -> list[dict]:
        used_o = {x["old"] for x in self.substitutions}
        used_n = {x["new"] for x in self.substitutions}

        def free(nodes, kept_out, used, side):
            out = {}
            for k, e in nodes.items():
                if k in kept_out or k in used or e["type"] in _UNTYPED:
                    continue
                for i in self._touched_hunks(e["words"], side, e["date"], e["tagged"]):
                    out.setdefault((i, e["type"]), []).append(k)
            return out

        fo = free(self.eo, self.kept, used_o, "old")
        fn = free(self.en, self.kept, used_n, "new")
        roles = {"old": defaultdict(list), "new": defaultdict(list)}
        for side, g in (("old", self.go), ("new", self.gn)):
            for x, y, src, rel in self._statements(g, side):
                roles[side][x].append((rel, src == x))
                roles[side][y].append((rel, src == y))

        def similarity(t, u):
            return max((self.same_relation(r1, r2) for r1, s1 in roles["old"][t] for r2, s2 in roles["new"][u]
                        if s1 == s2), default=-1.0)

        out = []
        for key in sorted(set(fo) & set(fn)):
            olds = [t for t in fo[key] if t not in used_o]
            news = [u for u in fn[key] if u not in used_n]
            if len(olds) == 1 and len(news) == 1:
                pairs = [(None, olds[0], news[0])]
            else:
                cands = sorted(((similarity(t, u), t, u) for t in olds for u in news), key=lambda c: (-c[0], c[1], c[2]))
                pairs = [c for c in cands if c[0] > self.edge_merge_threshold]
            for sim, t, u in pairs:
                if t in used_o or u in used_n:
                    continue
                used_o.add(t)
                used_n.add(u)
                a, b = self.eo[t], self.en[u]
                same = compatible(a["value"], b["value"]) if a["value"] and b["value"] else False
                out.append({"old": t, "new": u, "type": key[1], "same": same, "via": None, "relation": None,
                            "relation_similarity": None if sim is None else round(sim, 3), "rule": "pairing"})
        return out

    # ---- statements between two kept nodes ----
    # cosine > edge_merge_threshold -> merged; edge_ask_threshold < cosine <=
    # edge_merge_threshold -> one yes/no question (yes: merged); lower -> apart.
    # Original and revised statements still apart at the end -> EVENT_CONFLICT.
    def edge_prompts(self, title: str) -> list[str]:
        groups: dict[tuple, list] = {}
        for side, g in (("old", self.go), ("new", self.gn)):
            for x, y, src, rel in self._statements(g, side):
                if x in self.kept and y in self.kept:
                    other = y if src == x else x
                    groups.setdefault((x, y), []).append(
                        {"side": side, "src": src, "rel": rel,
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

    def _sentence(self, it: dict) -> str:
        """The sentence of the statement's side of the diff that names most of its two
        ends (the LM writes no evidence: code finds the sentence)."""
        ends = set().union(*(_hit_words(words(n), _date_parts(parse_value(n))) for n in it["names"]))
        best, score = "", 0
        for h in self.hunks:
            for sent in split_sentences(h[it["side"]]):
                k = len(ends & set(words(sent)))
                if k > score:
                    best, score = sent, k
        return best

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

    def _statement(self, it: dict) -> str:
        s = f"{it['names'][0]} — {it['rel']} — {it['names'][1]}"
        sent = self._sentence(it)
        return s + (f' (text: "{sent}")' if sent else "")

    def _edge_touched(self, it: dict, side: str) -> bool:
        """The statement is in a changed sentence: the name of one of its two ends is
        in a hunk with changed words."""
        ends = [(words(n), _date_parts(parse_value(n))) for n in it["names"]]
        for i, h in enumerate(self.hunks):
            if not (self.changed[i][0] | self.changed[i][1]):
                continue
            hw = words(h[side])
            if any(_mentioned(hw, ws, d) for ws, d in ends):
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
            rule = s.get("rule", "substitution") if label else "substitution_untyped"
            out.append({"rule": rule, "label": label,
                        "old": self.eo[s["old"]]["name"], "new": self.en[s["new"]]["name"], "type": s["type"],
                        "via": self.eo[s["via"]]["name"] if s["via"] else None, "relation": s["relation"]})
        replaced = {s["old"] for s in self.substitutions}
        new_words = words(self.new_text)
        new_values = [e["value"] for e in self.en.values() if e["value"]]
        for k, e in self.eo.items():
            if k in self.kept or k in replaced or not self.touch_o[k]:
                continue
            still = (e["value"] is not None and any(compatible(e["value"], v) for v in new_values)) \
                or _mentioned(new_words, e["words"], e["date"])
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
                "fuzzy_merges": self.n_fuzzy_merges, "slm_node_checks": len(self.node_jobs),
                "slm_node_merges": self.n_slm_node_merges, "substitutions": sum(1 for x in self.substitutions if x.get("rule") != "pairing"),
                "pairings": sum(1 for x in self.substitutions if x.get("rule") == "pairing"),
                "substitutions_same_value": sum(bool(s["same"]) for s in self.substitutions),
                "multi_edge_pairs": self.n_multi_edges, "slm_edge_checks": len(self.edge_jobs),
                "unanswered": sum(bool(j.get("unanswered")) for j in self.edge_jobs)}


def section_labels(findings: list[dict]) -> list[str]:
    return list(dict.fromkeys(f["label"] for f in findings if f["label"]))
