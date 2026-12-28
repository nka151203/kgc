"""
Labels from the diff of two small graphs (--label kg).

For one changed section, the small LM has extracted (kgc/facts.py, or MiniRAG
records with --extract records) a graph of the original side G_old (the old
section) and one of the revised side G_new (the new section). The infobox of
each revision is only context in the extraction prompt (full names, what the
entities are); no fact comes from it. Nodes linked to another section (none in
the default pipeline) are context only.

  1. merge   identical nodes are one node, no check: a time node only with the
             identical name (no character may differ), any other node with the
             same normalized name; both must be in the edited section, or both
             context only. Nodes whose name holds a number (outside time) are
             never merged otherwise.
  2. pair    the remaining old and new nodes of the edited section are paired
             one to one (greedy) by
               mix = w_embed * embedding cosine + w_char * character similarity
                     + w_neighbor * neighbour similarity (Jaccard)
             between nodes of compatible types (same type, or one side
             untyped / other). The score only pairs: it never decides meaning.
  3. check   every pair the diff touches (its words changed):
               code   dates, numbers, durations (typed values) and the numbers
                      inside names ("Sư đoàn 304" / "Sư đoàn 308") are compared
               SLM    every other pair: one yes/no question "same meaning?",
                      with the pair's edges in both graphs
  4. edges   the two graphs are joined through the same-meaning pairs; the
             statements between two joined nodes are merged when they have the
             same direction and the same relation (embedding cosine >
             --edge-merge-threshold). An original statement and a revised one
             that stay separate are asked to the SLM (yes/no "same meaning?":
             "A killed B" / "A did not kill B" are close in embedding space).
  5. labels  pair of different meaning              -> {TYPE}_CONFLICT (type of the pair)
             statements of different meaning        -> EVENT_CONFLICT
             old node not paired and the new section
             no longer mentions it, or a [^N] gone  -> INFO_LOSS
             nothing                                -> NO_CHANGE (PARAPHRASE)
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

from .graph import _dot, _unit, norm
from .minirag import TYPE_TO_LABEL, EntityGraph
from .prompts import SAME_ENTITY_PROMPT, SAME_RELATION_PROMPT
from .values import compatible, parse_value

_WORD = re.compile(r"\[\^\d+\]|\w+", flags=re.UNICODE)
_MARKER = re.compile(r"\[\^\d+\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_UNTYPED = (None, "other")
_YESNO = re.compile(r"\b(yes|no|có|không)\b", flags=re.IGNORECASE)


def words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text or "")]


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def numbers(name: str) -> list[str]:
    return [m.replace(".", "").replace(",", "") for m in _NUMBER.findall(name or "")]


def char_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(a=norm(a), b=norm(b), autojunk=False).ratio()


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


def _node(g: EntityGraph, k: str) -> dict:
    value = parse_value(g.values.get(k))
    typ = {"date": "time", "number": "quantity"}.get(value[0]) if value else None
    return {"node": k, "name": g.names[k], "value": value, "type": typ or g.node_type(k),
            "words": words(g.names[k]), "numbers": numbers(g.names[k]), "sections": g.secs.get(k, set())}


def _pair_type(ta, tb):
    """(compatible, type of the pair)."""
    a = None if ta in _UNTYPED else ta
    b = None if tb in _UNTYPED else tb
    if a and b and a != b:
        return False, None
    return True, a or b


def code_same(a: dict, b: dict) -> bool | None:
    """Same meaning by code (dates, numbers, numbers in names), or None: ask the SLM."""
    if a["value"] and b["value"]:
        return compatible(a["value"], b["value"])
    if a["numbers"] and b["numbers"]:
        if Counter(a["numbers"]) != Counter(b["numbers"]):
            return False
        if norm(_NUMBER.sub(" ", a["name"])) == norm(_NUMBER.sub(" ", b["name"])):
            return True
    return None


class SectionDiff:
    """The graph diff of one changed section. Two rounds of yes/no questions:
    entity_prompts() -> set_entity_answers() -> edge_prompts() ->
    set_edge_answers() -> findings()."""

    def __init__(self, g_old: EntityGraph, g_new: EntityGraph, old_section: str, new_section: str,
                 hunks: list[dict], new_text: str, embed_fn, w_embed: float = 0.3, w_char: float = 0.7,
                 w_neighbor: float = 0.5, pair_threshold: float = 0.6, edge_merge_threshold: float = 0.95,
                 max_edges: int = 8):
        self.g_old, self.g_new, self.hunks, self.new_text = g_old, g_new, hunks, new_text
        self.old_section, self.new_section = old_section, new_section
        self.embed_fn, self.edge_merge_threshold, self.max_edges = embed_fn, edge_merge_threshold, max_edges
        self.changed = _changed_words(hunks)
        self.eo = {k: _node(g_old, k) for k in g_old.names}
        self.en = {k: _node(g_new, k) for k in g_new.names}
        self.touch_o = {k: self._touched(e, "old") for k, e in self.eo.items()}
        self.touch_n = {k: self._touched(e, "new") for k, e in self.en.items()}

        # 1. merge: identical nodes, on the same footing on both sides (both in the
        #    edited section, or both context only: an old commander still in the
        #    vk infobox must not hide that the section now names another one)
        in_o = {k: old_section in e["sections"] for k, e in self.eo.items()}
        in_n = {k: new_section in e["sections"] for k, e in self.en.items()}
        self.identical = {k: k for k in self.eo if k in self.en and in_o[k] == in_n[k]}
        # 2. pair: mix score, one to one, between nodes of the edited section
        rest_o = [k for k in self.eo if k not in self.identical and in_o[k]]
        rest_n = [k for k in self.en if k not in self.identical and in_n[k]]
        vec = self._embed_names(rest_o, rest_n)
        cands = []
        for a in rest_o:
            na = g_old.neighbors(a)
            for b in rest_n:
                ok, t = _pair_type(self.eo[a]["type"], self.en[b]["type"])
                if not ok:
                    continue
                c = char_sim(self.eo[a]["name"], self.en[b]["name"])
                e = _dot(vec[("o", a)], vec[("n", b)]) if vec else c
                nb = g_new.neighbors(b)
                jac = len(na & nb) / len(na | nb) if na | nb else 0.0
                score = w_embed * e + w_char * c + w_neighbor * jac
                if score >= pair_threshold:
                    cands.append((score, a, b, t))
        self.pairs, used_o, used_n = [], set(), set()
        for score, a, b, t in sorted(cands, key=lambda x: (-x[0], x[1], x[2])):
            if a in used_o or b in used_n:
                continue
            used_o.add(a)
            used_n.add(b)
            self.pairs.append({"old": a, "new": b, "type": t, "score": round(score, 3), "same": None,
                               "checked_by": None})
        # 3. check: code first, the SLM for the rest
        self.entity_jobs = []
        for p in self.pairs:
            a, b = self.eo[p["old"]], self.en[p["new"]]
            if not (self.touch_o[p["old"]] or self.touch_n[p["new"]]):
                continue                                   # not an edit: extraction wording only
            if p["type"] not in TYPE_TO_LABEL:
                continue                                   # no conflict label for this type
            same = code_same(a, b)
            if same is not None:
                p["same"], p["checked_by"] = same, "code"
            else:
                self.entity_jobs.append(p)
        self.edge_jobs = []
        self.n_multi_edges = 0

    # ---- helpers ----
    def _touched(self, e: dict, side: str) -> bool:
        k = 0 if side == "old" else 1
        return any(_contains(words(h[side]), e["words"]) and set(e["words"]) & self.changed[i][k]
                   for i, h in enumerate(self.hunks))

    def _embed_names(self, rest_o, rest_n) -> dict:
        if self.embed_fn is None or not rest_o or not rest_n:
            return {}
        keys = [("o", k) for k in rest_o] + [("n", k) for k in rest_n]
        names = [self.eo[k]["name"] if s == "o" else self.en[k]["name"] for s, k in keys]
        return {key: _unit(v) for key, v in zip(keys, self.embed_fn(names))}

    def _edge_lines(self, g: EntityGraph, k: str) -> str:
        lines = []
        for n in sorted(g.neighbors(k)):
            for src, rel, _ in sorted(g.edge(k, n)["items"]):
                a, b = (k, n) if src == k else (n, k)
                lines.append(f"- {g.names[a]} — {rel} — {g.names[b]}")
        return "\n".join(lines[:self.max_edges]) or "- (nothing else)"

    # ---- round 1: entity pairs ----
    def entity_prompts(self, title: str) -> list[str]:
        return [SAME_ENTITY_PROMPT.format(section=self.new_section, title=title, old=self.eo[p["old"]]["name"],
                                          new=self.en[p["new"]]["name"], type=p["type"],
                                          old_edges=self._edge_lines(self.g_old, p["old"]),
                                          new_edges=self._edge_lines(self.g_new, p["new"]))
                for p in self.entity_jobs]

    def set_entity_answers(self, answers: list) -> None:
        for p, ans in zip(self.entity_jobs, answers):
            p["same"], p["checked_by"] = (True if ans is None else ans), "slm"
            p["unanswered"] = ans is None

    # ---- round 2: statements between joined nodes ----
    def edge_prompts(self, title: str) -> list[str]:
        to_old = {b: a for a, b in self.identical.items()}
        to_old.update({p["new"]: p["old"] for p in self.pairs if p["same"] is not False})
        groups: dict[tuple, list] = {}
        for side, g, m in (("old", self.g_old, None), ("new", self.g_new, to_old)):
            for (x, y), e in g.edges.items():
                if m is not None and (x not in m or y not in m):
                    continue
                jx, jy = (x, y) if m is None else (m[x], m[y])
                for src, rel, ev in e["items"]:
                    groups.setdefault(tuple(sorted((jx, jy))), []).append(
                        {"side": side, "src": src if m is None else m[src], "rel": rel, "evidence": ev,
                         "sections": e["sections"], "names": (g.names[src], g.names[y if src == x else x])})
        jobs = []
        for items in groups.values():
            if not {i["side"] for i in items} >= {"old", "new"}:
                continue
            vec = {}
            if self.embed_fn is not None:
                rels = list(dict.fromkeys(i["rel"] for i in items))
                vec = {r: _unit(v) for r, v in zip(rels, self.embed_fn(rels))}

            def sim(r1, r2):
                return 1.0 if norm(r1) == norm(r2) else (_dot(vec[r1], vec[r2]) if vec else 0.0)

            parent = list(range(len(items)))

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    if items[i]["src"] == items[j]["src"] and \
                            sim(items[i]["rel"], items[j]["rel"]) > self.edge_merge_threshold:
                        parent[find(j)] = find(i)
            merged: dict[int, list] = {}
            for i, it in enumerate(items):
                merged.setdefault(find(i), []).append(it)
            if len(merged) > 1:
                self.n_multi_edges += 1
            only = {s: [grp[0] for grp in merged.values() if {i["side"] for i in grp} == {s}] for s in ("old", "new")}
            if not only["old"] or not only["new"]:
                continue
            for o in only["old"]:
                if not (self._edge_touched(o, "old") or any(self._edge_touched(n, "new") for n in only["new"])):
                    continue                               # not an edit
                if self.old_section not in o["sections"] and \
                        not any(self.new_section in n["sections"] for n in only["new"]):
                    continue                               # infobox context only
                n = max(only["new"], key=lambda it: sim(o["rel"], it["rel"]))
                jobs.append({"old": o, "new": n, "same": None})
        self.edge_jobs = jobs
        return [SAME_RELATION_PROMPT.format(section=self.new_section, title=title, old=self._statement(j["old"]),
                                            new=self._statement(j["new"])) for j in jobs]

    @staticmethod
    def _statement(it: dict) -> str:
        s = f"{it['names'][0]} — {it['rel']} — {it['names'][1]}"
        return s + (f' (text: "{it["evidence"]}")' if it["evidence"] else "")

    def _edge_touched(self, it: dict, side: str) -> bool:
        k = 0 if side == "old" else 1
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
        for j, ans in zip(self.edge_jobs, answers):
            j["same"] = True if ans is None else ans
            j["unanswered"] = ans is None

    # ---- labels ----
    def findings(self) -> list[dict]:
        out = []
        for p in self.pairs:
            if p["same"] is False:
                out.append({"rule": f"pair_{p['checked_by']}", "label": f"{TYPE_TO_LABEL[p['type']]}_CONFLICT",
                            "old": self.eo[p["old"]]["name"], "new": self.en[p["new"]]["name"], "type": p["type"],
                            "score": p["score"]})
        paired = set(self.identical) | {p["old"] for p in self.pairs}
        new_words = words(self.new_text)
        new_values = [e["value"] for e in self.en.values() if e["value"]]
        for k, e in self.eo.items():
            if k in paired or not self.touch_o[k] or self.old_section not in e["sections"]:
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
        for j in self.edge_jobs:
            if j["same"] is False:
                out.append({"rule": "relation", "label": "EVENT_CONFLICT", "old": self._statement(j["old"]),
                            "new": self._statement(j["new"]), "type": "event"})
        return out

    def stats(self) -> dict:
        return {"old_nodes": len(self.eo), "new_nodes": len(self.en), "identical": len(self.identical),
                "pairs": len(self.pairs),
                "code_checks": sum(p["checked_by"] == "code" for p in self.pairs),
                "slm_entity_checks": len(self.entity_jobs), "multi_edge_pairs": self.n_multi_edges,
                "slm_edge_checks": len(self.edge_jobs),
                "unanswered": sum(bool(p.get("unanswered")) for p in self.pairs)
                + sum(bool(j.get("unanswered")) for j in self.edge_jobs)}


def section_labels(findings: list[dict]) -> list[str]:
    return list(dict.fromkeys(f["label"] for f in findings))
