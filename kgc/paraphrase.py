"""
Paraphrase gate (--label kg, --paraphrase-gate): is the revised graph of a changed
section a paraphrase of the original one? Run before the conflict rules of
kgc/graphdiff.py: a PARAPHRASE section gets that label and no rule is asked; a
NOT_PARAPHRASE section goes on to the rules, and when they find nothing the
gate's own evidence gives the label (fallback_finding).

The method of .docs/paraphase_detection.md, on the two small graphs of one edit
(facts of the changed sentences, kgc/minirag.py EntityGraph). It reads the
graphs only: the SLM questions show names and facts, never the sentences.

  1. align entities  nodes with the same normalized name are the same (one key
                     in both graphs). The others: score (name + neighbours) / 2,
                     name = embedding cosine of the names (no embedder: fuzzy
                     score), neighbours = mean best name score of their
                     neighbours, both ways; Hungarian 1:1 assignment, only
                     between compatible types, no threshold. Each assigned pair
                     is verified: dates and numbers by value (kgc/values.py),
                     the rest by the SLM ("same entity?" / "same place?", with
                     the facts of each node).
  2. relations       relation 1 (original) vs relation 2 (revised): SAME,
                     INVERSE, BOTH (symmetric), OPPOSITE (a negation lives in
                     the English relation) or NONE, asked to the SLM. Equal
                     after normalization or cosine > --edge-merge-threshold:
                     SAME by code (same direction only).
  3. triples         an original triple s and a revised d:
                       direct = both ends the same, cross = ends swapped;
                       support = max(direct * same, cross * inverse) * qualifier
                       agreement (times by value, places by alignment);
                       conflicts: QUALIFIER (time / place differ), OPPOSITE,
                       ROLE_SWAP (ends swapped, not symmetric), VALUE (same head
                       and relation, another tail, and the relation takes one
                       entity only: SLM "functional?").
  4. paths           an original triple without full support whose two ends
                     have images in the revised graph: the shortest paths
                     between the images (no direct statement, at most
                     MAX_PATH_EDGES statements, the first MAX_PATHS) ->
                     "do these facts together state it?".
  5. score           p_s = best support of s (step 3 or 4);
                     coverage = mean p_s over the ORIGINAL triples (old -> new
                     only: added detail is a paraphrase, PARAPHRASE keeps every
                     original fact); C = max conflict * (1 - p_s);
                     S = coverage * (1 - C).
  6. label           S >= --paraphrase-tau (0.8, fixed, not tuned) and no
                     citation marker [^N] of a changed original sentence lost
                     (the graphs hold no citations) -> PARAPHRASE.

SLM answers are hard (yes = 1, no = 0), so S is the share of original triples
the revision supports, 0 as soon as a conflict is confirmed. No original
triple (nothing extracted, or a pure insertion): coverage 1.
"""
from __future__ import annotations

import re
from collections import deque

from . import config as C
from .graph import _dot, _unit
from .graphdiff import (_MARKER, _node, _pair_type, _verdict, fuzzy_score, parse_yes_no)
from .minirag import TYPE_TO_LABEL, EntityGraph, canon_name
from .prompts import (PARA_ENTITY_PROMPT, PARA_ENTITY_WHAT, PARA_FUNCTIONAL_PROMPT, PARA_PATH_PROMPT,
                      PARA_PLACE_WHAT, PARA_RELATION_PROMPT)

# fixed design (not tuned): cost guards of step 4 and of the entity questions
MAX_PATH_EDGES = 3
MAX_PATHS = 3
MAX_FACTS_SHOWN = 6

_RELATION = re.compile(r"\b(SAME|INVERSE|BOTH|OPPOSITE|NONE)\b", flags=re.IGNORECASE)


def parse_relation(text: str) -> str | None:
    """SAME / INVERSE / BOTH / OPPOSITE / NONE, None when no answer is found."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    m = _RELATION.search(text)
    return None if m is None else m.group(1).upper()


def hungarian(score: list[list[float | None]]) -> list[tuple[int, int]]:
    """1:1 assignment of rows to columns with the largest total score; None =
    forbidden (never returned). O(n^3) Kuhn-Munkres with potentials."""
    n, m = len(score), len(score[0]) if score else 0
    if not n or not m:
        return []
    flip = n > m
    if flip:
        score = [list(col) for col in zip(*score)]
        n, m = m, n
    big = 1e6
    cost = [[big if s is None else -s for s in row] for row in score]
    u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [float("inf")] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], float("inf"), 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    out = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] and cost[p[j] - 1][j - 1] < big]
    return sorted((j, i) if flip else (i, j) for i, j in out)


def triples(g: EntityGraph) -> list[dict]:
    """Every statement of the graph as (head, relation, tail, qualifiers): the head
    is the node the fact was stated from; qualifiers = the (time, location) nodes it
    was stated with."""
    out = []
    for (x, y), e in sorted(g.edges.items()):
        for src, rel in sorted(e["items"]):
            qs = sorted((q for q in e.get("quals", {}).get((src, rel), set()) if any(q)), key=str)
            out.append({"h": src, "r": rel, "t": y if src == x else x, "quals": qs})
    return out


class ParaphraseCheck:
    """entity_prompts -> set_entity_answers -> relation_prompts -> set_relation_answers
    -> final_prompts -> set_final_answers -> result()."""

    def __init__(self, g_old: EntityGraph, g_new: EntityGraph, section: str, hunks: list[dict], new_text: str,
                 embed_fn, tau: float = C.PARAPHRASE_TAU, merge_threshold: float = C.EDGE_MERGE_THRESHOLD):
        self.go, self.gn, self.section, self.tau, self.merge_threshold = g_old, g_new, section, tau, merge_threshold
        self.eo = {k: _node(g_old, k) for k in g_old.names}
        self.en = {k: _node(g_new, k) for k in g_new.names}
        self.A, self.B = triples(g_old), triples(g_new)
        self.citation_lost = sorted({m for h in hunks for m in _MARKER.findall(h["old"]) if m not in (new_text or "")})
        self.embed_fn = embed_fn
        self._rel_vec = self._embed([t["r"] for t in self.A + self.B])
        self.same = {(k, k) for k in set(self.eo) & set(self.en)}     # (old node, new node) the same entity
        self.diff = set()                                             # verified different
        self.pairs = self._align()
        self.entity_jobs, self.relation_jobs, self.functional_jobs, self.path_jobs = [], [], [], []
        self._rel_answer, self._functional, self._path_yes = {}, {}, set()
        self._result = None

    # ---- 1. entity alignment ----
    def _embed(self, texts: list[str]) -> dict:
        texts = list(dict.fromkeys(t for t in texts if t))
        if self.embed_fn is None or not texts:
            return {}
        return {t: _unit(v) for t, v in zip(texts, self.embed_fn(texts))}

    def _align(self) -> list[dict]:
        old_only = sorted(k for k in self.eo if k not in self.en)
        new_only = sorted(k for k in self.en if k not in self.eo)
        if not old_only or not new_only:
            return []
        vec = self._embed([e["name"] for e in self.eo.values()] + [e["name"] for e in self.en.values()])

        def name(x, y):
            if x == y:
                return 1.0
            a, b = self.eo[x]["name"], self.en[y]["name"]
            return _dot(vec[a], vec[b]) if vec else fuzzy_score(a, b)
        na = {k: self.go.neighbors(k) for k in self.eo}
        nb = {k: self.gn.neighbors(k) for k in self.en}

        def near(x, y):
            if not na[x] or not nb[y]:
                return name(x, y)                        # no neighbours: the name alone
            sub = [[name(a, b) for b in nb[y]] for a in na[x]]
            rows = sum(max(r) for r in sub) / len(sub)
            cols = sum(max(c) for c in zip(*sub)) / len(sub[0])
            return (rows + cols) / 2
        score = [[(name(x, y) + near(x, y)) / 2 if _pair_type(self.eo[x]["type"], self.en[y]["type"])[0] else None
                  for y in new_only] for x in old_only]
        pairs = []
        for i, j in hungarian(score):
            x, y = old_only[i], new_only[j]
            pair = {"old": x, "new": y, "score": round(score[i][j], 3), "same": None, "by": "slm"}
            v = _verdict(self.eo[x]["value"], self.en[y]["value"])
            if v is True or v is False:
                pair["same"], pair["by"] = v, "value"
            elif v == "info_loss":
                pair["same"], pair["by"] = False, "season_to_month"
            elif "time" in (self.eo[x]["type"], self.en[y]["type"]):
                pair["same"], pair["by"] = None, "value"          # dates code cannot compare: not the same
            self._mark(pair)
            pairs.append(pair)
        return pairs

    def _mark(self, pair: dict) -> None:
        if pair["same"] is True:
            self.same.add((pair["old"], pair["new"]))
        elif pair["same"] is False and pair["by"] != "season_to_month":
            self.diff.add((pair["old"], pair["new"]))

    def _facts(self, g: EntityGraph, k: str) -> str:
        lines = [self._text(g, t) for t in (self.A if g is self.go else self.B)
                 if k in (t["h"], t["t"]) or any(k in q for q in t["quals"])]
        return "\n".join(f"- {s}" for s in lines[:MAX_FACTS_SHOWN]) or "- (no fact)"

    @staticmethod
    def _text(g: EntityGraph, t: dict) -> str:
        qual = []
        for tm, loc in t["quals"]:
            bits = ([f"time: {g.names[tm]}"] if tm else []) + ([f"location: {g.names[loc]}"] if loc else [])
            qual.append(", ".join(bits))
        return f"{g.names[t['h']]} — {t['r']} — {g.names[t['t']]}" + (f" ({' | '.join(qual)})" if qual else "")

    def entity_prompts(self, title: str) -> list[str]:
        self.entity_jobs = [p for p in self.pairs if p["by"] == "slm"]
        out = []
        for p in self.entity_jobs:
            place = "location" in (self.eo[p["old"]]["type"], self.en[p["new"]]["type"])
            out.append(PARA_ENTITY_PROMPT.format(section=self.section, title=title,
                                                 old=self.eo[p["old"]]["name"], new=self.en[p["new"]]["name"],
                                                 old_facts=self._facts(self.go, p["old"]),
                                                 new_facts=self._facts(self.gn, p["new"]),
                                                 what=PARA_PLACE_WHAT if place else PARA_ENTITY_WHAT))
        return out

    def set_entity_answers(self, answers: list) -> None:
        for p, a in zip(self.entity_jobs, answers):
            p["same"] = a                                     # None (no answer): neither same nor different
            self._mark(p)

    # ---- 2. relations ----
    def _m(self, x: str, y: str) -> int:
        return int((x, y) in self.same)

    def _d(self, x: str, y: str) -> int:
        return int((x, y) in self.diff)

    def _code_same(self, r1: str, r2: str) -> bool:
        if canon_name(r1) == canon_name(r2):
            return True
        return bool(self._rel_vec) and _dot(self._rel_vec[r1], self._rel_vec[r2]) > self.merge_threshold

    def _candidates(self):
        """(s, d, direct, cross, value): the pairs step 3 compares."""
        for s in self.A:
            for d in self.B:
                direct = min(self._m(s["h"], d["h"]), self._m(s["t"], d["t"]))
                cross = min(self._m(s["h"], d["t"]), self._m(s["t"], d["h"]))
                value = self._m(s["h"], d["h"]) * self._d(s["t"], d["t"])
                if direct or cross or value:
                    yield s, d, direct, cross, value

    def relation_prompts(self, title: str) -> list[str]:
        need = []
        for s, d, direct, cross, value in self._candidates():
            if cross or not self._code_same(s["r"], d["r"]):
                need.append((s["r"], d["r"]))
        self.relation_jobs = list(dict.fromkeys(need))
        return [PARA_RELATION_PROMPT.format(old=r1, new=r2) for r1, r2 in self.relation_jobs]

    def set_relation_answers(self, answers: list) -> None:
        for job, a in zip(self.relation_jobs, answers):
            self._rel_answer[job] = a

    def _relation(self, r1: str, r2: str) -> dict:
        """same / inverse / opposite in 0/1. Same direction: equal relations (code) or
        the SLM's SAME or BOTH; swapped ends: the SLM's answer only."""
        a = self._rel_answer.get((r1, r2))
        code = self._code_same(r1, r2)
        return {"same": int(code or a in ("SAME", "BOTH")), "inverse": int(a in ("INVERSE", "BOTH")),
                "opposite": int(a == "OPPOSITE" and not code), "same_cross": int(a in ("SAME", "BOTH")),
                "answer": a, "code": code}

    # ---- 3. triples ----
    def _qualifiers(self, s: dict, d: dict) -> tuple[float, int, str | None]:
        """(agreement 0-1, clash 0/1, the clashing qualifier: time / location)."""
        ts, ls = {q[0] for q in s["quals"] if q[0]}, {q[1] for q in s["quals"] if q[1]}
        td, ld = {q[0] for q in d["quals"] if q[0]}, {q[1] for q in d["quals"] if q[1]}
        parts, clash = [], None

        def t_same(a, b):
            return (a, b) in self.same or _verdict(self.eo[a]["value"], self.en[b]["value"]) is True

        def t_diff(a, b):
            return _verdict(self.eo[a]["value"], self.en[b]["value"]) is False
        if ts:
            parts.append(float(all(any(t_same(a, b) for b in td) for a in ts)))
            if td and any(all(t_diff(a, b) for b in td) for a in ts):
                clash = "time"
        if ls:
            parts.append(float(all(any((a, b) in self.same for b in ld) for a in ls)))
            if clash is None and ld and any(all((a, b) in self.diff for b in ld) for a in ls):
                clash = "location"
        return (sum(parts) / len(parts) if parts else 1.0), int(clash is not None), clash

    def _compare(self, s, d, direct, cross, value) -> dict:
        rel = self._relation(s["r"], d["r"])
        match = max(direct * rel["same"], cross * rel["inverse"])
        ok, clash, which = self._qualifiers(s, d)
        found = [(match * clash, "QUALIFIER", which),
                 (direct * rel["opposite"], "OPPOSITE", None),
                 (cross * rel["same_cross"] * (1 - rel["inverse"]), "ROLE_SWAP", None),
                 (value * rel["same"], "VALUE", None)]           # VALUE: until the "functional?" answer
        return {"s": s, "d": d, "support": match * ok, "conflicts": [f for f in found if f[0] > 0], "relation": rel}

    def _step3(self) -> list[dict]:
        return [self._compare(*c) for c in self._candidates()]

    # ---- 4. paths, and the "functional?" questions of VALUE ----
    def _image(self, x: str) -> str | None:
        if x in self.en:
            return x
        return next((y for (a, y) in self.same if a == x), None)

    def _paths(self, start: str, goal: str) -> list[list[dict]]:
        """Shortest paths of statements of the revised graph from start to goal, the
        statements between the two themselves left out."""
        edges = [t for t in self.B if {t["h"], t["t"]} != {start, goal}]
        queue, found = deque([(start, [], {start})]), []
        while queue:
            node, path, seen = queue.popleft()
            if found and len(path) >= len(found[0]) or len(path) >= MAX_PATH_EDGES:
                break
            for t in edges:
                if node not in (t["h"], t["t"]):
                    continue
                nxt = t["t"] if node == t["h"] else t["h"]
                if nxt == goal:
                    found.append(path + [t])
                elif nxt not in seen:
                    queue.append((nxt, path + [t], seen | {nxt}))
        found.sort(key=lambda p: [self._text(self.gn, t) for t in p])
        return found[:MAX_PATHS]

    def final_prompts(self, title: str) -> list[str]:
        self._cmp = self._step3()
        best = {id(s): 0.0 for s in self.A}
        for c in self._cmp:
            best[id(c["s"])] = max(best[id(c["s"])], c["support"])
        self.functional_jobs = list(dict.fromkeys(
            (c["s"]["h"], c["s"]["r"], c["s"]["t"]) for c in self._cmp
            if best[id(c["s"])] < 1 and any(k == "VALUE" for _, k, _ in c["conflicts"])))
        self.path_jobs = []
        for s in self.A:
            if best[id(s)] >= 1:
                continue
            h, t = self._image(s["h"]), self._image(s["t"])
            if h is None or t is None:
                continue
            for path in self._paths(h, t):
                self.path_jobs.append({"s": s, "path": path})
        out = []
        for h, r, t in self.functional_jobs:
            s = next(x for x in self.A if (x["h"], x["r"], x["t"]) == (h, r, t))
            out.append(PARA_FUNCTIONAL_PROMPT.format(title=title, fact=self._text(self.go, s), head=self.go.names[h],
                                                     relation=r, tail=self.go.names[t]))
        for j in self.path_jobs:
            out.append(PARA_PATH_PROMPT.format(section=self.section, title=title,
                                               path="\n".join(f"- {self._text(self.gn, t)}" for t in j["path"]),
                                               claim=self._text(self.go, j["s"])))
        return out

    def set_final_answers(self, answers: list) -> None:
        nf = len(self.functional_jobs)
        for job, a in zip(self.functional_jobs, answers[:nf]):
            self._functional[job] = a
        for j, a in zip(self.path_jobs, answers[nf:]):
            j["entails"] = a
            if a:
                self._path_yes.add(id(j["s"]))

    # ---- 5-6. score and label ----
    def result(self) -> dict:
        if self._result is not None:
            return self._result
        cmp = getattr(self, "_cmp", None)
        if cmp is None:
            cmp = self._cmp = self._step3()
        p = {id(s): 0.0 for s in self.A}
        for c in cmp:
            p[id(c["s"])] = max(p[id(c["s"])], c["support"])
        for k in self._path_yes:
            p[k] = 1.0
        coverage = sum(p.values()) / len(p) if p else 1.0
        worst = None
        for c in cmp:
            s = c["s"]
            for score, kind, which in c["conflicts"]:
                if kind == "VALUE" and not self._functional.get((s["h"], s["r"], s["t"])):
                    continue
                val = score * (1 - p[id(s)])
                if val > 0 and (worst is None or val > worst["score"]):
                    worst = {"score": val, "kind": kind, "qualifier": which,
                             "old": self._text(self.go, s), "new": self._text(self.gn, c["d"]),
                             "type": self.eo[s["t"]]["type"]}
        conflict = worst["score"] if worst else 0.0
        score = coverage * (1 - conflict)
        label = "PARAPHRASE" if score >= self.tau and not self.citation_lost else "NOT_PARAPHRASE"
        self._result = {
            "label": label, "score": round(score, 4), "coverage": round(coverage, 4),
            "conflict": round(conflict, 4), "tau": self.tau, "worst_conflict": worst,
            "citation_lost": self.citation_lost,
            "unsupported": [self._text(self.go, s) for s in self.A if p[id(s)] < 1],
            "triples": [len(self.A), len(self.B)],
            "aligned": [[self.eo[q["old"]]["name"], self.en[q["new"]]["name"], q["score"], q["same"], q["by"]]
                        for q in self.pairs],
        }
        return self._result

    @property
    def is_paraphrase(self) -> bool:
        return self.result()["label"] == "PARAPHRASE"

    def fallback_finding(self) -> dict:
        """The label of a NOT_PARAPHRASE section where the conflict rules found
        nothing: the gate's confirmed conflict (by type), else INFO_LOSS (an
        original triple the revision does not support, or a lost citation)."""
        r = self.result()
        w = r["worst_conflict"]
        if w:
            if w["kind"] == "QUALIFIER":
                label = "TIME_CONFLICT" if w["qualifier"] == "time" else "LOCATION_CONFLICT"
            elif w["kind"] == "VALUE" and w["type"] in TYPE_TO_LABEL:
                label = f"{TYPE_TO_LABEL[w['type']]}_CONFLICT"
            else:
                label = "EVENT_CONFLICT"
            return {"rule": f"paraphrase_{w['kind'].lower()}", "label": label, "decided_by": "paraphrase_gate",
                    "old": w["old"], "new": w["new"], "type": w["type"], "hunk": None}
        return {"rule": "paraphrase_unsupported", "label": "INFO_LOSS", "decided_by": "paraphrase_gate",
                "old": (r["unsupported"] or r["citation_lost"] or [None])[0], "new": None, "type": None, "hunk": None}

    def stats(self) -> dict:
        r = self.result()
        return {"paraphrase_checked": 1, "paraphrase_sections": int(r["label"] == "PARAPHRASE"),
                "slm_paraphrase_entity_checks": len(self.entity_jobs),
                "slm_paraphrase_relation_checks": len(self.relation_jobs),
                "slm_paraphrase_functional_checks": len(self.functional_jobs),
                "slm_paraphrase_path_checks": len(self.path_jobs)}
