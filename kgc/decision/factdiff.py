"""
Labels from fact pairs of the two graphs (--label kg --decide facts, the default).

Input: the graph of the original side g_old and of the revised side g_new of one
changed section (kgc/graph/entity_graph.py EntityGraph, extracted from the changed
sentences), nothing else: no sentence, no section text. The citation markers
[^N] are part of the graphs (EntityGraph.citations, recorded when the graphs are
built: the original from its changed sentences, the revision from its whole
section).

A real error is most often two facts that are the same but for one slot
("Richard Nixon — was forced to resign — the presidency" ->
"Gerald Ford — was forced to resign — the presidency"); a paraphrase rewords
several slots, or slots that differ but mean the same.

  1. facts      every statement of a graph as (subject, relation, object, time,
                location), written "S — R — O (time: T, location: L)"
  2. pairs      an original fact that the revision has identically is dropped;
                each other one gets its FACT_TOP_K (3) closest revised facts by
                embedding cosine, those at or above FACT_PAIR_MIN_COS (0.6)
  3. slots      the slots of the original fact and its closest revised fact:
                the same node, a compatible value (values.py: True) or one side
                empty -> not different. No different slot (relation included)
                -> the pair is dropped. A slot is REPLACED when it is not the
                relation and its values contradict (False / season -> month) or
                its names have cosine < FACT_REPLACED_COS (0.8)
  4. filter     the SLM, FACT_BATCH (8) pairs of one section per question:
                A same / B contradiction / C about something else
  4b. in old    a pair whose closest revised fact links two other entities that
                the original graph already links (any relation) is not
                confirmed: that revised fact is in both revisions, it cannot
                stand in another fact's place. Not when both facts link the
                same two entities (only the relation / time / location differ:
                a real change of a date stays). The fact stays a candidate shown
                to the SLM; no request is added.
  5. confirm    each pair answered B, plus each pair with cosine >
                FACT_DIRECT_COS (0.85) and exactly one replaced slot whose values
                contradict, is asked alone with FACT_CONTEXT (6) other nearby
                revised facts: A no change / B one element replaced / C other
                statements
  6. one slot   only pairs confirmed B with at most one replaced slot are kept
                (two or more: most often two different facts paired by mistake)
  7. kind       the SLM names the kind of the replaced element: A person / B
                place / C date / D number / E action -> PERSON / LOCATION /
                TIME / QUANTITY / EVENT_CONFLICT
  8. merge      facts with the same replaced slot (old -> new) count once
  9. citations  a marker of the original graph missing from the revised graph
                -> INFO_LOSS
  season->month the one replaced slot is a season of the original written as a
                month in the revision (values.py: "info_loss", the month has no
                ground in the original) -> INFO_LOSS, rule-based: no question at
                all when it is the only different slot; otherwise the pair still
                needs the confirmation (B), but no kind question
  nothing left -> NO_CHANGE (PARAPHRASE)

Every question uses temperature 0; an answer with no readable letter is asked
once more (CHECK_RETRY_NOTE appended). Still unreadable: the filter passes the
pair on to the confirmation, the confirmation keeps nothing, the kind falls back
to the type of the replaced node (EVENT without one).
"""
from __future__ import annotations

import difflib
import re

from kgc import config as C
from kgc.util import _dot, _unit
from kgc.graph.entity_graph import TYPE_TO_LABEL, EntityGraph, canon_name
from kgc.decision.prompts import FACT_CONFIRM_PROMPT, FACT_FILTER_ITEM, FACT_FILTER_PROMPT, FACT_KIND_PROMPT
from kgc.graph.values import parse_value, time_shift, decide

SLOTS = ("subject", "relation", "object", "time", "location")
KINDS = {"A": "PERSON_CONFLICT", "B": "LOCATION_CONFLICT", "C": "TIME_CONFLICT", "D": "QUANTITY_CONFLICT",
         "E": "EVENT_CONFLICT"}
_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_ITEM = re.compile(r"^\W*(?:item\s*)?(\d+)\W+([A-Ca-c])(?![A-Za-z])", flags=re.MULTILINE | re.IGNORECASE)


def parse_letter(text: str, letters: str = "ABC") -> str | None:
    """One of ``letters``; None when the answer holds none. A lone letter in any
    case, else an upper-case letter standing alone ("B", "(B)", "B.", "Answer:
    B"), not the article "A" of a sentence ("A detail was reworded, so B." -> B)."""
    text = _THINK.sub("", text or "").strip()
    lone = text.rstrip(".").upper()
    if len(lone) == 1 and lone in letters:
        return lone
    m = re.match(rf"^\W*([{letters}])(?!\w)(?!\s+[a-z])", text) or \
        re.search(rf"\b([{letters}])\b(?!\s+[a-z])", text)
    return m.group(1) if m else None


def parse_items(text: str) -> dict[int, str]:
    """{item number: letter} of a batch answer ("1 A", "2: B", "Item 3 - c")."""
    return {int(n): x.upper() for n, x in _ITEM.findall(_THINK.sub("", text or ""))}


def verdict(old, new):
    """Code's decision on two typed values: True (the same), False (they differ),
    "info_loss" (a season replaced by a month), None (code cannot tell)."""
    shift = time_shift(old, new)
    if shift is not None:
        return {"paraphrase": True, "conflict": False, "info_loss": "info_loss"}[shift]
    return decide(old, new)


def facts_of(g: EntityGraph) -> list[dict]:
    """Every statement of the graph, once per (time, location) it is stated with."""
    out = []
    for (x, y), e in sorted(g.edges.items()):
        for src, rel in sorted(e["items"]):
            other = y if src == x else x
            origins = e.get("origins", {}).get((src, rel))
            for t, loc in sorted(e.get("quals", {}).get((src, rel)) or {(None, None)}, key=str):
                f = {"subject": src, "relation": rel, "object": other, "time": t, "location": loc,
                     "origins": origins}
                f["key"] = (src, canon_name(rel), other, t, loc)
                f["text"] = fact_text(g, f)
                out.append(f)
    return out


def fact_text(g: EntityGraph, f: dict) -> str:
    q = ([f"time: {g.names[f['time']]}"] if f["time"] else []) + \
        ([f"location: {g.names[f['location']]}"] if f["location"] else [])
    return f"{g.names[f['subject']]} — {f['relation']} — {g.names[f['object']]}" + (f" ({', '.join(q)})" if q else "")


class FactDiff:
    """The fact-pair diff of one changed section: filter_prompts() ->
    set_filter_answers() -> confirm_prompts() -> set_confirm_answers() ->
    kind_prompts() -> set_kind_answers() -> findings(). Every *_prompts(retry=True)
    asks again only the items left without a readable answer."""

    def __init__(self, g_old: EntityGraph, g_new: EntityGraph, embed_fn, hunks=None,
                 min_cos: float = C.FACT_PAIR_MIN_COS, top_k: int = C.FACT_TOP_K,
                 replaced_cos: float = C.FACT_REPLACED_COS, direct_cos: float = C.FACT_DIRECT_COS,
                 context: int = C.FACT_CONTEXT, batch: int = C.FACT_BATCH):
        self._raw, self.go, self.gn, self.hunks = (g_old, g_new), g_old, g_new, hunks
        self.node_jobs = []                                  # (the viewer reads it, as for SectionDiff)
        self.embed_fn, self.batch, self.direct_cos = embed_fn, batch, direct_cos
        self.old, self.new = facts_of(g_old), facts_of(g_new)
        self._old_ends = {(f["subject"], f["object"]) for f in self.old}   # entity pairs the original links
        new_keys = {f["key"] for f in self.new}
        rest = [f for f in self.old if f["key"] not in new_keys]
        self.n_identical, self.n_no_match, self.n_no_slot = len(self.old) - len(rest), 0, 0
        self.pairs = []
        if not rest or not self.new:
            self.n_no_match = len(rest)
            return
        sim = self._similarity([f["text"] for f in rest], [f["text"] for f in self.new])
        names = self._name_vectors()
        for a, row in zip(rest, sim):
            ranked = sorted(range(len(self.new)), key=lambda j: (-row[j], j))
            cands = [j for j in ranked[:top_k] if row[j] >= min_cos]
            if not cands:
                self.n_no_match += 1
                continue
            b = self.new[cands[0]]
            diffs = self._slots(a, b, names, replaced_cos)
            if not diffs:
                self.n_no_slot += 1
                continue
            replaced = [d for d in diffs if d["replaced"]]
            season = len(replaced) == 1 and replaced[0]["verdict"] == "info_loss"
            self.pairs.append({"old": a, "new": b, "cands": [self.new[j] for j in cands],
                               "near": [self.new[j] for j in ranked if j != cands[0]][:context],
                               "similarity": round(row[cands[0]], 3), "diffs": diffs, "replaced": replaced,
                               # a season written as a month: INFO_LOSS by rule; asked nothing when nothing else differs
                               "season_to_month": season, "rule_only": season and len(diffs) == 1,
                               "filter": None, "confirm": None, "kind": None, "kind_by": None})
        self._jobs = []

    # ---- similarity: embedding cosine, or the difflib ratio without an embedder ----
    def _similarity(self, a: list[str], b: list[str]) -> list[list[float]]:
        if self.embed_fn is None:
            return [[difflib.SequenceMatcher(None, x, y, autojunk=False).ratio() for y in b] for x in a]
        texts = list(dict.fromkeys(a + b))
        vec = {t: _unit(v) for t, v in zip(texts, self.embed_fn(texts))}
        return [[_dot(vec[x], vec[y]) for y in b] for x in a]

    def _name_vectors(self) -> dict:
        if self.embed_fn is None:
            return {}
        names = list(dict.fromkeys([self.go.names[k] for k in self.go.names] + [self.gn.names[k] for k in self.gn.names]))
        return {n: _unit(v) for n, v in zip(names, self.embed_fn(names))} if names else {}

    def _name_cos(self, a: str, b: str, names: dict) -> float:
        if not names:
            return difflib.SequenceMatcher(None, canon_name(a), canon_name(b), autojunk=False).ratio()
        return _dot(names[a], names[b])

    def _slots(self, a: dict, b: dict, names: dict, replaced_cos: float) -> list[dict]:
        """The different slots of the original fact a and the revised fact b."""
        out = []
        for s in SLOTS:
            if s == "relation":
                if canon_name(a[s]) != canon_name(b[s]):
                    out.append({"slot": s, "old": a[s], "new": b[s], "replaced": False, "verdict": None,
                                "type": None})
                continue
            ka, kb = a[s], b[s]
            if ka is None or kb is None or ka == kb:
                continue
            v = verdict(parse_value(self.go.values.get(ka)), parse_value(self.gn.values.get(kb)))
            if v is True:
                continue
            na, nb = self.go.names[ka], self.gn.names[kb]
            cos = self._name_cos(na, nb, names)
            out.append({"slot": s, "old": na, "new": nb, "old_node": ka, "new_node": kb, "verdict": v,
                        "cosine": round(cos, 3), "replaced": v is False or v == "info_loss" or cos < replaced_cos,
                        "type": self.go.node_type(ka) or self.gn.node_type(kb)})
        return out

    # ---- 4. filter: FACT_BATCH pairs per question ----
    def filter_prompts(self, retry: bool = False) -> list[str]:
        idx = [i for i, p in enumerate(self.pairs) if not p["rule_only"] and (not retry or p["filter"] is None)]
        self._jobs = [idx[i:i + self.batch] for i in range(0, len(idx), self.batch)]
        out = []
        for job in self._jobs:
            items = "\n\n".join(FACT_FILTER_ITEM.format(n=n, old=self.pairs[i]["old"]["text"],
                                                        new="\n".join(f"NEW: {c['text']}" for c in self.pairs[i]["cands"]))
                                for n, i in enumerate(job, 1))
            out.append(FACT_FILTER_PROMPT.format(items=items) + (C.CHECK_RETRY_NOTE_BATCH if retry else ""))
        return out

    def set_filter_answers(self, answers: list) -> None:
        for job, ans in zip(self._jobs, answers):
            for n, i in enumerate(job, 1):
                if ans and ans.get(n):
                    self.pairs[i]["filter"] = ans[n]

    # ---- 5. confirmation, one pair per question ----
    def _direct(self, p: dict) -> bool:
        """Asked without a B of the filter: a close pair with one replaced slot whose values contradict."""
        r = p["replaced"]
        return p["similarity"] > self.direct_cos and len(r) == 1 and r[0]["verdict"] is False

    def _already_in_old(self, p: dict) -> bool:
        """The closest revised fact links two entities the original graph already
        links (by any relation), and not the two entities of the original fact."""
        new = (p["new"]["subject"], p["new"]["object"])
        if new == (p["old"]["subject"], p["old"]["object"]):
            return False                 # only the relation / time / location differ: kept
        return new in self._old_ends

    def confirm_candidates(self) -> list[int]:
        # a filter answer still unreadable after the retry passes the pair on
        return [i for i, p in enumerate(self.pairs)
                if not p["rule_only"] and (p["filter"] in ("B", None) or self._direct(p))
                and not self._already_in_old(p)]

    def confirm_prompts(self, retry: bool = False) -> list[str]:
        self._jobs = [i for i in self.confirm_candidates() if not retry or self.pairs[i]["confirm"] is None]
        return [FACT_CONFIRM_PROMPT.format(old=self.pairs[i]["old"]["text"], new=self.pairs[i]["new"]["text"],
                                           near="\n".join(f"- {f['text']}" for f in self.pairs[i]["near"]) or "(none)")
                + (C.CHECK_RETRY_NOTE if retry else "") for i in self._jobs]

    def set_confirm_answers(self, answers: list) -> None:
        for i, a in zip(self._jobs, answers):
            if a is not None:
                self.pairs[i]["confirm"] = a

    # ---- 6. one replaced slot at most; 7. the kind of the replaced element ----
    def kept(self) -> list[int]:
        return [i for i, p in enumerate(self.pairs)
                if p["rule_only"] or (p["confirm"] == "B" and len(p["replaced"]) <= 1)]

    def kind_prompts(self, retry: bool = False) -> list[str]:
        self._jobs = [i for i in self.kept() if not self.pairs[i]["season_to_month"]
                      and (not retry or self.pairs[i]["kind"] is None)]
        return [FACT_KIND_PROMPT.format(old=self.pairs[i]["old"]["text"], new=self.pairs[i]["new"]["text"])
                + (C.CHECK_RETRY_NOTE if retry else "") for i in self._jobs]

    def set_kind_answers(self, answers: list) -> None:
        for i, a in zip(self._jobs, answers):
            if a in KINDS:
                self.pairs[i]["kind"], self.pairs[i]["kind_by"] = KINDS[a], "slm"

    def _fallback_kind(self, p: dict) -> str:
        t = p["replaced"][0]["type"] if p["replaced"] else None
        return f"{TYPE_TO_LABEL[t]}_CONFLICT" if t in TYPE_TO_LABEL else "EVENT_CONFLICT"

    # ---- 8. merge; 9. citations ----
    def findings(self) -> list[dict]:
        out, seen = [], set()
        for i in self.kept():
            p = self.pairs[i]
            if p["season_to_month"]:
                p["kind"], p["kind_by"] = "INFO_LOSS", "value"
            elif p["kind"] is None:
                p["kind"], p["kind_by"] = self._fallback_kind(p), "node_type"
            r = p["replaced"][0] if p["replaced"] else None
            key = (r["old_node"], r["new_node"]) if r else (p["old"]["text"], p["new"]["text"])
            if key in seen:
                continue
            seen.add(key)
            origins = p["old"]["origins"] or p["new"]["origins"]
            out.append({"rule": "fact_season_to_month" if p["season_to_month"] else "fact_pair",
                        "label": p["kind"], "decided_by": p["kind_by"],
                        "old": p["old"]["text"], "new": p["new"]["text"],
                        "replaced": [r["slot"], r["old"], r["new"]] if r else None,
                        "slots": [d["slot"] for d in p["diffs"]], "similarity": p["similarity"],
                        "filter": p["filter"], "confirm": p["confirm"],
                        "hunk": min(origins) if origins else None})
        new_marks = set(getattr(self.gn, "citations", {}))
        for m, hs in sorted(getattr(self.go, "citations", {}).items()):
            if m not in new_marks:
                out.append({"rule": "citation", "label": "INFO_LOSS", "old": m, "new": None,
                            "hunk": min(hs) if hs else None})
        return out

    def stats(self) -> dict:
        ps = self.pairs
        conf = self.confirm_candidates()
        return {"fact_old": len(self.old), "fact_new": len(self.new), "fact_identical": self.n_identical,
                "fact_no_match": self.n_no_match, "fact_no_slot": self.n_no_slot, "fact_pairs": len(ps),
                **{f"fact_filter_{x}": sum(p["filter"] == x for p in ps) for x in "ABC"},
                "fact_filter_unanswered": sum(p["filter"] is None for p in ps),
                "fact_direct": sum(1 for i in conf if ps[i]["filter"] != "B" and self._direct(ps[i])),
                "fact_already_in_old": sum(1 for p in ps if (p["filter"] in ("B", None) or self._direct(p))
                                           and self._already_in_old(p)),
                "fact_confirm_asked": len(conf),
                **{f"fact_confirm_{x}": sum(ps[i]["confirm"] == x for i in conf) for x in "ABC"},
                "fact_confirm_unanswered": sum(ps[i]["confirm"] is None for i in conf),
                "fact_multi_slot_dropped": sum(1 for p in ps if p["confirm"] == "B" and len(p["replaced"]) > 1),
                "fact_kind_asked": sum(1 for i in self.kept() if not ps[i]["season_to_month"]),
                "fact_kind_fallback": sum(1 for i in self.kept() if ps[i]["kind_by"] == "node_type"),
                "fact_season_to_month": sum(1 for i in self.kept() if ps[i]["season_to_month"]),
                "fact_season_to_month_unasked": sum(1 for p in ps if p["rule_only"]),
                "citations_lost": sum(1 for m in getattr(self.go, "citations", {})
                                      if m not in getattr(self.gn, "citations", {}))}
