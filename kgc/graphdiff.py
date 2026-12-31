"""
Labels from the diff of two small graphs (--label kg). With the paraphrase gate on
(kgc/paraphrase.py, the default), only the sections it finds NOT_PARAPHRASE are
compared here.

For one changed section, the small LM has extracted (kgc/facts.py, or MiniRAG
records with --extract records) a graph of the original side G_old (the old
section) and one of the revised side G_new (the new section), from the changed
sentences only (no infobox in the prompt).

  Every fact keeps the hunks (sentence diff blocks) it was extracted from, so
  "is it in a changed sentence?" is read from where it comes from, not from
  its name being found in the text. No surface rule concludes a label: code
  decides only from typed values (normalized dates, numbers with a unit), all
  else is a yes/no question to the SLM with the original and revised sentence.

  1. merge nodes   a node is its normalized name (kgc/minirag.py canon_name:
                   NFC, no punctuation, collapsed spaces, upper case): only
                   identical normalized names are one node, inside a graph and
                   between the two graphs. No fuzzy score, no LM.
  1b. align nodes  graph alignment: an original-only and a revised-only node
                   (not time: dates are compared by value; compatible types)
                   whose names have an embedding cosine > --node-ask-threshold
                   (0.75) and a fuzzy score of the normalized names (difflib
                   ratio) > --node-fuzzy-threshold (0.5), the best
                   --node-ask-top-k (2) per original node ->
                   one yes/no SLM question ("same entity?", with the sentence
                   of each). Yes answers are matched 1:1, best cosine first,
                   and merged.
  2. merge edges   between two kept nodes, statements of the same direction
                   whose relations are equal after normalization or have
                   cosine > --edge-merge-threshold (0.95) merge.
  3. read the diff, only where the sentence diff changed words. A conflict
     label needs a decision by code or a "no" of the SLM, never a low cosine:
     substitution  an old-only node T and a new-only node U hang on the same
                   kept node by the same relation (cosine > 0.95): U took T's
                   place. pairing: the same in one hunk without a kept node.
                   A TIME or QUANTITY node is not such an anchor (a value, not
                   an entity: two places attacked in the same month are not one
                   place). LOCATION pairs are asked "same place?" (one place
                   inside the other counts as the same).
                   Decided by code only from typed values (different /
                   compatible dates, numbers with the same unit), else by the
                   SLM ("same entity?", from alignment or asked now):
                   different -> {TYPE}_CONFLICT. Dates (object or time): a
                   month replaced by a season that holds it is the same, one
                   outside it differs (DRY 11-4, RAINY 5-10, SPRING 1-3, SUMMER
                   4-7, AUTUMN 8-10, WINTER 11-12), the year must match; a season
                   replaced by a month -> INFO_LOSS (rule-based, no SLM).
     qualifiers    the same statement (between two kept nodes, merged by code)
                   stated with a time / location on both sides: qualifiers that
                   agree are matched first, the rest paired (one left on each
                   side, or the same time / the same place). Times are compared
                   by value (kgc/values.py, the same comparison as a date
                   object): they differ -> TIME_CONFLICT. Two places: "same
                   place?" -> "no" -> LOCATION_CONFLICT. A qualifier on one side
                   only gives no conflict (the removal rule may ask about it).
     statements    an original statement between two kept nodes left apart,
                   extracted from a changed sentence, and its closest revised
                   statement (either direction, cosine > --edge-ask-threshold
                   0.5): "can both be true?"; "no" -> EVENT_CONFLICT. Lower
                   cosine: unrelated.
     removal       an old-only node not replaced, from a changed sentence, that
                   the revision may no longer state: "does the revised text
                   still state this?" (its facts, the original sentence, the
                   revised text of the same hunks); "no" -> INFO_LOSS. A node
                   whose value or name is still in the new section is not
                   asked (that only spares a question, it never gives a label).
     citation      a [^N] marker of a changed original sentence gone from the
                   new section -> INFO_LOSS
     nothing       -> NO_CHANGE (PARAPHRASE)
"""
from __future__ import annotations

import difflib
import re
from collections import defaultdict

from . import config as C
from .graph import _dot, _unit
from .minirag import TYPE_TO_LABEL, EntityGraph, canon_name
from common.diff import split_sentences
from .prompts import (DELETED_TEXT, NONE_TEXT, SAME_ENTITY_PROMPT, SAME_PLACE_PROMPT, SAME_RELATION_PROMPT,
                      STILL_STATED_PROMPT)
from .values import compatible, date_numbers, date_tagged, decide, parse_value, time_shift


def fuzzy_score(a: str, b: str) -> float:
    """Character similarity (difflib ratio, 0-1) of two normalized names (canon_name)."""
    return difflib.SequenceMatcher(None, canon_name(a), canon_name(b), autojunk=False).ratio()

_WORD = re.compile(r"\[\^\d+\]|\w+", flags=re.UNICODE)
_MARKER = re.compile(r"\[\^\d+\]")
_UNTYPED = (None, "other")
_VALUE_TYPES = ("time", "quantity")         # values, not entities: never the anchor of a substitution
_YESNO = re.compile(r"\b(yes|no|có|không)\b", flags=re.IGNORECASE)


_THOUSANDS = re.compile(r"(?<=\d)[.,](?=\d{3}(?!\d))")


def words(text: str) -> list[str]:
    """Lower-case words; a thousands separator does not split a number ("1.200",
    "1,200" -> "1200"), so a quantity in the fixed form NUMBER|UNIT is found in the
    text as written. "2,5" (a decimal) stays two words, as in "2.5"."""
    return [w.casefold() for w in _WORD.findall(_THOUSANDS.sub("", text or ""))]


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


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


_date_parts = date_numbers          # known numbers of a date (both ends of an interval)
_date_tagged = date_tagged          # a season, a part of the day or a MOD: English words of the form


def _verdict(old, new):
    """Code's decision on an original and a revised value: True (the same),
    False (they differ), "info_loss" (a season replaced by a month: the month has
    no ground in the original), None (code cannot tell). A month replaced by a
    season that holds it is the same ("tháng 12/1974" -> "mùa khô 1974"), one
    outside it differs; the year must match (kgc/values.py time_shift)."""
    shift = time_shift(old, new)
    if shift is not None:
        return {"paraphrase": True, "conflict": False, "info_loss": "info_loss"}[shift]
    return decide(old, new)


def _spellings(p: int) -> set:
    """How a number of a date may be written: "5", "05"; a year also short ("1947" in "1946–47")."""
    out = {str(p), f"{p:02d}"}
    if p >= 1000:
        out.add(str(p)[-2:])
    return out


def _mentioned(seq: list[str], ws: list[str], date: list[int] | None) -> bool:
    """A name is in a text: its words in a row, or, for a date written in the fixed
    form (not as the text writes it), every known number of it ("3", "5", "1972"
    of "1972-05-03-X:X" in "ngày 3/5/1972" or "3 tháng 5 năm 1972")."""
    if date is not None:
        have = set(seq)
        return all(_spellings(p) & have for p in date)
    return _contains(seq, ws)


def _hit_words(ws: list[str], date: list[int] | None) -> set:
    """The words of a name that a changed-word set can hit."""
    return {v for p in date for v in _spellings(p)} if date is not None else set(ws)


def _node(g: EntityGraph, k: str) -> dict:
    value = parse_value(g.values.get(k))
    typ = {"date": "time", "number": "quantity"}.get(value[0]) if value else None
    return {"node": k, "name": g.names[k], "value": value, "type": typ or g.node_type(k),
            "words": words(g.names[k]), "date": _date_parts(value), "tagged": _date_tagged(value),
            "origins": g.origins.get(k)}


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
                 edge_merge_threshold: float = C.EDGE_MERGE_THRESHOLD,
                 edge_ask_threshold: float = C.EDGE_ASK_THRESHOLD,
                 node_ask_threshold: float = C.NODE_ASK_THRESHOLD, node_ask_top_k: int = C.NODE_ASK_TOP_K,
                 node_fuzzy_threshold: float = C.NODE_FUZZY_THRESHOLD):
        self.hunks, self.new_text, self.new_section = hunks, new_text, new_section
        self.embed_fn, self.edge_merge_threshold, self.edge_ask_threshold = \
            embed_fn, edge_merge_threshold, edge_ask_threshold
        self.node_ask_threshold, self.node_ask_top_k = node_ask_threshold, node_ask_top_k
        self.node_fuzzy_threshold = node_fuzzy_threshold
        self.changed = _changed_words(hunks)
        self._raw = (g_old, g_new)
        # 1. a node is its normalized name: identical names are already one node
        #    (EntityGraph keys); every other pair is the SLM's (alignment, verification)
        self._mapping = {}
        self.node_jobs, self.n_slm_node_merges, self._node_answer = [], 0, {}
        self.verify_jobs, self.removal_jobs = [], []
        self.qual_jobs, self.qual_time, self.qual_loss, self._qual_nodes = [], [], [], set()
        self._build()

    # ---- graph alignment: original-only / revised-only nodes the SLM says are the same ----
    # Candidates: not time (dates are compared by value), compatible types, name
    # cosine > node_ask_threshold and fuzzy score of the normalized names >
    # node_fuzzy_threshold, the best node_ask_top_k per original-only node.
    # Numbers in the names are not compared by code: the SLM sees both sentences.
    # Yes answers are matched 1:1, best cosine first.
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
                if not _pair_type(self.eo[a]["type"], self.en[b]["type"])[0]:
                    continue
                s = _dot(vec[self.eo[a]["name"]], vec[self.en[b]["name"]])
                if s <= self.node_ask_threshold:
                    continue
                f = fuzzy_score(self.eo[a]["name"], self.en[b]["name"])
                if f > self.node_fuzzy_threshold:
                    cands.append((s, b, f))
            for s, b, f in sorted(cands, key=lambda c: (-c[0], c[1]))[:self.node_ask_top_k]:
                self.node_jobs.append({"old": a, "new": b, "similarity": round(s, 3), "fuzzy": round(f, 3),
                                       "same": None})
        return [self._entity_prompt(title, j["old"], j["new"]) for j in self.node_jobs]

    def _entity_prompt(self, title: str, t: str, u: str, place: bool = False) -> str:
        """"Same entity?" (``place``: "same place?") with the original sentence of t and
        the revised sentence of u."""
        return (SAME_PLACE_PROMPT if place else SAME_ENTITY_PROMPT).format(section=self.new_section, title=title,
                                         old=self.eo[t]["name"], new=self.en[u]["name"],
                                         old_text=self._node_sentence(self.eo[t], "old") or NONE_TEXT,
                                         new_text=self._node_sentence(self.en[u], "new") or NONE_TEXT)

    def set_node_answers(self, answers: list) -> None:
        for j, a in zip(self.node_jobs, answers):
            j["same"] = a
            j["unanswered"] = a is None
            if a is not None:
                self._node_answer[(j["old"], j["new"])] = a          # reused by verify_prompts
        extra, used_o, used_n = {}, set(), set()
        for j in sorted((j for j in self.node_jobs if j["same"]), key=lambda j: (-j["similarity"], j["old"], j["new"])):
            if j["old"] in used_o or j["new"] in used_n:
                continue
            used_o.add(j["old"])
            used_n.add(j["new"])
            extra[j["new"]] = j["old"]                        # the revised node takes the original's key
        self.n_slm_node_merges = len(extra)
        if extra:
            self._mapping = dict(extra)
        if self.node_jobs:
            self._build()                                     # merges, and the "no" answers reused by _decide

    def _build(self) -> None:
        g_old, g_new = self._raw
        mapping = self._mapping
        self.go, self.gn = g_old.remap(mapping), g_new.remap(mapping)
        self.eo = {k: _node(self.go, k) for k in self.go.names}
        self.en = {k: _node(self.gn, k) for k in self.gn.names}
        self.kept = set(self.eo) & set(self.en)
        self.touch_o = {k: bool(self._node_hunks(e, "old")) for k, e in self.eo.items()}
        self.touch_n = {k: bool(self._node_hunks(e, "new")) for k, e in self.en.items()}
        self._vec = self._embed_relations()
        self.substitutions = self._substitutions()
        self.substitutions += self._pairings()
        self.edge_jobs, self.n_multi_edges, self._edge_groups = [], 0, []

    # ---- helpers ----
    def _node_hunks(self, e: dict, side: str) -> set:
        """The hunks with changed words on ``side`` that the node was extracted from
        (recorded with every fact). Without that record (--edit-scope section): the
        hunks that write its name and have a changed word of it."""
        k = 0 if side == "old" else 1
        if e["origins"] is not None:
            return {i for i in e["origins"] if i < len(self.hunks) and self.changed[i][k]}
        return self._touched_hunks(e["words"], side, e["date"], e["tagged"])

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
                if u in new_only and kpt in self.kept and self.en[kpt]["type"] not in _VALUE_TYPES:
                    by_kept_new.setdefault(kpt, []).append((u, rel, src == u))
        cands = []
        for x, y, src, rel in self._statements(self.go, "old"):
            for t, kpt in ((x, y), (y, x)):
                if t not in old_only or kpt not in self.kept or self.eo[kpt]["type"] in _VALUE_TYPES:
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
            same, by = self._decide(t, u, typ)
            out.append({"old": t, "new": u, "type": typ, "same": same, "by": by, "via": kpt,
                        "relation": [rel, rel2], "relation_similarity": round(s, 3)})
        return out

    def _decide(self, t: str, u: str, typ) -> tuple[bool | None, str]:
        """Do the old node t and the new node u (one in the other's place) say the
        same? Decided by code only from typed values ("value": normalized dates,
        numbers with the same unit). Else the SLM's "same entity?" answer: from graph alignment if it was asked there
        ("slm_align"), otherwise asked by verify_prompts ("slm", None until then).
        An untyped pair gives no label and is not asked."""
        v = _verdict(self.eo[t]["value"], self.en[u]["value"])
        if v == "info_loss":
            return False, "season_to_month"
        if v is not None:
            return v, "value"
        if typ not in TYPE_TO_LABEL:
            return None, "untyped"
        if (t, u) in self._node_answer:
            if typ == "location" and self._node_answer[(t, u)] is False:
                return None, "slm"           # not the same entity, maybe the same place (one inside the other)
            return self._node_answer[(t, u)], "slm_align"
        return None, "slm"

    # ---- verification: a name put in another's place, not decided by code ----
    def verify_prompts(self, title: str) -> list[str]:
        """One "same entity?" question per substitution / pairing that code could not
        decide; no answer, no label."""
        self.verify_jobs = [s for s in self.substitutions if s["same"] is None and s["by"] == "slm"]
        return [self._entity_prompt(title, s["old"], s["new"], place=s["type"] == "location")
                for s in self.verify_jobs]

    def set_verify_answers(self, answers: list) -> None:
        for s, a in zip(self.verify_jobs, answers):
            s["same"] = a                                     # None (no answer): no label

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
                for i in self._node_hunks(e, side):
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
                same, by = self._decide(t, u, key[1])
                out.append({"old": t, "new": u, "type": key[1], "same": same, "by": by, "via": None,
                            "relation": None, "relation_similarity": None if sim is None else round(sim, 3),
                            "rule": "pairing"})
        return out

    # ---- statements between two kept nodes ----
    # Same direction and relation cosine > edge_merge_threshold -> merged by code.
    # Every original statement left apart and in a changed sentence: one yes/no
    # question with the closest revised statement (either direction) whose cosine
    # is > edge_ask_threshold ("can both be true?"). Only a "no" -> EVENT_CONFLICT;
    # lower cosine: unrelated statements, no question, no label.
    def edge_prompts(self, title: str) -> list[str]:
        groups: dict[tuple, list] = {}
        for side, g in (("old", self.go), ("new", self.gn)):
            for (x, y), e in g.edges.items():
                if x not in self.kept or y not in self.kept:
                    continue
                for src, rel in e["items"]:
                    other = y if src == x else x
                    qs = sorted(e.get("quals", {}).get((src, rel), set()), key=str)
                    groups.setdefault((x, y), []).append(
                        {"side": side, "src": src, "rel": rel, "names": (g.names[src], g.names[other]),
                         "origins": e.get("origins", {}).get((src, rel)), "quals": qs,
                         "qual": self._qual_text(g, qs)})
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
                    s = self._group_similarity(grp, o, n, same_direction=False)
                    if s > self.edge_ask_threshold and (best is None or s > best[0]):
                        best = (s, n)
                if best is None:
                    continue
                if not (self._group_touched(grp, o, "old") or self._group_touched(grp, best[1], "new")):
                    continue                                   # not an edit
                jobs.append({"group": grp, "old": o, "new": best[1], "similarity": round(best[0], 3), "same": None})
        self.edge_jobs = jobs
        out = []
        for j in jobs:
            o, n = j["group"]["items"][j["old"]], j["group"]["items"][j["new"]]
            out.append(SAME_RELATION_PROMPT.format(section=self.new_section, title=title,
                                                   old=self._statement(o), new=self._statement(n),
                                                   old_text=self._sentence(o) or NONE_TEXT,
                                                   new_text=self._sentence(n) or NONE_TEXT))
        return out

    # ---- the sentence a fact comes from (the LM writes no evidence: code finds it) ----
    def _best_sentence(self, hit: set, side: str, origins) -> str:
        """The sentence of the changed text on ``side`` (the hunks in ``origins``, else
        every hunk) sharing most words with ``hit``; the first on a tie."""
        idx = sorted(i for i in origins if i < len(self.hunks)) if origins else range(len(self.hunks))
        sents = [s for i in idx for s in split_sentences(self.hunks[i][side])]
        return max(sents, key=lambda s: len(hit & set(words(s)))) if sents else ""

    def _sentence(self, it: dict) -> str:
        ends = set().union(*(_hit_words(words(n), _date_parts(parse_value(n))) for n in it["names"]))
        return self._best_sentence(ends, it["side"], it.get("origins"))

    def _node_sentence(self, e: dict, side: str) -> str:
        return self._best_sentence(_hit_words(e["words"], e["date"]), side, e["origins"])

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
        return any(self._edge_touched(grp["items"][i], side) for i in self._members(grp)[self._find(grp, root)])

    @staticmethod
    def _statement(it: dict) -> str:
        return f"{it['names'][0]} — {it['rel']} — {it['names'][1]}{it.get('qual', '')}"

    @staticmethod
    def _qual_text(g: EntityGraph, qs) -> str:
        """" (time: …, location: …)" of a statement, one group per time it is stated."""
        parts = []
        for t, loc in qs:
            bits = ([f"time: {g.names[t]}"] if t else []) + ([f"location: {g.names[loc]}"] if loc else [])
            if bits:
                parts.append(", ".join(bits))
        return f" ({' | '.join(parts)})" if parts else ""

    def _edge_touched(self, it: dict, side: str) -> bool:
        """The statement was extracted from a hunk with changed words on its side
        (recorded with every fact). Without that record (--edit-scope section): one
        sentence of a hunk names both of its ends and holds a changed word."""
        k = 0 if side == "old" else 1
        if it.get("origins") is not None:
            return any(i < len(self.hunks) and self.changed[i][k] for i in it["origins"])
        ends = [(words(n), _date_parts(parse_value(n))) for n in it["names"]]
        for i, h in enumerate(self.hunks):
            if not self.changed[i][k]:
                continue
            for sent in split_sentences(h[side]):
                sw = words(sent)
                if self.changed[i][k] & set(sw) and all(_mentioned(sw, ws, d) for ws, d in ends):
                    return True
        return False

    def set_edge_answers(self, answers: list) -> None:
        """yes -> the two statements are merged; no -> they stay apart (EVENT_CONFLICT);
        no answer -> no label."""
        for j, ans in zip(self.edge_jobs, answers):
            j["same"] = ans
            j["unanswered"] = ans is None
            if j["same"]:
                self._union(j["group"], j["old"], j["new"])

    def _relation_conflicts(self) -> list[dict]:
        """The asked statement pairs the SLM said cannot both be true."""
        self.n_multi_edges = sum(1 for grp in getattr(self, "_edge_groups", []) if len(self._members(grp)) > 1)
        return [j for j in self.edge_jobs if j["same"] is False]

    # ---- qualifiers: the time and the location of the same statement ----
    # Statements merged by code (between two kept nodes, same direction, relation
    # equal or cosine > edge_merge_threshold) and stated with qualifiers on both
    # sides. Called after edge_prompts (its groups), before removal_prompts.
    def qualifier_prompts(self, title: str) -> list[str]:
        self.qual_jobs, self.qual_time, self.qual_loss, self._qual_nodes = [], [], [], set()
        done = {(s["old"], s["new"]) for s in self.substitutions}   # already compared as a substitution
        asked = set()
        for grp in self._edge_groups:
            items = grp["items"]
            for root, ms in self._members(grp).items():
                olds = [i for i in ms if items[i]["side"] == "old"]
                news = [i for i in ms if items[i]["side"] == "new"]
                if not olds or not news:
                    continue
                if not (any(self._edge_touched(items[i], "old") for i in olds)
                        or any(self._edge_touched(items[i], "new") for i in news)):
                    continue                                   # not an edit
                hunk = _first(self._group_hunks(grp, root, "old") | self._group_hunks(grp, root, "new"))
                for (o, io), (n, jn) in self._match_quals(self._quals(items, olds), self._quals(items, news)):
                    (to, lo), (tn, ln) = o, n
                    if to and tn and to != tn and (to, tn) not in done:
                        self._qual_nodes.add(to)
                        v = _verdict(self.eo[to]["value"], self.en[tn]["value"])
                        if v is False or v == "info_loss":
                            (self.qual_time if v is False else self.qual_loss).append(
                                {"old": to, "new": tn, "items": (items[io], items[jn]), "hunk": hunk})
                    if lo and ln and lo != ln and (lo, ln) not in done:
                        self._qual_nodes.add(lo)
                        if (lo, ln) not in asked:
                            asked.add((lo, ln))
                            self.qual_jobs.append({"old": lo, "new": ln, "items": (items[io], items[jn]),
                                                   "hunk": hunk, "same": None})
        out = []
        for j in self.qual_jobs:
            io, jn = j["items"]
            po, pn = self.eo[j["old"]]["name"], self.en[j["new"]]["name"]
            out.append(SAME_PLACE_PROMPT.format(
                section=self.new_section, title=title, old=po, new=pn,
                old_text=self._best_sentence(self._ends(io) | set(words(po)), "old", io.get("origins")) or NONE_TEXT,
                new_text=self._best_sentence(self._ends(jn) | set(words(pn)), "new", jn.get("origins")) or NONE_TEXT))
        return out

    def set_qualifier_answers(self, answers: list) -> None:
        for j, a in zip(self.qual_jobs, answers):
            j["same"] = a                                     # only False (the SLM's "no") -> LOCATION_CONFLICT

    @staticmethod
    def _quals(items: list, idx: list) -> list:
        """(qualifier, item index) of the statements ``idx``: each (time node,
        location node) once, the first statement stating it."""
        out = {}
        for i in idx:
            for q in items[i]["quals"]:
                if any(q):
                    out.setdefault(q, i)
        return sorted(out.items(), key=lambda x: str(x[0]))

    def _match_quals(self, qo: list, qn: list) -> list:
        """Pairs of original / revised qualifiers of one statement to compare.
        Qualifiers that agree (times compatible or one missing, the same place or
        one missing) are matched and dropped; of the rest, one left on each side is
        a pair, else pairs share the time (compare places) or the place (compare
        times). Unpaired: no conflict."""
        def time_ok(a, b):
            return a is None or b is None or a == b or _verdict(self.eo[a]["value"], self.en[b]["value"]) in (True, None)

        def place_ok(a, b):
            return a is None or b is None or a == b
        ro, rn = list(qo), list(qn)
        for o in list(ro):
            for n in rn:
                if time_ok(o[0][0], n[0][0]) and place_ok(o[0][1], n[0][1]):
                    ro.remove(o)
                    rn.remove(n)
                    break
        if len(ro) == 1 and len(rn) == 1:
            return [(ro[0], rn[0])]
        pairs = []
        for o in ro:
            for n in rn:
                (to, lo), (tn, ln) = o[0], n[0]
                if (to and tn and time_ok(to, tn)) or (lo and lo == ln):
                    pairs.append((o, n))
                    rn.remove(n)
                    break
        return pairs

    def _ends(self, it: dict) -> set:
        return set().union(*(_hit_words(words(n), _date_parts(parse_value(n))) for n in it["names"]))

    # ---- removal: an original node gone from the revision -> "still stated?" ----
    def _removal_candidates(self) -> list[str]:
        """Old-only nodes, not replaced, from a changed original sentence, whose
        value and name the new section does not hold any more. The shortcut (value
        or name still there -> not asked) only spares a question: a label always
        needs the SLM's "no"."""
        replaced = {s["old"] for s in self.substitutions} | self._qual_nodes
        new_words = words(self.new_text)
        new_values = [e["value"] for e in self.en.values() if e["value"]]
        out = []
        for k, e in self.eo.items():
            if k in self.kept or k in replaced or not self.touch_o[k]:
                continue
            if (e["value"] is not None and any(compatible(e["value"], v) for v in new_values)) \
                    or _mentioned(new_words, e["words"], e["date"]):
                continue
            out.append(k)
        return out

    def _claims(self, k: str) -> str:
        """The original facts of node k, one per line (the node alone if it has none)."""
        lines = []
        for (x, y), e in sorted(self.go.edges.items()):
            for src, rel in sorted(e["items"]):
                qs = sorted(e.get("quals", {}).get((src, rel), set()), key=str)
                if k in (x, y) or any(k in q for q in qs):
                    other = y if src == x else x
                    lines.append(f"- {self.go.names[src]} — {rel} — {self.go.names[other]}"
                                 f"{self._qual_text(self.go, qs)}")
        return "\n".join(lines) or f"- {self.eo[k]['name']}"

    def removal_prompts(self, title: str) -> list[str]:
        self.removal_jobs = []
        for k in self._removal_candidates():
            e = self.eo[k]
            hunks = sorted(self._node_hunks(e, "old"))
            self.removal_jobs.append({"old": k, "hunks": hunks, "still": None})
        return [STILL_STATED_PROMPT.format(section=self.new_section, title=title, claims=self._claims(j["old"]),
                                           old_text=self._node_sentence(self.eo[j["old"]], "old") or NONE_TEXT,
                                           new_text=" ".join(self.hunks[i]["new"] for i in j["hunks"]
                                                             if self.hunks[i]["new"].strip()) or DELETED_TEXT)
                for j in self.removal_jobs]

    def set_removal_answers(self, answers: list) -> None:
        for j, a in zip(self.removal_jobs, answers):
            j["still"] = a                                     # only False (the SLM's "no") -> INFO_LOSS

    # ---- labels ----
    def findings(self) -> list[dict]:
        out = []
        for s in self.substitutions:
            if s["same"]:
                continue
            if s["same"] is None and s["by"] != "untyped":
                continue                                      # not decided (no SLM answer): no label
            label = f"{TYPE_TO_LABEL[s['type']]}_CONFLICT" if s["type"] in TYPE_TO_LABEL else None
            rule = s.get("rule", "substitution") if label else "substitution_untyped"
            if s["by"] == "season_to_month":
                label, rule = "INFO_LOSS", "time_season_to_month"
            out.append({"rule": rule, "label": label, "decided_by": s["by"],
                        "old": self.eo[s["old"]]["name"], "new": self.en[s["new"]]["name"], "type": s["type"],
                        "via": self.eo[s["via"]]["name"] if s["via"] else None, "relation": s["relation"],
                        "hunk": _first(self._node_hunks(self.eo[s["old"]], "old")
                                       | self._node_hunks(self.en[s["new"]], "new"))})
        for j in self.removal_jobs:
            if j["still"] is False:
                e = self.eo[j["old"]]
                out.append({"rule": "removal", "label": "INFO_LOSS", "decided_by": "slm", "old": e["name"],
                            "new": None, "type": e["type"], "hunk": _first(j["hunks"])})
        for i, h in enumerate(self.hunks):
            for m in dict.fromkeys(_MARKER.findall(h["old"])):
                if m not in self.new_text:
                    out.append({"rule": "citation", "label": "INFO_LOSS", "old": m, "new": None, "type": None,
                                "hunk": i})
        for j in self.qual_time:
            io, jn = j["items"]
            out.append({"rule": "qualifier_time", "label": "TIME_CONFLICT", "decided_by": "value",
                        "old": self.eo[j["old"]]["name"], "new": self.en[j["new"]]["name"], "type": "time",
                        "statement": [self._statement(io), self._statement(jn)], "hunk": j["hunk"]})
        for j in self.qual_loss:
            io, jn = j["items"]
            out.append({"rule": "qualifier_season_to_month", "label": "INFO_LOSS", "decided_by": "value",
                        "old": self.eo[j["old"]]["name"], "new": self.en[j["new"]]["name"], "type": "time",
                        "statement": [self._statement(io), self._statement(jn)], "hunk": j["hunk"]})
        for j in self.qual_jobs:
            if j["same"] is False:
                io, jn = j["items"]
                out.append({"rule": "qualifier_location", "label": "LOCATION_CONFLICT", "decided_by": "slm",
                            "old": self.eo[j["old"]]["name"], "new": self.en[j["new"]]["name"], "type": "location",
                            "statement": [self._statement(io), self._statement(jn)], "hunk": j["hunk"]})
        for j in self._relation_conflicts():
            grp, o, n = j["group"], j["old"], j["new"]
            out.append({"rule": "relation_slm", "label": "EVENT_CONFLICT", "decided_by": "slm",
                        "old": self._statement(grp["items"][o]), "new": self._statement(grp["items"][n]),
                        "type": "event", "similarity": j["similarity"],
                        "hunk": _first(self._group_hunks(grp, o, "old") | self._group_hunks(grp, n, "new"))})
        return out

    def _group_hunks(self, grp: dict, root: int, side: str) -> set:
        """The changed hunks the merged statements of ``root`` were extracted from."""
        k = 0 if side == "old" else 1
        # root may have been merged into another statement since (a "yes" answer): its group now
        return {i for m in self._members(grp)[self._find(grp, root)] for i in (grp["items"][m].get("origins") or ())
                if i < len(self.hunks) and self.changed[i][k]}

    def unexplained_numbers(self) -> dict:
        """Diagnostics of the extraction: changed numbers of the hunks that no node of
        that side writes (a fact the SLM did not extract, or a date it wrote without
        the year). Not a label."""
        out = {}
        for side, nodes in (("old", self.eo), ("new", self.en)):
            k = 0 if side == "old" else 1
            have = set().union(*(_hit_words(e["words"], e["date"]) for e in nodes.values())) if nodes else set()
            out[side] = sorted({w for c in self.changed for w in c[k] if w.isdigit() and w not in have})
        return out

    def stats(self) -> dict:
        return {"old_nodes": len(self.eo), "new_nodes": len(self.en), "kept_nodes": len(self.kept),
                "slm_node_checks": len(self.node_jobs),
                "slm_node_merges": self.n_slm_node_merges, "substitutions": sum(1 for x in self.substitutions if x.get("rule") != "pairing"),
                "pairings": sum(1 for x in self.substitutions if x.get("rule") == "pairing"),
                "substitutions_same_value": sum(bool(s["same"]) for s in self.substitutions),
                "decided_by_value": sum(s["by"] == "value" for s in self.substitutions),
                "slm_verify_checks": len(self.verify_jobs),
                "slm_removal_checks": len(self.removal_jobs),
                "removals_still_stated": sum(j["still"] is True for j in self.removal_jobs),
                "slm_place_checks": sum(s["type"] == "location" for s in self.verify_jobs),
                "slm_qualifier_checks": len(self.qual_jobs),
                "qualifier_time_conflicts": len(self.qual_time),
                "season_to_month": len(self.qual_loss) + sum(s["by"] == "season_to_month" for s in self.substitutions),
                "qualifier_location_conflicts": sum(j["same"] is False for j in self.qual_jobs),
                "multi_edge_pairs": self.n_multi_edges, "slm_edge_checks": len(self.edge_jobs),
                "unanswered": sum(bool(j.get("unanswered")) for j in self.edge_jobs)
                + sum(1 for j in self.node_jobs if j.get("unanswered"))
                + sum(1 for s in self.verify_jobs if s["same"] is None)
                + sum(1 for j in self.removal_jobs if j["still"] is None)
                + sum(1 for j in self.qual_jobs if j["same"] is None),
                "sections_with_unexplained_numbers": int(any(self.unexplained_numbers().values()))}


def _first(hunks) -> int | None:
    return min(hunks) if hunks else None


def section_labels(findings: list[dict], single: bool = False) -> list[str]:
    """The labels of a section, in the order of the findings. ``single`` (the
    default of every method, common/config.py MULTI_LABEL): only one, the label
    the most findings give; on a tie the one found in the earliest hunk (the
    first in the text), then the first found. No rule or label is preferred."""
    labels = list(dict.fromkeys(f["label"] for f in findings if f["label"]))
    if not single or len(labels) <= 1:
        return labels
    inf = float("inf")

    def key(lab):
        fs = [f for f in findings if f["label"] == lab]
        first = min((f["hunk"] for f in fs if f.get("hunk") is not None), default=inf)
        return (-len(fs), first, labels.index(lab))
    return [min(labels, key=key)]
