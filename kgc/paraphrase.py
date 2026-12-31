"""
Paraphrase gate (--label kg, --paraphrase-gate): is the revision of a changed
section a paraphrase? Run before the conflict rules of kgc/graphdiff.py: a
PARAPHRASE section gets that label and no rule is asked; a NOT_PARAPHRASE
section goes on to the rules, and when they find nothing the gate's own
evidence gives the label (fallback_finding).

No SLM question: embeddings and token distances only, with the thresholds the
graph alignment already uses (fixed, not tuned on the gold labels).

A paraphrase rewords a passage but keeps its content units (dates, numbers,
names, citations); a conflict keeps the wording and changes one unit. So the
gate checks that the meaning and the units of the original changed sentences
are still there, not how many triples match (the relations are the part two
extractions word most differently).

  meaning   (text) every original changed sentence has a revised sentence, or
            the whole revised text of its hunk, with an embedding cosine >
            NODE_ASK_THRESHOLD (0.75); without an embedder, the word overlap
            (Dice, any order) > NODE_FUZZY_THRESHOLD (0.5). Catches a deleted
            sentence or one that now says something else.
  units     (KG) the typed nodes of the original graph (PERSON, LOCATION,
            EVENT, dates, quantities; OTHER phrases are left out: they are the
            wording) and the citation markers of the changed sentences.
              date / quantity: kept if a revised node has a compatible value
                (kgc/values.py, a month replaced by a season that holds it is
                the same); else changed if a revised value of the same kind is
                incompatible (a conflict); else kept if one revised sentence
                still writes it (every number of a date in that sentence).
              name: kept if the revised graph has the same normalized name,
                a revised sentence still writes it, or a revised node of a
                compatible type has name cosine > NODE_ASK_THRESHOLD and fuzzy
                score > NODE_FUZZY_THRESHOLD and the same numbers in its name
                ("Sư đoàn 304" is not kept by "Sư đoàn 308").
              citation [^N]: kept if the revised section still has it.
  score     S = (share of sentences whose meaning is kept)
                * (share of units kept) * (0 if a value changed else 1).
            S >= --paraphrase-tau (0.8) and no citation lost -> PARAPHRASE.
            No original sentence (a pure insertion): S = 1 (added detail).
"""
from __future__ import annotations

import re
from collections import Counter

from . import config as C
from .graph import _dot, _unit
from .graphdiff import _MARKER, _mentioned, _node, _pair_type, _verdict, fuzzy_score, words
from .minirag import TYPE_TO_LABEL, EntityGraph
from common.diff import split_sentences

_DIGITS = re.compile(r"\d+")
_UNIT_TYPES = ("person", "location", "event", "time", "quantity")


def _digits(name: str) -> set:
    return set(_DIGITS.findall(re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", name or "")))


def dice(a: list[str], b: list[str]) -> float:
    """Word overlap 2|A∩B| / (|A| + |B|) of two word lists (counted with repeats), in any order."""
    ca, cb = Counter(a), Counter(b)
    total = sum(ca.values()) + sum(cb.values())
    return 2 * sum((ca & cb).values()) / total if total else 0.0


def _clean(text: str) -> str:
    return _MARKER.sub("", text or "").strip()


class ParaphraseCheck:
    """Built from the two graphs and the hunks of one changed section; result()."""

    def __init__(self, g_old: EntityGraph, g_new: EntityGraph, section: str, hunks: list[dict], new_text: str,
                 embed_fn, tau: float = C.PARAPHRASE_TAU, cos_threshold: float = C.NODE_ASK_THRESHOLD,
                 fuzzy_threshold: float = C.NODE_FUZZY_THRESHOLD):
        self.go, self.gn, self.section, self.hunks = g_old, g_new, section, hunks
        self.new_text, self.embed_fn, self.tau = new_text or "", embed_fn, tau
        self.cos_threshold, self.fuzzy_threshold = cos_threshold, fuzzy_threshold
        self.eo = {k: _node(g_old, k) for k in g_old.names}
        self.en = {k: _node(g_new, k) for k in g_new.names}
        self._result = None

    def _vectors(self, texts: list[str]) -> dict:
        texts = list(dict.fromkeys(t for t in texts if t))
        if self.embed_fn is None or not texts:
            return {}
        return {t: _unit(v) for t, v in zip(texts, self.embed_fn(texts))}

    # ---- meaning: each original changed sentence against the revised text ----
    def _meaning(self) -> list[dict]:
        olds = [(i, _clean(s)) for i, h in enumerate(self.hunks) for s in split_sentences(h["old"]) if _clean(s)]
        cands = {i: [_clean(h["new"])] for i, h in enumerate(self.hunks) if _clean(h["new"])}
        every = [_clean(s) for h in self.hunks for s in split_sentences(h["new"]) if _clean(s)]
        vec = self._vectors([s for _, s in olds] + every + [c for cs in cands.values() for c in cs])
        out = []
        for i, s in olds:
            pool = list(dict.fromkeys(every + cands.get(i, [])))
            if vec:
                best = max((_dot(vec[s], vec[c]) for c in pool), default=0.0)
                kept = best > self.cos_threshold
            else:
                a = words(s)
                best = max((dice(a, words(c)) for c in pool), default=0.0)
                kept = best > self.fuzzy_threshold
            out.append({"sentence": s, "hunk": i, "best": round(best, 3), "kept": kept})
        return out

    # ---- content units of the original graph ----
    def _units(self) -> list[dict]:
        new_sents = [words(x) for x in split_sentences(self.new_text)]

        def written(e):                            # the name, or every number of the date, in one revised sentence
            return any(_mentioned(ws, e["words"], e["date"]) for ws in new_sents)
        units = [k for k, e in self.eo.items() if e["type"] in _UNIT_TYPES]
        new_named = [k for k, e in self.en.items() if e["type"] not in ("time",)]
        vec = self._vectors([self.eo[k]["name"] for k in units] + [self.en[k]["name"] for k in new_named])
        out = []
        for k in units:
            e = self.eo[k]
            u = {"unit": e["name"], "type": e["type"], "kept": False, "by": None, "changed_to": None}
            if e["value"] is not None:
                # the value first: a compatible revised value keeps it, only incompatible ones change it
                verdicts = [(_verdict(e["value"], n["value"]), n["name"]) for n in self.en.values()
                            if n["value"] and n["value"][0] == e["value"][0]]
                changed = [n for v, n in verdicts if v is False or v == "info_loss"]
                if k in self.en or any(v is True for v, _ in verdicts):
                    u["kept"], u["by"] = True, "value"
                elif changed:
                    u["changed_to"] = changed[0]
                elif written(e):
                    u["kept"], u["by"] = True, "text"
            elif k in self.en:
                u["kept"], u["by"] = True, "name"
            elif written(e):
                u["kept"], u["by"] = True, "text"
            else:
                for n in new_named:
                    if not _pair_type(e["type"], self.en[n]["type"])[0]:
                        continue
                    a, b = e["name"], self.en[n]["name"]
                    cos = _dot(vec[a], vec[b]) if vec else None
                    if (cos is None or cos > self.cos_threshold) and fuzzy_score(a, b) > self.fuzzy_threshold \
                            and _digits(a) == _digits(b):
                        u["kept"], u["by"], u["matched"] = True, "similar", b
                        break
            out.append(u)
        for m in dict.fromkeys(m for h in self.hunks for m in _MARKER.findall(h["old"])):
            out.append({"unit": m, "type": "citation", "kept": m in self.new_text, "by": "text", "changed_to": None})
        return out

    # ---- score and label ----
    def result(self) -> dict:
        if self._result is not None:
            return self._result
        meaning, units = self._meaning(), self._units()
        m = sum(x["kept"] for x in meaning) / len(meaning) if meaning else 1.0
        c = sum(x["kept"] for x in units) / len(units) if units else 1.0
        changed = [u for u in units if u["changed_to"]]
        score = m * c * (0.0 if changed else 1.0)
        lost_citation = [u["unit"] for u in units if u["type"] == "citation" and not u["kept"]]
        label = "PARAPHRASE" if score >= self.tau and not lost_citation else "NOT_PARAPHRASE"
        self._result = {
            "label": label, "score": round(score, 4), "meaning": round(m, 4), "units": round(c, 4), "tau": self.tau,
            "changed_values": [[u["unit"], u["changed_to"], u["type"]] for u in changed],
            "lost_units": [[u["unit"], u["type"]] for u in units if not u["kept"]],
            "lost_sentences": [x["sentence"] for x in meaning if not x["kept"]],
            "citation_lost": lost_citation,
            "counts": {"sentences": len(meaning), "units": len(units)},
        }
        return self._result

    @property
    def is_paraphrase(self) -> bool:
        return self.result()["label"] == "PARAPHRASE"

    def fallback_finding(self) -> dict:
        """The label of a NOT_PARAPHRASE section where the conflict rules found
        nothing: a changed date / quantity -> TIME / QUANTITY_CONFLICT; else
        INFO_LOSS (a unit, a sentence or a citation the revision no longer has)."""
        r = self.result()
        if r["changed_values"]:
            old, new, typ = r["changed_values"][0]
            return {"rule": "paraphrase_value", "label": f"{TYPE_TO_LABEL[typ]}_CONFLICT", "decided_by": "paraphrase_gate",
                    "old": old, "new": new, "type": typ, "hunk": None}
        lost = r["citation_lost"] or [u for u, _ in r["lost_units"]] or r["lost_sentences"] or [None]
        return {"rule": "paraphrase_lost", "label": "INFO_LOSS", "decided_by": "paraphrase_gate",
                "old": lost[0], "new": None, "type": None, "hunk": None}

    def stats(self) -> dict:
        r = self.result()
        return {"paraphrase_checked": 1, "paraphrase_sections": int(r["label"] == "PARAPHRASE")}
