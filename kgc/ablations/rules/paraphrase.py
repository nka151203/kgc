"""
Paraphrase gate (--label kg, --paraphrase-gate): is the revision of a changed
section a paraphrase? Run before the conflict rules of kgc/ablations/rules/graphdiff.py: a
PARAPHRASE section gets that label and no rule is asked; a NOT_PARAPHRASE
section goes on to the rules, and when they find nothing the gate's own
evidence gives the label (fallback_finding).

On the two small graphs only (no text, no SLM), after EmbPairSim (Measuring
Graph-to-Graph Semantic Similarity in Knowledge Graphs, 2026): every entity of
one graph takes its best match in the other, and the score is the share of
entities matched. Adapted to this task:

  * old -> new only: PARAPHRASE keeps every original fact, added detail is
    allowed (EmbPairSim goes from the smaller graph to the larger one);
  * the units are the typed nodes of the original graph (PERSON, LOCATION,
    EVENT, dates, quantities); OTHER phrases and the relations are the wording
    (EmbPairSim also finds relations add noise) and are left out;
  * a date or a quantity is matched by its normalized value (kgc/graph/values.py:
    compatible -> kept, a month replaced by a season that holds it is the same;
    only incompatible values of the same kind -> changed, a conflict);
  * a name is matched by the same normalized name, or by a revised node of a
    compatible type with name cosine > NODE_ASK_THRESHOLD (0.75), fuzzy score
    of the normalized names > NODE_FUZZY_THRESHOLD (0.5) and the same numbers
    in the name ("Sư đoàn 304" is not matched by "Sư đoàn 308"); without an
    embedder, the fuzzy score and the numbers only. Not 1:1: several original
    nodes may match one revised node.

  S = (share of units matched) * (0 if a value changed else 1)
  S >= --paraphrase-tau (0.8) -> PARAPHRASE. No unit in the original graph: S = 1.
Thresholds fixed (the graph alignment's), not tuned on the gold labels.
"""
from __future__ import annotations

import re

from kgc import config as C
from kgc.util import _dot, _unit
from kgc.ablations.rules.graphdiff import _node, _pair_type, _verdict, fuzzy_score
from kgc.graph.entity_graph import TYPE_TO_LABEL, EntityGraph

_DIGITS = re.compile(r"\d+")
_UNIT_TYPES = ("person", "location", "event", "time", "quantity")


def _digits(name: str) -> set:
    return set(_DIGITS.findall(re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", name or "")))


class ParaphraseCheck:
    """Built from the two graphs of one changed section; result()."""

    def __init__(self, g_old: EntityGraph, g_new: EntityGraph, embed_fn, tau: float = C.PARAPHRASE_TAU,
                 cos_threshold: float = C.NODE_ASK_THRESHOLD, fuzzy_threshold: float = C.NODE_FUZZY_THRESHOLD):
        self.go, self.gn, self.embed_fn, self.tau = g_old, g_new, embed_fn, tau
        self.cos_threshold, self.fuzzy_threshold = cos_threshold, fuzzy_threshold
        self.eo = {k: _node(g_old, k) for k in g_old.names}
        self.en = {k: _node(g_new, k) for k in g_new.names}
        self._result = None

    def _vectors(self, texts: list[str]) -> dict:
        texts = list(dict.fromkeys(t for t in texts if t))
        if self.embed_fn is None or not texts:
            return {}
        return {t: _unit(v) for t, v in zip(texts, self.embed_fn(texts))}

    def _units(self) -> list[dict]:
        units = [k for k, e in self.eo.items() if e["type"] in _UNIT_TYPES]
        named = [k for k, e in self.en.items() if e["value"] is None]
        need = [k for k in units if self.eo[k]["value"] is None and k not in self.en]
        vec = self._vectors([self.eo[k]["name"] for k in need] + [self.en[k]["name"] for k in named]) if need else {}
        out = []
        for k in units:
            e = self.eo[k]
            u = {"unit": e["name"], "type": e["type"], "kept": False, "by": None, "changed_to": None}
            if k in self.en:
                u["kept"], u["by"] = True, "name"
            elif e["value"] is not None:
                verdicts = [(_verdict(e["value"], n["value"]), n["name"]) for n in self.en.values()
                            if n["value"] and n["value"][0] == e["value"][0]]
                if any(v is True for v, _ in verdicts):
                    u["kept"], u["by"] = True, "value"
                else:
                    changed = [n for v, n in verdicts if v is False or v == "info_loss"]
                    u["changed_to"] = changed[0] if changed else None
            else:
                for n in named:
                    if not _pair_type(e["type"], self.en[n]["type"])[0]:
                        continue
                    a, b = e["name"], self.en[n]["name"]
                    if (not vec or _dot(vec[a], vec[b]) > self.cos_threshold) \
                            and fuzzy_score(a, b) > self.fuzzy_threshold and _digits(a) == _digits(b):
                        u["kept"], u["by"], u["matched"] = True, "similar", b
                        break
            out.append(u)
        return out

    def result(self) -> dict:
        if self._result is not None:
            return self._result
        units = self._units()
        share = sum(u["kept"] for u in units) / len(units) if units else 1.0
        changed = [u for u in units if u["changed_to"]]
        score = share * (0.0 if changed else 1.0)
        self._result = {
            "label": "PARAPHRASE" if score >= self.tau else "NOT_PARAPHRASE",
            "score": round(score, 4), "units_kept": round(share, 4), "tau": self.tau, "units": len(units),
            "changed_values": [[u["unit"], u["changed_to"], u["type"]] for u in changed],
            "lost_units": [[u["unit"], u["type"]] for u in units if not u["kept"]],
            "matched": [[u["unit"], u["matched"]] for u in units if u.get("matched")],
        }
        return self._result

    @property
    def is_paraphrase(self) -> bool:
        return self.result()["label"] == "PARAPHRASE"

    def fallback_finding(self) -> dict:
        """The label of a NOT_PARAPHRASE section where the conflict rules found
        nothing: a changed date / quantity -> TIME / QUANTITY_CONFLICT; else
        INFO_LOSS (an original unit the revised graph does not have)."""
        r = self.result()
        if r["changed_values"]:
            old, new, typ = r["changed_values"][0]
            return {"rule": "paraphrase_value", "label": f"{TYPE_TO_LABEL[typ]}_CONFLICT", "decided_by": "paraphrase_gate",
                    "old": old, "new": new, "type": typ, "hunk": None}
        lost = r["lost_units"][0] if r["lost_units"] else [None, None]
        return {"rule": "paraphrase_lost", "label": "INFO_LOSS", "decided_by": "paraphrase_gate",
                "old": lost[0], "new": None, "type": lost[1], "hunk": None}

    def stats(self) -> dict:
        r = self.result()
        return {"paraphrase_checked": 1, "paraphrase_sections": int(r["label"] == "PARAPHRASE")}


def paraphrase_report(annotations, para_section, gate, tau) -> dict:
    """How well the gate's score S separates PARAPHRASE from the other labels on
    the changed paragraphs of the checked sections (each paragraph gets the S of
    its section): ROC-AUC and average precision (PR-AUC) do not depend on tau;
    precision / recall / F1 of PARAPHRASE at tau."""
    pts = []
    for a in annotations:
        if a["text_old"] == a["text_new"]:
            continue
        key = (a["doc_key"], a["rev_new_id"], para_section.get((a["doc_key"], a["rev_new_id"], int(a["paragraph_idx"]))))
        pc = gate.get(key)
        if pc is not None:
            pts.append((pc.result()["score"], pc.is_paraphrase, a["error_type"] == "PARAPHRASE"))
    pos = [s for s, _, y in pts if y]
    neg = [s for s, _, y in pts if not y]
    auc = (sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
           if pos and neg else None)
    ap, tp = 0.0, 0
    for i, (s, _, y) in enumerate(sorted(pts, key=lambda x: -x[0]), 1):
        if y:
            tp += 1
            ap += tp / i
    ap = ap / len(pos) if pos else None
    tp = sum(g and y for _, g, y in pts)
    npred = sum(g for _, g, _ in pts)
    prec = tp / npred if npred else 0.0
    rec = tp / len(pos) if pos else 0.0
    return {"tau": tau, "sections": len(gate), "paraphrase_sections": sum(pc.is_paraphrase for pc in gate.values()),
            "paragraphs": len(pts), "gold_paraphrase": len(pos),
            "roc_auc": None if auc is None else round(auc, 4), "pr_auc": None if ap is None else round(ap, 4),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}
