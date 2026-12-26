"""
Standard evaluation on the HKGC annotation, shared by every CDC method.

The annotation is respected as is:
  * unit  = one annotation row = (doc_key, rev_new_id, paragraph_idx)
  * gold  = the row's ``error_type`` (8 labels) and ``semantic_transition``
            (3 labels), unchanged: no unit is dropped, no label is merged or
            removed. Rows whose labelled edit is not visible in the text
            (text_old == text_new) are kept and only reported in ``data_notes``.

A method gives, for every unit it can, a *set* of error_type labels; a unit
without a prediction counts as {"NONE"}. Scoring is set-based against the
single gold label, so a method that predicts several labels for a paragraph is
charged a false positive for every wrong one:
  per label  tp: label in pred and == gold, fp: in pred and != gold,
             fn: == gold and not in pred
  accuracy   pred == {gold}
"""
from __future__ import annotations

from collections import Counter, defaultdict

LABELS = ["NONE", "PARAPHRASE", "TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT",
          "QUANTITY_CONFLICT", "LOCATION_CONFLICT", "INFO_LOSS"]
CONFLICT_LABELS = ["TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT", "QUANTITY_CONFLICT",
                   "LOCATION_CONFLICT", "INFO_LOSS"]
TRANSITIONS = ["NO_CHANGE", "CONTRADICTION", "DELETE"]
TO_TRANSITION = {"NONE": "NO_CHANGE", "PARAPHRASE": "NO_CHANGE", "INFO_LOSS": "DELETE",
                 **{l: "CONTRADICTION" for l in CONFLICT_LABELS if l != "INFO_LOSS"}}


def unit_key(row: dict) -> tuple:
    return (row["doc_key"], row["rev_new_id"], int(row["paragraph_idx"]))


def gold_units(annotations: list[dict]) -> dict[tuple, dict]:
    units = {}
    for r in annotations:
        k = unit_key(r)
        if k in units:
            raise ValueError(f"duplicate annotation unit {k}")
        units[k] = r
    return units


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def _score(pairs: list[tuple[str, set]], labels: list[str], conflict: list[str]) -> dict:
    per = {}
    for lab in labels:
        tp = sum(1 for g, p in pairs if g == lab and lab in p)
        fp = sum(1 for g, p in pairs if g != lab and lab in p)
        fn = sum(1 for g, p in pairs if g == lab and lab not in p)
        per[lab] = _prf(tp, fp, fn)
    micro = _prf(*(sum(per[l][k] for l in conflict) for k in ("tp", "fp", "fn")))
    return {
        "n_units": len(pairs),
        "accuracy": round(sum(p == {g} for g, p in pairs) / len(pairs), 4) if pairs else 0.0,
        "macro_f1": round(sum(per[l]["f1"] for l in labels) / len(labels), 4),
        "macro_f1_conflict": round(sum(per[l]["f1"] for l in conflict) / len(conflict), 4),
        "micro_conflict": micro,
        "per_label": per,
    }


def evaluate(gold: dict[tuple, dict], preds: dict[tuple, set[str]]) -> dict:
    unknown = {l for p in preds.values() for l in p} - set(LABELS)
    if unknown:
        raise ValueError(f"predicted labels outside the HKGC label set: {sorted(unknown)}")
    extra = set(preds) - set(gold)
    pairs, trans_pairs, by_version = [], [], defaultdict(list)
    for k, row in gold.items():
        p = preds.get(k) or {"NONE"}
        pairs.append((row["error_type"], p))
        trans_pairs.append((row["semantic_transition"], {TO_TRANSITION[l] for l in p}))
        by_version[row["rev_new_id"]].append((row["error_type"], p))

    report = {
        "error_type": _score(pairs, LABELS, CONFLICT_LABELS),
        "semantic_transition": _score(trans_pairs, TRANSITIONS, ["CONTRADICTION", "DELETE"]),
    }
    det = [("C" if g in CONFLICT_LABELS else "N", {"C"} if p & set(CONFLICT_LABELS) else {"N"}) for g, p in pairs]
    report["conflict_detection"] = _score(det, ["C"], ["C"])["per_label"]["C"]
    report["by_version"] = {
        v: {k: s[k] for k in ("n_units", "accuracy", "macro_f1", "macro_f1_conflict", "micro_conflict")}
        for v, s in ((v, _score(ps, LABELS, CONFLICT_LABELS)) for v, ps in sorted(by_version.items()))
    }
    report["data_notes"] = {
        "n_units": len(gold),
        "gold_label_counts": dict(Counter(r["error_type"] for r in gold.values())),
        "conflict_rows_with_unchanged_text": sum(
            1 for r in gold.values() if r["error_type"] in CONFLICT_LABELS and r["text_old"] == r["text_new"]),
        "units_without_prediction": sum(1 for k in gold if k not in preds),
        "predictions_outside_gold": len(extra),
    }
    return report


def print_standard_report(report: dict) -> None:
    def block(title, s):
        print(f"\n--- {title} ---")
        print(f"units={s['n_units']}  accuracy={s['accuracy']:.4f}  macro_f1={s['macro_f1']:.4f}  "
              f"macro_f1(conflict)={s['macro_f1_conflict']:.4f}  micro_f1(conflict)={s['micro_conflict']['f1']:.4f}")
        print(f"  {'label':18s} {'P':>6s} {'R':>6s} {'F1':>6s}   tp   fp   fn")
        for lab, m in s["per_label"].items():
            print(f"  {lab:18s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} "
                  f"{m['tp']:4d} {m['fp']:4d} {m['fn']:4d}")

    block("error_type (HKGC paragraph level)", report["error_type"])
    c = report["conflict_detection"]
    print(f"  conflict detection (any conflict label): P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f}")
    block("semantic_transition (HKGC paragraph level)", report["semantic_transition"])
    print("\n--- error_type by version ---")
    for v, s in report["by_version"].items():
        print(f"  {v}: units={s['n_units']}  accuracy={s['accuracy']:.4f}  macro_f1={s['macro_f1']:.4f}  "
              f"macro_f1(conflict)={s['macro_f1_conflict']:.4f}  micro_f1(conflict)={s['micro_conflict']['f1']:.4f}")
    n = report["data_notes"]
    print(f"\n  data notes: {n['n_units']} units; gold {n['gold_label_counts']}; "
          f"{n['conflict_rows_with_unchanged_text']} conflict rows whose edit is not visible in the text (kept); "
          f"{n['units_without_prediction']} units without prediction (scored as NONE)")
