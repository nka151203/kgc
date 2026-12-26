"""
Evaluation for setting B (internal inconsistency detection from vk alone).

Gold: for each (doc, version, para_idx) the set of HKGC contradiction labels
(TIME/PERSON/EVENT/QUANTITY/LOCATION_CONFLICT) of that paragraph, or
{CONSISTENT}. INFO_LOSS is excluded (a deletion leaves nothing to detect inside
vk) and so are labels whose edit was never applied (text_old == text_new).

Metrics
  paragraph_strict  the paragraphs the system flags as suspect vs gold
                    (multi-label P/R/F1 per label, macro/micro, binary)
  pair_lenient      a verified contradiction pair is correct if either end is a
                    gold conflict paragraph (typed variant: with the right type)
  side_accuracy     for correct pairs with exactly one gold end, how often the
                    system picked that end as the suspect
  document          does vk contain at least one contradiction? (binary)
  v0_false_alarms   only with --include-v0: flags raised on the original articles
"""
from __future__ import annotations

from collections import defaultdict

CONSISTENT = "CONSISTENT"
LABELS = ["TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT", "QUANTITY_CONFLICT", "LOCATION_CONFLICT"]


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def _multilabel(pairs, labels):
    per = {}
    for lab in labels:
        tp = sum(1 for g, p in pairs if lab in g and lab in p)
        fp = sum(1 for g, p in pairs if lab not in g and lab in p)
        fn = sum(1 for g, p in pairs if lab in g and lab not in p)
        per[lab] = _prf(tp, fp, fn)
    conflict = [l for l in labels if l != CONSISTENT]
    micro = _prf(*(sum(per[l][k] for l in conflict) for k in ("tp", "fp", "fn")))
    supported = [l for l in conflict if per[l]["tp"] + per[l]["fn"] > 0]  # labels present in gold
    return {
        "n_units": len(pairs),
        "exact_match": round(sum(g == p for g, p in pairs) / len(pairs), 4) if pairs else 0.0,
        "macro_f1_conflict_labels": round(sum(per[l]["f1"] for l in supported) / len(supported), 4) if supported else 0.0,
        "micro_conflict_labels": micro,
        "per_label": per,
    }


def evaluate(units: dict, pairs: list[dict], doc_versions: list[tuple]) -> dict:
    """
    units: {(doc, ver, para_idx): {"gold": set, "pred": set}}  (versions v1.. only)
    pairs: verified contradiction pairs: {"doc","ver","type","ends": [para_idx|None, para_idx|None],
           "suspects": [para_idx, ...]}
    doc_versions: all (doc, ver) evaluated (v0 included if requested)
    """
    report = {}
    syn_units = {k: u for k, u in units.items() if k[1] != "v0"}
    p_pairs = [(u["gold"], u["pred"]) for u in syn_units.values()]
    report["paragraph_strict"] = _multilabel(p_pairs, LABELS + [CONSISTENT])
    binary = [({"X"} if g != {CONSISTENT} else set(), {"X"} if p != {CONSISTENT} else set()) for g, p in p_pairs]
    report["paragraph_strict"]["binary_any_conflict"] = _multilabel(binary, ["X"])["per_label"]["X"]

    gold_conf = {(d, v, p): u["gold"] for (d, v, p), u in syn_units.items() if u["gold"] != {CONSISTENT}}
    syn_pairs = [p for p in pairs if p["ver"] != "v0"]
    hit_any, hit_typed = set(), set()
    correct_pairs = correct_typed_pairs = 0
    side_total = side_ok = 0
    for p in syn_pairs:
        ends = [(p["doc"], p["ver"], e) for e in p["ends"] if e is not None]
        gold_ends = [e for e in ends if e in gold_conf]
        if gold_ends:
            correct_pairs += 1
            hit_any.update(gold_ends)
            typed = [e for e in gold_ends if f"{p['type']}_CONFLICT" in gold_conf[e]]
            if typed:
                correct_typed_pairs += 1
                hit_typed.update(typed)
            if len(gold_ends) == 1:
                side_total += 1
                side_ok += int(gold_ends[0][2] in p["suspects"] and len(p["suspects"]) == 1)
    n_gold, n_pairs = len(gold_conf), len(syn_pairs)
    report["pair_lenient"] = {
        "gold_conflict_paragraphs": n_gold,
        "verified_pairs": n_pairs,
        "recall": round(len(hit_any) / n_gold, 4) if n_gold else 0.0,
        "precision": round(correct_pairs / n_pairs, 4) if n_pairs else 0.0,
        "recall_typed": round(len(hit_typed) / n_gold, 4) if n_gold else 0.0,
        "precision_typed": round(correct_typed_pairs / n_pairs, 4) if n_pairs else 0.0,
    }
    report["side_accuracy"] = {"pairs": side_total, "accuracy": round(side_ok / side_total, 4) if side_total else 0.0}

    flagged_docs = {(p["doc"], p["ver"]) for p in pairs}
    gold_docs = {(d, v) for (d, v, _) in gold_conf}
    syn_docs = [dv for dv in doc_versions if dv[1] != "v0"]
    report["document"] = _prf(
        sum(1 for dv in syn_docs if dv in gold_docs and dv in flagged_docs),
        sum(1 for dv in syn_docs if dv not in gold_docs and dv in flagged_docs),
        sum(1 for dv in syn_docs if dv in gold_docs and dv not in flagged_docs),
    )
    report["document"]["n_docs"] = len(syn_docs)

    v0_docs = [dv for dv in doc_versions if dv[1] == "v0"]
    if v0_docs:
        v0_pairs = [p for p in pairs if p["ver"] == "v0"]
        report["v0_false_alarms"] = {
            "docs": len(v0_docs),
            "docs_flagged": len({(p["doc"], p["ver"]) for p in v0_pairs}),
            "pairs": len(v0_pairs),
            "paragraphs_flagged": sum(1 for k, u in units.items() if k[1] == "v0" and u["pred"] != {CONSISTENT}),
        }

    by_ver = defaultdict(list)
    for (d, v, _), u in syn_units.items():
        by_ver[v].append((u["gold"], u["pred"]))
    report["paragraph_strict_by_version"] = {
        v: {k: s[k] for k in ("n_units", "exact_match", "macro_f1_conflict_labels", "micro_conflict_labels")}
        for v, s in ((v, _multilabel(ps, LABELS + [CONSISTENT])) for v, ps in sorted(by_ver.items()))
    }
    return report


def print_report(report: dict) -> None:
    from common.llm import print_llm_usage

    run = report.get("run", {})
    print("\n=== KGC (setting B: inconsistency inside vk) ===")
    for k in ("llm_model", "embedding_model", "versions", "include_v0", "docs", "extraction_units",
              "facts", "candidate_pairs", "verified_contradictions", "extraction_parse_failures",
              "verify_parse_failures", "request_failures", "gold_info_loss_excluded"):
        if k in run:
            print(f"  {k}: {run[k]}")
    if run.get("noop_conflict_labels_dropped"):
        print(f"  gold labels dropped as unapplied edits: {len(run['noop_conflict_labels_dropped'])}")

    s = report["paragraph_strict"]
    print("\n--- Paragraph level, strict (suspect paragraph) ---")
    print(f"units={s['n_units']}  exact_match={s['exact_match']:.4f}  macro_f1(conflict)={s['macro_f1_conflict_labels']:.4f}  "
          f"micro_f1(conflict)={s['micro_conflict_labels']['f1']:.4f}")
    print(f"  {'label':18s} {'P':>6s} {'R':>6s} {'F1':>6s}   tp   fp   fn")
    for lab, m in s["per_label"].items():
        print(f"  {lab:18s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['tp']:4d} {m['fp']:4d} {m['fn']:4d}")
    b = s["binary_any_conflict"]
    print(f"  binary any-conflict: P={b['precision']:.3f} R={b['recall']:.3f} F1={b['f1']:.3f}")

    pl = report["pair_lenient"]
    print("\n--- Pair level, lenient (pair touches a gold paragraph) ---")
    print(f"  gold conflict paragraphs={pl['gold_conflict_paragraphs']}  verified pairs={pl['verified_pairs']}")
    print(f"  recall={pl['recall']:.3f}  precision={pl['precision']:.3f}  |  typed: recall={pl['recall_typed']:.3f}  "
          f"precision={pl['precision_typed']:.3f}")
    sa = report["side_accuracy"]
    print(f"  side accuracy (suspect = gold end): {sa['accuracy']:.3f} over {sa['pairs']} pairs")

    d = report["document"]
    print(f"\n--- Document level (vk contains a contradiction?) --- n={d['n_docs']}  "
          f"P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f}")
    if "v0_false_alarms" in report:
        v = report["v0_false_alarms"]
        print(f"--- v0 (original articles) false alarms --- docs flagged {v['docs_flagged']}/{v['docs']}, "
              f"pairs={v['pairs']}, paragraphs flagged={v['paragraphs_flagged']}")
    print("\n--- Paragraph strict by version ---")
    for v, s in report["paragraph_strict_by_version"].items():
        print(f"  {v}: units={s['n_units']}  exact_match={s['exact_match']:.4f}  "
              f"macro_f1(conflict)={s['macro_f1_conflict_labels']:.4f}  micro_f1(conflict)={s['micro_conflict_labels']['f1']:.4f}")
    print_llm_usage(report.get("llm_usage"))
