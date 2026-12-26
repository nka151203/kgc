"""
Setting-B diagnostics for KGC. The main score is the standard HKGC evaluation
(common/evaluate.py); these extra numbers explain how the KG search behaves.
They use the annotation as is: a "gold conflict paragraph" is a unit whose
error_type is one of the contradiction labels (the kind of error that can
leave a trace inside vk).

  pair_lenient   a verified contradiction pair is correct if either end is a
                 gold conflict paragraph (typed: with the right label)
  side_accuracy  for correct pairs with exactly one gold end, how often the
                 system picked that end as the suspect
  document       does vk contain a contradiction? (binary per doc-version)
  v0_false_alarms  only with --include-v0: flags raised on the original articles
"""
from __future__ import annotations

CONTRADICTIONS = {"TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT", "QUANTITY_CONFLICT", "LOCATION_CONFLICT"}


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def diagnostics(gold: dict, pairs: list[dict], doc_versions: list[tuple], v0_flagged_paragraphs: int) -> dict:
    """gold: standard units {(doc, ver, para): row}; pairs: verified contradictions
    {"doc","ver","type","ends","suspects"}; doc_versions: every (doc, ver) run."""
    gold_conf = {k: r["error_type"] for k, r in gold.items() if r["error_type"] in CONTRADICTIONS}
    syn_pairs = [p for p in pairs if p["ver"] != "v0"]
    hit_any, hit_typed = set(), set()
    correct = correct_typed = side_total = side_ok = 0
    for p in syn_pairs:
        ends = [(p["doc"], p["ver"], e) for e in p["ends"] if e is not None]
        gold_ends = [e for e in ends if e in gold_conf]
        if not gold_ends:
            continue
        correct += 1
        hit_any.update(gold_ends)
        typed = [e for e in gold_ends if gold_conf[e] == f"{p['type']}_CONFLICT"]
        if typed:
            correct_typed += 1
            hit_typed.update(typed)
        if len(gold_ends) == 1:
            side_total += 1
            side_ok += int(p["suspects"] == [gold_ends[0][2]])
    n_gold, n_pairs = len(gold_conf), len(syn_pairs)
    out = {
        "pair_lenient": {
            "gold_contradiction_paragraphs": n_gold, "verified_pairs": n_pairs,
            "recall": round(len(hit_any) / n_gold, 4) if n_gold else 0.0,
            "precision": round(correct / n_pairs, 4) if n_pairs else 0.0,
            "recall_typed": round(len(hit_typed) / n_gold, 4) if n_gold else 0.0,
            "precision_typed": round(correct_typed / n_pairs, 4) if n_pairs else 0.0,
        },
        "side_accuracy": {"pairs": side_total, "accuracy": round(side_ok / side_total, 4) if side_total else 0.0},
    }
    flagged = {(p["doc"], p["ver"]) for p in pairs}
    gold_docs = {(d, v) for (d, v, _) in gold_conf}
    syn_docs = [dv for dv in doc_versions if dv[1] != "v0"]
    out["document"] = _prf(sum(dv in gold_docs and dv in flagged for dv in syn_docs),
                           sum(dv not in gold_docs and dv in flagged for dv in syn_docs),
                           sum(dv in gold_docs and dv not in flagged for dv in syn_docs))
    out["document"]["n_docs"] = len(syn_docs)
    v0_docs = [dv for dv in doc_versions if dv[1] == "v0"]
    if v0_docs:
        v0_pairs = [p for p in pairs if p["ver"] == "v0"]
        out["v0_false_alarms"] = {"docs": len(v0_docs), "docs_flagged": len({(p["doc"], p["ver"]) for p in v0_pairs}),
                                  "pairs": len(v0_pairs), "paragraphs_flagged": v0_flagged_paragraphs}
    return out


def print_report(report: dict) -> None:
    from common.evaluate import print_standard_report
    from common.llm import print_llm_usage

    run = report.get("run", {})
    print("\n=== KGC (setting B: contradictions inside vk, found through a document KG) ===")
    for k in ("llm_model", "embedding_model", "versions", "include_v0", "docs", "extraction_units", "facts",
              "candidate_pairs", "verified_contradictions", "extraction_parse_failures",
              "verify_parse_failures", "request_failures"):
        if k in run:
            print(f"  {k}: {run[k]}")
    print("  note: setting B sees vk only, so it cannot output PARAPHRASE or INFO_LOSS; "
          "unflagged paragraphs are predicted NONE")
    print_standard_report(report)

    d = report["diagnostics"]
    pl = d["pair_lenient"]
    print("\n--- Setting-B diagnostics ---")
    print(f"  pairs (lenient): gold contradiction paragraphs={pl['gold_contradiction_paragraphs']}  "
          f"verified pairs={pl['verified_pairs']}  recall={pl['recall']:.3f}  precision={pl['precision']:.3f}  "
          f"| typed recall={pl['recall_typed']:.3f} precision={pl['precision_typed']:.3f}")
    sa = d["side_accuracy"]
    print(f"  side accuracy (suspect = edited paragraph): {sa['accuracy']:.3f} over {sa['pairs']} pairs")
    dd = d["document"]
    print(f"  document level (vk has a contradiction?): n={dd['n_docs']}  P={dd['precision']:.3f} "
          f"R={dd['recall']:.3f} F1={dd['f1']:.3f}")
    if "v0_false_alarms" in d:
        v = d["v0_false_alarms"]
        print(f"  v0 false alarms: docs flagged {v['docs_flagged']}/{v['docs']}, pairs={v['pairs']}, "
              f"paragraphs flagged={v['paragraphs_flagged']}")
    print_llm_usage(report.get("llm_usage"))
