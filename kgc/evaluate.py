"""
Diagnostics for KGC (setting A: diagnostics_a; setting B: diagnostics). The main score is the standard HKGC evaluation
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

from .graph import norm  # noqa: E402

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


def diagnostics_a(gold: dict, records: list[dict]) -> dict:
    """Setting A. records: one per changed paragraph
    {"key", "hunks": [{"old","new","words"}], "candidates": [{"kind","fields","old","new","verdict","type","n_context"}],
     "pred", "extract_failed"}.
    Where gold labels are lost: diff, pair extraction, or verification.
    marked_span_* are only used here, never to predict."""
    from .graph import _contains
    rec = {r["key"]: r for r in records}

    def touches(r, span, side):
        """some candidate value on ``side`` is a word sequence inside the gold span"""
        st = norm(span).split()
        for c in r["candidates"]:
            f = c.get(side)
            if f and any(f[k] and _contains(st, norm(f[k]).split()) for k in ("subject", "object", "time")):
                return True
        return False

    def in_hunk(r, span, side):
        return bool(span) and any(span[:40] in h[side] for h in r["hunks"])

    out = {"changed_paragraphs": len(records),
           "with_hunks": sum(1 for r in records if r["hunks"]),
           "extract_failed": sum(1 for r in records if r.get("extract_failed")),
           "with_candidates": sum(1 for r in records if r["candidates"]),
           "candidates": sum(len(r["candidates"]) for r in records),
           "candidates_with_context": sum(1 for r in records for c in r["candidates"] if c.get("n_context")),
           "untyped_conflicts": sum(1 for r in records for c in r["candidates"] if c.get("verdict") == "untyped")}
    keys = [k for k, g in gold.items() if g["error_type"] in CONTRADICTIONS]
    ch = [k for k in keys if k in rec]
    out["contradiction"] = {
        "gold": len(keys), "text_changed": len(ch),
        "edit_in_hunk": sum(in_hunk(rec[k], (gold[k].get("marked_span_new") or "").strip(), "new") for k in ch),
        "any_candidate": sum(bool(rec[k]["candidates"]) for k in ch),
        "candidate_touches_edit": sum(touches(rec[k], gold[k].get("marked_span_new") or "", "new") for k in ch),
        "verified_conflict": sum(any(c.get("verdict") == "conflict" for c in rec[k]["candidates"]) for k in ch),
        "typed_correct": sum(gold[k]["error_type"] in rec[k]["pred"] for k in ch),
    }
    keys = [k for k, g in gold.items() if g["error_type"] == "INFO_LOSS"]
    ch = [k for k in keys if k in rec]
    out["info_loss"] = {
        "gold": len(keys), "text_changed": len(ch),
        "edit_in_hunk": sum(in_hunk(rec[k], (gold[k].get("marked_span_old") or "").strip(), "old") for k in ch),
        "removal_candidate": sum(any(c["kind"] == "removal" for c in rec[k]["candidates"]) for k in ch),
        "verified_removed": sum(any(c.get("verdict") == "removed" for c in rec[k]["candidates"]) for k in ch),
        "predicted_info_loss": sum("INFO_LOSS" in rec[k]["pred"] for k in ch),
    }
    ch = [k for k, g in gold.items() if g["error_type"] == "PARAPHRASE" and k in rec]
    n_c = [len(rec[k]["candidates"]) for k in ch]
    out["paraphrase"] = {
        "text_changed": len(ch), "no_candidate": sum(not n for n in n_c),
        "mean_candidates": round(sum(n_c) / len(n_c), 2) if n_c else 0.0,
        "predicted_paraphrase": sum(rec[k]["pred"] == ["PARAPHRASE"] for k in ch),
    }
    return out


def print_report(report: dict) -> None:
    from common.evaluate import print_standard_report
    from common.llm import print_llm_usage

    run = report.get("run", {})
    if run.get("setting") == "A":
        return _print_report_a(report)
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


def _print_report_a(report: dict) -> None:
    from common.evaluate import print_standard_report
    from common.llm import print_llm_usage

    run = report.get("run", {})
    print("\n=== KGC (setting A: v0 vs vk; sentence diff -> fact pairs -> KG context -> verification) ===")
    for k in ("llm_model", "embedding_model", "versions", "docs", "context", "paragraphs", "changed_paragraphs",
              "context_requests", "pair_requests", "verify_requests", "context_facts",
              "extraction_parse_failures", "verify_parse_failures", "request_failures"):
        if k in run:
            print(f"  {k}: {run[k]}")
    print_standard_report(report)
    d = report["diagnostics"]
    c, l, p = d["contradiction"], d["info_loss"], d["paraphrase"]
    print("\n--- Setting-A diagnostics (where gold labels are lost) ---")
    print(f"  changed paragraphs: {d['changed_paragraphs']}, with hunks: {d['with_hunks']}, "
          f"pair extraction failed: {d['extract_failed']}, with candidates (sent to verify): {d['with_candidates']}")
    print(f"  candidates: {d['candidates']} (with KG context: {d['candidates_with_context']}), "
          f"untyped conflicts dropped: {d['untyped_conflicts']}")
    print(f"  contradiction paragraphs: gold={c['gold']} text_changed={c['text_changed']} "
          f"edit_in_hunk={c['edit_in_hunk']} any_candidate={c['any_candidate']} "
          f"candidate_touches_edit={c['candidate_touches_edit']} verified_conflict={c['verified_conflict']} "
          f"typed_correct={c['typed_correct']}")
    print(f"  INFO_LOSS paragraphs: gold={l['gold']} text_changed={l['text_changed']} edit_in_hunk={l['edit_in_hunk']} "
          f"removal_candidate={l['removal_candidate']} verified_removed={l['verified_removed']} "
          f"predicted={l['predicted_info_loss']}")
    print(f"  PARAPHRASE paragraphs: text_changed={p['text_changed']} no_candidate={p['no_candidate']} "
          f"mean_candidates={p['mean_candidates']} predicted_paraphrase={p['predicted_paraphrase']}")
    print_llm_usage(report.get("llm_usage"))
