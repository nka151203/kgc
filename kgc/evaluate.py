"""
Diagnostics for KGC. The main score is the standard HKGC evaluation
(common/evaluate.py), the same for every method; these extra numbers show at
which step of KGC the gold labels are lost (diff, fact pairs, verification).
They use the annotation as is; marked_span_* are only used here, never to predict.
"""
from __future__ import annotations

from .graph import norm

CONTRADICTIONS = {"TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT", "QUANTITY_CONFLICT", "LOCATION_CONFLICT"}


def diagnostics(gold: dict, records: list[dict]) -> dict:
    """records: one per changed paragraph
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
    print("\n=== KGC (v0 vs vk: sentence diff -> fact pairs -> KG context -> verification) ===")
    for k in ("llm_model", "embedding_model", "versions", "docs", "context", "paragraphs", "changed_paragraphs",
              "context_requests", "pair_requests", "verify_requests", "context_facts",
              "extraction_parse_failures", "verify_parse_failures", "request_failures"):
        if k in run:
            print(f"  {k}: {run[k]}")
    print_standard_report(report)
    d = report["diagnostics"]
    c, l, p = d["contradiction"], d["info_loss"], d["paraphrase"]
    print("\n--- KGC diagnostics (where gold labels are lost) ---")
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
