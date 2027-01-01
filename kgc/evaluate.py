"""
Diagnostics for KGC. The main score is the standard HKGC evaluation
(common/evaluate.py), the same for every method; these extra numbers show at
which step of KGC the gold labels are lost (diff, fact pairs, verification).
They use the annotation as is; marked_span_* are only used here, never to predict.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from kgc.util import norm

CONTRADICTIONS = {"TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT", "QUANTITY_CONFLICT", "LOCATION_CONFLICT"}


def diagnostics(gold: dict, records: list[dict], para_section: dict, para_preds: dict) -> dict:
    """records: one per changed section of vk {"key": (doc, ver, section), "hunks",
    "candidates": [{"kind","fields","old","new","verdict","type","n_context"}], "pred", "extract_failed"};
    para_section: gold paragraph -> its section (as the projection places it);
    para_preds: projected paragraph predictions."""
    from kgc.util import _contains
    rec = {r["key"]: r for r in records}

    def rec_of(k):
        sec = para_section.get(k)
        return rec.get((k[0], k[1], sec)) if sec is not None else None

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

    def changed(k):
        return gold[k]["text_old"] != gold[k]["text_new"]

    out = {"changed_sections": len(records),
           "with_hunks": sum(1 for r in records if r["hunks"]),
           "extract_failed": sum(1 for r in records if r.get("extract_failed")),
           "with_candidates": sum(1 for r in records if r["candidates"]),
           "candidates": sum(len(r["candidates"]) for r in records),
           "candidates_with_context": sum(1 for r in records for c in r["candidates"] if c.get("n_context")),
           "untyped_conflicts": sum(1 for r in records for c in r["candidates"] if c.get("verdict") == "untyped")}

    keys = [k for k, g in gold.items() if g["error_type"] in CONTRADICTIONS and changed(k)]
    sec = [k for k in keys if rec_of(k)]
    out["contradiction"] = {
        "gold": sum(1 for g in gold.values() if g["error_type"] in CONTRADICTIONS), "text_changed": len(keys),
        "section_sent": len(sec),
        "edit_in_hunk": sum(in_hunk(rec_of(k), (gold[k].get("marked_span_new") or "").strip(), "new") for k in sec),
        "any_candidate": sum(bool(rec_of(k)["candidates"]) for k in sec),
        "candidate_touches_edit": sum(touches(rec_of(k), gold[k].get("marked_span_new") or "", "new") for k in sec),
        "verified_conflict": sum(any(c.get("verdict") == "conflict" for c in rec_of(k)["candidates"]) for k in sec),
        "typed_correct": sum(gold[k]["error_type"] in para_preds.get(k, set()) for k in keys),
    }
    keys = [k for k, g in gold.items() if g["error_type"] == "INFO_LOSS" and changed(k)]
    sec = [k for k in keys if rec_of(k)]
    out["info_loss"] = {
        "gold": sum(1 for g in gold.values() if g["error_type"] == "INFO_LOSS"), "text_changed": len(keys),
        "section_sent": len(sec),
        "edit_in_hunk": sum(in_hunk(rec_of(k), (gold[k].get("marked_span_old") or "").strip(), "old") for k in sec),
        "removal_candidate": sum(any(c["kind"] == "removal" for c in rec_of(k)["candidates"]) for k in sec),
        "verified_removed": sum(any(c.get("verdict") == "removed" for c in rec_of(k)["candidates"]) for k in sec),
        "predicted_info_loss": sum("INFO_LOSS" in para_preds.get(k, set()) for k in keys),
    }
    # --label kg: what each rule decided, and how often its label is a gold label
    # of the section's changed paragraphs (verdicts given by the LLM are prefixed llm:)
    sec_gold = defaultdict(set)
    for k, sec_name in para_section.items():
        if sec_name is not None and changed(k):
            sec_gold[(k[0], k[1], sec_name)].add(gold[k]["error_type"])
    rules = defaultdict(lambda: {"decisions": Counter(), "labelled": 0, "label_in_gold": 0})
    for r in records:
        for c in r["candidates"]:
            if not c.get("rule"):
                continue
            x = rules[c["rule"]]
            x["decisions"][("llm:" if c.get("asked_llm") else "") + str(c.get("verdict"))] += 1
            lab = ("INFO_LOSS" if c.get("verdict") == "removed" else
                   f"{c['verdict_type']}_CONFLICT" if c.get("verdict") == "conflict" and c.get("verdict_type") else None)
            if lab:
                x["labelled"] += 1
                x["label_in_gold"] += lab in sec_gold.get(tuple(r["key"]), set())
    out["kg_rules"] = ({k: {"decisions": dict(v["decisions"]), "labelled": v["labelled"],
                            "label_in_gold": v["label_in_gold"]} for k, v in sorted(rules.items())}
                       if rules else None)
    out["asked_llm"] = sum(1 for r in records for c in r["candidates"] if c.get("asked_llm"))

    keys = [k for k, g in gold.items() if g["error_type"] == "PARAPHRASE" and changed(k)]
    sec = [k for k in keys if rec_of(k)]
    n_c = [len(rec_of(k)["candidates"]) for k in sec]
    out["paraphrase"] = {
        "text_changed": len(keys), "section_no_candidate": sum(not n for n in n_c),
        "mean_section_candidates": round(sum(n_c) / len(n_c), 2) if n_c else 0.0,
        "predicted_paraphrase": sum(para_preds.get(k) == {"PARAPHRASE"} for k in keys),
    }
    return out

def graph_diagnostics(gold: dict, records: list[dict], para_section: dict, para_preds: dict) -> dict:
    """--label kg: what each graph operation found, how often its label is a gold
    label of the section's changed paragraphs, and where gold labels are lost."""
    def changed(k):
        return gold[k]["text_old"] != gold[k]["text_new"]

    sec_gold = defaultdict(set)
    for k, sec_name in para_section.items():
        if sec_name is not None and changed(k):
            sec_gold[(k[0], k[1], sec_name)].add(gold[k]["error_type"])
    rules = defaultdict(lambda: {"findings": 0, "label_in_gold": 0, "labels": Counter()})
    for r in records:
        g = sec_gold.get(tuple(r["key"]), set())
        for f in r["findings"]:
            x = rules[f["rule"]]
            x["findings"] += 1
            x["label_in_gold"] += f["label"] in g
            x["labels"][f["label"]] += 1
    rec = {tuple(r["key"]): r for r in records}

    def rec_of(k):
        sec_name = para_section.get(k)
        return rec.get((k[0], k[1], sec_name)) if sec_name is not None else None

    out = {"changed_sections": len(records), "with_hunks": sum(1 for r in records if r["hunks"]),
           "with_findings": sum(1 for r in records if r["findings"]),
           "rules": {k: {"findings": v["findings"], "label_in_gold": v["label_in_gold"],
                         "labels": dict(v["labels"])} for k, v in sorted(rules.items())}}
    for name, labs in (("contradiction", CONTRADICTIONS), ("info_loss", {"INFO_LOSS"})):
        keys = [k for k, g in gold.items() if g["error_type"] in labs and changed(k)]
        sent = [k for k in keys if rec_of(k)]
        out[name] = {"gold": sum(1 for g in gold.values() if g["error_type"] in labs), "text_changed": len(keys),
                     "section_sent": len(sent), "section_with_findings": sum(bool(rec_of(k)["findings"]) for k in sent),
                     "label_correct": sum(gold[k]["error_type"] in para_preds.get(k, set()) for k in keys)}
    keys = [k for k, g in gold.items() if g["error_type"] == "PARAPHRASE" and changed(k)]
    out["paraphrase"] = {"text_changed": len(keys),
                         "section_without_findings": sum(1 for k in keys if rec_of(k) and not rec_of(k)["findings"]),
                         "predicted_paraphrase": sum(para_preds.get(k) == {"PARAPHRASE"} for k in keys)}
    return out


def print_report(report: dict) -> None:
    from common.evaluate import print_standard_report
    from common.llm import print_llm_usage

    run = report.get("run", {})
    print("\n=== KGC (v0 vs vk: WikiSTAR section mapping -> sentence diff -> KG -> labels) ===")
    for k in ("llm_model", "embedding_model", "config", "versions", "docs", "label", "extract", "context",
              "changed_sections", "match_types",
              "context_requests", "pair_requests", "verify_requests", "context_facts", "kg_requests",
              "edit_requests", "empty_extractions", "answers_at_max_tokens", "salvaged_answers",
              "extraction_parse_failures", "verify_parse_failures", "request_failures", "check_failures"):
        if k in run:
            print(f"  {k}: {run[k]}")
    if run.get("kg") and run.get("label") != "kg":          # --label llm: fact KG (kgc/ablations/llm_label/doc_kg.py)
        g = run["kg"]
        print(f"  KG: {g['entity_nodes']} entity nodes, {g['chunk_nodes']} chunk nodes, "
              f"{g['mentioned_in_edges']} mentioned_in edges; facts {g['raw_facts']} -> {g['merged_facts']} "
              f"after merging ({g['facts_in_several_chunks']} stated in several chunks); "
              f"{g['entities_in_several_sections']} entities mentioned in several sections")
    ys = run.get("years")
    if ys:
        print(f"  years not stated by the passage (set to X): {ys.get('years_dropped', 0)} in "
              f"{ys.get('dates_with_year_dropped', 0)}/{ys.get('dates', 0)} extracted dates; "
              f"{ys.get('dates_emptied', 0)} dates held only an invented year (fact dropped or time X)")
    if run.get("label") == "kg" and run.get("decide") == "facts" and run.get("graph"):   # fact pairs
        g = run["graph"]
        print(f"  fact pairs (the two graphs only): {g.get('fact_old', 0)} original / {g.get('fact_new', 0)} revised "
              f"facts; {g.get('fact_identical', 0)} identical, {g.get('fact_no_match', 0)} without a revised fact "
              f"near it, {g.get('fact_no_slot', 0)} with no different slot; {g.get('fact_pairs', 0)} pairs")
        print(f"  filter (batched): A={g.get('fact_filter_A', 0)} B={g.get('fact_filter_B', 0)} "
              f"C={g.get('fact_filter_C', 0)} unreadable={g.get('fact_filter_unanswered', 0)}; "
              f"{g.get('fact_already_in_old', 0)} not confirmed (closest revised fact already in the original); confirmation: "
              f"{g.get('fact_confirm_asked', 0)} asked ({g.get('fact_direct', 0)} without a B, one contradicting "
              f"value), A={g.get('fact_confirm_A', 0)} B={g.get('fact_confirm_B', 0)} C={g.get('fact_confirm_C', 0)} "
              f"unreadable={g.get('fact_confirm_unanswered', 0)}")
        print(f"  kept: {g.get('fact_kind_asked', 0)} pairs (B, at most one replaced slot; "
              f"{g.get('fact_multi_slot_dropped', 0)} dropped with several), kind by node type "
              f"{g.get('fact_kind_fallback', 0)}; season -> month INFO_LOSS {g.get('fact_season_to_month', 0)} "
              f"({g.get('fact_season_to_month_unasked', 0)} by rule alone); citations lost {g.get('citations_lost', 0)}")
    elif run.get("label") == "kg" and run.get("graph"):     # --decide rules: two small graphs per edit
        g = run["graph"]
        print(f"  graphs: {g.get('old_nodes', 0)} old / {g.get('new_nodes', 0)} new nodes, "
              f"{g.get('kept_nodes', 0)} on both sides (identical normalized names, "
              f"{g.get('slm_node_merges', 0)} node pairs aligned by the SLM); "
              f"{g.get('substitutions', 0)} substitutions + {g.get('pairings', 0)} pairings ({g.get('substitutions_same_value', 0)} the same; "
              f"decided by value {g.get('decided_by_value', 0)}, the rest by the SLM)")
        print(f"  yes/no questions to the SLM: {g.get('slm_node_checks', 0)} same-entity (alignment), "
              f"{g.get('slm_verify_checks', 0)} same-entity (substitutions, {g.get('slm_place_checks', 0)} of them "
              f"same-place), {g.get('slm_edge_checks', 0)} same-relation, "
              f"{g.get('slm_qualifier_checks', 0)} same-place (locations of a statement), "
              f"{g.get('slm_removal_checks', 0)} still-stated ({g.get('removals_still_stated', 0)} yes); "
              f"{g.get('unanswered', 0)} without a yes/no; {g.get('multi_edge_pairs', 0)} node pairs keep "
              f"several statements after edge merging")
        print(f"  qualifiers (time / location of the same statement): {g.get('qualifier_time_conflicts', 0)} "
              f"times differ, {g.get('qualifier_location_conflicts', 0)} places differ")
        print(f"  extraction gaps: {g.get('sections_with_unexplained_numbers', 0)} sections with a changed number "
              f"that no extracted node writes")
        if g.get("paraphrase_checked"):
            print(f"  paraphrase gate (no SLM): {g.get('paraphrase_sections', 0)}/{g['paraphrase_checked']} sections "
                  f"PARAPHRASE (no rule asked)")
    cf = (report.get("run") or {}).get("confirm")
    if cf:
        print(f"  confirmation of the findings (SLM A same / B contradicted / C lost; only B kept): {cf['asked']} asked, "
              f"A={cf.get('A', 0)} B={cf.get('B', 0)} C={cf.get('C', 0)} unanswered={cf.get('unanswered', 0)} (kept)")
    pg = report.get("paraphrase_gate")
    if pg:
        print(f"  paraphrase gate vs gold (changed paragraphs of checked sections: {pg['paragraphs']}, "
              f"{pg['gold_paraphrase']} gold PARAPHRASE): ROC-AUC {pg['roc_auc']}, PR-AUC {pg['pr_auc']}; at tau "
              f"{pg['tau']}: P {pg['precision']} R {pg['recall']} F1 {pg['f1']}")
    print_standard_report(report)
    d = report["diagnostics"]
    if "rules" in d:                      # --label kg: graph diff
        print("\n--- KGC graph diff (the SLM only extracts and answers yes/no) ---")
        print(f"  changed sections: {d['changed_sections']}, with hunks: {d['with_hunks']}, "
              f"with findings: {d['with_findings']}")
        for rule, x in d["rules"].items():
            labs = ", ".join(f"{k}={v}" for k, v in sorted(x["labels"].items()))
            print(f"    {rule:13s} findings={x['findings']:4d}  label in gold {x['label_in_gold']}/{x['findings']}  ({labs})")
        for name in ("contradiction", "info_loss"):
            x = d[name]
            print(f"  {name}: gold={x['gold']} text_changed={x['text_changed']} section_sent={x['section_sent']} "
                  f"with_findings={x['section_with_findings']} label_correct={x['label_correct']}")
        p = d["paraphrase"]
        print(f"  paraphrase: text_changed={p['text_changed']} section_without_findings={p['section_without_findings']} "
              f"predicted_paraphrase={p['predicted_paraphrase']}")
        print_llm_usage(report.get("llm_usage"))
        return
    c, l, p = d["contradiction"], d["info_loss"], d["paraphrase"]
    print("\n--- KGC diagnostics (where gold labels are lost) ---")
    print(f"  changed sections: {d['changed_sections']}, with hunks: {d['with_hunks']}, "
          f"pair extraction failed: {d['extract_failed']}, with candidates (sent to verify): {d['with_candidates']}")
    print(f"  candidates: {d['candidates']} (with KG context: {d['candidates_with_context']}), "
          f"untyped conflicts dropped: {d['untyped_conflicts']}")
    print(f"  contradiction paragraphs: gold={c['gold']} text_changed={c['text_changed']} "
          f"section_sent={c['section_sent']} edit_in_hunk={c['edit_in_hunk']} any_candidate={c['any_candidate']} "
          f"candidate_touches_edit={c['candidate_touches_edit']} verified_conflict={c['verified_conflict']} "
          f"typed_correct={c['typed_correct']}")
    print(f"  INFO_LOSS paragraphs: gold={l['gold']} text_changed={l['text_changed']} section_sent={l['section_sent']} "
          f"edit_in_hunk={l['edit_in_hunk']} removal_candidate={l['removal_candidate']} "
          f"verified_removed={l['verified_removed']} predicted={l['predicted_info_loss']}")
    print(f"  PARAPHRASE paragraphs: text_changed={p['text_changed']} section_no_candidate={p['section_no_candidate']} "
          f"mean_section_candidates={p['mean_section_candidates']} predicted_paraphrase={p['predicted_paraphrase']}")
    if d.get("kg_rules"):
        print(f"  --label kg: {d['asked_llm']} candidates sent to the LLM; per rule "
              f"(decisions, labels that are a gold label of the section):")
        for rule, x in d["kg_rules"].items():
            dec = ", ".join(f"{k}={v}" for k, v in sorted(x["decisions"].items()))
            print(f"    {rule:18s} {dec}   label in gold {x['label_in_gold']}/{x['labelled']}")
    print_llm_usage(report.get("llm_usage"))
