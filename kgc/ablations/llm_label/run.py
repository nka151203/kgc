"""--label llm (ablation): WikiSTAR section mapping -> sentence diff -> fact pairs of each edit
(one call for both sides) -> context from the KG of the original article -> one LLM call per
section verifies and types every candidate. The LLM classifies; kgc/pipeline.py is the method."""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

from common.data import v0_units
from common.diff import hunks, render_hunks, split_sentences
from common.evaluate import evaluate, gold_units
from common.llm import ChatLLM, Embedder, embedding_configured
from common.sections import NO_CHANGE, paragraph_section, project_to_paragraphs, section_pairs
from kgc.ablations.llm_label.compare import (ContextKG, candidates, edited_values, embed_strings_for_pairs,
                                             parse_pairs, table_facts)
from kgc.ablations.llm_label.extract import build_extract_prompt, parse_facts
from kgc.ablations.llm_label.prompts import PAIR_EXTRACT_PROMPT, VALUE_RULES
from kgc.ablations.llm_label.verify import build_verify_prompt, parse_verdicts
from kgc.evaluate import diagnostics, print_report
from kgc.extraction.prompts import type_definitions
from kgc.util import CachedEmbedder, run_pool


def run_llm(args, annotations, doc_keys, titles, out_dir):
    """--label llm (ablation): WikiSTAR section mapping -> sentence diff -> fact pairs -> KG context ->
    LLM verification of every candidate."""
    embedder = CachedEmbedder(Embedder()) if embedding_configured() else None
    kg_embed = None if args.no_embed else embedder

    # ---- 1. WikiSTAR fetch + linking (common/sections.py) -> section pairs; sentence diff ----
    units, sections = section_pairs(args.data, doc_keys, args.versions, embedder, args.title_threshold,
                                    args.content_threshold, args.lookback, args.linker)
    for u in units:
        u["hunks"] = hunks(u["old"], u["new"]) if u["old"] is not None else []
        u["hunks_text"] = render_hunks(u["hunks"])
    with_hunks = [u for u in units if u["hunks"]]
    match_types = dict(Counter(u["match_type"] for u in units))

    # ---- 2. requests: KG of the original article (context) + fact pairs of each edit ----
    ctx_units = {d: (v0_units(args.data, d) if args.context != "none" else []) for d in doc_keys}
    ctx_jobs = []
    if args.context == "full":
        seen = set()
        for d, us in ctx_units.items():
            for x in us:
                prompt = build_extract_prompt(titles[d], x)
                if prompt not in seen:
                    seen.add(prompt)
                    ctx_jobs.append((d, x, prompt))
    pair_jobs = {}
    for u in with_hunks:
        u["pair_prompt"] = PAIR_EXTRACT_PROMPT.format(title=titles[u["key"][0]], section=u["section"],
                                                      hunks=u["hunks_text"], types=type_definitions(),
                                                      value_rules=VALUE_RULES)
        pair_jobs.setdefault(u["pair_prompt"], None)
    print(f"[prep] {len(units)} changed sections (match types {match_types}), {len(with_hunks)} with hunks; "
          f"context={args.context}: {len(ctx_jobs)} context extraction requests; "
          f"{len(pair_jobs)} pair extraction requests")
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for d, x, prompt in ctx_jobs:
                f.write(json.dumps({"step": "context", "doc_key": d, "loc": x["loc"], "prompt": prompt},
                                   ensure_ascii=False) + "\n")
            for u in with_hunks:
                d, v, sec = u["key"]
                f.write(json.dumps({"step": "pairs", "doc_key": d, "version": v, "section": sec,
                                    "prompt": u["pair_prompt"]}, ensure_ascii=False) + "\n")
        print(f"[dry-run] context: {len(ctx_jobs)}, pairs: {len(pair_jobs)}, verification: at most "
              f"{len(with_hunks)} requests. Prompts: {out_dir / 'prompts.jsonl'}")
        return

    llm = ChatLLM(out_dir / "llm_cache.jsonl")       # one cache per model, shared by every configuration
    run_dir = out_dir / f"{args.label}_{args.context}{'' if args.single_label else '_multi'}"
    run_dir.mkdir(parents=True, exist_ok=True)
    n_request_fail = n_extract_fail = 0

    # ---- 3. context KG per document ----
    ctx_facts = defaultdict(list)
    if args.context == "full":
        raw = run_pool(lambda job: llm.complete(job[2]), ctx_jobs, args.workers, "context")
        for (d, x, _), res in zip(ctx_jobs, raw):
            if isinstance(res, Exception):
                n_request_fail += 1
                continue
            facts = parse_facts(res[0], x)
            if facts is None:
                n_extract_fail += 1
                continue
            ctx_facts[d].extend(facts)
    elif args.context == "tables":
        for d, us in ctx_units.items():
            for x in us:
                if x["kind"] != "paragraph":
                    ctx_facts[d].extend(table_facts(titles[d], x))
    ctx_kg = ({d: ContextKG(ctx_facts[d], kg_embed, args.alias_threshold) for d in doc_keys}
              if args.context != "none" else {})

    # ---- 4. fact pairs of each edit -> candidates (every field compared) ----
    prompts = list(pair_jobs)
    raw = run_pool(lambda prompt: llm.complete(prompt), prompts, args.workers, "pairs")
    for prompt, res in zip(prompts, raw):
        pair_jobs[prompt] = res
    for u in with_hunks:
        res = pair_jobs[u["pair_prompt"]]
        pairs = None
        if isinstance(res, Exception):
            n_request_fail += 1
        else:
            pairs = parse_pairs(res[0])
            if pairs is None:
                n_extract_fail += 1
        u["extract_failed"] = pairs is None
        u["candidates"] = candidates(pairs or [], args.max_candidates)
    if kg_embed is not None:   # warm the cache in large batches
        kg_embed([s for u in with_hunks for s in embed_strings_for_pairs(u["candidates"])])

    def edited_locs(u):
        """v0 units holding a changed sentence: the edit itself is not context."""
        old_sents = [s for h in u["hunks"] for s in split_sentences(h["old"])]
        return {x["loc"] for x in ctx_units[u["key"][0]] if any(s in x["text"] for s in old_sents)}

    def kg_context(u, c, exclude):
        d = u["key"][0]
        found, seen, ment = [], set(), {}
        if d in ctx_kg:
            for side in ("old", "new"):
                if c[side]:
                    for name, secs in ctx_kg[d].mentions(c[side], c["type"], exclude).items():
                        ment.setdefault(name, secs)
            for side in ("old", "new"):
                if c[side]:
                    for g in ctx_kg[d].related(c[side], c["type"], exclude, args.top_k, args.sim_threshold,
                                               edited_values(c)):
                        if g["id"] not in seen:
                            seen.add(g["id"])
                            found.append(g)
        return found[:args.top_k], ment

    # ---- 5. LLM verification of every candidate ----
    verify_jobs = []
    for u in with_hunks:
        if not u["candidates"]:
            continue
        d = u["key"][0]
        exclude = edited_locs(u)
        ask = u["candidates"]
        context, mentions = [], []
        for c in ask:
            c["context"], c["mentions"] = kg_context(u, c, exclude)
            context.append(c["context"])
            mentions.append(c["mentions"])
        verify_jobs.append((u, ask, build_verify_prompt(titles[d], u["section"], u["hunks_text"], ask, context,
                                                        mentions)))
    print(f"[verify] {len(verify_jobs)} of {len(units)} changed sections go to LLM verification")
    raw = run_pool(lambda job: llm.complete(job[2]), verify_jobs, args.workers, "verify")
    n_verify_fail = 0
    for (u, ask, _), res in zip(verify_jobs, raw):
        verdicts = None
        if isinstance(res, Exception):
            n_request_fail += 1
        else:
            verdicts = parse_verdicts(res[0], ask)
            if verdicts is None:
                n_verify_fail += 1
        for k, c in enumerate(ask):
            if verdicts:
                c.update(verdicts[k])

    # ---- 6. section labels -> paragraphs (WikiSTAR's projection) ----
    pred_by_section, records = {}, []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            cands = u.get("candidates", [])
            ranked = list(dict.fromkeys(f"{c['type']}_CONFLICT" for c in cands
                                        if c.get("verdict") == "conflict" and c.get("type")))
            if not ranked and any(c.get("verdict") == "removed" for c in cands):
                ranked = ["INFO_LOSS"]
            if args.single_label:
                ranked = ranked[:1]                           # the top-ranked one
            labs = set(ranked) or {NO_CHANGE}
            pred_by_section[u["key"]] = labs
            rec = {"key": u["key"], "pred": ranked or [NO_CHANGE], "match_type": u["match_type"],
                   "hunks": u["hunks"], "extract_failed": u.get("extract_failed", False),
                   "candidates": [{"kind": c["kind"], "type": c["type"], "fields": c["fields"],
                                   "old": c["old"], "new": c["new"], "verdict": c.get("verdict"),
                                   "verdict_type": c.get("type") if c.get("verdict") == "conflict" else None,

                                   "reason": c.get("reason"), "n_context": len(c.get("context", [])),
                                   "mentions": c.get("mentions", {}),
                                   "context": [{"subject": g["subject"], "relation": g["relation"],
                                                "object": g["object"],
                                                "sections": [x["section"] for x in g["sources"]]}
                                               for g in c.get("context", [])]} for c in cands]}
            records.append(rec)
            d, v, sec = u["key"]
            f.write(json.dumps({"doc_key": d, "version": v, "section": sec, **{k: rec[k] for k in
                                ("match_type", "pred", "hunks", "extract_failed", "candidates")}},
                               ensure_ascii=False) + "\n")
    para_preds = project_to_paragraphs(annotations, pred_by_section, sections)
    with (run_dir / "paragraph_predictions.jsonl").open("w", encoding="utf-8") as f:
        for (d, v, p), labs in sorted(para_preds.items()):
            f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": p, "pred": sorted(labs)},
                               ensure_ascii=False) + "\n")

    gold = gold_units(annotations)
    report = evaluate(gold, para_preds)
    para_section = {(a["doc_key"], a["rev_new_id"], int(a["paragraph_idx"])): paragraph_section(a, sections)
                    for a in annotations}
    report["diagnostics"] = diagnostics(gold, records, para_section, para_preds)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"),
        "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME") if embedder else None,
        "versions": args.versions, "docs": len(doc_keys), "context": args.context, "label": args.label,
        "single_label": args.single_label,
        "config": args.config_file,
        "changed_sections": len(units), "match_types": match_types, "context_requests": len(ctx_jobs),
        "pair_requests": len(pair_jobs), "verify_requests": len(verify_jobs),
        "context_facts": sum(len(v) for v in ctx_facts.values()),
        "kg": ({k: sum(kg.kg.stats()[k] for kg in ctx_kg.values()) for k in
                ("entity_nodes", "chunk_nodes", "mentioned_in_edges", "raw_facts", "merged_facts",
                 "facts_in_several_chunks", "entities_in_several_sections")} if ctx_kg else None),
        "extraction_parse_failures": n_extract_fail, "verify_parse_failures": n_verify_fail,
        "request_failures": n_request_fail,
        "params": {k: getattr(args, k) for k in ("label", "context", "max_candidates", "top_k", "sim_threshold",
                                                 "alias_threshold", "no_embed", "title_threshold",
                                                 "content_threshold", "lookback", "linker")},
    }
    report["llm_usage"] = llm.usage.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {run_dir}")
