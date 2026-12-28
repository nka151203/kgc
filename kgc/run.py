"""
KGC: conflict detection between two revisions (v0, vk) with a knowledge graph.
Same input and output as the WikiSTAR baseline (v0 and vk in, HKGC labels per
paragraph out, multi-label like WikiSTAR), scored by the same evaluator.

--label kg (default): the (small) LM only extracts, as in MiniRAG; every label
comes from the graph.
  1. mapping  : WikiSTAR fetch + FlexibleRevisionLinker (common/sections.py) ->
                changed sections of vk with their previous section
  2. diff     : sentence diff of the two sections (common/diff.py); no hunk ->
                NO_CHANGE
  3. chunk    : MiniRAG token chunking (kgc/chunking.py: tiktoken gpt-4o,
                --chunk-tokens 1200, --chunk-overlap 100), each WikiSTAR section
                cut on its own: every section of v0 (the article's KG, cached,
                shared by v1-v3; --context), and the old and new section of each
                edit (--edit-scope section; the old section's chunks are the KG's
                own) or only their changed sentences (--edit-scope hunks)
  4. extract  : one call per chunk. --extract facts (default, kgc/facts.py):
                the old KGC fact JSON (subject, relation, object, value, type,
                time, evidence), turned by code into entity nodes and edges;
                --extract records (ablation, kgc/minirag.py): MiniRAG entity and
                relationship records. Then the MiniRAG merge (majority-vote
                entity types, merged edges), entity nodes linked to *section*
                nodes, alias merging by embedding, typed values.
                --max-tokens caps each answer (complete facts of a cut answer
                are kept)
  5. graph diff (kgc/graphdiff.py): substitution of an entity by another of the
                same type -> {TYPE}_CONFLICT; entity or citation marker gone ->
                INFO_LOSS; relationship changed meaning -> EVENT_CONFLICT; new
                entity contradicting the KG -> {TYPE}_CONFLICT; none -> NO_CHANGE
  6. predict  : section labels -> paragraphs with WikiSTAR's projection

--label llm (ablation): fact pairs of each edit + KG context, and one LLM call
per section verifies and types every candidate.

LLM requests and tokens are counted by common/llm.py (embedding requests are not).

Usage
  python CDC/kgc/run.py --dry-run           # request estimate, no API
  python CDC/kgc/run.py --limit-docs 2      # quick check
  python CDC/kgc/run.py                     # all 65 articles, v1 v2 v3
  python CDC/kgc/run.py --context none      # ablation: no article KG (edit graphs only)
  python CDC/kgc/run.py --edit-scope hunks  # ablation: edit graphs from the changed sentences only
  python CDC/kgc/run.py --extract records   # ablation: MiniRAG records instead of facts
  python CDC/kgc/run.py --label llm         # ablation: the LLM classifies
  python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/kg_full/metrics.json

The LLM cache is CDC/result/kgc/<model>/llm_cache.jsonl (shared by every
configuration); outputs go to CDC/result/kgc/<model>/<label>_<context>/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KGC_DIR = Path(__file__).resolve().parent
CDC_DIR = KGC_DIR.parent
sys.path.insert(0, str(CDC_DIR))

from common.diff import hunks, render_hunks, split_sentences  # noqa: E402
from common.evaluate import evaluate, gold_units  # noqa: E402
from common.llm import ChatLLM, Embedder, embedding_configured, llm_configured, load_env  # noqa: E402
from common.data import load_annotations, v0_units  # noqa: E402
from common.sections import (NO_CHANGE, extract_sections_with_content, paragraph_section,  # noqa: E402
                             project_to_paragraphs, read_revision, section_of, section_pairs)
from kgc.compare import (ContextKG, candidates, edited_values, embed_strings_for_pairs,  # noqa: E402
                         parse_pairs, table_facts)
from kgc.evaluate import diagnostics, graph_diagnostics, print_report  # noqa: E402
from kgc.extract import build_extract_prompt, parse_facts  # noqa: E402
from kgc.prompts import PAIR_EXTRACT_PROMPT, VALUE_RULES, type_definitions  # noqa: E402
from kgc.verify import build_verify_prompt, parse_verdicts  # noqa: E402


class CachedEmbedder:
    """Embedder with an in-memory cache (unchanged text recurs across versions)."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.cache: dict[str, list[float]] = {}

    def __call__(self, texts: list[str]) -> list[list[float]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            for t, v in zip(todo, self.embedder.embed(todo)):
                self.cache[t] = v
        return [self.cache[t] for t in texts]


def run_pool(fn, jobs: list, workers: int, label: str) -> list:
    results = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, job): k for k, job in enumerate(jobs)}
        for n, fut in enumerate(as_completed(futures), 1):
            k = futures[fut]
            try:
                results[k] = fut.result()
            except Exception as e:  # keep going; counted by the caller
                results[k] = e
            if n % 50 == 0 or n == len(jobs):
                print(f"[{label}] {n}/{len(jobs)}")
    return results


def run_llm(args, annotations, doc_keys, titles, out_dir):
    """--label llm (ablation): WikiSTAR section mapping -> sentence diff -> fact pairs -> KG context ->
    LLM verification of every candidate."""
    embedder = CachedEmbedder(Embedder()) if embedding_configured() else None
    kg_embed = None if args.no_embed else embedder

    # ---- 1. WikiSTAR fetch + linking (common/sections.py) -> section pairs; sentence diff ----
    units, sections = section_pairs(args.data, doc_keys, args.versions, embedder, args.title_threshold,
                                    args.content_threshold, args.lookback)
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
    run_dir = out_dir / f"{args.label}_{args.context}"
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
                                                 "content_threshold", "lookback")},
    }
    report["llm_usage"] = llm.usage.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {run_dir}")


def kg_section_texts(v0_sections: dict, context: str) -> dict[str, str]:
    """Text of every v0 section for the article's KG: the WikiSTAR section
    content (the same text the edits are cut from, infobox and tables as
    markdown tables), keyed by the WikiSTAR title. --context tables keeps only
    the table rows of each section."""
    out = {}
    for title, info in v0_sections.items():
        text = info["content"]
        if context == "tables":
            text = "\n".join(line for line in text.split("\n") if line.lstrip().startswith("|"))
        if text.strip():
            out[title] = text
    return out

def run_graph(args, annotations, doc_keys, titles, out_dir):
    """--label kg (default): MiniRAG-style extraction by the (small) LM, labels from a graph diff."""
    from kgc.graphdiff import Resolver, diff, section_labels
    from kgc.minirag import EntityGraph
    if args.extract == "facts":
        from kgc.facts import build_prompt, parse_response
    else:
        from kgc.minirag import build_prompt, parse_records

        def parse_response(text):
            return (*parse_records(text), False)

    embedder = CachedEmbedder(Embedder()) if embedding_configured() else None
    kg_embed = None if args.no_embed else embedder

    # ---- 1. WikiSTAR fetch + linking -> section pairs; sentence diff ----
    units, sections = section_pairs(args.data, doc_keys, args.versions, embedder, args.title_threshold,
                                    args.content_threshold, args.lookback)
    for u in units:
        u["hunks"] = hunks(u["old"], u["new"]) if u["old"] is not None else []
    with_hunks = [u for u in units if u["hunks"]]
    match_types = dict(Counter(u["match_type"] for u in units))

    # ---- 2. extraction requests (MiniRAG chunking, per section): the article's KG + both sides of each edit ----
    from kgc.chunking import chunking_by_token_size

    def chunk_prompts(d, section, text):
        return [build_prompt(titles[d], section, c["content"])
                for c in chunking_by_token_size(text, args.chunk_overlap, args.chunk_tokens)]

    kg_sections = {d: kg_section_texts(sections[(d, "v0")], args.context) if args.context != "none" else {}
                   for d in doc_keys}
    prompts: dict[str, object] = {}
    kg_chunks = {}                                   # doc -> [(section, prompt)]
    for d, secs in kg_sections.items():
        kg_chunks[d] = [(sec, p) for sec, text in secs.items() for p in chunk_prompts(d, sec, text)]
        for _, p in kg_chunks[d]:
            prompts.setdefault(p, None)
    n_kg = len(prompts)
    for u in with_hunks:
        d = u["key"][0]
        for side in ("old", "new"):
            sec = u["old_section"] if side == "old" else u["section"]
            if args.edit_scope == "section":     # whole sections: the old side is the KG's own chunks (cached)
                text = u[side] or ""
            else:                                # ablation: only the changed sentences
                text = "\n".join(h[side] for h in u["hunks"] if h[side])
            u[f"{side}_prompts"] = chunk_prompts(d, sec, text) if text.strip() else []
            for p in u[f"{side}_prompts"]:
                prompts.setdefault(p, None)
    n_sec = sum(len(v) for v in kg_sections.values())
    print(f"[prep] {len(units)} changed sections (match types {match_types}), {len(with_hunks)} with hunks; "
          f"context={args.context}: {n_sec} v0 sections -> {sum(len(v) for v in kg_chunks.values())} chunks "
          f"({args.chunk_tokens} tokens, overlap {args.chunk_overlap}); {n_kg} KG extraction requests, "
          f"{len(prompts) - n_kg} edit extraction requests (--edit-scope {args.edit_scope}); "
          f"no LLM classification")
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for d, cs in kg_chunks.items():
                for i, (sec, p) in enumerate(cs):
                    f.write(json.dumps({"step": "kg", "doc_key": d, "section": sec, "chunk": i, "prompt": p},
                                       ensure_ascii=False) + "\n")
            for u in with_hunks:
                for side in ("old", "new"):
                    for i, p in enumerate(u[f"{side}_prompts"]):
                        f.write(json.dumps({"step": f"edit_{side}", "key": u["key"], "chunk": i, "prompt": p},
                                           ensure_ascii=False) + "\n")
        print(f"[dry-run] {len(prompts)} extraction requests ({n_kg} KG + {len(prompts) - n_kg} edit). "
              f"Prompts: {out_dir / 'prompts.jsonl'}")
        return

    llm = ChatLLM(out_dir / "llm_cache.jsonl")       # one cache per model, shared by every configuration
    run_dir = out_dir / (f"kg_{args.context}" + ("" if args.edit_scope == "section" else "_hunks")
                         + ("" if args.extract == "facts" else "_records"))
    run_dir.mkdir(parents=True, exist_ok=True)
    keys = list(prompts)
    params = {"max_tokens": args.max_tokens} if args.max_tokens else {}
    raw = run_pool(lambda prompt: llm.complete(prompt, **params), keys, args.workers, "extract")
    n_request_fail = n_empty = n_salvaged = n_capped = 0
    for k, res in zip(keys, raw):
        if isinstance(res, Exception):
            n_request_fail += 1
            prompts[k] = ([], [])
        else:
            ents, rels, salvaged = parse_response(res[0])
            prompts[k] = (ents, rels)
            n_empty += not (ents or rels)
            n_salvaged += salvaged and bool(ents)
            n_capped += bool(args.max_tokens and res[1] and (res[1].get("completion_tokens") or 0) >= args.max_tokens)

    # ---- 3. the article's KG (MiniRAG merge + aliases), one per document ----
    kgs, resolvers = {}, {}
    for d in doc_keys:
        if args.context == "none":
            kgs[d] = None
        else:
            g = EntityGraph()
            for sec, p in kg_chunks[d]:
                g.add(*prompts[p], section=sec)
            g.canonicalize(kg_embed, args.alias_threshold)
            kgs[d] = g
        resolvers[d] = Resolver(kgs[d], kg_embed, args.alias_threshold)

    # ---- 4. graph diff of each edit -> labels ----
    pred_by_section, records = {}, []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            d, v, sec = u["key"]
            findings = []
            if u["hunks"]:
                g_old, g_new = EntityGraph(), EntityGraph()
                for p in u["old_prompts"]:
                    g_old.add(*prompts[p], section=sec)
                for p in u["new_prompts"]:
                    g_new.add(*prompts[p], section=sec)
                findings = diff(g_old, g_new, kgs[d], resolvers[d], u["hunks"], u["new"], args.relation_threshold)
                u["n_entities"] = (len(g_old.names), len(g_new.names))
            ranked = section_labels(findings)
            pred_by_section[u["key"]] = set(ranked) or {NO_CHANGE}
            rec = {"key": u["key"], "pred": ranked or [NO_CHANGE], "match_type": u["match_type"],
                   "hunks": u["hunks"], "entities": u.get("n_entities"), "findings": findings}
            records.append(rec)
            f.write(json.dumps({"doc_key": d, "version": v, "section": sec, **{k: rec[k] for k in
                                ("match_type", "pred", "hunks", "entities", "findings")}},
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
    report["diagnostics"] = graph_diagnostics(gold, records, para_section, para_preds)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"),
        "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME") if embedder else None,
        "versions": args.versions, "docs": len(doc_keys), "label": "kg", "extract": args.extract, "context": args.context,
        "changed_sections": len(units), "match_types": match_types, "kg_requests": n_kg,
        "edit_requests": len(prompts) - n_kg, "empty_extractions": n_empty, "request_failures": n_request_fail,
        "answers_at_max_tokens": n_capped, "salvaged_answers": n_salvaged,
        "kg": ({k: sum(g.stats()[k] for g in kgs.values() if g) for k in
                ("entity_nodes", "relationship_edges", "section_nodes", "entity_section_links",
                 "entities_in_several_sections")}
               if any(kgs.values()) else None),
        "params": {k: getattr(args, k) for k in ("extract", "max_tokens", "context", "edit_scope", "chunk_tokens",
                                                 "chunk_overlap", "alias_threshold",
                                                 "relation_threshold", "no_embed",
                                                 "title_threshold", "content_threshold", "lookback")},
    }
    report["llm_usage"] = llm.usage.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {run_dir}")


def main():
    ap = argparse.ArgumentParser(description="KGC: conflict detection between v0 and vk with a fact KG")
    ap.add_argument("--data", type=Path, default=CDC_DIR / "dataset" / "data")
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--out", type=Path, default=CDC_DIR / "result" / "kgc")
    ap.add_argument("--env", type=Path, default=CDC_DIR / ".env")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--context", choices=["full", "tables", "none"], default="full",
                    help="the article's KG from every unit of v0, from its tables / infobox only, or none")
    ap.add_argument("--label", choices=["kg", "llm"], default="kg",
                    help="kg: MiniRAG-style extraction, labels from a graph diff, no LLM classification; "
                         "llm: fact pairs + LLM verification of every candidate (ablation)")
    ap.add_argument("--edit-scope", choices=["section", "hunks"], default="section",
                    help="--label kg: build the two edit graphs from the whole old / new section (default) or "
                         "only from the changed sentences (ablation)")
    ap.add_argument("--extract", choices=["facts", "records"], default="facts",
                    help="--label kg: facts = old KGC fact JSON (default); records = MiniRAG entity/relationship "
                         "records (ablation)")
    ap.add_argument("--max-tokens", type=int, default=8192,
                    help="--label kg: cap on each extraction answer (0 = server default)")
    ap.add_argument("--chunk-tokens", type=int, default=1200, help="MiniRAG chunk size (tiktoken gpt-4o tokens)")
    ap.add_argument("--chunk-overlap", type=int, default=100, help="MiniRAG chunk overlap (tokens)")
    ap.add_argument("--relation-threshold", type=float, default=0.8,
                    help="--label kg: embedding similarity under which a relationship has changed meaning")
    ap.add_argument("--max-candidates", type=int, default=12, help="claims sent to the verifier per paragraph")
    ap.add_argument("--top-k", type=int, default=3, help="related KG facts shown per claim")
    ap.add_argument("--sim-threshold", type=float, default=0.5,
                    help="subject+relation similarity for facts not linked in the KG")
    ap.add_argument("--alias-threshold", type=float, default=0.9, help="embedding cosine to merge entity aliases")
    ap.add_argument("--no-embed", action="store_true",
                    help="KG without embeddings (lexical similarity, no alias merging); linking still uses them")
    ap.add_argument("--title-threshold", type=float, default=0.8, help="WikiSTAR linker")
    ap.add_argument("--content-threshold", type=float, default=0.99, help="WikiSTAR linker")
    ap.add_argument("--lookback", type=int, default=1000, help="WikiSTAR linker")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", type=Path, metavar="METRICS_JSON")
    args = ap.parse_args()

    if args.eval_only:
        print_report(json.loads(args.eval_only.read_text(encoding="utf-8")))
        return

    load_env(args.env)
    if not embedding_configured():
        if not args.dry_run:
            sys.exit("EMBEDDING_URL_BASE / EMBEDDING_MODEL_NAME missing in env (needed for linking).")
        print("[warn] no embedding env: content similarity disabled (title matching only) for this dry run")
    if not args.dry_run and not llm_configured():
        sys.exit("LLM_URL_BASE / LLM_MODEL_NAME missing in env.")

    annotations, doc_keys, titles = load_annotations(args.data, args.versions, args.limit_docs)
    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", os.environ.get("LLM_MODEL_NAME", "")) or "dry-run"
    out_dir = args.out / ("dry-run" if args.dry_run else model_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    (run_graph if args.label == "kg" else run_llm)(args, annotations, doc_keys, titles, out_dir)


if __name__ == "__main__":
    main()
