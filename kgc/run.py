"""
KGC: conflict detection between two revisions (v0, vk) with a knowledge graph
of facts. Same input and output as the WikiSTAR baseline (v0 and vk in, HKGC
labels per paragraph out), scored by the same evaluator.

Per (doc, vk):
  1. mapping  : WikiSTAR fetch + FlexibleRevisionLinker (common/sections.py,
                the code the WikiSTAR baseline runs) -> changed sections of vk
                with their previous section; no previous section -> NO_CHANGE
  2. diff     : sentence diff of the two sections (common/diff.py, the same
                hunks the diff+LLM baseline gets); no hunk -> NO_CHANGE
  3. context  : KG of the original article: facts of every v0 unit (paragraphs,
                infobox, tables; --context full, LLM, cached) or of its tables
                only (--context tables, rules), or none (--context none)
  4. pairs    : one LLM call per changed section extracts aligned
                (old fact, new fact) pairs from the hunks
  5. compare  : every field compared (subject, relation, object, time) ->
                change / removal / addition candidates; none -> NO_CHANGE.
                --label kg: fields resolved against the KG first (same entity
                node = same; dates / numbers / durations as typed values)
  6. decide   : --label kg (default, kgc/decide.py): the KG settles what it
                can (same subject and relation on both sides with an entity of
                the article swapped for another, or a typed date / number
                replaced; candidate not touching the diff, or removed fact
                still stated -> same) and types the rest (entity type over
                the article, typed values); only the
                remaining "ambiguous" candidates go to one LLM call per
                section, with what the KG knows about their values.
                --label llm (ablation, previous design): one LLM call per
                section verifies and types every candidate
  7. predict  : ranked labels per section (diff overlap, rule-certain first);
                --single-label keeps the top one; section labels ->
                paragraphs with WikiSTAR's projection (unchanged paragraph ->
                NONE, NO_CHANGE -> PARAPHRASE)

LLM requests and tokens are counted by common/llm.py (embedding requests are not).

Usage
  python CDC/kgc/run.py --dry-run           # request estimate per step, no API
  python CDC/kgc/run.py --limit-docs 2      # quick check
  python CDC/kgc/run.py                     # all 65 articles, v1 v2 v3
  python CDC/kgc/run.py --single-label      # one label per section
  python CDC/kgc/run.py --context none      # ablation: no KG (rules on typed values only)
  python CDC/kgc/run.py --label llm         # ablation: the LLM decides every candidate
  python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/kg_full/metrics.json

The LLM cache is CDC/result/kgc/<model>/llm_cache.jsonl (shared by every
configuration); outputs go to CDC/result/kgc/<model>/<label>_<context>[_single]/.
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
from common.sections import NO_CHANGE, paragraph_section, project_to_paragraphs, section_pairs  # noqa: E402
from kgc.compare import (ContextKG, candidates, edited_values, embed_strings_for_pairs,  # noqa: E402
                         parse_pairs, table_facts)
from kgc.decide import changed_tokens, decide, kg_candidates, kg_note, section_labels  # noqa: E402
from kgc.evaluate import diagnostics, print_report  # noqa: E402
from kgc.extract import build_extract_prompt, parse_facts  # noqa: E402
from kgc.prompts import PAIR_EXTRACT_PROMPT, VALUE_RULES, type_definitions  # noqa: E402
from kgc.verify import build_verify_prompt, parse_verdicts  # noqa: E402


# rules whose conflict type comes from the KG (entity type over the article) or
# from a typed value (date -> TIME, number -> QUANTITY): the LLM judges conflict
# vs same, the type stays. Every other rule leaves the type to the LLM.
KG_TYPED_RULES = {"entity_changed", "date_changed", "number_changed"}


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


def run(args, annotations, doc_keys, titles, out_dir):
    """v0 vs vk: WikiSTAR section mapping -> sentence diff -> fact pairs -> KG context -> verification."""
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
    run_dir = out_dir / f"{args.label}_{args.context}{'_single' if args.single_label else ''}"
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
        if args.label == "kg":    # fields resolved against the KG (entity nodes, typed values)
            u["candidates"] = kg_candidates(pairs or [], ctx_kg.get(u["key"][0]), args.max_candidates)
        else:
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

    # ---- 5. decisions: KG rules (--label kg) and LLM verification ----
    verify_jobs = []
    for u in with_hunks:
        if not u["candidates"]:
            continue
        d = u["key"][0]
        exclude = edited_locs(u)
        if args.label == "kg":
            chg_old, chg_new = changed_tokens(u["hunks"])
            for c in u["candidates"]:
                dec = decide(c, ctx_kg.get(d), chg_old, chg_new, u["old"], u["new"])
                c["extracted_type"] = c["type"]
                c.update(dec, type=dec["type"] or c["type"])   # KG type when the rules give one
            ask = [c for c in u["candidates"] if c["verdict"] == "ambiguous"]
        else:
            ask = u["candidates"]
        if not ask:
            continue
        context, mentions, notes = [], [], []
        for c in ask:
            c["context"], c["mentions"] = kg_context(u, c, exclude)
            context.append(c["context"])
            mentions.append(c["mentions"])
            if args.label == "kg":
                c["kg_note"] = kg_note(c, ctx_kg.get(d), exclude)
                notes.append(c["kg_note"])
        verify_jobs.append((u, ask, build_verify_prompt(titles[d], u["section"], u["hunks_text"], ask, context,
                                                        mentions, notes if args.label == "kg" else None)))
    print(f"[decide] {len(verify_jobs)} of {len(units)} changed sections go to LLM verification "
          f"(label={args.label})")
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
            if args.label == "kg":
                c["asked_llm"] = True
                kg_type = c["type"]
                vd = verdicts[k] if verdicts else {"verdict": "same", "type": None, "reason": "verification failed"}
                c.update(vd)
                if c["verdict"] == "conflict" and (c["rule"] in KG_TYPED_RULES or not c["type"]):
                    c["type"] = kg_type          # the KG types the value; the LLM only judges it
                if c["verdict"] == "untyped":
                    c["verdict"], c["type"] = "conflict", kg_type
            elif verdicts:
                c.update(verdicts[k])

    # ---- 6. section labels -> paragraphs (WikiSTAR's projection) ----
    pred_by_section, records = {}, []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            cands = u.get("candidates", [])
            if args.label == "kg":
                ranked = section_labels(cands)
            else:
                ranked = list(dict.fromkeys(f"{c['type']}_CONFLICT" for c in cands
                                            if c.get("verdict") == "conflict" and c.get("type")))
                if not ranked and any(c.get("verdict") == "removed" for c in cands):
                    ranked = ["INFO_LOSS"]
            if args.single_label:
                ranked = ranked[:1]
            labs = set(ranked) or {NO_CHANGE}
            pred_by_section[u["key"]] = labs
            rec = {"key": u["key"], "pred": ranked or [NO_CHANGE], "match_type": u["match_type"],
                   "hunks": u["hunks"], "extract_failed": u.get("extract_failed", False),
                   "candidates": [{"kind": c["kind"], "type": c["type"], "fields": c["fields"],
                                   "old": c["old"], "new": c["new"], "verdict": c.get("verdict"),
                                   "verdict_type": c.get("type") if c.get("verdict") == "conflict" else None,
                                   "extracted_type": c.get("extracted_type"),
                                   "rule": c.get("rule"), "certain": c.get("certain"), "touch": c.get("touch"),
                                   "asked_llm": c.get("asked_llm", args.label == "llm" and "verdict" in c),
                                   "kg_note": c.get("kg_note"), "paired_from": c.get("paired_from"),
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
        "changed_sections": len(units), "match_types": match_types, "context_requests": len(ctx_jobs),
        "pair_requests": len(pair_jobs), "verify_requests": len(verify_jobs),
        "context_facts": sum(len(v) for v in ctx_facts.values()),
        "kg": ({k: sum(kg.kg.stats()[k] for kg in ctx_kg.values()) for k in
                ("entity_nodes", "chunk_nodes", "mentioned_in_edges", "raw_facts", "merged_facts",
                 "facts_in_several_chunks", "entities_in_several_sections")} if ctx_kg else None),
        "extraction_parse_failures": n_extract_fail, "verify_parse_failures": n_verify_fail,
        "request_failures": n_request_fail,
        "params": {k: getattr(args, k) for k in ("label", "single_label", "context", "max_candidates", "top_k", "sim_threshold",
                                                 "alias_threshold", "no_embed", "title_threshold",
                                                 "content_threshold", "lookback")},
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
                    help="KG context from every unit of v0 (LLM), from its tables only (rules), or none")
    ap.add_argument("--label", choices=["kg", "llm"], default="kg",
                    help="kg: labels from KG rules, the LLM only settles what they cannot; "
                         "llm: the LLM verifies and types every candidate (previous design, ablation)")
    ap.add_argument("--single-label", action="store_true",
                    help="keep one label per section: the top-ranked one (same rule as the baselines' flag)")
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
    run(args, annotations, doc_keys, titles, out_dir)


if __name__ == "__main__":
    main()
