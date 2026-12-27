"""
KGC: conflict detection between two revisions (v0, vk) with a knowledge graph
of facts. Same input and output as the WikiSTAR baseline (v0 and vk in, HKGC
labels per paragraph out), scored by the same evaluator.

Per (doc, vk):
  1. diff     : unchanged paragraph -> NONE (no LLM); otherwise the sentence
                diff (common/diff.py, the same hunks the diff+LLM baseline gets)
  2. context  : KG of the original article: facts of every v0 unit (paragraphs,
                infobox, tables; --context full, LLM, cached) or of its tables
                only (--context tables, rules), or none (--context none)
  3. pairs    : one LLM call per changed paragraph extracts aligned
                (old fact, new fact) pairs from the hunks
  4. compare  : every field compared (subject, relation, object, time) ->
                change / removal / addition candidates; none -> PARAPHRASE
  5. verify   : one LLM call per paragraph with candidates: the hunks, the
                label definitions, the candidates and, for each, the related
                facts the KG holds elsewhere in the article -> conflict (+ type)
                / removed / same
  6. predict  : conflict -> {TYPE}_CONFLICT; else removed -> INFO_LOSS;
                else PARAPHRASE

LLM requests and tokens are counted by common/llm.py (embedding requests are not).

Usage
  python CDC/kgc/run.py --dry-run           # request estimate per step, no API
  python CDC/kgc/run.py --limit-docs 2      # quick check
  python CDC/kgc/run.py                     # all 65 articles, v1 v2 v3
  python CDC/kgc/run.py --context none      # ablation: no KG context
  python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/metrics.json

Outputs and the LLM cache go to CDC/result/kgc/<model>/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KGC_DIR = Path(__file__).resolve().parent
CDC_DIR = KGC_DIR.parent
sys.path.insert(0, str(CDC_DIR))

from common.diff import hunks, render_hunks  # noqa: E402
from common.evaluate import evaluate, gold_units  # noqa: E402
from common.llm import ChatLLM, Embedder, embedding_configured, llm_configured, load_env  # noqa: E402
from common.paragraphs import load_annotations, paragraph_pairs, v0_units  # noqa: E402
from kgc.compare import (ContextKG, candidates, edited_values, embed_strings_for_pairs,  # noqa: E402
                         parse_pairs, table_facts)
from kgc.evaluate import diagnostics, print_report  # noqa: E402
from kgc.extract import build_extract_prompt, parse_facts  # noqa: E402
from kgc.prompts import PAIR_EXTRACT_PROMPT  # noqa: E402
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


def run(args, annotations, doc_keys, titles, use_embed, out_dir):
    """v0 vs vk: sentence diff -> fact pairs -> KG context -> verification."""
    # ---- 1. paragraph pairs + sentence diff (same as the diff+LLM baseline) ----
    paras = paragraph_pairs(args.data, annotations, doc_keys, args.versions)
    changed = [p for p in paras if p["changed"]]
    for p in changed:
        p["hunks"] = hunks(p["old"], p["new"])
        p["hunks_text"] = render_hunks(p["hunks"])
    with_hunks = [p for p in changed if p["hunks"]]

    # ---- 2. requests: KG of the original article (context) + fact pairs of each edit ----
    ctx_units = {d: (v0_units(args.data, d) if args.context != "none" else []) for d in doc_keys}
    ctx_jobs = []
    if args.context == "full":
        seen = set()
        for d, us in ctx_units.items():
            for u in us:
                prompt = build_extract_prompt(titles[d], u)
                if prompt not in seen:
                    seen.add(prompt)
                    ctx_jobs.append((d, u, prompt))
    pair_jobs = {}
    for p in with_hunks:
        prompt = PAIR_EXTRACT_PROMPT.format(title=titles[p["key"][0]], section=p["section"], hunks=p["hunks_text"])
        p["pair_prompt"] = prompt
        pair_jobs.setdefault(prompt, None)
    print(f"[prep] {len(paras)} paragraphs, {len(changed)} changed (unchanged -> NONE, no LLM), "
          f"{len(with_hunks)} with hunks; context={args.context}: {len(ctx_jobs)} context extraction requests; "
          f"{len(pair_jobs)} pair extraction requests")
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for d, u, prompt in ctx_jobs:
                f.write(json.dumps({"step": "context", "doc_key": d, "loc": u["loc"], "prompt": prompt},
                                   ensure_ascii=False) + "\n")
            for p in with_hunks:
                d, v, i = p["key"]
                f.write(json.dumps({"step": "pairs", "doc_key": d, "version": v, "paragraph_idx": i,
                                    "prompt": p["pair_prompt"]}, ensure_ascii=False) + "\n")
        print(f"[dry-run] context: {len(ctx_jobs)}, pairs: {len(pair_jobs)}, verification: at most "
              f"{len(with_hunks)} requests. Prompts: {out_dir / 'prompts.jsonl'}")
        return

    llm = ChatLLM(out_dir / "llm_cache.jsonl")
    embed_fn = CachedEmbedder(Embedder()) if use_embed else None
    n_request_fail = n_extract_fail = 0

    # ---- 3. context KG per document ----
    ctx_facts = defaultdict(list)
    if args.context == "full":
        raw = run_pool(lambda job: llm.complete(job[2]), ctx_jobs, args.workers, "context")
        for (d, u, _), res in zip(ctx_jobs, raw):
            if isinstance(res, Exception):
                n_request_fail += 1
                continue
            facts = parse_facts(res[0], u)
            if facts is None:
                n_extract_fail += 1
                continue
            ctx_facts[d].extend(facts)
    elif args.context == "tables":
        for d, us in ctx_units.items():
            for u in us:
                if u["kind"] != "paragraph":
                    ctx_facts[d].extend(table_facts(titles[d], u))
    ctx_kg = {d: ContextKG(ctx_facts[d], embed_fn, args.alias_threshold) for d in doc_keys} \
        if args.context != "none" else {}

    # ---- 4. fact pairs of each edit -> candidates (every field compared) ----
    prompts = list(pair_jobs)
    raw = run_pool(lambda prompt: llm.complete(prompt), prompts, args.workers, "pairs")
    for prompt, res in zip(prompts, raw):
        pair_jobs[prompt] = res
    for p in with_hunks:
        res = pair_jobs[p["pair_prompt"]]
        pairs = None
        if isinstance(res, Exception):
            n_request_fail += 1
        else:
            pairs = parse_pairs(res[0])
            if pairs is None:
                n_extract_fail += 1
        p["extract_failed"] = pairs is None
        p["candidates"] = candidates(pairs or [], args.max_candidates)
    if embed_fn is not None:   # warm the cache in large batches
        embed_fn([s for p in with_hunks for s in embed_strings_for_pairs(p["candidates"])])

    # ---- 5. KG context for each candidate + verification ----
    verify_jobs = []
    for p in with_hunks:
        if not p["candidates"]:
            continue
        d, _, i = p["key"]
        context = []
        for c in p["candidates"]:
            found, seen = [], set()
            if d in ctx_kg:
                for side in ("old", "new"):
                    if c[side]:
                        for g in ctx_kg[d].related(c[side], c["type"], f"p{i}", args.top_k, args.sim_threshold,
                                                   edited_values(c)):
                            if g["id"] not in seen:
                                seen.add(g["id"])
                                found.append(g)
            c["context"] = found[:args.top_k]
            context.append(c["context"])
        verify_jobs.append((p, build_verify_prompt(titles[d], p["section"], p["hunks_text"], p["candidates"],
                                                     context)))
    print(f"[kg] {len(verify_jobs)} of {len(changed)} changed paragraphs have candidates -> verification")
    raw = run_pool(lambda job: llm.complete(job[1]), verify_jobs, args.workers, "verify")
    n_verify_fail = 0
    for (p, _), res in zip(verify_jobs, raw):
        if isinstance(res, Exception):
            n_request_fail += 1
            continue
        verdicts = parse_verdicts(res[0], p["candidates"])
        if verdicts is None:
            n_verify_fail += 1
            continue
        for c, vd in zip(p["candidates"], verdicts):
            c.update(vd)

    # ---- 6. paragraph predictions ----
    preds, records = {}, []
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in paras:
            if not p["changed"]:
                preds[p["key"]] = {"NONE"}
                continue
            cands = p.get("candidates", [])
            types = {f"{c['type']}_CONFLICT" for c in cands if c.get("verdict") == "conflict" and c.get("type")}
            if types:
                labs = types
            elif any(c.get("verdict") == "removed" for c in cands):
                labs = {"INFO_LOSS"}
            else:
                labs = {"PARAPHRASE"}
            preds[p["key"]] = labs
            rec = {"key": p["key"], "pred": sorted(labs), "hunks": p["hunks"],
                   "extract_failed": p.get("extract_failed", False),
                   "candidates": [{"kind": c["kind"], "type": c["type"], "fields": c["fields"],
                                   "old": c["old"], "new": c["new"], "verdict": c.get("verdict"),
                                   "verdict_type": c.get("type") if c.get("verdict") == "conflict" else None,
                                   "reason": c.get("reason"), "n_context": len(c.get("context", [])),
                                   "context": [{k: g[k] for k in ("section", "subject", "relation", "object")}
                                               for g in c.get("context", [])]} for c in cands]}
            records.append(rec)
            d, v, i = p["key"]
            f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": i, **{k: rec[k] for k in
                                ("pred", "hunks", "extract_failed", "candidates")}}, ensure_ascii=False) + "\n")

    gold = gold_units(annotations)
    report = evaluate(gold, preds)
    report["diagnostics"] = diagnostics(gold, records)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"),
        "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME") if use_embed else None,
        "versions": args.versions, "docs": len(doc_keys), "context": args.context, "paragraphs": len(paras),
        "changed_paragraphs": len(changed), "context_requests": len(ctx_jobs), "pair_requests": len(pair_jobs),
        "verify_requests": len(verify_jobs), "context_facts": sum(len(v) for v in ctx_facts.values()),
        "extraction_parse_failures": n_extract_fail, "verify_parse_failures": n_verify_fail,
        "request_failures": n_request_fail,
        "params": {k: getattr(args, k) for k in ("context", "max_candidates", "top_k", "sim_threshold",
                                                 "alias_threshold", "no_embed")},
    }
    report["llm_usage"] = llm.usage.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {out_dir}")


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
    ap.add_argument("--max-candidates", type=int, default=12, help="claims sent to the verifier per paragraph")
    ap.add_argument("--top-k", type=int, default=3, help="related KG facts shown per claim")
    ap.add_argument("--sim-threshold", type=float, default=0.5,
                    help="subject+relation similarity for facts not linked in the KG")
    ap.add_argument("--alias-threshold", type=float, default=0.9, help="embedding cosine to merge entity aliases")
    ap.add_argument("--no-embed", action="store_true", help="lexical similarity only, no alias merging")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", type=Path, metavar="METRICS_JSON")
    args = ap.parse_args()

    if args.eval_only:
        print_report(json.loads(args.eval_only.read_text(encoding="utf-8")))
        return

    load_env(args.env)
    use_embed = embedding_configured() and not args.no_embed
    if not args.dry_run and not llm_configured():
        sys.exit("LLM_URL_BASE / LLM_MODEL_NAME missing in env.")
    if not use_embed and not args.no_embed and not args.dry_run:
        print("[warn] no embedding env: lexical similarity only, no alias merging")

    annotations, doc_keys, titles = load_annotations(args.data, args.versions, args.limit_docs)
    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", os.environ.get("LLM_MODEL_NAME", "")) or "dry-run"
    out_dir = args.out / ("dry-run" if args.dry_run else model_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    run(args, annotations, doc_keys, titles, use_embed, out_dir)


if __name__ == "__main__":
    main()
