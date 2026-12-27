"""
KGC: conflict detection between revisions with a knowledge graph of facts.

Setting A (default, same input as the WikiSTAR baseline: v0 and vk; can output
all 8 HKGC labels). Per (doc, vk):
  1. diff     : unchanged paragraph -> NONE (no LLM); otherwise the sentence
                diff (common/diff.py, the same hunks the diff+LLM baseline gets)
  2. context  : KG of the original article: facts of every v0 unit (paragraphs,
                infobox, tables; --context full, LLM, cached and shared with
                setting B) or of its tables only (--context tables, rules)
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

Setting B (--setting B): detect contradictions *inside* a synthetic revision
vk, without access to v0, by retrieving related facts through a document
knowledge graph. Per (doc, vk):
  1. units    : eligible paragraphs (HKGC segmentation) + tables/infobox
  2. extract  : one LLM call per unit -> atomic facts (subject, relation, object,
                type, time, evidence) with provenance
  3. KG       : canonical entity nodes (aliases merged by embedding similarity),
                facts as typed edges
  4. retrieve : for each paragraph fact, facts elsewhere in the document of the
                same type that share a node (1-hop) or have a similar
                subject+relation, and state a different value -> candidate pairs
  5. verify   : the LLM judges batches of candidate pairs (contradiction? type?
                which side is suspect?)
  6. predict  : suspect paragraphs get the pair's label; unknown side -> the side
                with less support in the KG; tie -> both paragraph ends

Only candidate pairs reach the verifier, never the whole document. LLM requests
and tokens are counted by common/llm.py (embedding requests are not).

Usage
  python CDC/kgc/run.py --dry-run           # setting A: request estimate, no API
  python CDC/kgc/run.py --limit-docs 2      # quick check
  python CDC/kgc/run.py                     # setting A, all 65 articles, v1 v2 v3
  python CDC/kgc/run.py --setting B         # setting B (vk only)
  python CDC/kgc/run.py --setting B --include-v0   # B also on originals (false alarms)
  python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/setting_A/metrics.json

Outputs go to CDC/result/kgc/<model>/setting_<A|B>/; the LLM cache
CDC/result/kgc/<model>/llm_cache.jsonl is shared by both settings.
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

from common.llm import ChatLLM, Embedder, embedding_configured, llm_configured, load_env  # noqa: E402
from common.evaluate import evaluate, gold_units  # noqa: E402
from common.diff import hunks, render_hunks  # noqa: E402
from common.paragraphs import paragraph_pairs, v0_units  # noqa: E402
from kgc.compare import ContextKG, candidates, edited_values, embed_strings_for_pairs, parse_pairs, table_facts  # noqa: E402
from kgc.evaluate import diagnostics, diagnostics_a, print_report  # noqa: E402
from kgc.extract import build_extract_prompt, parse_facts  # noqa: E402
from kgc.graph import DocKG  # noqa: E402
from common.parse import extraction_units, parse_blocks  # noqa: E402
from kgc.prompts import PAIR_EXTRACT_PROMPT  # noqa: E402
from kgc.verify import build_verify_a_prompt, build_verify_prompt, parse_verdicts, parse_verify_a  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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


def run_a(args, annotations, doc_keys, titles, use_embed, base_dir, out_dir):
    """Setting A: v0 vs vk. Sentence diff -> fact pairs -> KG context -> verification."""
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

    llm = ChatLLM(base_dir / "llm_cache.jsonl")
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
        verify_jobs.append((p, build_verify_a_prompt(titles[d], p["section"], p["hunks_text"], p["candidates"],
                                                     context)))
    print(f"[kg] {len(verify_jobs)} of {len(changed)} changed paragraphs have candidates -> verification")
    raw = run_pool(lambda job: llm.complete(job[1]), verify_jobs, args.workers, "verify")
    n_verify_fail = 0
    for (p, _), res in zip(verify_jobs, raw):
        if isinstance(res, Exception):
            n_request_fail += 1
            continue
        verdicts = parse_verify_a(res[0], p["candidates"])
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
    report["diagnostics"] = diagnostics_a(gold, records)
    report["run"] = {
        "setting": "A",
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
    ap = argparse.ArgumentParser(description="KGC: conflict detection between revisions with a fact KG")
    ap.add_argument("--setting", choices=["A", "B"], default="A",
                    help="A: v0 vs vk (same input as WikiSTAR); B: vk only")
    ap.add_argument("--data", type=Path, default=CDC_DIR / "dataset" / "data")
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--include-v0", action="store_true", help="B only: also run on v0 to count false alarms")
    ap.add_argument("--out", type=Path, default=CDC_DIR / "result" / "kgc")
    ap.add_argument("--env", type=Path, default=CDC_DIR / ".env")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--context", choices=["full", "tables", "none"], default="full",
                    help="A: KG context from every unit of v0 (LLM), from its tables only (rules), or none")
    ap.add_argument("--max-candidates", type=int, default=12, help="A: claims sent to the verifier per paragraph")
    ap.add_argument("--top-k", type=int, default=3,
                    help="A: related KG facts shown per claim; B: candidates kept per paragraph fact")
    ap.add_argument("--max-pairs", type=int, default=80, help="candidate pairs per document")
    ap.add_argument("--sim-threshold", type=float, default=0.5,
                    help="subject+relation similarity for facts not linked in the KG")
    ap.add_argument("--alias-threshold", type=float, default=0.9, help="embedding cosine to merge entity aliases")
    ap.add_argument("--verify-batch", type=int, default=8, help="candidate pairs per verification request")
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

    annotations = [r for r in load_jsonl(args.data / "all_annotations.jsonl") if r["rev_new_id"] in args.versions]
    doc_keys = sorted({r["doc_key"] for r in annotations})
    if args.limit_docs:
        doc_keys = doc_keys[:args.limit_docs]
        annotations = [r for r in annotations if r["doc_key"] in doc_keys]
    titles = {r["doc_key"]: r["title"] for r in annotations}
    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", os.environ.get("LLM_MODEL_NAME", "")) or "dry-run"
    base_dir = args.out / ("dry-run" if args.dry_run else model_tag)
    out_dir = base_dir / f"setting_{args.setting}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.setting == "A":
        return run_a(args, annotations, doc_keys, titles, use_embed, base_dir, out_dir)

    # ---- 1. units per (doc, version) ----
    para_texts = defaultdict(dict)
    for r in annotations:
        para_texts[(r["doc_key"], r["rev_new_id"])][r["paragraph_idx"]] = r["text_new"]
    doc_units: dict[tuple, list[dict]] = {}
    for d in doc_keys:
        v0_blocks = parse_blocks((args.data / "revisions" / d / "v0_original.md").read_text(encoding="utf-8"))
        if args.include_v0:
            doc_units[(d, "v0")] = extraction_units(v0_blocks)
        for v in args.versions:
            doc_units[(d, v)] = extraction_units(v0_blocks, para_texts[(d, v)])
    doc_versions = list(doc_units)

    jobs = [(dv, u, build_extract_prompt(titles[dv[0]], u)) for dv, us in doc_units.items() for u in us]
    distinct = len({p for _, _, p in jobs})
    print(f"[prep] {len(doc_versions)} documents, {len(jobs)} extraction units ({distinct} distinct texts)")

    if args.dry_run:
        with (out_dir / "extract_prompts.jsonl").open("w", encoding="utf-8") as f:
            for (d, v), u, p in jobs:
                f.write(json.dumps({"doc_key": d, "version": v, "loc": u["loc"], "kind": u["kind"], "prompt": p},
                                   ensure_ascii=False) + "\n")
        max_verify = len(doc_versions) * -(-args.max_pairs // args.verify_batch)
        print(f"[dry-run] extraction requests: {len(jobs)}; verification requests: at most {max_verify} "
              f"(<= {args.max_pairs} pairs/doc, {args.verify_batch} pairs/request). Prompts: {out_dir / 'extract_prompts.jsonl'}")
        return

    llm = ChatLLM(base_dir / "llm_cache.jsonl")
    embed_fn = CachedEmbedder(Embedder()) if use_embed else None

    # ---- 2. extraction ----
    raw = run_pool(lambda job: llm.complete(job[2]), jobs, args.workers, "extract")
    facts_by_doc = defaultdict(list)
    n_extract_fail = n_request_fail = 0
    with (out_dir / "facts.jsonl").open("w", encoding="utf-8") as f:
        for ((d, v), u, _), res in zip(jobs, raw):
            if isinstance(res, Exception):
                n_request_fail += 1
                continue
            facts = parse_facts(res[0], u)
            if facts is None:
                n_extract_fail += 1
                continue
            facts_by_doc[(d, v)].extend(facts)
            f.write(json.dumps({"doc_key": d, "version": v, "loc": u["loc"], "facts": facts}, ensure_ascii=False) + "\n")

    # ---- 3-4. KG + candidate retrieval ----
    kgs, verify_jobs = {}, []
    n_candidates = 0
    for dv in doc_versions:
        kg = DocKG(facts_by_doc[dv])
        kg.canonicalize(embed_fn, args.alias_threshold)
        kg.embed_keys(embed_fn)
        pairs = kg.candidate_pairs(args.top_k, args.max_pairs, args.sim_threshold)
        kgs[dv] = kg
        n_candidates += len(pairs)
        for s in range(0, len(pairs), args.verify_batch):
            batch = pairs[s:s + args.verify_batch]
            verify_jobs.append((dv, batch, build_verify_prompt(titles[dv[0]], kg.facts, batch)))
    print(f"[kg] {sum(len(k.facts) for k in kgs.values())} facts, {n_candidates} candidate pairs, "
          f"{len(verify_jobs)} verification requests")

    # ---- 5. verification ----
    raw = run_pool(lambda job: llm.complete(job[2]), verify_jobs, args.workers, "verify")
    verified, n_verify_fail = [], 0
    with (out_dir / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for (dv, batch, _), res in zip(verify_jobs, raw):
            if isinstance(res, Exception):
                n_request_fail += 1
                continue
            verdicts = parse_verdicts(res[0], len(batch))
            if verdicts is None:
                n_verify_fail += 1
                continue
            kg = kgs[dv]
            for (i, j, score, via), vd in zip(batch, verdicts):
                a, b = kg.facts[i], kg.facts[j]
                rec = {"doc": dv[0], "ver": dv[1], "a": a, "b": b, "score": round(score, 4), "via": via, **vd}
                if vd["contradiction"]:
                    # ---- 6. suspect side ----
                    if vd["suspect"] == "A":
                        sus = [a]
                    elif vd["suspect"] == "B":
                        sus = [b]
                    else:
                        sa, sb = kg.support(a), kg.support(b)
                        sus = [a] if sa < sb else [b] if sb < sa else [a, b]
                    rec["suspects"] = [x["para_idx"] for x in sus if x["para_idx"] is not None]
                    rec["ends"] = [a["para_idx"], b["para_idx"]]
                    verified.append({"doc": dv[0], "ver": dv[1], "type": vd["type"],
                                     "ends": rec["ends"], "suspects": rec["suspects"]})
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- paragraph predictions: suspect -> its conflict label, otherwise NONE ----
    preds = {}
    for (d, v), us in doc_units.items():
        for u in us:
            if u["para_idx"] is not None:
                preds[(d, v, u["para_idx"])] = set()
    for p in verified:
        for s in p["suspects"]:
            preds[(p["doc"], p["ver"], s)].add(f"{p['type']}_CONFLICT")
    preds = {k: (labs or {"NONE"}) for k, labs in preds.items()}
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for (d, v, p), labs in sorted(preds.items()):
            f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": p, "pred": sorted(labs)},
                               ensure_ascii=False) + "\n")

    # ---- standard HKGC evaluation (synthetic versions) + setting-B diagnostics ----
    gold = gold_units(annotations)
    report = evaluate(gold, {k: v for k, v in preds.items() if k[1] != "v0"})
    v0_flagged = sum(1 for k, labs in preds.items() if k[1] == "v0" and labs != {"NONE"})
    report["diagnostics"] = diagnostics(gold, verified, doc_versions, v0_flagged)
    report["run"] = {
        "setting": "B",
        "llm_model": os.environ.get("LLM_MODEL_NAME"),
        "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME") if use_embed else None,
        "versions": args.versions, "include_v0": args.include_v0, "docs": len(doc_keys),
        "extraction_units": len(jobs), "facts": sum(len(k.facts) for k in kgs.values()),
        "candidate_pairs": n_candidates, "verified_contradictions": len(verified),
        "extraction_parse_failures": n_extract_fail, "verify_parse_failures": n_verify_fail,
        "request_failures": n_request_fail,
        "params": {k: getattr(args, k) for k in ("top_k", "max_pairs", "sim_threshold", "alias_threshold",
                                                 "verify_batch", "no_embed")},
    }
    report["llm_usage"] = llm.usage.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {out_dir}")


if __name__ == "__main__":
    main()
