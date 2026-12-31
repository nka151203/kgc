"""
KGC: conflict detection between two revisions (v0, vk) with a knowledge graph.
Same input and output as the WikiSTAR baseline (v0 and vk in, HKGC labels per
paragraph out), scored by the same evaluator. One label per section by default,
as the HKGC gold has (common/config.py MULTI_LABEL; --multi-label: every label).

--label kg (default): the (small) LM extracts and answers yes/no questions;
every label comes from the diff of two small graphs.
  1. mapping  : WikiSTAR fetch + FlexibleRevisionLinker (common/sections.py) ->
                changed sections of vk with their previous section
  2. diff     : sentence diff of the two sections (common/diff.py); no hunk ->
                NO_CHANGE
  3. graphs   : only the changed sentences of the two sections the diff
                touches. --edit-scope split (default, kgc/joint.py): the changes
                are grouped (at most --chunk-tokens 1200 tokens of old + new
                text per group) and each side of a group gets its own call: its
                changed sentences, --context-sentences 1 unchanged sentence of
                its own side around each change (no facts from it). A call
                never sees the other revision, so nothing leaks between them
                -> G_old, G_new. No infobox in the prompt (it cost ~37% of the
                input tokens, and a small LM may copy a name or a number from
                it over the changed sentence).
                --edit-scope joint (ablation): one call sees both sides and
                names things identically on both (risk: the other side leaks
                into the facts). Other ablations, two calls per edit: --edit-scope section
                (whole old / new section, the earlier design) or hunks (changed
                sentences only), MiniRAG token chunking (kgc/chunking.py:
                --chunk-tokens 1200, --chunk-overlap 100), --extract facts
                (kgc/facts.py: the old KGC fact JSON) or records (MiniRAG).
                No graph of the whole article. Entity nodes linked
                to section nodes, merged by identical normalized name only.
                --max-tokens caps each answer.
  4. graph diff (kgc/graphdiff.py): a node is its normalized name (only
                identical names are one node), then nodes aligned by the SLM
                (name cosine > --node-ask-threshold 0.75 and name fuzzy score >
                --node-fuzzy-threshold 0.5: "same entity?", with
                the sentence of each). Every fact keeps the hunks it was
                extracted from ("in a changed sentence?"). No surface rule
                gives a label: an old-only node replaced by a new-only one ->
                {TYPE}_CONFLICT when code finds different typed values (dates,
                numbers with the same unit), else when the SLM says "not the
                same entity"; statements between kept nodes merged above
                --edge-merge-threshold 0.95, an old one left apart from a
                changed sentence and its closest new one (cosine >
                --edge-ask-threshold 0.5) -> "can both be true?", "no" ->
                EVENT_CONFLICT; an old node gone -> "does the revised text
                still state this?", "no" -> INFO_LOSS; [^N] gone -> INFO_LOSS;
                none -> NO_CHANGE
  5. predict  : section labels -> paragraphs with WikiSTAR's projection

--label llm (ablation): fact pairs of each edit + KG context, and one LLM call
per section verifies and types every candidate.

LLM requests and tokens are counted by common/llm.py (embedding requests are not).

Usage
  python CDC/kgc/run.py --dry-run           # request estimate, no API
  python CDC/kgc/run.py --limit-docs 2      # quick check
  python CDC/kgc/run.py                     # all 65 articles, v1 v2 v3 (one label per section)
  python CDC/kgc/run.py --multi-label       # every label (WikiSTAR's original setting), in <run>_multi/
  python CDC/kgc/run.py --edit-scope section  # ablation: two calls per edit, whole sections (earlier design)
  python CDC/kgc/run.py --edit-scope hunks    # ablation: two calls per edit, changed sentences only
  python CDC/kgc/run.py --edit-scope section --extract records   # ablation: MiniRAG records
  python CDC/kgc/run.py --label llm         # ablation: the LLM classifies
  python CDC/kgc/run.py --config my_config.py   # hyperparameters from a copy of kgc/config.py
  python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/kg_split/metrics.json

The LLM cache is CDC/result/kgc/<model>/llm_cache.jsonl (shared by every
configuration); outputs go to CDC/result/kgc/<model>/kg[_split|_joint|_hunks][_records]/
(--label kg) or <model>/llm_<context>/ (--label llm).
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
from common import config as SHARED  # noqa: E402
from common.evaluate import evaluate, gold_units  # noqa: E402
from common.llm import ChatLLM, Embedder, embedding_configured, llm_configured, load_env  # noqa: E402
from common.data import load_annotations, v0_units  # noqa: E402
from common.sections import (NO_CHANGE, extract_sections_with_content, paragraph_section,  # noqa: E402
                             project_to_paragraphs, read_revision, section_of, section_pairs, LINKERS)
from kgc.compare import (ContextKG, candidates, edited_values, embed_strings_for_pairs,  # noqa: E402
                         parse_pairs, table_facts)
from kgc.evaluate import diagnostics, graph_diagnostics, print_report  # noqa: E402
from kgc.extract import build_extract_prompt, parse_facts  # noqa: E402
from kgc.prompts import PAIR_EXTRACT_PROMPT, VALUE_RULES, type_definitions  # noqa: E402
from kgc.verify import build_verify_prompt, parse_verdicts  # noqa: E402

CITATION = re.compile(r"\[\^\d+\]")       # a citation marker of the section text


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


def run_graph(args, annotations, doc_keys, titles, out_dir):
    """--label kg (default): the (small) LM extracts two small graphs per changed
    section and answers yes/no questions; labels come from the graph diff."""
    from kgc.chunking import chunking_by_token_size
    from kgc.graphdiff import SectionDiff, parse_yes_no, section_labels
    from kgc.minirag import EntityGraph
    joint = args.edit_scope == "joint"
    if args.edit_scope in ("joint", "split"):
        if args.extract != "facts":
            sys.exit(f"--edit-scope {args.edit_scope} extracts facts only (--extract facts)")
        from kgc import joint as J
    if args.extract == "facts":
        from kgc.facts import build_prompt, parse_response
    else:
        from kgc.minirag import build_prompt, parse_records

        def parse_response(text, source=None):
            return (*parse_records(text), False)

    embedder = CachedEmbedder(Embedder()) if embedding_configured() else None
    kg_embed = None if args.no_embed else embedder

    # ---- 1. WikiSTAR fetch + linking -> section pairs; sentence diff ----
    units, sections = section_pairs(args.data, doc_keys, args.versions, embedder, args.title_threshold,
                                    args.content_threshold, args.lookback, args.linker)
    for u in units:
        u["hunks"] = hunks(u["old"], u["new"]) if u["old"] is not None else []
    with_hunks = [u for u in units if u["hunks"]]
    match_types = dict(Counter(u["match_type"] for u in units))

    # ---- 2. extraction requests: the changed text on each side of each edit, MiniRAG chunking ----
    prompts: dict[str, object] = {}
    sources: dict[str, object] = {}       # prompt -> the passage(s) it shows: years they do not state are dropped

    def chunk_prompts(d, section, text):
        out = []
        for c in chunking_by_token_size(text, args.chunk_overlap, args.chunk_tokens):
            p = build_prompt(titles[d], section, c["content"])
            sources[p] = c["content"]
            out.append(p)
        return out

    for u in with_hunks if joint else []:
        # one call per group of changes: ORIGINAL and REVISED changed sentences together
        d, v, _ = u["key"]
        groups = J.group_changes(J.changes(u["old"], u["new"], args.context_sentences), args.chunk_tokens,
                                 args.chunk_overlap)
        u["joint_prompts"] = [J.build_prompt(titles[d], u["section"], g) for g in groups]
        u["joint_origins"] = [J.group_origin(g) for g in groups]
        for p, g in zip(u["joint_prompts"], groups):
            sources[p] = J.joint_sources(g)
        for p in u["joint_prompts"]:
            prompts.setdefault(p, None)
    for u in [] if joint else with_hunks:
        d, v, _ = u["key"]
        if args.edit_scope == "split":
            # the same groups of changes as joint, but one call per side: each sees its own revision only
            groups = J.group_changes(J.changes(u["old"], u["new"], args.context_sentences), args.chunk_tokens,
                                     args.chunk_overlap)
        for side, rev in (("old", "v0"), ("new", v)):
            sec = u["old_section"] if side == "old" else u["section"]
            if args.edit_scope == "split":
                built = [(J.build_side_prompt(titles[d], sec, g, side), J.group_origin(g, side)) for g in groups]
                for (p, _), g in zip(built, groups):
                    if p:
                        sources[p] = J.side_source(g, side)
                ps = [p for p, _ in built if p]
                u[f"{side}_parts"] = [(sec, ps)] if ps else []
                u[f"{side}_origins"] = [o for p, o in built if p]
                for p in ps:
                    prompts.setdefault(p, None)
                continue
            if args.edit_scope == "section":
                text = u[side] or ""
            else:                                # ablation: only the changed sentences
                text = "\n".join(h[side] for h in u["hunks"] if h[side])
            u[f"{side}_parts"] = [(sec, chunk_prompts(d, sec, text))] if text.strip() else []
            for _, ps in u[f"{side}_parts"]:
                for p in ps:
                    prompts.setdefault(p, None)
    if joint:
        n_rows = sum(len(u["joint_prompts"]) for u in with_hunks)
        scope = (f"joint extraction of the changed sentences of both sides, {args.context_sentences} context "
                 f"sentence(s) around each change, at most {args.chunk_tokens} tokens of text per call")
    else:
        n_rows = sum(len(ps) for u in with_hunks for side in ("old", "new") for _, ps in u[f"{side}_parts"])
        scope = (f"edit graphs from the {'section' if args.edit_scope == 'section' else 'changed sentences'}"
                 f"{f', one call per side, {args.context_sentences} context sentence(s) of its own side' if args.edit_scope == 'split' else ''}"
                 f", {args.chunk_tokens}-token chunks (overlap {args.chunk_overlap})")
    print(f"[prep] {len(units)} changed sections (match types {match_types}), {len(with_hunks)} with hunks; "
          f"--edit-scope {args.edit_scope}: {scope}; {n_rows} extraction calls from scratch, {len(prompts)} after "
          f"dedupe; yes/no checks are known only after extraction")
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for u in with_hunks if joint else []:
                for i, p in enumerate(u["joint_prompts"]):
                    f.write(json.dumps({"step": "edit_joint", "key": u["key"], "part": u["section"], "chunk": i,
                                        "prompt": p}, ensure_ascii=False) + "\n")
            for u in [] if joint else with_hunks:
                for side in ("old", "new"):
                    for title, ps in u[f"{side}_parts"]:
                        for i, p in enumerate(ps):
                            f.write(json.dumps({"step": f"edit_{side}", "key": u["key"], "part": title, "chunk": i,
                                                "prompt": p}, ensure_ascii=False) + "\n")
        print(f"[dry-run] {len(prompts)} extraction requests ({n_rows} from scratch). "
              f"Prompts: {out_dir / 'prompts.jsonl'}")
        return

    llm = ChatLLM(out_dir / "llm_cache.jsonl")       # one cache per model, shared by every configuration
    run_dir = out_dir / ("kg"
                         + {"section": "", "hunks": "_hunks", "joint": "_joint", "split": "_split"}[args.edit_scope]
                         + ("" if args.extract == "facts" else "_records")
                         + ("" if args.single_label else "_multi"))
    run_dir.mkdir(parents=True, exist_ok=True)
    keys = list(prompts)
    params = {"max_tokens": args.max_tokens} if args.max_tokens else {}
    if args.extract_temperature is not None:
        params["temperature"] = args.extract_temperature
    raw = run_pool(lambda prompt: llm.complete(prompt, **params), keys, args.workers, "extract")
    n_request_fail = n_empty = n_salvaged = n_capped = 0
    from kgc.facts import YEAR_STATS
    YEAR_STATS.clear()
    for k, res in zip(keys, raw):
        if isinstance(res, Exception):
            n_request_fail += 1
            prompts[k] = ([], [], [], []) if joint else ([], [])
        else:
            if joint:
                *parsed, salvaged = J.parse_response(res[0], sources.get(k))
                prompts[k] = tuple(parsed)
                ents = parsed[0] + parsed[2]
                n_empty += not any(parsed)
            else:
                ents, rels, salvaged = parse_response(res[0], sources.get(k))
                prompts[k] = (ents, rels)
                n_empty += not (ents or rels)
            n_salvaged += salvaged and bool(ents)
            n_capped += bool(args.max_tokens and res[1] and (res[1].get("completion_tokens") or 0) >= args.max_tokens)

    # ---- 3. two small graphs per edit: a node is its normalized name; citation markers as nodes ----
    graphs_of, diffs, fdiffs = {}, {}, {}
    for u in with_hunks:
        graphs = []
        for i, side in enumerate(("old", "new")):
            g = EntityGraph()
            if joint:
                title = u["old_section"] if side == "old" else u["section"]
                for p, o in zip(u["joint_prompts"], u["joint_origins"]):
                    g.add(*prompts[p][2 * i:2 * i + 2], section=title, origin=o)
            else:
                # where the facts come from (hunk indexes): split -> the prompt's group;
                # hunks -> every hunk (one text of all changed sentences); section -> unknown
                origins = u.get(f"{side}_origins")
                every = frozenset(range(len(u["hunks"]))) if args.edit_scope == "hunks" else None
                for title, ps in u[f"{side}_parts"]:
                    for j, p in enumerate(ps):
                        g.add(*prompts[p], section=title, origin=origins[j] if origins else every)
            graphs.append(g)
        # citation nodes: the original's from its changed sentences, the revision's from its whole section
        for i, h in enumerate(u["hunks"]):
            for m in CITATION.findall(h["old"]):
                graphs[0].citations.setdefault(m, set()).add(i)
        graphs[1].citations = {m: set() for m in CITATION.findall(u["new"] or "")}
        graphs_of[u["key"]] = tuple(graphs)
        if args.decide == "rules":
            diffs[u["key"]] = SectionDiff(*graphs, u["old_section"], u["section"], u["hunks"], u["new"], kg_embed,
                                          edge_merge_threshold=args.edge_merge_threshold,
                                          edge_ask_threshold=args.edge_ask_threshold,
                                          node_ask_threshold=args.node_ask_threshold,
                                          node_ask_top_k=args.node_ask_top_k,
                                          node_fuzzy_threshold=args.node_fuzzy_threshold)

    # ---- 4. questions to the SLM ----
    check_params = {"max_tokens": args.check_max_tokens} if args.check_max_tokens else {}
    if args.check_temperature is not None:
        check_params["temperature"] = args.check_temperature
    n_check_fail = 0

    def ask(jobs, label, parse=parse_yes_no, max_tokens=None):
        nonlocal n_check_fail
        flat = [(k, i, p) for k, ps in jobs.items() for i, p in enumerate(ps)]
        cp = {**check_params, **({"max_tokens": max_tokens} if max_tokens and args.check_max_tokens else {})}
        res = run_pool(lambda job: llm.complete(job[2], **cp), flat, args.workers, label) if flat else []
        answers = {k: [None] * len(ps) for k, ps in jobs.items()}
        for (k, i, _), r in zip(flat, res):
            if isinstance(r, Exception):
                n_check_fail += 1
            else:
                answers[k][i] = parse(r[0])
        return answers

    titles_of = {u["key"]: titles[u["key"][0]] for u in with_hunks}

    # ---- 4a. paraphrase gate (ablation; kgc/paraphrase.py: the two graphs only, no SLM) ----
    gate = {}
    if args.paraphrase_gate:
        from kgc.paraphrase import ParaphraseCheck
        gate = {k: ParaphraseCheck(*gs, kg_embed, tau=args.paraphrase_tau, cos_threshold=args.node_ask_threshold,
                                   fuzzy_threshold=args.node_fuzzy_threshold)
                for k, gs in graphs_of.items()}
    decided = [k for k in graphs_of if k not in gate or not gate[k].is_paraphrase]
    found, confirm_counts = {}, Counter()

    if args.decide == "facts":
        # ---- 4b. fact pairs of the two graphs (kgc/factdiff.py): no sentence is shown to the SLM ----
        from kgc.factdiff import FactDiff, parse_items, parse_letter
        hunks_of = {u["key"]: u["hunks"] for u in with_hunks}
        fdiffs = {k: FactDiff(*graphs_of[k], kg_embed, hunks=hunks_of[k], min_cos=args.fact_pair_min_cos,
                              top_k=args.fact_top_k, replaced_cos=args.fact_replaced_cos,
                              direct_cos=args.fact_direct_cos, context=args.fact_context, batch=args.fact_batch)
                  for k in decided}
        batch_tokens = 8 * args.fact_batch + 16          # one short line per item

        def stage(prompts_of, set_answers, label, parse, max_tokens=None):
            for retry in (False, True):                  # an unreadable answer is asked once more
                ans = ask({k: prompts_of(fd, retry) for k, fd in fdiffs.items()}, label + (" (retry)" if retry else ""),
                          parse=parse, max_tokens=max_tokens)
                for k, fd in fdiffs.items():
                    set_answers(fd, ans[k])
        stage(lambda fd, r: fd.filter_prompts(r), lambda fd, a: fd.set_filter_answers(a), "fact filter",
              parse_items, batch_tokens)
        stage(lambda fd, r: fd.confirm_prompts(r), lambda fd, a: fd.set_confirm_answers(a), "fact confirm",
              parse_letter)
        stage(lambda fd, r: fd.kind_prompts(r), lambda fd, a: fd.set_kind_answers(a), "fact kind",
              lambda t: parse_letter(t, "ABCDE"))
        found = {k: fd.findings() for k, fd in fdiffs.items()}
    else:
        ruled = {k: diffs[k] for k in decided}
        # graph alignment first: original-only / revised-only nodes with close names -> "same entity?"
        node_answers = ask({k: sd.node_prompts(titles_of[k]) for k, sd in ruled.items()}, "same-entity")
        for k, sd in ruled.items():
            sd.set_node_answers(node_answers[k])
        # then, in one round: substitutions code could not decide ("same entity?" /
        # "same place?"), statements left apart between two kept nodes ("can both be
        # true?"), the locations of the same statement ("same place?") and original
        # nodes the revision may no longer state ("still stated?"). Order matters:
        # qualifiers need the statement groups of edge_prompts, removal skips the
        # qualifiers already compared.
        jobs, cuts = {}, {}
        for k, sd in ruled.items():
            v, e = sd.verify_prompts(titles_of[k]), sd.edge_prompts(titles_of[k])
            q, r = sd.qualifier_prompts(titles_of[k]), sd.removal_prompts(titles_of[k])
            cuts[k] = (len(v), len(v) + len(e), len(v) + len(e) + len(q))
            jobs[k] = v + e + q + r
        answers = ask(jobs, "same-entity / same-relation / same-place / still-stated")
        for k, sd in ruled.items():
            a, b, c = cuts[k]
            sd.set_verify_answers(answers[k][:a])
            sd.set_edge_answers(answers[k][a:b])
            sd.set_qualifier_answers(answers[k][b:c])
            sd.set_removal_answers(answers[k][c:])

        # ---- 4c. confirmation (kgc/confirm.py): each finding of the rules -> A / B / C, only B is kept ----
        found = {k: sd.findings() for k, sd in ruled.items()}
        if args.confirm:
            from kgc.confirm import confirm_prompt, needs_confirm, parse_choice
            hunks_of = {u["key"]: u["hunks"] for u in with_hunks}
            todo = {k: [f for f in fs if needs_confirm(f)] for k, fs in found.items()}
            choices = ask({k: [confirm_prompt(f, hunks_of[k]) for f in fs] for k, fs in todo.items()}, "confirm",
                          parse=parse_choice)
            for k, fs in todo.items():
                for f, c in zip(fs, choices[k]):
                    f["confirm"] = c
                    confirm_counts[c or "unanswered"] += 1
                    confirm_counts[f"{f['rule']}:{c or 'unanswered'}"] += 1
                # B (contradicted) is kept; no readable answer is kept too (not taken as A)
                found[k] = [f for f in found[k] if not needs_confirm(f) or f["confirm"] in ("B", None)]

    # ---- 5. labels ----
    pred_by_section, records = {}, []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            d, v, sec = u["key"]
            sd, pc = diffs.get(u["key"]) or fdiffs.get(u["key"]), gate.get(u["key"])
            findings = found.get(u["key"], [])
            if pc is not None:
                if pc.is_paraphrase:
                    findings = []                          # the gate decided: no rule was asked
                elif not findings:
                    findings = [pc.fallback_finding()]     # NOT_PARAPHRASE, the rules found nothing
            ranked = section_labels(findings, single=args.single_label)
            pred_by_section[u["key"]] = set(ranked) or {NO_CHANGE}
            rec = {"key": u["key"], "pred": ranked or [NO_CHANGE], "match_type": u["match_type"],
                   "hunks": u["hunks"], "graph": sd.stats() if sd else None, "findings": findings,
                   "paraphrase": pc.result() if pc is not None else None}
            records.append(rec)
            f.write(json.dumps({"doc_key": d, "version": v, "section": sec, **{k: rec[k] for k in
                                ("match_type", "pred", "hunks", "graph", "findings", "paraphrase")}},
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
    graph_totals = Counter()
    for sd in [*diffs.values(), *fdiffs.values()]:
        graph_totals.update(sd.stats())
    for pc in gate.values():
        graph_totals.update(pc.stats())
    if gate:
        report["paraphrase_gate"] = paraphrase_report(annotations, para_section, gate, args.paraphrase_tau)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"),
        "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME") if embedder else None,
        "versions": args.versions, "docs": len(doc_keys), "label": "kg", "decide": args.decide,
        "extract": args.extract,
        "single_label": args.single_label,
        "changed_sections": len(units), "match_types": match_types,
        "edit_requests": len(prompts), "empty_extractions": n_empty, "request_failures": n_request_fail,
        "answers_at_max_tokens": n_capped, "salvaged_answers": n_salvaged, "check_failures": n_check_fail,
        "years": dict(YEAR_STATS),
        "graph": dict(graph_totals),
        "confirm": {"asked": sum(v for k, v in confirm_counts.items() if ":" not in k),
                    **{k: v for k, v in sorted(confirm_counts.items()) if ":" not in k},
                    "by_rule": {k: v for k, v in sorted(confirm_counts.items()) if ":" in k}}
                   if args.confirm and args.decide == "rules" else None,
        "config": args.config_file,
        "params": {k: getattr(args, k) for k in ("extract", "max_tokens", "extract_temperature", "edit_scope",
                                                 "context_sentences", "chunk_tokens",
                                                 "chunk_overlap", "node_ask_threshold", "node_fuzzy_threshold",
                                                 "node_ask_top_k", "edge_merge_threshold",
                                                 "decide", "fact_pair_min_cos", "fact_top_k", "fact_replaced_cos",
                                                 "fact_direct_cos", "fact_batch", "fact_context",
                                                 "confirm", "paraphrase_gate", "paraphrase_tau",
                                                 "edge_ask_threshold",
                                                 "check_max_tokens", "check_temperature", "no_embed", "title_threshold",
                                                 "content_threshold", "lookback", "linker")},
    }
    report["llm_usage"] = llm.usage.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {run_dir}")


def paraphrase_report(annotations, para_section, gate, tau) -> dict:
    """How well the gate's score S separates PARAPHRASE from the other labels on
    the changed paragraphs of the checked sections (each paragraph gets the S of
    its section): ROC-AUC and average precision (PR-AUC) do not depend on tau;
    precision / recall / F1 of PARAPHRASE at tau."""
    pts = []
    for a in annotations:
        if a["text_old"] == a["text_new"]:
            continue
        key = (a["doc_key"], a["rev_new_id"], para_section.get((a["doc_key"], a["rev_new_id"], int(a["paragraph_idx"]))))
        pc = gate.get(key)
        if pc is not None:
            pts.append((pc.result()["score"], pc.is_paraphrase, a["error_type"] == "PARAPHRASE"))
    pos = [s for s, _, y in pts if y]
    neg = [s for s, _, y in pts if not y]
    auc = (sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
           if pos and neg else None)
    ap, tp = 0.0, 0
    for i, (s, _, y) in enumerate(sorted(pts, key=lambda x: -x[0]), 1):
        if y:
            tp += 1
            ap += tp / i
    ap = ap / len(pos) if pos else None
    tp = sum(g and y for _, g, y in pts)
    npred = sum(g for _, g, _ in pts)
    prec = tp / npred if npred else 0.0
    rec = tp / len(pos) if pos else 0.0
    return {"tau": tau, "sections": len(gate), "paraphrase_sections": sum(pc.is_paraphrase for pc in gate.values()),
            "paragraphs": len(pts), "gold_paraphrase": len(pos),
            "roc_auc": None if auc is None else round(auc, 4), "pr_auc": None if ap is None else round(ap, 4),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}


def temperature(s: str) -> float | None:
    """--extract-temperature / --check-temperature: a number, or 'server' / 'none' (not sent)."""
    return None if s.lower() in ("server", "none") else float(s)


def load_config(path: Path | None):
    """kgc/config.py, with the names a --config file sets replacing its values."""
    import importlib.util
    from kgc import config as base
    names = {k: getattr(base, k) for k in dir(base) if k.isupper()}
    if path is None:
        return names, "kgc/config.py"
    spec = importlib.util.spec_from_file_location("kgc_user_config", path)
    if spec is None or spec.loader is None:
        sys.exit(f"--config: cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    unknown = sorted(k for k in dir(mod) if k.isupper() and k not in names)
    if unknown:
        sys.exit(f"--config {path}: unknown names {unknown} (see kgc/config.py)")
    names.update({k: getattr(mod, k) for k in dir(mod) if k.isupper()})
    return names, str(path)


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None,
                     help="Python file of hyperparameters (the form of kgc/config.py); flags still override it")
    cfg, cfg_name = load_config(pre.parse_known_args()[0].config)
    ap = argparse.ArgumentParser(description="KGC: conflict detection between v0 and vk with a fact KG",
                                 parents=[pre])
    ap.add_argument("--data", type=Path, default=CDC_DIR / "dataset" / "data")
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--out", type=Path, default=CDC_DIR / "result" / "kgc")
    ap.add_argument("--env", type=Path, default=CDC_DIR / ".env")
    ap.add_argument("--workers", type=int, default=cfg["WORKERS"])
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--context", choices=["full", "tables", "none"], default=cfg["CONTEXT"],
                    help="--label llm: the article's KG from every unit of v0, from its tables / infobox only, or none")
    ap.add_argument("--multi-label", action="store_true", default=SHARED.MULTI_LABEL,
                    help="every label per section (WikiSTAR's original setting); default (common/config.py MULTI_LABEL=False): one label per section, as the HKGC gold has (KGC: the label most findings give, ties: the earliest hunk); "
                         "--multi-label outputs go to <run>_multi/")
    ap.add_argument("--label", choices=["kg", "llm"], default="kg",
                    help="kg: MiniRAG-style extraction, labels from a graph diff, no LLM classification; "
                         "llm: fact pairs + LLM verification of every candidate (ablation)")
    ap.add_argument("--edit-scope", choices=["split", "joint", "section", "hunks"], default=cfg["EDIT_SCOPE"],
                    help="--label kg: split = one call per side, its changed sentences with its own context "
                         "sentences (default, no leak between revisions); joint = one call sees both "
                         "sides; section = two calls, whole old / new section; hunks = two calls, changed "
                         "sentences without context (ablations)")
    ap.add_argument("--context-sentences", type=int, default=cfg["CONTEXT_SENTENCES"],
                    help="--edit-scope split / joint: unchanged sentences shown before and after each change (no facts)")
    ap.add_argument("--extract", choices=["facts", "records"], default=cfg["EXTRACT"],
                    help="--label kg: facts = old KGC fact JSON (default); records = MiniRAG entity/relationship "
                         "records (ablation)")
    ap.add_argument("--max-tokens", type=int, default=cfg["MAX_TOKENS"],
                    help="--label kg: cap on each extraction answer (0 = server default)")
    ap.add_argument("--extract-temperature", type=temperature, default=cfg["EXTRACT_TEMPERATURE"],
                    help="--label kg: temperature of each extraction request ('server' = not sent, the server's "
                         "default)")
    ap.add_argument("--chunk-tokens", type=int, default=cfg["CHUNK_TOKENS"], help="MiniRAG chunk size (tiktoken gpt-4o tokens)")
    ap.add_argument("--chunk-overlap", type=int, default=cfg["CHUNK_OVERLAP"], help="MiniRAG chunk overlap (tokens)")
    ap.add_argument("--node-ask-threshold", type=float, default=cfg["NODE_ASK_THRESHOLD"],
                    help="--label kg: an original-only and a revised-only node with a name cosine above this -> "
                         "one yes/no SLM question (same entity?)")
    ap.add_argument("--node-fuzzy-threshold", type=float, default=cfg["NODE_FUZZY_THRESHOLD"],
                    help="--label kg: ... and a fuzzy score (difflib ratio) of the normalized names above this")
    ap.add_argument("--node-ask-top-k", type=int, default=cfg["NODE_ASK_TOP_K"],
                    help="--label kg: candidates asked per original-only node (best cosine first)")
    ap.add_argument("--edge-merge-threshold", type=float, default=cfg["EDGE_MERGE_THRESHOLD"],
                    help="--label kg: statements between two nodes merge above this relation cosine")
    ap.add_argument("--edge-ask-threshold", type=float, default=cfg["EDGE_ASK_THRESHOLD"],
                    help="--label kg: an original statement left apart and its closest revised one above this "
                         "cosine -> one yes/no SLM question; only a 'no' gives EVENT_CONFLICT")
    ap.add_argument("--paraphrase-gate", action=argparse.BooleanOptionalAction, default=cfg["PARAPHRASE_GATE"],
                    help="--label kg: decide PARAPHRASE first, on the two graphs only, without the SLM "
                         "(kgc/paraphrase.py: share of original typed nodes still in the revised graph); only the other "
                         "sections go to the conflict rules (--no-paraphrase-gate: the rules alone)")
    ap.add_argument("--decide", choices=["facts", "rules"], default=cfg["DECIDE"],
                    help="--label kg: facts = fact pairs of the two graphs only, no sentence (kgc/factdiff.py); "
                         "rules = graph rules + yes/no questions + --confirm (kgc/graphdiff.py, ablation)")
    ap.add_argument("--fact-pair-min-cos", type=float, default=cfg["FACT_PAIR_MIN_COS"],
                    help="--decide facts: a revised fact is a candidate at or above this cosine")
    ap.add_argument("--fact-top-k", type=int, default=cfg["FACT_TOP_K"],
                    help="--decide facts: candidates per original fact")
    ap.add_argument("--fact-replaced-cos", type=float, default=cfg["FACT_REPLACED_COS"],
                    help="--decide facts: a slot whose names have a cosine below this is replaced")
    ap.add_argument("--fact-direct-cos", type=float, default=cfg["FACT_DIRECT_COS"],
                    help="--decide facts: a pair above this cosine with one contradicting value is confirmed "
                         "without a B of the filter")
    ap.add_argument("--fact-batch", type=int, default=cfg["FACT_BATCH"],
                    help="--decide facts: pairs per filter question")
    ap.add_argument("--fact-context", type=int, default=cfg["FACT_CONTEXT"],
                    help="--decide facts: other nearby revised facts in the confirmation question")
    ap.add_argument("--confirm", action=argparse.BooleanOptionalAction, default=cfg["CONFIRM"],
                    help="--label kg: every finding of the graph rules (but a lost citation) -> one SLM question "
                         "with its sentences, A same / B contradicted / C lost; only B is kept (--no-confirm: the "
                         "rules alone)")
    ap.add_argument("--paraphrase-tau", type=float, default=cfg["PARAPHRASE_TAU"],
                    help="--label kg: S >= this -> PARAPHRASE (fixed, not tuned)")
    ap.add_argument("--check-max-tokens", type=int, default=cfg["CHECK_MAX_TOKENS"],
                    help="--label kg: cap on each yes/no answer (0 = server default)")
    ap.add_argument("--check-temperature", type=temperature, default=cfg["CHECK_TEMPERATURE"],
                    help="--label kg: temperature of each yes/no question ('server' = not sent, the server's default)")
    ap.add_argument("--max-candidates", type=int, default=cfg["MAX_CANDIDATES"], help="claims sent to the verifier per paragraph")
    ap.add_argument("--top-k", type=int, default=cfg["TOP_K"], help="related KG facts shown per claim")
    ap.add_argument("--sim-threshold", type=float, default=cfg["SIM_THRESHOLD"],
                    help="subject+relation similarity for facts not linked in the KG")
    ap.add_argument("--alias-threshold", type=float, default=cfg["ALIAS_THRESHOLD"],
                    help="--label llm: embedding cosine to merge entity aliases")
    ap.add_argument("--no-embed", action="store_true", default=cfg["NO_EMBED"],
                    help="graphs without embeddings (character similarity only); linking still uses them")
    ap.add_argument("--title-threshold", type=float, default=0.8, help="WikiSTAR linker")
    ap.add_argument("--content-threshold", type=float, default=0.99, help="WikiSTAR linker")
    ap.add_argument("--lookback", type=int, default=1000, help="WikiSTAR linker")
    ap.add_argument("--linker", choices=LINKERS, default="strict",
                    help="section mapping, the same for every method: strict (default; exact title first, "
                         "number guard, best candidate) or wikistar (WikiSTAR FlexibleRevisionLinker as is)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", type=Path, metavar="METRICS_JSON")
    args = ap.parse_args()
    args.single_label = not args.multi_label
    args.config_file = cfg_name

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
