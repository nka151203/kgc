"""
KGC: conflict detection between two revisions (v0, vk) with two small knowledge graphs.
Same input and output as the WikiSTAR baseline (v0 and vk in, HKGC labels per
paragraph out), scored by the same evaluator. One label per section by default,
as the HKGC gold has (common/config.py MULTI_LABEL; --multi-label: every label).
This file is the command line; the method is kgc/pipeline.py.

  kgc/
    run.py         command line, hyperparameters (config.py, --config)
    pipeline.py    --label kg: sections -> extraction -> two graphs -> decision -> labels
    extraction/    edit.py (hunks -> one request per side, split / joint), atomic statements,
                   facts.py (fact JSON, years grounded in the passage), chunking.py, prompts.py
    graph/         entity_graph.py (EntityGraph, canon_name), values.py (dates, quantities)
    decision/      factdiff.py (--decide facts: fact pairs, filter / confirm / kind), prompts.py,
                   labels.py (one label per section)
    evaluate.py    KGC diagnostics on top of common/evaluate.py
    util.py        parallel requests, cached embeddings, vectors, normalization
    ablations/     rules/ (--decide rules: graphdiff, confirm, paraphrase gate),
                   llm_label/ (--label llm: the LLM classifies), records.py (--extract records)
    viz/           graph viewer (export_graphs.py, server.py)

LLM requests and tokens are counted by common/llm.py (embedding requests are not).

Usage
  python CDC/kgc/run.py --dry-run           # request estimate, no API
  python CDC/kgc/run.py --limit-docs 2      # quick check
  python CDC/kgc/run.py                     # all 65 articles, v1 v2 v3 (one label per section)
  python CDC/kgc/run.py --multi-label       # every label (WikiSTAR's original setting), in <run>_multi/
  python CDC/kgc/run.py --no-atomic-facts   # ablation: one call per request, passages -> facts
  python CDC/kgc/run.py --decide rules      # ablation: graph rules with yes/no questions
  python CDC/kgc/run.py --edit-scope section  # ablation: two calls per edit, whole sections (earlier design)
  python CDC/kgc/run.py --edit-scope hunks    # ablation: two calls per edit, changed sentences only
  python CDC/kgc/run.py --edit-scope section --extract records   # ablation: MiniRAG records
  python CDC/kgc/run.py --label llm         # ablation: the LLM classifies
  python CDC/kgc/run.py --config my_config.py   # hyperparameters from a copy of kgc/config.py
  python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/kg_split_atomic/metrics.json

The LLM cache is CDC/result/kgc/<model>/llm_cache.jsonl (shared by every
configuration); outputs go to CDC/result/kgc/<model>/kg[_split|_joint|_hunks][_records][_atomic]/
(--label kg) or <model>/llm_<context>/ (--label llm).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

KGC_DIR = Path(__file__).resolve().parent
CDC_DIR = KGC_DIR.parent
sys.path.insert(0, str(CDC_DIR))

from common import config as SHARED  # noqa: E402
from common.data import load_annotations  # noqa: E402
from common.llm import embedding_configured, llm_configured, load_env  # noqa: E402
from common.sections import LINKERS  # noqa: E402
from kgc.evaluate import print_report  # noqa: E402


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
    ap.add_argument("--atomic-facts", action=argparse.BooleanOptionalAction, default=cfg["ATOMIC_FACTS"],
                    help="--edit-scope split: each request in two calls (ATOM, arXiv 2510.22590): the passages -> "
                         "atomic statements -> facts; --no-atomic-facts = one call, passages -> facts (ablation)")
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
                         "(kgc/ablations/rules/paraphrase.py: share of original typed nodes still in the revised graph); only the other "
                         "sections go to the conflict rules (--no-paraphrase-gate: the rules alone)")
    ap.add_argument("--decide", choices=["facts", "rules"], default=cfg["DECIDE"],
                    help="--label kg: facts = fact pairs of the two graphs only, no sentence (kgc/decision/factdiff.py); "
                         "rules = graph rules + yes/no questions + --confirm (kgc/ablations/rules/graphdiff.py, ablation)")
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
    if args.label == "kg":
        from kgc.pipeline import run_graph
        run_graph(args, annotations, doc_keys, titles, out_dir)
    else:
        from kgc.ablations.llm_label.run import run_llm
        run_llm(args, annotations, doc_keys, titles, out_dir)


if __name__ == "__main__":
    main()
