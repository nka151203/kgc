"""
Diff + LLM baseline: the control for KGC.

Same input as WikiSTAR and KGC (v0 and vk), same section mapping, same output
(HKGC labels projected onto the paragraphs), same evaluator. Per (doc, vk):
  1. fetch + linking (common/sections.py, WikiSTAR's): the changed sections of
     vk, each with its previous section; a section without a previous one gets
     NO_CHANGE (as in WikiSTAR, whose first-time taxonomy is empty)
  2. sentence-level diff of the two sections (common/diff.py) -> changed
     sentences + changed words; no hunk left -> NO_CHANGE (no LLM)
  3. one LLM call: the hunks + the label definitions WikiSTAR's taxonomy uses
     (common/labels.py) -> a set of labels for the section
  4. section labels -> paragraphs with WikiSTAR's projection
     (project_to_paragraphs: unchanged paragraph -> NONE, NO_CHANGE -> PARAPHRASE)

KGC starts from exactly the same section pairs and hunks, so the gap between
the two is what the fact pairs and the knowledge graph add.

Usage
  python CDC/baseline/diff_llm/run.py --dry-run
  python CDC/baseline/diff_llm/run.py --limit-docs 2
  python CDC/baseline/diff_llm/run.py
  python CDC/baseline/diff_llm/run.py --eval-only CDC/result/diff_llm/<model>/metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CDC_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(CDC_DIR))

from common.data import load_annotations  # noqa: E402
from common.diff import hunks, render_hunks  # noqa: E402
from common import config as SHARED  # noqa: E402
from common.evaluate import evaluate, gold_units, print_standard_report  # noqa: E402
from common.labels import render_definitions  # noqa: E402
from common.llm import (ChatLLM, Embedder, embedding_configured, llm_configured, load_env,  # noqa: E402
                        print_llm_usage)
from common.llm_json import parse_json_object  # noqa: E402
from common.sections import LINKERS, NO_CHANGE, project_to_paragraphs, section_pairs  # noqa: E402

LABELS = ["TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT", "QUANTITY_CONFLICT", "LOCATION_CONFLICT",
          "INFO_LOSS", "PARAPHRASE"]

PROMPT = """An editor revised one section of the Wikipedia article "{title}" (section "{section}"). Only the sentences that differ between the previous and the current revision are shown, with the words that changed.

Classify the revision with the labels below. Give every label that applies; give PARAPHRASE only if no other label applies.

Labels:
{definitions}

Changes:
{hunks}

Return only JSON of the form:
{{"labels": ["..."], "reason": "..."}}
"""


def build_prompt(title: str, section: str, hs: list[dict]) -> str:
    return PROMPT.format(title=title, section=section, definitions=render_definitions(LABELS),
                         hunks=render_hunks(hs))


def parse_labels(text: str) -> list[str] | None:
    """Section labels in the model's order; PARAPHRASE is reported as NO_CHANGE
    (WikiSTAR's label 11)."""
    obj = parse_json_object(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("labels"), list):
        return None
    labs = [x for x in dict.fromkeys(str(x).strip().upper() for x in obj["labels"])
            if x in LABELS and x != "PARAPHRASE"]
    return labs or [NO_CHANGE]


def print_report(report: dict) -> None:
    run = report.get("run", {})
    print("\n=== Diff + LLM baseline (v0 vs vk, WikiSTAR section mapping, changed sentences only) ===")
    for k in ("llm_model", "embedding_model", "versions", "docs", "changed_sections", "match_types",
              "llm_sections", "single_label", "parse_failures", "request_failures"):
        if k in run:
            print(f"  {k}: {run[k]}")
    print_standard_report(report)
    print_llm_usage(report.get("llm_usage"))


def main():
    ap = argparse.ArgumentParser(description="Diff + LLM baseline (control for KGC)")
    ap.add_argument("--data", type=Path, default=CDC_DIR / "dataset" / "data")
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--out", type=Path, default=CDC_DIR / "result" / "diff_llm")
    ap.add_argument("--env", type=Path, default=CDC_DIR / ".env")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--multi-label", action="store_true", default=SHARED.MULTI_LABEL,
                    help="every label per section (WikiSTAR's original setting); default (common/config.py MULTI_LABEL=False): one label per section, as the HKGC gold has: the first in the model's answer; --multi-label outputs go to "
                         "<model>/multi_label/")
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
    embed_fn = Embedder().embed if embedding_configured() else None
    units, sections = section_pairs(args.data, doc_keys, args.versions, embed_fn, args.title_threshold,
                                    args.content_threshold, args.lookback, args.linker)
    jobs = []
    for u in units:
        u["hunks"] = hunks(u["old"], u["new"]) if u["old"] is not None else []
        if u["hunks"]:
            jobs.append((u, build_prompt(titles[u["key"][0]], u["section"], u["hunks"])))
    match_types = dict(Counter(u["match_type"] for u in units))
    print(f"[prep] {len(units)} changed sections (match types {match_types}), {len(jobs)} sent to the LLM")

    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", os.environ.get("LLM_MODEL_NAME", "")) or "dry-run"
    out_dir = args.out / ("dry-run" if args.dry_run else model_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for u, prompt in jobs:
                d, v, sec = u["key"]
                f.write(json.dumps({"doc_key": d, "version": v, "section": sec, "prompt": prompt},
                                   ensure_ascii=False) + "\n")
        print(f"[dry-run] {len(jobs)} requests. Prompts: {out_dir / 'prompts.jsonl'}")
        return

    llm = ChatLLM(out_dir / "llm_cache.jsonl")
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(llm.complete, prompt): u["key"] for u, prompt in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                results[futures[fut]] = fut.result()
            except Exception as e:  # counted below
                results[futures[fut]] = e
            if n % 50 == 0 or n == len(jobs):
                print(f"[llm] {n}/{len(jobs)}")

    pred_by_section, n_parse_fail, n_request_fail = {}, 0, 0
    run_dir = out_dir if args.single_label else out_dir / "multi_label"   # the LLM cache stays in out_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            raw = None
            if not u["hunks"]:
                labs = {NO_CHANGE}
            else:
                res = results[u["key"]]
                if isinstance(res, Exception):
                    n_request_fail += 1
                    labs = {NO_CHANGE}
                else:
                    raw = res[0]
                    ordered = parse_labels(raw)
                    if ordered is None:
                        n_parse_fail += 1
                        ordered = [NO_CHANGE]
                    labs = set(ordered[:1] if args.single_label else ordered)   # single label (default): the first
            pred_by_section[u["key"]] = labs
            d, v, sec = u["key"]
            f.write(json.dumps({"doc_key": d, "version": v, "section": sec, "match_type": u["match_type"],
                                "pred": sorted(labs), "n_hunks": len(u["hunks"]), "response": raw},
                               ensure_ascii=False) + "\n")

    para_preds = project_to_paragraphs(annotations, pred_by_section, sections)
    with (run_dir / "paragraph_predictions.jsonl").open("w", encoding="utf-8") as f:
        for (d, v, p), labs in sorted(para_preds.items()):
            f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": p, "pred": sorted(labs)},
                               ensure_ascii=False) + "\n")
    report = evaluate(gold_units(annotations), para_preds)
    report["run"] = {"llm_model": os.environ.get("LLM_MODEL_NAME"),
                     "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME"), "versions": args.versions,
                     "docs": len(doc_keys), "changed_sections": len(units), "match_types": match_types,
                     "llm_sections": len(jobs), "single_label": args.single_label, "parse_failures": n_parse_fail,
                     "request_failures": n_request_fail, "linker": args.linker}
    report["llm_usage"] = llm.usage.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {run_dir}")


if __name__ == "__main__":
    main()
