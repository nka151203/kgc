"""
Diff + LLM baseline: the control for KGC setting A.

Same input as WikiSTAR and KGC (v0 and vk), same output (HKGC labels per
paragraph), same evaluator. Per (doc, vk) paragraph:
  1. unchanged text -> NONE (no LLM; the criterion WikiSTAR's fetch uses)
  2. sentence-level diff (common/diff.py) -> changed sentences + changed words;
     no hunk left (whitespace/punctuation only) -> PARAPHRASE (no LLM)
  3. one LLM call: the hunks + the label definitions WikiSTAR's taxonomy uses
     (common/labels.py) -> a set of labels

KGC setting A starts from exactly the same hunks, so the gap between the two
is what the knowledge graph adds.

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CDC_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(CDC_DIR))

from common.diff import hunks, render_hunks  # noqa: E402
from common.evaluate import evaluate, gold_units, print_standard_report  # noqa: E402
from common.labels import render_definitions  # noqa: E402
from common.llm import ChatLLM, llm_configured, load_env, print_llm_usage  # noqa: E402
from common.llm_json import parse_json_object  # noqa: E402
from common.paragraphs import load_annotations, paragraph_pairs  # noqa: E402

LABELS = ["TIME_CONFLICT", "PERSON_CONFLICT", "EVENT_CONFLICT", "QUANTITY_CONFLICT", "LOCATION_CONFLICT",
          "INFO_LOSS", "PARAPHRASE"]

PROMPT = """An editor revised one paragraph of the Wikipedia article "{title}" (section "{section}"). Only the sentences that differ between the previous and the current revision are shown, with the words that changed.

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


def parse_labels(text: str) -> set[str] | None:
    obj = parse_json_object(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("labels"), list):
        return None
    labs = {str(x).strip().upper() for x in obj["labels"]} & set(LABELS)
    if len(labs) > 1:
        labs.discard("PARAPHRASE")
    return labs or {"PARAPHRASE"}


def print_report(report: dict) -> None:
    run = report.get("run", {})
    print("\n=== Diff + LLM baseline (v0 vs vk, changed sentences only) ===")
    for k in ("llm_model", "versions", "docs", "paragraphs", "changed_paragraphs", "llm_paragraphs",
              "parse_failures", "request_failures"):
        if k in run:
            print(f"  {k}: {run[k]}")
    print_standard_report(report)
    print_llm_usage(report.get("llm_usage"))


def main():
    ap = argparse.ArgumentParser(description="Diff + LLM baseline (control for KGC setting A)")
    ap.add_argument("--data", type=Path, default=CDC_DIR / "dataset" / "data")
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--out", type=Path, default=CDC_DIR / "result" / "diff_llm")
    ap.add_argument("--env", type=Path, default=CDC_DIR / ".env")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", type=Path, metavar="METRICS_JSON")
    args = ap.parse_args()

    if args.eval_only:
        print_report(json.loads(args.eval_only.read_text(encoding="utf-8")))
        return
    load_env(args.env)
    if not args.dry_run and not llm_configured():
        sys.exit("LLM_URL_BASE / LLM_MODEL_NAME missing in env.")

    annotations, doc_keys, titles = load_annotations(args.data, args.versions, args.limit_docs)
    paras = paragraph_pairs(args.data, annotations, doc_keys, args.versions)
    jobs = []
    for p in paras:
        if p["changed"]:
            p["hunks"] = hunks(p["old"], p["new"])
            if p["hunks"]:
                jobs.append((p, build_prompt(titles[p["key"][0]], p["section"], p["hunks"])))
    n_changed = sum(p["changed"] for p in paras)
    print(f"[prep] {len(paras)} paragraphs, {n_changed} changed, {len(jobs)} sent to the LLM")

    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", os.environ.get("LLM_MODEL_NAME", "")) or "dry-run"
    out_dir = args.out / ("dry-run" if args.dry_run else model_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for p, prompt in jobs:
                d, v, i = p["key"]
                f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": i, "prompt": prompt},
                                   ensure_ascii=False) + "\n")
        print(f"[dry-run] {len(jobs)} requests. Prompts: {out_dir / 'prompts.jsonl'}")
        return

    llm = ChatLLM(out_dir / "llm_cache.jsonl")
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(llm.complete, prompt): p["key"] for p, prompt in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                results[futures[fut]] = fut.result()
            except Exception as e:  # counted below
                results[futures[fut]] = e
            if n % 50 == 0 or n == len(jobs):
                print(f"[llm] {n}/{len(jobs)}")

    preds, n_parse_fail, n_request_fail = {}, 0, 0
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in paras:
            raw = None
            if not p["changed"]:
                labs = {"NONE"}
            elif not p["hunks"]:
                labs = {"PARAPHRASE"}
            else:
                res = results[p["key"]]
                if isinstance(res, Exception):
                    n_request_fail += 1
                    labs = {"PARAPHRASE"}
                else:
                    raw = res[0]
                    labs = parse_labels(raw)
                    if labs is None:
                        n_parse_fail += 1
                        labs = {"PARAPHRASE"}
            preds[p["key"]] = labs
            if p["changed"]:
                d, v, i = p["key"]
                f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": i, "pred": sorted(labs),
                                    "n_hunks": len(p["hunks"]), "response": raw}, ensure_ascii=False) + "\n")

    report = evaluate(gold_units(annotations), preds)
    report["run"] = {"llm_model": os.environ.get("LLM_MODEL_NAME"), "versions": args.versions,
                     "docs": len(doc_keys), "paragraphs": len(paras), "changed_paragraphs": n_changed,
                     "llm_paragraphs": len(jobs), "parse_failures": n_parse_fail,
                     "request_failures": n_request_fail}
    report["llm_usage"] = llm.usage.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {out_dir}")


if __name__ == "__main__":
    main()
