"""
WikiSTAR baseline on the HKGC synthetic revision dataset (CDC project).

Each test article has an original revision v0 and synthetic revisions v1..v4.
For every pair (v0, vk) with vk in --versions (default v1 v2 v3) this script runs
the WikiSTAR pipeline as if the article's history were just [v0, vk]:

  1. fetch    : split each revision into sections, keep a row for every section
                whose content differs from the previous revision (WikiSTAR
                ``fetch_revision_history`` loop).
  2. linking  : find each row's previous section version by title Levenshtein
                similarity OR content cosine similarity (WikiSTAR
                ``FlexibleRevisionLinker``).
  3. prompts  : WikiSTAR ``create_prompt`` / ``create_prompt_for_first_time_section``
                with the taxonomy replaced by the HKGC labels.
  4. inference: one chat-completions request per prompt, same request body as
                WikiSTAR (single user message, no temperature), parsed with
                WikiSTAR ``parse_prompt``.

What is reused verbatim and what had to change
----------------------------------------------
Verbatim (copied unmodified into wikistar_src/, see wikistar_src/README.md):
  * prompt templates  : wikistar_src/create_prompt.py
  * response parser   : wikistar_src/parsers.py
Ported line-for-line (the originals import pandas/spaCy, which this env lacks):
  * section-change loop of fetch/revision_history.py      } in common/sections.py,
  * FlexibleRevisionLinker (thresholds 0.8 / 0.99,        } shared with diff_llm
    lookback 1000, (Top) rule, same-revision skip,        } and KGC so that every
    first match wins): --linker wikistar                  } method gets the same pairs
  * generate_prompts_from_flexible_linking (first-time vs compare decision)
  * create_taxonomy (csv module instead of pandas, same dict)
Changed by default (--linker strict, every method; --linker wikistar restores it):
  * the linker takes the same title first, keeps titles that still exist in vk
    for their own section, does not match titles whose numbers differ, and takes
    the best candidate instead of the first. With the history [v0, vk] all v0
    sections have the same time, so WikiSTAR's "first match walking back" picks
    the section nearest the end of the article: 29 / 538 changed sections of the
    HKGC data got a wrong previous section ("Đợt 3" -> "Đợt 4"). Prompts, parser
    and taxonomy are unchanged.
Adapted, because the data/infra differ:
  * headings: Markdown ``#`` lines instead of wikitext ``== ==`` lines
    (level = number of ``#`` - 1, same ``split("/")[0]`` title rule).
  * content similarity: cosine of embeddings from EMBEDDING_* env instead of
    scispaCy ``en_core_sci_md`` vectors (that model is English-only; the data is
    Vietnamese). Same 10,000-character truncation, same cache key.
  * LLM: synchronous OpenAI-compatible /chat/completions calls (LLM_* env)
    instead of the OpenAI Batch API. Request body is identical.
  * taxonomy: HKGC labels 1-6 (see taxonomy/). Label 11 keeps the
    meaning hard-coded in the WikiSTAR template ("no meaningful change"), which
    covers HKGC NONE and PARAPHRASE. The first-time taxonomy is empty: no HKGC
    label can be judged without a previous version.
  * v0 rows: WikiSTAR would also prompt every section of the first revision as a
    "first-time" section. Those prompts are independent of the vk rows and v0 has
    no gold labels, so they are built but not sent (saves calls, same results).

Evaluation
----------
The HKGC annotation is used as is (common/evaluate.py): one unit per annotated
paragraph, its error_type and semantic_transition as gold. WikiSTAR labels
whole sections, so its section labels are projected onto the paragraphs (see
``project_to_paragraphs``): unchanged paragraph -> NONE, changed paragraph ->
its section's conflict labels, or PARAPHRASE if the section got label 11.

Usage
-----
  python CDC/baseline/wikistar/run.py                 # full run on all 65 articles (CDC/dataset/data)
  python CDC/baseline/wikistar/run.py --dry-run       # stop after building prompts
  python CDC/baseline/wikistar/run.py --limit-docs 2  # quick check
  python CDC/baseline/wikistar/run.py --eval-only CDC/result/wikistar/<model>/metrics.json
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths and verbatim WikiSTAR modules (vendored, unmodified, in wikistar_src/)
# --------------------------------------------------------------------------- #
BASELINE_DIR = Path(__file__).resolve().parent
CDC_DIR = BASELINE_DIR.parents[1]
TAXONOMY_DIR = BASELINE_DIR / "taxonomy"

sys.path.insert(0, str(BASELINE_DIR))
sys.path.insert(0, str(CDC_DIR))
from common import config as SHARED  # noqa: E402
from common.evaluate import evaluate, gold_units, print_standard_report  # noqa: E402
from common.llm import (ChatLLM, Embedder, embedding_configured, llm_configured,  # noqa: E402
                        load_env, print_llm_usage)
from common.sections import (CHANGED_CONTENT, LINKERS, NO_CHANGE, link_sections,  # noqa: E402
                             project_to_paragraphs)
from wikistar_src.create_prompt import create_prompt, create_prompt_for_first_time_section  # noqa: E402
from wikistar_src.parsers import parse_prompt as _ws_parse_prompt  # noqa: E402

NO_CHANGE_LABEL = 11                 # hard-coded in the WikiSTAR template and parser


# --------------------------------------------------------------------------- #
# Stage 3 - prompts (port of wiki_pipeline/prompts/generate_prompts.py)
# --------------------------------------------------------------------------- #
def create_taxonomy(csv_path: Path) -> dict:
    taxonomy = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            taxonomy[int(row["#"])] = {
                "category": row["Category Name"],
                "definition": row["Definition"],
                "example": row["Example"],
            }
    return taxonomy


def add_prompt(row: dict, article_name: str, taxonomy: dict, taxonomy_first_time: dict) -> dict:
    prev_content = row.get("Flexible_Previous_Content", "") or ""
    prev_rev_id = row.get("Flexible_Previous_Revision_ID", "") or ""
    match_type = row.get("Flexible_Match_Type", "")
    is_first_time = match_type in ("first-time", "none") or (prev_content == "" and prev_rev_id == "")
    if is_first_time:
        prompt = create_prompt_for_first_time_section(row["Section"], article_name, row[CHANGED_CONTENT], taxonomy_first_time)
    else:
        prompt = create_prompt(row["Section"], article_name, prev_content, row[CHANGED_CONTENT], taxonomy)
    row["Prompt_Type"] = "first-time" if is_first_time else "compare"
    row["Prompt"] = prompt
    return row


# --------------------------------------------------------------------------- #
# Stage 4 - parsing
# --------------------------------------------------------------------------- #
def parse_response(response: str, taxonomy: dict, lenient: bool):
    """WikiSTAR ``parse_prompt`` (its debug print silenced). With --lenient-parse,
    a failed parse is retried on the last {...} block of the response."""
    with contextlib.redirect_stdout(io.StringIO()):
        parsed = _ws_parse_prompt(response, taxonomy)
        if parsed is None and lenient:
            blocks = re.findall(r"\{[^{}]*\}", response, flags=re.DOTALL)
            if blocks:
                parsed = _ws_parse_prompt(blocks[-1], taxonomy)
    return parsed


def answer_order(response: str, labels: list[int], taxonomy: dict) -> list[int]:
    """WikiSTAR's parser returns the labels sorted by number; this restores the
    order in which the model wrote them (first mention of the label number as a
    JSON key, or of its category name), for the single-label default. Labels not found keep
    their parser order at the end."""
    def pos(n):
        hits = [m.start() for m in re.finditer(rf'"\s*{n}\s*"\s*:', response)]
        name = taxonomy.get(n, {}).get("category")
        if name:
            k = response.lower().find(name.strip().lower())
            if k >= 0:
                hits.append(k)
        return min(hits) if hits else len(response) + labels.index(n)
    return sorted(labels, key=pos)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_annotations(data_dir: Path) -> Path:
    for name in ("all_annotations.jsonl", "test_annotations.jsonl"):
        if (data_dir / name).exists():
            return data_dir / name
    raise FileNotFoundError(f"no annotation jsonl in {data_dir}")


def print_report(report: dict) -> None:
    """Pretty-print a metrics.json report."""
    run = report.get("run", {})
    print("\n=== WikiSTAR baseline ===")
    print(f"llm={run.get('llm_model')}  embedding={run.get('embedding_model')}  versions={run.get('versions')}  "
          f"docs={run.get('docs')}  sections_sent={run.get('sections_sent')}")
    print(f"match_types={run.get('match_types')}  parse_failures={run.get('parse_failures')}  "
          f"request_failures={run.get('request_failures')}  lenient_parse={run.get('lenient_parse')}  "
          f"single_label={run.get('single_label', False)}")   # older runs without the field: multi-label
    print_standard_report(report)
    print_llm_usage(report.get("llm_usage"))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=CDC_DIR / "dataset" / "data")
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--out", type=Path, default=CDC_DIR / "result" / "wikistar")
    ap.add_argument("--multi-label", action="store_true", default=SHARED.MULTI_LABEL,
                    help="every label per section (WikiSTAR's original setting); default (common/config.py MULTI_LABEL=False): one label per section, as the HKGC gold has: the first the model wrote (WikiSTAR's parser sorts labels by number, so "
                         "the order is read back from the response). Prompts unchanged either way; --multi-label "
                         "outputs go to <model>/multi_label/")
    ap.add_argument("--env", type=Path, default=CDC_DIR / ".env")
    ap.add_argument("--workers", type=int, default=4, help="parallel LLM requests")
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--title-threshold", type=float, default=0.8)
    ap.add_argument("--content-threshold", type=float, default=0.99)
    ap.add_argument("--lookback", type=int, default=1000)
    ap.add_argument("--linker", choices=LINKERS, default="strict",
                    help="section mapping, the same for every method: strict (default; exact title first, "
                         "number guard, best candidate) or wikistar (WikiSTAR FlexibleRevisionLinker as is)")
    ap.add_argument("--dry-run", action="store_true", help="build prompts only, no LLM calls")
    ap.add_argument("--lenient-parse", action="store_true",
                    help="deviation from WikiSTAR: retry parsing on the last {...} block")
    ap.add_argument("--eval-only", type=Path, metavar="METRICS_JSON",
                    help="print the report of a finished run (its metrics.json) and exit")
    args = ap.parse_args()
    args.single_label = not args.multi_label

    if args.eval_only:
        print_report(json.loads(args.eval_only.read_text(encoding="utf-8")))
        return

    load_env(args.env)
    have_embed = embedding_configured()
    have_llm = llm_configured()
    if not have_embed:
        if not args.dry_run:
            sys.exit("EMBEDDING_URL_BASE / EMBEDDING_MODEL_NAME missing in env (needed for linking).")
        print("[warn] no embedding env: content similarity disabled (title matching only) for this dry run")
    if not have_llm and not args.dry_run:
        sys.exit("LLM_URL_BASE / LLM_MODEL_NAME missing in env.")

    taxonomy = create_taxonomy(TAXONOMY_DIR / "taxonomy.csv")
    taxonomy_first_time = create_taxonomy(TAXONOMY_DIR / "taxonomy_first_time.csv")
    num_to_name = {n: t["category"] for n, t in taxonomy.items()}
    num_to_name[NO_CHANGE_LABEL] = NO_CHANGE

    annotations = [r for r in load_jsonl(find_annotations(args.data)) if r["rev_new_id"] in args.versions]
    doc_keys = sorted({r["doc_key"] for r in annotations})
    if args.limit_docs:
        doc_keys = doc_keys[:args.limit_docs]
        annotations = [r for r in annotations if r["doc_key"] in doc_keys]
    titles = {r["doc_key"]: r["title"] for r in annotations}

    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", os.environ.get("LLM_MODEL_NAME", "dry-run")) if have_llm else "dry-run"
    out_dir = args.out / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = Embedder() if have_embed else None
    embed_fn = embedder.embed if embedder else None

    # ---- stages 1-3 per (doc, version) ----
    all_rows: list[dict] = []
    sections: dict = {}  # (doc, rev) -> WikiSTAR sections, used to place paragraphs
    match_stats = Counter()
    for doc_key in doc_keys:
        for ver in args.versions:
            # fetch + linking (common/sections.py, shared with the other methods)
            linked, sections[(doc_key, "v0")], sections[(doc_key, ver)] = link_sections(
                args.data, doc_key, ver, embed_fn, args.title_threshold, args.content_threshold, args.lookback,
                args.linker)
            for row in linked:
                add_prompt(row, titles[doc_key], taxonomy, taxonomy_first_time)
                row["doc_key"], row["version"] = doc_key, ver
                if row["Revision ID"] == ver:  # v0 rows are not sent (see module doc)
                    match_stats[row["Flexible_Match_Type"]] += 1
                    all_rows.append(row)
        print(f"[prep] {doc_key}: done")

    print(f"[prep] {len(all_rows)} changed sections to classify; match types: {dict(match_stats)}")

    # ---- stage 4 ----
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps({k: r[k] for k in ("doc_key", "version", "Section", "Flexible_Match_Type",
                                                     "Flexible_Previous_Section", "Prompt_Type", "Prompt")},
                                   ensure_ascii=False) + "\n")
        print(f"[dry-run] prompts written to {out_dir / 'prompts.jsonl'} "
              f"(a real run would make {len(all_rows)} LLM requests)")
    else:
        llm = ChatLLM(out_dir / "llm_cache.jsonl")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            # llm.complete sends WikiSTAR's body: one user message, no temperature.
            futures = {pool.submit(llm.complete, r["Prompt"]): r for r in all_rows}
            for i, fut in enumerate(as_completed(futures), 1):
                row = futures[fut]
                try:
                    row["Response"], row["Usage"] = fut.result()
                except Exception as e:  # keep going; counted as a failure
                    row["Response"], row["Usage"], row["Error"] = "", None, str(e)
                if i % 20 == 0 or i == len(futures):
                    print(f"[llm] {i}/{len(futures)}")

    # ---- predictions per section ----
    pred_by_unit: dict = {}
    n_parse_fail = n_request_fail = 0
    for r in all_rows:
        parsed = None
        if "Response" in r:
            # First-time rows are validated against the first-time taxonomy, as in WikiSTAR.
            tax = taxonomy if r["Prompt_Type"] == "compare" else taxonomy_first_time
            parsed = parse_response(r["Response"], tax, args.lenient_parse) if r["Response"] else None
            if r.get("Error"):
                n_request_fail += 1
            elif parsed is None:
                n_parse_fail += 1
        r["Labels"] = parsed["Labels"] if parsed else None
        r["Explanations"] = parsed["Explanation"] if parsed else None
        nums = answer_order(r["Response"], parsed["Labels"], tax) if parsed else []
        ordered = list(dict.fromkeys(num_to_name[n] for n in nums)) if parsed else [NO_CHANGE]
        # Label 11 must be used alone per the template; if mixed, the other labels win.
        if len(ordered) > 1:
            ordered = [x for x in ordered if x != NO_CHANGE]
        if args.single_label:          # one label per section (default): the first one the model gave
            ordered = ordered[:1]
        names = set(ordered)
        pred_by_unit[(r["doc_key"], r["version"], r["Section"])] = names

    run_dir = out_dir if args.single_label else out_dir / "multi_label"   # the LLM cache stays in out_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            keep = {k: r.get(k) for k in ("doc_key", "version", "Section", "Flexible_Match_Type",
                                          "Flexible_Previous_Section", "Flexible_Previous_Revision_ID",
                                          "Flexible_Match_Distance", "Prompt_Type", "Response", "Usage",
                                          "Error", "Labels", "Explanations")}
            keep["Pred_Names"] = sorted(pred_by_unit[(r["doc_key"], r["version"], r["Section"])])
            f.write(json.dumps(keep, ensure_ascii=False) + "\n")

    if args.dry_run:
        return

    # ---- paragraph-level predictions and the standard HKGC evaluation ----
    para_preds = project_to_paragraphs(annotations, pred_by_unit, sections)
    with (run_dir / "paragraph_predictions.jsonl").open("w", encoding="utf-8") as f:
        for (d, v, p), labs in sorted(para_preds.items()):
            f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": p, "pred": sorted(labs)},
                               ensure_ascii=False) + "\n")
    report = evaluate(gold_units(annotations), para_preds)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"), "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME"),
        "versions": args.versions, "docs": len(doc_keys), "sections_sent": len(all_rows),
        "match_types": dict(match_stats), "parse_failures": n_parse_fail, "request_failures": n_request_fail,
        "lenient_parse": args.lenient_parse, "single_label": args.single_label, "title_threshold": args.title_threshold,
        "content_threshold": args.content_threshold, "lookback": args.lookback, "linker": args.linker,
    }
    report["llm_usage"] = llm.usage.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print_report(report)
    print(f"\nresults: {run_dir}")


if __name__ == "__main__":
    main()
