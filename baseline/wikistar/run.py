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
  * section-change loop of fetch/revision_history.py
  * FlexibleRevisionLinker (thresholds 0.8 / 0.99, lookback 1000, (Top) rule,
    same-revision skip, first match wins)
  * generate_prompts_from_flexible_linking (first-time vs compare decision)
  * create_taxonomy (csv module instead of pandas, same dict)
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
import math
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
from common.evaluate import evaluate, gold_units, print_standard_report  # noqa: E402
from common.llm import (ChatLLM, Embedder, embedding_configured, llm_configured,  # noqa: E402
                        load_env, print_llm_usage)
from wikistar_src.create_prompt import create_prompt, create_prompt_for_first_time_section  # noqa: E402
from wikistar_src.parsers import parse_prompt as _ws_parse_prompt  # noqa: E402

CHANGED_CONTENT = "Changed Content"  # wiki_pipeline/constants.py
NO_CHANGE_LABEL = 11                 # hard-coded in the WikiSTAR template and parser
NO_CHANGE = "NO_CHANGE"


# --------------------------------------------------------------------------- #
# Stage 1 - fetch (port of wiki_pipeline/fetch/revision_history.py)
# --------------------------------------------------------------------------- #
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def extract_sections_with_content(text: str) -> dict:
    """WikiSTAR ``extract_sections_with_content`` with Markdown headings.

    Kept quirks: lead text before the first heading is "(Top)"; the title is cut
    at "/"; a repeated title overwrites the earlier section; level = markers - 1.
    """
    sections = {}
    current_section = "(Top)"
    current_level = 0
    content = []
    for line in text.split("\n"):
        section_match = MD_HEADING_RE.match(line)
        if section_match:
            if current_section is not None:
                sections[current_section] = {"content": "\n".join(content).strip(), "level": current_level}
            current_section = section_match.group(2).split("/")[0].strip()
            current_level = len(section_match.group(1)) - 1
            content = []
        elif current_section is not None:
            content.append(line)
    if current_section is not None:
        sections[current_section] = {"content": "\n".join(content).strip(), "level": current_level}
    return sections


def build_section_history(revisions: list[dict]) -> list[dict]:
    """The per-revision loop of ``fetch_revision_history`` over local revisions."""
    section_history = []
    previous_sections: dict = {}
    for rev in revisions:
        content = rev["text"]
        if content:
            current_sections = extract_sections_with_content(content)
            for section_title, section_info in current_sections.items():
                section_content = section_info["content"]
                if (section_title not in previous_sections
                        or previous_sections[section_title]["content"] != section_content):
                    section_history.append({
                        "Section": section_title,
                        "Level": "*" * section_info["level"],
                        "Revision ID": rev["rev_id"],
                        "Timestamp": rev["timestamp"],
                        "User": rev["user"],
                        CHANGED_CONTENT: section_content,
                    })
            previous_sections = current_sections
    return section_history


# --------------------------------------------------------------------------- #
# Stage 2 - linking (port of wiki_pipeline/linking/flexible_revision_linker.py)
# --------------------------------------------------------------------------- #
def edit_distance(s1: str, s2: str) -> int:
    """Same result as ``nltk.metrics.distance.edit_distance`` with its defaults
    (substitution cost 1, no transpositions)."""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    previous = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        current = [i]
        for j, c2 in enumerate(s2, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (c1 != c2)))
        previous = current
    return previous[-1]


class _Vec:
    """Stands in for a spaCy Doc: only ``.similarity`` is used by the linker."""

    __slots__ = ("v", "norm")

    def __init__(self, v):
        self.v = v
        self.norm = math.sqrt(sum(x * x for x in v)) if v else 0.0

    def similarity(self, other: "_Vec") -> float:
        # spaCy returns 0.0 when either vector is empty / zero.
        if not self.norm or not other.norm:
            return 0.0
        return sum(a * b for a, b in zip(self.v, other.v)) / (self.norm * other.norm)


class FlexibleRevisionLinker:
    """WikiSTAR linker; only the content-embedding source differs (see module doc)."""

    MAX_CHARS = 10000  # self.nlp.max_length in WikiSTAR

    def __init__(self, embed_fn, title_threshold=0.8, content_threshold=0.99, lookback_window=1000):
        self.title_threshold = title_threshold
        self.content_threshold = content_threshold
        self.lookback_window = lookback_window
        self.embed_fn = embed_fn  # list[str] -> list[vector]; None disables content similarity
        self.embedding_cache: dict[str, _Vec] = {}
        self.processed_items: list[dict] = []

    @staticmethod
    def _clean(content) -> str:
        content = "" if content is None else str(content)
        return content[:FlexibleRevisionLinker.MAX_CHARS]

    def levenshtein_similarity(self, title_a, title_b) -> float:
        title_a, title_b = str(title_a), str(title_b)
        distance = edit_distance(title_a, title_b)
        max_length = max(len(title_a), len(title_b))
        return 1 - (distance / max_length) if max_length > 0 else 0

    def precompute(self, rows: list[dict]) -> None:
        """Embed every row once up front (WikiSTAR embeds lazily; values are identical)."""
        todo, keys = [], []
        for r in rows:
            key = f"{r['Revision ID']}_{r['Section']}"
            if key in self.embedding_cache or key in keys:
                continue
            text = self._clean(r[CHANGED_CONTENT])
            if self.embed_fn is None or not text.strip():
                self.embedding_cache[key] = _Vec([])
                continue
            keys.append(key)
            todo.append(text)
        if todo:
            for key, vec in zip(keys, self.embed_fn(todo)):
                self.embedding_cache[key] = _Vec(vec)

    def get_content_embedding(self, revision_id, content, section_name="") -> _Vec:
        cache_key = f"{revision_id}_{section_name}"
        if cache_key not in self.embedding_cache:
            self.precompute([{"Revision ID": revision_id, "Section": section_name, CHANGED_CONTENT: content}])
        return self.embedding_cache[cache_key]

    def find_previous_revision(self, current_item):
        current_section = current_item["Section"]
        current_content = current_item[CHANGED_CONTENT]
        current_rev_id = current_item["Revision ID"]

        if len(self.processed_items) == 0:
            return None, "first-time"

        if current_section == "(Top)":
            return self._find_top_section_match(current_item)

        current_doc = self.get_content_embedding(current_rev_id, current_content, current_section)

        lookback_start = max(0, len(self.processed_items) - self.lookback_window)
        search_items = self.processed_items[lookback_start:]

        for prev_item in reversed(search_items):
            if prev_item["Revision ID"] == current_rev_id:
                continue
            title_match = False
            content_match = False

            title_sim = self.levenshtein_similarity(current_section, prev_item["Section"])
            if title_sim >= self.title_threshold:
                title_match = True

            prev_doc = self.get_content_embedding(prev_item["Revision ID"], prev_item[CHANGED_CONTENT], prev_item["Section"])
            content_sim = current_doc.similarity(prev_doc)
            if content_sim >= self.content_threshold:
                content_match = True

            if title_match and content_match:
                return prev_item, "both"
            elif content_match:
                return prev_item, "content"
            elif title_match:
                return prev_item, "title"

        return None, "none"

    def _find_top_section_match(self, current_item):
        current_content = current_item[CHANGED_CONTENT]
        current_rev_id = current_item["Revision ID"]
        current_doc = self.get_content_embedding(current_rev_id, current_content, "(Top)")

        lookback_start = max(0, len(self.processed_items) - self.lookback_window)
        search_items = self.processed_items[lookback_start:]

        for prev_item in reversed(search_items):
            if prev_item["Revision ID"] == current_rev_id:
                continue
            if prev_item["Section"] != "(Top)":
                continue
            prev_doc = self.get_content_embedding(prev_item["Revision ID"], prev_item[CHANGED_CONTENT], prev_item["Section"])
            if current_doc.similarity(prev_doc) >= self.content_threshold:
                return prev_item, "both"

        for prev_item in reversed(search_items):
            if prev_item["Revision ID"] == current_rev_id:
                continue
            if prev_item["Section"] == "(Top)":
                return prev_item, "title"

        return None, "none"

    def process_rows(self, rows: list[dict]) -> list[dict]:
        """``process_dataframe`` on a list of row dicts (chronological order)."""
        self.processed_items = []
        self.precompute(rows)
        out = []
        for idx, row in enumerate(rows):
            current_item = {
                "Section": row["Section"],
                "Revision ID": row["Revision ID"],
                CHANGED_CONTENT: row[CHANGED_CONTENT],
                "Timestamp": row["Timestamp"],
                "index": idx,
            }
            prev_item, match_type = self.find_previous_revision(current_item)
            new = dict(row)
            if prev_item is not None:
                new["Flexible_Previous_Content"] = prev_item[CHANGED_CONTENT]
                new["Flexible_Previous_Revision_ID"] = prev_item["Revision ID"]
                new["Flexible_Previous_Section"] = prev_item["Section"]
                new["Flexible_Match_Type"] = match_type
                new["Flexible_Match_Distance"] = idx - prev_item["index"]
            else:
                new["Flexible_Previous_Content"] = ""
                new["Flexible_Previous_Revision_ID"] = ""
                new["Flexible_Previous_Section"] = ""
                new["Flexible_Match_Type"] = match_type
                new["Flexible_Match_Distance"] = 0
            self.processed_items.append(current_item)
            out.append(new)
        return out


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


def read_revision(data_dir: Path, doc_key: str, rev_id: str) -> str:
    name = "v0_original.md" if rev_id == "v0" else f"{rev_id}.md"
    return (data_dir / "revisions" / doc_key / name).read_text(encoding="utf-8")


def section_of(paragraph: str, sections: dict) -> str | None:
    """Title of the WikiSTAR section (as split by ``extract_sections_with_content``)
    whose content contains the paragraph, or None."""
    needle = paragraph.strip()
    if not needle:
        return None
    for title, info in sections.items():
        if needle in info["content"]:
            return title
    return None


# --------------------------------------------------------------------------- #
# Evaluation: project section predictions onto the HKGC paragraph units
# --------------------------------------------------------------------------- #
def project_to_paragraphs(annotations: list[dict], pred_by_section: dict, sections: dict) -> dict:
    """WikiSTAR labels sections; HKGC annotates paragraphs. For each annotated
    paragraph (doc, vk, paragraph_idx):
      * paragraph text identical in v0 and vk         -> {NONE}
      * changed, its section labelled with conflicts  -> that label set
      * changed, its section labelled 11 (no
        meaningful change, i.e. an edit without
        factual change)                               -> {PARAPHRASE}
      * changed, but its section was never sent
        (e.g. lost to a duplicate section title)      -> {NONE}
    All changed paragraphs of a section receive the section's labels: that is
    WikiSTAR's granularity, and the scorer charges a false positive for every
    wrong label."""
    preds = {}
    for a in annotations:
        key = (a["doc_key"], a["rev_new_id"], int(a["paragraph_idx"]))
        if a["text_old"] == a["text_new"]:
            preds[key] = {"NONE"}
            continue
        sec = (section_of(a["text_new"], sections[(a["doc_key"], a["rev_new_id"])])
               or section_of(a["text_old"], sections[(a["doc_key"], "v0")]))
        names = pred_by_section.get((a["doc_key"], a["rev_new_id"], sec))
        if names is None:
            preds[key] = {"NONE"}
        elif names == {NO_CHANGE}:
            preds[key] = {"PARAPHRASE"}
        else:
            preds[key] = set(names)
    return preds


def print_report(report: dict) -> None:
    """Pretty-print a metrics.json report."""
    run = report.get("run", {})
    print("\n=== WikiSTAR baseline ===")
    print(f"llm={run.get('llm_model')}  embedding={run.get('embedding_model')}  versions={run.get('versions')}  "
          f"docs={run.get('docs')}  sections_sent={run.get('sections_sent')}")
    print(f"match_types={run.get('match_types')}  parse_failures={run.get('parse_failures')}  "
          f"request_failures={run.get('request_failures')}  lenient_parse={run.get('lenient_parse')}")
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
    ap.add_argument("--env", type=Path, default=CDC_DIR / ".env")
    ap.add_argument("--workers", type=int, default=4, help="parallel LLM requests")
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--title-threshold", type=float, default=0.8)
    ap.add_argument("--content-threshold", type=float, default=0.99)
    ap.add_argument("--lookback", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true", help="build prompts only, no LLM calls")
    ap.add_argument("--lenient-parse", action="store_true",
                    help="deviation from WikiSTAR: retry parsing on the last {...} block")
    ap.add_argument("--eval-only", type=Path, metavar="METRICS_JSON",
                    help="print the report of a finished run (its metrics.json) and exit")
    args = ap.parse_args()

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
        v0_text = read_revision(args.data, doc_key, "v0")
        sections[(doc_key, "v0")] = extract_sections_with_content(v0_text)
        for ver in args.versions:
            vk_text = read_revision(args.data, doc_key, ver)
            sections[(doc_key, ver)] = extract_sections_with_content(vk_text)
            revisions = [
                {"rev_id": "v0", "timestamp": 0, "user": "original", "text": v0_text},
                {"rev_id": ver, "timestamp": 1, "user": "synthetic", "text": vk_text},
            ]
            history = build_section_history(revisions)  # already chronological
            linker = FlexibleRevisionLinker(embed_fn, args.title_threshold, args.content_threshold, args.lookback)
            linked = linker.process_rows(history)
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
        names = {num_to_name[n] for n in parsed["Labels"]} if parsed else {NO_CHANGE}
        # Label 11 must be used alone per the template; if mixed, the other labels win.
        if len(names) > 1:
            names.discard(NO_CHANGE)
        pred_by_unit[(r["doc_key"], r["version"], r["Section"])] = names

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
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
    with (out_dir / "paragraph_predictions.jsonl").open("w", encoding="utf-8") as f:
        for (d, v, p), labs in sorted(para_preds.items()):
            f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": p, "pred": sorted(labs)},
                               ensure_ascii=False) + "\n")
    report = evaluate(gold_units(annotations), para_preds)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"), "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME"),
        "versions": args.versions, "docs": len(doc_keys), "sections_sent": len(all_rows),
        "match_types": dict(match_stats), "parse_failures": n_parse_fail, "request_failures": n_request_fail,
        "lenient_parse": args.lenient_parse, "title_threshold": args.title_threshold,
        "content_threshold": args.content_threshold, "lookback": args.lookback,
    }
    report["llm_usage"] = llm.usage.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print_report(report)
    print(f"\nresults: {out_dir}")


if __name__ == "__main__":
    main()
