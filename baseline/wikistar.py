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
Verbatim (loaded straight from ../../WikiStar/wiki_pipeline by file path):
  * prompt templates  : prompts/create_prompt.py
  * response parser   : inference/parsers.py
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
  * taxonomy: HKGC labels 1-6 (see wikistar_taxonomy/). Label 11 keeps the
    meaning hard-coded in the WikiSTAR template ("no meaningful change"), which
    covers HKGC NONE and PARAPHRASE. The first-time taxonomy is empty: no HKGC
    label can be judged without a previous version.
  * v0 rows: WikiSTAR would also prompt every section of the first revision as a
    "first-time" section. Those prompts are independent of the vk rows and v0 has
    no gold labels, so they are built but not sent (saves calls, same results).

Evaluation
----------
WikiSTAR labels whole sections, HKGC annotates paragraphs. Gold paragraph labels
are therefore aggregated to (doc, version, section): the set of conflict labels
among the section's paragraphs, or {NO_CHANGE} if there is none. A section that
WikiSTAR never sends to the LLM (unchanged) is predicted {NO_CHANGE}.

Usage
-----
  python CDC/baseline/wikistar.py                 # full run on CDC/dataset/test
  python CDC/baseline/wikistar.py --dry-run       # stop after building prompts
  python CDC/baseline/wikistar.py --limit-docs 2  # quick check
  python CDC/baseline/wikistar.py --eval-only CDC/result/wikistar/<model>/metrics.json
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# --------------------------------------------------------------------------- #
# Paths and verbatim WikiSTAR modules
# --------------------------------------------------------------------------- #
CDC_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CDC_DIR.parent
WIKISTAR_PIPELINE = REPO_DIR / "WikiStar" / "wiki_pipeline"
TAXONOMY_DIR = Path(__file__).resolve().parent / "wikistar_taxonomy"


def _load_module(name: str, path: Path):
    """Load a single .py file without running its package __init__ (which pulls pandas)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ws_prompts = _load_module("wikistar_create_prompt", WIKISTAR_PIPELINE / "prompts" / "create_prompt.py")
_ws_parsers = _load_module("wikistar_parsers", WIKISTAR_PIPELINE / "inference" / "parsers.py")
create_prompt = _ws_prompts.create_prompt
create_prompt_for_first_time_section = _ws_prompts.create_prompt_for_first_time_section
_ws_parse_prompt = _ws_parsers.parse_prompt

CHANGED_CONTENT = "Changed Content"  # wiki_pipeline/constants.py
NO_CHANGE_LABEL = 11                 # hard-coded in the WikiSTAR template and parser
NO_CHANGE = "NO_CHANGE"
NON_CONFLICT_TYPES = {"NONE", "PARAPHRASE"}
TRANSITION = {  # HKGC error_type -> semantic_transition
    "TIME_CONFLICT": "CONTRADICTION", "PERSON_CONFLICT": "CONTRADICTION",
    "EVENT_CONFLICT": "CONTRADICTION", "QUANTITY_CONFLICT": "CONTRADICTION",
    "LOCATION_CONFLICT": "CONTRADICTION", "INFO_LOSS": "DELETE", NO_CHANGE: NO_CHANGE,
}


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def load_env(path: Path) -> None:
    """Minimal .env reader: KEY=VALUE lines; lines without '=' are ignored."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def _endpoint(base: str, suffix: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith(suffix) else f"{base}{suffix}"


def _post_with_retry(url: str, api_key: str, body: dict, timeout: int, retries: int = 6) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=timeout)
            if resp.status_code in (408, 409, 429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            elif not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            else:
                return resp.json()
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = e
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"request to {url} failed after {retries} attempts: {last_err}")


class Embedder:
    """OpenAI-compatible /embeddings client (EMBEDDING_URL_BASE / _MODEL_NAME / _API_KEY)."""

    def __init__(self, batch_size: int = 32):
        self.url = _endpoint(os.environ["EMBEDDING_URL_BASE"], "/embeddings")
        self.model = os.environ["EMBEDDING_MODEL_NAME"]
        self.api_key = os.environ.get("EMBEDDING_API_KEY", "")
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            data = _post_with_retry(self.url, self.api_key, {"model": self.model, "input": chunk}, timeout=120)
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            out.extend(item["embedding"] for item in items)
        return out


class ChatLLM:
    """OpenAI-compatible /chat/completions client with the WikiSTAR request body."""

    def __init__(self, cache_path: Path):
        self.url = _endpoint(os.environ["LLM_URL_BASE"], "/chat/completions")
        self.model = os.environ["LLM_MODEL_NAME"]
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        self._lock = threading.Lock()
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    self.cache[obj["key"]] = obj["response"]

    def _key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.model}\n{prompt}".encode("utf-8")).hexdigest()

    def complete(self, prompt: str) -> str:
        key = self._key(prompt)
        if key in self.cache:
            return self.cache[key]
        # Same body as WikiSTAR's batch entries: one user message, no temperature.
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        data = _post_with_retry(self.url, self.api_key, body, timeout=600)
        text = data["choices"][0]["message"].get("content") or ""
        with self._lock:
            self.cache[key] = text
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": self.model, "response": text}, ensure_ascii=False) + "\n")
        return text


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
    for name in ("test_annotations.jsonl", "all_annotations.jsonl"):
        if (data_dir / name).exists():
            return data_dir / name
    raise FileNotFoundError(f"no annotation jsonl in {data_dir}")


def read_revision(data_dir: Path, doc_key: str, rev_id: str) -> str:
    name = "v0_original.md" if rev_id == "v0" else f"{rev_id}.md"
    return (data_dir / "revisions" / doc_key / name).read_text(encoding="utf-8")


def gold_section_of(paragraph: str, v0_sections: dict, fallback: str) -> str:
    """Section (as WikiSTAR splits v0) whose content contains the paragraph."""
    needle = paragraph.strip()
    for title, info in v0_sections.items():
        if needle and needle in info["content"]:
            return title
    return fallback.split("\n")[0].split("/")[0].strip()


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def multilabel_scores(pairs: list[tuple[set, set]], labels: list[str]) -> dict:
    per = {}
    for lab in labels:
        tp = sum(1 for g, p in pairs if lab in g and lab in p)
        fp = sum(1 for g, p in pairs if lab not in g and lab in p)
        fn = sum(1 for g, p in pairs if lab in g and lab not in p)
        per[lab] = _prf(tp, fp, fn)
    conflict_labels = [l for l in labels if l != NO_CHANGE]
    micro = _prf(sum(per[l]["tp"] for l in conflict_labels),
                 sum(per[l]["fp"] for l in conflict_labels),
                 sum(per[l]["fn"] for l in conflict_labels))
    return {
        "n_units": len(pairs),
        "exact_match": round(sum(g == p for g, p in pairs) / len(pairs), 4) if pairs else 0.0,
        "macro_f1_all_labels": round(sum(per[l]["f1"] for l in labels) / len(labels), 4),
        "macro_f1_conflict_labels": round(sum(per[l]["f1"] for l in conflict_labels) / len(conflict_labels), 4),
        "micro_conflict_labels": micro,
        "per_label": per,
    }


def evaluate(units: dict, label_names: list[str]) -> dict:
    """units: {(doc, ver, section): {"gold": set, "pred": set}}"""
    pairs = [(u["gold"], u["pred"]) for u in units.values()]
    report = {"section_level": multilabel_scores(pairs, label_names)}

    binary = [({"CONFLICT"} if g != {NO_CHANGE} else set(), {"CONFLICT"} if p != {NO_CHANGE} else set()) for g, p in pairs]
    report["section_level"]["binary_any_change"] = multilabel_scores(binary, ["CONFLICT"])["per_label"]["CONFLICT"]

    trans = [({TRANSITION[x] for x in g}, {TRANSITION[x] for x in p}) for g, p in pairs]
    report["section_level_transition"] = multilabel_scores(trans, ["CONTRADICTION", "DELETE", NO_CHANGE])

    doc = defaultdict(lambda: {"gold": set(), "pred": set()})
    for (d, v, _), u in units.items():
        doc[(d, v)]["gold"] |= u["gold"] - {NO_CHANGE}
        doc[(d, v)]["pred"] |= u["pred"] - {NO_CHANGE}
    doc_pairs = [(u["gold"] or {NO_CHANGE}, u["pred"] or {NO_CHANGE}) for u in doc.values()]
    report["document_level"] = multilabel_scores(doc_pairs, label_names)

    by_version = defaultdict(list)
    for (d, v, _), u in units.items():
        by_version[v].append((u["gold"], u["pred"]))
    report["section_level_by_version"] = {
        v: {k: s[k] for k in ("n_units", "exact_match", "macro_f1_conflict_labels", "micro_conflict_labels")}
        for v, s in ((v, multilabel_scores(p, label_names)) for v, p in sorted(by_version.items()))
    }
    return report


def print_report(report: dict) -> None:
    """Pretty-print a metrics.json report."""
    run = report.get("run", {})
    print("\n=== WikiSTAR baseline ===")
    print(f"llm={run.get('llm_model')}  embedding={run.get('embedding_model')}  versions={run.get('versions')}  "
          f"docs={run.get('docs')}  sections_sent={run.get('sections_sent')}")
    print(f"match_types={run.get('match_types')}  parse_failures={run.get('parse_failures')}  "
          f"request_failures={run.get('request_failures')}  lenient_parse={run.get('lenient_parse')}")

    def block(title: str, s: dict) -> None:
        print(f"\n--- {title} ---")
        print(f"units={s['n_units']}  exact_match={s['exact_match']:.4f}  "
              f"macro_f1(all)={s['macro_f1_all_labels']:.4f}  macro_f1(conflict)={s['macro_f1_conflict_labels']:.4f}  "
              f"micro_f1(conflict)={s['micro_conflict_labels']['f1']:.4f}")
        print(f"  {'label':18s} {'P':>6s} {'R':>6s} {'F1':>6s}   tp   fp   fn")
        for lab, m in s["per_label"].items():
            print(f"  {lab:18s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} "
                  f"{m['tp']:4d} {m['fp']:4d} {m['fn']:4d}")

    sec = report["section_level"]
    block("Section level (error_type)", sec)
    b = sec["binary_any_change"]
    print(f"  binary any-conflict: P={b['precision']:.3f} R={b['recall']:.3f} F1={b['f1']:.3f}")
    block("Section level (semantic_transition)", report["section_level_transition"])
    block("Document level (doc, version)", report["document_level"])
    print("\n--- Section level by version ---")
    for v, s in report["section_level_by_version"].items():
        print(f"  {v}: units={s['n_units']}  exact_match={s['exact_match']:.4f}  "
              f"macro_f1(conflict)={s['macro_f1_conflict_labels']:.4f}  micro_f1(conflict)={s['micro_conflict_labels']['f1']:.4f}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=CDC_DIR / "dataset" / "test")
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
    have_embed = all(os.environ.get(k) for k in ("EMBEDDING_URL_BASE", "EMBEDDING_MODEL_NAME"))
    have_llm = all(os.environ.get(k) for k in ("LLM_URL_BASE", "LLM_MODEL_NAME"))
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
    label_names = [num_to_name[n] for n in sorted(taxonomy)] + [NO_CHANGE]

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
    v0_sections_by_doc: dict = {}
    match_stats = Counter()
    for doc_key in doc_keys:
        v0_text = read_revision(args.data, doc_key, "v0")
        v0_sections_by_doc[doc_key] = extract_sections_with_content(v0_text)
        for ver in args.versions:
            revisions = [
                {"rev_id": "v0", "timestamp": 0, "user": "original", "text": v0_text},
                {"rev_id": ver, "timestamp": 1, "user": "synthetic", "text": read_revision(args.data, doc_key, ver)},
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
        print(f"[dry-run] prompts written to {out_dir / 'prompts.jsonl'}")
    else:
        llm = ChatLLM(out_dir / "llm_cache.jsonl")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(llm.complete, r["Prompt"]): r for r in all_rows}
            for i, fut in enumerate(as_completed(futures), 1):
                row = futures[fut]
                try:
                    row["Response"] = fut.result()
                except Exception as e:  # keep going; counted as a failure
                    row["Response"], row["Error"] = "", str(e)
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
                                          "Flexible_Match_Distance", "Prompt_Type", "Response", "Error",
                                          "Labels", "Explanations")}
            keep["Pred_Names"] = sorted(pred_by_unit[(r["doc_key"], r["version"], r["Section"])])
            f.write(json.dumps(keep, ensure_ascii=False) + "\n")

    if args.dry_run:
        return

    # ---- gold per section and metrics ----
    units = defaultdict(lambda: {"gold": set(), "pred": {NO_CHANGE}})
    for a in annotations:
        sec = gold_section_of(a["text_old"], v0_sections_by_doc[a["doc_key"]], a["section"])
        unit = units[(a["doc_key"], a["rev_new_id"], sec)]
        if a["error_type"] not in NON_CONFLICT_TYPES:
            unit["gold"].add(a["error_type"])
    for key, names in pred_by_unit.items():
        units[key]["pred"] = names
    for u in units.values():
        if not u["gold"]:
            u["gold"] = {NO_CHANGE}

    report = evaluate(units, label_names)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"), "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME"),
        "versions": args.versions, "docs": len(doc_keys), "sections_sent": len(all_rows),
        "match_types": dict(match_stats), "parse_failures": n_parse_fail, "request_failures": n_request_fail,
        "lenient_parse": args.lenient_parse, "title_threshold": args.title_threshold,
        "content_threshold": args.content_threshold, "lookback": args.lookback,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print_report(report)
    print(f"\nresults: {out_dir}")


if __name__ == "__main__":
    main()
