"""
Section mapping of the WikiSTAR pipeline, shared by every method so that all
of them compare the same (previous section, current section) pairs, and the
projection of section labels onto the HKGC paragraph units used to score them.

  fetch    : split each revision into sections, keep a row for every section
             whose content differs from the previous revision
             (port of WikiSTAR wiki_pipeline/fetch/revision_history.py)
  linking  : find each row's previous section version by title Levenshtein
             similarity OR content cosine similarity
             (port of WikiSTAR wiki_pipeline/linking/flexible_revision_linker.py)
  link_sections(data, doc, vk, embed_fn) runs both on the history [v0, vk].

Two linkers (--linker, the same for every method):
  strict   (default) StrictRevisionLinker: WikiSTAR's gates (title Levenshtein
           >= 0.8 or content cosine >= 0.99), but
             1. a previous section with exactly the same title is taken first;
             2. a previous section whose title still exists in the current
                revision belongs to that section and is not offered to others;
             3. titles whose numbers differ ("Đợt 3" / "Đợt 4", "Ngày 18" /
                "Ngày 28") do not match by title;
             4. among the candidates that pass a gate the best one is taken
                (both > content > title, then the higher similarity), not the
                first one met walking back.
  wikistar FlexibleRevisionLinker exactly as WikiSTAR: walking back through the
           earlier rows, the first one that passes a gate. With the history
           [v0, vk] every v0 section has the same time, so the first met is the
           one nearest the end of the article: 29 of the 538 changed sections of
           the HKGC data get a wrong previous section (e.g. "Đợt 3" -> "Đợt 4").

See baseline/wikistar/run.py for what is ported line-for-line and what had to
be adapted (Markdown headings, embedding source).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

CHANGED_CONTENT = "Changed Content"  # wiki_pipeline/constants.py
NO_CHANGE = "NO_CHANGE"              # WikiSTAR label 11: no meaningful change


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


_NUMBER = re.compile(r"\d+")


class StrictRevisionLinker(FlexibleRevisionLinker):
    """FlexibleRevisionLinker with exact titles first, titles kept by the current
    revision reserved, a number guard on titles and the best candidate instead of
    the first (see the module doc). ``titles_by_rev`` = {revision id: every section
    title of that revision}, changed or not."""

    def __init__(self, embed_fn, title_threshold=0.8, content_threshold=0.99, lookback_window=1000,
                 titles_by_rev: dict | None = None):
        super().__init__(embed_fn, title_threshold, content_threshold, lookback_window)
        self.titles_by_rev = titles_by_rev or {}

    def title_similarity(self, a, b) -> float:
        if sorted(_NUMBER.findall(str(a))) != sorted(_NUMBER.findall(str(b))):
            return 0.0
        return self.levenshtein_similarity(a, b)

    def find_previous_revision(self, current_item):
        current_section = current_item["Section"]
        current_rev_id = current_item["Revision ID"]
        if len(self.processed_items) == 0:
            return None, "first-time"
        if current_section == "(Top)":
            return self._find_top_section_match(current_item)

        current_doc = self.get_content_embedding(current_rev_id, current_item[CHANGED_CONTENT], current_section)
        lookback_start = max(0, len(self.processed_items) - self.lookback_window)
        latest = {}                      # title -> its most recent version in an earlier revision
        for prev_item in reversed(self.processed_items[lookback_start:]):
            if prev_item["Revision ID"] != current_rev_id:
                latest.setdefault(prev_item["Section"], prev_item)

        def content_sim(item):
            prev_doc = self.get_content_embedding(item["Revision ID"], item[CHANGED_CONTENT], item["Section"])
            return current_doc.similarity(prev_doc)

        if current_section in latest:    # 1. same title
            item = latest[current_section]
            return item, ("both" if content_sim(item) >= self.content_threshold else "title")

        reserved = self.titles_by_rev.get(current_rev_id, set())
        best, best_key, best_type = None, None, "none"
        for title, item in latest.items():
            if title in reserved:        # 2. still a section of the current revision
                continue
            t_sim = self.title_similarity(current_section, title)     # 3. number guard
            c_sim = content_sim(item)
            t_ok, c_ok = t_sim >= self.title_threshold, c_sim >= self.content_threshold
            if not (t_ok or c_ok):
                continue
            key = (t_ok and c_ok, c_ok, c_sim if c_ok else t_sim, t_sim)  # 4. best, not first
            if best_key is None or key > best_key:
                best, best_key = item, key
                best_type = "both" if t_ok and c_ok else ("content" if c_ok else "title")
        return best, best_type


LINKERS = ("strict", "wikistar")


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
# Fetch + linking for one pair (v0, vk)
# --------------------------------------------------------------------------- #
def link_sections(data_dir: Path, doc_key: str, ver: str, embed_fn, title_threshold: float = 0.8,
                  content_threshold: float = 0.99, lookback: int = 1000, linker: str = "strict"):
    """WikiSTAR fetch + linking (``linker``: strict / wikistar) on the history [v0, vk].
    Returns (rows, v0_sections, vk_sections); rows of revision ``ver`` are the
    changed sections of vk, each with its linked previous section
    (Flexible_Previous_Content / _Section / _Match_Type)."""
    v0_text = read_revision(data_dir, doc_key, "v0")
    vk_text = read_revision(data_dir, doc_key, ver)
    revisions = [
        {"rev_id": "v0", "timestamp": 0, "user": "original", "text": v0_text},
        {"rev_id": ver, "timestamp": 1, "user": "synthetic", "text": vk_text},
    ]
    history = build_section_history(revisions)  # already chronological
    v0_sections, vk_sections = extract_sections_with_content(v0_text), extract_sections_with_content(vk_text)
    if linker == "wikistar":
        lk = FlexibleRevisionLinker(embed_fn, title_threshold, content_threshold, lookback)
    elif linker == "strict":
        lk = StrictRevisionLinker(embed_fn, title_threshold, content_threshold, lookback,
                                  titles_by_rev={"v0": set(v0_sections), ver: set(vk_sections)})
    else:
        raise ValueError(f"unknown linker {linker!r}; one of {LINKERS}")
    rows = lk.process_rows(history)
    return rows, v0_sections, vk_sections


def has_previous(row: dict) -> bool:
    """WikiSTAR's first-time decision (generate_prompts_from_flexible_linking)."""
    prev_content = row.get("Flexible_Previous_Content", "") or ""
    prev_rev_id = row.get("Flexible_Previous_Revision_ID", "") or ""
    return not (row.get("Flexible_Match_Type", "") in ("first-time", "none")
                or (prev_content == "" and prev_rev_id == ""))


def section_pairs(data_dir: Path, doc_keys: list[str], versions: list[str], embed_fn, title_threshold: float = 0.8,
                  content_threshold: float = 0.99, lookback: int = 1000, linker: str = "strict"):
    """The units every method classifies: the changed sections of each vk with
    the previous section the WikiSTAR linker found for them.
    Returns (units, sections) with
      units    [{"key": (doc, ver, section), "section", "old": previous content
                 or None (first-time / no match), "old_section": its title, "new",
                 "match_type"}]
      sections {(doc, rev): WikiSTAR sections} for project_to_paragraphs."""
    units, sections = [], {}
    for d in doc_keys:
        for v in versions:
            rows, sections[(d, "v0")], sections[(d, v)] = link_sections(
                data_dir, d, v, embed_fn, title_threshold, content_threshold, lookback, linker)
            for r in rows:
                if r["Revision ID"] != v:          # v0 rows have nothing before them
                    continue
                units.append({"key": (d, v, r["Section"]), "section": r["Section"],
                              "old": r["Flexible_Previous_Content"] if has_previous(r) else None,
                              "old_section": r.get("Flexible_Previous_Section") if has_previous(r) else None,
                              "new": r[CHANGED_CONTENT], "match_type": r["Flexible_Match_Type"]})
    return units, sections


def paragraph_section(annotation: dict, sections: dict) -> str | None:
    """The vk section an annotated paragraph belongs to (by its new text, else
    by its old text in v0): how project_to_paragraphs places paragraphs."""
    return (section_of(annotation["text_new"], sections[(annotation["doc_key"], annotation["rev_new_id"])])
            or section_of(annotation["text_old"], sections[(annotation["doc_key"], "v0")]))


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
        sec = paragraph_section(a, sections)
        names = pred_by_section.get((a["doc_key"], a["rev_new_id"], sec))
        if names is None:
            preds[key] = {"NONE"}
        elif names == {NO_CHANGE}:
            preds[key] = {"PARAPHRASE"}
        else:
            preds[key] = set(names)
    return preds
