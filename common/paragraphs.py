"""
Paragraph pairs (v0, vk) shared by the paragraph-level methods (diff+LLM, KGC).

vk is rebuilt from v0's blocks plus the rewritten paragraphs, exactly as HKGC
builds it (see common/parse.py): this only gives the segmentation, the content
is the content of vk.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from common.parse import extraction_units, parse_blocks


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_annotations(data: Path, versions: list[str], limit_docs: int | None = None):
    """Annotations of the requested versions -> (rows, doc_keys, titles)."""
    rows = [r for r in load_jsonl(data / "all_annotations.jsonl") if r["rev_new_id"] in versions]
    doc_keys = sorted({r["doc_key"] for r in rows})
    if limit_docs:
        doc_keys = doc_keys[:limit_docs]
        rows = [r for r in rows if r["doc_key"] in doc_keys]
    titles = {r["doc_key"]: r["title"] for r in rows}
    return rows, doc_keys, titles


def v0_units(data: Path, doc_key: str) -> list[dict]:
    """Every unit of the original article: eligible paragraphs and tables/infobox."""
    return extraction_units(parse_blocks((data / "revisions" / doc_key / "v0_original.md").read_text(encoding="utf-8")))


def paragraph_pairs(data: Path, annotations: list[dict], doc_keys: list[str], versions: list[str]) -> list[dict]:
    """One record per eligible paragraph of every (doc, vk):
    {"key": (doc, ver, para_idx), "section", "old": text in v0, "new": text in vk, "changed": bool}.
    "changed" is an exact text comparison, the criterion WikiSTAR's fetch uses."""
    new_texts = defaultdict(dict)
    for r in annotations:
        new_texts[(r["doc_key"], r["rev_new_id"])][r["paragraph_idx"]] = r["text_new"]
    out = []
    for d in doc_keys:
        paras = [u for u in v0_units(data, d) if u["kind"] == "paragraph"]
        for v in versions:
            for u in paras:
                new = new_texts[(d, v)].get(u["para_idx"], u["text"]).strip()
                out.append({"key": (d, v, u["para_idx"]), "section": u["section"],
                            "old": u["text"], "new": new, "changed": new != u["text"]})
    return out
