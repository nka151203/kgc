"""Dataset loading shared by the methods (annotations, units of the original article)."""
from __future__ import annotations

import json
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
