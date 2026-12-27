"""
Document parsing shared by every method (paragraph units as HKGC defines them).

``parse_blocks`` reproduces HKGC's ``parse_markdown_paragraphs``
(HKGC/checkrev/dataset/synthesize_data.ipynb) exactly, so ``para_idx`` matches
the ``paragraph_idx`` of the annotations.

``extraction_units`` turns the blocks into the units facts are extracted from:
  * every eligible paragraph          -> location "p<para_idx>"
  * every table (incl. the infobox)   -> location "t<block_idx>"
Tables are never edited by HKGC, so they hold original facts that edited
paragraphs can contradict.
"""
from __future__ import annotations

import re

MIN_PARA_CHARS = 100  # HKGC notebook
_REF_SPLIT = re.compile(r"\n(?=## (?:References|Tham khảo)\b)")
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")


def parse_blocks(md_text: str) -> list[dict]:
    """Verbatim logic of HKGC ``parse_markdown_paragraphs`` (references block dropped)."""
    body_text = _REF_SPLIT.split(md_text.strip(), maxsplit=1)[0]
    raw_blocks = re.split(r"\n{2,}", body_text)
    blocks = []
    current_section = "(Top)"
    para_idx = 0
    for blk in raw_blocks:
        blk_s = blk.strip()
        if not blk_s:
            continue
        is_heading = blk_s.startswith("#")
        is_table = blk_s.startswith("|") or (blk_s.startswith("*") and "\n|" in blk_s)
        if is_heading:
            current_section = re.sub(r"^#+\s*", "", blk_s).strip()
        eligible = (not is_heading) and (not is_table) and (len(blk_s) >= MIN_PARA_CHARS)
        blocks.append({
            "block_idx": len(blocks),
            "para_idx": para_idx if eligible else None,
            "section": current_section,
            "text": blk_s,
            "eligible": eligible,
            "is_heading": is_heading,
            "is_table": is_table,
        })
        if eligible:
            para_idx += 1
    return blocks


def section_name(section: str) -> str:
    """HKGC glues an infobox table onto its heading; keep the heading line only."""
    return section.split("\n")[0].strip()


def _table_text(text: str) -> str:
    """Table rows as 'key: value' lines (header and separator rows dropped)."""
    lines = []
    for line in text.split("\n"):
        if not _TABLE_LINE.match(line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not any(cells) or all(re.fullmatch(r":?-{3,}:?", c) for c in cells if c):
            continue
        if cells[:2] in (["Trường", "Giá trị"], ["Field", "Value"]):
            continue
        lines.append(": ".join(c for c in cells if c))
    return "\n".join(lines)


def extraction_units(blocks: list[dict], para_texts: dict[int, str] | None = None) -> list[dict]:
    """Units of a document.

    ``para_texts`` overrides paragraph contents by ``para_idx``. Synthetic
    versions must be built this way: HKGC creates vk by replacing v0's eligible
    blocks (``reconstruct_markdown``), and ~11% of the rewritten paragraphs
    contain blank lines, so re-splitting vk.md would shift ``para_idx``. Pass
    the v0 blocks plus {paragraph_idx: text_new} to get vk with HKGC's own
    segmentation (only segmentation is taken from the generator, no labels).
    """
    units = []
    for b in blocks:
        if b["eligible"]:
            text = b["text"] if para_texts is None else para_texts.get(b["para_idx"], b["text"])
            if not text.strip():
                continue
            units.append({"loc": f"p{b['para_idx']}", "para_idx": b["para_idx"], "kind": "paragraph",
                          "section": section_name(b["section"]), "text": text.strip()})
        elif b["is_table"] or (b["is_heading"] and "\n|" in b["text"]):
            table = _table_text(b["text"])
            if table:
                head = b["text"].split("\n")[0]
                kind = "infobox" if "infobox" in head.lower() else "table"
                units.append({"loc": f"t{b['block_idx']}", "para_idx": None, "kind": kind,
                              "section": section_name(b["section"]), "text": table})
    return units
