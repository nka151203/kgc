"""
Label definitions given to the LLM by the paragraph-level methods.

The conflict and INFO_LOSS definitions are read from the taxonomy the WikiSTAR
baseline uses (baseline/wikistar/taxonomy/taxonomy.csv), so every method sees
the same wording. PARAPHRASE (a changed paragraph with no factual change) is
the counterpart of WikiSTAR's label 11 ("no significant change").
"""
from __future__ import annotations

import csv
from pathlib import Path

TAXONOMY_CSV = Path(__file__).resolve().parent.parent / "baseline" / "wikistar" / "taxonomy" / "taxonomy.csv"
CONFLICT_TYPES = ("TIME", "PERSON", "EVENT", "QUANTITY", "LOCATION")
PARAPHRASE_DEF = ("The wording changes (rephrasing, reordering, style) but every factual claim of the previous "
                  "revision is kept: nothing contradicted, nothing important removed.")


def label_definitions() -> dict[str, str]:
    with TAXONOMY_CSV.open(encoding="utf-8") as f:
        defs = {row["Category Name"].strip(): row["Definition"].strip() for row in csv.DictReader(f)}
    defs["PARAPHRASE"] = PARAPHRASE_DEF
    return defs


def render_definitions(names: list[str] | None = None) -> str:
    defs = label_definitions()
    names = names or list(defs)
    return "\n".join(f"- {n}: {defs[n]}" for n in names)
