"""
Setting A: fact-level comparison of an original paragraph (v0) with its
revision (vk), through a small knowledge graph of both paragraphs' facts.

For one changed paragraph:
  * the facts of the old and the new text share one DocKG, so entity aliases
    are merged (embedding) and every fact gets canonical subject/object nodes;
  * old facts are aligned one-to-one with new facts of the same type
    (subject+relation similarity, + bonus when they share a canonical node);
  * an aligned pair whose values differ -> "change" candidate, unless both
    values occur in both texts (a mere reordering);
  * an old fact without counterpart whose value is gone from the new text
    -> "removal" candidate.
Only these candidates reach the LLM. A changed paragraph without candidates
is predicted PARAPHRASE without any LLM call.
"""
from __future__ import annotations

from .graph import DocKG, ENTITY_OBJECT_TYPES, norm


def embed_strings(facts: list[dict]) -> list[str]:
    """Strings DocKG embeds for these facts (used to warm the embedding cache)."""
    out = []
    for f in facts:
        out.append(norm(f["subject"]))
        if f["type"] in ENTITY_OBJECT_TYPES:
            out.append(norm(f["object"]))
        out.append(f"{f['subject']} | {f['relation']}")
    return [s for s in out if s]


def _present(value: str, text_norm: str) -> bool:
    v = norm(value)
    return bool(v) and f" {v} " in f" {text_norm} "


def compare_paragraph(old_facts: list[dict], new_facts: list[dict], old_text: str, new_text: str,
                      embed_fn=None, alias_threshold: float = 0.9, align_threshold: float = 0.6,
                      max_candidates: int = 12) -> tuple[list[dict], list[dict]]:
    """Return (facts, candidates). candidates: [{"old": i, "new": j|None, "kind": "change"|"removal"}],
    indices into facts (old facts first)."""
    facts = [dict(f, side="old") for f in old_facts] + [dict(f, side="new") for f in new_facts]
    kg = DocKG(facts)
    kg.canonicalize(embed_fn, alias_threshold)
    kg.embed_keys(embed_fn)
    old = [f for f in facts if f["side"] == "old"]
    new = [f for f in facts if f["side"] == "new"]

    scored = []
    for o in old:
        for n in new:
            if o["type"] != n["type"] and "OTHER" not in (o["type"], n["type"]):
                continue
            s = kg._similarity(o, n)
            if o.get("subject_node") and o["subject_node"] == n.get("subject_node"):
                s += 0.25
            if s >= align_threshold:
                scored.append((s, o["id"], n["id"]))
    match: dict[int, int] = {}
    used_new: set[int] = set()
    for s, i, j in sorted(scored, reverse=True):
        if i not in match and j not in used_new:
            match[i] = j
            used_new.add(j)

    old_norm, new_norm = norm(old_text), norm(new_text)
    changes, removals = [], []
    for o in old:
        j = match.get(o["id"])
        if j is not None:
            n = facts[j]
            reordered = _present(o["object"], new_norm) and _present(n["object"], old_norm)
            if DocKG.values_differ(o, n) and not reordered:
                changes.append({"old": o["id"], "new": j, "kind": "change"})
        elif _present(o["object"], new_norm):
            continue                                  # unaligned, but its value is still in the revision
        elif o["type"] != "OTHER" or len(old) <= max_candidates:
            removals.append({"old": o["id"], "new": None, "kind": "removal"})
    return facts, (changes + removals)[:max_candidates]
