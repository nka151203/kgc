"""
Sentence-level diff of two versions of a paragraph, shared by the diff+LLM
baseline and KGC so that both start from exactly the same view of the edit.

  hunks(old, new) -> [{"old": str, "new": str, "words": [(old_span, new_span)]}]

Sentences are aligned with difflib; every non-equal block of sentences is one
hunk (replace: both sides, delete: new == "", insert: old == ""). "words" is
the word-level diff inside the hunk. Citation markers such as [^3] are kept as
tokens: removing one is an INFO_LOSS in the HKGC taxonomy.
"""
from __future__ import annotations

import difflib
import re

_SENT_END = re.compile(r"[.!?…]+(?:\[\^\d+\])*[\"”’)\]]*\s+")
_TOKEN = re.compile(r"\[\^\d+\]|\w+|[^\w\s]", flags=re.UNICODE)


def split_sentences(text: str) -> list[str]:
    """Lines, then sentence ends followed by a non-lowercase character."""
    out = []
    for line in (text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        start = 0
        for m in _SENT_END.finditer(line):
            nxt = line[m.end():m.end() + 1]
            if nxt and not nxt.islower():
                out.append(line[start:m.end()].strip())
                start = m.end()
        if line[start:].strip():
            out.append(line[start:].strip())
    return out


def _is_noise(tokens: list[str]) -> bool:
    """Punctuation-only differences are not shown (citation markers are kept)."""
    return all(not re.search(r"\w", t) for t in tokens)


def word_changes(old: str, new: str, limit: int = 8, max_chars: int = 80) -> list[tuple[str, str]]:
    a, b = _TOKEN.findall(old), _TOKEN.findall(new)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal" or (_is_noise(a[i1:i2]) and _is_noise(b[j1:j2])):
            continue
        out.append((" ".join(a[i1:i2])[:max_chars], " ".join(b[j1:j2])[:max_chars]))
        if len(out) >= limit:
            break
    return out


def hunks(old: str, new: str) -> list[dict]:
    sa, sb = split_sentences(old), split_sentences(new)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=sa, b=sb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        o, n = " ".join(sa[i1:i2]), " ".join(sb[j1:j2])
        words = word_changes(o, n)
        if not words and o and n:
            continue                       # whitespace / punctuation only
        out.append({"old": o, "new": n, "words": words})
    return out


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + " …"


def render_hunks(hs: list[dict], max_chars: int = 3000) -> str:
    blocks = []
    for k, h in enumerate(hs, 1):
        words = "; ".join(f"«{o or '∅'}» → «{n or '∅'}»" for o, n in h["words"])
        blocks.append(f"Change {k}\n"
                      f"  ORIGINAL: {_clip(h['old'], max_chars) if h['old'] else '(none: text added)'}\n"
                      f"  REVISED:  {_clip(h['new'], max_chars) if h['new'] else '(removed)'}\n"
                      f"  changed words: {words or '(none)'}")
    return "\n".join(blocks)
