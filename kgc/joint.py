"""
Extraction of an edit: the changed sentences only, with context sentences.

--edit-scope split (default): each side in its own call (build_side_prompt,
kgc/prompts.py SIDE_EXTRACT_PROMPT). The call sees one revision only (its
changed sentences and its own context sentences), so no fact of
the other revision can leak into its graph.

--edit-scope joint (ablation): one call gets both sides.

Extracting the old and the new section in two separate calls lets the small LM
name the same entity and word the same relation differently on the two sides,
so few old nodes find their counterpart in the new graph. Here one call gets
the changed sentences of both sides together (kgc/prompts.py JOINT_EXTRACT_PROMPT)
and lists the facts of each side, with the same names for the same things.
The LM still only extracts: it does not compare the texts or give labels.

  changes(old, new, n_context)   the hunks of common/diff.py with the unchanged
                                 sentences around them (context, no facts)
  group_changes(changes, budget) changes packed into calls of at most ``budget``
                                 tokens of ORIGINAL + REVISED text; a change
                                 larger than that is cut into aligned pieces
                                 (i-th chunk of each side, MiniRAG chunking)
  build_side_prompt(...)         split: one prompt per group and side, that side's text only
  build_prompt(...)              joint: one prompt per group
  parse_response(text)           -> (old ents, old rels, new ents, new rels, salvaged)
"""
from __future__ import annotations

import difflib
import re

from common.diff import split_sentences, word_changes
from common.llm_json import parse_json_object
from .chunking import chunking_by_token_size, count_tokens
from .facts import _fact, _salvage, facts_to_records
from .prompts import (FORM_RULES, JOINT_CHANGE, JOINT_EXTRACT_PROMPT, SIDE_EXTRACT_PROMPT,
                      SIDE_PASSAGE, type_definitions)

NONE = "(none)"


def changes(old: str, new: str, n_context: int = 1) -> list[dict]:
    """Same blocks as common.diff.hunks, with up to ``n_context`` sentences before
    and after each one: "before" / "after" from the revised text (joint),
    "before_old" / "after_old" from the original text (split: each side only
    sees its own revision)."""
    sa, sb = split_sentences(old), split_sentences(new)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=sa, b=sb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        o, n = " ".join(sa[i1:i2]), " ".join(sb[j1:j2])
        if not word_changes(o, n) and o and n:
            continue                       # whitespace / punctuation only, as in hunks()
        index = len(out)                   # = the index of the same block in common.diff.hunks
        before = " ".join(sb[max(0, j1 - n_context):j1]) if n_context else ""
        after = " ".join(sb[j2:j2 + n_context]) if n_context else ""
        before_old = " ".join(sa[max(0, i1 - n_context):i1]) if n_context else ""
        after_old = " ".join(sa[i2:i2 + n_context]) if n_context else ""
        out.append({"old": o, "new": n, "before": before, "after": after,
                    "before_old": before_old, "after_old": after_old, "index": index})
    return out


def _size(c: dict) -> int:
    return count_tokens(c["old"]) + count_tokens(c["new"])


def _split(c: dict, budget: int, overlap: int) -> list[dict]:
    """A change larger than the budget: the i-th chunk of the old side with the
    i-th chunk of the new side (half the budget each)."""
    half = max(budget // 2, overlap + 1)

    def pieces(text):
        # MiniRAG windows; a last window that only repeats the overlap of the one before is dropped
        cs = chunking_by_token_size(text, overlap, half) if text else []
        return [x["content"] for x in cs if x["chunk_order_index"] == 0 or x["tokens"] > overlap]
    po, pn = pieces(c["old"]), pieces(c["new"])
    out = []
    last = max(len(po), len(pn)) - 1
    for i in range(last + 1):
        out.append({"old": po[i] if i < len(po) else "", "new": pn[i] if i < len(pn) else "",
                    "before": c["before"] if i == 0 else "", "after": c["after"] if i == last else "",
                    "before_old": c.get("before_old", "") if i == 0 else "",
                    "after_old": c.get("after_old", "") if i == last else "", "index": c.get("index")})
    return out


def group_changes(chs: list[dict], budget: int, overlap: int) -> list[list[dict]]:
    groups, cur, size = [], [], 0
    for c in chs:
        pieces = _split(c, budget, overlap) if _size(c) > budget else [c]
        for p in pieces:
            s = _size(p)
            if cur and size + s > budget:
                groups.append(cur)
                cur, size = [], 0
            cur.append(p)
            size += s
    if cur:
        groups.append(cur)
    return groups


def build_prompt(title: str, section: str, group: list[dict]) -> str:
    blocks = "\n".join(JOINT_CHANGE.format(k=k, before=c["before"] or NONE, old=c["old"] or NONE,
                                           new=c["new"] or NONE, after=c["after"] or NONE)
                       for k, c in enumerate(group, 1))
    return JOINT_EXTRACT_PROMPT.format(title=title, section=section, types=type_definitions(short=True),
                                       date_rule=FORM_RULES, changes=blocks)


def build_side_prompt(title: str, section: str, group: list[dict], side: str) -> str | None:
    """split: the passages of one side of a group (None when that side has no
    text: a pure insertion or deletion). Context sentences come from the same
    side."""
    before, after = ("before_old", "after_old") if side == "old" else ("before", "after")
    parts = [c for c in group if c[side]]
    if not parts:
        return None
    blocks = "\n".join(SIDE_PASSAGE.format(k=k, before=c[before] or NONE, text=c[side], after=c[after] or NONE)
                       for k, c in enumerate(parts, 1))
    return SIDE_EXTRACT_PROMPT.format(title=title, section=section, types=type_definitions(short=True),
                                      date_rule=FORM_RULES, passages=blocks)


def group_origin(group: list[dict], side: str | None = None) -> frozenset:
    """The hunks a prompt's facts come from: the changes of the group with text on
    ``side`` (both sides when None)."""
    return frozenset(c["index"] for c in group if c.get("index") is not None and (side is None or c[side]))


def side_source(group: list[dict], side: str) -> str:
    """The passage a split request of ``side`` sees: its changed sentences with their context sentences."""
    before, after = ("before_old", "after_old") if side == "old" else ("before", "after")
    return "\n".join(" ".join(x for x in (c[before], c[side], c[after]) if x) for c in group if c[side])


def joint_sources(group: list[dict]) -> tuple[str, str]:
    """The passages a joint request shows, per side (its context sentences are the revised text's)."""
    return tuple("\n".join(" ".join(x for x in (c["before"], c[side], c["after"]) if x) for c in group if c[side])
                 for side in ("old", "new"))


def _facts(raw, source: str | None = None) -> list[dict]:
    seen, out = set(), []
    for f in (_fact(x, source) for x in (raw if isinstance(raw, list) else [])):
        if f is None:
            continue
        k = (f["subject"], f["relation"], f["object"], f["time"], f["location"])
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def parse_facts(response: str, sources: tuple | None = None) -> tuple[list[dict], list[dict], bool]:
    """(old facts, new facts, salvaged). A cut-off answer: the complete facts
    before the "new" key are old, the ones after it are new. ``sources``: the
    old and new passages of the request (years they do not state are dropped)."""
    so, sn = sources or (None, None)
    text = re.sub(r"<think>.*?</think>", "", response or "", flags=re.DOTALL)
    obj = parse_json_object(text)
    if isinstance(obj, dict) and ("old" in obj or "new" in obj):
        return _facts(obj.get("old"), so), _facts(obj.get("new"), sn), False
    m = re.search(r'"new"\s*:', text)
    head, tail = (text[:m.start()], text[m.end():]) if m else (text, "")
    return _facts(_salvage(head), so), _facts(_salvage(tail), sn), True


def parse_response(response: str, sources: tuple | None = None):
    old, new, salvaged = parse_facts(response, sources)
    return (*facts_to_records(old), *facts_to_records(new), salvaged)
