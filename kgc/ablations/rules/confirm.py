"""
Confirmation of the findings of the graph rules (--label kg, --confirm).

The graph rules (kgc/ablations/rules/graphdiff.py) are sensitive but not precise: two
extractions of two revisions always differ somewhere, so almost every section
gets a finding, paraphrases included. Each finding with a label (but a lost
citation marker, decided by code) is shown to the SLM with the original
sentence and the revised passage of its hunk, as one multiple-choice question:

  A  the same (reworded, a synonym, written another way, detail added) -> dropped
  B  contradicted (another person, place, date, number, an opposite action) -> kept
  C  lost (the revised text does not say it any more) -> dropped

The graph says where and which label; the SLM only confirms. A section left
without findings is PARAPHRASE. An answer with no A / B / C is kept (counted).
"""
from __future__ import annotations

import re

from common.diff import split_sentences
from kgc.ablations.rules.graphdiff import words
from kgc.ablations.rules.prompts import CONFIRM_PROMPT

MAX_NEW_CHARS = 1200        # a longer revised passage: its 4 sentences sharing most words, in order
TOP_SENTENCES = 4

_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_START = re.compile(r"^\W*([ABC])(?!\w)(?!\s+[a-z])")   # "B", "(B)", "B." but not "A detail ..."
_ANY = re.compile(r"\b([ABC])\b(?!\s+[a-z])")      # not the article "A" of a sentence


def needs_confirm(f: dict) -> bool:
    return bool(f.get("label")) and f.get("rule") != "citation"


def confirm_prompt(f: dict, hunks: list[dict]) -> str:
    hs = [hunks[f["hunk"]]] if f.get("hunk") is not None and f["hunk"] < len(hunks) else hunks
    olds = [s for h in hs for s in split_sentences(h["old"] or "")]
    news = [s for h in hs for s in split_sentences(h["new"] or "")]
    # the original sentence sharing most words with the suspected detail
    hit = set(words(f["old"] or ""))
    old = max(olds, key=lambda s: len(hit & set(words(s)))) if olds else "(none)"
    # the revised passage as it is; when long, its sentences closest to the detail, in order
    new = " ".join(news)
    if len(new) > MAX_NEW_CHARS:
        w = set(words(old)) | set(words(f.get("new") or ""))
        top = sorted(range(len(news)), key=lambda i: -len(w & set(words(news[i]))))[:TOP_SENTENCES]
        new = " ".join(news[i] for i in sorted(top))
    change = (f'- ORIGINAL "{f["old"]}" is missing from the REVISED' if f.get("new") is None
              else f'- ORIGINAL "{f["old"]}" became "{f["new"]}"')
    return CONFIRM_PROMPT.format(old_text=old, new_text=new or "(the passage was deleted)", change=change)


def parse_choice(text: str) -> str | None:
    """A, B or C; None when the answer holds none."""
    text = _THINK.sub("", text or "").strip()
    if text.rstrip(".").upper() in ("A", "B", "C"):
        return text.rstrip(".").upper()
    m = _START.match(text) or _ANY.search(text)
    return m.group(1) if m else None
