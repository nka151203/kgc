"""Prompts of --label llm (ablation): fact pairs of an edit and the verification of every candidate."""
from kgc.extraction.prompts import DATE_RULE

# --label llm only: its fact pairs of an edit keep a value and a time.
VALUE_RULES = DATE_RULE + """
- value = the object in a fixed form when it is a duration or a number, else null:
  duration in ISO 8601 (e.g. "P3M", "P45D", "PT2H"); number as plain digits (e.g. "1500", "2.5").
  null for dates (the object is already in its fixed form), names and other text, also when a name contains a number.
- time = when the claim holds, in the same date form YYYY-MM-DD-hh:mm, or null."""

# ---- the edit: fact pairs from the sentence diff (common/diff.py), then verification ----

PAIR_EXTRACT_PROMPT = """You compare two revisions of one section of the Wikipedia article "{title}" (section "{section}"). Only the sentences that differ are shown, with the words that changed.

List the factual claims that the change touches, as aligned pairs: the claim in the ORIGINAL text and the claim about the same detail in the REVISED text.

Return only JSON of the form:
{{"pairs": [{{"type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "old": {{"subject": "...", "relation": "...", "object": "...", "value": "... or null", "time": "... or null"}}, "new": {{"subject": "...", "relation": "...", "object": "...", "value": "... or null", "time": "... or null"}}}}]}}

Rules:
- One pair per checkable detail that differs between the two texts: a date, a person or faction, a place, a number, an action / cause / objective / outcome, or a citation marker. Skip details stated identically in both.
- "old": null when the detail exists only in the revised text; "new": null when the revised text no longer states it.
- Copy names and numbers exactly as written (a date: in the fixed form below), without the change markers. Write the parts that did not change identically on both sides.
- subject = the entity or event the detail is about, named fully; relation = how they relate; object = the detail itself.
{value_rules}
- A removed citation marker [^N] is a detail: subject = the claim it supports, relation = "cited by", object = the marker.
- type: a pair has type T when the change would be a T_CONFLICT:
{types}
  OTHER = anything else.

{hunks}
"""

VERIFY_PROMPT = """An editor revised one section of the Wikipedia article "{title}" (section "{section}"). The changed sentences are shown first (ORIGINAL vs REVISED). Then come the claims that differ between the two texts, each with the sections where the article's knowledge graph finds its entities mentioned again, and related facts it holds elsewhere in the article (other parts, infobox and tables of the original revision), with the sentences that state them.

Labels:
{definitions}

For each claim give a verdict:
- "conflict": the revised text states a fact incompatible with the original about the same detail; also give "type": TIME, PERSON, EVENT, QUANTITY or LOCATION, as defined above;
- "removed": the revised text no longer states an important fact or citation marker of the original (INFO_LOSS);
- "same": the same fact, only reworded, reordered, or made more or less specific (PARAPHRASE).
The related facts are context for what the claim means and refers to; the verdict compares the original with the revised text.

Return only JSON of the form:
{{"results": [{{"id": 1, "verdict": "same", "type": null, "reason": "..."}}]}}
with one entry per claim id.

Changed sentences:
{hunks}

Claims:
{claims}
"""

CLAIM_TEMPLATE = """Claim {id} ({type}; {kind}):
   original: {old}
   revised:  {new}
   differs in: {fields}
   where the article mentions it elsewhere: {mentions}
   related facts elsewhere in the article:
{context}
"""

# --label kg: only the candidates the KG rules could not settle reach the LLM,
# each with what the KG knows about its old and new values.
KG_CLAIM_TEMPLATE = """Claim {id} ({type}; {kind}):
   original: {old}
   revised:  {new}
   differs in: {fields}
   knowledge graph: {note}
   where the article mentions it elsewhere: {mentions}
   related facts elsewhere in the article:
{context}
"""
