"""Prompts used by KGC: fact extraction (context KG), fact pairs of an edit, verification."""

FACT_TYPES = ("TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT", "OTHER")

# Fact types are the label categories of the taxonomy (common/labels.py):
# no hand-written type glosses. {types} is filled by type_definitions().
VALUE_RULES = """- value = the object in a fixed form when it is a date, a time of day, a duration or a number, else null:
  date "YYYY-MM-DD" with unknown parts as X (e.g. "XXXX-07-15", "1968-XX-XX"), plus " hh:mm" for a time of day;
  duration in ISO 8601 (e.g. "P3M", "P45D", "PT2H"); number as plain digits (e.g. "1500", "2.5").
  null for names and other text, also when a name contains a number.
- time = when the claim holds, in the same date form, or null."""

EXTRACT_PROMPT = """You extract atomic factual claims from one unit of the Wikipedia article "{title}" (section "{section}"). The unit is a {kind}.

Return only JSON of the form:
{{"facts": [{{"subject": "...", "relation": "...", "object": "...", "value": "... or null", "type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "time": "... or null", "evidence": "..."}}]}}

Rules:
- One fact per checkable detail. A fact has type T when changing it would be a T_CONFLICT:
{types}
  OTHER = anything else.
- subject = the entity or event the detail is about, named fully (the full name of the event, not "the event").
- object = the detail itself. Copy names, numbers and dates exactly as written. Keep the unit's language.
{value_rules}
- evidence = the shortest sentence or clause of the unit that states the fact, copied verbatim.
- Ignore citation markers such as [^3].

Unit:
\"\"\"
{text}
\"\"\"
"""

# ---- the edit: fact pairs from the sentence diff (common/diff.py), then verification ----

PAIR_EXTRACT_PROMPT = """You compare two revisions of one section of the Wikipedia article "{title}" (section "{section}"). Only the sentences that differ are shown, with the words that changed.

List the factual claims that the change touches, as aligned pairs: the claim in the ORIGINAL text and the claim about the same detail in the REVISED text.

Return only JSON of the form:
{{"pairs": [{{"type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "old": {{"subject": "...", "relation": "...", "object": "...", "value": "... or null", "time": "... or null"}}, "new": {{"subject": "...", "relation": "...", "object": "...", "value": "... or null", "time": "... or null"}}}}]}}

Rules:
- One pair per checkable detail that differs between the two texts: a date, a person or faction, a place, a number, an action / cause / objective / outcome, or a citation marker. Skip details stated identically in both.
- "old": null when the detail exists only in the revised text; "new": null when the revised text no longer states it.
- Copy names, numbers and dates exactly as written, without the change markers. Write the parts that did not change identically on both sides.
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


def type_definitions() -> str:
    """The conflict categories of the taxonomy, as fact types."""
    from common.labels import CONFLICT_TYPES, label_definitions
    defs = label_definitions()
    return "\n".join(f"  {t} = {defs[t + '_CONFLICT']}" for t in CONFLICT_TYPES)


# ---- --label kg: yes/no meaning checks of the graph diff (kgc/graphdiff.py) ----
# The small LM only answers yes or no; the label comes from the graph.

SAME_ENTITY_PROMPT = """Two revisions of the section "{section}" of the Wikipedia article "{title}" were turned into knowledge graphs. The ORIGINAL mentions "{old}" and the REVISED mentions "{new}" in the same place of the graph.

What the original graph states about "{old}":
{old_edges}

What the revised graph states about "{new}":
{new_edges}

Do "{old}" and "{new}" mean the same {type} (the same thing, only worded differently)? Answer only yes or no."""

SAME_RELATION_PROMPT = """Two revisions of the section "{section}" of the Wikipedia article "{title}" relate the same two entities.

ORIGINAL: {old}
REVISED: {new}

Do the two statements mean the same (the revised one does not contradict the original)? Answer only yes or no."""


# ---- --label kg: the infobox of the revision as context of the extraction ----
# Inserted before the unit; facts are extracted from the unit only.
INFOBOX_CONTEXT = """Context: the infobox of the article in this revision. Use it only to name the entities of the unit fully and to know what they are (person, place, unit, date...). Do not extract facts from the infobox itself.
\"\"\"
{context}
\"\"\"

"""
