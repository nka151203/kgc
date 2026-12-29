"""Prompts used by KGC: fact extraction (context KG), fact pairs of an edit, verification."""

FACT_TYPES = ("TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT", "OTHER")

# Fact types are the label categories of the taxonomy (common/labels.py):
# no hand-written type glosses. {types} is filled by type_definitions().
DATE_RULE = """- A date or a time of day (as subject or object) is always written in the fixed form
  YYYY-MM-DD-hh:mm SEASON PART (month, day, hour and minute with two digits), every part the text does not state
  as X. Not as the text writes it.
  SEASON: SPRING, SUMMER, AUTUMN or WINTER, or two adjacent seasons joined by "-" for a transition (SPRING-SUMMER).
  PART of the day: MORNING, NOON, AFTERNOON, EVENING or NIGHT.
  Examples: "1907-X-X-X:X X X" (1907), "1907-12-X-X:X X X" (December 1907), "1907-12-12-17:20 X X" (17:20 on 12
  December 1907), "1907-X-X-X:X SPRING-SUMMER X" (spring-summer of 1907), "1907-12-12-X:X X NIGHT" (the night of 12
  December 1907), "X-X-X-X:X X MORNING" (one morning).
- Write only what the text itself states: no season from the month, no part of the day from the hour, no year or
  date from elsewhere. Not stated -> X."""

# --label llm only: its fact pairs of an edit keep a value and a time.
VALUE_RULES = DATE_RULE + """
- value = the object in a fixed form when it is a duration or a number, else null:
  duration in ISO 8601 (e.g. "P3M", "P45D", "PT2H"); number as plain digits (e.g. "1500", "2.5").
  null for dates (the object is already in its fixed form), names and other text, also when a name contains a number.
- time = when the claim holds, in the same date form YYYY-MM-DD-hh:mm, or null."""

EXTRACT_PROMPT = """You extract atomic factual claims from one unit of the Wikipedia article "{title}" (section "{section}"). The unit is a {kind}.

Return only JSON of the form:
{{"facts": [{{"subject": "...", "subject_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "relation": "...", "object": "...", "object_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER"}}]}}

Rules:
- One fact per checkable detail: subject -- relation -> object.
- subject_type and object_type = what each entity is. An entity has type T when a T_CONFLICT would alter it:
{types}
  OTHER = anything else.
- subject = the entity or event the detail is about, named fully (the full name of the event, not "the event"), in the unit's language.
- relation = how the subject relates to the object, as a short verb phrase in English (e.g. "attacked", "commanded by", "took place on", "did not capture"), whatever the language of the text. Keep its meaning exactly: a negation, a modality or a change of direction stays in the relation.
- object = the detail itself. Copy names and numbers exactly as written (a date: in the fixed form below). Keep the unit's language.
{date_rule}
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


def type_definitions() -> str:
    """The conflict categories of the taxonomy, as fact types."""
    from common.labels import CONFLICT_TYPES, label_definitions
    defs = label_definitions()
    return "\n".join(f"  {t} = {defs[t + '_CONFLICT']}" for t in CONFLICT_TYPES)


# ---- --label kg: yes/no meaning checks of the graph diff (kgc/graphdiff.py) ----
# The small LM only answers yes or no about two statements; the label comes from the graph.

# The yes/no questions give the SLM the sentences, not only the names: code finds
# the changed sentence each fact was extracted from (the LM writes no evidence).
NONE_TEXT = "(not found)"
DELETED_TEXT = "(the sentence was deleted)"
MEANING_REMINDER = ("A different number, date, place or person is a different meaning, "
                    "even when only one word or digit differs.")

SAME_ENTITY_PROMPT = """Two revisions of the section "{section}" of the Wikipedia article "{title}" name an entity.

ORIGINAL sentence: "{old_text}"
ORIGINAL name: "{old}"
REVISED sentence: "{new_text}"
REVISED name: "{new}"

Do the two names refer to the same entity, only worded differently (an added or dropped word, a synonym, a short or a full form)? """ + MEANING_REMINDER + """ Answer only yes or no."""

SAME_RELATION_PROMPT = """Two revisions of the section "{section}" of the Wikipedia article "{title}" relate the same two entities.

ORIGINAL sentence: "{old_text}"
ORIGINAL statement: {old}
REVISED sentence: "{new_text}"
REVISED statement: {new}

Can both statements be true together (the revised one rewords the original or adds detail, it does not contradict it)? """ + MEANING_REMINDER + """ Answer only yes or no."""

STILL_STATED_PROMPT = """A sentence of the section "{section}" of the Wikipedia article "{title}" was revised.

ORIGINAL sentence: "{old_text}"
Facts of the ORIGINAL:
{claims}
REVISED text: "{new_text}"

Does the REVISED text still state these facts (worded the same or differently)? """ + MEANING_REMINDER + """ Answer only yes or no."""


# ---- --label kg, --edit-scope joint (default): one call extracts both sides of an edit ----
# The old KGC fact rules, applied to the ORIGINAL and the REVISED changed sentences
# in the same answer, so that the two small graphs name the same things the same
# way. The LM does not compare or label: it lists what each text states.

JOINT_EXTRACT_PROMPT = """You extract atomic factual claims from an edit of the Wikipedia article "{title}" (section "{section}"). The same passage is given twice: as it was (ORIGINAL) and as it is now (REVISED). Only the sentences that differ are given; CONTEXT sentences around them are unchanged and only help to understand the passage.

Return only JSON of the form:
{{"old": [facts of ORIGINAL], "new": [facts of REVISED]}}
with each fact {{"subject": "...", "subject_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "relation": "...", "object": "...", "object_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER"}}

Rules:
- List the facts of each text on its own side, every checkable detail, also the details the two texts share. Do not compare the texts and do not leave out a fact because the other side states it too.
- Consistent names: when both texts refer to the same entity or event, write its subject / object name identically on both sides (its fullest form). When both texts state a relation with the same meaning, write the same English relation on both sides. Everything a text states differently is kept as that text states it: another date (in the fixed form), number, name or place in the object; a negation or another action in the relation.
- Do not extract facts from the CONTEXT sentences.
- One fact per checkable detail: subject -- relation -> object.
- subject_type and object_type = what each entity is. An entity has type T when a T_CONFLICT would alter it:
{types}
  OTHER = anything else.
- subject = the entity or event the detail is about, named fully (the full name of the event, not "the event"), in the text's language.
- relation = how the subject relates to the object, as a short verb phrase in English (e.g. "attacked", "commanded by", "took place on", "did not capture"), whatever the language of the text. Keep its meaning exactly: a negation, a modality or a change of direction stays in the relation.
- object = the detail itself. Copy names and numbers exactly as written (a date: in the fixed form below). Keep the text's language.
{date_rule}
- Ignore citation markers such as [^3].
- A side that is "(none)" has no facts: [].

{changes}
"""

# --edit-scope split (default): each side of an edit in its own call. The call sees
# one text only (its changed sentences, its own context, its own infobox): nothing
# of the other revision can leak into its facts.
SIDE_EXTRACT_PROMPT = """You extract atomic factual claims from passages of the Wikipedia article "{title}" (section "{section}"). CONTEXT sentences around each passage only help to understand it.

Return only JSON of the form:
{{"facts": [{{"subject": "...", "subject_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "relation": "...", "object": "...", "object_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER"}}]}}

Rules:
- Every checkable detail of the passages, one fact each: subject -- relation -> object.
- Do not extract facts from the CONTEXT sentences.
- subject_type and object_type = what each entity is. An entity has type T when a T_CONFLICT would alter it:
{types}
  OTHER = anything else.
- subject = the entity or event the detail is about, named fully (the full name of the event, not "the event"), in the text's language.
- relation = how the subject relates to the object, as a short verb phrase in English (e.g. "attacked", "commanded by", "took place on", "did not capture"), whatever the language of the text. Keep its meaning exactly: a negation, a modality or a change of direction stays in the relation.
- object = the detail itself. Copy names and numbers exactly as written (a date: in the fixed form below). Keep the text's language.
{date_rule}
- Ignore citation markers such as [^3].

{passages}
"""

SIDE_PASSAGE = """Passage {k}
CONTEXT before: {before}
TEXT:
\"\"\"
{text}
\"\"\"
CONTEXT after: {after}
"""

JOINT_CHANGE = """Change {k}
CONTEXT before: {before}
ORIGINAL:
\"\"\"
{old}
\"\"\"
REVISED:
\"\"\"
{new}
\"\"\"
CONTEXT after: {after}
"""


# ---- --label kg: the infobox of the revision as context of the extraction ----
# Inserted before the unit; facts are extracted from the unit only.
INFOBOX_CONTEXT = """Context: the infobox of the article in this revision. Use it only to name the entities of the unit fully and to know what they are (person, place, unit, date...). Do not extract facts from the infobox itself.
\"\"\"
{context}
\"\"\"

"""
