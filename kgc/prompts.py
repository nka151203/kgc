"""Prompts used by KGC: fact extraction (context KG), fact pairs of an edit, verification."""

FACT_TYPES = ("TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT", "OTHER")

# Fact types are the label categories of the taxonomy (common/labels.py):
# no hand-written type glosses. {types} is filled by type_definitions().
DATE_RULE = """- A date (as subject, object or time) is written in the fixed form YYYY-MM-DD-hh:mm SEASON PART MOD, two digits
  for month, day, hour and minute, X for every part the text does not state (no season from the month, no part of
  the day from the hour, no year or date from elsewhere).
  SEASON: SPRING, SUMMER, AUTUMN, WINTER, DRY, RAINY, or two adjacent ones in time order ("đông xuân" -> WINTER-SPRING).
  PART: MORNING, NOON, AFTERNOON, EVENING, NIGHT. MOD: EARLY, MID, LATE (đầu, giữa, cuối; thượng, trung, hạ tuần).
  A period: START/END. A short year in full ("1530–31" -> 1531). A date written without its year keeps X as
  its year ("ngày 9 tháng 11" -> "X-11-09-X:X X X X"), even when the year seems obvious.
  Examples: "1513-X-X-X:X X X X" (1513), "1513-12-12-17:20 X X X" (17:20, 12/12/1513), "1492-08-03-X:X X NIGHT X"
  (the night of 3/8/1492), "1815-X-X-X:X X X LATE" (late 1815), "1519-X-X-X:X WINTER X X/1520-X-X-X:X SPRING X X"
  (winter-spring 1519-1520)."""

# --label kg: a quantity in a fixed form too, NUMBER|UNIT, so that one number written
# with other separators ("1.200" / "1,200" / "1200") is one value and its unit is
# a field of its own. Code reads it (kgc/values.py quantity_form).
QUANTITY_RULE = """
- A QUANTITY is written NUMBER|UNIT; UNIT = its other words (what is counted or measured, "about"...), in the
  text's language. A range: LOW/HIGH|UNIT.
  Counted one by one, never a fraction (people, soldiers, weapons, vehicles, ships, aircraft): NUMBER in plain
  digits, no "." or ",", number words turned into digits: "1.200 khán giả" -> "1200|khán giả", "hai vạn người" ->
  "20000|người", "khoảng 1.200 khán giả" -> "1200|khoảng khán giả".
  Any other unit: NUMBER exactly as written: "2,5 km" -> "2,5|km", "1.500 tấn" -> "1.500|tấn".
- A name holding a number (a division, a hill, a road) is not a quantity."""

# --label kg: when and where the action of a fact took place, as two fields of the
# fact (qualifiers of the relation), "X" when the sentence does not say.
QUALIFIER_RULE = """- time, location = when and where the action of the relation took place, if the sentence says so; else "X".
  "Đêm 3/8/1492, Colombo rời cảng Palos" -> ("Colombo", "left", "cảng Palos", time
  "1492-08-03-X:X X NIGHT X"); "Mozart biểu diễn cho hoàng đế ở Viên" -> ("Mozart", "performed for", "hoàng đế",
  location "Viên").
  Test: if the fact is still complete without the date or place, it is time / location; if not ("born on", "took
  place on", "stationed at", "captured" a place), it is the object and time / location are "X".
- An event without a name of its own (an attack, a clash) is the relation, with its time and location; type
  EVENT only for an event with a name of its own (a named battle, campaign or offensive)."""

FORM_RULES = QUALIFIER_RULE + "\n" + DATE_RULE + QUANTITY_RULE      # --label kg extraction (facts, split, joint)

# --label llm only: its fact pairs of an edit keep a value and a time.
VALUE_RULES = DATE_RULE + """
- value = the object in a fixed form when it is a duration or a number, else null:
  duration in ISO 8601 (e.g. "P3M", "P45D", "PT2H"); number as plain digits (e.g. "1500", "2.5").
  null for dates (the object is already in its fixed form), names and other text, also when a name contains a number.
- time = when the claim holds, in the same date form YYYY-MM-DD-hh:mm, or null."""

FACT_JSON = '''{{"subject": "...", "subject_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "relation": "English verb phrase", "object": "...", "object_type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "time": "... or X", "location": "... or X"}}'''

# The field rules shared by every fact extraction prompt ({types}: type_definitions(short=True)).
FIELD_RULES = """- relation is ALWAYS in English, even when the text is not: a short verb phrase that keeps the exact meaning
  (a negation, a modality or a direction stays in it). "tấn công" -> "attacked", "chịu thương vong" -> "suffered
  casualties", "không thể chiếm" -> "could not capture", "do ... chỉ huy" -> "commanded by". Never in the text's
  language.
- subject_type, object_type = what each entity is: type T when a T_CONFLICT would alter it.
{types}
  OTHER = anything else.
- subject = the entity or event the detail is about, named fully (not "the event"); object = the detail itself.
  Both in the text's language, names copied as written; dates and quantities in the fixed forms below.
- subject and object are entities (a name or noun phrase), never an action, goal or clause: its verb goes into the
  relation, what it acts on is the object, one fact per action. "Hãng tàu tuyên bố chở 1.200 khách" ->
  ("Hãng tàu", "claimed to carry", "1200|khách"); "Việc nhà vua mở Hội chợ Mùa xuân" -> ("nhà vua", "opened",
  "Hội chợ Mùa xuân"). The object never repeats the relation. A state with no other entity ("cây cầu sụp đổ"):
  relation "had outcome", object "sụp đổ", type OTHER."""

EXTRACT_PROMPT = """You extract atomic factual claims from one unit of the Wikipedia article "{title}" (section "{section}"). The unit is a {kind}.

Return only JSON of the form:
{{"facts": [""" + FACT_JSON + """]}}

Rules:
- One fact per checkable detail: subject -- relation -> object.
""" + FIELD_RULES + """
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


def type_definitions(short: bool = False) -> str:
    """The conflict categories of the taxonomy, as fact types. ``short`` (fact
    extraction, which sees one revision): each definition up to its comparison
    clause ("... in the current revision so that it contradicts ..."), the rest
    of the taxonomy text unchanged."""
    from common.labels import CONFLICT_TYPES, label_definitions
    defs = label_definitions()
    cut = (lambda d: d.split(" in the current revision")[0].rstrip(" .")) if short else (lambda d: d)
    return "\n".join(f"  {t} = {cut(defs[t + '_CONFLICT'])}" for t in CONFLICT_TYPES)


# ---- --label kg: yes/no meaning checks of the graph diff (kgc/graphdiff.py) ----
# The small LM only answers yes or no about two statements; the label comes from the graph.

# The yes/no questions give the SLM the sentences, not only the names: code finds
# the changed sentence each fact was extracted from (the LM writes no evidence).
NONE_TEXT = "(not found)"
DELETED_TEXT = "(the sentence was deleted)"
MEANING_REMINDER = ("A different number, date, place or person is a different meaning, "
                    "even when only one digit or one name differs; the same number written another way "
                    "or a synonym is the same meaning.")

SAME_ENTITY_PROMPT = """Two revisions of the section "{section}" of the Wikipedia article "{title}" name an entity.

ORIGINAL sentence: "{old_text}"
ORIGINAL name: "{old}"
REVISED sentence: "{new_text}"
REVISED name: "{new}"

Do the two names refer to the same entity, only worded differently (an added or dropped word, a synonym, a short or a full form)? """ + MEANING_REMINDER + """ Answer only yes or no."""

# A place compared with a place (a LOCATION put in another's place, or the
# location of the same fact): one place inside the other is compatible.
SAME_PLACE_PROMPT = """Two revisions of the section "{section}" of the Wikipedia article "{title}" name a place.

ORIGINAL sentence: "{old_text}"
ORIGINAL place: "{old}"
REVISED sentence: "{new_text}"
REVISED place: "{new}"

Do the two names refer to the same place (worded differently, or one place inside the other, such as a town and its province)? A different place is a different meaning, even when only one name differs. Answer only yes or no."""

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


# ---- --label kg --decide facts (default): fact pairs of the two graphs (kgc/factdiff.py) ----
# The SLM sees facts of the two graphs only, never a sentence of the sections.
FACT_FILTER_PROMPT = """Two knowledge graphs describe two revisions of one passage. The facts were extracted automatically from two revisions of the same passage, so the same information often appears in other words, in another language, split or merged, or more or less detailed.

For each numbered item, compare the OLD fact with the closest NEW facts.
A = the same information: reworded, a synonym, a short or full name, a number or date written another way, more or less detail
B = contradiction: a NEW fact is about the same thing but has a different person, place, date, number or an opposite action in the place of the OLD one
C = the NEW facts are about something else

{items}

Answer one line per item: the item number and A, B or C. Nothing else."""

FACT_FILTER_ITEM = """Item {n}
OLD: {old}
{new}"""

FACT_CONFIRM_PROMPT = """Two knowledge graphs were extracted from two revisions of one passage. The extraction words the same information differently, so most differences are not real.

OLD fact: {old}
NEW fact: {new}
Other NEW facts near it:
{near}

Did the revision change what the OLD fact says?
A = no: some NEW fact says the same thing in other words, or with more or less detail
B = yes: a NEW fact is the same statement with one element replaced by a different one (another person or side, place, date, number, or the opposite action), so the two cannot both be true
C = the NEW facts are other statements, both can be true
Answer only A, B or C."""

FACT_KIND_PROMPT = """The revision of a passage changed this fact:
OLD: {old}
NEW: {new}
What kind of element was replaced?
A = a person, group, army or country acting
B = a place
C = a date or a period
D = a number or an amount
E = the action, the event or its outcome
Answer only A, B, C, D or E."""


# ---- --label kg: confirmation of each finding of the graph rules (kgc/confirm.py) ----
# The graph says where and which label; the SLM only answers A / B / C for that detail.
CONFIRM_PROMPT = """An editor revised a passage of a Wikipedia article.

ORIGINAL: "{old_text}"
REVISED: "{new_text}"

An automatic comparison suspects this change, and it is often wrong:
{change}

Read both passages. What happened to this detail of the ORIGINAL?
A = the same: reworded, reordered, a synonym, a short or full name, a number or date written another way, or detail added
B = contradicted: the REVISED puts a different person, place, date, number or an opposite action where the ORIGINAL had this one
C = lost: the REVISED does not say it any more, in any wording
Answer only A, B or C."""


# ---- --label kg, --edit-scope joint (default): one call extracts both sides of an edit ----
# The old KGC fact rules, applied to the ORIGINAL and the REVISED changed sentences
# in the same answer, so that the two small graphs name the same things the same
# way. The LM does not compare or label: it lists what each text states.

JOINT_EXTRACT_PROMPT = """You extract atomic factual claims from an edit of the Wikipedia article "{title}" (section "{section}"). The same passage is given twice: as it was (ORIGINAL) and as it is now (REVISED). Only the sentences that differ are given.

Return only JSON of the form:
{{"old": [facts of ORIGINAL], "new": [facts of REVISED]}}
with each fact """ + FACT_JSON + """

Rules:
- List the facts of each text on its own side, every checkable detail, also the details the two texts share. Do not compare the texts and do not leave out a fact because the other side states it too.
- Consistent names: when both texts refer to the same entity or event, write its subject / object name identically on both sides (its fullest form). When both texts state a relation with the same meaning, write the same English relation on both sides. Everything a text states differently is kept as that text states it.
- One fact per checkable detail: subject -- relation -> object. CONTEXT sentences only help to understand the passage: no facts from them.
""" + FIELD_RULES + """
{date_rule}
- Ignore citation markers such as [^3].
- A side that is "(none)" has no facts: [].

{changes}
"""

# --edit-scope split (default): each side of an edit in its own call. The call sees
# one text only (its changed sentences and its own context): nothing
# of the other revision can leak into its facts.
SIDE_EXTRACT_PROMPT = """You extract atomic factual claims from passages of the Wikipedia article "{title}" (section "{section}").

Return only JSON of the form:
{{"facts": [""" + FACT_JSON + """]}}

Rules:
- Every checkable detail of the TEXT of each passage, one fact each: subject -- relation -> object. CONTEXT sentences only help to understand the passage: no facts from them.
""" + FIELD_RULES + """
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
