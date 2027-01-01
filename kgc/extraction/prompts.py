"""Prompts of the extraction step (KGC --label kg): fact JSON rules, split / atomic / joint requests."""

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
# a field of its own. Code reads it (kgc/graph/values.py quantity_form).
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


def type_definitions(short: bool = False) -> str:
    """The conflict categories of the taxonomy, as fact types. ``short`` (fact
    extraction, which sees one revision): each definition up to its comparison
    clause ("... in the current revision so that it contradicts ..."), the rest
    of the taxonomy text unchanged."""
    from common.labels import CONFLICT_TYPES, label_definitions
    defs = label_definitions()
    cut = (lambda d: d.split(" in the current revision")[0].rstrip(" .")) if short else (lambda d: d)
    return "\n".join(f"  {t} = {cut(defs[t + '_CONFLICT'])}" for t in CONFLICT_TYPES)


# ---- --label kg, --edit-scope joint (ablation): one call extracts both sides of an edit ----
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

# --atomic-facts (default, split only): ATOM's two steps (Lairgi et al., EACL 2026
# Findings, arXiv 2510.22590; github.com/AuvaLab/itext2kg, itext2kg/atom). Step 1
# rewrites the TEXT of each passage as short atomic statements; step 2 turns all the
# statements of one request into facts, in one call (ATOM makes one call per
# statement). Unlike ATOM, no date is completed: a date stays as the text writes it.
ATOMIC_PROMPT = """You split passages of the Wikipedia article "{title}" (section "{section}") into atomic statements.

Return only JSON of the form:
{{"statements": ["...", "..."]}}

Rules:
- Every piece of information in the TEXT of each passage, one statement each. CONTEXT sentences only help to understand the passage: no statements from them.
- Atomic: one short sentence = one subject, one action or property, one object; a sentence with two actions, two
  objects or two dates becomes two statements. No information is repeated across statements.
- Self-contained: every pronoun or vague reference ("he", "they", "the city", "ông", "họ", "quân này") is replaced
  by the full name it stands for, from the passage or its context.
- Faithful: in the text's language, names, numbers and dates copied as written; a negation ("không", "chưa"), a
  modality ("có thể", "định") or a source ("theo ...") stays in the statement. Nothing the text does not say: no
  year, place or name taken from elsewhere, and a date without its year stays without it.
- Ignore citation markers such as [^3].

Example
TEXT: "Đầu năm 1610, Galileo công bố Sidereus Nuncius tại Venezia. Trong sách, ông mô tả bốn vệ tinh của Sao Mộc,
được ông quan sát từ ngày 7 tháng 1, nhưng không giải thích được các vành của Sao Thổ."
-> {{"statements": ["Galileo công bố Sidereus Nuncius tại Venezia vào đầu năm 1610.",
"Galileo mô tả bốn vệ tinh của Sao Mộc trong Sidereus Nuncius.",
"Galileo quan sát bốn vệ tinh của Sao Mộc từ ngày 7 tháng 1.",
"Galileo không giải thích được các vành của Sao Thổ."]}}

{passages}
"""

# --atomic-facts step 2: the statements of one request (step 1's answer) -> facts.
ATOMIC_TUPLE_PROMPT = """You extract atomic factual claims from statements of the Wikipedia article "{title}" (section "{section}"). Each statement is one piece of information, already self-contained.

Return only JSON of the form:
{{"facts": [""" + FACT_JSON + """]}}

Rules:
- Every statement gives one fact (two only when it holds two details): subject -- relation -> object. Nothing that the
  statements do not say.
""" + FIELD_RULES + """
{date_rule}

Statements:
{statements}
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
