"""Questions of the decision step (--decide facts, default): fact pairs of the two graphs (kgc/decision/factdiff.py)."""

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
