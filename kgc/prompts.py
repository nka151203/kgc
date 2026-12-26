"""Prompts used by KGC (fact extraction and pair verification)."""

FACT_TYPES = ("TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT", "OTHER")

EXTRACT_PROMPT = """You extract atomic factual claims from one unit of the Wikipedia article "{title}" (section "{section}"). The unit is a {kind}.

Return only JSON of the form:
{{"facts": [{{"subject": "...", "relation": "...", "object": "...", "type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "time": "... or null", "evidence": "..."}}]}}

Rules:
- One fact per checkable detail. Types:
  TIME = a date, year, month, period or duration of something;
  PERSON = who did something: a person, commander, leader, unit or faction;
  LOCATION = where something happened or was located;
  QUANTITY = a number: troops, casualties, counts, percentages, sizes;
  EVENT = what happened: an action, cause, objective or outcome (e.g. who won);
  OTHER = anything else.
- subject = the entity or event the detail is about (name it fully, e.g. "Chiến dịch Đường 9 – Khe Sanh", not "chiến dịch").
- object = the detail itself. Copy names, numbers and dates exactly as written. Keep the unit's language.
- time = when the claim holds, if the unit says so; otherwise null.
- evidence = the shortest sentence or clause of the unit that states the fact, copied verbatim.
- Ignore citation markers such as [^3].

Unit:
\"\"\"
{text}
\"\"\"
"""

VERIFY_PROMPT = """Below are pairs of statements taken from different places of the same Wikipedia article "{title}". Each pair was retrieved because both statements are about the same entity or event and give different values.

For each pair decide whether the two statements are CONTRADICTORY: they make incompatible claims about the same thing (same event or entity, same attribute, same time frame). These are NOT contradictions: different events or time periods, one value being more specific or a part of the other, approximate vs exact values, or different but compatible details.

If contradictory, give:
- "type": TIME (dates/durations), PERSON (who did it), LOCATION (where), QUANTITY (numbers) or EVENT (what happened / outcome / cause);
- "suspect": "A" or "B" = the statement more likely to be the erroneous one (for example because it disagrees with the rest of the article as far as you can tell from the pair), or "unknown".

Return only JSON of the form:
{{"results": [{{"id": 1, "contradiction": true, "type": "TIME", "suspect": "A", "reason": "..."}}]}}
with one entry per pair id.

{pairs}
"""

PAIR_TEMPLATE = """Pair {id}:
A (section "{sec_a}"): {ev_a}
   fact: {s_a} | {r_a} | {o_a}
B (section "{sec_b}"): {ev_b}
   fact: {s_b} | {r_b} | {o_b}
"""
