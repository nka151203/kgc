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

# ---- setting A: v0 vs vk, starting from the sentence diff (common/diff.py) ----

PAIR_EXTRACT_PROMPT = """You compare two revisions of one paragraph of the Wikipedia article "{title}" (section "{section}"). Only the sentences that differ are shown, with the words that changed.

List the factual claims that the change touches, as aligned pairs: the claim in the ORIGINAL text and the claim about the same detail in the REVISED text.

Return only JSON of the form:
{{"pairs": [{{"type": "TIME|PERSON|LOCATION|QUANTITY|EVENT|OTHER", "old": {{"subject": "...", "relation": "...", "object": "...", "time": "... or null"}}, "new": {{"subject": "...", "relation": "...", "object": "...", "time": "... or null"}}}}]}}

Rules:
- One pair per checkable detail that differs between the two texts: a date, a person or faction, a place, a number, an action / cause / objective / outcome, or a citation marker. Skip details stated identically in both.
- "old": null when the detail exists only in the revised text; "new": null when the revised text no longer states it.
- Copy names, numbers and dates exactly as written, without the change markers. Write the parts that did not change identically on both sides.
- subject = the entity or event the detail is about, named fully; relation = how they relate; object = the detail itself; time = when the claim holds, if the text says so, else null.
- A removed citation marker [^N] is a detail: subject = the claim it supports, relation = "cited by", object = the marker.
- Types: TIME = date / period / duration; PERSON = who did it (person, commander, unit, faction); LOCATION = where; QUANTITY = a number; EVENT = what happened, cause, objective or outcome; OTHER = anything else.

{hunks}
"""

VERIFY_A_PROMPT = """An editor revised one paragraph of the Wikipedia article "{title}" (section "{section}"). The changed sentences are shown first (ORIGINAL vs REVISED). Then come the claims that differ between the two texts, each with related facts that the article's knowledge graph holds elsewhere in the article (other paragraphs, infobox and tables of the original revision).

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

A_CLAIM_TEMPLATE = """Claim {id} ({type}; {kind}):
   original: {old}
   revised:  {new}
   differs in: {fields}
   related facts elsewhere in the article:
{context}
"""
