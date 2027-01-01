"""Questions of the graph rules (--decide rules, ablation): yes/no checks (graphdiff.py) and the confirmation of each finding (confirm.py)."""

# ---- --label kg: yes/no meaning checks of the graph diff (kgc/ablations/rules/graphdiff.py) ----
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


# ---- --label kg: confirmation of each finding of the graph rules (kgc/ablations/rules/confirm.py) ----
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
