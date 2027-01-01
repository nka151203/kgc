"""
Hyperparameters of KGC (kgc/run.py): one place to tune them.

Precedence: a command-line flag > the file given with --config > this file.
To try a setting, copy this file, edit the copy and run
    python CDC/kgc/run.py --config my_config.py
Only the names written in the copy change; the others keep the values below.
metrics.json records every value used (run.params) and the config file.

None of these values is fitted on the HKGC gold labels.
The WikiSTAR linker thresholds (--title-threshold, --content-threshold,
--lookback) are not here: they are WikiSTAR's own and must stay equal for
every method, so that all of them classify the same section pairs.
"""

# ---- run ----
WORKERS = 4                  # parallel LLM requests

# ---- extraction ----
EXTRACT = "facts"            # "facts" (old KGC fact JSON) or "records" (MiniRAG records, ablation)
EDIT_SCOPE = "split"         # "split": one call per side of an edit, its changed sentences with its own context
                             # sentences (no leak between the two revisions);
                             # "joint": one call sees both sides; "section": two calls, whole old / new section;
                             # "hunks": two calls, changed sentences without context (ablations)
ATOMIC_FACTS = True          # split: each request in two calls (ATOM, arXiv 2510.22590): the passages -> short
                             # self-contained atomic statements -> facts of all of them in one call; False = one
                             # call, passages -> facts (ablation). Years are still grounded in the passages
CONTEXT_SENTENCES = 1        # split / joint: unchanged sentences shown around each change, as context (no facts)
CHUNK_TOKENS = 1200          # MiniRAG chunk size (tiktoken gpt-4o tokens); split / joint: old + new text of
                             # one group of changes
CHUNK_OVERLAP = 100          # MiniRAG chunk overlap (tokens)
MAX_TOKENS = 8192            # cap on each extraction answer (0 = server default)
EXTRACT_TEMPERATURE = 0.0    # temperature of each extraction request (greedy: the same text gives the same
                             # facts); None = not sent, the server's default

# ---- deciding the labels from the two graphs ----
DECIDE = "facts"             # "facts": fact pairs of the two graphs only, no sentence (kgc/decision/factdiff.py);
                             # "rules": the graph rules with yes/no questions and CONFIRM (kgc/ablations/rules/graphdiff.py, ablation)
FACT_PAIR_MIN_COS = 0.6      # facts: a revised fact is a candidate of an original fact at or above this cosine
FACT_TOP_K = 3               # facts: candidates per original fact (closest first; the closest is compared slot by slot)
FACT_REPLACED_COS = 0.8      # facts: a different slot (not the relation) is REPLACED when its values contradict
                             # or its two names have a cosine below this
FACT_DIRECT_COS = 0.85       # facts: a pair above this cosine with one replaced slot whose values contradict is
                             # confirmed even without a B of the filter
FACT_BATCH = 8               # facts: pairs of one section per filter question
FACT_CONTEXT = 6             # facts: other nearby revised facts shown in the confirmation question
CHECK_RETRY_NOTE = "\n\nReply with the letter only."        # appended when an answer had no readable letter
CHECK_RETRY_NOTE_BATCH = "\n\nReply with one line per item: the item number, a space and the letter."

# ---- --decide rules (ablation): confirmation and paraphrase gate ----
CONFIRM = True               # after the graph rules: every finding with a label (not a lost citation) is shown to
                             # the SLM with its sentences, one multiple-choice question (A same / B contradicted /
                             # C lost); only B keeps it (kgc/ablations/rules/confirm.py). No finding left -> PARAPHRASE
PARAPHRASE_GATE = False      # ablation (replaced by CONFIRM): True = a section the gate finds a paraphrase gets
                             # PARAPHRASE and no conflict rule is asked. The two graphs only (no text, no SLM),
                             # names matched with NODE_ASK_THRESHOLD (cosine) and NODE_FUZZY_THRESHOLD (fuzzy) below
PARAPHRASE_TAU = 0.8         # S = share of original typed nodes matched * (no value changed) >= this -> PARAPHRASE.
                             # Fixed, not tuned on the gold labels (the AUC of S is reported, it does not depend on it)

# ---- graph diff (kgc/ablations/rules/graphdiff.py) ----
NODE_ASK_THRESHOLD = 0.75    # graph alignment: an original-only and a revised-only node whose names have an
                             # embedding cosine above this -> one yes/no SLM question ("same entity?")
NODE_FUZZY_THRESHOLD = 0.5   # ... and whose normalized names (canon_name) also have a character fuzzy score
                             # (difflib ratio, 0-1) above this: a high cosine alone pairs different entities of the
                             # same kind ("Hải Phòng" / "Đông Hà": cosine 0.82, fuzzy 0.25)
NODE_ASK_TOP_K = 2           # at most this many candidates (best cosine first) asked per original-only node
EDGE_MERGE_THRESHOLD = 0.95   # statements between two nodes merge above this relation cosine;
                             # also the "same relation" bar of a substitution
EDGE_ASK_THRESHOLD = 0.5      # an original statement left apart (in a changed sentence) and its closest revised
                             # one above this cosine: one yes/no SLM question ("can both be true?"), only "no" ->
                             # EVENT_CONFLICT; at or below it: unrelated statements, no question, no label
CHECK_MAX_TOKENS = 16        # cap on each yes/no answer (0 = server default)
CHECK_TEMPERATURE = 0.0      # temperature of each yes/no question (greedy: the same question gives the same
                             # answer); None = not sent, the server's default
NO_EMBED = False             # True: no embeddings in the graphs (relations equal only after normalization)

# ---- --label llm (ablation: the LLM classifies) ----
CONTEXT = "full"             # the article's KG from every unit of v0, its tables only, or none
ALIAS_THRESHOLD = 0.9        # embedding cosine to merge entity aliases in the article KG
TOP_K = 3                    # related KG facts shown per claim
MAX_CANDIDATES = 12          # claims sent to the verifier per paragraph
SIM_THRESHOLD = 0.5          # minimum similarity of a related KG fact
