"""
The KGC method (--label kg): the small LM only extracts and answers short questions;
every label comes from the two small graphs of each changed section.

  1. sections   WikiSTAR fetch + FlexibleRevisionLinker (common/sections.py) -> section
                pairs; sentence diff (common/diff.py), no hunk -> NO_CHANGE
  2. extraction kgc/extraction/: the changed sentences of each side, one request per side
                and group of hunks (--edit-scope split), atomic statements -> facts
                (--atomic-facts); years the passage does not state are dropped
  3. graphs     kgc/graph/: G_old, G_new (EntityGraph), citation markers as nodes
  4. decision   kgc/decision/factdiff.py (--decide facts): fact pairs of the two graphs,
                filter / confirm / kind questions on facts only, never a sentence.
                Ablations: kgc/ablations/rules/ (--decide rules, --confirm, --paraphrase-gate)
  5. labels     one label per section (kgc/decision/labels.py), projected to paragraphs
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

from common.evaluate import evaluate, gold_units
from common.llm import ChatLLM, Embedder, embedding_configured
from common.sections import NO_CHANGE, paragraph_section, project_to_paragraphs, section_pairs
from common.diff import hunks
from kgc.decision.labels import section_labels
from kgc.evaluate import graph_diagnostics, print_report
from kgc.util import CITATION, CachedEmbedder, run_pool


def run_graph(args, annotations, doc_keys, titles, out_dir):
    """--label kg (default): the (small) LM extracts two small graphs per changed
    section and answers yes/no questions; labels come from the graph diff."""
    from kgc.ablations.rules.graphdiff import SectionDiff, parse_yes_no
    from kgc.extraction.chunking import chunking_by_token_size
    from kgc.graph.entity_graph import EntityGraph
    joint = args.edit_scope == "joint"
    if args.edit_scope in ("joint", "split"):
        if args.extract != "facts":
            sys.exit(f"--edit-scope {args.edit_scope} extracts facts only (--extract facts)")
        from kgc.extraction import edit as J
    if args.extract == "facts":
        from kgc.extraction.facts import build_prompt, parse_response
    else:
        from kgc.ablations.records import build_prompt, parse_records

        def parse_response(text, source=None):
            return (*parse_records(text), False)

    embedder = CachedEmbedder(Embedder()) if embedding_configured() else None
    kg_embed = None if args.no_embed else embedder

    # ---- 1. WikiSTAR fetch + linking -> section pairs; sentence diff ----
    units, sections = section_pairs(args.data, doc_keys, args.versions, embedder, args.title_threshold,
                                    args.content_threshold, args.lookback, args.linker)
    for u in units:
        u["hunks"] = hunks(u["old"], u["new"]) if u["old"] is not None else []
    with_hunks = [u for u in units if u["hunks"]]
    match_types = dict(Counter(u["match_type"] for u in units))

    # ---- 2. extraction requests: the changed text on each side of each edit, MiniRAG chunking ----
    prompts: dict[str, object] = {}
    sources: dict[str, object] = {}       # prompt -> the passage(s) it shows: years they do not state are dropped
    if args.atomic_facts and args.edit_scope != "split":
        print(f"[prep] --atomic-facts applies to --edit-scope split only: off for {args.edit_scope}")
        args.atomic_facts = False
    atomic_of: dict[str, tuple] = {}      # split prompt -> (step-1 prompt, title, section, key, side)

    def chunk_prompts(d, section, text):
        out = []
        for c in chunking_by_token_size(text, args.chunk_overlap, args.chunk_tokens):
            p = build_prompt(titles[d], section, c["content"])
            sources[p] = c["content"]
            out.append(p)
        return out

    for u in with_hunks if joint else []:
        # one call per group of changes: ORIGINAL and REVISED changed sentences together
        d, v, _ = u["key"]
        groups = J.group_changes(J.changes(u["old"], u["new"], args.context_sentences), args.chunk_tokens,
                                 args.chunk_overlap)
        u["joint_prompts"] = [J.build_prompt(titles[d], u["section"], g) for g in groups]
        u["joint_origins"] = [J.group_origin(g) for g in groups]
        for p, g in zip(u["joint_prompts"], groups):
            sources[p] = J.joint_sources(g)
        for p in u["joint_prompts"]:
            prompts.setdefault(p, None)
    for u in [] if joint else with_hunks:
        d, v, _ = u["key"]
        if args.edit_scope == "split":
            # the same groups of changes as joint, but one call per side: each sees its own revision only
            groups = J.group_changes(J.changes(u["old"], u["new"], args.context_sentences), args.chunk_tokens,
                                     args.chunk_overlap)
        for side, rev in (("old", "v0"), ("new", v)):
            sec = u["old_section"] if side == "old" else u["section"]
            if args.edit_scope == "split":
                built = [(J.build_side_prompt(titles[d], sec, g, side), J.group_origin(g, side)) for g in groups]
                for (p, _), g in zip(built, groups):
                    if p:
                        sources[p] = J.side_source(g, side)
                        if args.atomic_facts:
                            atomic_of[p] = (J.build_atomic_prompt(titles[d], sec, g, side), titles[d], sec,
                                            u["key"], side)
                ps = [p for p, _ in built if p]
                u[f"{side}_parts"] = [(sec, ps)] if ps else []
                u[f"{side}_origins"] = [o for p, o in built if p]
                for p in ps:
                    prompts.setdefault(p, None)
                continue
            if args.edit_scope == "section":
                text = u[side] or ""
            else:                                # ablation: only the changed sentences
                text = "\n".join(h[side] for h in u["hunks"] if h[side])
            u[f"{side}_parts"] = [(sec, chunk_prompts(d, sec, text))] if text.strip() else []
            for _, ps in u[f"{side}_parts"]:
                for p in ps:
                    prompts.setdefault(p, None)
    if joint:
        n_rows = sum(len(u["joint_prompts"]) for u in with_hunks)
        scope = (f"joint extraction of the changed sentences of both sides, {args.context_sentences} context "
                 f"sentence(s) around each change, at most {args.chunk_tokens} tokens of text per call")
    else:
        n_rows = sum(len(ps) for u in with_hunks for side in ("old", "new") for _, ps in u[f"{side}_parts"])
        scope = (f"edit graphs from the {'section' if args.edit_scope == 'section' else 'changed sentences'}"
                 f"{f', one call per side, {args.context_sentences} context sentence(s) of its own side' if args.edit_scope == 'split' else ''}"
                 f", {args.chunk_tokens}-token chunks (overlap {args.chunk_overlap})"
                 + (", atomic statements first (2 calls per request)" if args.atomic_facts else ""))
    print(f"[prep] {len(units)} changed sections (match types {match_types}), {len(with_hunks)} with hunks; "
          f"--edit-scope {args.edit_scope}: {scope}; {n_rows} extraction requests from scratch, {len(prompts)} after "
          f"dedupe{f' ({2 * len(prompts)} calls at most)' if args.atomic_facts else ''}; yes/no checks are known only after extraction")
    if args.dry_run:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for u in with_hunks if joint else []:
                for i, p in enumerate(u["joint_prompts"]):
                    f.write(json.dumps({"step": "edit_joint", "key": u["key"], "part": u["section"], "chunk": i,
                                        "prompt": p}, ensure_ascii=False) + "\n")
            for u in [] if joint else with_hunks:
                for side in ("old", "new"):
                    for title, ps in u[f"{side}_parts"]:
                        for i, p in enumerate(ps):
                            f.write(json.dumps({"step": f"edit_{side}" + ("_atomic" if p in atomic_of else ""),
                                                "key": u["key"], "part": title, "chunk": i,
                                                "prompt": atomic_of[p][0] if p in atomic_of else p},
                                               ensure_ascii=False) + "\n")
        print(f"[dry-run] {len(prompts)} extraction requests ({n_rows} from scratch). "
              f"Prompts: {out_dir / 'prompts.jsonl'}")
        return

    llm = ChatLLM(out_dir / "llm_cache.jsonl")       # one cache per model, shared by every configuration
    run_dir = out_dir / ("kg"
                         + {"section": "", "hunks": "_hunks", "joint": "_joint", "split": "_split"}[args.edit_scope]
                         + ("" if args.extract == "facts" else "_records")
                         + ("_atomic" if args.atomic_facts else "")
                         + ("" if args.single_label else "_multi"))
    run_dir.mkdir(parents=True, exist_ok=True)
    keys = list(prompts)
    params = {"max_tokens": args.max_tokens} if args.max_tokens else {}
    if args.extract_temperature is not None:
        params["temperature"] = args.extract_temperature
    statements: dict[str, tuple] = {}     # split prompt -> (its atomic statements, step 1 at max_tokens)

    def extract(prompt):
        """One request; --atomic-facts: step 1 (statements) then step 2 (facts of all statements)."""
        if prompt not in atomic_of:
            return llm.complete(prompt, **params)
        p1, title, sec, _, _ = atomic_of[prompt]
        r1 = llm.complete(p1, **params)
        st = J.parse_statements(r1[0])
        statements[prompt] = (st, bool(args.max_tokens and r1[1]
                                       and (r1[1].get("completion_tokens") or 0) >= args.max_tokens))
        if not st:
            return '{"facts": []}', None
        return llm.complete(J.build_tuple_prompt(title, sec, st), **params)

    raw = run_pool(extract, keys, args.workers, "extract")
    if atomic_of:
        with (run_dir / "atomic_statements.jsonl").open("w", encoding="utf-8") as f:
            for p, (p1, _, sec, key, side) in atomic_of.items():
                f.write(json.dumps({"key": key, "side": side, "section": sec, "passage": sources.get(p),
                                    "statements": statements.get(p, ([], False))[0]}, ensure_ascii=False) + "\n")
    n_request_fail = n_empty = n_salvaged = n_capped = 0
    from kgc.extraction.facts import YEAR_STATS
    YEAR_STATS.clear()
    for k, res in zip(keys, raw):
        if isinstance(res, Exception):
            n_request_fail += 1
            prompts[k] = ([], [], [], []) if joint else ([], [])
        else:
            if joint:
                *parsed, salvaged = J.parse_response(res[0], sources.get(k))
                prompts[k] = tuple(parsed)
                ents = parsed[0] + parsed[2]
                n_empty += not any(parsed)
            else:
                ents, rels, salvaged = parse_response(res[0], sources.get(k))
                prompts[k] = (ents, rels)
                n_empty += not (ents or rels)
            n_salvaged += salvaged and bool(ents)
            n_capped += bool(args.max_tokens and res[1] and (res[1].get("completion_tokens") or 0) >= args.max_tokens)

    # ---- 3. two small graphs per edit: a node is its normalized name; citation markers as nodes ----
    graphs_of, diffs, fdiffs = {}, {}, {}
    for u in with_hunks:
        graphs = []
        for i, side in enumerate(("old", "new")):
            g = EntityGraph()
            if joint:
                title = u["old_section"] if side == "old" else u["section"]
                for p, o in zip(u["joint_prompts"], u["joint_origins"]):
                    g.add(*prompts[p][2 * i:2 * i + 2], section=title, origin=o)
            else:
                # where the facts come from (hunk indexes): split -> the prompt's group;
                # hunks -> every hunk (one text of all changed sentences); section -> unknown
                origins = u.get(f"{side}_origins")
                every = frozenset(range(len(u["hunks"]))) if args.edit_scope == "hunks" else None
                for title, ps in u[f"{side}_parts"]:
                    for j, p in enumerate(ps):
                        g.add(*prompts[p], section=title, origin=origins[j] if origins else every)
            graphs.append(g)
        # citation nodes: the original's from its changed sentences, the revision's from its whole section
        for i, h in enumerate(u["hunks"]):
            for m in CITATION.findall(h["old"]):
                graphs[0].citations.setdefault(m, set()).add(i)
        graphs[1].citations = {m: set() for m in CITATION.findall(u["new"] or "")}
        graphs_of[u["key"]] = tuple(graphs)
        if args.decide == "rules":
            diffs[u["key"]] = SectionDiff(*graphs, u["old_section"], u["section"], u["hunks"], u["new"], kg_embed,
                                          edge_merge_threshold=args.edge_merge_threshold,
                                          edge_ask_threshold=args.edge_ask_threshold,
                                          node_ask_threshold=args.node_ask_threshold,
                                          node_ask_top_k=args.node_ask_top_k,
                                          node_fuzzy_threshold=args.node_fuzzy_threshold)

    # ---- 4. questions to the SLM ----
    check_params = {"max_tokens": args.check_max_tokens} if args.check_max_tokens else {}
    if args.check_temperature is not None:
        check_params["temperature"] = args.check_temperature
    n_check_fail = 0

    def ask(jobs, label, parse=parse_yes_no, max_tokens=None):
        nonlocal n_check_fail
        flat = [(k, i, p) for k, ps in jobs.items() for i, p in enumerate(ps)]
        cp = {**check_params, **({"max_tokens": max_tokens} if max_tokens and args.check_max_tokens else {})}
        res = run_pool(lambda job: llm.complete(job[2], **cp), flat, args.workers, label) if flat else []
        answers = {k: [None] * len(ps) for k, ps in jobs.items()}
        for (k, i, _), r in zip(flat, res):
            if isinstance(r, Exception):
                n_check_fail += 1
            else:
                answers[k][i] = parse(r[0])
        return answers

    titles_of = {u["key"]: titles[u["key"][0]] for u in with_hunks}

    # ---- 4a. paraphrase gate (ablation; kgc/ablations/rules/paraphrase.py: the two graphs only, no SLM) ----
    gate = {}
    if args.paraphrase_gate:
        from kgc.ablations.rules.paraphrase import ParaphraseCheck
        gate = {k: ParaphraseCheck(*gs, kg_embed, tau=args.paraphrase_tau, cos_threshold=args.node_ask_threshold,
                                   fuzzy_threshold=args.node_fuzzy_threshold)
                for k, gs in graphs_of.items()}
    decided = [k for k in graphs_of if k not in gate or not gate[k].is_paraphrase]
    found, confirm_counts = {}, Counter()

    if args.decide == "facts":
        # ---- 4b. fact pairs of the two graphs (kgc/decision/factdiff.py): no sentence is shown to the SLM ----
        from kgc.decision.factdiff import FactDiff, parse_items, parse_letter
        hunks_of = {u["key"]: u["hunks"] for u in with_hunks}
        fdiffs = {k: FactDiff(*graphs_of[k], kg_embed, hunks=hunks_of[k], min_cos=args.fact_pair_min_cos,
                              top_k=args.fact_top_k, replaced_cos=args.fact_replaced_cos,
                              direct_cos=args.fact_direct_cos, context=args.fact_context, batch=args.fact_batch)
                  for k in decided}
        batch_tokens = 8 * args.fact_batch + 16          # one short line per item

        def stage(prompts_of, set_answers, label, parse, max_tokens=None):
            for retry in (False, True):                  # an unreadable answer is asked once more
                ans = ask({k: prompts_of(fd, retry) for k, fd in fdiffs.items()}, label + (" (retry)" if retry else ""),
                          parse=parse, max_tokens=max_tokens)
                for k, fd in fdiffs.items():
                    set_answers(fd, ans[k])
        stage(lambda fd, r: fd.filter_prompts(r), lambda fd, a: fd.set_filter_answers(a), "fact filter",
              parse_items, batch_tokens)
        stage(lambda fd, r: fd.confirm_prompts(r), lambda fd, a: fd.set_confirm_answers(a), "fact confirm",
              parse_letter)
        stage(lambda fd, r: fd.kind_prompts(r), lambda fd, a: fd.set_kind_answers(a), "fact kind",
              lambda t: parse_letter(t, "ABCDE"))
        found = {k: fd.findings() for k, fd in fdiffs.items()}
    else:
        ruled = {k: diffs[k] for k in decided}
        # graph alignment first: original-only / revised-only nodes with close names -> "same entity?"
        node_answers = ask({k: sd.node_prompts(titles_of[k]) for k, sd in ruled.items()}, "same-entity")
        for k, sd in ruled.items():
            sd.set_node_answers(node_answers[k])
        # then, in one round: substitutions code could not decide ("same entity?" /
        # "same place?"), statements left apart between two kept nodes ("can both be
        # true?"), the locations of the same statement ("same place?") and original
        # nodes the revision may no longer state ("still stated?"). Order matters:
        # qualifiers need the statement groups of edge_prompts, removal skips the
        # qualifiers already compared.
        jobs, cuts = {}, {}
        for k, sd in ruled.items():
            v, e = sd.verify_prompts(titles_of[k]), sd.edge_prompts(titles_of[k])
            q, r = sd.qualifier_prompts(titles_of[k]), sd.removal_prompts(titles_of[k])
            cuts[k] = (len(v), len(v) + len(e), len(v) + len(e) + len(q))
            jobs[k] = v + e + q + r
        answers = ask(jobs, "same-entity / same-relation / same-place / still-stated")
        for k, sd in ruled.items():
            a, b, c = cuts[k]
            sd.set_verify_answers(answers[k][:a])
            sd.set_edge_answers(answers[k][a:b])
            sd.set_qualifier_answers(answers[k][b:c])
            sd.set_removal_answers(answers[k][c:])

        # ---- 4c. confirmation (kgc/ablations/rules/confirm.py): each finding of the rules -> A / B / C, only B is kept ----
        found = {k: sd.findings() for k, sd in ruled.items()}
        if args.confirm:
            from kgc.ablations.rules.confirm import confirm_prompt, needs_confirm, parse_choice
            hunks_of = {u["key"]: u["hunks"] for u in with_hunks}
            todo = {k: [f for f in fs if needs_confirm(f)] for k, fs in found.items()}
            choices = ask({k: [confirm_prompt(f, hunks_of[k]) for f in fs] for k, fs in todo.items()}, "confirm",
                          parse=parse_choice)
            for k, fs in todo.items():
                for f, c in zip(fs, choices[k]):
                    f["confirm"] = c
                    confirm_counts[c or "unanswered"] += 1
                    confirm_counts[f"{f['rule']}:{c or 'unanswered'}"] += 1
                # B (contradicted) is kept; no readable answer is kept too (not taken as A)
                found[k] = [f for f in found[k] if not needs_confirm(f) or f["confirm"] in ("B", None)]

    # ---- 5. labels ----
    pred_by_section, records = {}, []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            d, v, sec = u["key"]
            sd, pc = diffs.get(u["key"]) or fdiffs.get(u["key"]), gate.get(u["key"])
            findings = found.get(u["key"], [])
            if pc is not None:
                if pc.is_paraphrase:
                    findings = []                          # the gate decided: no rule was asked
                elif not findings:
                    findings = [pc.fallback_finding()]     # NOT_PARAPHRASE, the rules found nothing
            ranked = section_labels(findings, single=args.single_label)
            pred_by_section[u["key"]] = set(ranked) or {NO_CHANGE}
            rec = {"key": u["key"], "pred": ranked or [NO_CHANGE], "match_type": u["match_type"],
                   "hunks": u["hunks"], "graph": sd.stats() if sd else None, "findings": findings,
                   "paraphrase": pc.result() if pc is not None else None}
            records.append(rec)
            f.write(json.dumps({"doc_key": d, "version": v, "section": sec, **{k: rec[k] for k in
                                ("match_type", "pred", "hunks", "graph", "findings", "paraphrase")}},
                               ensure_ascii=False) + "\n")
    para_preds = project_to_paragraphs(annotations, pred_by_section, sections)
    with (run_dir / "paragraph_predictions.jsonl").open("w", encoding="utf-8") as f:
        for (d, v, p), labs in sorted(para_preds.items()):
            f.write(json.dumps({"doc_key": d, "version": v, "paragraph_idx": p, "pred": sorted(labs)},
                               ensure_ascii=False) + "\n")

    gold = gold_units(annotations)
    report = evaluate(gold, para_preds)
    para_section = {(a["doc_key"], a["rev_new_id"], int(a["paragraph_idx"])): paragraph_section(a, sections)
                    for a in annotations}
    report["diagnostics"] = graph_diagnostics(gold, records, para_section, para_preds)
    graph_totals = Counter()
    for sd in [*diffs.values(), *fdiffs.values()]:
        graph_totals.update(sd.stats())
    for pc in gate.values():
        graph_totals.update(pc.stats())
    if gate:
        from kgc.ablations.rules.paraphrase import paraphrase_report
        report["paraphrase_gate"] = paraphrase_report(annotations, para_section, gate, args.paraphrase_tau)
    report["run"] = {
        "llm_model": os.environ.get("LLM_MODEL_NAME"),
        "embedding_model": os.environ.get("EMBEDDING_MODEL_NAME") if embedder else None,
        "versions": args.versions, "docs": len(doc_keys), "label": "kg", "decide": args.decide,
        "extract": args.extract,
        "single_label": args.single_label,
        "changed_sections": len(units), "match_types": match_types,
        "edit_requests": len(prompts), "empty_extractions": n_empty, "request_failures": n_request_fail,
        "answers_at_max_tokens": n_capped, "salvaged_answers": n_salvaged, "check_failures": n_check_fail,
        "years": dict(YEAR_STATS),
        "atomic": {"requests": len(atomic_of), "statements": sum(len(v[0]) for v in statements.values()),
                   "empty": sum(not v[0] for v in statements.values()),
                   "at_max_tokens": sum(v[1] for v in statements.values())} if atomic_of else None,
        "graph": dict(graph_totals),
        "confirm": {"asked": sum(v for k, v in confirm_counts.items() if ":" not in k),
                    **{k: v for k, v in sorted(confirm_counts.items()) if ":" not in k},
                    "by_rule": {k: v for k, v in sorted(confirm_counts.items()) if ":" in k}}
                   if args.confirm and args.decide == "rules" else None,
        "config": args.config_file,
        "params": {k: getattr(args, k) for k in ("extract", "atomic_facts", "max_tokens", "extract_temperature",
                                                 "edit_scope",
                                                 "context_sentences", "chunk_tokens",
                                                 "chunk_overlap", "node_ask_threshold", "node_fuzzy_threshold",
                                                 "node_ask_top_k", "edge_merge_threshold",
                                                 "decide", "fact_pair_min_cos", "fact_top_k", "fact_replaced_cos",
                                                 "fact_direct_cos", "fact_batch", "fact_context",
                                                 "confirm", "paraphrase_gate", "paraphrase_tau",
                                                 "edge_ask_threshold",
                                                 "check_max_tokens", "check_temperature", "no_embed", "title_threshold",
                                                 "content_threshold", "lookback", "linker")},
    }
    report["llm_usage"] = llm.usage.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nresults: {run_dir}")
