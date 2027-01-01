"""
Rebuild the graph pairs of a finished KGC run (--label kg) for the viewer:

    python3 kgc/viz/export_graphs.py result/kgc/<model>/<run>

The run stores its labels but not its graphs, so the method is replayed on a
copy of its llm_cache.jsonl, with the flags kept in metrics.json. No LLM request
is ever sent (an answer missing from the cache counts as a failure and is
reported); only embeddings are requested, and they are kept in
~/.cache/kgc-viewer/. Nothing in the run folder changes except the new file
graphs.json. The code must be the version that produced the run: the replayed
labels are compared with predictions.jsonl and differences are reported.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import common.llm as L  # noqa: E402
import kgc.ablations.rules.graphdiff as GD  # noqa: E402
import kgc.decision.factdiff as FD  # noqa: E402
import kgc.pipeline as P  # noqa: E402
import kgc.run as R  # noqa: E402
from common.data import load_annotations, load_jsonl  # noqa: E402
from common.sections import paragraph_section  # noqa: E402

EMBED_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kgc-viewer" / "embeddings.sqlite"


def run_flags(run: dict) -> list[str]:
    """metrics.json["run"] -> the command line of the run."""
    flags = ["--versions", *run["versions"], "--limit-docs", str(run["docs"])]
    if not run.get("single_label", True):
        flags.append("--multi-label")
    # settings added later, at the value that reproduces runs made before them:
    # no temperature sent, no fuzzy gate on graph alignment, no paraphrase gate, no confirmation, graph rules,
    # one extraction call per request (no atomic statements)
    params = {"extract_temperature": None, "check_temperature": None, "node_fuzzy_threshold": -1.0,
              "paraphrase_gate": False, "confirm": False, "decide": "rules", "atomic_facts": False,
              **run["params"]}
    for k, v in params.items():
        flag = "--" + k.replace("_", "-")
        if k in ("paraphrase_gate", "confirm", "atomic_facts"):      # may be on by default: say both ways
            flags += [flag if v else f"--no-{k.replace('_', '-')}"]
        elif isinstance(v, bool):
            flags += [flag] if v else []
        elif v is not None:
            flags += [flag, str(v)]
        elif k in ("extract_temperature", "check_temperature"):
            flags += [flag, "server"]
    return flags


def no_llm(missing: list):
    """Embedding requests go through, chat requests fail at once."""
    post = L.post_with_retry

    def guarded(url, *args, **kw):
        if url.endswith("/chat/completions"):
            missing.append(1)
            raise RuntimeError("answer not in the run's llm_cache.jsonl")
        return post(url, *args, **kw)
    L.post_with_retry = guarded


def disk_embeddings():
    EMBED_CACHE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(EMBED_CACHE)
    db.execute("CREATE TABLE IF NOT EXISTS e (k BLOB PRIMARY KEY, v BLOB)")
    request = L.Embedder.embed

    def embed(self, texts):
        key = {t: hashlib.sha256(f"{self.model}\n{t}".encode()).digest() for t in texts}
        have = {}
        for t, k in key.items():
            row = db.execute("SELECT v FROM e WHERE k = ?", (k,)).fetchone()
            if row:
                have[t] = np.frombuffer(row[0], dtype=np.float32).tolist()
        todo = [t for t in key if t not in have]
        for i in range(0, len(todo), self.batch_size):
            part = todo[i:i + self.batch_size]
            print(f"[embed] {i + len(part)}/{len(todo)}", flush=True)
            for t, v in zip(part, request(self, part)):
                have[t] = v
                db.execute("INSERT OR REPLACE INTO e VALUES (?, ?)", (key[t], np.asarray(v, dtype=np.float32).tobytes()))
            db.commit()
        return [have[t] for t in texts]
    L.Embedder.embed = embed


def embed_names_in_batches(joint: bool):
    """The method embeds names section by section; ask for all of them at once
    after the extraction, so the replay sends few requests."""
    from kgc.extraction.edit import parse_response as parse_joint
    from kgc.extraction.facts import parse_response as parse_facts
    pool = P.run_pool

    def run_pool(fn, jobs, workers, label):
        out = pool(fn, jobs, workers, label)
        if label == "extract":
            texts = set()
            for r in out:
                if isinstance(r, Exception):
                    continue
                if joint:
                    eo, ro, en, rn, _ = parse_joint(r[0])
                    ents, rels = eo + en, ro + rn
                else:
                    ents, rels, _ = parse_facts(r[0])
                texts |= {e["name"] for e in ents} | {q["description"] for q in rels}
            L.Embedder().embed(sorted(texts - {""}))
        return out
    P.run_pool = run_pool


def statements(g) -> list:
    """[source, relation, target, " (time: ..., location: ...)", [{"time", "location"}, ...]]
    of every statement: the qualifiers as text (edge label) and one entry per time it is stated."""
    out = []
    for (x, y), e in g.edges.items():
        for src, rel in e["items"]:
            qs = sorted(e.get("quals", {}).get((src, rel), set()), key=str)
            quals = [{"time": g.names[t] if t else "", "location": g.names[loc] if loc else ""}
                     for t, loc in qs if t or loc]
            out.append([g.names[src], rel, g.names[y if src == x else x], GD.SectionDiff._qual_text(g, qs), quals])
    return out


def graph_pair(sd, findings: list) -> dict:
    g0, g1 = sd._raw
    return {"old": statements(g0), "new": statements(g1),
            "to": {g0.names[k]: g0.node_type(k) for k in g0.names},
            "tn": {g1.names[k]: g1.node_type(k) for k in g1.names},
            "nq": [[g0.names[j["old"]], g1.names.get(j["new"], j["new"]), j["similarity"], j["same"], j.get("fuzzy")]
                   for j in sd.node_jobs],
            "find": [{k: f.get(k) for k in ("rule", "label", "old", "new")} for f in findings]}


def paragraph_labels(path: Path) -> dict:
    return {(r["doc_key"], r["version"], int(r["paragraph_idx"])): r["pred"] for r in load_jsonl(path)} \
        if path.exists() else {}


def export(run_dir: Path) -> Path:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    run = metrics["run"]
    if run.get("label") != "kg":
        sys.exit(f"{run_dir}: only --label kg runs have graph pairs")
    os.environ["LLM_MODEL_NAME"] = run["llm_model"]
    if run.get("embedding_model"):
        os.environ["EMBEDDING_MODEL_NAME"] = run["embedding_model"]

    missing, captured, pairs = [], {}, {}
    no_llm(missing)
    disk_embeddings()
    embed_names_in_batches(run["params"]["edit_scope"] == "joint")

    section_pairs = P.section_pairs

    def capture(*args, **kw):
        captured["units"], captured["sections"] = section_pairs(*args, **kw)
        return captured["units"], captured["sections"]
    P.section_pairs = capture
    findings = GD.SectionDiff.findings

    def dump(self):
        out = findings(self)
        pairs[id(self.hunks)] = graph_pair(self, out)
        return out
    GD.SectionDiff.findings = dump
    fact_findings = FD.FactDiff.findings

    def dump_facts(self):
        out = fact_findings(self)
        pairs[id(self.hunks)] = graph_pair(self, out)
        return out
    FD.FactDiff.findings = dump_facts

    with tempfile.TemporaryDirectory(prefix="kgc-viewer-") as tmp:
        out = Path(tmp) / run_dir.parent.name
        out.mkdir()
        shutil.copy(run_dir.parent / "llm_cache.jsonl", out)
        sys.argv = ["kgc.run", "--out", tmp, *run_flags(run)]
        R.main()
        replayed = {(r["doc_key"], r["version"], r["section"]): r["pred"]
                    for f in out.glob("*/predictions.jsonl") for r in load_jsonl(f)}
    stored = {(r["doc_key"], r["version"], r["section"]): r["pred"] for r in load_jsonl(run_dir / "predictions.jsonl")}
    differ = sum(replayed.get(k) != v for k, v in stored.items()) + len(set(replayed) - set(stored))

    annotations, _, titles = load_annotations(ROOT / "dataset" / "data", run["versions"], run["docs"])
    kgc = paragraph_labels(run_dir / "paragraph_predictions.jsonl")
    ws = paragraph_labels(ROOT / "result" / "wikistar" / run_dir.parent.name / "paragraph_predictions.jsonl")
    gold = {}
    for a in annotations:
        if a["text_old"] != a["text_new"]:            # a changed section holds one changed paragraph
            k = (a["doc_key"], a["rev_new_id"], int(a["paragraph_idx"]))
            gold[k[0], k[1], paragraph_section(a, captured["sections"])] = (a["error_type"], kgc.get(k), ws.get(k))

    items = []
    for u in captured["units"]:
        d, v, sec = u["key"]
        g, pred, w = gold.get(u["key"], (None, None, None))
        empty = {"old": [], "new": [], "to": {}, "tn": {}, "nq": [], "find": []}
        items.append({"doc": d, "version": v, "title": titles[d], "section": sec, "gold": g,
                      "pred": pred or stored.get(u["key"], []), "wikistar": w,
                      "hunks": [{"old": h["old"], "new": h["new"]} for h in u["hunks"]],
                      "old_text": u["old"] or "", "new_text": u["new"] or "", **pairs.get(id(u["hunks"]), empty)})
    target = run_dir / "graphs.json"
    part = target.with_suffix(".tmp")
    part.write_text(json.dumps({"model": run["llm_model"], "missing_answers": len(missing), "different_labels": differ,
                                "items": items}, ensure_ascii=False), encoding="utf-8")
    part.replace(target)
    print(f"\n[viewer] {len(items)} sections -> {target}; {len(missing)} answers missing from the cache, "
          f"{differ} labels differ from the stored run")
    return target


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    export(Path(sys.argv[1]).resolve())
