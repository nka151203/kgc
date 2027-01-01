"""
Scores of every method by section length: does a method degrade when the
revised section is long? (SLM robustness; same gold, same evaluator.)

Length of a paragraph unit = words of its vk section + words of the v0
section with the same title: the text WikiSTAR puts into one prompt (on HKGC
every changed section is linked by title). Units scored: paragraphs whose text
changed, plus gold conflicts (unchanged paragraphs are NONE for every method).
Bins are quantiles of that length over the scored units (--bins), so they come
from the data, not from chosen cut points.

Usage
  python CDC/common/length_analysis.py \
      wikistar=CDC/result/wikistar/<model> kgc=CDC/result/kgc/<model>/kg_split_atomic \
      [--bins 4] [--out CDC/result/length_<model>.json]
Each run directory must hold paragraph_predictions.jsonl (and metrics.json for
the request-length line).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import load_annotations, load_jsonl  # noqa: E402
from common.evaluate import CONFLICT_LABELS, evaluate, gold_units, unit_key  # noqa: E402
from common.sections import extract_sections_with_content, read_revision, section_of  # noqa: E402


def section_lengths(data: Path, annotations: list[dict]) -> dict[tuple, int]:
    secs = {}
    for a in annotations:
        for ver in ("v0", a["rev_new_id"]):
            if (a["doc_key"], ver) not in secs:
                secs[(a["doc_key"], ver)] = extract_sections_with_content(read_revision(data, a["doc_key"], ver))
    out = {}
    for a in annotations:
        new_secs, old_secs = secs[(a["doc_key"], a["rev_new_id"])], secs[(a["doc_key"], "v0")]
        title = section_of(a["text_new"], new_secs) or section_of(a["text_old"], old_secs)
        if title is None:
            continue
        n = len(new_secs.get(title, {}).get("content", "").split())
        n += len(old_secs.get(title, {}).get("content", "").split())
        out[unit_key(a)] = n
    return out


def load_preds(run_dir: Path) -> dict[tuple, set]:
    return {(r["doc_key"], r["version"], int(r["paragraph_idx"])): set(r["pred"])
            for r in load_jsonl(run_dir / "paragraph_predictions.jsonl")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=run_dir")
    ap.add_argument("--data", type=Path, default=ROOT / "dataset" / "data")
    ap.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    runs = dict(r.split("=", 1) for r in args.runs)
    preds = {name: load_preds(Path(d)) for name, d in runs.items()}
    docs = {k[0] for p in preds.values() for k in p}
    annotations, _, _ = load_annotations(args.data, args.versions)
    annotations = [a for a in annotations if a["doc_key"] in docs]
    gold = gold_units(annotations)
    lengths = section_lengths(args.data, annotations)
    scored = sorted((k for k, g in gold.items()
                     if k in lengths and (g["text_old"] != g["text_new"] or g["error_type"] in CONFLICT_LABELS)),
                    key=lambda k: lengths[k])
    n = len(scored)
    bins = [scored[i * n // args.bins:(i + 1) * n // args.bins] for i in range(args.bins)]
    result = {"length": "words of v0 section + vk section", "n_units": n, "bins": []}
    for b in bins:
        if not b:
            continue
        sub = {k: gold[k] for k in b}
        row = {"min_words": lengths[b[0]], "max_words": lengths[b[-1]], "n_units": len(b),
               "n_conflict": sum(g["error_type"] in CONFLICT_LABELS for g in sub.values()), "methods": {}}
        for name, p in preds.items():
            r = evaluate(sub, {k: p[k] for k in b if k in p})
            row["methods"][name] = {"micro_f1_conflict": r["error_type"]["micro_conflict"]["f1"],
                                    "conflict_detection_f1": r["conflict_detection"]["f1"],
                                    "accuracy": r["error_type"]["accuracy"]}
        result["bins"].append(row)
    result["requests"] = {}
    for name, d in runs.items():
        m = Path(d) / "metrics.json"
        u = json.loads(m.read_text(encoding="utf-8")).get("llm_usage") if m.exists() else None
        result["requests"][name] = (u or {}).get("prompt_tokens_per_request")

    names = list(runs)
    print(f"units scored: {n} (changed paragraphs + gold conflicts), length = {result['length']}")
    head = "  words          units  conf  " + "  ".join(f"{x[:18]:>18s}" for x in names)
    print("\nmicro-F1 (conflict) / conflict-detection F1 by section length")
    print(head)
    for row in result["bins"]:
        cells = "  ".join(f"{row['methods'][x]['micro_f1_conflict']:.3f} / {row['methods'][x]['conflict_detection_f1']:.3f}"
                          .rjust(18) for x in names)
        print(f"  {row['min_words']:>5d}-{row['max_words']:<7d} {row['n_units']:5d} {row['n_conflict']:5d}  {cells}")
    print("\ninput tokens per LLM request (mean / p90 / max)")
    for name, d in result["requests"].items():
        print(f"  {name:20s} " + (f"{d['mean']:,} / {d['p90']:,} / {d['max']:,}" if d else "(not recorded)"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nsaved: {args.out}")


if __name__ == "__main__":
    main()
