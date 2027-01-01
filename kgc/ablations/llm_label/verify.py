"""Verification: one LLM call per changed section with candidates."""
from __future__ import annotations

from common.llm_json import parse_json_object

CONFLICT_TYPES = {"TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT"}


def _render_fact(f: dict | None) -> str:
    if not f:
        return "(not stated)"
    out = f"{f['subject']} | {f['relation']} | {f['object']}"
    return out + (f"  (time: {f['time']})" if f.get("time") else "")


def _clip(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + " …"


def _render_context(g: dict, max_sources: int = 2) -> str:
    srcs = g.get("sources", [])
    shown = "; ".join(f"[{x['section']}] \"{_clip(x['evidence'], 200)}\"" if x["evidence"] else f"[{x['section']}]"
                      for x in srcs[:max_sources])
    more = f"; +{len(srcs) - max_sources} more" if len(srcs) > max_sources else ""
    return (f"     - {g['subject']} | {g['relation']} | {g['object']}\n"
            f"         stated in {len(srcs)} place(s): {shown}{more}")


def _render_mentions(m: dict) -> str:
    return "; ".join(f"\"{name}\" in {', '.join(secs[:6])}{' …' if len(secs) > 6 else ''}"
                     for name, secs in m.items()) or "(nowhere else)"


def build_verify_prompt(title: str, section: str, hunks_text: str, cands: list[dict],
                        context: list[list[dict]], mentions: list[dict] | None = None,
                        notes: list[str] | None = None) -> str:
    """``notes`` (--label kg): one KG note per claim, shown with KG_CLAIM_TEMPLATE;
    without notes the prompt is the --label llm one, unchanged."""
    from common.labels import render_definitions
    from kgc.ablations.llm_label.prompts import CLAIM_TEMPLATE, KG_CLAIM_TEMPLATE, VERIFY_PROMPT
    mentions = mentions or [{} for _ in cands]
    blocks = []
    for k, (c, ctx, m) in enumerate(zip(cands, context, mentions), 1):
        fmt = dict(
            id=k, type=c["type"], kind=c["kind"], old=_render_fact(c["old"]), new=_render_fact(c["new"]),
            fields=", ".join(c["fields"]) or ("whole claim removed" if c["kind"] == "removal" else "whole claim added"),
            mentions=_render_mentions(m),
            context="\n".join(_render_context(g) for g in ctx) or "     (none found)")
        blocks.append(KG_CLAIM_TEMPLATE.format(note=notes[k - 1], **fmt) if notes else CLAIM_TEMPLATE.format(**fmt))
    return VERIFY_PROMPT.format(title=title, section=section, definitions=render_definitions(),
                                hunks=hunks_text, claims="\n".join(blocks))


def parse_verdicts(response: str, cands: list[dict]) -> list[dict] | None:
    """One verdict per claim (missing ids -> "same"); None if unparsable.
    A conflict without a valid type takes the type the extractor gave the
    claim; if that is OTHER too, the verdict is kept as "untyped" (not a label)."""
    obj = parse_json_object(response)
    if not isinstance(obj, dict) or not isinstance(obj.get("results"), list):
        return None
    out = [{"verdict": "same", "type": None, "reason": ""} for _ in cands]
    for r in obj["results"]:
        if not isinstance(r, dict):
            continue
        try:
            k = int(r.get("id")) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= k < len(cands):
            continue
        verdict = str(r.get("verdict") or "same").strip().lower()
        if verdict not in ("conflict", "removed", "same"):
            verdict = "same"
        if verdict == "removed" and cands[k]["kind"] == "addition":
            verdict = "same"                       # nothing of the original was removed
        ctype = str(r.get("type") or "").strip().upper()
        if verdict == "conflict" and ctype not in CONFLICT_TYPES:
            ctype = cands[k]["type"] if cands[k]["type"] in CONFLICT_TYPES else None
            if ctype is None:
                verdict = "untyped"
        out[k] = {"verdict": verdict, "type": ctype if verdict == "conflict" else None,
                  "reason": str(r.get("reason") or "")}
    return out
