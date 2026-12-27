"""Verification: one LLM call per changed paragraph with candidates."""
from __future__ import annotations

from common.llm_json import parse_json_object

CONFLICT_TYPES = {"TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT"}


def _render_fact(f: dict | None) -> str:
    if not f:
        return "(not stated)"
    out = f"{f['subject']} | {f['relation']} | {f['object']}"
    return out + (f"  (time: {f['time']})" if f.get("time") else "")


def build_verify_prompt(title: str, section: str, hunks_text: str, cands: list[dict],
                          context: list[list[dict]]) -> str:
    from common.labels import render_definitions
    from .prompts import CLAIM_TEMPLATE, VERIFY_PROMPT
    blocks = []
    for k, (c, ctx) in enumerate(zip(cands, context), 1):
        lines = [f"     - [{g['section']}] {g['subject']} | {g['relation']} | {g['object']}" for g in ctx]
        blocks.append(CLAIM_TEMPLATE.format(
            id=k, type=c["type"], kind=c["kind"], old=_render_fact(c["old"]), new=_render_fact(c["new"]),
            fields=", ".join(c["fields"]) or ("whole claim removed" if c["kind"] == "removal" else "whole claim added"),
            context="\n".join(lines) or "     (none found)"))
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
