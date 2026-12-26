"""Verification of candidate pairs by the LLM, several pairs per request."""
from __future__ import annotations

from .llm_json import parse_json_object
from .prompts import PAIR_TEMPLATE, VERIFY_PROMPT

CONFLICT_TYPES = {"TIME", "PERSON", "LOCATION", "QUANTITY", "EVENT"}


def _clip(text: str, n: int = 600) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + " …"


def build_verify_prompt(title: str, facts: list[dict], batch: list[tuple]) -> str:
    blocks = []
    for k, (i, j, _score, _via) in enumerate(batch, 1):
        a, b = facts[i], facts[j]
        blocks.append(PAIR_TEMPLATE.format(
            id=k,
            sec_a=a["section"], ev_a=_clip(a["evidence"] or a["object"]), s_a=a["subject"], r_a=a["relation"], o_a=a["object"],
            sec_b=b["section"], ev_b=_clip(b["evidence"] or b["object"]), s_b=b["subject"], r_b=b["relation"], o_b=b["object"],
        ))
    return VERIFY_PROMPT.format(title=title, pairs="\n".join(blocks))


def parse_verdicts(response: str, n_pairs: int) -> list[dict] | None:
    """One verdict per pair (missing ids -> not a contradiction); None if unparsable."""
    obj = parse_json_object(response)
    if not isinstance(obj, dict) or not isinstance(obj.get("results"), list):
        return None
    out = [{"contradiction": False, "type": None, "suspect": "unknown", "reason": ""} for _ in range(n_pairs)]
    for r in obj["results"]:
        if not isinstance(r, dict):
            continue
        try:
            k = int(r.get("id")) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= k < n_pairs:
            continue
        contra = r.get("contradiction")
        contra = contra if isinstance(contra, bool) else str(contra).strip().lower() == "true"
        ctype = str(r.get("type") or "").strip().upper()
        suspect = str(r.get("suspect") or "unknown").strip().upper()
        out[k] = {
            "contradiction": bool(contra and ctype in CONFLICT_TYPES),
            "type": ctype if ctype in CONFLICT_TYPES else None,
            "suspect": suspect if suspect in ("A", "B") else "unknown",
            "reason": str(r.get("reason") or ""),
        }
    return out


# ---- setting A ----------------------------------------------------------------

def build_compare_prompt(title: str, section: str, facts: list[dict], candidates: list[dict], new_text: str) -> str:
    from .prompts import CLAIM_TEMPLATE, COMPARE_PROMPT
    blocks = []
    for k, c in enumerate(candidates, 1):
        o = facts[c["old"]]
        if c["new"] is not None:
            n = facts[c["new"]]
            m = f'{n["subject"]} | {n["relation"]} | {n["object"]}  (text: {_clip(n["evidence"] or n["object"], 400)})'
        else:
            m = "none found"
        blocks.append(CLAIM_TEMPLATE.format(id=k, type=o["type"], s=o["subject"], r=o["relation"], o=o["object"],
                                            ev_old=_clip(o["evidence"] or o["object"], 400), match=m))
    return COMPARE_PROMPT.format(title=title, section=section, claims="\n".join(blocks),
                                 new_text=_clip(new_text, 6000))


def parse_compare(response: str, n_claims: int) -> list[dict] | None:
    """One verdict per claim (missing ids -> "same"); None if unparsable."""
    obj = parse_json_object(response)
    if not isinstance(obj, dict) or not isinstance(obj.get("results"), list):
        return None
    out = [{"status": "same", "type": None, "reason": ""} for _ in range(n_claims)]
    for r in obj["results"]:
        if not isinstance(r, dict):
            continue
        try:
            k = int(r.get("id")) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= k < n_claims:
            continue
        status = str(r.get("status") or "same").strip().lower()
        ctype = str(r.get("type") or "").strip().upper()
        if status == "changed" and ctype not in CONFLICT_TYPES:
            ctype = "EVENT"                            # changed but untyped: most generic conflict
        out[k] = {"status": status if status in ("same", "changed", "removed") else "same",
                  "type": ctype if status == "changed" else None,
                  "reason": str(r.get("reason") or "")}
    return out
