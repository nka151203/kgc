"""One label per section from its findings (every method of KGC, --decide facts and the ablations)."""


def section_labels(findings: list[dict], single: bool = False) -> list[str]:
    """The labels of a section, in the order of the findings. ``single`` (the
    default of every method, common/config.py MULTI_LABEL): only one, the label
    the most findings give; on a tie the one found in the earliest hunk (the
    first in the text), then the first found. No rule or label is preferred."""
    labels = list(dict.fromkeys(f["label"] for f in findings if f["label"]))
    if not single or len(labels) <= 1:
        return labels
    inf = float("inf")

    def key(lab):
        fs = [f for f in findings if f["label"] == lab]
        first = min((f["hunk"] for f in fs if f.get("hunk") is not None), default=inf)
        return (-len(fs), first, labels.index(lab))
    return [min(labels, key=key)]
