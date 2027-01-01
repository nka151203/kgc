"""Helpers shared by the KGC pipeline and its ablations: parallel LLM requests, cached
embeddings, vectors, text normalization."""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

_CITE = re.compile(r"\[\^\d+\]")
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
CITATION = re.compile(r"\[\^\d+\]")       # a citation marker of the section text


class CachedEmbedder:
    """Embedder with an in-memory cache (unchanged text recurs across versions)."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.cache: dict[str, list[float]] = {}

    def __call__(self, texts: list[str]) -> list[list[float]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            for t, v in zip(todo, self.embedder.embed(todo)):
                self.cache[t] = v
        return [self.cache[t] for t in texts]


def run_pool(fn, jobs: list, workers: int, label: str) -> list:
    results = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, job): k for k, job in enumerate(jobs)}
        for n, fut in enumerate(as_completed(futures), 1):
            k = futures[fut]
            try:
                results[k] = fut.result()
            except Exception as e:  # keep going; counted by the caller
                results[k] = e
            if n % 50 == 0 or n == len(jobs):
                print(f"[{label}] {n}/{len(jobs)}")
    return results



def _unit(v) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else []


def _dot(u, v) -> float:
    return sum(a * b for a, b in zip(u, v)) if u and v else 0.0


def norm(text: str) -> str:
    text = _CITE.sub(" ", text or "").casefold()     # [^N]: the Markdown footnote format of the input
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))
