"""
Token-size chunking as in MiniRAG (HKUDS/MiniRAG, MIT License):
``operate.chunking_by_token_size`` with the tiktoken encoder of gpt-4o, windows
of ``max_token_size`` tokens that advance by ``max_token_size - overlap_token_size``
so consecutive chunks share ``overlap_token_size`` tokens of context. Defaults are
MiniRAG's (``chunk_token_size=1200``, ``chunk_overlap_token_size=100``).

KGC cuts each section separately, so every chunk belongs to exactly one section
(entity nodes are linked to section nodes).
"""
from __future__ import annotations

CHUNK_TOKENS = 1200
CHUNK_OVERLAP = 100
_ENCODER = None


def _encoder(model_name: str = "gpt-4o"):
    global _ENCODER
    if _ENCODER is None:
        try:
            import tiktoken
        except ImportError as e:  # pragma: no cover
            raise SystemExit("KGC chunking needs tiktoken, as MiniRAG: pip install tiktoken") from e
        _ENCODER = tiktoken.encoding_for_model(model_name)
    return _ENCODER


def count_tokens(content: str) -> int:
    return len(_encoder().encode(content))


def chunking_by_token_size(content: str, overlap_token_size: int = CHUNK_OVERLAP,
                           max_token_size: int = CHUNK_TOKENS) -> list[dict]:
    if overlap_token_size >= max_token_size:
        raise ValueError("chunk overlap must be smaller than the chunk size")
    enc = _encoder()
    tokens = enc.encode(content)
    results = []
    for index, start in enumerate(range(0, len(tokens), max_token_size - overlap_token_size)):
        results.append({"tokens": min(max_token_size, len(tokens) - start),
                        "content": enc.decode(tokens[start:start + max_token_size]).strip(),
                        "chunk_order_index": index})
    return [r for r in results if r["content"]]
