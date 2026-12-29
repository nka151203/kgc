"""
Shared LLM / embedding clients for every CDC method (baselines and kgc).

All methods must call the LLM through ``ChatLLM`` so that cost is measured the
same way everywhere. ``ChatLLM.usage`` counts:

  llm_requests        logical LLM calls the method made (cache hits included,
                      with the token usage stored when the call was first made)
  api_calls_this_run  calls actually sent to the API in this run
  cache_hits          calls answered from the cache
  failed_requests     calls that still failed after all retries (no tokens)
  prompt_tokens       total input tokens   (usage.prompt_tokens / input_tokens)
  completion_tokens   total output tokens  (usage.completion_tokens / output_tokens,
                      reasoning tokens included when the API reports them so)
  reasoning_tokens    part of completion_tokens reported as reasoning, if any
  total_tokens        prompt_tokens + completion_tokens
  requests_without_usage  responses whose API returned no usage block

Embedding requests are NOT counted.

Thinking (THINKING in common/config.py, the same for every method):
  off     (default) every request asks the model not to think:
          "chat_template_kwargs": {"enable_thinking": false} (vLLM / SGLang chat
          templates of Qwen3-style models)
  on      the same field set to true
  server  no field sent: the server's default (for APIs that reject the field)
The setting is part of the cache key, so answers made with another setting are
not reused.

At the end of a run, put ``llm.usage.to_dict()`` into the method's
``metrics.json`` under the key ``"llm_usage"`` and print it with
``print_llm_usage``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import requests


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def load_env(path: Path) -> None:
    """Minimal .env reader: KEY=VALUE lines; lines without '=' are ignored.
    Variables already set in the process environment win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def llm_configured() -> bool:
    return all(os.environ.get(k) for k in ("LLM_URL_BASE", "LLM_MODEL_NAME"))


def embedding_configured() -> bool:
    return all(os.environ.get(k) for k in ("EMBEDDING_URL_BASE", "EMBEDDING_MODEL_NAME"))


def _endpoint(base: str, suffix: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith(suffix) else f"{base}{suffix}"


def post_with_retry(url: str, api_key: str, body: dict, timeout: int, retries: int = 6) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=timeout)
            if resp.status_code in (408, 409, 429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            elif not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            else:
                return resp.json()
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = e
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"request to {url} failed after {retries} attempts: {last_err}")


# --------------------------------------------------------------------------- #
# Usage accounting
# --------------------------------------------------------------------------- #
def normalize_usage(raw: dict | None) -> dict | None:
    """Map the API's usage block to {prompt_tokens, completion_tokens, reasoning_tokens}."""
    if not raw:
        return None
    prompt = raw.get("prompt_tokens", raw.get("input_tokens"))
    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    if prompt is None and completion is None:
        return None
    details = raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    return {
        "prompt_tokens": int(prompt or 0),
        "completion_tokens": int(completion or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
    }


class LLMUsage:
    """Thread-safe counters for one method run."""

    def __init__(self):
        self._lock = threading.Lock()
        self.llm_requests = 0
        self.api_calls_this_run = 0
        self.cache_hits = 0
        self.failed_requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.requests_without_usage = 0
        self.thinking: str | None = None
        self.prompt_tokens_each: list[int] = []      # input length of every request (SLM context budget)
        self.completion_tokens_each: list[int] = []  # output length of every request (generation time)

    def add(self, usage: dict | None, cached: bool) -> None:
        with self._lock:
            self.llm_requests += 1
            if cached:
                self.cache_hits += 1
            else:
                self.api_calls_this_run += 1
            if usage is None:
                self.requests_without_usage += 1
            else:
                self.prompt_tokens += usage["prompt_tokens"]
                self.prompt_tokens_each.append(usage["prompt_tokens"])
                self.completion_tokens += usage["completion_tokens"]
                self.completion_tokens_each.append(usage["completion_tokens"])
                self.reasoning_tokens += usage.get("reasoning_tokens", 0)

    def add_failure(self) -> None:
        with self._lock:
            self.failed_requests += 1

    def to_dict(self) -> dict:
        return {
            "llm_requests": self.llm_requests,
            "api_calls_this_run": self.api_calls_this_run,
            "cache_hits": self.cache_hits,
            "failed_requests": self.failed_requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "requests_without_usage": self.requests_without_usage,
            "thinking": self.thinking,
            "prompt_tokens_per_request": _distribution(self.prompt_tokens_each),
            "completion_tokens_per_request": _distribution(self.completion_tokens_each),
        }


def _distribution(xs: list[int]) -> dict | None:
    if not xs:
        return None
    ys = sorted(xs)
    q = lambda f: ys[min(len(ys) - 1, int(f * len(ys)))]
    return {"mean": round(sum(ys) / len(ys), 1), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": ys[-1]}


def print_llm_usage(usage: dict | None) -> None:
    print("\n--- LLM usage (embedding excluded) ---")
    if not usage:
        print("  (not recorded)")
        return
    print(f"  thinking={usage.get('thinking') or 'not recorded'}  requests={usage['llm_requests']}  "
          f"(api_calls_this_run={usage['api_calls_this_run']}, "
          f"cache_hits={usage['cache_hits']}, failed={usage['failed_requests']})")
    print(f"  input_tokens={usage['prompt_tokens']:,}  output_tokens={usage['completion_tokens']:,}  "
          f"(reasoning={usage['reasoning_tokens']:,})  total_tokens={usage['total_tokens']:,}")
    d = usage.get("prompt_tokens_per_request")
    if d:
        print(f"  input tokens per request: mean={d['mean']:,} p50={d['p50']:,} p90={d['p90']:,} "
              f"p99={d['p99']:,} max={d['max']:,}")
    d = usage.get("completion_tokens_per_request")
    if d:
        print(f"  output tokens per request: mean={d['mean']:,} p50={d['p50']:,} p90={d['p90']:,} "
              f"p99={d['p99']:,} max={d['max']:,}")
    if usage.get("requests_without_usage"):
        print(f"  [warn] {usage['requests_without_usage']} responses had no usage block: token totals are incomplete")


# --------------------------------------------------------------------------- #
# Clients
# --------------------------------------------------------------------------- #
THINKING_BODY = {"off": {"chat_template_kwargs": {"enable_thinking": False}},
                 "on": {"chat_template_kwargs": {"enable_thinking": True}},
                 "server": {}}


class ChatLLM:
    """OpenAI-compatible /chat/completions client (LLM_URL_BASE / _MODEL_NAME / _API_KEY)
    with an on-disk cache and usage accounting."""

    def __init__(self, cache_path: Path | None = None, timeout: int = 600):
        self.url = _endpoint(os.environ["LLM_URL_BASE"], "/chat/completions")
        self.model = os.environ["LLM_MODEL_NAME"]
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.timeout = timeout
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        self.usage = LLMUsage()
        from common.config import THINKING
        self.thinking = str(THINKING).strip().lower()
        if self.thinking not in THINKING_BODY:
            raise ValueError(f"common/config.py THINKING must be one of {sorted(THINKING_BODY)}, not {THINKING!r}")
        self.usage.thinking = self.thinking
        self._lock = threading.Lock()
        if cache_path is not None and cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    self.cache[obj["key"]] = {"response": obj["response"], "usage": obj.get("usage")}

    def _key(self, messages: list[dict], params: dict) -> str:
        payload = json.dumps({"model": self.model, "messages": messages, "params": params},
                             ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], **params) -> tuple[str, dict | None]:
        """Send ``messages`` (plus any extra body fields in ``params``, and the
        thinking field of common/config.py). Returns ``(text, usage)``; usage may be None if the API
        gives none."""
        params = {**THINKING_BODY[self.thinking], **params}
        key = self._key(messages, params)
        cached = self.cache.get(key)
        if cached is not None:
            self.usage.add(cached["usage"], cached=True)
            return cached["response"], cached["usage"]
        body = {"model": self.model, "messages": messages, **params}
        try:
            data = post_with_retry(self.url, self.api_key, body, timeout=self.timeout)
        except Exception:
            self.usage.add_failure()
            raise
        text = data["choices"][0]["message"].get("content") or ""
        usage = normalize_usage(data.get("usage"))
        self.usage.add(usage, cached=False)
        with self._lock:
            self.cache[key] = {"response": text, "usage": usage}
            if self.cache_path is not None:
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "model": self.model, "response": text, "usage": usage},
                                       ensure_ascii=False) + "\n")
        return text, usage

    def complete(self, prompt: str, **params) -> tuple[str, dict | None]:
        """Single user message, nothing else (the WikiSTAR request body when no params,
        plus the thinking field of common/config.py)."""
        return self.chat([{"role": "user", "content": prompt}], **params)


class Embedder:
    """OpenAI-compatible /embeddings client (EMBEDDING_URL_BASE / _MODEL_NAME / _API_KEY).
    Not counted in LLM usage."""

    def __init__(self, batch_size: int = 32):
        self.url = _endpoint(os.environ["EMBEDDING_URL_BASE"], "/embeddings")
        self.model = os.environ["EMBEDDING_MODEL_NAME"]
        self.api_key = os.environ.get("EMBEDDING_API_KEY", "")
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            data = post_with_retry(self.url, self.api_key, {"model": self.model, "input": chunk}, timeout=120)
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            out.extend(item["embedding"] for item in items)
        return out
