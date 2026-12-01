from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast

Messages = list[dict[str, str]]


class LLMClient(Protocol):
    name: str

    def complete(self, messages: Messages, *, temperature: float = 0.0, max_tokens: int = 800) -> str: ...


class OpenAICompatClient:
    """Any OpenAI-compatible chat endpoint: hosted APIs, Ollama, vLLM. Responses are cached on disk."""

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str | None = None,
        cache_dir: str | Path | None = ".cache/llm",
        max_retries: int = 4,
    ) -> None:
        from openai import OpenAI

        self.name = model
        self._base_url = base_url or ""
        self._client = OpenAI(api_key=api_key or "none", base_url=base_url or None)
        self._retries = max_retries
        self._cache_dir = Path(cache_dir) if cache_dir else None
        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def complete(self, messages: Messages, *, temperature: float = 0.0, max_tokens: int = 800) -> str:
        payload = {"m": self.name, "u": self._base_url, "msgs": messages, "t": temperature, "n": max_tokens}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        path = self._cache_dir / f"{key}.json" if self._cache_dir else None
        if path is not None and path.exists():
            return str(json.loads(path.read_text(encoding="utf-8"))["text"])

        last: Exception | None = None
        text = ""
        for attempt in range(self._retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.name,
                    messages=cast(Any, messages),
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = resp.choices[0].message.content or ""
                break
            except Exception as exc:  # network errors, rate limits, server errors
                last = exc
                time.sleep(min(2**attempt, 20))
        else:
            raise RuntimeError(f"LLM call failed after {self._retries} attempts: {last}")

        if path is not None:
            path.write_text(json.dumps({"text": text}), encoding="utf-8")
        return text


def llm_from_env(prefix: str = "LLM") -> OpenAICompatClient:
    model = os.getenv(f"{prefix}_MODEL", "").strip()
    if not model:
        raise RuntimeError(
            f"{prefix}_MODEL is not set. Set {prefix}_MODEL (plus {prefix}_API_KEY and {prefix}_BASE_URL if needed) "
            "in .env, or use the --dry-run option."
        )
    return OpenAICompatClient(
        model=model,
        api_key=os.getenv(f"{prefix}_API_KEY", ""),
        base_url=os.getenv(f"{prefix}_BASE_URL") or None,
    )


class FakeLLM:
    """Scripted client for tests and dry runs."""

    name = "fake"

    def __init__(self, responses: list[str] | Callable[[Messages], str]) -> None:
        self._responses = responses
        self.calls: list[Messages] = []

    def complete(self, messages: Messages, *, temperature: float = 0.0, max_tokens: int = 800) -> str:
        self.calls.append(messages)
        if callable(self._responses):
            return self._responses(messages)
        return self._responses[(len(self.calls) - 1) % len(self._responses)]


def echo_responder(messages: Messages) -> str:
    """Dry-run generator: repeats the first sentence of the first evidence passage with its citation."""
    m = re.search(r"EVIDENCE:\n\[([^\]]+)\]\n(.+)", messages[-1]["content"])
    if not m:
        return "INSUFFICIENT_EVIDENCE: no evidence was provided."
    sentence = re.split(r"(?<=[.!?])\s+", m.group(2).strip())[0]
    return f"{sentence} [{m.group(1)}]"


def parse_json_loose(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output, tolerating code fences and surrounding prose."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("model output JSON is not an object")
    return data
