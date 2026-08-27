"""Ollama HTTP API generation (local ``ollama serve``)."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from qrag.generation.base import BaseGenerator
from qrag.prompting.prompt_builder import PromptBuilder


class OllamaGenerator(BaseGenerator):
    """Call ``POST /api/generate`` on an Ollama server."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
        retries: int = 2,
        retry_backoff_s: float = 2.0,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.retries = max(0, int(retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._builder = prompt_builder or PromptBuilder()

    def generate(self, query: str, contexts: list[str]) -> str:
        prompt = self._builder.build(query, contexts)
        return self._generate_raw(prompt)

    def _generate_raw(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        data = json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as e:
                last_err = e
                if attempt >= self.retries:
                    raise RuntimeError(f"Ollama request failed: {e}") from e
                # Exponential-ish backoff to handle transient slow/busy responses.
                sleep_s = self.retry_backoff_s * (attempt + 1)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        else:
            raise RuntimeError(f"Ollama request failed: {last_err}")
        return str(body.get("response", "")).strip()
