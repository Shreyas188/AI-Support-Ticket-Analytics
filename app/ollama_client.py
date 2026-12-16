"""HTTPX client for local Ollama inference, structured JSON output, and health checks."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import ValidationError

from app.models import LLMQueryPlan


class OllamaUnavailableError(Exception):
    """Raised when Ollama server is unreachable or the requested model is unavailable."""


class OllamaInferenceError(Exception):
    """Raised when Ollama returns an unexpected payload or invalid structured JSON."""


@dataclass(frozen=True)
class OllamaHealth:
    """Result of probing Ollama /api/tags."""

    reachable: bool
    available_models: list[str]
    configured_model_available: bool
    error: str | None = None


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


class OllamaClient:
    """Thin, instrumented HTTPX wrapper around Ollama's REST API."""

    def __init__(
        self,
        base_url: str,
        default_model: str,
        timeout_seconds: float = 120.0,
        keep_alive: str = "15m",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive

    def check_health(self, model: str | None = None) -> OllamaHealth:
        """Check whether Ollama daemon is reachable and which models are pulled."""
        target_model = (model or self.default_model).strip()
        try:
            with httpx.Client(timeout=2.5) as client:
                response = client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                payload = response.json()
        except httpx.RequestError as exc:
            return OllamaHealth(
                reachable=False,
                available_models=[],
                configured_model_available=False,
                error=f"Cannot connect to Ollama at {self.base_url}: {exc}",
            )
        except httpx.HTTPStatusError as exc:
            return OllamaHealth(
                reachable=False,
                available_models=[],
                configured_model_available=False,
                error=f"Ollama returned HTTP {exc.response.status_code} on /api/tags",
            )
        except ValueError as exc:
            return OllamaHealth(
                reachable=False,
                available_models=[],
                configured_model_available=False,
                error=f"Invalid JSON from Ollama /api/tags: {exc}",
            )

        models_raw = payload.get("models", [])
        available = [str(m.get("name")) for m in models_raw if isinstance(m, dict) and m.get("name")]
        model_available = target_model in available or f"{target_model}:latest" in available
        return OllamaHealth(
            reachable=True,
            available_models=available,
            configured_model_available=model_available,
            error=None if model_available else f"Model '{target_model}' not found in Ollama ({available}).",
        )

    def generate_structured_plan(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
    ) -> tuple[LLMQueryPlan, float]:
        """Call Ollama /api/chat with strict JSON schema output and measure perf_counter latency."""
        target_model = (model or self.default_model).strip()
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "format": LLMQueryPlan.model_json_schema(),
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.0,
                "num_predict": 450,
            },
        }

        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise OllamaUnavailableError(
                f"Ollama request timed out after {self.timeout_seconds}s using model '{target_model}'."
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaUnavailableError(
                f"Ollama service is unreachable at {self.base_url}. Ensure 'ollama serve' is running. Details: {exc}"
            ) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if response.status_code == 404:
            raise OllamaUnavailableError(
                f"Ollama model '{target_model}' was not found (HTTP 404). Run 'ollama pull {target_model}'."
            )
        if response.status_code >= 500:
            raise OllamaUnavailableError(
                f"Ollama server error (HTTP {response.status_code}): {response.text[:300]}"
            )
        if response.status_code >= 400:
            raise OllamaInferenceError(
                f"Ollama rejected request (HTTP {response.status_code}): {response.text[:300]}"
            )

        try:
            data = response.json()
            raw_content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaInferenceError(f"Unexpected Ollama response structure: {exc}") from exc

        cleaned = _strip_json_fences(str(raw_content))
        try:
            parsed = json.loads(cleaned)
            plan = LLMQueryPlan.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise OllamaInferenceError(
                f"Ollama output failed LLMQueryPlan validation: {exc}. Raw output: {cleaned[:300]}"
            ) from exc

        return plan, elapsed_ms

    def synthesize_answer(
        self,
        question: str,
        sql_executed: str,
        rows: list[dict[str, Any]],
        model: str | None = None,
    ) -> tuple[str, float]:
        """Optional second LLM pass to narrate verified database results cleanly."""
        target_model = (model or self.default_model).strip()
        preview_rows = rows[:50]
        messages = [
            {
                "role": "system",
                "content": (
                    "You summarize SQL query results strictly using the provided data. "
                    "Never invent ticket IDs, counts, or metrics not present in the JSON rows."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Executed SQL: {sql_executed}\n"
                    f"Total rows returned: {len(rows)}\n"
                    f"Rows JSON: {json.dumps(preview_rows)}"
                ),
            },
        ]
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 300},
        }
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                content = str(response.json()["message"]["content"]).strip()
        except Exception as exc:
            raise OllamaInferenceError(f"Failed to synthesize answer via Ollama: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return content, elapsed_ms
