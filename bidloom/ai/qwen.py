"""Minimal chat-completions client for Qwen (Ollama, OpenRouter, DashScope…)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from ..config import Settings


class QwenError(RuntimeError):
    """Raised when the LLM endpoint is not configured or returns an error."""


class QwenClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        model: str = "qwen3:8b",
        timeout: float = 90.0,
        temperature: float = 0.1,
        enabled: bool = True,
    ):
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_key = (api_key or "").strip()
        self.model = (model or "qwen3:8b").strip()
        self.timeout = float(timeout)
        self.temperature = float(temperature)
        self.enabled = bool(enabled)

    @classmethod
    def from_settings(cls, settings: Settings) -> "QwenClient":
        return cls(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=settings.llm_timeout,
            temperature=settings.llm_temperature,
            enabled=settings.llm_enabled,
        )

    @property
    def is_available(self) -> bool:
        return bool(self.enabled and self.base_url and self.model)

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 1400, temperature: float | None = None) -> str:
        if not self.is_available:
            raise QwenError("LLM не включена или не настроена (LLM_ENABLED / LLM_BASE_URL / LLM_MODEL).")
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        # OpenRouter attribution headers (ignored by other providers).
        headers.setdefault("HTTP-Referer", "http://localhost")
        headers.setdefault("X-Title", "Bidloom")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise QwenError(f"LLM не ответила за {self.timeout:.0f} с.") from exc
        except httpx.HTTPError as exc:
            raise QwenError(f"Ошибка соединения с LLM: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            detail = response.text[:300].replace("\n", " ")
            raise QwenError(f"LLM вернула HTTP {response.status_code}: {detail}")
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise QwenError("LLM вернула ответ неожиданного формата.") from exc
        if isinstance(content, list):
            # Some providers return content parts.
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        text = str(content or "").strip()
        # Reasoning models may prepend <think>...</think>.
        text = re.sub(r"(?is)<think>.*?</think>", "", text).strip()
        if not text:
            raise QwenError("LLM вернула пустой ответ.")
        return text

    def chat_json(self, messages: list[dict[str, str]], *, max_tokens: int = 1400) -> dict[str, Any]:
        raw = self.chat(messages, max_tokens=max_tokens, temperature=0.0)
        return parse_json_object(raw)


def parse_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    raise QwenError("Не удалось разобрать JSON в ответе LLM.")
