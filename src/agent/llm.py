"""LLM clients with lazy configuration and deterministic error handling."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from src.exceptions import AgentError

Message = dict[str, str]
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.1"


class LLMClient(Protocol):
    """Minimal interface required by the agent."""

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
    ) -> str:
        """Return the model's text response for the messages."""
        ...


class OpenAIChatClient:
    """Adapter for OpenAI-compatible chat completion APIs.

    Args:
        model: Model name; defaults to ``OPENAI_MODEL`` or ``gpt-4o-mini``.
        api_key: API key; defaults to ``OPENAI_API_KEY``.
        base_url: Optional OpenAI-compatible endpoint.
        timeout: Request timeout in seconds.
        client: Pre-built SDK client, primarily for tests.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self.timeout = timeout
        if client is not None:
            self._client = client
            return

        key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not key:
            raise AgentError("Не задан OPENAI_API_KEY для LLM-клиента")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise AgentError(
                "Пакет openai не установлен. Выполните: pip install openai"
            ) from exc

        options: dict[str, Any] = {"api_key": key, "timeout": timeout}
        if base_url:
            options["base_url"] = base_url
        self._client = OpenAI(**options)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
    ) -> str:
        """Send messages to the chat completion endpoint."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=list(messages),
                temperature=temperature,
                timeout=self.timeout,
            )
        except Exception as exc:  # SDK-specific exceptions vary by provider.
            raise AgentError(f"Ошибка обращения к LLM: {exc}") from exc

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise AgentError("LLM вернула ответ неожиданного формата") from exc

        if not isinstance(content, str) or not content.strip():
            raise AgentError("Пустой ответ LLM")
        return content


def create_llm_client(
    provider: str | None = None,
    env: Mapping[str, str] | None = None,
) -> LLMClient | None:
    """Create a configured LLM client or return ``None`` when unavailable.

    Args:
        provider: Explicit provider; defaults to ``EXPENSE_LLM_PROVIDER``/``auto``.
        env: Environment mapping, injectable for tests.
    """
    values = os.environ if env is None else env
    selected = (provider or values.get("EXPENSE_LLM_PROVIDER", "auto")).strip().lower()

    if selected == "none":
        return None
    if selected not in {"auto", "openai", "ollama"}:
        raise AgentError(f"Неизвестный провайдер LLM: {selected!r}")

    api_key = values.get("OPENAI_API_KEY", "").strip()
    ollama_host = values.get("OLLAMA_HOST", "").strip()

    if selected in {"auto", "openai"}:
        if api_key:
            return OpenAIChatClient(
                api_key=api_key,
                model=values.get("OPENAI_MODEL") or None,
                base_url=values.get("OPENAI_BASE_URL") or None,
            )
        if selected == "openai":
            raise AgentError("Провайдер openai выбран, но OPENAI_API_KEY не задан")

    if selected in {"auto", "ollama"} and (ollama_host or selected == "ollama"):
        host = (ollama_host or DEFAULT_OLLAMA_HOST).rstrip("/")
        return OpenAIChatClient(
            api_key="ollama",
            model=values.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            base_url=f"{host}/v1",
        )

    return None
