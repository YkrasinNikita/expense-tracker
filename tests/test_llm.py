import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.agent.llm import OpenAIChatClient, create_llm_client
from src.exceptions import AgentError


def make_openai_client(content: str | None = "ok") -> tuple[SimpleNamespace, Mock]:
    create = Mock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, create


def test_openai_client_returns_content() -> None:
    sdk, create = make_openai_client("hello")
    client = OpenAIChatClient(client=sdk, model="test-model", timeout=5)

    result = client.complete([{"role": "user", "content": "hi"}], temperature=0.2)

    assert result == "hello"
    create.assert_called_once()
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["temperature"] == 0.2
    assert kwargs["timeout"] == 5


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_content_raises(content: str | None) -> None:
    sdk, _ = make_openai_client(content)
    client = OpenAIChatClient(client=sdk)

    with pytest.raises(AgentError, match="Пустой ответ"):
        client.complete([{"role": "user", "content": "hi"}])


def test_sdk_error_is_wrapped() -> None:
    sdk, create = make_openai_client()
    create.side_effect = RuntimeError("network down")
    client = OpenAIChatClient(client=sdk)

    with pytest.raises(AgentError) as exc_info:
        client.complete([{"role": "user", "content": "hi"}])

    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_missing_openai_package_raises(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)

    with pytest.raises(AgentError, match="openai"):
        OpenAIChatClient(api_key="key")


def test_factory_returns_none_without_configuration() -> None:
    assert create_llm_client(env={}) is None
    assert create_llm_client(provider="none", env={"OPENAI_API_KEY": "key"}) is None


def test_factory_builds_openai_client(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr("src.agent.llm.OpenAIChatClient", FakeClient)

    client = create_llm_client(
        env={
            "OPENAI_API_KEY": " secret ",
            "OPENAI_MODEL": "gpt-test",
            "OPENAI_BASE_URL": "https://example.test/v1",
        }
    )

    assert isinstance(client, FakeClient)
    assert calls == [
        {
            "api_key": "secret",
            "model": "gpt-test",
            "base_url": "https://example.test/v1",
        }
    ]


def test_factory_builds_ollama_client(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr("src.agent.llm.OpenAIChatClient", FakeClient)

    client = create_llm_client(
        env={"OLLAMA_HOST": "http://localhost:9999/", "OLLAMA_MODEL": "qwen"}
    )

    assert client is not None
    assert calls == [
        {
            "api_key": "ollama",
            "model": "qwen",
            "base_url": "http://localhost:9999/v1",
        }
    ]


def test_explicit_openai_without_key_raises() -> None:
    with pytest.raises(AgentError, match="OPENAI_API_KEY"):
        create_llm_client(provider="openai", env={})


def test_unknown_provider_raises() -> None:
    with pytest.raises(AgentError, match="провайдер"):
        create_llm_client(provider="unknown", env={})
