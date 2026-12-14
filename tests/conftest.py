from collections.abc import Sequence

import pytest


class FakeLLM:
    """Deterministic LLM stub used by all agent tests."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[Sequence[dict[str, str]]] = []

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
    ) -> str:
        self.calls.append(messages)
        return self.response


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM("{}")


@pytest.fixture
def make_fake_llm():
    def factory(response: str) -> FakeLLM:
        return FakeLLM(response)

    return factory
