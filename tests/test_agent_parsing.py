import pytest

from src.agent.parsing import AgentResponse, parse_agent_response
from src.exceptions import AgentError


def test_parse_plain_json() -> None:
    response = parse_agent_response(
        '{"result": "Транспорт", "confidence": 0.9, "explanation": "Такси"}'
    )

    assert response == AgentResponse(result="Транспорт", confidence=0.9, explanation="Такси")


def test_parse_fenced_json() -> None:
    raw = """Вот результат:
```json
{"result": ["a", "b"], "confidence": 1, "explanation": "Список"}
```
"""

    response = parse_agent_response(raw)

    assert response.result == ["a", "b"]
    assert response.confidence == 1.0


def test_parse_fenced_without_language() -> None:
    raw = '```\n{"result": 5, "confidence": 0.0, "explanation": "Число"}\n```'

    assert parse_agent_response(raw).result == 5


def test_parse_json_with_surrounding_text() -> None:
    raw = 'Ответ модели: {"result": "Прочее", "confidence": 0.5, "explanation": "Нет данных"} конец'

    assert parse_agent_response(raw).result == "Прочее"


def test_parse_json_after_braces_in_prose() -> None:
    raw = (
        "Используй формат {amount} и верни объект: "
        '{"result": "Транспорт", "confidence": 0.8, "explanation": "Такси"}'
    )

    response = parse_agent_response(raw)

    assert response.result == "Транспорт"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not json",
        "[]",
        '{"confidence": 0.5, "explanation": "x"}',
        '{"result": "x", "explanation": "x"}',
        '{"result": "x", "confidence": 0.5}',
        '{"result": "x", "confidence": 1.5, "explanation": "x"}',
        '{"result": "x", "confidence": -0.1, "explanation": "x"}',
        '{"result": "x", "confidence": "0.5", "explanation": "x"}',
        '{"result": "x", "confidence": true, "explanation": "x"}',
        '{"result": null, "confidence": 0.5, "explanation": "x"}',
        '{"result": "x", "confidence": 0.5, "explanation": ""}',
        '{"result": "x", "confidence": 0.5, "explanation": 42}',
    ],
)
def test_invalid_response_is_rejected(raw: str) -> None:
    with pytest.raises(AgentError):
        parse_agent_response(raw)


def test_invalid_json_reports_reason() -> None:
    with pytest.raises(AgentError, match="JSON"):
        parse_agent_response("{broken")
