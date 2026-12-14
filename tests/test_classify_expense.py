import pytest

from src.agent.agent import ExpenseAgent
from src.agent.tools import (
    Classification,
    ClassifyExpenseTool,
    HeuristicClassifier,
    normalize_category,
)
from src.exceptions import AgentError


def classification_response(category: str, confidence: float = 0.9) -> str:
    return (
        f'{{"result": "{category}", "confidence": {confidence}, '
        f'"explanation": "Определено моделью"}}'
    )


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("Яндекс.Такси от дома до работы", "Транспорт"),
        ("Пятёрочка, продукты на неделю", "Продукты питания"),
        ("Аптека 36,6", "Здоровье"),
        ("Билеты в кино", "Развлечения"),
        ("ЖКХ за январь", "Коммунальные услуги"),
        ("Курс по Python", "Образование"),
        ("Что-то непонятное", "Прочее"),
    ],
)
def test_heuristic_classifies_known_examples(description: str, expected: str) -> None:
    result = HeuristicClassifier().classify(description)

    assert result.category == expected
    assert result.source == "heuristic"


def test_heuristic_confidence_for_match_and_unknown() -> None:
    classifier = HeuristicClassifier()

    assert classifier.classify("Такси").confidence == 0.85
    assert classifier.classify("неизвестно").confidence == 0.3


def test_heuristic_empty_description() -> None:
    result = HeuristicClassifier().classify("   ")

    assert result == Classification(
        category="Прочее",
        confidence=0.0,
        explanation="Пустое описание",
        source="heuristic",
    )


def test_heuristic_is_case_insensitive_and_ignores_yo() -> None:
    result = HeuristicClassifier().classify("ПЯТЁРОЧКА")

    assert result.category == "Продукты питания"


@pytest.mark.parametrize("description", ["таксидермия", "медицина", "кинофестиваль"])
def test_heuristic_does_not_match_inside_words(description: str) -> None:
    result = HeuristicClassifier().classify(description)

    assert result.category == "Прочее"
    assert result.confidence == 0.3


def test_heuristic_prefers_longer_keyword() -> None:
    result = HeuristicClassifier().classify("такси до кафе")

    assert result.category == "Транспорт"
    assert "такси" in result.explanation


def test_normalize_category() -> None:
    assert normalize_category(" транспорт ") == "Транспорт"
    assert normalize_category("Транспорт.") == "Транспорт"
    assert normalize_category("ЗДОРОВЬЕ") == "Здоровье"
    assert normalize_category("Еда") == "Продукты питания"
    assert normalize_category("Медицина") == "Здоровье"
    assert normalize_category("Космос") is None


def test_llm_classification(make_fake_llm) -> None:
    llm = make_fake_llm(classification_response("Здоровье", 0.91))
    tool = ClassifyExpenseTool(ExpenseAgent(llm))

    result = tool.classify("Аптека")

    assert result == Classification(
        category="Здоровье",
        confidence=0.91,
        explanation="Определено моделью",
        source="llm",
    )
    assert llm.calls


def test_invalid_llm_category_falls_back(make_fake_llm) -> None:
    llm = make_fake_llm(classification_response("Космос", 0.9))
    tool = ClassifyExpenseTool(ExpenseAgent(llm))

    result = tool.classify("Пятёрочка")

    assert result.category == "Продукты питания"
    assert result.source == "heuristic"


def test_llm_category_alias_is_accepted(make_fake_llm) -> None:
    llm = make_fake_llm(classification_response("Еда", 0.9))
    tool = ClassifyExpenseTool(ExpenseAgent(llm))

    result = tool.classify("Пятёрочка")

    assert result.category == "Продукты питания"
    assert result.source == "llm"


class FailingLLM:
    def complete(self, messages, *, temperature: float = 0.0) -> str:
        raise AgentError("boom")


def test_llm_error_falls_back() -> None:
    tool = ClassifyExpenseTool(ExpenseAgent(FailingLLM()))

    result = tool.classify("Такси")

    assert result.category == "Транспорт"
    assert result.source == "heuristic"


def test_invalid_json_falls_back(make_fake_llm) -> None:
    llm = make_fake_llm("not json")
    tool = ClassifyExpenseTool(ExpenseAgent(llm))

    assert tool.classify("Аптека").category == "Здоровье"


def test_low_confidence_llm_prefers_heuristic(make_fake_llm) -> None:
    llm = make_fake_llm(classification_response("Прочее", 0.2))
    tool = ClassifyExpenseTool(ExpenseAgent(llm))

    result = tool.classify("Такси")

    assert result.category == "Транспорт"
    assert result.source == "heuristic"


def test_empty_description_does_not_call_llm(make_fake_llm) -> None:
    llm = make_fake_llm(classification_response("Транспорт"))
    tool = ClassifyExpenseTool(ExpenseAgent(llm))

    result = tool.classify("")

    assert result.category == "Прочее"
    assert llm.calls == []


def test_tool_without_agent_uses_heuristic() -> None:
    tool = ClassifyExpenseTool(None)

    assert tool.classify("Аптека").category == "Здоровье"


def test_tool_is_callable(make_fake_llm) -> None:
    tool = ClassifyExpenseTool(ExpenseAgent(make_fake_llm(classification_response("Транспорт"))))

    assert tool("Такси").category == "Транспорт"


def test_agent_classify_expense_uses_tool(make_fake_llm) -> None:
    agent = ExpenseAgent(make_fake_llm(classification_response("Образование")))

    assert agent.classify_expense("Курс").category == "Образование"
