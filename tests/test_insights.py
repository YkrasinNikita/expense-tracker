from datetime import date
from decimal import Decimal

import pytest

from src.agent.agent import ExpenseAgent
from src.agent.tools import GenerateInsightsTool
from src.exceptions import AgentError
from src.models import Expense


def expense(
    amount: str,
    category: str,
    day: int,
    expense_id: int | None = None,
) -> Expense:
    return Expense(
        id=expense_id,
        amount=Decimal(amount),
        category=category,
        date=date(2024, 1, day),
        description="",
    )


@pytest.fixture
def sample_expenses() -> list[Expense]:
    return [
        expense("100", "Продукты питания", 1, 1),
        expense("200", "Продукты питания", 1, 2),
        expense("300", "Транспорт", 2, 3),
        expense("400", "Здоровье", 2, 4),
    ]


def insights_response(*items: str, confidence: float = 0.8) -> str:
    import json

    return json.dumps(
        {
            "result": list(items),
            "confidence": confidence,
            "explanation": "На основе статистики",
        },
        ensure_ascii=False,
    )


def test_empty_expenses_return_empty_list(make_fake_llm) -> None:
    llm = make_fake_llm(insights_response("Не должно быть"))
    tool = GenerateInsightsTool(ExpenseAgent(llm))

    assert tool([]) == []
    assert llm.calls == []


def test_deterministic_insights(sample_expenses: list[Expense]) -> None:
    insights = GenerateInsightsTool(None)(sample_expenses)

    assert len(insights) == 4
    assert "1 000.00" in insights[0]
    assert "4 операций" in insights[0]
    assert "250.00" in insights[1]
    assert "400.00" in insights[1]
    assert "Здоровье" in insights[1]
    assert "2024-01-02" in insights[1]
    assert "«Здоровье»" in insights[2]
    assert "40.0%" in insights[2]
    assert "2" in insights[3]


def test_top_category_tie_break_is_alphabetical() -> None:
    expenses = [
        expense("300", "Транспорт", 1),
        expense("300", "Продукты питания", 2),
    ]

    insights = GenerateInsightsTool(None)(expenses)

    assert "«Продукты питания»" in insights[2]


def test_llm_insights_are_used(make_fake_llm, sample_expenses: list[Expense]) -> None:
    llm = make_fake_llm(insights_response("Инсайт от LLM", confidence=0.8))
    tool = GenerateInsightsTool(ExpenseAgent(llm))

    insights = tool(sample_expenses)

    assert insights == ["Инсайт от LLM"]
    assert len(llm.calls) == 1
    user_message = llm.calls[0][1]["content"]
    assert "statistics" in user_message
    assert "1000.00" in user_message


def test_llm_duplicate_insights_are_removed(
    make_fake_llm, sample_expenses: list[Expense]
) -> None:
    llm = make_fake_llm(insights_response("Повтор", "Повтор", "Уникальный"))
    tool = GenerateInsightsTool(ExpenseAgent(llm))

    assert tool(sample_expenses) == ["Повтор", "Уникальный"]


def test_more_than_five_llm_insights_falls_back(
    make_fake_llm, sample_expenses: list[Expense]
) -> None:
    llm = make_fake_llm(insights_response(*[f"Инсайт {index}" for index in range(6)]))
    tool = GenerateInsightsTool(ExpenseAgent(llm))

    insights = tool(sample_expenses)

    assert len(insights) == 4
    assert insights[0].startswith("Всего потрачено")


def test_too_long_llm_insight_falls_back(
    make_fake_llm, sample_expenses: list[Expense]
) -> None:
    llm = make_fake_llm(insights_response("x" * 301))
    tool = GenerateInsightsTool(ExpenseAgent(llm))

    insights = tool(sample_expenses)

    assert len(insights) == 4
    assert insights[0].startswith("Всего потрачено")


@pytest.mark.parametrize(
    "response",
    [
        '{"result": "not a list", "confidence": 0.8, "explanation": "x"}',
        '{"result": [], "confidence": 0.8, "explanation": "x"}',
        '{"result": [1, 2], "confidence": 0.8, "explanation": "x"}',
        '{"result": ["", "  "], "confidence": 0.8, "explanation": "x"}',
        '{"result": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"],'
        ' "confidence": 0.8, "explanation": "x"}',
        "not json",
    ],
)
def test_invalid_llm_result_falls_back(
    make_fake_llm,
    sample_expenses: list[Expense],
    response: str,
) -> None:
    tool = GenerateInsightsTool(ExpenseAgent(make_fake_llm(response)))

    insights = tool(sample_expenses)

    assert len(insights) == 4
    assert "Всего потрачено" in insights[0]


def test_low_confidence_llm_falls_back(make_fake_llm, sample_expenses: list[Expense]) -> None:
    llm = make_fake_llm(insights_response("Слабый инсайт", confidence=0.2))
    tool = GenerateInsightsTool(ExpenseAgent(llm))

    insights = tool(sample_expenses)

    assert "Слабый инсайт" not in insights
    assert "Всего потрачено" in insights[0]


class FailingLLM:
    def complete(self, messages, *, temperature: float = 0.0) -> str:
        raise AgentError("boom")


def test_llm_error_falls_back(sample_expenses: list[Expense]) -> None:
    tool = GenerateInsightsTool(ExpenseAgent(FailingLLM()))

    assert len(tool(sample_expenses)) == 4


def test_agent_delegates_insights(sample_expenses: list[Expense]) -> None:
    insights = ExpenseAgent(None).generate_insights(sample_expenses)

    assert len(insights) == 4
