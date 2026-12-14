from datetime import date
from decimal import Decimal

from src.agent.agent import ExpenseAgent
from src.agent.tools import Anomaly, DetectAnomaliesTool
from src.models import Expense


def expense(
    amount: str,
    category: str = "Транспорт",
    day: int = 1,
    expense_id: int | None = None,
) -> Expense:
    return Expense(
        id=expense_id,
        amount=Decimal(amount),
        category=category,
        date=date(2024, 1, day),
        description="",
    )


def test_empty_list_returns_no_anomalies() -> None:
    assert DetectAnomaliesTool()([]) == []


def test_small_normal_list_has_no_anomalies() -> None:
    expenses = [expense("100"), expense("110", day=2)]

    assert DetectAnomaliesTool()(expenses) == []


def test_category_outlier_is_detected() -> None:
    expenses = [expense("100", day=index) for index in range(1, 6)]
    expenses.append(expense("2000", day=6, expense_id=42))

    anomalies = DetectAnomaliesTool()(expenses)

    assert len(anomalies) == 1
    anomaly = anomalies[0]
    assert anomaly.expense_id == 42
    assert anomaly.amount == Decimal("2000.00")
    assert anomaly.category == "Транспорт"
    assert anomaly.severity == "high"
    assert "медианы" in anomaly.reason


def test_overall_iqr_outlier_is_detected() -> None:
    expenses = [
        expense("100", category="Продукты питания", day=1, expense_id=1),
        expense("200", category="Транспорт", day=2, expense_id=2),
        expense("300", category="Здоровье", day=3, expense_id=3),
        expense("4000", category="Развлечения", day=4, expense_id=4),
    ]

    anomalies = DetectAnomaliesTool()(expenses)

    assert [item.expense_id for item in anomalies] == [4]
    assert anomalies[0].severity == "medium"
    assert "IQR" in anomalies[0].reason
    assert anomalies[0].reason.encode("cp1251")


def test_small_category_outlier_is_detected_by_median() -> None:
    expenses = [
        expense("100", category="Транспорт", day=1, expense_id=1),
        expense("100", category="Транспорт", day=2, expense_id=2),
        expense("100", category="Транспорт", day=3, expense_id=3),
        expense("5000", category="Транспорт", day=4, expense_id=4),
    ]
    expenses.extend(
        expense("100", category="Продукты питания", day=5, expense_id=index)
        for index in range(10, 20)
    )

    anomalies = DetectAnomaliesTool()(expenses)

    assert [item.expense_id for item in anomalies] == [4]
    assert anomalies[0].severity == "high"
    assert "медианы" in anomalies[0].reason


def test_anomaly_is_not_duplicated_when_both_rules_match() -> None:
    expenses = [
        expense("10", category="Транспорт", day=1, expense_id=1),
        expense("100", category="Транспорт", day=2, expense_id=2),
        expense("100", category="Транспорт", day=3, expense_id=3),
        expense("110", category="Транспорт", day=4, expense_id=4),
        expense("5000", category="Транспорт", day=5, expense_id=5),
    ]

    anomalies = DetectAnomaliesTool()(expenses)

    assert [item.expense_id for item in anomalies] == [5]


def test_anomalies_are_sorted_by_amount_descending() -> None:
    expenses = [expense("100", category="Транспорт", day=index) for index in range(1, 6)]
    expenses.append(expense("3000", category="Транспорт", day=6, expense_id=6))
    expenses.extend(
        expense("100", category="Здоровье", day=index) for index in range(1, 6)
    )
    expenses.append(expense("9000", category="Здоровье", day=7, expense_id=12))

    anomalies = DetectAnomaliesTool()(expenses)

    assert [item.amount for item in anomalies] == [Decimal("9000.00"), Decimal("3000.00")]


def test_outlier_in_small_category_is_detected_by_global_median() -> None:
    expenses = [
        expense("100", category="Продукты питания", day=1, expense_id=1),
        expense("100", category="Здоровье", day=2, expense_id=2),
        expense("100", category="Развлечения", day=3, expense_id=3),
        expense("100", category="Транспорт", day=4, expense_id=4),
        expense("5000", category="Транспорт", day=5, expense_id=5),
    ]

    anomalies = DetectAnomaliesTool()(expenses)

    assert [item.expense_id for item in anomalies] == [5]
    assert anomalies[0].severity == "high"
    assert "всех расходов" in anomalies[0].reason


def test_anomaly_to_dict() -> None:
    anomaly = Anomaly(
        expense_id=7,
        date=date(2024, 1, 9),
        amount=Decimal("500.00"),
        category="Здоровье",
        reason="Причина",
        severity="high",
    )

    assert anomaly.to_dict() == {
        "expense_id": 7,
        "date": "2024-01-09",
        "amount": "500.00",
        "category": "Здоровье",
        "reason": "Причина",
        "severity": "high",
    }


def test_tool_is_callable() -> None:
    tool = DetectAnomaliesTool()

    assert tool([]) == []


def test_agent_delegates_detection() -> None:
    expenses = [expense("100", day=index) for index in range(1, 6)]
    expenses.append(expense("2000", day=6, expense_id=9))

    anomalies = ExpenseAgent(None).detect_anomalies(expenses)

    assert anomalies[0].expense_id == 9
