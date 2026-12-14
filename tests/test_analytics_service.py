from datetime import date
from decimal import Decimal

import pytest

from src.database import Database
from src.exceptions import ValidationError
from src.services.analytics_service import AnalyticsService, format_money
from src.services.expense_service import ExpenseService


@pytest.fixture
def analytics() -> AnalyticsService:
    db = Database(":memory:")
    service = ExpenseService(db)
    yield AnalyticsService(service)
    db.close()


def add(
    service: AnalyticsService,
    amount: str,
    category: str,
    day: int,
    month: int = 1,
) -> None:
    service.expenses.add(
        amount=amount,
        category=category,
        on_date=date(2024, month, day),
    )


def test_empty_month(analytics: AnalyticsService) -> None:
    report = analytics.monthly_report("2024-01")

    assert report.period == "2024-01"
    assert report.start == date(2024, 1, 1)
    assert report.end == date(2024, 1, 31)
    assert report.total == Decimal("0.00")
    assert report.count == 0
    assert report.average == Decimal("0.00")
    assert report.categories == []


def test_monthly_aggregation_excludes_other_months(analytics: AnalyticsService) -> None:
    add(analytics, "100", "Продукты питания", 1)
    add(analytics, "200", "Продукты питания", 2)
    add(analytics, "300", "Транспорт", 3)
    add(analytics, "500", "Здоровье", 1, month=2)

    report = analytics.monthly_report("2024-01")

    assert report.total == Decimal("600.00")
    assert report.count == 3
    assert report.average == Decimal("200.00")
    assert [row.category for row in report.categories] == ["Продукты питания", "Транспорт"]
    assert report.categories[0].total == Decimal("300.00")
    assert report.categories[0].count == 2
    assert report.categories[0].share == 50.0
    assert report.categories[1].share == 50.0


def test_single_expense_has_full_share(analytics: AnalyticsService) -> None:
    add(analytics, "99.90", "Здоровье", 5)

    report = analytics.monthly_report("2024-01")

    assert report.categories[0].share == 100.0


def test_shares_sum_to_100_after_rounding(analytics: AnalyticsService) -> None:
    add(analytics, "100", "Продукты питания", 1)
    add(analytics, "100", "Транспорт", 2)
    add(analytics, "100", "Здоровье", 3)

    report = analytics.monthly_report("2024-01")

    assert round(sum(row.share for row in report.categories), 1) == 100.0
    assert [row.share for row in report.categories].count(33.4) == 1


def test_invalid_period(analytics: AnalyticsService) -> None:
    with pytest.raises(ValidationError, match="YYYY-MM"):
        analytics.monthly_report("2024-13")


def test_period_with_spaces_is_normalized(analytics: AnalyticsService) -> None:
    add(analytics, "100", "Прочее", 1)

    report = analytics.monthly_report(" 2024-01 ")

    assert report.period == "2024-01"
    assert report.start == date(2024, 1, 1)


def test_to_dict(analytics: AnalyticsService) -> None:
    add(analytics, "100", "Продукты питания", 1)
    add(analytics, "200", "Транспорт", 2)

    payload = analytics.monthly_report("2024-01").to_dict()

    assert payload["period"] == "2024-01"
    assert payload["start"] == "2024-01-01"
    assert payload["end"] == "2024-01-31"
    assert payload["total"] == "300.00"
    assert payload["count"] == 2
    assert payload["average"] == "150.00"
    assert payload["categories"] == [
        {
            "category": "Транспорт",
            "total": "200.00",
            "count": 1,
            "share_percent": 66.7,
        },
        {
            "category": "Продукты питания",
            "total": "100.00",
            "count": 1,
            "share_percent": 33.3,
        },
    ]


def test_format_money() -> None:
    assert format_money(Decimal("1234.5")) == "1 234.50"
    assert format_money(Decimal("0")) == "0.00"
