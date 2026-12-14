from datetime import date, datetime
from decimal import Decimal

import pytest

from src.exceptions import ValidationError
from src.models import CATEGORIES, Expense, parse_date


def test_valid_expense_normalizes_amount_and_date() -> None:
    expense = Expense(
        amount="10.5",
        category="Транспорт",
        date="2024-01-10",
        description="  Такси  ",
    )

    assert expense.amount == Decimal("10.50")
    assert expense.date == date(2024, 1, 10)
    assert expense.description == "Такси"
    assert expense.id is None


@pytest.mark.parametrize("amount", [0, -1, "abc", "1.234", None])
def test_invalid_amount_is_rejected(amount: object) -> None:
    with pytest.raises(ValidationError):
        Expense(amount=amount, category="Прочее", date=date(2024, 1, 1))


@pytest.mark.parametrize("amount", ["NaN", "Infinity", "-Infinity", Decimal("NaN")])
def test_non_finite_amount_is_rejected(amount: object) -> None:
    with pytest.raises(ValidationError, match="конечным"):
        Expense(amount=amount, category="Прочее", date=date(2024, 1, 1))


def test_unknown_category_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Категория"):
        Expense(amount=1, category="Еда", date=date(2024, 1, 1))


def test_invalid_date_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Дата"):
        Expense(amount=1, category="Прочее", date="31.01.2024")


def test_datetime_is_converted_to_date() -> None:
    assert parse_date(datetime(2024, 1, 2, 15, 30)) == date(2024, 1, 2)


def test_description_is_limited_to_500_characters() -> None:
    with pytest.raises(ValidationError, match="500"):
        Expense(
            amount=1,
            category="Прочее",
            date=date(2024, 1, 1),
            description="x" * 501,
        )


def test_to_dict_returns_json_friendly_values() -> None:
    expense = Expense(
        id=7,
        amount=Decimal("15.00"),
        category="Здоровье",
        date=date(2024, 2, 3),
        description="Аптека",
    )

    assert expense.to_dict() == {
        "id": 7,
        "amount": "15.00",
        "category": "Здоровье",
        "date": "2024-02-03",
        "description": "Аптека",
    }


def test_from_row_restores_expense() -> None:
    expense = Expense.from_row(
        {
            "id": 3,
            "amount": "99.90",
            "category": "Развлечения",
            "date": "2024-03-04",
            "description": "Кино",
        }
    )

    assert expense.id == 3
    assert expense.amount == Decimal("99.90")
    assert expense.date == date(2024, 3, 4)


def test_categories_are_unique_and_contain_default() -> None:
    assert len(CATEGORIES) == len(set(CATEGORIES))
    assert "Прочее" in CATEGORIES
