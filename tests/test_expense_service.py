from datetime import date
from decimal import Decimal

import pytest

from src.database import Database
from src.exceptions import NotFoundError, ValidationError
from src.services.expense_service import ExpenseService


@pytest.fixture
def service() -> ExpenseService:
    db = Database(":memory:")
    yield ExpenseService(db)
    db.close()


def test_add_and_get(service: ExpenseService) -> None:
    saved = service.add(
        amount="100.50",
        category="Продукты питания",
        on_date=date(2024, 1, 10),
        description="Магазин",
    )

    assert saved.id == 1
    assert service.get(saved.id) == saved


def test_add_uses_today_by_default(service: ExpenseService) -> None:
    saved = service.add(amount="1.00", category="Прочее")

    assert saved.date == date.today()


def test_get_missing_raises(service: ExpenseService) -> None:
    with pytest.raises(NotFoundError):
        service.get(999)


def test_list_delegates_filters(service: ExpenseService) -> None:
    service.add(amount=100, category="Транспорт", on_date=date(2024, 1, 1))
    service.add(amount=200, category="Транспорт", on_date=date(2024, 1, 2))
    service.add(amount=300, category="Здоровье", on_date=date(2024, 1, 3))

    result = service.list(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
        category="Транспорт",
    )

    assert [expense.amount for expense in result] == [Decimal("200.00"), Decimal("100.00")]


def test_edit_only_requested_fields(service: ExpenseService) -> None:
    saved = service.add(
        amount=100,
        category="Транспорт",
        on_date=date(2024, 1, 1),
        description="Такси",
    )

    updated = service.edit(saved.id, amount=250)

    assert updated.amount == Decimal("250.00")
    assert updated.category == "Транспорт"
    assert updated.date == date(2024, 1, 1)
    assert updated.description == "Такси"


def test_edit_missing_raises(service: ExpenseService) -> None:
    with pytest.raises(NotFoundError):
        service.edit(999, amount=10)


def test_edit_without_changes_raises(service: ExpenseService) -> None:
    saved = service.add(amount=10, category="Прочее", on_date=date(2024, 1, 1))

    with pytest.raises(ValidationError, match="одно поле"):
        service.edit(saved.id)


def test_delete(service: ExpenseService) -> None:
    saved = service.add(amount=10, category="Прочее", on_date=date(2024, 1, 1))

    assert service.delete(saved.id) is True
    assert service.delete(saved.id) is False
