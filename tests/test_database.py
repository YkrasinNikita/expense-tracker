from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from src.database import Database
from src.exceptions import NotFoundError, ValidationError
from src.models import Expense


@pytest.fixture
def db() -> Database:
    database = Database(":memory:")
    yield database
    database.close()


def make_expense(
    amount: str = "100.00",
    category: str = "Продукты питания",
    day: int = 10,
    description: str = "",
) -> Expense:
    return Expense(
        amount=Decimal(amount),
        category=category,
        date=date(2024, 1, day),
        description=description,
    )


def test_add_and_get_expense(db: Database) -> None:
    saved = db.add_expense(make_expense(description="Пятёрочка"))

    assert saved.id is not None
    loaded = db.get_expense(saved.id)
    assert loaded == saved


def test_get_missing_expense_returns_none(db: Database) -> None:
    assert db.get_expense(999) is None


def test_list_expenses_filters_and_orders(db: Database) -> None:
    first = db.add_expense(make_expense(day=1, category="Транспорт"))
    second = db.add_expense(make_expense(day=2, category="Транспорт"))
    db.add_expense(make_expense(day=3, category="Здоровье"))

    same_day = db.list_expenses(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
        category="Транспорт",
    )

    assert [expense.id for expense in same_day] == [second.id, first.id]
    assert len(db.list_expenses()) == 3


def test_list_expenses_accepts_iso_strings(db: Database) -> None:
    db.add_expense(make_expense(day=5))

    result = db.list_expenses(start_date="2024-01-05", end_date="2024-01-05")

    assert len(result) == 1


def test_update_expense(db: Database) -> None:
    saved = db.add_expense(make_expense())

    updated = db.update_expense(
        Expense(
            id=saved.id,
            amount=Decimal("250.50"),
            category="Развлечения",
            date=date(2024, 2, 1),
            description="Концерт",
        )
    )

    assert updated.amount == Decimal("250.50")
    assert db.get_expense(saved.id) == updated


def test_update_missing_expense_raises(db: Database) -> None:
    with pytest.raises(NotFoundError):
        db.update_expense(Expense(amount=1, category="Прочее", date=date(2024, 1, 1), id=999))


def test_delete_expense(db: Database) -> None:
    saved = db.add_expense(make_expense())

    assert db.delete_expense(saved.id) is True
    assert db.delete_expense(saved.id) is False
    assert db.get_expense(saved.id) is None


def test_data_persists_between_connections(tmp_path: Path) -> None:
    path = tmp_path / "expenses.db"
    first = Database(path)
    saved = first.add_expense(make_expense(description="Сохранить меня"))
    first.close()

    second = Database(path)
    try:
        assert second.get_expense(saved.id) == saved
    finally:
        second.close()


def test_database_creates_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "folder" / "expenses.db"
    database = Database(path)
    database.close()

    assert path.exists()


def test_invalid_date_range_is_rejected(db: Database) -> None:
    with pytest.raises(ValidationError, match="начала"):
        db.list_expenses(start_date=date(2024, 2, 1), end_date=date(2024, 1, 1))


def test_database_supports_context_manager(tmp_path: Path) -> None:
    path = tmp_path / "context.db"
    with Database(path) as database:
        saved = database.add_expense(make_expense())

    with Database(path) as reopened:
        assert reopened.get_expense(saved.id) == saved


