"""Business logic for expense CRUD operations."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal

from src.database import Database
from src.exceptions import NotFoundError, ValidationError
from src.models import Expense


class ExpenseService:
    """Application service around the expense repository."""

    def __init__(self, database: Database) -> None:
        self._database = database

    def add(
        self,
        amount: Decimal | int | float | str,
        category: str,
        on_date: date | str | None = None,
        description: str = "",
    ) -> Expense:
        """Validate and persist a new expense."""
        expense = Expense(
            amount=amount,
            category=category,
            date=on_date if on_date is not None else date.today(),
            description=description,
        )
        return self._database.add_expense(expense)

    def get(self, expense_id: int) -> Expense:
        """Return an expense or raise :class:`NotFoundError`."""
        expense = self._database.get_expense(expense_id)
        if expense is None:
            raise NotFoundError(f"Расход с id={expense_id} не найден")
        return expense

    def list(
        self,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        category: str | None = None,
    ) -> list[Expense]:
        """Return expenses matching the supplied filters."""
        return self._database.list_expenses(
            start_date=start_date,
            end_date=end_date,
            category=category,
        )

    def edit(
        self,
        expense_id: int,
        amount: Decimal | int | float | str | None = None,
        category: str | None = None,
        on_date: date | str | None = None,
        description: str | None = None,
    ) -> Expense:
        """Update only the supplied fields of an existing expense."""
        current = self.get(expense_id)
        changes: dict[str, object] = {}
        if amount is not None:
            changes["amount"] = amount
        if category is not None:
            changes["category"] = category
        if on_date is not None:
            changes["date"] = on_date
        if description is not None:
            changes["description"] = description
        if not changes:
            raise ValidationError("Нужно указать хотя бы одно поле для изменения")
        updated = replace(current, **changes)
        return self._database.update_expense(updated)

    def delete(self, expense_id: int) -> bool:
        """Delete an expense and report whether it existed."""
        return self._database.delete_expense(expense_id)
