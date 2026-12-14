"""SQLite persistence layer for expenses."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

from src.exceptions import NotFoundError, ValidationError
from src.models import Expense, parse_date

_SCHEMA = """
CREATE TABLE IF NOT EXISTS expenses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    amount TEXT NOT NULL,
    category TEXT NOT NULL,
    date TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_expenses_date ON expenses(date);
CREATE INDEX IF NOT EXISTS idx_expenses_category ON expenses(category);
"""


class Database:
    """A thin repository around a SQLite database."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.row_factory = sqlite3.Row
        self.initialize()

    def initialize(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._connection:
            self._connection.executescript(_SCHEMA)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def add_expense(self, expense: Expense) -> Expense:
        """Insert a new expense and return it with an assigned id."""
        with self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO expenses (amount, category, date, description)
                VALUES (?, ?, ?, ?)
                """,
                (
                    f"{expense.amount:.2f}",
                    expense.category,
                    expense.date.isoformat(),
                    expense.description,
                ),
            )
        return replace(expense, id=int(cursor.lastrowid))

    def get_expense(self, expense_id: int) -> Expense | None:
        """Return a single expense by id, or ``None`` if it does not exist."""
        row = self._connection.execute(
            "SELECT id, amount, category, date, description FROM expenses WHERE id = ?",
            (expense_id,),
        ).fetchone()
        return Expense.from_row(row) if row is not None else None

    def list_expenses(
        self,
        start_date: str | date | None = None,
        end_date: str | date | None = None,
        category: str | None = None,
    ) -> list[Expense]:
        """Return expenses filtered by an inclusive date range and category.

        Results are ordered by date descending, then by id descending.
        """
        clauses: list[str] = []
        params: list[str] = []
        start = parse_date(start_date) if start_date is not None else None
        end = parse_date(end_date) if end_date is not None else None
        if start is not None and end is not None and start > end:
            raise ValidationError("Дата начала не может быть позже даты окончания")
        if start is not None:
            clauses.append("date >= ?")
            params.append(start.isoformat())
        if end is not None:
            clauses.append("date <= ?")
            params.append(end.isoformat())
        if category is not None:
            clauses.append("category = ?")
            params.append(category)

        query = "SELECT id, amount, category, date, description FROM expenses"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY date DESC, id DESC"

        rows: Sequence[sqlite3.Row] = self._connection.execute(query, params).fetchall()
        return [Expense.from_row(row) for row in rows]

    def update_expense(self, expense: Expense) -> Expense:
        """Replace all mutable fields of an existing expense."""
        if expense.id is None:
            raise ValidationError("Для обновления расхода нужен идентификатор")
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE expenses
                   SET amount = ?, category = ?, date = ?, description = ?
                 WHERE id = ?
                """,
                (
                    f"{expense.amount:.2f}",
                    expense.category,
                    expense.date.isoformat(),
                    expense.description,
                    expense.id,
                ),
            )
        if cursor.rowcount == 0:
            raise NotFoundError(f"Расход с id={expense.id} не найден")
        return expense

    def delete_expense(self, expense_id: int) -> bool:
        """Delete an expense and report whether a row was removed."""
        with self._connection:
            cursor = self._connection.execute(
                "DELETE FROM expenses WHERE id = ?", (expense_id,)
            )
        return cursor.rowcount > 0

    def count(self) -> int:
        """Return the total number of stored expenses."""
        row = self._connection.execute("SELECT COUNT(*) AS total FROM expenses").fetchone()
        return int(row["total"])
