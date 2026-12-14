"""Domain model for a single expense."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from src.exceptions import ValidationError

CATEGORIES: tuple[str, ...] = (
    "Продукты питания",
    "Транспорт",
    "Развлечения",
    "Коммунальные услуги",
    "Здоровье",
    "Образование",
    "Прочее",
)
DEFAULT_CATEGORY = "Прочее"
MAX_DESCRIPTION_LENGTH = 500
_CENT = Decimal("0.01")


def parse_date(value: str | date | datetime) -> date:
    """Convert an ISO date string or date-like object into ``date``.

    Args:
        value: A ``date``, ``datetime`` or ISO ``YYYY-MM-DD`` string.

    Raises:
        ValidationError: If the value cannot be interpreted as a date.
    """
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValidationError(
                f"Дата должна быть в формате YYYY-MM-DD, получено: {value!r}"
            ) from exc
    raise ValidationError(f"Дата должна быть строкой или date, получено: {value!r}")


def _parse_amount(value: Decimal | int | float | str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValidationError("Сумма должна быть положительным числом")
    if isinstance(value, Decimal):
        amount = value
    else:
        try:
            amount = Decimal(str(value))
        except (InvalidOperation, ValueError) as exc:
            raise ValidationError(f"Некорректная сумма: {value!r}") from exc

    if not amount.is_finite():
        raise ValidationError("Сумма должна быть конечным числом")

    exponent = amount.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        raise ValidationError("Сумма не может иметь больше двух знаков после запятой")

    amount = amount.quantize(_CENT)
    if amount <= 0:
        raise ValidationError("Сумма должна быть больше нуля")
    return amount


@dataclass
class Expense:
    """A validated expense record.

    Attributes:
        amount: Positive money value with two decimal places.
        category: One of :data:`CATEGORIES`.
        date: Calendar date of the expense.
        description: Optional free-form comment.
        id: Database identifier, ``None`` before the first save.
    """

    amount: Decimal
    category: str
    date: date
    description: str = ""
    id: int | None = None

    def __post_init__(self) -> None:
        self.amount = _parse_amount(self.amount)
        if self.category not in CATEGORIES:
            allowed = ", ".join(CATEGORIES)
            raise ValidationError(f"Категория должна быть одной из: {allowed}")
        self.date = parse_date(self.date)
        if not isinstance(self.description, str):
            raise ValidationError("Описание должно быть строкой")
        self.description = self.description.strip()
        if len(self.description) > MAX_DESCRIPTION_LENGTH:
            raise ValidationError(
                f"Описание не может быть длиннее {MAX_DESCRIPTION_LENGTH} символов"
            )
        if self.id is not None and (not isinstance(self.id, int) or self.id <= 0):
            raise ValidationError("Идентификатор расхода должен быть положительным целым")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation of the expense."""
        return {
            "id": self.id,
            "amount": f"{self.amount:.2f}",
            "category": self.category,
            "date": self.date.isoformat(),
            "description": self.description,
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Expense:
        """Build an expense from a database row."""
        return cls(
            id=row["id"],
            amount=row["amount"],
            category=row["category"],
            date=row["date"],
            description=row["description"],
        )
