"""CSV import and export for expenses."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.exceptions import CSVError, ValidationError
from src.models import DEFAULT_CATEGORY, Expense
from src.services.expense_service import ExpenseService

CSV_FIELDS = ("date", "amount", "category", "description")
REQUIRED_FIELDS = frozenset({"date", "amount", "category"})
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_cell(value: str) -> str:
    """Neutralise spreadsheet formulas in user-controlled cells."""
    if value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


@dataclass(frozen=True)
class ImportIssue:
    """A single invalid CSV row."""

    row: int
    message: str


@dataclass(frozen=True)
class ImportResult:
    """Summary of an import operation."""

    imported: int
    failed: int
    issues: list[ImportIssue]


def export_expenses(expenses: Sequence[Expense], path: str | Path) -> int:
    """Write expenses to a UTF-8 CSV file and return the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = list(expenses)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for expense in rows:
            writer.writerow(
                {
                    "date": expense.date.isoformat(),
                    "amount": f"{expense.amount:.2f}",
                    "category": expense.category,
                    "description": _safe_cell(expense.description),
                }
            )
    return len(rows)


def _header_mapping(fieldnames: Sequence[str | None] | None) -> dict[str, str]:
    if not fieldnames:
        raise CSVError("CSV пуст или не содержит заголовок")
    mapping: dict[str, str] = {}
    for name in fieldnames:
        if name is None:
            continue
        cleaned = name.strip().lstrip("\ufeff").lower()
        if cleaned:
            mapping[cleaned] = name
    missing = sorted(REQUIRED_FIELDS - mapping.keys())
    if missing:
        raise CSVError(f"CSV должен содержать столбцы: {', '.join(missing)}")
    return mapping


def _parse_amount(raw: str) -> Decimal:
    cleaned = raw.replace("\u00a0", "").replace(" ", "").replace(",", ".")
    try:
        return Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValidationError(f"Некорректная сумма: {raw!r}") from exc


def _import_rows(
    reader: csv.DictReader,
    mapping: dict[str, str],
    service: ExpenseService,
) -> ImportResult:
    imported = 0
    issues: list[ImportIssue] = []
    for row_number, row in enumerate(reader, start=2):
        values = {
            field: (row.get(original) or "").strip()
            for field, original in mapping.items()
        }
        if not any(values.values()):
            continue
        try:
            amount = _parse_amount(values["amount"])
            category = values.get("category") or DEFAULT_CATEGORY
            service.add(
                amount=amount,
                category=category,
                on_date=values["date"],
                description=values.get("description", ""),
            )
        except (ValidationError, ValueError) as exc:
            issues.append(ImportIssue(row=row_number, message=str(exc)))
        else:
            imported += 1
    return ImportResult(imported=imported, failed=len(issues), issues=issues)


def import_expenses(path: str | Path, service: ExpenseService) -> ImportResult:
    """Import valid rows from a CSV file and collect invalid-row errors.

    Raises:
        CSVError: If the file cannot be read or the header is invalid.
    """
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            mapping = _header_mapping(reader.fieldnames)
            return _import_rows(reader, mapping, service)
    except OSError as exc:
        raise CSVError(f"Не удалось прочитать CSV {source}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise CSVError(f"CSV должен быть в кодировке UTF-8: {exc}") from exc
    except csv.Error as exc:
        raise CSVError(f"Некорректный CSV: {exc}") from exc
