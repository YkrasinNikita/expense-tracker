from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from src.database import Database
from src.exceptions import CSVError
from src.models import Expense
from src.services.csv_service import export_expenses, import_expenses
from src.services.expense_service import ExpenseService


@pytest.fixture
def service() -> ExpenseService:
    db = Database(":memory:")
    yield ExpenseService(db)
    db.close()


def make_expense(
    amount: str = "100.00",
    category: str = "Продукты питания",
    day: int = 10,
    description: str = "Магазин",
) -> Expense:
    return Expense(
        amount=Decimal(amount),
        category=category,
        date=date(2024, 1, day),
        description=description,
    )


def test_export_writes_header_and_rows(tmp_path: Path, service: ExpenseService) -> None:
    service.add(amount="100.00", category="Продукты питания", on_date=date(2024, 1, 1))
    service.add(
        amount="250.50",
        category="Транспорт",
        on_date=date(2024, 1, 2),
        description="Такси",
    )
    path = tmp_path / "out.csv"

    count = export_expenses(service.list(), path)

    assert count == 2
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0] == "date,amount,category,description"
    assert "2024-01-02,250.50,Транспорт,Такси" in lines


def test_export_creates_parent_directory(tmp_path: Path, service: ExpenseService) -> None:
    path = tmp_path / "nested" / "dir" / "out.csv"

    assert export_expenses([], path) == 0
    assert path.exists()


def test_export_escapes_formula_injection(
    tmp_path: Path, service: ExpenseService
) -> None:
    service.add(
        amount="10.00",
        category="Прочее",
        on_date=date(2024, 1, 1),
        description="=SUM(A1:A2)",
    )
    path = tmp_path / "formula.csv"

    export_expenses(service.list(), path)

    content = path.read_text(encoding="utf-8-sig")
    assert "'=SUM(A1:A2)" in content


def test_round_trip(tmp_path: Path, service: ExpenseService) -> None:
    service.add(
        amount="99.90",
        category="Здоровье",
        on_date=date(2024, 2, 3),
        description="Аптека",
    )
    path = tmp_path / "expenses.csv"
    export_expenses(service.list(), path)

    target_db = Database(":memory:")
    target = ExpenseService(target_db)
    try:
        result = import_expenses(path, target)
        imported = target.list()
    finally:
        target_db.close()

    assert result.imported == 1
    assert result.failed == 0
    assert imported[0].amount == Decimal("99.90")
    assert imported[0].category == "Здоровье"
    assert imported[0].description == "Аптека"


def test_import_without_description_column(tmp_path: Path, service: ExpenseService) -> None:
    path = tmp_path / "minimal.csv"
    path.write_text("date,amount,category\n2024-01-05,10.50,Прочее\n", encoding="utf-8")

    result = import_expenses(path, service)

    assert result.imported == 1
    assert result.failed == 0
    assert service.list()[0].description == ""


def test_import_empty_category_defaults_to_other(
    tmp_path: Path, service: ExpenseService
) -> None:
    path = tmp_path / "empty-category.csv"
    path.write_text("date,amount,category\n2024-01-05,10.50,\n", encoding="utf-8")

    result = import_expenses(path, service)

    assert result.imported == 1
    assert service.list()[0].category == "Прочее"


def test_import_collects_row_errors(tmp_path: Path, service: ExpenseService) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(
        "date,amount,category,description\n"
        "2024-01-01,100.00,Прочее,ok\n"
        "31.01.2024,100.00,Прочее,bad date\n"
        "2024-01-02,abc,Прочее,bad amount\n"
        "2024-01-03,50.00,Еда,bad category\n"
        f"2024-01-04,70.00,Здоровье,{'x' * 501}\n",
        encoding="utf-8",
    )

    result = import_expenses(path, service)

    assert result.imported == 1
    assert result.failed == 4
    assert [issue.row for issue in result.issues] == [3, 4, 5, 6]
    assert len(service.list()) == 1


def test_import_skips_blank_lines(tmp_path: Path, service: ExpenseService) -> None:
    path = tmp_path / "blank.csv"
    path.write_text(
        "date,amount,category\n\n2024-01-01,10.00,Прочее\n\n",
        encoding="utf-8",
    )

    result = import_expenses(path, service)

    assert result.imported == 1
    assert result.failed == 0


def test_import_handles_bom(tmp_path: Path, service: ExpenseService) -> None:
    path = tmp_path / "bom.csv"
    path.write_text(
        "date,amount,category\n2024-01-01,10.00,Прочее\n",
        encoding="utf-8-sig",
    )

    assert import_expenses(path, service).imported == 1


def test_import_accepts_decimal_comma_and_spaces(
    tmp_path: Path, service: ExpenseService
) -> None:
    path = tmp_path / "comma.csv"
    path.write_text(
        'date,amount,category\n2024-01-01,"1 234,56",Прочее\n',
        encoding="utf-8",
    )

    result = import_expenses(path, service)

    assert result.imported == 1
    assert service.list()[0].amount == Decimal("1234.56")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "amount,category\n10.00,Прочее\n",
        "date,category\n2024-01-01,Прочее\n",
    ],
)
def test_invalid_header_raises(tmp_path: Path, service: ExpenseService, content: str) -> None:
    path = tmp_path / "bad-header.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(CSVError):
        import_expenses(path, service)


def test_missing_file_raises(tmp_path: Path, service: ExpenseService) -> None:
    with pytest.raises(CSVError, match="CSV"):
        import_expenses(tmp_path / "missing.csv", service)
