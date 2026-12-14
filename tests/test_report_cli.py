import json
from datetime import date
from decimal import Decimal

import pytest

from src.cli import main
from src.database import Database
from src.models import Expense


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / "expenses.db")


def seed(
    db_path: str,
    amount: str,
    category: str,
    day: int,
    month: int = 1,
) -> int:
    with Database(db_path) as db:
        saved = db.add_expense(
            Expense(
                amount=Decimal(amount),
                category=category,
                date=date(2024, month, day),
                description="",
            )
        )
    return saved.id


def run(db_path: str, capsys, *args: str) -> tuple[int, str, str]:
    code = main(["--db", db_path, *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_report_text(db_path: str, capsys) -> None:
    seed(db_path, "100", "Продукты питания", 1)
    seed(db_path, "200", "Продукты питания", 2)
    seed(db_path, "300", "Транспорт", 3)
    seed(db_path, "500", "Здоровье", 1, month=2)

    code, out, err = run(db_path, capsys, "report", "--period", "2024-01")

    assert code == 0
    assert err == ""
    assert "Отчёт за 2024-01" in out
    assert "600.00" in out
    assert "Продукты питания" in out
    assert "Транспорт" in out
    assert "Здоровье" not in out
    assert "Итого" in out
    assert "100.0%" in out
    assert "Средний расход: 200.00" in out


def test_report_json(db_path: str, capsys) -> None:
    seed(db_path, "100", "Продукты питания", 1)
    seed(db_path, "200", "Транспорт", 2)

    code, out, err = run(db_path, capsys, "report", "--period", "2024-01", "--json")

    assert code == 0
    assert err == ""
    payload = json.loads(out)
    assert payload["period"] == "2024-01"
    assert payload["total"] == "300.00"
    assert payload["count"] == 2
    assert payload["average"] == "150.00"
    assert len(payload["categories"]) == 2


def test_report_empty_month_text(db_path: str, capsys) -> None:
    code, out, err = run(db_path, capsys, "report", "--period", "2024-03")

    assert code == 0
    assert err == ""
    assert "расходов не найдено" in out


def test_report_empty_month_json(db_path: str, capsys) -> None:
    code, out, _ = run(db_path, capsys, "report", "--period", "2024-03", "--json")

    assert code == 0
    payload = json.loads(out)
    assert payload["count"] == 0
    assert payload["total"] == "0.00"
    assert payload["average"] == "0.00"
    assert payload["categories"] == []


@pytest.mark.parametrize("period", ["2024-13", "2024-1"])
def test_report_invalid_period(db_path: str, capsys, period: str) -> None:
    code, out, err = run(db_path, capsys, "report", "--period", period)

    assert code == 2
    assert out == ""
    assert "YYYY-MM" in err


def test_report_alias(db_path: str, capsys) -> None:
    seed(db_path, "100", "Прочее", 1)

    code, out, _ = run(db_path, capsys, "monthly-report", "--period", "2024-01", "--json")

    assert code == 0
    assert json.loads(out)["total"] == "100.00"
