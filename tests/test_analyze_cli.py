from datetime import date
from decimal import Decimal

import pytest

from src.cli import main
from src.database import Database
from src.models import Expense


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / "expenses.db")


def seed(db_path: str, amount: str, day: int, category: str = "Транспорт") -> int:
    with Database(db_path) as db:
        saved = db.add_expense(
            Expense(
                amount=Decimal(amount),
                category=category,
                date=date(2024, 1, day),
                description="",
            )
        )
    return saved.id


def run(db_path: str, capsys, *args: str) -> tuple[int, str, str]:
    code = main(["--db", db_path, *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_analyze_reports_anomaly(db_path: str, capsys) -> None:
    for day in range(1, 6):
        seed(db_path, "100", day)
    anomaly_id = seed(db_path, "5000", 6)

    code, out, err = run(db_path, capsys, "analyze", "--period", "2024-01")

    assert code == 0
    assert err == ""
    assert "Аномалии" in out
    assert "5000.00" in out
    assert "Транспорт" in out
    assert f"#{anomaly_id}" in out


def test_analyze_ignores_other_months(db_path: str, capsys) -> None:
    for day in range(1, 6):
        seed(db_path, "100", day)
    seed(db_path, "5000", 6)
    with Database(db_path) as db:
        db.add_expense(
            Expense(
                amount=Decimal("9000"),
                category="Здоровье",
                date=date(2024, 2, 1),
                description="",
            )
        )

    code, out, _ = run(db_path, capsys, "analyze", "--period", "2024-01")

    assert code == 0
    assert "5000.00" in out
    assert "9000.00" not in out


def test_analyze_reports_no_anomalies(db_path: str, capsys) -> None:
    seed(db_path, "100", 1)
    seed(db_path, "110", 2)

    code, out, _ = run(db_path, capsys, "analyze", "--period", "2024-01")

    assert code == 0
    assert "Аномалий не обнаружено" in out


def test_analyze_reports_empty_month(db_path: str, capsys) -> None:
    code, out, err = run(db_path, capsys, "analyze", "--period", "2024-03")

    assert code == 0
    assert err == ""
    assert "расходов не найдено" in out


@pytest.mark.parametrize("period", ["2024-13", "2024-1"])
def test_analyze_rejects_invalid_period(db_path: str, capsys, period: str) -> None:
    code, out, err = run(db_path, capsys, "analyze", "--period", period)

    assert code == 2
    assert out == ""
    assert "YYYY-MM" in err
