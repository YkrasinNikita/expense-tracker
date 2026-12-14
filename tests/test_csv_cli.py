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
    day: int,
    month: int = 1,
    category: str = "Транспорт",
    description: str = "Поездка",
) -> int:
    with Database(db_path) as db:
        saved = db.add_expense(
            Expense(
                amount=Decimal(amount),
                category=category,
                date=date(2024, month, day),
                description=description,
            )
        )
    return saved.id


def run(db_path: str, capsys, *args: str) -> tuple[int, str, str]:
    code = main(["--db", db_path, *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_export_with_filters(db_path: str, tmp_path, capsys) -> None:
    seed(db_path, "100", 1)
    seed(db_path, "200", 2)
    seed(db_path, "300", 1, month=2)
    path = tmp_path / "export.csv"

    code, out, err = run(
        db_path,
        capsys,
        "export",
        "--output",
        str(path),
        "--from",
        "2024-01-01",
        "--to",
        "2024-01-31",
    )

    assert code == 0
    assert err == ""
    assert "Экспортировано 2" in out
    content = path.read_text(encoding="utf-8-sig")
    assert "2024-01-01,100.00" in content
    assert "2024-01-02,200.00" in content
    assert "300.00" not in content


def test_export_empty_selection_writes_header(db_path: str, tmp_path, capsys) -> None:
    path = tmp_path / "empty.csv"

    code, out, _ = run(db_path, capsys, "export", "--output", str(path))

    assert code == 0
    assert "Экспортировано 0" in out
    assert path.read_text(encoding="utf-8-sig").strip() == "date,amount,category,description"


def test_export_refuses_to_overwrite_without_force(db_path: str, tmp_path, capsys) -> None:
    seed(db_path, "100", 1)
    path = tmp_path / "existing.csv"
    path.write_text("sentinel", encoding="utf-8")

    code, out, err = run(db_path, capsys, "export", "--output", str(path))

    assert code == 2
    assert out == ""
    assert "уже существует" in err
    assert path.read_text(encoding="utf-8") == "sentinel"


def test_export_overwrites_with_force(db_path: str, tmp_path, capsys) -> None:
    seed(db_path, "100", 1)
    path = tmp_path / "existing.csv"
    path.write_text("sentinel", encoding="utf-8")

    code, out, err = run(db_path, capsys, "export", "--output", str(path), "--force")

    assert code == 0
    assert err == ""
    assert "Экспортировано 1" in out
    assert "sentinel" not in path.read_text(encoding="utf-8-sig")


def test_import_roundtrip(db_path: str, tmp_path, capsys) -> None:
    seed(db_path, "123.45", 3, category="Здоровье", description="Аптека")
    export_path = tmp_path / "roundtrip.csv"
    run(db_path, capsys, "export", "--output", str(export_path))
    target = str(tmp_path / "target.db")

    code, out, err = run(target, capsys, "import", "--input", str(export_path))

    assert code == 0
    assert err == ""
    assert "Импортировано 1, ошибок 0" in out
    code, out, _ = run(target, capsys, "list", "--json")
    payload = json.loads(out)
    assert payload[0]["amount"] == "123.45"
    assert payload[0]["category"] == "Здоровье"
    assert payload[0]["description"] == "Аптека"


def test_import_partial_failure_returns_one(db_path: str, tmp_path, capsys) -> None:
    path = tmp_path / "partial.csv"
    path.write_text(
        "date,amount,category\n"
        "2024-01-01,100.00,Прочее\n"
        "bad-date,100.00,Прочее\n",
        encoding="utf-8",
    )

    code, out, err = run(db_path, capsys, "import", "--input", str(path))

    assert code == 1
    assert "Импортировано 1, ошибок 1" in out
    assert "Строка 3" in err
    with Database(db_path) as db:
        assert len(db.list_expenses()) == 1


def test_missing_file_returns_two(db_path: str, tmp_path, capsys) -> None:
    code, out, err = run(db_path, capsys, "import", "--input", str(tmp_path / "missing.csv"))

    assert code == 2
    assert out == ""
    assert "CSV" in err


def test_command_aliases(db_path: str, tmp_path, capsys) -> None:
    seed(db_path, "50", 1)
    path = tmp_path / "alias.csv"

    export_code, _, _ = run(db_path, capsys, "export-csv", "--output", str(path))
    target = str(tmp_path / "alias-target.db")
    import_code, out, _ = run(target, capsys, "import-csv", "--input", str(path))

    assert export_code == 0
    assert import_code == 0
    assert "Импортировано 1" in out
