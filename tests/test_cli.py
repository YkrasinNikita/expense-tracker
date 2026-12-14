import json
from datetime import date
from decimal import Decimal

import pytest

from src.agent.tools import Classification
from src.cli import main
from src.database import Database


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / "expenses.db")


def run(db_path: str, capsys, *args: str) -> tuple[int, str, str]:
    code = main(["--db", db_path, *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def seed(db_path: str, **overrides: object) -> int:
    values: dict[str, object] = {
        "amount": "100.00",
        "category": "Транспорт",
        "date": date(2024, 1, 10),
        "description": "Такси",
    }
    values.update(overrides)
    with Database(db_path) as db:
        from src.models import Expense

        return db.add_expense(Expense(**values)).id  # type: ignore[arg-type]


def test_add_expense(db_path: str, capsys) -> None:
    code, out, err = run(
        db_path,
        capsys,
        "add",
        "--amount",
        "500",
        "--category",
        "Транспорт",
        "--date",
        "2024-01-10",
        "--description",
        "Такси до работы",
    )

    assert code == 0
    assert err == ""
    assert "Добавлен расход #1" in out
    assert "500.00" in out
    assert "Транспорт" in out

    with Database(db_path) as db:
        expenses = db.list_expenses()
    assert len(expenses) == 1
    assert expenses[0].amount == Decimal("500.00")


def test_add_accepts_comment_alias_and_default_date(db_path: str, capsys, monkeypatch) -> None:
    monkeypatch.setattr("src.cli._today", lambda: date(2024, 5, 6))

    code, _, _ = run(
        db_path,
        capsys,
        "add",
        "--amount",
        "15",
        "--category",
        "Прочее",
        "--comment",
        "Мелочь",
    )

    assert code == 0
    with Database(db_path) as db:
        expense = db.list_expenses()[0]
    assert expense.date == date(2024, 5, 6)
    assert expense.description == "Мелочь"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("--amount", "abc", "Ошибка"),
        ("--date", "31.01.2024", "Ошибка"),
    ],
)
def test_add_validation_errors(db_path: str, capsys, field: str, value: str, message: str) -> None:
    args = [
        "add",
        "--amount",
        "100",
        "--category",
        "Прочее",
        "--date",
        "2024-01-01",
    ]
    args[args.index(field) + 1] = value

    code, out, err = run(db_path, capsys, *args)

    assert code == 2
    assert out == ""
    assert message in err
    assert "Traceback" not in err


def test_list_expenses_with_filters(db_path: str, capsys) -> None:
    seed(db_path, date=date(2024, 1, 1), description="Старое такси")
    seed(db_path, date=date(2024, 1, 2), description="Новое такси")
    seed(
        db_path,
        date=date(2024, 1, 2),
        category="Здоровье",
        description="Аптека",
    )

    code, out, err = run(
        db_path,
        capsys,
        "list",
        "--from",
        "2024-01-01",
        "--to",
        "2024-01-02",
        "--category",
        "Транспорт",
    )

    assert code == 0
    assert err == ""
    assert "Новое такси" in out
    assert "Старое такси" in out
    assert "Аптека" not in out
    assert out.index("Новое такси") < out.index("Старое такси")


def test_list_json(db_path: str, capsys) -> None:
    seed(db_path)

    code, out, _ = run(db_path, capsys, "list", "--json")

    assert code == 0
    payload = json.loads(out)
    assert payload[0]["amount"] == "100.00"
    assert payload[0]["category"] == "Транспорт"
    assert payload[0]["date"] == "2024-01-10"


def test_list_empty(db_path: str, capsys) -> None:
    code, out, err = run(db_path, capsys, "list")

    assert code == 0
    assert "Расходов не найдено" in out
    assert err == ""


def test_edit_changes_only_requested_field(db_path: str, capsys) -> None:
    expense_id = seed(db_path)

    code, out, err = run(db_path, capsys, "edit", str(expense_id), "--amount", "550")

    assert code == 0
    assert "обновлён" in out
    assert err == ""
    with Database(db_path) as db:
        expense = db.get_expense(expense_id)
    assert expense is not None
    assert expense.amount == Decimal("550.00")
    assert expense.category == "Транспорт"
    assert expense.description == "Такси"


def test_edit_all_fields(db_path: str, capsys) -> None:
    expense_id = seed(db_path)

    code, _, _ = run(
        db_path,
        capsys,
        "edit",
        str(expense_id),
        "--category",
        "Развлечения",
        "--date",
        "2024-02-03",
        "--description",
        "Кино",
    )

    assert code == 0
    with Database(db_path) as db:
        expense = db.get_expense(expense_id)
    assert expense is not None
    assert expense.category == "Развлечения"
    assert expense.date == date(2024, 2, 3)
    assert expense.description == "Кино"


def test_edit_missing_expense(db_path: str, capsys) -> None:
    code, out, err = run(db_path, capsys, "edit", "999", "--amount", "10")

    assert code == 2
    assert out == ""
    assert "не найден" in err


def test_edit_without_fields_is_rejected(db_path: str, capsys) -> None:
    expense_id = seed(db_path)

    code, out, err = run(db_path, capsys, "edit", str(expense_id))

    assert code == 2
    assert out == ""
    assert "одно поле" in err


def test_delete_expense(db_path: str, capsys) -> None:
    expense_id = seed(db_path)

    code, out, err = run(db_path, capsys, "delete", str(expense_id))

    assert code == 0
    assert "удалён" in out
    assert err == ""
    with Database(db_path) as db:
        assert db.get_expense(expense_id) is None


def test_delete_missing_expense(db_path: str, capsys) -> None:
    code, out, err = run(db_path, capsys, "delete", "999")

    assert code == 2
    assert out == ""
    assert "не найден" in err


def test_db_env_variable_is_used(tmp_path, capsys, monkeypatch) -> None:
    path = tmp_path / "from-env.db"
    monkeypatch.setenv("EXPENSE_TRACKER_DB", str(path))

    code = main(["add", "--amount", "10", "--category", "Прочее"])

    assert code == 0
    assert path.exists()


def test_add_without_category_uses_heuristic(db_path: str, capsys, monkeypatch) -> None:
    monkeypatch.setenv("EXPENSE_LLM_PROVIDER", "none")

    code, out, err = run(
        db_path,
        capsys,
        "add",
        "--amount",
        "500",
        "--description",
        "Яндекс.Такси от дома до работы",
    )

    assert code == 0
    assert err == ""
    assert "авто" in out
    with Database(db_path) as db:
        assert db.list_expenses()[0].category == "Транспорт"


def test_add_without_category_uses_agent(db_path: str, capsys, monkeypatch) -> None:
    class StubAgent:
        def classify_expense(self, description: str) -> Classification:
            assert description == "Аптека"
            return Classification("Здоровье", 0.95, "Модель", "llm")

    monkeypatch.setattr("src.cli.create_agent", lambda: StubAgent())

    code, out, _ = run(
        db_path,
        capsys,
        "add",
        "--amount",
        "300",
        "--description",
        "Аптека",
    )

    assert code == 0
    assert "авто" in out
    with Database(db_path) as db:
        assert db.list_expenses()[0].category == "Здоровье"


def test_add_with_explicit_category_does_not_create_agent(
    db_path: str, capsys, monkeypatch
) -> None:
    def fail() -> None:
        raise AssertionError("agent must not be created")

    monkeypatch.setattr("src.cli.create_agent", fail)

    code, _, _ = run(
        db_path,
        capsys,
        "add",
        "--amount",
        "300",
        "--category",
        "Здоровье",
        "--description",
        "Аптека",
    )

    assert code == 0


def test_add_without_category_and_description_is_rejected(db_path: str, capsys) -> None:
    code, out, err = run(db_path, capsys, "add", "--amount", "500")

    assert code == 2
    assert out == ""
    assert "Укажите --category или --description" in err
