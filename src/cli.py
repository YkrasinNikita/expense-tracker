"""Command-line interface for the expense tracker."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path

from src.agent.agent import create_agent
from src.database import Database
from src.exceptions import ExpenseTrackerError, NotFoundError, ValidationError
from src.models import CATEGORIES, Expense, parse_date
from src.services.analytics_service import AnalyticsService, format_money
from src.services.csv_service import export_expenses, import_expenses
from src.services.expense_service import ExpenseService
from src.services.periods import month_bounds

DEFAULT_DB_PATH = Path.home() / ".expense-tracker" / "expenses.db"


def _today() -> date:
    """Return today's date; separated for deterministic tests."""
    return date.today()


def resolve_db_path(value: str | None) -> str:
    """Resolve the database path from CLI, environment or default location."""
    if value:
        return value
    return os.getenv("EXPENSE_TRACKER_DB", str(DEFAULT_DB_PATH))


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all core subcommands."""
    parser = argparse.ArgumentParser(
        prog="expense-tracker",
        description="CLI-трекер расходов с ИИ-аналитикой",
    )
    parser.add_argument("--db", help="путь к SQLite-базе")
    subparsers = parser.add_subparsers(dest="command", required=True)

    add = subparsers.add_parser("add", help="добавить расход")
    add.add_argument("--amount", required=True, help="сумма расхода")
    add.add_argument(
        "--category",
        choices=CATEGORIES,
        help="категория (если не указана, определится автоматически)",
    )
    add.add_argument("--date", help="дата в формате YYYY-MM-DD (по умолчанию сегодня)")
    add.add_argument(
        "--description",
        "--comment",
        dest="description",
        default="",
        help="комментарий к расходу",
    )
    add.set_defaults(handler=_cmd_add)

    list_cmd = subparsers.add_parser("list", help="показать расходы")
    list_cmd.add_argument("--from", dest="start_date", help="начало периода")
    list_cmd.add_argument("--to", dest="end_date", help="конец периода")
    list_cmd.add_argument("--category", choices=CATEGORIES, help="фильтр по категории")
    list_cmd.add_argument("--json", action="store_true", help="вывод в JSON")
    list_cmd.set_defaults(handler=_cmd_list)

    edit = subparsers.add_parser("edit", help="изменить расход")
    edit.add_argument("id", type=int, help="id расхода")
    edit.add_argument("--amount", help="новая сумма")
    edit.add_argument("--category", choices=CATEGORIES, help="новая категория")
    edit.add_argument("--date", help="новая дата YYYY-MM-DD")
    edit.add_argument("--description", "--comment", dest="description", help="новый комментарий")
    edit.set_defaults(handler=_cmd_edit)

    delete = subparsers.add_parser("delete", help="удалить расход")
    delete.add_argument("id", type=int, help="id расхода")
    delete.set_defaults(handler=_cmd_delete)

    analyze = subparsers.add_parser("analyze", help="найти аномалии и инсайты за месяц")
    analyze.add_argument("--period", required=True, help="период в формате YYYY-MM")
    analyze.add_argument("--json", action="store_true", help="вывод в JSON")
    analyze.set_defaults(handler=_cmd_analyze)

    export = subparsers.add_parser(
        "export",
        aliases=["export-csv"],
        help="экспортировать расходы в CSV",
    )
    export.add_argument("--output", required=True, help="путь к CSV-файлу")
    export.add_argument("--from", dest="start_date", help="начало периода")
    export.add_argument("--to", dest="end_date", help="конец периода")
    export.add_argument("--category", choices=CATEGORIES, help="фильтр по категории")
    export.add_argument("--force", action="store_true", help="перезаписать существующий файл")
    export.set_defaults(handler=_cmd_export)

    import_cmd = subparsers.add_parser(
        "import",
        aliases=["import-csv"],
        help="импортировать расходы из CSV",
    )
    import_cmd.add_argument("--input", required=True, help="путь к CSV-файлу")
    import_cmd.set_defaults(handler=_cmd_import)

    report = subparsers.add_parser(
        "report",
        aliases=["monthly-report"],
        help="отчёт по категориям за месяц",
    )
    report.add_argument("--period", required=True, help="период в формате YYYY-MM")
    report.add_argument("--json", action="store_true", help="вывод в JSON")
    report.set_defaults(handler=_cmd_report)

    return parser


def _format_expense_line(expense: Expense) -> str:
    expense_id = "-" if expense.id is None else str(expense.id)
    return (
        f"{expense_id:>4}  {expense.date.isoformat()}  "
        f"{expense.amount:>10.2f}  {expense.category:<20}  {expense.description}"
    ).rstrip()


def _cmd_add(args: argparse.Namespace, service: ExpenseService) -> int:
    on_date = parse_date(args.date) if args.date else _today()
    category = args.category
    source_note = ""
    if category is None:
        if not args.description.strip():
            raise ValidationError("Укажите --category или --description для категоризации")
        classification = create_agent().classify_expense(args.description)
        category = classification.category
        source_note = (
            f" (авто: {classification.source}, confidence {classification.confidence:.2f})"
        )
    expense = service.add(
        amount=args.amount,
        category=category,
        on_date=on_date,
        description=args.description,
    )
    details = f"Добавлен расход #{expense.id}: {expense.amount:.2f} — {expense.category}"
    details += f" — {expense.date.isoformat()}"
    if expense.description:
        details += f" — {expense.description}"
    print(details + source_note)
    return 0


def _cmd_list(args: argparse.Namespace, service: ExpenseService) -> int:
    expenses = service.list(
        start_date=args.start_date,
        end_date=args.end_date,
        category=args.category,
    )
    if args.json:
        print(json.dumps([expense.to_dict() for expense in expenses], ensure_ascii=False, indent=2))
        return 0
    if not expenses:
        print("Расходов не найдено.")
        return 0

    print(f"{'ID':>4}  {'Дата':<10}  {'Сумма':>10}  {'Категория':<20}  Описание")
    for expense in expenses:
        print(_format_expense_line(expense))
    return 0


def _cmd_edit(args: argparse.Namespace, service: ExpenseService) -> int:
    expense = service.edit(
        args.id,
        amount=args.amount,
        category=args.category,
        on_date=args.date,
        description=args.description,
    )
    print(f"Расход #{expense.id} обновлён: {expense.amount:.2f} — {expense.category}")
    return 0


def _cmd_delete(args: argparse.Namespace, service: ExpenseService) -> int:
    if not service.delete(args.id):
        raise NotFoundError(f"Расход с id={args.id} не найден")
    print(f"Расход #{args.id} удалён.")
    return 0


def _cmd_analyze(args: argparse.Namespace, service: ExpenseService) -> int:
    start, end = month_bounds(args.period)
    expenses = service.list(start_date=start, end_date=end)

    if args.json:
        if expenses:
            agent = create_agent()
            anomalies = agent.detect_anomalies(expenses)
            insights = agent.generate_insights(expenses)
            total = sum((expense.amount for expense in expenses), Decimal("0"))
        else:
            anomalies = []
            insights = []
            total = Decimal("0")
        payload = {
            "period": args.period,
            "count": len(expenses),
            "total": f"{total:.2f}",
            "anomalies": [anomaly.to_dict() for anomaly in anomalies],
            "insights": insights,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if not expenses:
        print(f"За период {args.period} расходов не найдено.")
        return 0

    agent = create_agent()
    anomalies = agent.detect_anomalies(expenses)
    insights = agent.generate_insights(expenses)
    total = sum((expense.amount for expense in expenses), Decimal("0"))

    print(f"Анализ за {args.period}: {len(expenses)} расходов на {total:.2f}")
    print("Инсайты:")
    for insight in insights:
        print(f"- {insight}")

    if not anomalies:
        print("Аномалий не обнаружено.")
        return 0

    print("Аномалии:")
    for anomaly in anomalies:
        expense_id = f"#{anomaly.expense_id}" if anomaly.expense_id is not None else "—"
        print(
            f"{anomaly.date.isoformat()}  {anomaly.amount:>10.2f}  "
            f"{anomaly.category:<20}  {expense_id}  {anomaly.reason} [{anomaly.severity}]"
        )
    return 0


def _cmd_export(args: argparse.Namespace, service: ExpenseService) -> int:
    target = Path(args.output)
    if target.exists() and not args.force:
        raise ValidationError(
            f"Файл {args.output} уже существует. Используйте --force для перезаписи"
        )
    expenses = service.list(
        start_date=args.start_date,
        end_date=args.end_date,
        category=args.category,
    )
    count = export_expenses(expenses, target)
    print(f"Экспортировано {count} расходов в {args.output}.")
    return 0


def _cmd_import(args: argparse.Namespace, service: ExpenseService) -> int:
    result = import_expenses(args.input, service)
    for issue in result.issues:
        print(f"Строка {issue.row}: {issue.message}", file=sys.stderr)
    print(f"Импортировано {result.imported}, ошибок {result.failed}.")
    return 1 if result.failed else 0


def _cmd_report(args: argparse.Namespace, service: ExpenseService) -> int:
    report = AnalyticsService(service).monthly_report(args.period)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if report.count == 0:
        print(f"За период {report.period} расходов не найдено.")
        return 0

    print(
        f"Отчёт за {report.period}: {report.count} расходов "
        f"на {format_money(report.total)}"
    )
    print(f"{'Категория':<20}  {'Сумма':>12}  {'Кол-во':>6}  {'Доля':>6}")
    for row in report.categories:
        print(
            f"{row.category:<20}  {format_money(row.total):>12}  "
            f"{row.count:>6}  {row.share:>5.1f}%"
        )
    print(
        f"{'Итого':<20}  {format_money(report.total):>12}  "
        f"{report.count:>6}  {100.0:>5.1f}%"
    )
    print(f"Средний расход: {format_money(report.average)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        with Database(resolve_db_path(args.db)) as database:
            service = ExpenseService(database)
            return int(args.handler(args, service))
    except ExpenseTrackerError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
