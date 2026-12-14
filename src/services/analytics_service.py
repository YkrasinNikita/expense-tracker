"""Monthly analytics for expenses."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.models import Expense
from src.services.expense_service import ExpenseService
from src.services.periods import month_bounds


def format_money(value: Decimal) -> str:
    """Format money with two decimals and spaces between thousands."""
    return f"{value:,.2f}".replace(",", " ")


@dataclass(frozen=True)
class CategoryTotal:
    """Aggregated expenses for one category."""

    category: str
    total: Decimal
    count: int
    share: float

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "total": f"{self.total:.2f}",
            "count": self.count,
            "share_percent": self.share,
        }


@dataclass(frozen=True)
class MonthlyReport:
    """Aggregated report for one calendar month."""

    period: str
    start: date
    end: date
    total: Decimal
    count: int
    average: Decimal
    categories: list[CategoryTotal]

    def to_dict(self) -> dict[str, object]:
        return {
            "period": self.period,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "total": f"{self.total:.2f}",
            "count": self.count,
            "average": f"{self.average:.2f}",
            "categories": [category.to_dict() for category in self.categories],
        }


class AnalyticsService:
    """Build reports from the expense service."""

    def __init__(self, expenses: ExpenseService) -> None:
        self.expenses = expenses

    def monthly_report(self, period: str) -> MonthlyReport:
        """Aggregate expenses for a ``YYYY-MM`` month."""
        normalized = period.strip()
        start, end = month_bounds(normalized)
        items = self.expenses.list(start_date=start, end_date=end)
        total = sum((item.amount for item in items), Decimal("0"))
        count = len(items)
        average = total / count if count else Decimal("0.00")

        grouped: dict[str, list[Expense]] = defaultdict(list)
        for item in items:
            grouped[item.category].append(item)

        categories: list[CategoryTotal] = []
        for category, expenses in grouped.items():
            category_total = sum((item.amount for item in expenses), Decimal("0"))
            categories.append(
                CategoryTotal(
                    category=category,
                    total=category_total,
                    count=len(expenses),
                    share=round(float(category_total / total * 100), 1),
                )
            )
        categories.sort(key=lambda row: (-row.total, row.category))
        if categories:
            remainder = round(100.0 - sum(row.share for row in categories), 1)
            first = categories[0]
            categories[0] = CategoryTotal(
                category=first.category,
                total=first.total,
                count=first.count,
                share=round(first.share + remainder, 1),
            )

        return MonthlyReport(
            period=normalized,
            start=start,
            end=end,
            total=total,
            count=count,
            average=average,
            categories=categories,
        )
