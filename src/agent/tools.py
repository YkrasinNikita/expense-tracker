"""Agent tools that operate on expenses."""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as Date
from decimal import Decimal
from typing import TYPE_CHECKING

from src.agent.prompts import (
    CLASSIFY_SYSTEM_PROMPT,
    INSIGHTS_SYSTEM_PROMPT,
    classify_user_prompt,
    insights_user_prompt,
)
from src.exceptions import AgentError
from src.models import CATEGORIES, DEFAULT_CATEGORY, Expense

if TYPE_CHECKING:
    from src.agent.agent import ExpenseAgent

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Продукты питания": (
        "продукты",
        "супермаркет",
        "пятерочка",
        "пятёрочка",
        "магнит",
        "лента",
        "перекресток",
        "ашан",
        "еда",
        "обед",
        "кафе",
        "ресторан",
        "доставка еды",
        "grocery",
        "food",
    ),
    "Транспорт": (
        "такси",
        "taxi",
        "метро",
        "автобус",
        "трамвай",
        "троллейбус",
        "электричка",
        "поезд",
        "бензин",
        "заправка",
        "каршеринг",
        "самокат",
        "транспорт",
        "проезд",
    ),
    "Развлечения": (
        "кино",
        "театр",
        "концерт",
        "музей",
        "игра",
        "steam",
        "netflix",
        "подписка",
        "развлечения",
        "бар",
        "клуб",
    ),
    "Коммунальные услуги": (
        "жкх",
        "квартплата",
        "электричество",
        "вода",
        "газ",
        "отопление",
        "интернет",
        "связь",
        "коммуналка",
    ),
    "Здоровье": (
        "аптека",
        "лекарство",
        "врач",
        "клиника",
        "стоматолог",
        "анализ",
        "больница",
        "здоровье",
        "мед",
    ),
    "Образование": (
        "школа",
        "курс",
        "обучение",
        "книга",
        "учебник",
        "университет",
        "репетитор",
        "образование",
        "udemy",
        "stepik",
    ),
}

_CATEGORY_BY_CASEFOLD = {category.casefold(): category for category in CATEGORIES}
_CATEGORY_ALIASES = {
    "еда": "Продукты питания",
    "продукты": "Продукты питания",
    "food": "Продукты питания",
    "медицина": "Здоровье",
    "health": "Здоровье",
    "коммуналка": "Коммунальные услуги",
    "жилье": "Коммунальные услуги",
    "utilities": "Коммунальные услуги",
    "развлечение": "Развлечения",
    "entertainment": "Развлечения",
    "транспортные расходы": "Транспорт",
    "transport": "Транспорт",
    "education": "Образование",
    "other": "Прочее",
}
_CATEGORY_PUNCTUATION = " \t\n.,;:!?\"'«»()[]"
_WORD_CHARS = "0-9a-zа-я"
MAX_INSIGHT_LENGTH = 300


def _contains_keyword(text: str, keyword: str) -> bool:
    pattern = rf"(?<![{_WORD_CHARS}]){re.escape(keyword)}(?![{_WORD_CHARS}])"
    return re.search(pattern, text) is not None


@dataclass(frozen=True)
class Classification:
    """Result of classifying one expense description."""

    category: str
    confidence: float
    explanation: str
    source: str


def normalize_category(value: str) -> str | None:
    """Map a model-provided category to its canonical spelling."""
    cleaned = value.strip(_CATEGORY_PUNCTUATION).casefold()
    return _CATEGORY_BY_CASEFOLD.get(cleaned) or _CATEGORY_ALIASES.get(cleaned)


class HeuristicClassifier:
    """Deterministic keyword classifier used without an LLM."""

    def __init__(self, keywords: dict[str, tuple[str, ...]] | None = None) -> None:
        self._keywords = keywords or _KEYWORDS

    def classify(self, description: str) -> Classification:
        """Classify a description by the longest matching keyword."""
        text = description.casefold().replace("ё", "е").strip()
        if not text:
            return Classification(DEFAULT_CATEGORY, 0.0, "Пустое описание", "heuristic")

        best_category = DEFAULT_CATEGORY
        best_keyword = ""
        for category, keywords in self._keywords.items():
            for keyword in keywords:
                normalized = keyword.casefold().replace("ё", "е")
                if _contains_keyword(text, normalized) and len(normalized) > len(best_keyword):
                    best_category = category
                    best_keyword = normalized

        if not best_keyword:
            return Classification(
                DEFAULT_CATEGORY,
                0.3,
                "Ключевые слова не найдены",
                "heuristic",
            )
        return Classification(
            best_category,
            0.85,
            f"Найдено ключевое слово «{best_keyword}»",
            "heuristic",
        )


class ClassifyExpenseTool:
    """Classify an expense with an LLM and fall back to keywords."""

    name = "ClassifyExpense"

    def __init__(
        self,
        agent: ExpenseAgent | None,
        heuristic: HeuristicClassifier | None = None,
    ) -> None:
        self._agent = agent
        self._heuristic = heuristic or HeuristicClassifier()

    def classify(self, description: str) -> Classification:
        """Return the category for ``description``."""
        fallback = self._heuristic.classify(description)
        if self._agent is None or self._agent.llm is None or not description.strip():
            return fallback

        try:
            response = self._agent.request(
                CLASSIFY_SYSTEM_PROMPT,
                classify_user_prompt(description),
            )
        except AgentError:
            return fallback

        category = normalize_category(str(response.result))
        if category is None:
            return fallback
        if response.confidence < 0.5 and fallback.confidence > response.confidence:
            return fallback

        return Classification(
            category=category,
            confidence=response.confidence,
            explanation=response.explanation,
            source="llm",
        )

    def __call__(self, description: str) -> Classification:
        return self.classify(description)


@dataclass(frozen=True)
class Anomaly:
    """An unusually large expense with an explanation."""

    expense_id: int | None
    date: Date
    amount: Decimal
    category: str
    reason: str
    severity: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return {
            "expense_id": self.expense_id,
            "date": self.date.isoformat(),
            "amount": f"{self.amount:.2f}",
            "category": self.category,
            "reason": self.reason,
            "severity": self.severity,
        }


def _expense_key(expense: Expense) -> tuple[str, object]:
    if expense.id is not None:
        return ("id", expense.id)
    return ("object", id(expense))


class DetectAnomaliesTool:
    """Detect statistically unusual expenses without an LLM."""

    name = "DetectAnomalies"

    def __call__(self, expenses: Sequence[Expense]) -> list[Anomaly]:
        """Return anomalies found in ``expenses``."""
        if not expenses:
            return []

        anomalies: list[Anomaly] = []
        seen: set[tuple[str, object]] = set()
        grouped: dict[str, list[Expense]] = defaultdict(list)
        for expense in expenses:
            grouped[expense.category].append(expense)

        for items in grouped.values():
            if len(items) < 3:
                continue
            amounts = [float(item.amount) for item in items]
            mean = statistics.fmean(amounts)
            deviation = statistics.pstdev(amounts)
            median = statistics.median(amounts)
            threshold = mean + 2 * deviation
            high_threshold = mean + 3 * deviation
            for item, amount in zip(items, amounts, strict=True):
                key = _expense_key(item)
                if key in seen:
                    continue
                ratio = amount / median if median > 0 else 0.0
                if ratio > 3:
                    seen.add(key)
                    anomalies.append(
                        Anomaly(
                            expense_id=item.id,
                            date=item.date,
                            amount=item.amount,
                            category=item.category,
                            reason=(
                                f"Сумма {item.amount:.2f} в {ratio:.1f} раз выше "
                                f"медианы категории «{item.category}» ({median:.2f})"
                            ),
                            severity="high" if ratio >= 5 else "medium",
                        )
                    )
                elif deviation > 0 and amount > threshold:
                    seen.add(key)
                    anomalies.append(
                        Anomaly(
                            expense_id=item.id,
                            date=item.date,
                            amount=item.amount,
                            category=item.category,
                            reason=(
                                f"Сумма {item.amount:.2f} выше среднего по категории "
                                f"«{item.category}» более чем на 2 стандартных отклонения"
                            ),
                            severity="high" if amount > high_threshold else "medium",
                        )
                    )

        all_amounts = [float(expense.amount) for expense in expenses]
        if len(all_amounts) >= 4:
            q1, _, q3 = statistics.quantiles(all_amounts, n=4, method="inclusive")
            iqr = q3 - q1
            if iqr > 0:
                threshold = q3 + 1.5 * iqr
                high_threshold = q3 + 3 * iqr
                for item, amount in zip(expenses, all_amounts, strict=True):
                    key = _expense_key(item)
                    if key in seen or amount <= threshold:
                        continue
                    seen.add(key)
                    anomalies.append(
                        Anomaly(
                            expense_id=item.id,
                            date=item.date,
                            amount=item.amount,
                            category=item.category,
                            reason=(
                                f"Сумма {item.amount:.2f} выше верхней границы "
                                f"{threshold:.2f} (Q3 + 1.5 * IQR)"
                            ),
                            severity="high" if amount > high_threshold else "medium",
                        )
                    )

        if len(all_amounts) >= 3:
            overall_median = statistics.median(all_amounts)
            for item, amount in zip(expenses, all_amounts, strict=True):
                key = _expense_key(item)
                if key in seen or overall_median <= 0:
                    continue
                ratio = amount / overall_median
                if ratio <= 3:
                    continue
                seen.add(key)
                anomalies.append(
                    Anomaly(
                        expense_id=item.id,
                        date=item.date,
                        amount=item.amount,
                        category=item.category,
                        reason=(
                            f"Сумма {item.amount:.2f} в {ratio:.1f} раз выше "
                            f"медианы всех расходов ({overall_median:.2f})"
                        ),
                        severity="high" if ratio >= 5 else "medium",
                    )
                )

        anomalies.sort(key=lambda item: (-item.amount, item.date, item.expense_id or 0))
        return anomalies


def _format_money(value: Decimal) -> str:
    return f"{value:,.2f}".replace(",", " ")


class GenerateInsightsTool:
    """Build data-driven insights, optionally refined by an LLM."""

    name = "GenerateInsights"

    def __init__(self, agent: ExpenseAgent | None) -> None:
        self._agent = agent

    def __call__(self, expenses: Sequence[Expense]) -> list[str]:
        """Return insights for the supplied expenses."""
        if not expenses:
            return []

        statistics_payload = self._statistics(expenses)
        fallback = self._deterministic_insights(expenses, statistics_payload)

        if self._agent is None or self._agent.llm is None:
            return fallback

        try:
            response = self._agent.request(
                INSIGHTS_SYSTEM_PROMPT,
                insights_user_prompt(json.dumps(statistics_payload, ensure_ascii=False)),
            )
        except AgentError:
            return fallback

        insights = self._extract_insights(response.result)
        if insights is None or response.confidence < 0.5:
            return fallback
        return insights

    def _statistics(self, expenses: Sequence[Expense]) -> dict[str, object]:
        total = sum((expense.amount for expense in expenses), Decimal("0"))
        count = len(expenses)
        grouped: dict[str, list[Expense]] = defaultdict(list)
        for expense in expenses:
            grouped[expense.category].append(expense)

        categories: list[dict[str, object]] = []
        for category, items in grouped.items():
            category_total = sum((item.amount for item in items), Decimal("0"))
            categories.append(
                {
                    "category": category,
                    "total": f"{category_total:.2f}",
                    "count": len(items),
                    "share_percent": round(float(category_total / total * 100), 1),
                }
            )
        categories.sort(key=lambda row: (-float(str(row["total"])), str(row["category"])))

        largest = max(expenses, key=lambda item: (item.amount, item.date, item.id or 0))
        active_days = len({expense.date for expense in expenses})

        return {
            "total": f"{total:.2f}",
            "count": count,
            "average": f"{total / count:.2f}",
            "active_days": active_days,
            "period": {
                "from": min(expense.date for expense in expenses).isoformat(),
                "to": max(expense.date for expense in expenses).isoformat(),
            },
            "largest": {
                "amount": f"{largest.amount:.2f}",
                "category": largest.category,
                "date": largest.date.isoformat(),
            },
            "categories": categories,
        }

    def _deterministic_insights(
        self,
        expenses: Sequence[Expense],
        payload: dict[str, object],
    ) -> list[str]:
        total = sum((expense.amount for expense in expenses), Decimal("0"))
        count = len(expenses)
        largest = max(expenses, key=lambda item: (item.amount, item.date, item.id or 0))
        grouped: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
        for expense in expenses:
            grouped[expense.category] += expense.amount
        top_category, top_total = min(
            grouped.items(), key=lambda item: (-item[1], item[0])
        )
        share = top_total / total * 100
        active_days = int(str(payload["active_days"]))

        return [
            f"Всего потрачено {_format_money(total)} за {count} операций.",
            (
                f"Средний расход: {_format_money(total / count)}; самая крупная трата: "
                f"{_format_money(largest.amount)} ({largest.category}, "
                f"{largest.date.isoformat()})."
            ),
            (
                f"Больше всего средств ушло на «{top_category}»: "
                f"{_format_money(top_total)} ({share:.1f}%)."
            ),
            (
                f"Активных дней: {active_days}; в среднем "
                f"{_format_money(total / active_days)} в день с расходами."
            ),
        ]

    @staticmethod
    def _extract_insights(result: object) -> list[str] | None:
        if not isinstance(result, list) or not 1 <= len(result) <= 10:
            return None
        insights: list[str] = []
        for value in result:
            if not isinstance(value, str) or not value.strip():
                return None
            text = value.strip()
            if len(text) > MAX_INSIGHT_LENGTH:
                return None
            if text not in insights:
                insights.append(text)
        if not 1 <= len(insights) <= 5:
            return None
        return insights
