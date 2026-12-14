"""Agent tools that operate on expenses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.agent.prompts import CLASSIFY_SYSTEM_PROMPT, classify_user_prompt
from src.exceptions import AgentError
from src.models import CATEGORIES, DEFAULT_CATEGORY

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
