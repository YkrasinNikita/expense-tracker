"""Prompt templates for the expense analysis agent."""

from __future__ import annotations

import json

from src.models import CATEGORIES

_CATEGORY_LIST = "\n".join(f"- {category}" for category in CATEGORIES)


def _safe_text(value: str) -> str:
    """Quote user-controlled text and neutralise XML-like delimiters."""
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )

CLASSIFY_SYSTEM_PROMPT = f"""Ты — финансовый аналитик, который классифицирует расходы.
Определи ровно одну категорию из списка:
{_CATEGORY_LIST}

Верни только валидный JSON без markdown:
{{"result": "<категория>", "confidence": <число от 0 до 1>, "explanation": "<кратко>"}}

Правила:
- не придумывай категории вне списка;
- если описание неоднозначно, выбери "Прочее" и уверенность не выше 0.5;
- не давай персональных финансовых советов.
"""

INSIGHTS_SYSTEM_PROMPT = """Ты — финансовый аналитик, который объясняет паттерны расходов.
Тебе дан JSON со статистикой за период. Сформулируй от 2 до 5 коротких инсайтов.

Верни только валидный JSON без markdown:
{"result": ["инсайт 1", "инсайт 2"], "confidence": <число от 0 до 1>,
 "explanation": "<кратко>"}

Правила:
- используй только суммы, категории и даты из входных данных;
- не выдумывай данные, которых нет в статистике;
- не давай персональных финансовых советов;
- пиши по-русски, кратко и конкретно.
"""


def classify_user_prompt(description: str) -> str:
    """Build a classification request for one expense description."""
    return (
        "Определи категорию расхода по описанию.\n"
        f"<description>{_safe_text(description)}</description>\n"
        "Верни только JSON в формате из системного сообщения."
    )


def insights_user_prompt(statistics_json: str) -> str:
    """Build an insights request from pre-computed statistics."""
    return (
        "Проанализируй статистику расходов и сформулируй инсайты.\n"
        f"<statistics>{statistics_json}</statistics>\n"
        "Верни только JSON в формате из системного сообщения."
    )
