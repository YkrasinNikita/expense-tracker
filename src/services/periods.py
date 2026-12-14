"""Month period parsing helpers."""

from __future__ import annotations

import calendar
import re
from datetime import date

from src.exceptions import ValidationError

_MONTH_PATTERN = re.compile(r"^(\d{4})-(\d{2})$")


def month_bounds(period: str) -> tuple[date, date]:
    """Return inclusive first and last dates of a ``YYYY-MM`` period.

    Raises:
        ValidationError: If the period is not a valid calendar month.
    """
    match = _MONTH_PATTERN.match(period.strip()) if isinstance(period, str) else None
    if match is None:
        raise ValidationError("Период должен быть в формате YYYY-MM")

    year = int(match.group(1))
    month = int(match.group(2))
    if not 1 <= month <= 12 or year < 1:
        raise ValidationError("Период должен быть в формате YYYY-MM")

    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)
