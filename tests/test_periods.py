from datetime import date

import pytest

from src.exceptions import ValidationError
from src.services.periods import month_bounds


@pytest.mark.parametrize(
    ("period", "expected"),
    [
        ("2024-01", (date(2024, 1, 1), date(2024, 1, 31))),
        ("2024-02", (date(2024, 2, 1), date(2024, 2, 29))),
        ("2023-02", (date(2023, 2, 1), date(2023, 2, 28))),
        ("2024-12", (date(2024, 12, 1), date(2024, 12, 31))),
    ],
)
def test_month_bounds(period: str, expected: tuple[date, date]) -> None:
    assert month_bounds(period) == expected


@pytest.mark.parametrize("period", ["2024-13", "2024-1", "2024-00", "abc", "", "2024/01"])
def test_invalid_period_is_rejected(period: str) -> None:
    with pytest.raises(ValidationError, match="YYYY-MM"):
        month_bounds(period)
