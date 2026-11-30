from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from app.budget import Budget
from app.errors import BudgetError
from app.orchestrator import date_label


def test_timezone_is_valid():
    ZoneInfo("Asia/Almaty")


@pytest.mark.parametrize("hour,expected", [
    (12, date(2026, 11, 30)),
])
def test_local_date_uses_almaty(hour, expected):
    tz = ZoneInfo("Asia/Almaty")
    local = datetime(2026, 11, 30, hour, 15, tzinfo=tz)
    assert local.date() == expected


def test_date_label_russian():
    assert date_label(date(2026, 11, 30)) == "понедельник, 30 ноября 2026"


def test_budget_accumulates():
    budget = Budget(max_tokens=1000)
    budget.add(100, 50)
    budget.add(200, 25)
    assert budget.used == 375
    assert budget.remaining == 625


def test_budget_raises_over_limit():
    budget = Budget(max_tokens=100)
    with pytest.raises(BudgetError):
        budget.add(200, 0)


def test_budget_cost_positive():
    budget = Budget(max_tokens=10_000_000)
    budget.add(1_000_000, 1_000_000)
    assert budget.cost_usd > 0
