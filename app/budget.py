"""Учёт и ограничение расходов на токены."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from app.errors import BudgetError

log = logging.getLogger(__name__)

# Ориентировочные цены DeepSeek Flash, $ за 1M токенов (off-peak, ноябрь 2026).
# Нужны только для информационных логов: тарифы меняются, сверяйся с api-docs.
PRICE_INPUT = 0.15
PRICE_OUTPUT = 0.60


@dataclass
class Budget:
    max_tokens: int = 600_000
    used_input: int = 0
    used_output: int = 0

    @property
    def used(self) -> int:
        return self.used_input + self.used_output

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used)

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.used_input += input_tokens
        self.used_output += output_tokens
        if self.used > self.max_tokens:
            raise BudgetError(
                f"Дневной лимит токенов исчерпан: {self.used} из {self.max_tokens}. "
                "Выпуск не отправлен, чтобы не тратить деньги вслепую."
            )

    @property
    def cost_usd(self) -> float:
        return (self.used_input / 1_000_000) * PRICE_INPUT + (self.used_output / 1_000_000) * PRICE_OUTPUT

    def log_usage(self, stage: str) -> None:
        log.info(
            "%s: %s+%s токенов, всего %s, ≈$%.4f",
            stage, self.used_input, self.used_output, self.used, self.cost_usd,
        )
