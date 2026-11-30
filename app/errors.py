"""Типы ошибок приложения."""


class AppError(Exception):
    """Базовая ошибка приложения."""


class ConfigError(AppError):
    """Некорректная или отсутствующая конфигурация."""


class LLMError(AppError):
    """Сбой вызова модели."""


class LLMAuthError(LLMError):
    """Неверный ключ или нет доступа."""


class LLMQuotaError(LLMError):
    """Нет баланса или превышена квота."""


class SearchError(AppError):
    """Сбой поиска/загрузки страниц."""


class DeliveryError(AppError):
    """Сбой доставки в Telegram."""


class BudgetError(AppError):
    """Исчерпан дневной лимит токенов."""
