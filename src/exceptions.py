"""Domain exceptions for the expense tracker."""


class ExpenseTrackerError(Exception):
    """Base class for all expected application errors."""


class ValidationError(ExpenseTrackerError, ValueError):
    """Raised when user input or stored data fails validation."""


class NotFoundError(ExpenseTrackerError, LookupError):
    """Raised when a requested entity does not exist."""


class AgentError(ExpenseTrackerError):
    """Raised when the AI agent cannot produce a valid response."""
