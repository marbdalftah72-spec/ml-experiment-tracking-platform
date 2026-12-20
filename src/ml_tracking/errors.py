"""Exception hierarchy for the ML Experiment Tracking Platform."""
from __future__ import annotations


class TrackingError(Exception):
    """Base class for every error raised by this package."""


class ValidationError(TrackingError, ValueError):
    """Raised when user-supplied data fails validation."""


class NotFoundError(TrackingError, KeyError):
    """Raised when an experiment, run, dataset, or model is missing."""


class DuplicateError(TrackingError, ValueError):
    """Raised when a unique name is reused."""


class StateTransitionError(TrackingError, RuntimeError):
    """Raised on an illegal lifecycle transition (e.g. finishing twice)."""


class StorageError(TrackingError, OSError):
    """Raised when the persistence layer cannot read or write."""


class QueryError(TrackingError, ValueError):
    """Raised when a query expression cannot be parsed or evaluated."""
