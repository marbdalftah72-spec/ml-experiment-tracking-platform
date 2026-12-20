"""ML Experiment Tracking Platform — public API.

Experiments, runs, parameters, metrics, artifacts, datasets, a model
registry, querying, comparison, reporting, and JSON persistence.
Python standard library only.
"""
from .audit import AuditEvent, AuditLog
from .config import TrackerConfig
from .errors import (DuplicateError, NotFoundError, QueryError,
                     StateTransitionError, StorageError, TrackingError,
                     ValidationError)
from .models import (Artifact, Dataset, Experiment, MetricPoint, ModelVersion,
                     Run)
from .parameters import ParameterSpace, ParameterSpec
from .registry import ModelRegistry
from .tracking import Tracker

__version__ = "1.0.0"

__all__ = [
    "Tracker", "TrackerConfig", "ModelRegistry",
    "Experiment", "Run", "MetricPoint", "Artifact", "Dataset", "ModelVersion",
    "ParameterSpace", "ParameterSpec", "AuditLog", "AuditEvent",
    "TrackingError", "ValidationError", "NotFoundError", "DuplicateError",
    "StateTransitionError", "StorageError", "QueryError",
    "__version__",
]
