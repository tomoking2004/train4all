"""train4all — everything a user imports is importable from here, and only from here.

The modules behind these names are private (``_trainer``, ``_dashboard``, ``_utils``):
where a name lives is free to change, and ``from train4all import ...`` is the one
import path that is promised.
"""

from train4all._dashboard import DashboardConfig
from train4all._trainer import BaseTrainer, Checkpoint, MetricFn, MetricStore, ModuleSpec, Notice, Phase
from train4all._utils import (
    LogLevel,
    MetricTable,
    Printer,
    TrainerLogger,
    UnifiedLogger,
    package_versions,
)
from train4all._version import __version__

__all__ = [
    "BaseTrainer",
    "Checkpoint",
    "DashboardConfig",
    "LogLevel",
    "MetricFn",
    "MetricStore",
    "MetricTable",
    "ModuleSpec",
    "Notice",
    "Phase",
    "Printer",
    "TrainerLogger",
    "UnifiedLogger",
    "__version__",
    "package_versions",
]
