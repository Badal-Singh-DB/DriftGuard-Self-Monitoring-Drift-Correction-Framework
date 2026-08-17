"""DriftGuard: Self-Monitoring & Drift-Correction Framework for LLM Reasoning."""

from driftguard.core.config import Settings, get_settings
from driftguard.core.types import (
    DriftReport,
    CorrectionResult,
    PerturbationResult,
    ReasoningTrace,
    TaskObjective,
)
from driftguard.core.guard import DriftGuard, DriftGuardConfig

__version__ = "0.1.0"
__all__ = [
    "Settings",
    "get_settings",
    "DriftReport",
    "CorrectionResult",
    "PerturbationResult",
    "ReasoningTrace",
    "TaskObjective",
    "DriftGuard",
    "DriftGuardConfig",
    "__version__",
]
