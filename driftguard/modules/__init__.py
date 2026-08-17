"""Modules package exports."""

from driftguard.modules.correction_loop import SelfCorrectionLoop, CorrectionConfig
from driftguard.modules.drift_detector import DriftDetector, DetectionConfig

__all__ = [
    "SelfCorrectionLoop",
    "CorrectionConfig",
    "DriftDetector",
    "DetectionConfig",
]