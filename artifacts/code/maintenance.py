"""Rule-based maintenance categories derived from predicted RUL.

These are threshold rules applied to a regression output. They are not a trained classifier and
not a probability of failure.
"""
from __future__ import annotations

import numpy as np

import config as C

RECOMMENDATIONS = {
    "CRITICAL": "Schedule maintenance immediately: plan removal or inspection before the next operating cycles.",
    "WARNING": "Plan maintenance soon: book an inspection slot and order likely spare parts.",
    "NORMAL": "Continue normal operation and keep monitoring sensor trends.",
}


def validate_thresholds(critical: float, warning: float) -> None:
    if not (0 <= critical < warning):
        raise ValueError("Thresholds must satisfy 0 <= critical < warning.")


def health_status(rul, critical: float = C.CRITICAL_THRESHOLD, warning: float = C.WARNING_THRESHOLD):
    """CRITICAL if RUL <= critical, WARNING if critical < RUL <= warning, else NORMAL.
    Accepts a scalar or an array; returns the same shape."""
    validate_thresholds(critical, warning)
    r = np.asarray(rul, dtype=float)
    out = np.where(r <= critical, "CRITICAL", np.where(r <= warning, "WARNING", "NORMAL"))
    return out.item() if out.ndim == 0 else out


def recommendation(status: str) -> str:
    return RECOMMENDATIONS[status]
