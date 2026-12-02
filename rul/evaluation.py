"""Regression metrics, including the PHM08 / NASA asymmetric scoring function."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def clip_predictions(pred) -> np.ndarray:
    """Negative RUL is physically meaningless: clip at zero (used in evaluation AND in the app)."""
    return np.clip(np.asarray(pred, dtype=float).reshape(-1), 0.0, None)


def nasa_score(y_true, y_pred) -> float:
    """Sum over engines of exp(-d/13)-1 for early predictions (d<0) and exp(d/10)-1 for late ones (d>=0),
    with d = predicted - actual. Lower is better; late predictions are penalised more heavily."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = clip_predictions(y_pred)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "nasa_score": nasa_score(y_true, y_pred),
        "n": int(len(y_true)),
    }
