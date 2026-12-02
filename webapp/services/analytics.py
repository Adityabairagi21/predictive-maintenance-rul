"""Read-only access to the evaluation and explainability artifacts produced by Stage 1."""
from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd
from flask import current_app

import config as C


def _dir() -> Path:
    return Path(current_app.config["ARTIFACTS_DIR"])


@functools.lru_cache(maxsize=8)
def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def table(rel: str) -> pd.DataFrame:
    return _read(str(_dir() / rel)).copy()


def test_metrics() -> pd.DataFrame:
    return table("metrics/test_metrics.csv").set_index("model")


def validation_metrics() -> pd.DataFrame:
    return table("metrics/validation_metrics.csv").set_index("model")


def test_predictions() -> pd.DataFrame:
    return table("metrics/test_predictions.csv")


def band_errors() -> pd.DataFrame:
    """MAE per true-RUL band with readable labels such as '0–30' and '30–60'."""
    b = table("metrics/test_mae_by_rul_band.csv")
    first = b.columns[0]

    def label(s):
        lo, hi = [float(x) for x in str(s).strip("([])").split(",")]
        return f"{max(lo, 0):g}–{hi:g}"
    b[first] = b[first].map(label)
    return b


def rf_importance() -> pd.DataFrame:
    return table("explainability/rf_feature_importance.csv")


def xgb_importance() -> pd.DataFrame:
    return table("explainability/xgb_feature_importance.csv")


def shap_summary() -> pd.DataFrame:
    return table("explainability/xgb_shap_summary.csv")


def shap_by_sensor() -> pd.DataFrame:
    s = shap_summary()
    return (s.groupby("sensor", as_index=False).mean_abs_shap.sum()
            .rename(columns={"sensor": "feature"}).sort_values("mean_abs_shap", ascending=False))


def model_cards(metadata: dict) -> list[dict]:
    tm = test_metrics()
    best = tm["rmse"].idxmin()
    cards = []
    for key, label in C.MODEL_NAMES.items():
        info = metadata["models"][key]
        m = tm.loc[label]
        cards.append({"key": key, "label": label, "input": info.get("input", ""),
                      "architecture": info.get("architecture", "Tree ensemble on window statistics"),
                      "rmse": m.rmse, "mae": m.mae, "r2": m.r2, "nasa": m.nasa_score,
                      "is_best": label == best, "is_default": key == C.DEFAULT_MODEL})
    return cards
