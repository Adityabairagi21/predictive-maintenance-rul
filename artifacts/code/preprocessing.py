"""Leakage-safe preprocessing: engine-wise split, feature selection and MinMax scaling.

Everything here is *fitted* on the training-split engines only. Validation and test data are only
ever *transformed* with the fitted state.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config as C


def split_engines(engine_ids, val_fraction: float = C.VALIDATION_FRACTION, seed: int = C.SEED):
    """Split engine IDs (not rows) into train/validation groups, reproducibly."""
    ids = np.array(sorted(set(int(e) for e in engine_ids)))
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    val = np.sort(rng.choice(ids, size=n_val, replace=False))
    train = np.setdiff1d(ids, val)
    return train.tolist(), val.tolist()


def select_features(train_rows: pd.DataFrame, candidates=C.CANDIDATE_FEATURES,
                    std_threshold: float = C.LOW_VARIANCE_STD,
                    max_unique: int = C.MAX_UNIQUE_FOR_CONSTANT,
                    exclude_settings: bool = C.EXCLUDE_OPERATIONAL_SETTINGS):
    """Choose input features from training-split rows only.

    Returns (selected, report) where report records the reason each candidate was kept or dropped.
    Order of `selected` follows the canonical column order and is preserved everywhere downstream.
    """
    report = []
    selected = []
    for col in candidates:
        x = train_rows[col].to_numpy(dtype=float)
        n_unique = int(pd.Series(x).nunique())
        rng = float(x.max() - x.min())
        scaled_std = float(np.std((x - x.min()) / rng)) if rng > 0 else 0.0
        if exclude_settings and col in C.SETTING_COLUMNS:
            reason, keep = "operational setting (FD001 has a single operating condition)", False
        elif n_unique <= max_unique:
            reason, keep = f"constant or near-constant ({n_unique} distinct values)", False
        elif scaled_std < std_threshold:
            reason, keep = f"low variance (scaled std {scaled_std:.4f} < {std_threshold})", False
        else:
            reason, keep = "kept", True
        report.append({"feature": col, "n_unique": n_unique, "raw_std": float(np.std(x)),
                       "scaled_std": scaled_std, "kept": keep, "reason": reason})
        if keep:
            selected.append(col)
    return selected, pd.DataFrame(report)


@dataclass
class PreprocessingState:
    """Everything needed to reproduce preprocessing at inference time."""
    feature_names: list[str]
    scaler: MinMaxScaler
    window_length: int = C.WINDOW_LENGTH
    padding_policy: str = C.PADDING_POLICY
    stat_features: list[str] = field(default_factory=lambda: list(C.STAT_FEATURES))
    train_engines: list[int] = field(default_factory=list)
    validation_engines: list[int] = field(default_factory=list)

    @property
    def tabular_feature_names(self) -> list[str]:
        """Ordered names of the statistical window features used by Random Forest and XGBoost."""
        return [f"{f}__{s}" for s in self.stat_features for f in self.feature_names]


def fit_preprocessing(train_rows: pd.DataFrame, train_engines, validation_engines) -> tuple[PreprocessingState, pd.DataFrame]:
    """Fit feature selection and the MinMax scaler on training-split rows only."""
    leaked = set(train_rows["engine_id"].unique()) & set(validation_engines)
    if leaked:
        raise ValueError(f"Validation engines present in fitting data: {sorted(leaked)[:5]}")
    selected, report = select_features(train_rows)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_rows[selected].to_numpy(dtype=float))
    state = PreprocessingState(feature_names=selected, scaler=scaler,
                               train_engines=list(map(int, train_engines)),
                               validation_engines=list(map(int, validation_engines)))
    return state, report


def transform(df: pd.DataFrame, state: PreprocessingState) -> pd.DataFrame:
    """Scale the selected features (in their fitted order). Values outside the training range are
    not clipped, so unusual sensor readings remain visible to the models."""
    out = df[C.ID_COLUMNS].copy()
    scaled = state.scaler.transform(df[state.feature_names].to_numpy(dtype=float))
    out[state.feature_names] = scaled
    if "rul" in df.columns:          # kept alongside for labelling only, never as an input feature
        out["rul"] = df["rul"].to_numpy()
    return out
