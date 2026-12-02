"""Loading and validating C-MAPSS FD001 files and user-supplied sensor CSVs.

The same `validate_sensor_frame` is used by the notebook and by the Flask upload handler.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config as C


class DataValidationError(ValueError):
    """Raised when sensor data does not satisfy the expected schema."""


def load_cmapss_file(path: Path | str) -> pd.DataFrame:
    """Read a whitespace-separated C-MAPSS train/test file and assign the 26 column names."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(C.ALL_COLUMNS):
        raise DataValidationError(f"{Path(path).name}: expected {len(C.ALL_COLUMNS)} columns, found {df.shape[1]}")
    df.columns = C.ALL_COLUMNS
    df[C.ID_COLUMNS] = df[C.ID_COLUMNS].astype(int)
    return df.sort_values(C.ID_COLUMNS, kind="mergesort").reset_index(drop=True)


def load_rul_file(path: Path | str) -> pd.Series:
    """Read RUL_FD001.txt: one true RUL per test engine, in engine order 1..N."""
    values = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0].astype(int).to_numpy()
    return pd.Series(values, index=pd.RangeIndex(1, len(values) + 1, name="engine_id"), name="final_rul")


def load_fd001():
    """Return (train, test, final_rul) for FD001 from the configured raw-data directory."""
    return load_cmapss_file(C.TRAIN_FILE), load_cmapss_file(C.TEST_FILE), load_rul_file(C.RUL_FILE)


def add_train_rul(train: pd.DataFrame) -> pd.DataFrame:
    """Uncapped training target: RUL = max engine cycle - current cycle."""
    out = train.copy()
    out["rul"] = out.groupby("engine_id")["cycle"].transform("max") - out["cycle"]
    return out


def add_test_rul(test: pd.DataFrame, final_rul: pd.Series) -> pd.DataFrame:
    """Uncapped test target: RUL = last observed cycle + supplied final RUL - current cycle."""
    missing = set(test["engine_id"].unique()) - set(final_rul.index)
    if missing:
        raise DataValidationError(f"No supplied final RUL for test engines {sorted(missing)[:5]}")
    out = test.copy()
    last = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = last + out["engine_id"].map(final_rul) - out["cycle"]
    return out


def validate_sensor_frame(df: pd.DataFrame, required_features: list[str] | None = None) -> pd.DataFrame:
    """Validate and normalise an uploaded sensor table.

    Rules: engine_id and cycle must exist; every required feature must exist and be numeric and finite;
    (engine_id, cycle) pairs must be unique; cycles must be positive integers. Columns are reordered to
    the canonical C-MAPSS order where present, extra columns (for example an `rul` label) are dropped so
    they can never reach a model. Returns a cleaned copy sorted by engine and cycle.
    """
    if df is None or df.empty:
        raise DataValidationError("The file contains no rows.")
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    required = list(C.ID_COLUMNS) + list(required_features or C.CANDIDATE_FEATURES)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {', '.join(missing)}")

    keep = [c for c in C.ALL_COLUMNS if c in df.columns]
    df = df[keep]
    for col in keep:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad = [c for c in required if df[c].isna().any()]
    if bad:
        raise DataValidationError(f"Missing or non-numeric values in: {', '.join(bad)}")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise DataValidationError("Infinite values are not allowed.")

    ids = df[C.ID_COLUMNS].to_numpy(dtype=float)
    if (ids != np.round(ids)).any() or (ids < 1).any():
        raise DataValidationError("engine_id and cycle must be positive whole numbers.")
    df[C.ID_COLUMNS] = df[C.ID_COLUMNS].astype(int)
    if df.duplicated(C.ID_COLUMNS).any():
        n = int(df.duplicated(C.ID_COLUMNS).sum())
        raise DataValidationError(f"{n} duplicate (engine_id, cycle) rows found.")
    return df.sort_values(C.ID_COLUMNS, kind="mergesort").reset_index(drop=True)
