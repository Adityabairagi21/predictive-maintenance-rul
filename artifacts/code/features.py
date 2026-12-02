"""Per-engine sliding windows and statistical window features.

Window rules (identical in the notebook and in the Flask app):
* Windows never cross engines: each engine is windowed on its own rows, in cycle order.
* The window ending at observation t contains observations t-L+1 .. t (L = window length).
  Nothing after t is used, so predictions never see the future.
* If fewer than L observations exist, the window is left-padded by repeating the engine's
  first available observation.
* A window's label is the RUL of its final observation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config as C


@dataclass
class WindowSet:
    X: np.ndarray            # (n_windows, L, n_features), float32
    engine_id: np.ndarray    # (n_windows,)
    cycle: np.ndarray        # (n_windows,) cycle of the final observation
    y: np.ndarray | None     # (n_windows,) RUL of the final observation, or None when unlabelled
    padded: np.ndarray       # (n_windows,) True when the window needed left-padding


def left_pad(values: np.ndarray, window_length: int) -> np.ndarray:
    """Prepend (L-1) copies of the first row so every observation can end a full window."""
    pad = np.repeat(values[:1], window_length - 1, axis=0)
    return np.concatenate([pad, values], axis=0)


def engine_windows(values: np.ndarray, window_length: int) -> np.ndarray:
    """All windows for one engine, one per observation: shape (n_obs, L, n_features)."""
    padded = left_pad(values, window_length)
    win = sliding_window_view(padded, window_shape=window_length, axis=0)  # (n_obs, F, L)
    return np.ascontiguousarray(win.transpose(0, 2, 1))


def make_windows(scaled: pd.DataFrame, feature_names: list[str], window_length: int = C.WINDOW_LENGTH,
                 last_only: bool = False) -> WindowSet:
    """Build windows from a scaled frame with engine_id, cycle, the features and optionally rul.

    last_only=True returns only the window ending at each engine's final observation
    (used for test-set evaluation and for "latest prediction" in the app).
    """
    scaled = scaled.sort_values(C.ID_COLUMNS, kind="mergesort")
    has_y = "rul" in scaled.columns
    Xs, eids, cycles, ys, pads = [], [], [], [], []
    for eid, g in scaled.groupby("engine_id", sort=True):
        vals = g[feature_names].to_numpy(dtype=np.float32)
        win = engine_windows(vals, window_length)
        idx = np.arange(len(g))
        if last_only:
            win, idx = win[-1:], idx[-1:]
        Xs.append(win)
        eids.append(np.full(len(idx), eid))
        cycles.append(g["cycle"].to_numpy()[idx])
        pads.append(idx < window_length - 1)
        if has_y:
            ys.append(g["rul"].to_numpy(dtype=np.float32)[idx])
    return WindowSet(X=np.concatenate(Xs).astype(np.float32), engine_id=np.concatenate(eids),
                     cycle=np.concatenate(cycles), y=np.concatenate(ys) if has_y else None,
                     padded=np.concatenate(pads))


def window_statistics(X: np.ndarray, stat_features=C.STAT_FEATURES) -> np.ndarray:
    """Statistical features per window for the tree models.

    Output column order: for each statistic in `stat_features`, all features in order,
    matching PreprocessingState.tabular_feature_names. Slope is the least-squares slope
    per cycle over the window positions 0..L-1.
    """
    L = X.shape[1]
    t = np.arange(L, dtype=np.float64) - (L - 1) / 2.0
    blocks = {
        "last": X[:, -1, :],
        "mean": X.mean(axis=1),
        "std": X.std(axis=1),
        "slope": np.einsum("l,nlf->nf", t, X.astype(np.float64)) / float((t ** 2).sum()),
    }
    return np.concatenate([blocks[s] for s in stat_features], axis=1).astype(np.float32)
