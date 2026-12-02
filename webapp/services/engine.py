"""Single shared RULPredictor and cached per-dataset computations.

Models are loaded once per process (lazily, on first use) and reused for every request.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from flask import current_app

import config as C
from rul.inference import RULPredictor
from webapp.models import Dataset, Settings

log = logging.getLogger(__name__)
_lock = threading.Lock()
_predictor: RULPredictor | None = None
_cache: "OrderedDict[tuple, object]" = OrderedDict()
_CACHE_SIZE = 32


def predictor() -> RULPredictor:
    global _predictor
    with _lock:
        if _predictor is None:
            _predictor = RULPredictor(current_app.config["ARTIFACTS_DIR"])
            log.info("RUL artifacts loaded (model version %s)", _predictor.model_version)
        return _predictor


def _cached(key, fn):
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    value = fn()
    with _lock:
        _cache[key] = value
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return value


def forget_dataset(dataset_id: int) -> None:
    with _lock:
        for k in [k for k in _cache if k[1] == dataset_id]:
            _cache.pop(k, None)


def dataset_path(ds: Dataset) -> Path:
    return Path(current_app.config["UPLOAD_FOLDER"]) / ds.stored_path


def raw_frame(ds: Dataset) -> pd.DataFrame:
    """Validated, sorted raw sensor table for a stored dataset."""
    from rul.data import validate_sensor_frame
    return _cached(("raw", ds.id), lambda: validate_sensor_frame(pd.read_csv(dataset_path(ds)),
                                                                 predictor().state.feature_names))


def scaled_frame(ds: Dataset) -> pd.DataFrame:
    return _cached(("scaled", ds.id), lambda: predictor().prepare(raw_frame(ds)))


def thresholds() -> tuple[float, float]:
    s = Settings.current()
    return float(s.critical_threshold), float(s.warning_threshold)


def fleet(ds: Dataset, model: str = C.DEFAULT_MODEL) -> pd.DataFrame:
    """Latest prediction for every engine in the dataset, lowest predicted RUL first."""
    crit, warn = thresholds()
    return _cached(("fleet", ds.id, model, crit, warn),
                   lambda: predictor().predict_latest(scaled_frame(ds), model, crit, warn))


def history(ds: Dataset, engine_id: int, model: str) -> pd.DataFrame:
    return _cached(("history", ds.id, model, int(engine_id)),
                   lambda: predictor().predict_history(scaled_frame(ds), int(engine_id), model))


def predict_one(ds: Dataset, engine_id: int, cycle: int, model: str) -> dict:
    crit, warn = thresholds()
    return predictor().predict_at(scaled_frame(ds), int(engine_id), int(cycle), model, crit, warn)


def engines(ds: Dataset) -> pd.DataFrame:
    raw = raw_frame(ds)
    return raw.groupby("engine_id").cycle.agg(first_cycle="min", last_cycle="max", observations="count").reset_index()
