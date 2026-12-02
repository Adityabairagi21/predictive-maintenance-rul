"""Inference on raw sensor tables using the saved Stage 1 artifacts.

The notebook validates this module against its own in-memory predictions, and the Flask app uses
it unchanged, so the two can never drift apart.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config as C
from rul import data as D
from rul import features as F
from rul import maintenance as M
from rul import preprocessing as P
from rul.evaluation import clip_predictions

MODEL_FILES = {
    "random_forest": "models/random_forest.joblib",
    "xgboost": "models/xgboost.joblib",
    "cnn_lstm": "models/cnn_lstm.keras",
    "gru": "models/gru.keras",
}
NEURAL = {"cnn_lstm", "gru"}


class ArtifactError(RuntimeError):
    """Raised when artifacts are missing, corrupted or inconsistent."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RULPredictor:
    """Loads preprocessing state once; loads each model on first use and caches it (thread-safe)."""

    def __init__(self, artifacts_dir: Path | str = C.ARTIFACTS, verify_checksums: bool = True):
        self.dir = Path(artifacts_dir)
        meta_path = self.dir / "model_metadata.json"
        if not meta_path.exists():
            raise ArtifactError(f"model_metadata.json not found in {self.dir}")
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if verify_checksums:
            for rel, expected in self.metadata.get("artifact_sha256", {}).items():
                p = self.dir / rel
                if not p.exists():
                    raise ArtifactError(f"Missing artifact {rel}")
                if sha256(p) != expected:
                    raise ArtifactError(f"Checksum mismatch for {rel}")
        self.state: P.PreprocessingState = joblib.load(self.dir / "preprocessing.joblib")
        if self.state.feature_names != self.metadata["feature_names"]:
            raise ArtifactError("Feature order in preprocessing.joblib differs from model_metadata.json")
        self._models: dict = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ models
    @property
    def model_keys(self) -> list[str]:
        return list(MODEL_FILES)

    @property
    def model_version(self) -> str:
        return self.metadata.get("model_version", "unknown")

    def model(self, key: str):
        if key not in MODEL_FILES:
            raise ValueError(f"Unknown model '{key}'. Choose one of {', '.join(MODEL_FILES)}.")
        with self._lock:
            if key not in self._models:
                path = self.dir / MODEL_FILES[key]
                if key in NEURAL:
                    import tensorflow as tf
                    self._models[key] = tf.keras.models.load_model(str(path), compile=False)
                else:
                    self._models[key] = joblib.load(path)
            return self._models[key]

    def predict_windows(self, key: str, X: np.ndarray) -> np.ndarray:
        """Clipped RUL predictions (cycles) for an array of scaled windows (n, L, F)."""
        if len(X) == 0:
            return np.empty(0)
        if key in NEURAL:
            from rul.modeling import TARGET_SCALE
            raw = self.model(key).predict(X, batch_size=1024, verbose=0).reshape(-1) * TARGET_SCALE
        else:
            raw = self.model(key).predict(F.window_statistics(X, self.state.stat_features))
        return clip_predictions(raw)

    # ------------------------------------------------------------------ data
    def prepare(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Validate an uploaded table and scale it. Any label column is dropped by validation."""
        clean = D.validate_sensor_frame(raw, required_features=self.state.feature_names)
        return P.transform(clean, self.state)

    def _status(self, rul, critical, warning):
        return M.health_status(rul, critical, warning)

    def predict_at(self, scaled: pd.DataFrame, engine_id: int, cycle: int, key: str = C.DEFAULT_MODEL,
                   critical: float = C.CRITICAL_THRESHOLD, warning: float = C.WARNING_THRESHOLD) -> dict:
        """Prediction for one engine using only its observations up to and including `cycle`."""
        rows = scaled[(scaled["engine_id"] == engine_id) & (scaled["cycle"] <= cycle)]
        if rows.empty or int(rows["cycle"].max()) != int(cycle):
            raise ValueError(f"Cycle {cycle} is not recorded for engine {engine_id}.")
        ws = F.make_windows(rows.drop(columns=["rul"], errors="ignore"), self.state.feature_names,
                            self.state.window_length, last_only=True)
        rul = float(self.predict_windows(key, ws.X)[0])
        status = self._status(rul, critical, warning)
        return {"engine_id": int(engine_id), "cycle": int(cycle), "model": key,
                "model_name": C.MODEL_NAMES[key], "predicted_rul": rul, "health_status": status,
                "recommendation": M.recommendation(status), "observations_used": int(min(len(rows), self.state.window_length)),
                "padded": bool(ws.padded[0])}

    def predict_latest(self, scaled: pd.DataFrame, key: str = C.DEFAULT_MODEL,
                       critical: float = C.CRITICAL_THRESHOLD, warning: float = C.WARNING_THRESHOLD) -> pd.DataFrame:
        """Latest prediction for every engine (window ending at its last recorded cycle), lowest RUL first."""
        ws = F.make_windows(scaled.drop(columns=["rul"], errors="ignore"), self.state.feature_names,
                            self.state.window_length, last_only=True)
        pred = self.predict_windows(key, ws.X)
        status = self._status(pred, critical, warning)
        out = pd.DataFrame({"engine_id": ws.engine_id.astype(int), "cycle": ws.cycle.astype(int),
                            "predicted_rul": pred, "health_status": status, "padded": ws.padded})
        out["recommendation"] = out["health_status"].map(M.recommendation)
        return out.sort_values(["predicted_rul", "engine_id"], kind="mergesort").reset_index(drop=True)

    def predict_history(self, scaled: pd.DataFrame, engine_id: int, key: str = C.DEFAULT_MODEL) -> pd.DataFrame:
        """Prediction at every recorded cycle of one engine; each uses only data up to that cycle."""
        rows = scaled[scaled["engine_id"] == engine_id]
        if rows.empty:
            raise ValueError(f"Engine {engine_id} is not in this dataset.")
        ws = F.make_windows(rows.drop(columns=["rul"], errors="ignore"), self.state.feature_names,
                            self.state.window_length)
        return pd.DataFrame({"cycle": ws.cycle.astype(int), "predicted_rul": self.predict_windows(key, ws.X)})
