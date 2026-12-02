"""Artifact loading, prediction shapes, clipping, no-future-data and notebook consistency tests.
Skipped automatically until the notebook has exported artifacts/."""
import json

import numpy as np
import pandas as pd
import pytest

import config as C
from rul import data as D
from rul.inference import MODEL_FILES, ArtifactError, RULPredictor

pytestmark = pytest.mark.skipif(not (C.ARTIFACTS / "model_metadata.json").exists(),
                                reason="run the notebook first to export artifacts")


@pytest.fixture(scope="module")
def predictor():
    return RULPredictor(C.ARTIFACTS)


@pytest.fixture(scope="module")
def test_scaled(predictor):
    return predictor.prepare(D.load_cmapss_file(C.TEST_FILE))


def test_all_artifacts_present():
    for rel in ["preprocessing.joblib", "model_metadata.json", "thresholds.json", "sample/sample_input.csv",
                "metrics/test_metrics.csv", "metrics/test_predictions.csv", "explainability/xgb_shap_summary.csv",
                *MODEL_FILES.values()]:
        assert (C.ARTIFACTS / rel).exists(), rel


def test_metadata_matches_preprocessing(predictor):
    meta = predictor.metadata
    assert meta["window_length"] == C.WINDOW_LENGTH == predictor.state.window_length
    assert meta["feature_names"] == predictor.state.feature_names
    assert meta["tabular_feature_names"] == predictor.state.tabular_feature_names
    assert "rul" not in predictor.state.feature_names


def test_checksum_mismatch_is_detected(tmp_path):
    import shutil
    shutil.copytree(C.ARTIFACTS, tmp_path / "a", ignore=shutil.ignore_patterns("explainability", "code"))
    with open(tmp_path / "a" / "preprocessing.joblib", "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ArtifactError):
        RULPredictor(tmp_path / "a")


@pytest.mark.parametrize("key", list(MODEL_FILES))
def test_prediction_shapes_and_clipping(predictor, test_scaled, key):
    latest = predictor.predict_latest(test_scaled, key)
    assert len(latest) == 100 and (latest.predicted_rul >= 0).all()
    assert latest.predicted_rul.is_monotonic_increasing          # lowest RUL first
    assert set(latest.health_status) <= set(C.HEALTH_LABELS)


@pytest.mark.parametrize("key", list(MODEL_FILES))
def test_matches_notebook_test_predictions(predictor, test_scaled, key):
    saved = pd.read_csv(C.ARTIFACTS / "metrics" / "test_predictions.csv").set_index("engine_id")
    latest = predictor.predict_latest(test_scaled, key).set_index("engine_id").loc[saved.index]
    assert np.abs(latest.predicted_rul - saved[f"pred_{key}"]).max() < 1e-3


def test_future_rows_do_not_change_prediction(predictor, test_scaled):
    eng = test_scaled[test_scaled.engine_id == 1]
    full = predictor.predict_at(test_scaled, 1, 20, "xgboost")
    only_past = predictor.predict_at(eng[eng.cycle <= 20], 1, 20, "xgboost")
    assert full["predicted_rul"] == only_past["predicted_rul"]
    assert full["padded"] and full["observations_used"] == 20


def test_label_column_cannot_reach_models(predictor):
    raw = D.load_cmapss_file(C.TEST_FILE)
    a = predictor.predict_latest(predictor.prepare(raw), "random_forest")
    raw2 = raw.copy(); raw2["rul"] = 9999
    b = predictor.predict_latest(predictor.prepare(raw2), "random_forest")
    assert np.allclose(a.predicted_rul, b.predicted_rul)


def test_unknown_cycle_and_model_rejected(predictor, test_scaled):
    with pytest.raises(ValueError):
        predictor.predict_at(test_scaled, 1, 10_000, "gru")
    with pytest.raises(ValueError):
        predictor.model("linear_regression")


def test_sample_csv_is_valid_and_unlabelled(predictor):
    sample = pd.read_csv(C.ARTIFACTS / "sample" / "sample_input.csv")
    assert list(sample.columns) == C.ALL_COLUMNS and "rul" not in sample.columns
    assert len(predictor.predict_latest(predictor.prepare(sample), "cnn_lstm")) == sample.engine_id.nunique()


def test_code_snapshot_matches_package():
    for f in (C.ROOT / "rul").glob("*.py"):
        assert (C.ARTIFACTS / "code" / f.name).read_bytes() == f.read_bytes(), f.name


def test_thresholds_file():
    t = json.loads((C.ARTIFACTS / "thresholds.json").read_text())
    assert t["critical"] == 15 and t["warning"] == 30
