"""Unit tests for data loading, RUL targets, splitting, leakage safety, windows, padding,
statistics, metrics and maintenance rules. Uses the real FD001 files where data matters and
tiny hand-made frames where exact arithmetic is checked."""
import numpy as np
import pandas as pd
import pytest

import config as C
from rul import data as D
from rul import evaluation as E
from rul import features as F
from rul import maintenance as M
from rul import preprocessing as P


@pytest.fixture(scope="module")
def fd001():
    return D.load_fd001()


def toy_engine(eid, n, start=1.0):
    rows = {"engine_id": eid, "cycle": np.arange(1, n + 1)}
    for i, col in enumerate(C.CANDIDATE_FEATURES):
        rows[col] = start + np.arange(n) * (i + 1)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- loading
def test_dimensions_match_official_fd001(fd001):
    train, test, final = fd001
    assert train.shape == (20631, 26) and test.shape == (13096, 26)
    assert train["engine_id"].nunique() == 100 and test["engine_id"].nunique() == 100
    assert len(final) == 100 and list(train.columns) == C.ALL_COLUMNS


def test_no_missing_or_duplicate_rows(fd001):
    train, test, _ = fd001
    for df in (train, test):
        assert not df.isna().any().any()
        assert not df.duplicated(C.ID_COLUMNS).any()


def test_cycles_are_contiguous_per_engine(fd001):
    train, test, _ = fd001
    for df in (train, test):
        g = df.groupby("engine_id")["cycle"]
        assert (g.min() == 1).all() and (g.max() == g.count()).all()


# ----------------------------------------------------------------------------- RUL
def test_train_rul_formula(fd001):
    train = D.add_train_rul(fd001[0])
    e1 = train[train.engine_id == 1]
    assert e1["rul"].iloc[-1] == 0 and e1["rul"].iloc[0] == e1["cycle"].max() - 1
    assert (train.groupby("engine_id")["rul"].min() == 0).all()


def test_test_rul_formula(fd001):
    _, test, final = fd001
    t = D.add_test_rul(test, final)
    last = t.groupby("engine_id").tail(1).set_index("engine_id")["rul"]
    assert (last == final).all()                       # final row equals the supplied RUL
    e = t[t.engine_id == 1]
    assert (np.diff(e["rul"].to_numpy()) == -1).all()  # decreases by one per cycle, uncapped


# ----------------------------------------------------------------------------- split + leakage
def test_engine_split_is_disjoint_and_reproducible(fd001):
    ids = fd001[0]["engine_id"].unique()
    a = P.split_engines(ids)
    b = P.split_engines(ids)
    assert a == b
    tr, va = a
    assert not set(tr) & set(va) and len(tr) + len(va) == 100 and len(va) == 20


def test_preprocessing_fitted_on_training_engines_only(fd001):
    train = fd001[0]
    tr, va = P.split_engines(train["engine_id"].unique())
    rows = train[train.engine_id.isin(tr)]
    state, _ = P.fit_preprocessing(rows, tr, va)
    expected_min = rows[state.feature_names].min().to_numpy()
    assert np.allclose(state.scaler.data_min_, expected_min)
    with pytest.raises(ValueError):
        P.fit_preprocessing(train, tr, va)             # validation rows inside fit data -> refused


def test_feature_selection_drops_flat_sensors_and_keeps_order(fd001):
    train = fd001[0]
    tr, va = P.split_engines(train["engine_id"].unique())
    state, report = P.fit_preprocessing(train[train.engine_id.isin(tr)], tr, va)
    assert "sensor1" not in state.feature_names and "setting3" not in state.feature_names
    order = [C.CANDIDATE_FEATURES.index(f) for f in state.feature_names]
    assert order == sorted(order)
    assert "rul" not in state.feature_names and len(report) == len(C.CANDIDATE_FEATURES)


def test_transform_never_uses_rul_as_feature(fd001):
    train = D.add_train_rul(fd001[0])
    tr, va = P.split_engines(train["engine_id"].unique())
    state, _ = P.fit_preprocessing(train[train.engine_id.isin(tr)].drop(columns="rul"), tr, va)
    out = P.transform(train, state)
    assert list(out.columns[2:2 + len(state.feature_names)]) == state.feature_names


# ----------------------------------------------------------------------------- windows
def test_windows_never_cross_engines():
    df = pd.concat([toy_engine(1, 5, 0.0), toy_engine(2, 4, 1000.0)])
    feats = ["sensor2"]
    ws = F.make_windows(df, feats, window_length=3)
    assert len(ws.X) == 9
    e2 = ws.X[ws.engine_id == 2]
    assert (e2 >= 1000).all()                          # engine 2 windows contain only engine 2 values


def test_left_padding_repeats_first_observation():
    df = toy_engine(1, 2, 10.0)
    ws = F.make_windows(df, ["setting1"], window_length=4)
    first = ws.X[0, :, 0]
    assert np.allclose(first, [10, 10, 10, 10])        # 3 pads + first observation
    assert np.allclose(ws.X[1, :, 0], [10, 10, 10, 11])
    assert ws.padded.tolist() == [True, True]


def test_window_label_is_rul_of_final_observation():
    df = toy_engine(1, 6)
    df["rul"] = np.arange(5, -1, -1)
    ws = F.make_windows(df, ["setting1"], window_length=3)
    assert ws.y.tolist() == df["rul"].tolist()
    assert ws.cycle.tolist() == df["cycle"].tolist()
    assert np.allclose(ws.X[4, :, 0], df["setting1"].iloc[2:5])   # cycles 3..5, nothing later


def test_last_only_returns_one_window_per_engine():
    df = pd.concat([toy_engine(1, 5), toy_engine(2, 40)])
    ws = F.make_windows(df, ["sensor2"], window_length=30, last_only=True)
    assert ws.engine_id.tolist() == [1, 2] and ws.cycle.tolist() == [5, 40]
    assert ws.padded.tolist() == [True, False]


def test_window_statistics_values_and_order():
    X = np.array([[[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]], dtype=np.float32)  # (1, L=4, F=2)
    s = F.window_statistics(X)
    last, mean, std, slope = s[0, 0:2], s[0, 2:4], s[0, 4:6], s[0, 6:8]
    assert np.allclose(last, [3, 1]) and np.allclose(mean, [1.5, 1])
    assert np.allclose(std, [np.std([0, 1, 2, 3]), 0]) and np.allclose(slope, [1.0, 0.0])


def test_window_statistics_match_tabular_names(fd001):
    train = fd001[0]
    tr, va = P.split_engines(train["engine_id"].unique())
    state, _ = P.fit_preprocessing(train[train.engine_id.isin(tr)], tr, va)
    ws = F.make_windows(P.transform(train[train.engine_id == 1], state), state.feature_names)
    assert F.window_statistics(ws.X).shape[1] == len(state.tabular_feature_names)


# ----------------------------------------------------------------------------- metrics + rules
def test_nasa_score_asymmetry():
    assert E.nasa_score([50], [50]) == 0
    late, early = E.nasa_score([50], [60]), E.nasa_score([50], [40])
    assert np.isclose(late, np.exp(1) - 1) and np.isclose(early, np.exp(10 / 13) - 1) and late > early


def test_clipping_and_metrics():
    assert E.clip_predictions([-5, 3]).tolist() == [0, 3]
    m = E.regression_metrics([0, 10], [-4, 10])
    assert m["mae"] == 0 and m["rmse"] == 0


@pytest.mark.parametrize("rul,status", [(0, "CRITICAL"), (15, "CRITICAL"), (15.01, "WARNING"),
                                        (30, "WARNING"), (30.5, "NORMAL"), (200, "NORMAL")])
def test_health_thresholds(rul, status):
    assert M.health_status(rul) == status


def test_threshold_validation():
    with pytest.raises(ValueError):
        M.health_status(10, critical=30, warning=15)


# ----------------------------------------------------------------------------- CSV validation
def test_validation_rejects_bad_uploads(fd001):
    good = fd001[1].head(50)
    assert len(D.validate_sensor_frame(good)) == 50
    with pytest.raises(D.DataValidationError):
        D.validate_sensor_frame(good.drop(columns="sensor2"))
    bad = good.copy(); bad["sensor4"] = bad["sensor4"].astype(object); bad.loc[3, "sensor4"] = "abc"
    with pytest.raises(D.DataValidationError):
        D.validate_sensor_frame(bad)
    with pytest.raises(D.DataValidationError):
        D.validate_sensor_frame(pd.concat([good, good.head(1)]))
    with pytest.raises(D.DataValidationError):
        D.validate_sensor_frame(good.iloc[0:0])


def test_validation_drops_label_columns(fd001):
    t = fd001[1].head(20).copy(); t["rul"] = 1; t["RUL"] = 2
    out = D.validate_sensor_frame(t)
    assert "rul" not in out.columns and list(out.columns) == C.ALL_COLUMNS
