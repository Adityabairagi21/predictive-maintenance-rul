"""Generate notebooks/RUL_Predictive_Maintenance.ipynb from the cells below.

Run:  venv\\Scripts\\python.exe scripts\\build_notebook.py
Then: venv\\Scripts\\jupyter-nbconvert.exe --to notebook --execute --inplace notebooks\\RUL_Predictive_Maintenance.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# Predictive Maintenance & Remaining Useful Life Estimation
### NASA C-MAPSS FD001 · Random Forest, XGBoost, CNN-LSTM and GRU

**Stage 1: research pipeline.** This notebook loads the data, explores degradation, builds leakage-safe
preprocessing and 30-cycle windows, trains and compares four regressors, explains the tree models, applies
rule-based maintenance categories and exports every artifact the Stage 2 Flask application needs.

All preprocessing, window, metric, maintenance and inference logic lives in the `rul/` package. The notebook
and the web application import the same functions, so there is exactly one implementation.

| Section | Content |
|---|---|
| 1 | Setup and reproducibility |
| 2 | Data loading and inspection |
| 3 | Exploratory analysis and degradation patterns |
| 4 | Leakage-safe preprocessing (engine split, feature selection, scaling, RUL targets) |
| 5 | Sliding windows and statistical features |
| 6 | Model development (RF, XGBoost, CNN-LSTM, GRU) |
| 7 | Evaluation on the test engines |
| 8 | Explainable AI (tree models only) |
| 9 | Maintenance intelligence |
| 10 | Artifact export |
| 11 | Inference consistency check |
| 12 | Summary |
""")

md("## 1. Setup and reproducibility")
code(r"""
import sys, os, json, time, platform, shutil, warnings
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn, xgboost, shap
import tensorflow as tf

import config as C
from rul import data as D, preprocessing as P, features as F, modeling as MD
from rul import evaluation as E, maintenance as M

MD.set_seeds(C.SEED)
C.FIGURES.mkdir(parents=True, exist_ok=True)
C.ARTIFACTS.mkdir(parents=True, exist_ok=True)

PALETTE = {"forest": "#243D35", "brass": "#AD9161", "charcoal": "#202321", "grey": "#85847D",
           "critical": "#963F43", "warning": "#B18443", "normal": "#66816B", "stone": "#E6E2D9"}
MODEL_COLORS = {"Random Forest": "#66816B", "XGBoost": "#AD9161", "CNN-LSTM": "#243D35", "GRU": "#85847D"}
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#E6E2D9", "grid.color": "#EEEAE2", "axes.titleweight": "bold",
                                     "axes.labelcolor": "#202321", "text.color": "#202321", "figure.dpi": 110})

def savefig(name):
    plt.tight_layout()
    plt.savefig(C.FIGURES / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()

versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "tensorflow": tf.__version__,
            "keras": tf.keras.__version__, "shap": shap.__version__, "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__, "joblib": joblib.__version__}
print(json.dumps(versions, indent=1))
print("devices:", [d.device_type for d in tf.config.list_physical_devices()], "| seed:", C.SEED)
""")

md(r"""
## 2. Data loading and inspection
Source: NASA Ames Prognostics Center of Excellence, *Turbofan Engine Degradation Simulation* (C-MAPSS), subset FD001
(one operating condition, one fault mode: HPC degradation). The files are whitespace-separated with no header; the
26 columns are engine id, cycle, three operational settings and 21 sensors.
""")
code(r"""
print(json.dumps(C.DATASET_SOURCE, indent=1))
train_raw, test_raw, final_rul = D.load_fd001()
for name, df in [("train", train_raw), ("test", test_raw)]:
    print(f"{name}: {df.shape[0]:,} rows x {df.shape[1]} columns, {df.engine_id.nunique()} engines")
print(f"RUL_FD001: {len(final_rul)} values, min {final_rul.min()}, max {final_rul.max()}")
display(train_raw.head())
display(train_raw.dtypes.value_counts().rename("columns").to_frame())
""")
code(r"""
quality = pd.DataFrame({
    "missing values": [int(train_raw.isna().sum().sum()), int(test_raw.isna().sum().sum())],
    "duplicate rows": [int(train_raw.duplicated().sum()), int(test_raw.duplicated().sum())],
    "duplicate (engine, cycle)": [int(train_raw.duplicated(C.ID_COLUMNS).sum()), int(test_raw.duplicated(C.ID_COLUMNS).sum())],
    "cycles contiguous from 1": [bool((train_raw.groupby("engine_id").cycle.agg(lambda c: (c.values == np.arange(1, len(c)+1)).all())).all()),
                                 bool((test_raw.groupby("engine_id").cycle.agg(lambda c: (c.values == np.arange(1, len(c)+1)).all())).all())],
}, index=["train", "test"])
display(quality)
display(train_raw[C.CANDIDATE_FEATURES].describe().T.round(4))
""")
md("No missing values, no duplicates and contiguous cycles, so no imputation or de-duplication is needed. This is checked again by unit tests.")

md("## 3. Exploratory analysis and degradation patterns\n### 3.1 Engine lifetimes")
code(r"""
life = train_raw.groupby("engine_id").cycle.max()
test_len = test_raw.groupby("engine_id").cycle.max()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(life, bins=25, color=PALETTE["forest"], edgecolor="white"); ax[0].set(title="Training engines: cycles to failure", xlabel="cycles", ylabel="engines")
ax[1].hist(test_len, bins=25, color=PALETTE["brass"], edgecolor="white"); ax[1].set(title="Test engines: observed cycles (truncated)", xlabel="cycles")
savefig("eda_engine_lifetimes")
print(f"training lifetimes: min {life.min()}, median {life.median():.0f}, max {life.max()}")
print(f"test histories: min {test_len.min()}, median {test_len.median():.0f}, max {test_len.max()}; shorter than 30 cycles: {(test_len < C.WINDOW_LENGTH).sum()}")
""")
md("### 3.2 Sensor distributions and constant sensors")
code(r"""
fig, axes = plt.subplots(4, 6, figsize=(16, 9))
for ax, col in zip(axes.flat, C.CANDIDATE_FEATURES):
    ax.hist(train_raw[col], bins=40, color=PALETTE["forest"] if train_raw[col].nunique() > 2 else PALETTE["grey"])
    ax.set_title(f"{col}  (unique={train_raw[col].nunique()})", fontsize=9); ax.tick_params(labelsize=7)
savefig("eda_sensor_distributions")
""")
md("### 3.3 Degradation patterns\nEach line is one engine, aligned on remaining cycles so that 0 is the failure point.")
code(r"""
train_rul = D.add_train_rul(train_raw)
show = ["sensor2", "sensor3", "sensor4", "sensor7", "sensor11", "sensor12", "sensor15", "sensor21"]
sample_engines = train_rul.engine_id.drop_duplicates().sample(12, random_state=C.SEED)
fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
for ax, col in zip(axes.flat, show):
    for e in sample_engines:
        g = train_rul[train_rul.engine_id == e]
        ax.plot(-g["rul"], g[col], lw=0.8, alpha=0.7, color=PALETTE["forest"])
    ax.set_title(col); ax.set_xlabel("cycles before failure")
savefig("eda_degradation_patterns")
corr = train_rul[C.CANDIDATE_FEATURES + ["rul"]].corr(method="spearman")["rul"].drop("rul").sort_values()
display(corr.round(3).to_frame("Spearman correlation with RUL (exploration only)"))
""")
md(r"""
**Reading the plots.** Sensors 2, 3, 4, 8, 11, 13, 15 and 17 rise and 7, 12, 20 and 21 fall as failure approaches.
Sensors 1, 5, 10, 16, 18, 19 and setting 3 are constant. The trends are flat for most of an engine's life and bend in
the last 50 to 100 cycles. This matters for the uncapped RUL target used in this project: early in life, an engine with
300 cycles left looks almost the same as one with 150 left, so large errors on healthy engines are expected.
The correlations above are exploratory only. They are **not** used for feature selection.
""")

md(r"""
## 4. Leakage-safe preprocessing
Order of operations, all fitted on **training-split engines only**:
1. Split the 100 training engines into 80 training and 20 validation engines (by engine, seed 42), before fitting anything.
2. Select features using training-split rows only (rules in `config.py`).
3. Fit `MinMaxScaler` on the selected features of training-split rows only.
4. Transform validation and test rows with the fitted state. The test set never influences any fitted component.

Targets are **uncapped**, exactly as specified:
* training: RUL = max engine cycle − current cycle
* test: RUL = last observed test cycle + supplied final RUL − current cycle
""")
code(r"""
train_engines, val_engines = P.split_engines(train_raw.engine_id.unique())
print(f"train engines: {len(train_engines)} | validation engines: {len(val_engines)} -> {val_engines}")
assert not set(train_engines) & set(val_engines)

tr_rows = train_rul[train_rul.engine_id.isin(train_engines)]
va_rows = train_rul[train_rul.engine_id.isin(val_engines)]
state, selection_report = P.fit_preprocessing(tr_rows.drop(columns="rul"), train_engines, val_engines)
display(selection_report.round(4))
print("selected features (order preserved):", state.feature_names)
""")
code(r"""
test_rul = D.add_test_rul(test_raw, final_rul)
tr_scaled = P.transform(tr_rows, state)
va_scaled = P.transform(va_rows, state)
te_scaled = P.transform(test_rul, state)
summary = pd.DataFrame({s: [d[state.feature_names].min().min(), d[state.feature_names].max().max()]
                        for s, d in [("train", tr_scaled), ("validation", va_scaled), ("test", te_scaled)]},
                       index=["min scaled value", "max scaled value"]).T
display(summary.round(3))
print("Training rows span exactly [0, 1]. Validation/test may fall slightly outside; values are not clipped.")
print(f"RUL ranges -> train: 0..{tr_rows.rul.max()}, validation: 0..{va_rows.rul.max()}, test: {test_rul.rul.min()}..{test_rul.rul.max()}")
""")
md(r"""
**Preprocessing decisions**

| Decision | Choice | Reason |
|---|---|---|
| Split unit | engines, 80/20, seed 42 | rows from one engine must not appear in both training and validation |
| Operational settings | excluded | FD001 has one operating condition; settings are tiny control noise, not degradation |
| Constant sensors | dropped when they have ≤ 2 distinct values on training rows | no information; sensor 6 has only 2 values |
| Low variance | dropped when MinMax-scaled std < 0.02 | guard rule; no remaining sensor triggers it on FD001 |
| Scaling | MinMaxScaler to [0, 1] fitted on training rows | spec requirement; outputs are not clipped |
| Targets | uncapped RUL | spec requirement; no piece-wise cap is applied anywhere |
""")

md(r"""
## 5. Sliding windows and statistical features
* Window length 30. Every observation ends one window; windows are built engine by engine and never cross engines.
* An observation with fewer than 29 predecessors is **left-padded by repeating the engine's first observation**.
* The label of a window is the RUL of its final observation.
* Tree models receive 4 statistics per feature (last, mean, std, least-squares slope). Neural models receive the scaled sequence.
""")
code(r"""
W_tr = F.make_windows(tr_scaled, state.feature_names, C.WINDOW_LENGTH)
W_va = F.make_windows(va_scaled, state.feature_names, C.WINDOW_LENGTH)
W_te_last = F.make_windows(te_scaled, state.feature_names, C.WINDOW_LENGTH, last_only=True)
W_te_all = F.make_windows(te_scaled, state.feature_names, C.WINDOW_LENGTH)
S_tr, S_va, S_te = (F.window_statistics(w.X) for w in (W_tr, W_va, W_te_last))
tab_names = state.tabular_feature_names
pd.DataFrame({
    "windows": [len(W_tr.X), len(W_va.X), len(W_te_last.X), len(W_te_all.X)],
    "padded windows": [int(W_tr.padded.sum()), int(W_va.padded.sum()), int(W_te_last.padded.sum()), int(W_te_all.padded.sum())],
    "sequence shape": [W_tr.X.shape[1:], W_va.X.shape[1:], W_te_last.X.shape[1:], W_te_all.X.shape[1:]],
}, index=["train", "validation", "test (last cycle per engine)", "test (every cycle)"])
""")
code(r"""
# Sanity checks: windows stay inside one engine and the label is the final observation's RUL.
e = val_engines[0]
g = va_scaled[va_scaled.engine_id == e].reset_index(drop=True)
i = 45
w = W_va.X[(W_va.engine_id == e)][i]
assert np.allclose(w, g.loc[i - C.WINDOW_LENGTH + 1:i, state.feature_names].to_numpy(np.float32))
assert W_va.y[(W_va.engine_id == e)][i] == g.loc[i, "rul"]
assert np.allclose(W_va.X[(W_va.engine_id == e)][0], np.repeat(g.loc[[0], state.feature_names].to_numpy(np.float32), C.WINDOW_LENGTH, 0))
print("window content, label and padding checks passed;", len(tab_names), "tabular features, e.g.", tab_names[:3], "...")
""")

md(r"""
## 6. Model development
Model selection uses the **validation engines only** (RMSE over all validation windows). The test engines are used
once, in section 7. Grids are deliberately small so the notebook runs on a laptop CPU.
""")
md("### 6.1 Random Forest")
code(r"""
rf_grid = [dict(max_depth=d, min_samples_leaf=l, max_features=m)
           for d in (12, 20, None) for l in (5, 20) for m in (0.33, 0.6)]
rf_rows = []
t0 = time.perf_counter()
for p in rf_grid:
    m = MD.build_random_forest(n_estimators=200, **p).fit(S_tr, W_tr.y)
    rf_rows.append({**p, **{f"val_{k}": v for k, v in E.regression_metrics(W_va.y, m.predict(S_va)).items() if k != "n"}})
rf_search = pd.DataFrame(rf_rows).sort_values("val_rmse")
display(rf_search.round(3).head(6))
best_rf_params = {k: (None if pd.isna(v) else v) for k, v in rf_search.iloc[0][["max_depth", "min_samples_leaf", "max_features"]].items()}
best_rf_params = {"max_depth": None if best_rf_params["max_depth"] is None else int(best_rf_params["max_depth"]),
                  "min_samples_leaf": int(best_rf_params["min_samples_leaf"]), "max_features": float(best_rf_params["max_features"])}
rf = MD.build_random_forest(n_estimators=300, **best_rf_params).fit(S_tr, W_tr.y)
print("best RF:", best_rf_params, f"| search + refit {time.perf_counter() - t0:.0f}s")
""")
md("### 6.2 XGBoost\nEarly stopping on the validation windows chooses the number of trees.")
code(r"""
xgb_grid = [dict(max_depth=d, learning_rate=lr, min_child_weight=mcw)
            for d in (3, 5, 7) for lr in (0.03, 0.1) for mcw in (1, 10)]
xgb_rows = []
t0 = time.perf_counter()
for p in xgb_grid:
    m = MD.build_xgboost(n_estimators=1500, **p).fit(S_tr, W_tr.y, eval_set=[(S_va, W_va.y)], verbose=False)
    xgb_rows.append({**p, "best_iteration": int(m.best_iteration),
                     **{f"val_{k}": v for k, v in E.regression_metrics(W_va.y, m.predict(S_va)).items() if k != "n"}})
xgb_search = pd.DataFrame(xgb_rows).sort_values("val_rmse")
display(xgb_search.round(3).head(6))
b = xgb_search.iloc[0]
best_xgb_params = {"max_depth": int(b.max_depth), "learning_rate": float(b.learning_rate),
                   "min_child_weight": int(b.min_child_weight), "n_estimators": int(b.best_iteration) + 1}
xgb_model = MD.build_xgboost(early_stopping_rounds=None, **best_xgb_params).fit(S_tr, W_tr.y, verbose=False)
print("best XGBoost:", best_xgb_params, f"| search + refit {time.perf_counter() - t0:.0f}s")
""")
md(r"""
### 6.3 Neural networks: CNN-LSTM and GRU
* **CNN-LSTM:** Conv1D (causal, ReLU) → LSTM → Dropout → Dense (ReLU) → Dense(1, linear)
* **GRU:** GRU → Dropout → Dense (ReLU) → Dense(1, linear)
* Adam, Huber loss, early stopping on validation loss (patience 12, best weights restored), best checkpoint saved
  to disk, fixed seeds and deterministic TensorFlow ops.
* Targets are uncapped RUL divided by 100 for numerically stable training. The Huber delta (0.1 on that scale) equals
  10 cycles. Predictions are multiplied back by 100.
* Search: three moderate configurations per architecture.
""")
code(r"""
CKPT = C.ARTIFACTS / "checkpoints"; CKPT.mkdir(parents=True, exist_ok=True)
n_feat = len(state.feature_names)
nn_configs = {
    "cnn_lstm": [dict(filters=32, lstm_units=64, dropout=0.3, dense_units=32),
                 dict(filters=64, lstm_units=64, dropout=0.3, dense_units=32),
                 dict(filters=32, lstm_units=32, dropout=0.2, dense_units=16)],
    "gru": [dict(gru_units=64, dropout=0.3, dense_units=32),
            dict(gru_units=96, dropout=0.3, dense_units=32),
            dict(gru_units=32, dropout=0.2, dense_units=16)],
}
builders = {"cnn_lstm": MD.build_cnn_lstm, "gru": MD.build_gru}
nn_rows, nn_best = [], {}
for arch, configs in nn_configs.items():
    for k, cfg in enumerate(configs):
        MD.set_seeds(C.SEED)
        t0 = time.perf_counter()
        model = builders[arch](C.WINDOW_LENGTH, n_feat, **cfg)
        model, hist = MD.train_neural(model, W_tr.X, W_tr.y, W_va.X, W_va.y, CKPT / f"{arch}_cfg{k}.keras")
        val = E.regression_metrics(W_va.y, MD.predict_neural(model, W_va.X))
        row = {"model": arch, "config": k, **cfg, "epochs_run": len(hist["loss"]),
               "best_epoch": int(np.argmin(hist["val_loss"])) + 1, "params": model.count_params(),
               "train_seconds": round(time.perf_counter() - t0, 1), **{f"val_{m}": v for m, v in val.items() if m != "n"}}
        nn_rows.append(row)
        print(f"{arch} cfg{k}: val RMSE {val['rmse']:.2f}, best epoch {row['best_epoch']}/{row['epochs_run']}, {row['train_seconds']}s")
        if arch not in nn_best or val["rmse"] < nn_best[arch]["val_rmse"]:
            nn_best[arch] = {"model": model, "history": hist, "config": cfg, "val_rmse": val["rmse"], "index": k}
nn_search = pd.DataFrame(nn_rows)
display(nn_search.round(3))
cnn_lstm, gru = nn_best["cnn_lstm"]["model"], nn_best["gru"]["model"]
cnn_lstm.summary(); gru.summary()
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, arch, title in zip(axes, ["cnn_lstm", "gru"], ["CNN-LSTM", "GRU"]):
    h = nn_best[arch]["history"]
    ax.plot(np.array(h["rmse"]) * MD.TARGET_SCALE, label="training RMSE", color=PALETTE["brass"])
    ax.plot(np.array(h["val_rmse"]) * MD.TARGET_SCALE, label="validation RMSE", color=PALETTE["forest"])
    ax.axvline(int(np.argmin(h["val_loss"])), ls="--", color=PALETTE["grey"], lw=1, label="best epoch")
    ax.set(title=f"{title}: training history (best config)", xlabel="epoch", ylabel="RMSE (cycles)"); ax.legend()
savefig("training_history")
""")
md("### 6.4 Validation comparison and selection")
code(r"""
MODEL_LABEL = C.MODEL_NAMES
models = {"random_forest": rf, "xgboost": xgb_model, "cnn_lstm": cnn_lstm, "gru": gru}

def predict(key, windows):
    if key in ("cnn_lstm", "gru"):
        return E.clip_predictions(MD.predict_neural(models[key], windows.X))
    return E.clip_predictions(models[key].predict(F.window_statistics(windows.X)))

val_table = pd.DataFrame({MODEL_LABEL[k]: E.regression_metrics(W_va.y, predict(k, W_va)) for k in models}).T
display(val_table.round(3))
selected_model = val_table["rmse"].idxmin()
print(f"Lowest validation RMSE: {selected_model}. This is a validation result, decided before the test set is scored.")
""")

md(r"""
## 7. Evaluation on the test engines
Each model predicts from the window ending at the **last observed cycle of every test engine** (100 predictions),
compared with `RUL_FD001.txt`. Negative predictions are clipped to zero.
""")
code(r"""
y_test = W_te_last.y
test_pred = {MODEL_LABEL[k]: predict(k, W_te_last) for k in models}
assert (W_te_last.engine_id == np.arange(1, 101)).all() and np.array_equal(y_test, final_rul.to_numpy())
test_table = pd.DataFrame({m: E.regression_metrics(y_test, p) for m, p in test_pred.items()}).T
test_table = test_table[["rmse", "mae", "r2", "nasa_score"]]
display(test_table.round(3).style.highlight_min(subset=["rmse", "mae", "nasa_score"], color="#E4EBE5").highlight_max(subset=["r2"], color="#E4EBE5"))
""")
code(r"""
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, metric in zip(axes, ["rmse", "mae", "r2", "nasa_score"]):
    vals = test_table[metric]
    ax.bar(vals.index, vals.values, color=[MODEL_COLORS[m] for m in vals.index])
    ax.set_title(metric.upper().replace("_", " ") + (" (higher is better)" if metric == "r2" else " (lower is better)"), fontsize=10)
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(vals.values):
        ax.text(i, v, f"{v:.2f}" if metric != "nasa_score" else f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
savefig("test_model_comparison")
""")
code(r"""
fig, axes = plt.subplots(2, 4, figsize=(17, 8))
for j, (m, p) in enumerate(test_pred.items()):
    ax = axes[0, j]
    ax.scatter(y_test, p, s=18, color=MODEL_COLORS[m], alpha=0.85)
    lim = max(y_test.max(), p.max()) + 5
    ax.plot([0, lim], [0, lim], ls="--", color=PALETTE["grey"], lw=1)
    ax.set(title=f"{m}: actual vs predicted", xlabel="actual RUL", ylabel="predicted RUL", xlim=(0, lim), ylim=(0, lim))
    r = p - y_test
    ax = axes[1, j]
    ax.scatter(y_test, r, s=18, color=MODEL_COLORS[m], alpha=0.85); ax.axhline(0, color=PALETTE["grey"], lw=1)
    ax.set(title=f"{m}: residuals (pred − actual)", xlabel="actual RUL", ylabel="residual (cycles)")
savefig("test_actual_vs_predicted_residuals")
""")
code(r"""
# Error by true-RUL band: how accurate is each model close to failure, where maintenance decisions are made?
bands = pd.cut(y_test, bins=[0, 30, 60, 100, 200], include_lowest=True)
band_table = pd.DataFrame({m: pd.Series(np.abs(p - y_test)).groupby(bands, observed=True).mean() for m, p in test_pred.items()})
band_table["engines"] = pd.Series(y_test).groupby(bands, observed=True).size()
display(band_table.round(2).rename_axis("true RUL band (cycles)").rename(columns=lambda c: c if c == "engines" else f"MAE {c}"))
""")
code(r"""
# Engine-level prediction history: prediction at every observed cycle, each using only data up to that cycle.
hist_engines = [int(e) for e in final_rul.sort_values().index[[5, 50, 95]]]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
for ax, e in zip(axes, hist_engines):
    mask = W_te_all.engine_id == e
    ax.plot(W_te_all.cycle[mask], W_te_all.y[mask], color=PALETTE["charcoal"], lw=2, label="actual RUL")
    for k in models:
        sub = F.WindowSet(W_te_all.X[mask], W_te_all.engine_id[mask], W_te_all.cycle[mask], None, W_te_all.padded[mask])
        ax.plot(sub.cycle, predict(k, sub), lw=1.2, color=MODEL_COLORS[MODEL_LABEL[k]], label=MODEL_LABEL[k])
    ax.set(title=f"Test engine {e} (final true RUL {final_rul[e]})", xlabel="observed cycle", ylabel="RUL (cycles)")
axes[0].legend(fontsize=8)
savefig("test_engine_prediction_history")
""")
md(r"""
**Interpreting the uncapped results.** Because the target is uncapped, an engine early in its life can have a true RUL
anywhere from about 130 to 360 cycles while its sensors look almost the same. No model can resolve that from sensor
data, so errors are largest for healthy engines (see the RUL-band table and the residual plots). Studies on FD001 that
report RMSE around 12 to 16 cap the target at 125 to 130 cycles. **Those numbers are not comparable with the ones here.**
The near-failure bands are what matter for maintenance decisions.
""")

md(r"""
## 8. Explainable AI (tree models only)
* Random Forest: impurity-based feature importance.
* XGBoost: gain-based feature importance and **TreeSHAP** on a sample of 300 validation windows.

These explanations describe **XGBoost and Random Forest only**. They do not explain CNN-LSTM or GRU, which were not analysed with SHAP.
""")
code(r"""
rf_imp = pd.DataFrame({"feature": tab_names, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
gain = xgb_model.get_booster().get_score(importance_type="gain")
xgb_imp = pd.DataFrame({"feature": tab_names, "importance": [gain.get(f"f{i}", 0.0) for i in range(len(tab_names))]})
xgb_imp["importance"] /= xgb_imp["importance"].sum()
xgb_imp = xgb_imp.sort_values("importance", ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, imp, title, col in [(axes[0], rf_imp, "Random Forest: impurity importance (top 15)", PALETTE["normal"]),
                            (axes[1], xgb_imp, "XGBoost: gain importance (top 15)", PALETTE["brass"])]:
    top = imp.head(15).iloc[::-1]
    ax.barh(top.feature, top.importance, color=col); ax.set_title(title)
savefig("feature_importance_rf_xgb")
""")
code(r"""
rng = np.random.default_rng(C.SEED)
shap_idx = np.sort(rng.choice(len(S_va), size=300, replace=False))
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(S_va[shap_idx])
shap_summary = pd.DataFrame({"feature": tab_names, "mean_abs_shap": np.abs(shap_values).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
shap_summary["sensor"] = shap_summary.feature.str.split("__").str[0]
shap_summary["statistic"] = shap_summary.feature.str.split("__").str[1]
plt.figure()
shap.summary_plot(shap_values, S_va[shap_idx], feature_names=tab_names, max_display=15, show=False)
plt.title("XGBoost TreeSHAP: 300 validation windows (explains XGBoost only)", fontsize=11)
savefig("shap_summary_xgboost")
display(shap_summary.head(10).round(3))
display(shap_summary.groupby("sensor").mean_abs_shap.sum().sort_values(ascending=False).round(3).to_frame("XGBoost SHAP by sensor"))
additivity = np.abs(shap_values.sum(1) + explainer.expected_value - xgb_model.predict(S_va[shap_idx])).max()
print(f"SHAP additivity check (max |sum(SHAP)+base - prediction|): {additivity:.4f} cycles")
""")

md(r"""
## 9. Maintenance intelligence
Rule-based categories applied to the clipped predicted RUL (configurable in the app):
CRITICAL ≤ 15 cycles, WARNING 15 to 30 cycles, NORMAL > 30 cycles. These are threshold rules on a regression output,
**not** a trained classifier and not a failure probability. Below, the same rules are applied to the true test RUL to
see how often each model puts an engine in the right category.
""")
code(r"""
true_status = M.health_status(y_test)
rows = []
for m, p in test_pred.items():
    s = M.health_status(p)
    rows.append({"model": m, "category agreement": (s == true_status).mean(),
                 "true CRITICAL caught as CRITICAL": int(((s == "CRITICAL") & (true_status == "CRITICAL")).sum()),
                 "true CRITICAL (engines)": int((true_status == "CRITICAL").sum()),
                 "missed: true CRITICAL predicted NORMAL": int(((s == "NORMAL") & (true_status == "CRITICAL")).sum()),
                 "false alarm: true NORMAL predicted CRITICAL": int(((s == "CRITICAL") & (true_status == "NORMAL")).sum())})
display(pd.DataFrame(rows).set_index("model").round(3))
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
order = list(C.HEALTH_LABELS)
for ax, (m, p) in zip(axes, test_pred.items()):
    cm = pd.crosstab(pd.Categorical(true_status, order), pd.Categorical(M.health_status(p), order), dropna=False)
    sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap=sns.light_palette(PALETTE["forest"], as_cmap=True), ax=ax)
    ax.set(title=m, xlabel="predicted category", ylabel="true category")
savefig("maintenance_category_agreement")
""")

md("## 10. Artifact export")
code(r"""
from rul.inference import MODEL_FILES, sha256
A = C.ARTIFACTS
for sub in ("models", "metrics", "explainability", "sample", "code"):
    (A / sub).mkdir(parents=True, exist_ok=True)

joblib.dump(rf, A / MODEL_FILES["random_forest"], compress=3)
joblib.dump(xgb_model, A / MODEL_FILES["xgboost"])
cnn_lstm.save(A / MODEL_FILES["cnn_lstm"]); gru.save(A / MODEL_FILES["gru"])
joblib.dump(state, A / "preprocessing.joblib")
shutil.rmtree(CKPT, ignore_errors=True)   # per-config checkpoints are not needed after selection

# metrics, predictions and explanations
val_table.round(6).to_csv(A / "metrics" / "validation_metrics.csv", index_label="model")
test_table.round(6).to_csv(A / "metrics" / "test_metrics.csv", index_label="model")
pd.concat([rf_search.assign(model="random_forest"), xgb_search.assign(model="xgboost"), nn_search]).to_csv(A / "metrics" / "hyperparameter_search.csv", index=False)
band_table.to_csv(A / "metrics" / "test_mae_by_rul_band.csv")
pred_df = pd.DataFrame({"engine_id": W_te_last.engine_id, "last_cycle": W_te_last.cycle, "actual_rul": y_test})
for k in models:
    pred_df[f"pred_{k}"] = test_pred[MODEL_LABEL[k]]
pred_df.to_csv(A / "metrics" / "test_predictions.csv", index=False)
json.dump({arch: {kk: [float(x) for x in v] for kk, v in nn_best[arch]["history"].items()} for arch in nn_best},
          open(A / "metrics" / "training_history.json", "w"), indent=1)
rf_imp.to_csv(A / "explainability" / "rf_feature_importance.csv", index=False)
xgb_imp.to_csv(A / "explainability" / "xgb_feature_importance.csv", index=False)
shap_summary.to_csv(A / "explainability" / "xgb_shap_summary.csv", index=False)
np.savez_compressed(A / "explainability" / "xgb_shap_sample.npz", shap_values=shap_values, features=S_va[shap_idx],
                    feature_names=np.array(tab_names), expected_value=float(explainer.expected_value))

# demonstration CSV: real test-set observations of 12 engines (no labels)
demo_engines = sorted(int(e) for e in final_rul.sort_values().index[::9][:12])
sample = test_raw[test_raw.engine_id.isin(demo_engines)][C.ALL_COLUMNS]
sample.to_csv(A / "sample" / "sample_input.csv", index=False)

# reusable code snapshot (the app imports the same package from rul/)
for f in (ROOT / "rul").glob("*.py"):
    shutil.copy2(f, A / "code" / f.name)
shutil.copy2(ROOT / "config.py", A / "code" / "config.py")

thresholds = {"critical": C.CRITICAL_THRESHOLD, "warning": C.WARNING_THRESHOLD,
              "rule": "CRITICAL if RUL <= critical; WARNING if critical < RUL <= warning; NORMAL otherwise",
              "note": "rule-based categories on predicted RUL, not probabilities"}
json.dump(thresholds, open(A / "thresholds.json", "w"), indent=1)
print("demo engines:", demo_engines, "| sample rows:", len(sample))
""")
code(r"""
tracked = ["preprocessing.joblib", *MODEL_FILES.values()]
metadata = {
    "project": "Predictive Maintenance & RUL Estimation (NASA C-MAPSS FD001)",
    "model_version": "1.0.0",
    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "dataset": {**C.DATASET_SOURCE, "subset": "FD001", "train_rows": int(len(train_raw)), "test_rows": int(len(test_raw)),
                "train_engines": 100, "test_engines": 100},
    "library_versions": versions,
    "seed": C.SEED,
    "split": {"train_engines": train_engines, "validation_engines": val_engines, "unit": "engine"},
    "feature_names": state.feature_names,
    "feature_selection": selection_report.to_dict(orient="records"),
    "tabular_feature_names": tab_names,
    "stat_features": C.STAT_FEATURES,
    "window_length": C.WINDOW_LENGTH,
    "padding_policy": C.PADDING_POLICY,
    "target": "uncapped RUL (train: max cycle - cycle; test: last cycle + supplied RUL - cycle)",
    "prediction_clipping": "predictions < 0 are set to 0",
    "neural_target_scale": MD.TARGET_SCALE, "huber_delta_cycles": MD.HUBER_DELTA_CYCLES,
    "thresholds": thresholds,
    "models": {
        "random_forest": {"name": "Random Forest", "params": best_rf_params, "n_estimators": 300, "input": "tabular window statistics"},
        "xgboost": {"name": "XGBoost", "params": best_xgb_params, "input": "tabular window statistics"},
        "cnn_lstm": {"name": "CNN-LSTM", "params": nn_best["cnn_lstm"]["config"], "architecture": "Conv1D -> LSTM -> Dropout -> Dense -> Dense(1, linear)",
                     "trainable_params": int(cnn_lstm.count_params()), "input": f"scaled sequence ({C.WINDOW_LENGTH}, {n_feat})"},
        "gru": {"name": "GRU", "params": nn_best["gru"]["config"], "architecture": "GRU -> Dropout -> Dense -> Dense(1, linear)",
                "trainable_params": int(gru.count_params()), "input": f"scaled sequence ({C.WINDOW_LENGTH}, {n_feat})"},
    },
    "selection": {"criterion": "lowest validation RMSE over all validation windows", "lowest_validation_rmse": selected_model,
                  "app_default_model": C.MODEL_NAMES[C.DEFAULT_MODEL] + " (specified by the project brief, not by the results)"},
    "metrics": {"validation": val_table.round(6).to_dict(orient="index"), "test": test_table.round(6).to_dict(orient="index")},
    "artifact_sha256": {rel: sha256(A / rel) for rel in tracked},
}
json.dump(metadata, open(A / "model_metadata.json", "w"), indent=1, default=str)
print(json.dumps(metadata["artifact_sha256"], indent=1))
print(sorted(str(p.relative_to(A)) for p in A.rglob("*") if p.is_file()))
""")

md(r"""
## 11. Inference consistency check
The saved artifacts are reloaded through `rul.inference.RULPredictor`, the class the Flask app uses. It receives the
**raw** test file, so it repeats validation, scaling, windowing and prediction on its own. Its outputs must match the
in-memory notebook predictions.
""")
code(r"""
from rul.inference import RULPredictor
predictor = RULPredictor(C.ARTIFACTS)
scaled_app = predictor.prepare(test_raw)
rows = []
for k in models:
    app_latest = predictor.predict_latest(scaled_app, k).sort_values("engine_id")
    diff = np.abs(app_latest.predicted_rul.to_numpy() - test_pred[MODEL_LABEL[k]])
    hist = predictor.predict_history(scaled_app, hist_engines[0], k)
    mask = W_te_all.engine_id == hist_engines[0]
    sub = F.WindowSet(W_te_all.X[mask], W_te_all.engine_id[mask], W_te_all.cycle[mask], None, W_te_all.padded[mask])
    rows.append({"model": MODEL_LABEL[k], "max |app - notebook| (100 engines)": float(diff.max()),
                 "max |app - notebook| (full history, 1 engine)": float(np.abs(hist.predicted_rul.to_numpy() - predict(k, sub)).max())})
consistency = pd.DataFrame(rows).set_index("model")
display(consistency)
TOL = 1e-3
assert (consistency.to_numpy() <= TOL).all(), "app and notebook predictions differ"
one = predictor.predict_at(scaled_app, 1, 10, "cnn_lstm")
print(f"All differences <= {TOL} cycles. Early-cycle example (padding):", one)
consistency.to_csv(C.ARTIFACTS / "metrics" / "inference_consistency.csv")
""")

md("## 12. Summary")
code(r"""
print("Selected features:", len(state.feature_names), state.feature_names)
print("Windows -> train", len(W_tr.X), "| validation", len(W_va.X), "| test engines", len(W_te_last.X))
print("\nValidation (all windows):"); print(val_table[["rmse", "mae", "r2"]].round(2).to_string())
print("\nTest (last cycle of 100 engines):"); print(test_table.round(2).to_string())
print(f"\nLowest validation RMSE: {selected_model}; lowest test RMSE: {test_table.rmse.idxmin()}")
""")
md(r"""
* All four models were trained on the same 80 engines, tuned on the same 20 validation engines and evaluated once on the
  100 test engines. The comparison and the conclusions follow the numbers printed above.
* Targets are uncapped, as specified, so absolute errors are not comparable with capped-RUL studies.
* SHAP explanations cover XGBoost only. Random Forest is explained with feature importance. The neural models are not
  explained here.
* Maintenance categories are threshold rules on predicted RUL, not probabilities.
* The Flask application loads `artifacts/` through `RULPredictor`, which section 11 checked against the notebook.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "RUL_Predictive_Maintenance.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
