# Lifespan: Predictive Maintenance & Remaining Useful Life Estimation

Estimates the **Remaining Useful Life (RUL)** of aircraft turbofan engines from NASA C-MAPSS FD001 sensor data.
Four regressors are compared: Random Forest, XGBoost, CNN-LSTM and GRU. Their predictions drive rule-based
maintenance alerts in a Flask web application.

| Stage | What it is | Where |
|---|---|---|
| 1 | Research pipeline: EDA, leakage-safe preprocessing, 30-cycle windows, 4 models, evaluation, explainability, artifact export | `notebooks/RUL_Predictive_Maintenance.ipynb` |
| 2 | Flask + SQLite dashboard: auth with Admin/User roles, CSV upload, predictions, history, analytics | `webapp/` |

Both stages import the **same** package, `rul/`, for validation, scaling, windowing, metrics, maintenance rules and
inference, so there is exactly one preprocessing implementation.

---

## Results (actual, from the executed notebook)

Test set: the window ending at the **last observed cycle of each of the 100 FD001 test engines**, compared with
`RUL_FD001.txt`. Targets are **uncapped**. Predictions are clipped at 0.

| Model | RMSE | MAE | R² | NASA score |
|---|---|---|---|---|
| **XGBoost** | **22.52** | **16.99** | **0.706** | **2,064** |
| Random Forest | 22.86 | 17.23 | 0.697 | 2,830 |
| CNN-LSTM | 27.27 | 18.65 | 0.569 | 11,703 |
| GRU | 28.16 | 19.69 | 0.541 | 14,408 |

* Model selection used the 20 validation engines only. XGBoost had the lowest validation RMSE (41.61 over all
  validation windows) and also the lowest test RMSE.
* Near failure (true RUL ≤ 30, 25 engines), the neural models are the most precise. MAE is 2.0 (CNN-LSTM) and 3.1 (GRU),
  against 5.4 to 5.6 for the tree models. No model classed a truly CRITICAL engine as NORMAL.
* **Uncapped RUL** was required by the brief. Published FD001 results of RMSE 12 to 16 cap RUL at 125 to 130 cycles,
  so they are **not comparable** with the numbers above.
* The web app's default model is CNN-LSTM because the brief specifies it. That choice does not come from the results.

## Method summary

| Step | Decision |
|---|---|
| Data | NASA C-MAPSS FD001 (official NASA PCoE zip). Verified sizes: train 20,631 × 26, test 13,096 × 26, 100 + 100 engines, 100 final RULs |
| Split | 100 training engines are split by engine into 80 train / 20 validation (seed 42) **before** any fitting |
| Feature selection | Fitted on training rows only. Operational settings are excluded (single operating condition), constant sensors are dropped (≤ 2 distinct values), and a low-variance guard is applied. Result: 14 sensors (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21) |
| Scaling | `MinMaxScaler` fitted on training rows only. Validation/test are transformed, not clipped |
| Targets | train: max cycle − cycle; test: last cycle + supplied RUL − cycle (uncapped) |
| Windows | 30 cycles, per engine, never crossing engines. The label is the RUL of the final cycle. Shorter histories are **left-padded by repeating the first observation** |
| Tree inputs | last, mean, std and least-squares slope of each sensor over the window (56 features) |
| Neural inputs | scaled sequences (30 × 14) |
| CNN-LSTM | Conv1D(64, causal) → LSTM(64) → Dropout(0.3) → Dense(32) → Dense(1, linear) |
| GRU | GRU(64) → Dropout(0.3) → Dense(32) → Dense(1, linear) |
| Training | Adam, Huber loss (δ = 10 cycles), early stopping (patience 12), best checkpoint, fixed seeds, deterministic ops |
| Tuning | small grids on validation RMSE: RF 12 configs, XGBoost 12 configs, 3 configs per network |
| Explainability | RF impurity importance; XGBoost gain importance; TreeSHAP on 300 validation windows (**XGBoost only**) |
| Maintenance | CRITICAL ≤ 15, WARNING ≤ 30, NORMAL > 30 cycles. These are configurable rules on predicted RUL, not probabilities |

## Project layout

```
config.py                  central paths, schema, window, thresholds, seed
rul/                       shared package (notebook + app)
  data.py                  loading, RUL targets, upload validation
  preprocessing.py         engine split, feature selection, scaler state
  features.py              windows, padding, window statistics
  modeling.py              model builders and neural training
  evaluation.py            RMSE, MAE, R², NASA score, clipping
  maintenance.py           threshold rules and recommendations
  inference.py             RULPredictor: loads artifacts once, predicts
notebooks/                 executed research notebook
scripts/build_notebook.py  generates the notebook (single source of its cells)
scripts/capture_screenshots.py
artifacts/                 models, preprocessing.joblib, metadata, metrics, SHAP, sample CSV, code snapshot
reports/figures/           notebook figures
reports/screenshots/       screenshots of the running app (1440, 1024 and 390 px)
webapp/                    Flask app (routes, services, templates, static, bundled fonts/vendor files)
tests/                     80 pytest tests
```

## Windows installation

Requires Python 3.12 (verified with 3.12.10).

```powershell
cd D:\predictive-maintenance-rul
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dataset files go in `data\raw\` (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`). They come from the
official NASA C-MAPSS zip: <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>.

### Stage 1: run the notebook (about 6 minutes on a laptop CPU)

```powershell
.\venv\Scripts\python.exe scripts\build_notebook.py
.\venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks\RUL_Predictive_Maintenance.ipynb
```

This writes every file in `artifacts\` and every figure in `reports\figures\`. Section 11 reloads the artifacts through
`RULPredictor` and checks that it reproduces the notebook's predictions. The measured difference is 0 for all four
models.

You can also open the notebook interactively with `.\venv\Scripts\jupyter-lab.exe` and pick the kernel
"Python 3 (RUL project venv)".

### Stage 2: run the web app

```powershell
.\venv\Scripts\flask.exe --app webapp create-admin     # first time: prompts for name, email, password
.\venv\Scripts\flask.exe --app webapp run --port 5050
```

Open <http://127.0.0.1:5050>. Users register at `/register`. Self-registration always creates the **User** role. The
SQLite database is created automatically at `webapp\instance\rul_app.db`. Uploaded files are stored under random names
in `webapp\uploads\`.

**Demo flow:** sign in as a user, open *Sensor datasets*, upload the sample CSV (*Sample CSV* button, real FD001 test
engines without labels), open the dataset to see all engines ranked by predicted RUL, then *Inspect* an engine in the
prediction workspace. As admin, open *Admin overview* to change thresholds and view model analytics.

## Web application features

* **Auth:** registration, login and logout. Passwords are hashed with Werkzeug, sessions use Flask-Login, and roles
  are checked on the server (`admin_required`). CSRF protection is on every form, open redirects are blocked, and a
  `create-admin` CLI command creates the first admin.
* **User:** upload CSV (validated with the Stage 1 rules; label columns are dropped), download the sample CSV, preview
  records, list engines, choose an engine, cycle and model (CNN-LSTM by default), get the predicted RUL with health
  status and recommendation, compare all four models at that cycle, see the prediction history over cycles and the
  sensor readings, rank all engines (lowest RUL first), save to history, export CSV.
* **Admin:** user, dataset and prediction counts, the 4 read-only models, saved metrics, actual-vs-predicted, feature
  importance, XGBoost SHAP, configurable thresholds, user management (role change, delete) and all prediction
  records. Admins cannot train or upload models.
* **Charts:** Plotly.js, built only from recorded or saved data. No future sensor values or degradation curves are
  drawn.
* **Database:** SQLite through SQLAlchemy. Tables `user`, `dataset`, `prediction` and `settings` have foreign keys
  (enforced), cascades and check constraints (role, status, model name, RUL ≥ 0, 0 ≤ critical < warning).

## Testing

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

80 tests (see `TESTING.md` for the list):

* `tests/test_stage1.py` (26): loading and dimensions, missing/duplicate checks, train and test RUL formulas, engine
  split, preprocessing fitted on training engines only, feature selection and ordering, labels never used as features,
  windows never crossing engines, padding, window labels, window statistics, NASA score, clipping, thresholds, CSV
  validation.
* `tests/test_inference.py` (17): artifacts present, metadata consistent, checksum tampering detected, prediction
  shapes and clipping for all 4 models, **app predictions = notebook predictions**, future rows cannot change a
  prediction, label columns cannot reach models, sample CSV valid, code snapshot identical.
* `tests/test_webapp.py` (37): hashing, login/logout, registration rules, open redirect, create-admin CLI, 403 for
  users on admin pages and actions, login required, upload validation (empty, wrong columns, wrong extension,
  non-numeric, duplicates), per-user dataset isolation, fleet ranking and CSV, app-vs-notebook consistency through
  HTTP, single prediction persisted, default model, thresholds change status, invalid thresholds rejected, cascade
  delete, role change and user delete, DB constraints, every page renders.

## Honest limitations

* Uncapped targets make early-life predictions inherently uncertain: an engine with 300 or 150 cycles left can look
  the same.
* FD001 is simulated data with one operating condition and one fault mode. Results do not transfer to other subsets
  or to real fleets without retraining.
* Explanations cover the tree models only. The neural networks are not explained.
* TensorFlow on native Windows runs on the CPU. Training time is reported in the notebook.

## Dataset citation

A. Saxena, K. Goebel, D. Simon, N. Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure
Simulation*, PHM 2008. NASA Ames Prognostics Center of Excellence.
