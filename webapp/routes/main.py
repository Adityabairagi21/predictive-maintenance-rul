"""User-facing pages: dashboard, datasets, prediction workspace, history, model insights."""
import io
import logging

import pandas as pd
from flask import (Blueprint, Response, abort, flash, jsonify, redirect, render_template, request, send_file,
                   url_for)
from flask_login import current_user, login_required

import config as C
from rul.data import DataValidationError
from webapp.extensions import db
from webapp.models import Dataset, Prediction
from webapp.services import analytics, charts, datasets, engine

bp = Blueprint("main", __name__)
log = logging.getLogger(__name__)
TREND_SENSORS = ["sensor11", "sensor4", "sensor12", "sensor7"]


def _model_arg(default=C.DEFAULT_MODEL) -> str:
    m = request.values.get("model", default)
    return m if m in C.MODEL_NAMES else default


def _own_dataset(dataset_id: int) -> Dataset:
    ds = db.session.get(Dataset, dataset_id)
    if ds is None or (ds.user_id != current_user.id and not current_user.is_admin):
        abort(404)
    return ds


def _csv_response(df: pd.DataFrame, filename: str) -> Response:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@bp.route("/")
@login_required
def dashboard():
    crit, warn = engine.thresholds()
    latest = current_user.datasets.order_by(Dataset.uploaded_at.desc(), Dataset.id.desc()).first()
    ctx = {"latest": latest, "crit": crit, "warn": warn,
           "total_predictions": current_user.predictions.count(),
           "recent": current_user.predictions.order_by(Prediction.created_at.desc()).limit(6).all(),
           "perf_chart": charts.metric_bars(analytics.test_metrics(), "rmse", 230)}
    if latest is not None:
        try:
            fleet = engine.fleet(latest, C.DEFAULT_MODEL)
            raw = engine.raw_frame(latest)
            focus = int(fleet.iloc[0].engine_id)
            ctx.update(fleet=fleet, focus_engine=focus,
                       fleet_chart=charts.fleet_bar(fleet, crit, warn),
                       donut=charts.health_donut(fleet),
                       trend_chart=charts.sensor_trends_normalised(raw, focus, TREND_SENSORS, 300),
                       n_critical=int((fleet.health_status == "CRITICAL").sum()),
                       n_warning=int((fleet.health_status == "WARNING").sum()),
                       avg_rul=float(fleet.predicted_rul.mean()))
        except (DataValidationError, OSError) as exc:
            log.exception("dashboard failed for dataset %s", latest.id)
            flash(f"The latest dataset could not be analysed: {exc}", "error")
    return render_template("user/dashboard.html", **ctx)


# ---------------------------------------------------------------- datasets
@bp.route("/datasets", methods=["GET", "POST"])
@login_required
def dataset_list():
    if request.method == "POST":
        try:
            ds = datasets.save_upload(request.files.get("file"), current_user)
            flash(f"{ds.filename} uploaded: {ds.row_count:,} rows across {ds.engine_count} engines.", "success")
            return redirect(url_for("main.dataset_detail", dataset_id=ds.id))
        except datasets.UploadError as exc:
            flash(str(exc), "error")
    items = current_user.datasets.order_by(Dataset.uploaded_at.desc(), Dataset.id.desc()).all()
    return render_template("user/datasets.html", items=items, required=engine.predictor().state.feature_names)


@bp.route("/datasets/sample.csv")
@login_required
def sample_csv():
    path = engine.predictor().dir / "sample" / "sample_input.csv"
    return send_file(path, mimetype="text/csv", as_attachment=True, download_name="sample_sensor_input.csv")


@bp.route("/datasets/<int:dataset_id>")
@login_required
def dataset_detail(dataset_id):
    ds = _own_dataset(dataset_id)
    model = _model_arg()
    crit, warn = engine.thresholds()
    raw = engine.raw_frame(ds)
    fleet = engine.fleet(ds, model)
    page = max(1, request.args.get("page", 1, type=int))
    per = 25
    preview = raw.iloc[(page - 1) * per: page * per]
    return render_template("user/dataset_detail.html", ds=ds, model=model, fleet=fleet, crit=crit, warn=warn,
                           engines=engine.engines(ds), preview=preview, page=page,
                           pages=max(1, -(-len(raw) // per)), columns=list(raw.columns),
                           fleet_chart=charts.fleet_bar(fleet, crit, warn, 300), donut=charts.health_donut(fleet, 240))


@bp.route("/datasets/<int:dataset_id>/fleet.csv")
@login_required
def fleet_csv(dataset_id):
    ds = _own_dataset(dataset_id)
    model = _model_arg()
    out = engine.fleet(ds, model).copy()
    out.insert(2, "model", C.MODEL_NAMES[model])
    out["model_version"] = engine.predictor().model_version
    out["predicted_rul"] = out.predicted_rul.round(2)
    return _csv_response(out, f"rul_predictions_dataset{ds.id}_{model}.csv")


@bp.route("/datasets/<int:dataset_id>/fleet/save", methods=["POST"])
@login_required
def fleet_save(dataset_id):
    ds = _own_dataset(dataset_id)
    model = _model_arg()
    fleet = engine.fleet(ds, model)
    version = engine.predictor().model_version
    db.session.add_all([Prediction(user_id=current_user.id, dataset_id=ds.id, engine_id=int(r.engine_id),
                                   observed_cycle=int(r.cycle), model_name=model, model_version=version,
                                   predicted_rul=float(r.predicted_rul), health_status=r.health_status)
                        for r in fleet.itertuples()])
    db.session.commit()
    flash(f"Saved {len(fleet)} latest-cycle predictions ({C.MODEL_NAMES[model]}) to your history.", "success")
    return redirect(url_for("main.dataset_detail", dataset_id=ds.id, model=model))


@bp.route("/datasets/<int:dataset_id>/delete", methods=["POST"])
@login_required
def dataset_delete(dataset_id):
    ds = _own_dataset(dataset_id)
    name = ds.filename
    datasets.delete_dataset(ds)
    flash(f"{name} and its predictions were deleted.", "info")
    return redirect(url_for("main.dataset_list"))


@bp.route("/api/datasets/<int:dataset_id>/engines/<int:engine_id>/cycles")
@login_required
def engine_cycles(dataset_id, engine_id):
    ds = _own_dataset(dataset_id)
    cycles = engine.raw_frame(ds).query("engine_id == @engine_id").cycle.astype(int).tolist()
    if not cycles:
        abort(404)
    return jsonify(cycles=cycles)


@bp.route("/api/datasets/<int:dataset_id>/engines")
@login_required
def dataset_engines(dataset_id):
    ds = _own_dataset(dataset_id)
    e = engine.engines(ds)
    return jsonify(engines=[{"engine_id": int(r.engine_id), "last_cycle": int(r.last_cycle)} for r in e.itertuples()])


# ---------------------------------------------------------------- prediction workspace
@bp.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    items = current_user.datasets.order_by(Dataset.uploaded_at.desc(), Dataset.id.desc()).all()
    if not items:
        flash("Upload a sensor CSV first. You can start with the sample file.", "info")
        return redirect(url_for("main.dataset_list"))
    ds = _own_dataset(request.values.get("dataset_id", items[0].id, type=int))
    eng = engine.engines(ds)
    engine_id = request.values.get("engine_id", int(eng.engine_id.iloc[0]), type=int)
    if engine_id not in set(eng.engine_id):
        flash(f"Engine {engine_id} is not in this dataset.", "error")
        engine_id = int(eng.engine_id.iloc[0])
    last_cycle = int(eng.set_index("engine_id").loc[engine_id, "last_cycle"])
    cycle = request.values.get("cycle", last_cycle, type=int)
    model = _model_arg()
    crit, warn = engine.thresholds()
    result, all_models = None, {}
    if request.method == "POST":
        try:
            result = engine.predict_one(ds, engine_id, cycle, model)
            all_models = {k: engine.predict_one(ds, engine_id, cycle, k) for k in C.MODEL_NAMES}
            db.session.add(Prediction(user_id=current_user.id, dataset_id=ds.id, engine_id=engine_id,
                                      observed_cycle=cycle, model_name=model,
                                      model_version=engine.predictor().model_version,
                                      predicted_rul=result["predicted_rul"], health_status=result["health_status"]))
            db.session.commit()
        except ValueError as exc:
            flash(str(exc), "error")
    raw = engine.raw_frame(ds)
    hist = engine.history(ds, engine_id, model)
    stored = pd.DataFrame([(p.observed_cycle, p.predicted_rul) for p in current_user.predictions.filter_by(
        dataset_id=ds.id, engine_id=engine_id, model_name=model)], columns=["observed_cycle", "predicted_rul"])
    return render_template("user/predict.html", items=items, ds=ds, engines=eng, engine_id=engine_id, cycle=cycle,
                           last_cycle=last_cycle, model=model, result=result, all_models=all_models, crit=crit, warn=warn,
                           history_chart=charts.rul_history(hist, crit, warn, cycle, stored),
                           sensor_charts=[(s, charts.single_sensor(raw, engine_id, s, cycle)) for s in TREND_SENSORS],
                           cycles=raw[raw.engine_id == engine_id].cycle.astype(int).tolist())


# ---------------------------------------------------------------- history + insights
@bp.route("/history")
@login_required
def history():
    q = current_user.predictions
    status = request.args.get("status", "")
    if status in C.HEALTH_LABELS:
        q = q.filter_by(health_status=status)
    page = max(1, request.args.get("page", 1, type=int))
    rows = q.order_by(Prediction.created_at.desc(), Prediction.id.desc()).paginate(page=page, per_page=20, error_out=False)
    return render_template("user/history.html", rows=rows, status=status)


@bp.route("/history.csv")
@login_required
def history_csv():
    rows = current_user.predictions.order_by(Prediction.created_at.desc()).all()
    df = pd.DataFrame([{"created_at": p.created_at.strftime("%Y-%m-%d %H:%M:%S"), "dataset": p.dataset.filename,
                        "engine_id": p.engine_id, "observed_cycle": p.observed_cycle, "model": p.model_label,
                        "model_version": p.model_version, "predicted_rul": round(p.predicted_rul, 2),
                        "health_status": p.health_status} for p in rows],
                      columns=["created_at", "dataset", "engine_id", "observed_cycle", "model", "model_version",
                               "predicted_rul", "health_status"])
    return _csv_response(df, "prediction_history.csv")


@bp.route("/insights")
@login_required
def insights():
    return render_template("shared/insights.html", **insight_context())


def insight_context() -> dict:
    tm = analytics.test_metrics()
    meta = engine.predictor().metadata
    return {"test_metrics": tm, "val_metrics": analytics.validation_metrics(), "bands": analytics.band_errors(),
            "cards": analytics.model_cards(meta), "meta": meta,
            "rmse_chart": charts.metric_bars(tm, "rmse"), "mae_chart": charts.metric_bars(tm, "mae"),
            "r2_chart": charts.metric_bars(tm, "r2"), "nasa_chart": charts.metric_bars(tm, "nasa_score"),
            "avp_chart": charts.actual_vs_predicted(analytics.test_predictions()),
            "rf_chart": charts.importance_bars(analytics.rf_importance(), "importance", charts.MODEL_COLORS["Random Forest"]),
            "xgb_chart": charts.importance_bars(analytics.xgb_importance(), "importance", charts.BRASS),
            "shap_chart": charts.importance_bars(analytics.shap_summary(), "mean_abs_shap", charts.FOREST),
            "shap_sensor_chart": charts.importance_bars(analytics.shap_by_sensor(), "mean_abs_shap", charts.FOREST, top=14)}
