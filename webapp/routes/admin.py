"""Administrator pages. Admins see analytics and manage users/thresholds; they cannot train or replace models."""
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user
from sqlalchemy import func

import config as C
from rul.maintenance import validate_thresholds
from webapp.extensions import db
from webapp.models import Dataset, Prediction, Settings, User
from webapp.routes import admin_required
from webapp.routes.main import insight_context
from webapp.services import engine

bp = Blueprint("admin", __name__, url_prefix="/admin")


@bp.route("/")
@admin_required
def dashboard():
    status_counts = dict(db.session.query(Prediction.health_status, func.count()).group_by(Prediction.health_status).all())
    ctx = insight_context()
    ctx.update(
        n_users=User.query.count(), n_admins=User.query.filter_by(role="admin").count(),
        n_datasets=Dataset.query.count(), n_predictions=Prediction.query.count(),
        status_counts={s: status_counts.get(s, 0) for s in C.HEALTH_LABELS},
        recent=Prediction.query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(8).all(),
        settings=Settings.current(), model_files=engine.predictor().model_keys,
    )
    return render_template("admin/dashboard.html", **ctx)


@bp.route("/thresholds", methods=["POST"])
@admin_required
def thresholds():
    try:
        crit = float(request.form.get("critical_threshold", ""))
        warn = float(request.form.get("warning_threshold", ""))
        validate_thresholds(crit, warn)
        if warn > 500:
            raise ValueError("Warning threshold must be 500 cycles or less.")
    except ValueError as exc:
        flash(f"Thresholds not saved: {exc if 'threshold' in str(exc).lower() else 'enter numbers with 0 <= critical < warning.'}", "error")
        return redirect(url_for("admin.dashboard") + "#thresholds")
    s = Settings.current()
    s.critical_threshold, s.warning_threshold = crit, warn
    db.session.commit()
    flash(f"Thresholds updated: CRITICAL ≤ {crit:g}, WARNING ≤ {warn:g} cycles. New predictions use these values.", "success")
    return redirect(url_for("admin.dashboard") + "#thresholds")


@bp.route("/users")
@admin_required
def users():
    rows = (db.session.query(User, func.count(Prediction.id))
            .outerjoin(Prediction, Prediction.user_id == User.id).group_by(User.id).order_by(User.created_at).all())
    ds_counts = dict(db.session.query(Dataset.user_id, func.count()).group_by(Dataset.user_id).all())
    return render_template("admin/users.html", rows=rows, ds_counts=ds_counts)


@bp.route("/users/<int:user_id>/role", methods=["POST"])
@admin_required
def change_role(user_id):
    user = db.session.get(User, user_id) or abort_404()
    role = request.form.get("role")
    if role not in ("admin", "user"):
        flash("Unknown role.", "error")
    elif user.id == current_user.id:
        flash("You cannot change your own role.", "error")
    else:
        user.role = role
        db.session.commit()
        flash(f"{user.name} is now {'an administrator' if role == 'admin' else 'a user'}.", "success")
    return redirect(url_for("admin.users"))


@bp.route("/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def delete_user(user_id):
    user = db.session.get(User, user_id) or abort_404()
    if user.id == current_user.id:
        flash("You cannot delete your own account.", "error")
        return redirect(url_for("admin.users"))
    from webapp.services.datasets import delete_dataset
    for ds in user.datasets.all():
        delete_dataset(ds)
    db.session.delete(user)
    db.session.commit()
    flash(f"{user.name} and their data were deleted.", "info")
    return redirect(url_for("admin.users"))


@bp.route("/predictions")
@admin_required
def predictions():
    page = max(1, request.args.get("page", 1, type=int))
    rows = Prediction.query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).paginate(page=page, per_page=25, error_out=False)
    return render_template("admin/predictions.html", rows=rows)


def abort_404():
    from flask import abort
    abort(404)
