import re
from urllib.parse import urlparse

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from webapp.extensions import db
from webapp.models import User

bp = Blueprint("auth", __name__)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _safe_next(target: str | None) -> str | None:
    if target and not urlparse(target).netloc and target.startswith("/") and not target.startswith("//"):
        return target
    return None


def _home():
    return url_for("admin.dashboard") if current_user.is_admin else url_for("main.dashboard")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(_home())
    email = ""
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user, remember=bool(request.form.get("remember")))
            return redirect(_safe_next(request.args.get("next")) or _home())
        flash("Email or password is incorrect.", "error")
    return render_template("auth/login.html", email=email)


@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(_home())
    form = {"name": "", "email": ""}
    if request.method == "POST":
        form = {"name": request.form.get("name", "").strip(), "email": request.form.get("email", "").strip().lower()}
        password, confirm = request.form.get("password", ""), request.form.get("confirm", "")
        errors = []
        if not 2 <= len(form["name"]) <= 100:
            errors.append("Enter your name (2 to 100 characters).")
        if not EMAIL_RE.match(form["email"]) or len(form["email"]) > 150:
            errors.append("Enter a valid email address.")
        elif User.query.filter_by(email=form["email"]).first():
            errors.append("An account with this email already exists.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters.")
        if password != confirm:
            errors.append("Passwords do not match.")
        if errors:
            for e in errors:
                flash(e, "error")
        else:
            user = User(name=form["name"], email=form["email"], role="user")   # self-registration is always "user"
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            login_user(user)
            flash("Welcome. Your account is ready.", "success")
            return redirect(url_for("main.dashboard"))
    return render_template("auth/register.html", form=form)


@bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
