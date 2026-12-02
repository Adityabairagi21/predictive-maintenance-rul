"""Flask application factory for the predictive-maintenance dashboard.

Run:          venv\\Scripts\\flask.exe --app webapp run
First admin:  venv\\Scripts\\flask.exe --app webapp create-admin
"""
import logging
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import click
from flask import Flask, render_template
from flask_wtf.csrf import CSRFError

import config as C
from webapp.extensions import csrf, db, login_manager

APP_DIR = Path(__file__).resolve().parent


def _secret_key(instance: Path) -> str:
    if os.environ.get("RUL_SECRET_KEY"):
        return os.environ["RUL_SECRET_KEY"]
    key_file = instance / "secret_key"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    return key_file.read_text().strip()


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, instance_path=str(APP_DIR / "instance"))
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    app.config.update(
        SECRET_KEY=_secret_key(Path(app.instance_path)),
        SQLALCHEMY_DATABASE_URI="sqlite:///" + str(Path(app.instance_path) / "rul_app.db").replace("\\", "/"),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        UPLOAD_FOLDER=str(APP_DIR / "uploads"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
        ARTIFACTS_DIR=str(C.ARTIFACTS),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    from webapp import models  # noqa: F401  (register tables)

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(models.User, int(user_id))

    from webapp.routes import admin, auth, main
    app.register_blueprint(auth.bp)
    app.register_blueprint(main.bp)
    app.register_blueprint(admin.bp)

    from webapp.services import presentation
    app.jinja_env.globals.update(model_names=C.MODEL_NAMES, status_class=presentation.status_class,
                                 fmt_rul=presentation.fmt_rul,
                                 short_action=presentation.short_action)

    @app.errorhandler(403)
    def forbidden(e):
        return render_template("errors/error.html", code=403, title="Access restricted",
                               message="This area is available to administrators only."), 403

    @app.errorhandler(404)
    def not_found(e):
        return render_template("errors/error.html", code=404, title="Page not found",
                               message="The page you requested does not exist or was moved."), 404

    @app.errorhandler(413)
    def too_large(e):
        return render_template("errors/error.html", code=413, title="File too large",
                               message="Uploads are limited to 10 MB."), 413

    @app.errorhandler(CSRFError)
    def csrf_error(e):
        return render_template("errors/error.html", code=400, title="Session expired",
                               message="Your form session expired. Please go back and try again."), 400

    @app.errorhandler(500)
    def server_error(e):
        return render_template("errors/error.html", code=500, title="Something went wrong",
                               message="An unexpected error occurred. The details were logged."), 500

    with app.app_context():
        db.create_all()
        models.Settings.current()

    register_cli(app)
    return app


def register_cli(app: Flask) -> None:
    from webapp.models import User

    @app.cli.command("create-admin")
    @click.option("--name", prompt=True)
    @click.option("--email", prompt=True)
    @click.option("--password", prompt=True, hide_input=True, confirmation_prompt=True)
    def create_admin(name, email, password):
        """Create the initial administrator account (or promote an existing user)."""
        email = email.strip().lower()
        if len(password) < 8:
            raise click.UsageError("Password must be at least 8 characters.")
        user = User.query.filter_by(email=email).first()
        if user:
            user.role = "admin"
            click.echo(f"Existing user {email} promoted to admin.")
        else:
            user = User(name=name.strip(), email=email, role="admin")
            user.set_password(password)
            db.session.add(user)
            click.echo(f"Admin {email} created.")
        db.session.commit()

    @app.cli.command("init-db")
    def init_db():
        """Create all tables (idempotent)."""
        db.create_all()
        click.echo("Database ready.")
