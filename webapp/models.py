"""SQLite schema (SQLAlchemy ORM): User, Dataset, Prediction, Settings."""
from datetime import datetime, timezone

from flask_login import UserMixin
from sqlalchemy import CheckConstraint
from werkzeug.security import check_password_hash, generate_password_hash

import config as C
from webapp.extensions import db

from sqlalchemy import event
from sqlalchemy.engine import Engine

ROLES = ("admin", "user")


@event.listens_for(Engine, "connect")
def _sqlite_foreign_keys(dbapi_connection, _record):
    """SQLite enforces foreign keys only when asked to."""
    if dbapi_connection.__class__.__module__.startswith("sqlite3"):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(UserMixin, db.Model):
    __tablename__ = "user"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), nullable=False, unique=True, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(10), nullable=False, default="user")
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    datasets = db.relationship("Dataset", back_populates="user", cascade="all, delete-orphan", lazy="dynamic")
    predictions = db.relationship("Prediction", back_populates="user", cascade="all, delete-orphan", lazy="dynamic")

    __table_args__ = (CheckConstraint("role in ('admin', 'user')", name="ck_user_role"),)

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def initials(self) -> str:
        parts = [p for p in self.name.split() if p]
        return "".join(p[0] for p in parts[:2]).upper() or "U"


class Dataset(db.Model):
    __tablename__ = "dataset"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True)
    filename = db.Column(db.String(255), nullable=False)          # original, sanitised name shown to the user
    stored_path = db.Column(db.String(255), nullable=False)       # random name inside the upload folder
    uploaded_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    engine_count = db.Column(db.Integer, nullable=False)
    row_count = db.Column(db.Integer, nullable=False)

    user = db.relationship("User", back_populates="datasets")
    predictions = db.relationship("Prediction", back_populates="dataset", cascade="all, delete-orphan", lazy="dynamic")

    __table_args__ = (CheckConstraint("engine_count > 0 AND row_count > 0", name="ck_dataset_counts"),)


class Prediction(db.Model):
    __tablename__ = "prediction"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey("dataset.id", ondelete="CASCADE"), nullable=False, index=True)
    engine_id = db.Column(db.Integer, nullable=False)
    observed_cycle = db.Column(db.Integer, nullable=False)
    model_name = db.Column(db.String(30), nullable=False)
    model_version = db.Column(db.String(20), nullable=False)
    predicted_rul = db.Column(db.Float, nullable=False)
    health_status = db.Column(db.String(10), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)

    user = db.relationship("User", back_populates="predictions")
    dataset = db.relationship("Dataset", back_populates="predictions")

    __table_args__ = (
        CheckConstraint("predicted_rul >= 0", name="ck_prediction_rul"),
        CheckConstraint("health_status in ('CRITICAL', 'WARNING', 'NORMAL')", name="ck_prediction_status"),
        CheckConstraint("model_name in ('random_forest', 'xgboost', 'cnn_lstm', 'gru')", name="ck_prediction_model"),
    )

    @property
    def model_label(self) -> str:
        return C.MODEL_NAMES.get(self.model_name, self.model_name)


class Settings(db.Model):
    __tablename__ = "settings"
    id = db.Column(db.Integer, primary_key=True)
    critical_threshold = db.Column(db.Float, nullable=False, default=C.CRITICAL_THRESHOLD)
    warning_threshold = db.Column(db.Float, nullable=False, default=C.WARNING_THRESHOLD)

    __table_args__ = (CheckConstraint("critical_threshold >= 0 AND critical_threshold < warning_threshold",
                                      name="ck_settings_thresholds"),)

    @classmethod
    def current(cls) -> "Settings":
        s = db.session.get(cls, 1)
        if s is None:
            s = cls(id=1, critical_threshold=C.CRITICAL_THRESHOLD, warning_threshold=C.WARNING_THRESHOLD)
            db.session.add(s)
            db.session.commit()
        return s
