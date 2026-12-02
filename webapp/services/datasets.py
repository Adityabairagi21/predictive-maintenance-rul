"""Secure CSV upload, storage and deletion."""
from __future__ import annotations

import io
import logging
import uuid
from pathlib import Path

import pandas as pd
from flask import current_app
from werkzeug.utils import secure_filename

from rul.data import DataValidationError
from webapp.extensions import db
from webapp.models import Dataset
from webapp.services import engine

log = logging.getLogger(__name__)
ALLOWED_EXTENSIONS = {".csv"}
MAX_ROWS = 200_000


class UploadError(ValueError):
    pass


def save_upload(file_storage, user) -> Dataset:
    """Validate an uploaded CSV with the Stage 1 rules, then store it under a random name."""
    if file_storage is None or not file_storage.filename:
        raise UploadError("Choose a CSV file to upload.")
    name = secure_filename(file_storage.filename) or "upload.csv"
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise UploadError("Only .csv files are accepted.")
    content = file_storage.read()
    if not content.strip():
        raise UploadError("The file is empty.")
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise UploadError(f"The file could not be read as CSV ({exc.__class__.__name__}).") from exc
    if len(frame) > MAX_ROWS:
        raise UploadError(f"Files are limited to {MAX_ROWS:,} rows.")
    try:
        clean = engine.predictor().prepare(frame)       # same validation + scaling as inference
    except DataValidationError as exc:
        raise UploadError(str(exc)) from exc

    stored = f"{uuid.uuid4().hex}.csv"
    path = Path(current_app.config["UPLOAD_FOLDER"]) / stored
    # Store the validated canonical columns only (labels or extra columns are not kept).
    from rul.data import validate_sensor_frame
    validate_sensor_frame(frame, engine.predictor().state.feature_names).to_csv(path, index=False)
    ds = Dataset(user_id=user.id, filename=name, stored_path=stored,
                 engine_count=int(clean.engine_id.nunique()), row_count=int(len(clean)))
    db.session.add(ds)
    db.session.commit()
    log.info("dataset %s uploaded by user %s: %s rows, %s engines", ds.id, user.id, ds.row_count, ds.engine_count)
    return ds


def delete_dataset(ds: Dataset) -> None:
    path = Path(current_app.config["UPLOAD_FOLDER"]) / ds.stored_path
    engine.forget_dataset(ds.id)
    db.session.delete(ds)
    db.session.commit()
    try:
        path.unlink(missing_ok=True)
    except OSError:
        log.warning("could not remove stored file %s", path)
