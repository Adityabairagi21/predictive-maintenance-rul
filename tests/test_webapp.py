"""Flask application tests: authentication, roles, uploads, predictions, thresholds, downloads,
database operations and app-vs-notebook prediction consistency."""
import io
import re

import numpy as np
import pandas as pd
import pytest

import config as C

pytestmark = pytest.mark.skipif(not (C.ARTIFACTS / "model_metadata.json").exists(),
                                reason="run the notebook first to export artifacts")

SAMPLE = C.ARTIFACTS / "sample" / "sample_input.csv"


@pytest.fixture()
def app(tmp_path):
    from webapp import create_app
    from webapp.extensions import db
    from webapp.models import User
    app = create_app({"TESTING": True, "WTF_CSRF_ENABLED": False,
                      "SQLALCHEMY_DATABASE_URI": f"sqlite:///{(tmp_path / 't.db').as_posix()}",
                      "UPLOAD_FOLDER": str(tmp_path / "uploads")})
    (tmp_path / "uploads").mkdir(exist_ok=True)
    with app.app_context():
        db.create_all()
        admin = User(name="Ada Admin", email="admin@example.com", role="admin"); admin.set_password("adminpass1")
        user = User(name="Uma User", email="user@example.com", role="user"); user.set_password("userpass12")
        db.session.add_all([admin, user]); db.session.commit()
    yield app
    from webapp.services import engine
    engine._cache.clear()


@pytest.fixture()
def client(app):
    return app.test_client()


def login(client, email="user@example.com", password="userpass12"):
    return client.post("/login", data={"email": email, "password": password}, follow_redirects=True)


def upload(client, path=SAMPLE, name="sample.csv"):
    return client.post("/datasets", data={"file": (open(path, "rb"), name)}, content_type="multipart/form-data",
                       follow_redirects=True)


# ---------------------------------------------------------------- authentication
def test_passwords_are_hashed(app):
    from webapp.models import User
    with app.app_context():
        u = User.query.filter_by(email="user@example.com").one()
        assert u.password_hash != "userpass12" and u.check_password("userpass12") and not u.check_password("nope")


def test_login_logout_and_bad_password(client):
    assert b"incorrect" in login(client, password="wrong").data
    r = login(client)
    assert r.status_code == 200 and b"Fleet dashboard" in r.data
    r = client.post("/logout", follow_redirects=True)
    assert b"Sign in" in r.data
    assert client.get("/").status_code == 302


def test_register_creates_user_role_only(client, app):
    r = client.post("/register", data={"name": "New Person", "email": "new@example.com", "password": "longpass1",
                                       "confirm": "longpass1", "role": "admin"}, follow_redirects=True)
    assert r.status_code == 200
    from webapp.models import User
    with app.app_context():
        assert User.query.filter_by(email="new@example.com").one().role == "user"


def test_register_validation(client):
    r = client.post("/register", data={"name": "X", "email": "bad", "password": "short", "confirm": "other"}, follow_redirects=True)
    assert b"valid email" in r.data and b"at least 8" in r.data and b"do not match" in r.data
    r = client.post("/register", data={"name": "Dup", "email": "user@example.com", "password": "longpass1", "confirm": "longpass1"})
    assert b"already exists" in r.data


def test_open_redirect_blocked(client):
    r = client.post("/login?next=https://evil.example.com", data={"email": "user@example.com", "password": "userpass12"})
    assert r.status_code == 302 and "evil" not in r.headers["Location"]


def test_create_admin_command(app):
    runner = app.test_cli_runner()
    res = runner.invoke(args=["create-admin", "--name", "Root", "--email", "root@example.com", "--password", "rootpass99"])
    assert "created" in res.output
    from webapp.models import User
    with app.app_context():
        assert User.query.filter_by(email="root@example.com").one().role == "admin"


# ---------------------------------------------------------------- role protection
@pytest.mark.parametrize("url", ["/admin/", "/admin/users", "/admin/predictions"])
def test_user_cannot_open_admin_pages(client, url):
    login(client)
    assert client.get(url).status_code == 403


def test_user_cannot_post_admin_actions(client):
    login(client)
    assert client.post("/admin/thresholds", data={"critical_threshold": 50, "warning_threshold": 60}).status_code == 403
    assert client.post("/admin/users/1/role", data={"role": "user"}).status_code == 403


@pytest.mark.parametrize("url", ["/", "/datasets", "/predict", "/history", "/insights", "/admin/"])
def test_anonymous_redirected_to_login(client, url):
    r = client.get(url)
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_admin_pages_render(client):
    login(client, "admin@example.com", "adminpass1")
    for url in ["/admin/", "/admin/users", "/admin/predictions", "/insights"]:
        r = client.get(url)
        assert r.status_code == 200, url
    assert b"SHAP" in client.get("/admin/").data


# ---------------------------------------------------------------- uploads
def test_upload_valid_sample(client, app):
    login(client)
    r = upload(client)
    assert r.status_code == 200 and b"uploaded" in r.data
    from webapp.models import Dataset
    with app.app_context():
        ds = Dataset.query.one()
        sample = pd.read_csv(SAMPLE)
        assert ds.row_count == len(sample) and ds.engine_count == sample.engine_id.nunique()
        assert ds.stored_path.endswith(".csv") and ds.stored_path != "sample.csv"


@pytest.mark.parametrize("content,name,message", [
    (b"", "empty.csv", b"empty"),
    (b"a,b\n1,2\n", "bad.csv", b"Missing required columns"),
    (b"engine_id,cycle\n1,1\n", "notes.txt", b"Only .csv"),
])
def test_upload_rejects_bad_files(client, tmp_path, content, name, message):
    login(client)
    p = tmp_path / name; p.write_bytes(content)
    r = upload(client, p, name)
    assert message in r.data


def test_upload_rejects_non_numeric_and_duplicates(client, tmp_path):
    login(client)
    df = pd.read_csv(SAMPLE).head(40)
    bad = df.copy().astype({"sensor2": object}); bad.loc[3, "sensor2"] = "n/a"
    p = tmp_path / "bad.csv"; bad.to_csv(p, index=False)
    assert b"non-numeric" in upload(client, p, "bad.csv").data
    dup = pd.concat([df, df.head(1)]); dup.to_csv(p, index=False)
    assert b"duplicate" in upload(client, p, "bad.csv").data


def test_other_users_dataset_is_hidden(client, app):
    login(client, "admin@example.com", "adminpass1")
    upload(client)
    client.post("/logout")
    login(client)
    assert client.get("/datasets/1").status_code == 404


def test_sample_csv_download(client):
    login(client)
    r = client.get("/datasets/sample.csv")
    assert r.status_code == 200 and r.data.startswith(b"engine_id,cycle,setting1")


# ---------------------------------------------------------------- predictions
def test_dataset_page_lists_engines_lowest_rul_first(client):
    login(client); upload(client)
    for m in C.MODEL_NAMES:
        r = client.get(f"/datasets/1?model={m}")
        assert r.status_code == 200
    csv = pd.read_csv(io.BytesIO(client.get("/datasets/1/fleet.csv?model=xgboost").data))
    assert csv.predicted_rul.is_monotonic_increasing and len(csv) == pd.read_csv(SAMPLE).engine_id.nunique()


def test_app_predictions_match_notebook(client):
    """Uploaded real test engines must reproduce the notebook's last-cycle test predictions."""
    login(client); upload(client)
    saved = pd.read_csv(C.ARTIFACTS / "metrics" / "test_predictions.csv").set_index("engine_id")
    for m in C.MODEL_NAMES:
        csv = pd.read_csv(io.BytesIO(client.get(f"/datasets/1/fleet.csv?model={m}").data)).set_index("engine_id")
        nb = saved.loc[csv.index, f"pred_{m}"]
        assert np.abs(csv.predicted_rul - nb.round(2)).max() <= 0.011, m


def test_single_prediction_is_saved(client, app):
    login(client); upload(client)
    r = client.post("/predict", data={"dataset_id": 1, "engine_id": 4, "cycle": 20, "model": "gru"})
    assert r.status_code == 200 and b"Predicted remaining useful life" in r.data and b"padded" in r.data
    from webapp.models import Prediction
    with app.app_context():
        p = Prediction.query.one()
        assert (p.engine_id, p.observed_cycle, p.model_name) == (4, 20, "gru")
        assert p.predicted_rul >= 0 and p.health_status in C.HEALTH_LABELS and p.model_version == "1.0.0"


def test_default_model_is_cnn_lstm(client):
    login(client); upload(client)
    html = client.get("/predict").data.decode()
    assert re.search(r'value="cnn_lstm"\s+checked', html)


def test_invalid_cycle_shows_error(client):
    login(client); upload(client)
    r = client.post("/predict", data={"dataset_id": 1, "engine_id": 4, "cycle": 99999, "model": "xgboost"})
    assert b"not recorded" in r.data


def test_cycles_api(client):
    login(client); upload(client)
    d = client.get("/api/datasets/1/engines/4/cycles").get_json()
    assert d["cycles"][0] == 1 and d["cycles"] == sorted(d["cycles"])


def test_fleet_save_and_history_csv(client):
    login(client); upload(client)
    client.post("/datasets/1/fleet/save", data={"model": "random_forest"})
    r = client.get("/history.csv")
    hist = pd.read_csv(io.BytesIO(r.data))
    assert len(hist) == pd.read_csv(SAMPLE).engine_id.nunique() and set(hist.model) == {"Random Forest"}
    assert client.get("/history?status=CRITICAL").status_code == 200


# ---------------------------------------------------------------- thresholds + database
def test_thresholds_change_status(client, app):
    login(client, "admin@example.com", "adminpass1"); upload(client)
    before = pd.read_csv(io.BytesIO(client.get("/datasets/1/fleet.csv?model=xgboost").data))
    r = client.post("/admin/thresholds", data={"critical_threshold": 400, "warning_threshold": 450}, follow_redirects=True)
    assert b"Thresholds updated" in r.data
    after = pd.read_csv(io.BytesIO(client.get("/datasets/1/fleet.csv?model=xgboost").data))
    assert (after.health_status == "CRITICAL").all() and not (before.health_status == "CRITICAL").all()


def test_invalid_thresholds_rejected(client, app):
    login(client, "admin@example.com", "adminpass1")
    r = client.post("/admin/thresholds", data={"critical_threshold": 40, "warning_threshold": 30}, follow_redirects=True)
    assert b"not saved" in r.data
    from webapp.models import Settings
    with app.app_context():
        s = Settings.current()
        assert (s.critical_threshold, s.warning_threshold) == (15, 30)


def test_delete_dataset_cascades(client, app, tmp_path):
    login(client); upload(client)
    client.post("/predict", data={"dataset_id": 1, "engine_id": 4, "cycle": 30, "model": "xgboost"})
    client.post("/datasets/1/delete")
    from webapp.models import Dataset, Prediction
    with app.app_context():
        assert Dataset.query.count() == 0 and Prediction.query.count() == 0
    assert not list((tmp_path / "uploads").glob("*.csv"))


def test_admin_role_change_and_delete_user(client, app):
    login(client, "admin@example.com", "adminpass1")
    from webapp.models import User
    with app.app_context():
        uid = User.query.filter_by(email="user@example.com").one().id
    client.post(f"/admin/users/{uid}/role", data={"role": "admin"})
    with app.app_context():
        assert db_get(User, uid).role == "admin"
    assert b"cannot change your own role" in client.post("/admin/users/1/role", data={"role": "user"}, follow_redirects=True).data
    client.post(f"/admin/users/{uid}/delete")
    with app.app_context():
        assert db_get(User, uid) is None


def db_get(model, pk):
    from webapp.extensions import db
    return db.session.get(model, pk)


def test_database_constraints(app):
    from sqlalchemy.exc import IntegrityError
    from webapp.extensions import db
    from webapp.models import Prediction
    with app.app_context():
        db.session.add(Prediction(user_id=1, dataset_id=999, engine_id=1, observed_cycle=1, model_name="gru",
                                  model_version="1", predicted_rul=-1, health_status="NORMAL"))
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_all_user_pages_render(client):
    login(client); upload(client)
    for url in ["/", "/datasets", "/datasets/1", "/predict", "/predict?dataset_id=1&engine_id=4&cycle=10&model=gru",
                "/history", "/insights"]:
        assert client.get(url).status_code == 200, url
    assert client.get("/no-such-page").status_code == 404
