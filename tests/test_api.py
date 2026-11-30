import re
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from service import db, poller
from service.config import Settings, parse_users
from service.model import MODEL_VERSION

REPO = Path(__file__).resolve().parent.parent
DICOMS = sorted((REPO / "data" / "dicom").glob("*.dcm"))
USERS = {"radiologist1": "pw-one", "radiologist2": "pw-two"}


@pytest.fixture
def settings(tmp_path):
    return Settings(
        secret_key="test-secret",
        demo_users=dict(USERS),
        db_path=tmp_path / "db" / "app.db",
        results_dir=tmp_path / "results",
        poller_enabled=False,
    )


@pytest.fixture
def client(settings):
    from service.api import create_app

    with TestClient(create_app(settings)) as c:
        yield c


def _token(client, user="radiologist1"):
    r = client.post("/api/login", json={"username": user, "password": USERS[user]})
    assert r.status_code == 200
    return r.json()["access_token"]


def _hdr(token):
    return {"Authorization": f"Bearer {token}"}


def _fake_study(settings, study_id="study-1"):
    for sub in ("images", "heatmaps"):
        p = settings.results_dir / sub / f"{study_id}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(p)
    db.insert_study(settings.db_path, study_id, "inst-1", MODEL_VERSION,
                    [{"label": "Effusion", "score": 0.7}, {"label": "Mass", "score": 0.4}],
                    "Effusion", f"images/{study_id}.png", f"heatmaps/{study_id}.png")
    return study_id


def test_parse_users():
    assert parse_users("a:1, b:x:y,bad,:z") == {"a": "1", "b": "x:y"}


def test_health_and_startup(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["model_version"] == MODEL_VERSION


def test_module_level_app_imports():
    from service.api import app

    assert any(getattr(r, "path", "") == "/api/health" for r in app.routes)


def test_login(client):
    assert client.post("/api/login", json={"username": "radiologist1", "password": "nope"}).status_code == 401
    assert client.post("/api/login", json={"username": "ghost", "password": "pw-one"}).status_code == 401
    r = client.post("/api/login", json={"username": "radiologist1", "password": "pw-one"})
    assert r.status_code == 200 and r.json()["token_type"] == "bearer"


def test_protected_requires_token(client, settings):
    sid = _fake_study(settings)
    assert client.get("/api/studies").status_code == 401
    assert client.get("/api/studies", headers=_hdr("garbage.token")).status_code == 401
    assert client.get(f"/api/studies/{sid}/image").status_code == 401
    assert client.post(f"/api/studies/{sid}/approve").status_code == 401
    assert client.get("/api/studies", headers=_hdr(_token(client))).status_code == 200


def test_token_query_param_only_on_images(client, settings):
    sid = _fake_study(settings)
    tok = _token(client)
    r = client.get(f"/api/studies/{sid}/heatmap", params={"token": tok})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get("/api/studies", params={"token": tok}).status_code == 401


def test_approve_reject_write_audit(client, settings):
    sid = _fake_study(settings)
    h = _hdr(_token(client))
    assert client.get("/api/studies", headers=h).json()["studies"][0]["status"] == "pending"

    r = client.post(f"/api/studies/{sid}/approve", headers=h, json={"comment": "agree"})
    assert r.status_code == 200 and r.json()["action"] == "approve"
    assert client.post(f"/api/studies/{sid}/reject", headers=_hdr(_token(client, "radiologist2"))).status_code == 200
    assert client.post("/api/studies/missing/approve", headers=h).status_code == 404

    rows = db.audit_history(settings.db_path, sid)
    assert [(r["user"], r["action"], r["comment"]) for r in rows] == [
        ("radiologist1", "approve", "agree"), ("radiologist2", "reject", None)]
    assert all(r["model_version"] == MODEL_VERSION for r in rows)
    detail = client.get(f"/api/studies/{sid}", headers=h).json()
    assert detail["status"] == "rejected" and len(detail["reviews"]) == 2


def test_audit_log_triggers_block_update_delete(settings):
    db.init_db(settings.db_path)
    db.insert_audit(settings.db_path, "radiologist1", "approve", "s", MODEL_VERSION, None)
    conn = sqlite3.connect(str(settings.db_path))
    try:
        with pytest.raises(sqlite3.IntegrityError, match="insert-only"):
            conn.execute("UPDATE audit_log SET comment = 'x'")
        with pytest.raises(sqlite3.IntegrityError, match="insert-only"):
            conn.execute("DELETE FROM audit_log")
    finally:
        conn.close()
    assert len(db.audit_history(settings.db_path, "s")) == 1


def test_no_put_patch_delete_routes(client, settings):
    mutating = [(r.path, m) for r in client.app.routes for m in getattr(r, "methods", set())
                if m in {"PUT", "PATCH", "DELETE"}]
    assert mutating == []
    sid = _fake_study(settings)
    h = _hdr(_token(client))
    assert client.post(f"/api/studies/{sid}/approve", headers=h).status_code == 200
    for path in (f"/api/studies/{sid}", f"/api/studies/{sid}/approve", f"/api/studies/{sid}/reject"):
        for method in ("PUT", "PATCH", "DELETE"):
            assert client.request(method, path, headers=h).status_code == 405, (method, path)
    assert len(db.audit_history(settings.db_path, sid)) == 1


def test_no_update_or_delete_in_service():
    bad = re.compile(r"\bUPDATE\s+\"?\w+\"?\s+SET\b|\bDELETE\s+FROM\b|\bINSERT\s+OR\s+REPLACE\b|\bREPLACE\s+INTO\b",
                     re.IGNORECASE)
    hits = [p.name for p in (REPO / "service").rglob("*.py") if bad.search(p.read_text(encoding="utf-8"))]
    assert hits == []


class FakeOrthanc:
    def __init__(self, dicom_bytes):
        self.dicom_bytes = dicom_bytes
        self.calls = 0

    def changes(self, since, limit=100):
        if since >= 2:
            return {"Changes": [], "Done": True, "Last": since}
        return {"Changes": [
            {"ChangeType": "NewStudy", "ID": "orthanc-study-1", "ResourceType": "Study", "Seq": 1},
            {"ChangeType": "StableStudy", "ID": "orthanc-study-1", "ResourceType": "Study", "Seq": 2},
        ], "Done": True, "Last": 2}

    def studies(self):
        return ["orthanc-study-1"]

    def study_instances(self, study_id):
        return [{"ID": "orthanc-inst-1"}]

    def instance_file(self, instance_id):
        self.calls += 1
        return self.dicom_bytes


@pytest.mark.skipif(not DICOMS, reason="no data/dicom/*.dcm (run scripts/dicom_convert.py)")
def test_poller_end_to_end_real_model(client, settings):
    fake = FakeOrthanc(DICOMS[0].read_bytes())
    assert poller.run_once(settings, fake) == 1
    assert db.last_seq(settings.db_path) == 2
    assert poller.run_once(settings, fake) == 0
    assert poller.reconcile(settings, fake) == 0
    assert fake.calls == 1

    h = _hdr(_token(client))
    studies = client.get("/api/studies", headers=h).json()["studies"]
    assert [s["study_id"] for s in studies] == ["orthanc-study-1"]
    detail = client.get("/api/studies/orthanc-study-1", headers=h).json()
    assert detail["model_version"] == MODEL_VERSION and len(detail["findings"]) == settings.top_k
    assert all(0.0 <= f["score"] <= 1.0 for f in detail["findings"])
    for url in (detail["image_url"], detail["heatmap_url"]):
        r = client.get(url, headers=h)
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        assert r.content[:8] == b"\x89PNG\r\n\x1a\n"
