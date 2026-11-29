"""Orthanc REST poller: new stable studies -> DenseNet121 + Grad-CAM -> SQLite.

Uses GET /changes?since=<seq>&limit=<n> (ChangeType "StableStudy"); the last seen
seq is stored insert-only in poll_cursor. On startup it also diffs GET /studies
against processed studies. Logs contain Orthanc IDs and counts only (no PHI).
"""
from __future__ import annotations

import io
import logging
import threading
from pathlib import Path

import numpy as np
import pydicom
import requests
from PIL import Image

from . import db
from . import model as M
from .config import Settings

log = logging.getLogger("service.poller")

DISPLAY_MAX = 512


class OrthancClient:
    def __init__(self, url: str, user: str = "", password: str = "", timeout: float = 30.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        if user:
            self.session.auth = (user, password)

    def _get(self, path: str, **params):
        r = self.session.get(f"{self.url}{path}", params=params or None, timeout=self.timeout)
        r.raise_for_status()
        return r

    def changes(self, since: int, limit: int = 100) -> dict:
        return self._get("/changes", since=since, limit=limit).json()

    def studies(self) -> list[str]:
        return self._get("/studies").json()

    def study_instances(self, study_id: str) -> list[dict]:
        return self._get(f"/studies/{study_id}/instances").json()

    def instance_file(self, instance_id: str) -> bytes:
        return self._get(f"/instances/{instance_id}/file").content


def _save_display_png(ds: pydicom.Dataset, out_path: Path) -> None:
    """Same centered square crop as model.preprocess, so the heatmap overlay aligns."""
    arr = M.load_image(ds)
    h, w = arr.shape
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    im = Image.fromarray(arr[top:top + side, left:left + side].astype(np.uint8))
    if side > DISPLAY_MAX:
        im = im.resize((DISPLAY_MAX, DISPLAY_MAX), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def process_study(settings: Settings, client, study_id: str) -> bool:
    """Run inference for one Orthanc study. Returns True if newly inserted."""
    if db.study_exists(settings.db_path, study_id):
        return False
    instances = client.study_instances(study_id)
    if not instances:
        log.warning("study %s has no instances; skipped", study_id)
        return False
    instance_id = instances[0]["ID"]
    ds = pydicom.dcmread(io.BytesIO(client.instance_file(instance_id)))

    image_rel = f"images/{study_id}.png"
    heatmap_rel = f"heatmaps/{study_id}.png"
    _save_display_png(ds, settings.results_dir / image_rel)
    pred = M.predict(ds, k=settings.top_k)
    cam = M.gradcam_overlay(ds, out_path=settings.results_dir / heatmap_rel)

    inserted = db.insert_study(
        settings.db_path, study_id, instance_id, pred["model_version"], pred["findings"],
        cam["label"], image_rel, heatmap_rel,
    )
    if inserted:
        log.info("processed study %s (instances=%d)", study_id, len(instances))
    return inserted


def _safe_process(settings: Settings, client, study_id: str) -> int:
    try:
        return int(process_study(settings, client, study_id))
    except Exception as e:  # keep polling; never log exception text (could echo DICOM content)
        log.error("study %s failed: %s", study_id, type(e).__name__)
        return 0


def run_once(settings: Settings, client, limit: int = 100) -> int:
    """Consume Orthanc's change log from the stored cursor. Returns studies processed."""
    since = db.last_seq(settings.db_path)
    processed = 0
    while True:
        resp = client.changes(since, limit)
        for ch in resp.get("Changes", []):
            if ch.get("ChangeType") == "StableStudy" and ch.get("ID"):
                processed += _safe_process(settings, client, ch["ID"])
        last = int(resp.get("Last", since))
        if last <= since:
            break
        db.add_seq(settings.db_path, last)
        since = last
        if resp.get("Done", True):
            break
    return processed


def reconcile(settings: Settings, client) -> int:
    """Process any Orthanc study not yet in the DB (e.g. uploaded before the API started)."""
    done = db.processed_ids(settings.db_path)
    return sum(_safe_process(settings, client, sid) for sid in client.studies() if sid not in done)


class Poller:
    def __init__(self, settings: Settings, client):
        self.settings = settings
        self.client = client
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="orthanc-poller", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        reconciled = False
        log.info("poller started (interval=%ss)", self.settings.poll_interval)
        while not self._stop.is_set():
            try:
                if not reconciled:
                    n = reconcile(self.settings, self.client)
                    reconciled = True
                    log.info("startup reconcile: %d new studies", n)
                n = run_once(self.settings, self.client)
                if n:
                    log.info("poll cycle: %d new studies", n)
            except Exception as e:
                log.warning("poll failed: %s", type(e).__name__)
            self._stop.wait(self.settings.poll_interval)
