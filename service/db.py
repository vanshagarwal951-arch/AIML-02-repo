"""SQLite storage (stdlib sqlite3). Insert-only: no UPDATE/DELETE statements anywhere.

audit_log is additionally protected by triggers that abort any UPDATE or DELETE.
Review status is derived from the latest audit_log row; the poll cursor is an
insert-only table read with MAX(seq).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS studies (
    study_id      TEXT PRIMARY KEY,
    instance_id   TEXT NOT NULL,
    model_version TEXT NOT NULL,
    findings      TEXT NOT NULL,
    top_label     TEXT,
    top_score     REAL,
    heatmap_label TEXT,
    image_path    TEXT NOT NULL,
    heatmap_path  TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS poll_cursor (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    seq        INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    "user"        TEXT NOT NULL,
    action        TEXT NOT NULL CHECK (action IN ('approve', 'reject')),
    study_id      TEXT NOT NULL,
    model_version TEXT NOT NULL,
    timestamp     TEXT NOT NULL,
    comment       TEXT
);
CREATE INDEX IF NOT EXISTS ix_audit_study ON audit_log (study_id, id);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is insert-only');
END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is insert-only');
END;
"""

STATUS = {"approve": "approved", "reject": "rejected", None: "pending"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def session(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    with session(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------- poll cursor
def last_seq(db_path: Path) -> int:
    with session(db_path) as conn:
        row = conn.execute("SELECT MAX(seq) FROM poll_cursor").fetchone()
    return int(row[0] or 0)


def add_seq(db_path: Path, seq: int) -> None:
    with session(db_path) as conn:
        conn.execute("INSERT INTO poll_cursor (seq, created_at) VALUES (?, ?)", (int(seq), now()))


# ---------------------------------------------------------------- studies
def processed_ids(db_path: Path) -> set[str]:
    with session(db_path) as conn:
        return {r[0] for r in conn.execute("SELECT study_id FROM studies")}


def study_exists(db_path: Path, study_id: str) -> bool:
    with session(db_path) as conn:
        return conn.execute("SELECT 1 FROM studies WHERE study_id = ?", (study_id,)).fetchone() is not None


def insert_study(
    db_path: Path,
    study_id: str,
    instance_id: str,
    model_version: str,
    findings: list[dict],
    heatmap_label: str,
    image_path: str,
    heatmap_path: str,
) -> bool:
    """Returns False if the study was already stored (idempotent)."""
    top = findings[0] if findings else {"label": None, "score": None}
    with session(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO studies (study_id, instance_id, model_version, findings, top_label,"
            " top_score, heatmap_label, image_path, heatmap_path, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (study_id, instance_id, model_version, json.dumps(findings), top["label"], top["score"],
             heatmap_label, image_path, heatmap_path, now()),
        )
        return cur.rowcount == 1


_LAST_ACTION = (
    "(SELECT a.action FROM audit_log a WHERE a.study_id = s.study_id ORDER BY a.id DESC LIMIT 1)"
)


def list_studies(db_path: Path) -> list[dict]:
    with session(db_path) as conn:
        rows = conn.execute(
            f"SELECT s.study_id, s.top_label, s.top_score, s.model_version, s.created_at,"
            f" {_LAST_ACTION} AS last_action FROM studies s ORDER BY s.created_at DESC, s.study_id"
        ).fetchall()
    return [
        {
            "study_id": r["study_id"],
            "top_finding": r["top_label"],
            "top_score": r["top_score"],
            "model_version": r["model_version"],
            "created_at": r["created_at"],
            "status": STATUS[r["last_action"]],
        }
        for r in rows
    ]


def get_study(db_path: Path, study_id: str) -> dict | None:
    with session(db_path) as conn:
        r = conn.execute(
            f"SELECT s.*, {_LAST_ACTION} AS last_action FROM studies s WHERE s.study_id = ?", (study_id,)
        ).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["findings"] = json.loads(d["findings"])
    d["status"] = STATUS[d.pop("last_action")]
    return d


# ---------------------------------------------------------------- audit log (insert-only)
def insert_audit(db_path: Path, user: str, action: str, study_id: str, model_version: str,
                 comment: str | None) -> dict:
    ts = now()
    with session(db_path) as conn:
        cur = conn.execute(
            'INSERT INTO audit_log ("user", action, study_id, model_version, timestamp, comment)'
            " VALUES (?, ?, ?, ?, ?, ?)",
            (user, action, study_id, model_version, ts, comment),
        )
        entry_id = cur.lastrowid
    return {"id": entry_id, "user": user, "action": action, "study_id": study_id,
            "model_version": model_version, "timestamp": ts, "comment": comment}


def audit_history(db_path: Path, study_id: str) -> list[dict]:
    with session(db_path) as conn:
        rows = conn.execute(
            'SELECT id, "user", action, study_id, model_version, timestamp, comment'
            " FROM audit_log WHERE study_id = ? ORDER BY id",
            (study_id,),
        ).fetchall()
    return [dict(r) for r in rows]
