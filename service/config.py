"""Settings from environment variables (secrets never hard-coded)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else REPO_ROOT / p


def parse_users(raw: str) -> dict[str, str]:
    """'user1:pass1,user2:pass2' -> {user: password}."""
    users = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        name, pw = item.split(":", 1)
        if name.strip() and pw:
            users[name.strip()] = pw
    return users


@dataclass(frozen=True)
class Settings:
    orthanc_url: str = "http://localhost:8042"
    orthanc_user: str = ""
    orthanc_password: str = ""
    secret_key: str = ""
    demo_users: dict[str, str] = field(default_factory=dict)
    cors_origins: tuple[str, ...] = ("http://localhost:5173",)
    poll_interval: float = 5.0
    db_path: Path = REPO_ROOT / "results" / "db" / "app.db"
    results_dir: Path = REPO_ROOT / "results"
    token_ttl: int = 8 * 3600
    poller_enabled: bool = True
    top_k: int = 3

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        origins = tuple(o.strip() for o in env("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip())
        return cls(
            orthanc_url=env("ORTHANC_URL", "http://localhost:8042").rstrip("/"),
            orthanc_user=env("ORTHANC_USER", ""),
            orthanc_password=env("ORTHANC_PASSWORD", ""),
            secret_key=env("SECRET_KEY", ""),
            demo_users=parse_users(env("DEMO_USERS", "")),
            cors_origins=origins,
            poll_interval=float(env("POLL_INTERVAL_SECONDS", "5")),
            db_path=_path(env("DB_PATH", "results/db/app.db")),
            results_dir=_path(env("RESULTS_DIR", "results")),
            token_ttl=int(env("TOKEN_TTL_SECONDS", str(8 * 3600))),
            poller_enabled=env("POLLER_ENABLED", "true").lower() in ("1", "true", "yes"),
            top_k=int(env("TOP_K", "3")),
        )
