"""FastAPI app. EDUCATION ONLY - NOT FOR CLINICAL USE.

Run: uvicorn service.api:app --env-file .env --port 8000
Auth: POST /api/login -> bearer token. The /image and /heatmap endpoints also
accept ?token=<token> because a plain <img> tag cannot send headers.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import auth, db
from .config import Settings
from .model import MODEL_VERSION
from .poller import OrthancClient, Poller

NOTICE = "EDUCATION ONLY - NOT FOR CLINICAL USE"
log = logging.getLogger("service.api")
bearer = HTTPBearer(auto_error=False)


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class ReviewIn(BaseModel):
    comment: str | None = Field(default=None, max_length=2000)


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _user_from(token: str | None, settings: Settings) -> str:
    user = auth.verify_token(token or "", settings.secret_key)
    if user is None or user not in settings.demo_users:
        raise HTTPException(401, "Invalid or missing token", headers={"WWW-Authenticate": "Bearer"})
    return user


def current_user(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    return _user_from(creds.credentials if creds else None, _settings(request))


def current_user_or_query(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    token: str | None = Query(default=None, description="Bearer token for <img> tags"),
) -> str:
    return _user_from(creds.credentials if creds else token, _settings(request))


def _study_or_404(settings: Settings, study_id: str) -> dict:
    study = db.get_study(settings.db_path, study_id)
    if study is None:
        raise HTTPException(404, "Study not found")
    return study


def create_app(settings: Settings | None = None, orthanc_client=None) -> FastAPI:
    settings = settings or Settings.from_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        s: Settings = app.state.settings
        if not s.secret_key or not s.demo_users:
            raise RuntimeError("SECRET_KEY and DEMO_USERS must be set")
        db.init_db(s.db_path)
        poller = None
        if s.poller_enabled:
            client = orthanc_client or OrthancClient(s.orthanc_url, s.orthanc_user, s.orthanc_password)
            poller = Poller(s, client)
            poller.start()
        yield
        if poller:
            poller.stop()

    app = FastAPI(title="Chest X-ray AI Review (education only)", description=NOTICE, lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model_version": MODEL_VERSION, "notice": NOTICE}

    @app.post("/api/login")
    def login(body: LoginIn, request: Request):
        s = _settings(request)
        if not auth.check_credentials(s.demo_users, body.username, body.password):
            raise HTTPException(401, "Invalid credentials")
        token, exp = auth.issue_token(body.username, s.secret_key, s.token_ttl)
        log.info("login ok")
        return {"access_token": token, "token_type": "bearer", "expires_at": exp, "username": body.username}

    @app.get("/api/studies")
    def list_studies(request: Request, user: str = Depends(current_user)):
        return {"notice": NOTICE, "studies": db.list_studies(_settings(request).db_path)}

    @app.get("/api/studies/{study_id}")
    def get_study(study_id: str, request: Request, user: str = Depends(current_user)):
        s = _settings(request)
        st = _study_or_404(s, study_id)
        return {
            "notice": NOTICE,
            "study_id": st["study_id"],
            "model_version": st["model_version"],
            "findings": st["findings"],
            "heatmap_label": st["heatmap_label"],
            "created_at": st["created_at"],
            "status": st["status"],
            "image_url": f"/api/studies/{study_id}/image",
            "heatmap_url": f"/api/studies/{study_id}/heatmap",
            "reviews": db.audit_history(s.db_path, study_id),
        }

    def _png(study_id: str, request: Request, key: str) -> FileResponse:
        s = _settings(request)
        path = s.results_dir / _study_or_404(s, study_id)[key]
        if not path.is_file():
            raise HTTPException(404, "Image not found")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/studies/{study_id}/image")
    def study_image(study_id: str, request: Request, user: str = Depends(current_user_or_query)):
        return _png(study_id, request, "image_path")

    @app.get("/api/studies/{study_id}/heatmap")
    def study_heatmap(study_id: str, request: Request, user: str = Depends(current_user_or_query)):
        return _png(study_id, request, "heatmap_path")

    def _review(study_id: str, action: Literal["approve", "reject"], body: ReviewIn | None,
                request: Request, user: str) -> dict:
        s = _settings(request)
        st = _study_or_404(s, study_id)
        entry = db.insert_audit(s.db_path, user, action, study_id, st["model_version"],
                                body.comment if body else None)
        log.info("review %s on study %s", action, study_id)
        return entry

    @app.post("/api/studies/{study_id}/approve")
    def approve(study_id: str, request: Request, body: ReviewIn | None = None,
                user: str = Depends(current_user)):
        return _review(study_id, "approve", body, request, user)

    @app.post("/api/studies/{study_id}/reject")
    def reject(study_id: str, request: Request, body: ReviewIn | None = None,
               user: str = Depends(current_user)):
        return _review(study_id, "reject", body, request, user)

    return app


app = create_app()
