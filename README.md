# Chest X-ray AI Review Platform

> **⚠️ EDUCATION ONLY, NOT CLINICAL USE.** This project is a learning demo. It must not be used for diagnosis, treatment, or any clinical decision.

PNG → DICOM → Orthanc → DenseNet121 + Grad-CAM → FastAPI → React viewer → radiologist Approve/Reject → append-only audit log.

```mermaid
flowchart LR
    A[NIH PNG sample] -->|scripts/dicom_convert.py| B[DICOM]
    B -->|scripts/upload_to_orthanc.py| C[(Orthanc :8042)]
    C -->|REST /changes poll| D[Poller + inference<br/>DenseNet121 + Grad-CAM]
    D --> E[(SQLite + PNGs<br/>results/)]
    E --> F[FastAPI :8000]
    F --> G[React viewer :8080]
    G -->|Approve / Reject| F
    F -->|INSERT only| H[(audit_log)]
```

See [MODEL_CARD.md](MODEL_CARD.md) for model details, evaluation numbers, and limitations.

## Run the full demo (Docker)

Requires Docker Desktop (Compose v2), ~10 GB free on the drive that holds Docker's disk image (CPU torch image is large), and the Phase 1 DICOMs in `data/dicom/`.

```powershell
Copy-Item .env.example .env        # set ORTHANC_PASSWORD, SECRET_KEY, DEMO_USERS
docker compose up -d --build       # orthanc :8042, api :8000, frontend :8080
.\.venv\Scripts\python.exe scripts/upload_to_orthanc.py   # uploads data/dicom/*.dcm
docker compose logs -f api         # wait for "processed study ..." lines (weights download on first start)
```

| URL | What |
|---|---|
| http://localhost:8080 | React viewer (log in with a `DEMO_USERS` entry) |
| http://localhost:8000/docs | FastAPI docs |
| http://localhost:8042 | Orthanc UI (`ORTHANC_USER` / `ORTHANC_PASSWORD`) |

The frontend image bakes in `VITE_API_URL=http://localhost:8000` at build time; `CORS_ORIGINS` in `.env` must include the viewer origin (`http://localhost:8080` for Docker, `http://localhost:5173` for `npm run dev`). Stop with `docker compose down` (add `-v` to also wipe Orthanc's volume; the SQLite DB and PNGs live in `./results`).

### Frontend dev server (optional)

```powershell
cd frontend
npm install
npm run dev        # http://localhost:5173 ; set VITE_API_URL if the API is not on localhost:8000
```

Viewer: study list with top finding and review status; image with a Grad-CAM overlay toggle and opacity slider (plain `<img>` stacking); top-3 scores; Approve/Reject with optional comment; per-study audit history. The EDUCATION ONLY banner is always shown.

## Test results

`.\.venv\Scripts\python.exe -m pytest tests -q` (run 2026-11-30, Windows, CPU): **14 passed, 9 warnings in 19.54 s**. The warnings are torch `SourceChangeWarning`s from loading the pretrained weights.

| Area | Tests |
|---|---|
| Model (`tests/test_model.py`) | `test_preprocess_shape`, `test_predict`, `test_gradcam` |
| Login and auth | `test_parse_users`, `test_login`, `test_protected_requires_token`, `test_token_query_param_only_on_images` |
| API and startup | `test_health_and_startup`, `test_module_level_app_imports` |
| Review workflow | `test_approve_reject_write_audit` |
| Insert-only audit log | `test_audit_log_triggers_block_update_delete`, `test_no_put_patch_delete_routes`, `test_no_update_or_delete_in_service` |
| Upload -> inference -> result | `test_poller_end_to_end_real_model` (fake Orthanc, real DICOM, real CPU inference and Grad-CAM) |

Model accuracy numbers (macro ROC AUC 0.766 on n = 100 images, with caveats) are in [MODEL_CARD.md](MODEL_CARD.md).

## Phase 1 quickstart (Windows PowerShell)

No login or credentials needed for the default data source (`--source hf`). Alternates: `--source kaggle` (needs `pip install kaggle` + `KAGGLE_USERNAME`/`KAGGLE_KEY`) or `--source local`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_sample.py --n 100
.\.venv\Scripts\python.exe scripts/dicom_convert.py --n 20
git init
dvc init
dvc add data
git add .
git commit -m "Phase 1: sample data (DVC) + DICOM conversion"
```

Data: public, de-identified NIH ChestX-ray14, via the Hugging Face mirror [`alkzar90/NIH-Chest-X-ray-dataset`](https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset): labels from `data/Data_Entry_2017_v2020.csv`; 100 PNGs (seed 42) pulled from `data/images/images_001.zip` with HTTP Range requests (the ~2 GB archive is not fully downloaded). DICOM tags are synthetic (`ANON^<n>`); the NIH filename is stored in `ImageComments`.

## Phase 2: inference, Grad-CAM, evaluation (CPU)

`service/model.py`: pretrained torchxrayvision DenseNet121 (`densenet121-res224-all`, no training), MONAI crop/resize, `predict()` (top-k findings + `MODEL_VERSION`), `gradcam_overlay()` (pytorch-grad-cam). Weights download on first use to `models/xrv/` (override with `XRV_WEIGHTS_DIR`).

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/eval.py          # --sanity-n 16 --seed 0 --n-overlays 5
```

Outputs: `results/metrics.json` (per-class ROC AUC with pos/neg counts, macro AUC, skipped classes, Grad-CAM model-randomization sanity check per Adebayo et al. 2018) and example overlays in `results/heatmaps/` (gitignored). With ~100 images the AUCs are very noisy and are **not** a clinical performance estimate; the pretrained weights were trained on data that includes NIH ChestX-ray14, so the sample may overlap the training set.

## Phase 3: Orthanc + poller + FastAPI/SQLite + insert-only audit log

`docker-compose.yml` runs `orthanc` (`orthancteam/orthanc`, REST/UI :8042, DICOM :4242, basic auth from `.env`, `StableAge` 5 s) and `api` (`service/Dockerfile`, CPU torch, :8000). The API's background poller reads Orthanc `GET /changes` for `StableStudy` events (plus a startup diff of `GET /studies`), runs DenseNet121 + Grad-CAM, writes PNGs to `results/images/` and `results/heatmaps/`, and stores predictions in SQLite (`results/db/app.db`, gitignored). Logs contain Orthanc IDs and counts only.

```powershell
Copy-Item .env.example .env        # then edit secrets / demo users
docker compose up -d --build
.\.venv\Scripts\python.exe scripts/upload_to_orthanc.py
```

Without Docker for the API: run Orthanc however you like, then `.\.venv\Scripts\python.exe -m uvicorn service.api:app --env-file .env --port 8000`.

Endpoints (all except health/login need `Authorization: Bearer <token>`):

| Method | Path | Notes |
|---|---|---|
| GET | `/api/health` | no auth |
| POST | `/api/login` | JSON `{"username","password"}` checked against `DEMO_USERS` -> `access_token` |
| GET | `/api/studies` | top finding, score, review status (derived from latest audit entry) |
| GET | `/api/studies/{id}` | findings, scores, `model_version`, `image_url`, `heatmap_url`, review history |
| GET | `/api/studies/{id}/image`, `/heatmap` | PNG; also accept `?token=<token>` because `<img>` can't send headers |
| POST | `/api/studies/{id}/approve`, `/reject` | optional JSON `{"comment": "..."}` -> audit log row |

Demo login: users from `DEMO_USERS` in `.env` (e.g. `radiologist1` / the password you set). Tokens are HMAC-SHA256 signed with `SECRET_KEY` and expire after 8 h. `study_id` is the Orthanc study ID. The `audit_log` table (`user, action, study_id, model_version, timestamp, comment`) is insert-only: no UPDATE/DELETE in the code (enforced by a test) and SQLite triggers abort any UPDATE or DELETE.
