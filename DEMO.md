# 2-Minute Demo Checklist

> **⚠️ EDUCATION ONLY, NOT CLINICAL USE.** Learning demo on public, de-identified NIH ChestX-ray14 images. Not for diagnosis or any clinical decision.

## Pre-flight (before the audience arrives)

- [ ] `.env` exists (copied from `.env.example`) with your own `ORTHANC_PASSWORD`, `SECRET_KEY`, `DEMO_USERS`, and `CORS_ORIGINS` including `http://localhost:8080`.
- [ ] `docker compose up -d --build` -> orthanc :8042, api :8000, frontend :8080 all running (`docker compose ps`).
- [ ] `.\.venv\Scripts\python.exe scripts/upload_to_orthanc.py` uploads the 20 DICOMs from `data/dicom/`.
- [ ] `docker compose logs api` shows "processed study ..." lines (Orthanc waits ~5 s for a stable study; weights download on first start).
- [ ] Browser tabs open: http://localhost:8080 (viewer), http://localhost:8042 (Orthanc, optional), http://localhost:8000/docs (optional).
- [ ] Pick one study to review; keep a demo login from `.env` `DEMO_USERS` handy (don't show the password on screen).
- [ ] Terminal ready for the insert-only check (last step).

## Timed run (~2:00)

| Time | Step | Say / show |
|---|---|---|
| 0:00-0:10 | Header banner | Point at the EDUCATION ONLY banner. Pretrained DenseNet121, no training. |
| 0:10-0:20 | **Login** | Sign in with a `DEMO_USERS` account. Token is HMAC-signed, expires in 8 h. |
| 0:20-0:35 | **Study list** | 20 studies pulled from Orthanc by the poller; top finding, score, review status. |
| 0:35-0:50 | **Study view** | Open one study: the DICOM rendered as a plain `<img>`; synthetic `ANON^<n>` IDs, no PHI. |
| 0:50-1:05 | **Heatmap toggle** | Toggle Grad-CAM overlay, move opacity slider. "Coarse 7x7 map; passed a random-weights sanity check, which doesn't prove correct localisation." |
| 1:05-1:20 | **Predictions** | Top-3 confidence bars. "Scores are uncalibrated, not disease probabilities." |
| 1:20-1:40 | **Approve / Reject** | Type a short comment, click Approve (or Reject). Status updates in the list. |
| 1:40-1:55 | **Audit row + insert-only** | Show the new row in the study's review history (user, action, model_version, timestamp, comment). Then in the terminal run the command below to show a DELETE is aborted. |
| 1:55-2:00 | **Close** | "PACS -> AI -> human decision -> tamper-resistant log. Education only." |

Insert-only check (expect an error raised by the SQLite trigger):

```powershell
docker compose exec api python -c "import sqlite3; sqlite3.connect('/app/results/db/app.db').execute('DELETE FROM audit_log')"
```

Also mention: the API has no PUT/PATCH/DELETE routes, and a pytest test fails if UPDATE/DELETE on `audit_log` appears in the code.

## If something breaks

- Empty study list: check `docker compose logs api` for poller errors; re-run the upload script.
- Viewer can't reach API / CORS error: `CORS_ORIGINS` in `.env` must include `http://localhost:8080`; restart `api`.
- Blank overlay: some images produce a constant Grad-CAM map (4 of 16 in the sanity check). Pick another study.
