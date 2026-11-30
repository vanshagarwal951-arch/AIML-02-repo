# Reflection (DRAFT: edit before sharing)

> **⚠️ EDUCATION ONLY, NOT CLINICAL USE.** This is a learning project on public, de-identified data.

> *Draft written for me to revise in my own words. Check every claim against what I actually did.*

## What I built, and what I didn't

The model is **pretrained**: torchxrayvision's DenseNet121 (`densenet121-res224-all`). I did not train or fine-tune it. My contribution is the pipeline around it: data preparation, DICOM and PACS integration, the explainability check, the API and review workflow, the viewer, and the deployment.

## What I owned

- **Data.** Sampled 100 NIH ChestX-ray14 images (seed 42). The official GCS copy required login, so I used a public Hugging Face mirror and pulled only the needed PNGs with HTTP Range requests. Tracked the sample with DVC.
- **Modeling (inference only).** Wrapped the pretrained model with MONAI crop/resize preprocessing, top-k predictions, and a model version string stored with every result. Wrote `scripts/eval.py`, which produced a macro ROC AUC of 0.766 on 100 images. I treat that as a pipeline check, not a performance claim.
- **Explainability.** Added Grad-CAM. It needed a wrapper around the model's final activation to get a hookable layer. I ran a model-randomization sanity check (Adebayo et al. 2018): Spearman mean 0.040 between pretrained and random-weight maps (n = 12 of 16; 4 constant maps excluded).
- **DICOM integration.** Converted 20 PNGs to DICOM with synthetic IDs, uploaded them to Orthanc, and wrote a poller on Orthanc's REST `/changes` feed that waits for a stable study (~5 s) before inference.
- **Backend.** FastAPI + SQLite, demo users from env vars, signed tokens, CORS. The audit log is insert-only: DB triggers block UPDATE/DELETE, there are no PUT/PATCH/DELETE routes, and a test checks the code.
- **Frontend.** React (Vite) viewer: study list, plain `<img>` with Grad-CAM toggle and opacity slider, confidence bars, Approve/Reject with comment, review history.
- **DevOps.** Docker Compose for Orthanc, API, and viewer; 14 pytest tests. Worked through the C: drive filling during the image build (moved Docker's disk to F:), Docker CLI not on PATH, and an Orthanc tag (`26.11.1`) that reports Orthanc 1.13.1.

## Limitations (honest)

- The AUCs are probably inflated (pretraining data includes NIH ChestX-ray14) and very noisy (7 of 13 findings have <= 5 positives).
- Passing the randomization check shows heatmaps depend on the weights, not that they point at the right anatomy.
- Scores are uncalibrated; there is no out-of-distribution check; only the first image of a study is analysed.
- Auth is demo-grade; the "radiologist" is a demo user, not a clinician.

## What I'd do differently

- Evaluate on a dataset outside the pretraining mix from the start, with bootstrap confidence intervals.
- Check disk space and Docker setup before the first heavy build instead of debugging it mid-way.
- Write the insert-only test and DB triggers on day one (I did), and add a hash-chained audit log next.
- Get feedback from an actual radiologist on the viewer workflow and heatmap usefulness.
