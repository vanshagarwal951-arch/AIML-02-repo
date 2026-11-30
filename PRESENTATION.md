# 10-Minute Presentation Outline

> **⚠️ EDUCATION ONLY, NOT CLINICAL USE.** All numbers below come from `results/metrics.json` (100 images, CPU run 2026-11-29) and are not a clinical performance estimate.

## 1. Problem (~1.5 min)

- AI models for chest X-rays are easy to download; wiring one into a realistic review workflow is the hard part.
- Goal: an end-to-end teaching platform: PACS -> inference -> explanation -> radiologist decision -> audit trail.
- *Notes:* Stress "human in the loop" and "education only" up front. No training; the model is pretrained.

## 2. Design (~2.5 min)

- Flow: NIH PNG -> synthetic DICOM -> Orthanc (Docker) -> poller (Orthanc REST `/changes`, ~5 s stable wait) -> DenseNet121 + Grad-CAM -> SQLite -> FastAPI -> React viewer -> Approve/Reject -> append-only audit log.
- Model: torchxrayvision DenseNet121 `densenet121-res224-all`, MONAI crop/resize only; Grad-CAM via pytorch-grad-cam.
- Audit log: insert-only, enforced three ways: SQLite triggers abort UPDATE/DELETE, no PUT/PATCH/DELETE routes, a pytest test scans code.
- Viewer: plain `<img>` with overlay toggle + opacity slider, top-3 confidence bars, comment box. Demo users from env vars; CORS configured.
- Ops: Docker Compose (orthanc :8042, api :8000, viewer :8080); DVC tracks the sample data; 14 pytest tests.
- *Notes:* Show the README diagram. Explain why polling over webhooks: simpler, works with stock Orthanc.

## 3. Challenges (~2 min)

- Data: official NIH GCS copy required login -> used a public Hugging Face mirror; pulled 100 PNGs via HTTP Range requests instead of a ~2 GB zip.
- DICOM: built 20 synthetic DICOMs with fake IDs (`ANON^<n>`), original filename in `ImageComments`.
- Grad-CAM: torchxrayvision's DenseNet applies its final activation functionally, so I wrapped the final ReLU (after `features.norm5`) as a hookable target layer.
- DevOps: C: drive filled during the CPU-torch Docker build -> moved Docker's disk to F:; Docker CLI not on PATH; Orthanc image tag `26.11.1` reports Orthanc 1.13.1 (pinned the tag).
- *Notes:* Keep it to one sentence per item; these are the honest "what actually took time" bits.

## 4. Results (~2.5 min)

- Macro ROC AUC **0.766** over 13 findings, **n = 100** images (Hernia skipped: 0 positives; 4 model labels have no NIH equivalent).
- Range: 0.507 (Fibrosis, 6 pos) to 0.964 (Cardiomegaly and Mass, 2 pos each). Infiltration 0.652 with the most positives (18).
- Grad-CAM randomization check (Adebayo et al. 2018): Spearman mean 0.040 (median 0.001) between pretrained and random-weight CAMs, n = 12 of 16 (4 constant maps excluded). Low = heatmaps depend on learned weights.
- Caveats (say these out loud):
  - Likely inflated: pretrained weights saw NIH ChestX-ray14, so the sample may overlap training data.
  - 7 of 13 findings have <= 5 positives; per-class AUCs are very noisy.
  - Labels are NLP-mined; scores are uncalibrated; the sanity check does not prove correct localisation.
- Live demo (~2 min, see `DEMO.md`) fits inside this section or right after.
- *Notes:* Never present 0.766 without "n = 100, probably inflated".

## 5. Next steps (~1.5 min)

- Held-out evaluation on a dataset not in the pretraining mix, with confidence intervals and more positives per class.
- Calibration and an out-of-distribution check (lateral, paediatric, non-chest images).
- Multi-image/lateral study handling; reviewer-drawn ground truth to compare against Grad-CAM.
- Stronger auth and audit (hash-chained log), still education-only.
- *Notes:* End on the human-oversight point and the disclaimer.
