# Model Card: Chest X-ray AI Review Platform

> **⚠️ EDUCATION ONLY, NOT CLINICAL USE.** This model and platform are a learning demo. They must not be used for diagnosis, treatment, triage, or any clinical decision.

## Model details

- **Model:** DenseNet121 from [torchxrayvision](https://github.com/mlmed/torchxrayvision), pretrained weights `densenet121-res224-all`.
- **Version string recorded per study / audit row:** `torchxrayvision-1.5.7-densenet121-res224-all`.
- **Training:** none in this project. Weights are used as published by the torchxrayvision authors (trained on a mix of public datasets, including NIH ChestX-ray14).
- **Input:** single frontal chest X-ray from DICOM, converted to grayscale, scaled to torchxrayvision's [-1024, 1024] range, then centre-cropped to a square and resized to 224×224 (MONAI `CenterSpatialCrop`, `Resize`).
- **Output:** per-pathology scores for the model's non-empty output labels; the platform shows the top 3. Scores are **uncalibrated** and are not probabilities of disease.
- **Explanation:** Grad-CAM ([pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)) for the top-scoring finding, shown as an overlay toggle in the viewer.

## Intended use

- Teaching: demonstrating a PACS → AI inference → human review → audit-log workflow.
- **Out of scope:** any clinical use, any real patient data, any performance claim.

## Evaluation data

100 public, de-identified images from NIH ChestX-ray14 (Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset`, seed 42), labels from `Data_Entry_2017_v2020.csv`. See `scripts/eval.py`.

## Results (from a real run of `scripts/eval.py`)

| Metric | Value | Notes |
|---|---|---|
| Macro ROC AUC | 0.766 | over 13 findings that had both positives and negatives in the 100-image sample |
| Grad-CAM randomization sanity check | mean Spearman 0.04 | trained vs. randomized-weight heatmaps over 12 images; 4 of 16 sampled images excluded because the heatmap was blank |

### Caveats on these numbers

- **Probably inflated.** The pretrained weights were trained on data that includes NIH ChestX-ray14, so the evaluation images may overlap the training set. This is not a held-out test.
- **Very small sample.** 7 of the 13 evaluated findings have ≤5 positive cases, so their per-class AUCs are extremely noisy.
- NIH ChestX-ray14 labels were NLP-mined from reports and are themselves noisy.
- The low Spearman correlation (0.04) between trained and random-weight Grad-CAM maps means the heatmaps do depend on the learned weights (they pass this basic sanity check, per Adebayo et al. 2018). It does **not** show that they highlight clinically correct regions.

## Limitations and risks

- No calibration, no threshold tuning, no subgroup or fairness analysis, no external validation.
- Only the first instance of each study is analysed; lateral views and multi-image studies are not handled.
- Grad-CAM maps are coarse (7×7 feature map upsampled) and can highlight devices, text markers, or anatomy unrelated to the finding.
- Sample DICOMs carry synthetic patient tags (`ANON^<n>`); never load real PHI into this demo.

## Human oversight

Every prediction is shown to a demo "radiologist" user who must Approve or Reject it. Each decision is written to an insert-only `audit_log` table (user, action, study_id, model_version, timestamp, comment); SQLite triggers abort any UPDATE or DELETE.
