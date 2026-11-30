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

## Results (from `results/metrics.json`)

Source: `results/metrics.json`, written by `scripts/eval.py` (run 2026-11-29T18:20Z, CPU, `n_images_evaluated` = 100). Values rounded to 3 decimals.

| Metric | Value | Notes |
|---|---|---|
| Macro ROC AUC | 0.766 | mean over 13 findings with both positives and negatives in the 100-image sample; Hernia skipped (0 positives); Lung Lesion, Fracture, Lung Opacity, Enlarged Cardiomediastinum have no NIH label |
| Grad-CAM randomization sanity check | Spearman mean 0.040 (median 0.001, std 0.246) | pretrained vs. randomized-weight CAMs; 16 images sampled (seed 0), 4 excluded as constant/blank CAM, n = 12 |
| Same check, Pearson | mean -0.020 (median -0.037) | n = 12 |

Per-class ROC AUC (n = 100 images):

| Finding | AUC | Positives | Negatives |
|---|---|---|---|
| Atelectasis | 0.775 | 13 | 87 |
| Cardiomegaly | 0.964 | 2 | 98 |
| Consolidation | 0.842 | 6 | 94 |
| Edema | 0.770 | 2 | 98 |
| Effusion | 0.790 | 10 | 90 |
| Emphysema | 0.813 | 5 | 95 |
| Fibrosis | 0.507 | 6 | 94 |
| Infiltration | 0.652 | 18 | 82 |
| Mass | 0.964 | 2 | 98 |
| Nodule | 0.510 | 4 | 96 |
| Pleural_Thickening | 0.848 | 6 | 94 |
| Pneumonia | 0.837 | 2 | 98 |
| Pneumothorax | 0.691 | 3 | 97 |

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

## Dataset bias

- Evaluation uses only NIH ChestX-ray14: one US hospital system, mostly frontal PA/AP films, images downsampled and stored as 8-bit PNG (then re-wrapped as synthetic DICOM), not native scanner output.
- Labels are NLP-mined from radiology reports, not radiologist-annotated; "No Finding" and rare classes are especially noisy.
- The 100-image random sample (seed 42) comes from the first NIH archive chunk (`images_001.zip`), so it is not stratified by patient, age, sex, view position, or disease prevalence; some patients may contribute several images.
- No subgroup analysis (age, sex, scanner, AP vs. PA, portable vs. fixed) was done; performance in any subgroup is unknown.
- Pretraining data overlaps NIH ChestX-ray14, so the reported numbers favour this dataset and say nothing about other sites.

## Failure modes

- **Distribution shift:** lateral views, paediatric films, non-chest images, rotated/inverted images, or native 12/16-bit DICOMs with different windowing will still produce confident-looking scores; there is no out-of-distribution check.
- **Shortcut features:** scores and Grad-CAM can respond to tubes, lines, pacemakers, text/laterality markers, or portable-film appearance rather than pathology.
- **Rare findings:** classes with 2-5 positives in the sample (Cardiomegaly, Edema, Emphysema, Mass, Nodule, Pneumonia, Pneumothorax) have unreliable AUCs; a high value there may be luck.
- **Blank or misleading heatmaps:** 4 of 16 images in the sanity check gave a constant Grad-CAM map; the viewer may show an empty overlay, and a non-empty overlay is not proof of correct localisation.
- **Score misreading:** the displayed scores are per-class model outputs (torchxrayvision op_norm), not disease probabilities; top-3 ranking hides other findings.
- **Pipeline:** only the first instance of a study is analysed; a study that fails decoding is skipped (see API logs) and never appears in the viewer.

## Human oversight

Every prediction is shown to a demo "radiologist" user who must Approve or Reject it. Each decision is written to an insert-only `audit_log` table (user, action, study_id, model_version, timestamp, comment); SQLite triggers abort any UPDATE or DELETE.
