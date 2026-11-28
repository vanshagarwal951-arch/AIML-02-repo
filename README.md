# Chest X-ray AI Review Platform

> **⚠️ EDUCATION ONLY, NOT CLINICAL USE.** This project is a learning demo. It must not be used for diagnosis, treatment, or any clinical decision.

PNG → DICOM → Orthanc → DenseNet121 + Grad-CAM → FastAPI → React viewer → radiologist Approve/Reject → append-only audit log.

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
