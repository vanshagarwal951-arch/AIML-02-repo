"""Evaluate pretrained DenseNet121 on the NIH sample + Grad-CAM randomization sanity check.

EDUCATION ONLY - NOT FOR CLINICAL USE. Inference only, no training.

Usage: python scripts/eval.py [--sanity-n 16] [--seed 0] [--n-overlays 5]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from service import model as M  # noqa: E402

IMG_DIR = ROOT / "data" / "raw" / "images"
LABELS_CSV = ROOT / "data" / "raw" / "labels.csv"
RESULTS = ROOT / "results"
NON_PATHOLOGY_LABELS = {"No Finding"}
NIH_LABELS = {
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis",
    "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax",
}


def _norm(name: str) -> str:
    return name.replace("_", " ").strip().lower()


def build_label_map(nih_labels: set[str], model_paths: list[str]):
    by_norm = {_norm(p): p for p in model_paths if p}
    mapping, unmapped = {}, []
    for lab in sorted(nih_labels):
        if lab in NON_PATHOLOGY_LABELS:
            continue
        if _norm(lab) in by_norm:
            mapping[lab] = by_norm[_norm(lab)]
        else:
            unmapped.append(lab)
    return mapping, unmapped


def _stats(vals: list[float]) -> dict:
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if a.size == 0:
        return {"mean": None, "median": None, "std": None, "n_valid": 0}
    return {
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "n_valid": int(a.size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity-n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-overlays", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    t0 = time.time()

    df = pd.read_csv(LABELS_CSV).drop_duplicates(subset="Image Index")
    present = {p.name for p in IMG_DIR.glob("*.png")}
    df = df[df["Image Index"].isin(present)].sort_values("Image Index").reset_index(drop=True)
    if df.empty:
        raise SystemExit("No labeled images found in data/raw/images")
    labels = [set(str(s).split("|")) for s in df["Finding Labels"]]

    model = M.get_model()
    paths = M.pathologies(model)
    nih_all = set().union(*labels)
    label_map, unmapped_nih = build_label_map(nih_all | NIH_LABELS, paths)
    mapped_model_classes = set(label_map.values())

    # ---- inference
    score_rows = []
    for name in df["Image Index"]:
        score_rows.append(M.predict_scores(IMG_DIR / name, model))
    scores = pd.DataFrame(score_rows)

    # ---- per-class AUC
    per_class, skipped = {}, {}
    for p in paths:
        if not p:
            continue
        if p not in mapped_model_classes:
            skipped[p] = "no corresponding NIH ChestX-ray14 label"
            continue
        nih = next(k for k, v in label_map.items() if v == p)
        y = np.array([1 if nih in s else 0 for s in labels])
        pos, neg = int(y.sum()), int(len(y) - y.sum())
        if pos == 0 or neg == 0:
            skipped[p] = f"only one class present in sample (pos={pos}, neg={neg})"
            continue
        per_class[p] = {
            "auc": float(roc_auc_score(y, scores[p].to_numpy())),
            "positives": pos,
            "negatives": neg,
            "nih_label": nih,
        }
    macro = float(np.mean([v["auc"] for v in per_class.values()])) if per_class else None

    # ---- randomization sanity check
    rng = random.Random(args.seed)
    subset = rng.sample(list(df["Image Index"]), min(args.sanity_n, len(df)))
    rand_model = M.build_randomized_model(seed=args.seed)
    valid_idx = [i for i, p in enumerate(paths) if p]
    sp, pe, n_const = [], [], 0
    for name in subset:
        x = M.preprocess(IMG_DIR / name)
        with torch.no_grad():
            out = model(x)[0].cpu().numpy()
        cls = max(valid_idx, key=lambda i: out[i])
        c_pre = M.compute_cam(x, cls, model).ravel()
        c_rnd = M.compute_cam(x, cls, rand_model).ravel()
        if c_pre.std() < 1e-12 or c_rnd.std() < 1e-12:
            n_const += 1
            sp.append(float("nan"))
            pe.append(float("nan"))
            continue
        sp.append(float(spearmanr(c_pre, c_rnd).statistic))
        pe.append(float(pearsonr(c_pre, c_rnd).statistic))

    # ---- example overlays (gitignored)
    overlays = []
    for name in subset[: args.n_overlays]:
        stem = Path(name).stem
        r = M.gradcam_overlay(IMG_DIR / name, out_path=RESULTS / "heatmaps" / f"{stem}_pretrained.png", model=model)
        M.gradcam_overlay(IMG_DIR / name, class_idx=r["class_idx"],
                          out_path=RESULTS / "heatmaps" / f"{stem}_randomized.png", model=rand_model)
        overlays.append({"image": name, "class": r["label"]})

    metrics = {
        "note": (
            "EDUCATION ONLY - NOT FOR CLINICAL USE. Sample size is tiny (~100 NIH ChestX-ray14 images; "
            "some classes have very few positives), so AUCs are highly noisy and are NOT a clinical "
            "performance estimate. Pretrained weights were trained on data that includes NIH ChestX-ray14, "
            "so this sample may overlap the training set."
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "model_version": M.MODEL_VERSION,
        "preprocessing": "xrv.datasets.normalize(img,255) -> MONAI CenterSpatialCrop(min side) -> MONAI Resize(224, area)",
        "score_definition": "sigmoid + torchxrayvision op_norm calibration (monotonic per class; AUC unaffected)",
        "n_images_evaluated": int(len(df)),
        "label_mapping": label_map,
        "unmapped_nih_labels": unmapped_nih,
        "ignored_nih_labels": sorted(NON_PATHOLOGY_LABELS & nih_all),
        "per_class": per_class,
        "macro_mean_auc": macro,
        "n_classes_evaluated": len(per_class),
        "skipped_classes": skipped,
        "sanity_check": {
            "method": (
                "Model randomization test (Adebayo et al. 2018): Grad-CAM (target layer: ReLU after "
                "features.norm5) for the pretrained model's top predicted class, pretrained vs. fully "
                "re-initialized weights (same architecture, seed); correlation of flattened 224x224 CAMs "
                "per image. Low correlation = explanations depend on learned weights (desired)."
            ),
            "seed": args.seed,
            "n_images": len(subset),
            "n_constant_cam_excluded": n_const,
            "spearman": _stats(sp),
            "pearson": _stats(pe),
        },
        "example_overlays": overlays,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("n_images_evaluated", "macro_mean_auc", "n_classes_evaluated")}))
    print("sanity spearman:", json.dumps(metrics["sanity_check"]["spearman"]))
    print("wrote", RESULTS / "metrics.json")


if __name__ == "__main__":
    main()
