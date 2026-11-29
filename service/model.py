"""DenseNet121 (torchxrayvision, pretrained, inference only) + Grad-CAM.

EDUCATION ONLY - NOT FOR CLINICAL USE.

Preprocessing: grayscale -> 0..255 -> xrv.datasets.normalize (to [-1024, 1024])
-> (1, H, W) -> MONAI CenterSpatialCrop (square, min side) -> MONAI Resize 224.
"""
from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Union

import numpy as np
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv
from monai.transforms import CenterSpatialCrop, Resize
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

WEIGHTS = "densenet121-res224-all"
MODEL_VERSION = f"torchxrayvision-{xrv.__version__}-densenet121-res224-all"
INPUT_SIZE = 224
DEVICE = torch.device("cpu")
REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = Path(os.environ.get("XRV_WEIGHTS_DIR", REPO_ROOT / "models" / "xrv"))
HEATMAP_DIR = REPO_ROOT / "results" / "heatmaps"

ImageInput = Union[np.ndarray, str, Path, pydicom.Dataset]

_model = None
_lock = threading.Lock()


def get_model() -> xrv.models.DenseNet:
    """Cached pretrained model (eval, CPU). Weights downloaded on first use."""
    global _model
    with _lock:
        if _model is None:
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            m = xrv.models.DenseNet(weights=WEIGHTS, cache_dir=str(WEIGHTS_DIR))
            _model = m.to(DEVICE).eval()
    return _model


def build_randomized_model(seed: int = 0) -> xrv.models.DenseNet:
    """Same architecture, all learnable layers re-initialized (Adebayo et al. 2018)."""
    m = copy.deepcopy(get_model())
    torch.manual_seed(seed)
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            nn.init.kaiming_normal_(mod.weight)
        elif isinstance(mod, nn.BatchNorm2d):
            mod.reset_parameters()
            nn.init.normal_(mod.weight, 1.0, 0.1)
            nn.init.normal_(mod.bias, 0.0, 0.1)
        elif isinstance(mod, nn.Linear):
            mod.reset_parameters()
    return m.eval()


def pathologies(model=None) -> list[str]:
    return list((model or get_model()).pathologies)


# ---------------------------------------------------------------- preprocessing
def _to_uint8_range(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo) * 255.0


def _dicom_to_array(ds: pydicom.Dataset) -> np.ndarray:
    arr = _to_uint8_range(ds.pixel_array)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = 255.0 - arr
    return arr


def load_image(image: ImageInput) -> np.ndarray:
    """Return 2D float32 grayscale array in [0, 255]."""
    if isinstance(image, pydicom.Dataset):
        arr = _dicom_to_array(image)
    elif isinstance(image, (str, Path)):
        p = Path(image)
        if p.suffix.lower() in (".dcm", ".dicom"):
            arr = _dicom_to_array(pydicom.dcmread(str(p)))
        else:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("L"), dtype=np.float32)
    elif isinstance(image, np.ndarray):
        arr = image.astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1) if arr.shape[-1] in (3, 4) else arr[0]
        if arr.max() > 255.0 or arr.min() < 0.0:
            arr = _to_uint8_range(arr)
    else:
        raise TypeError(f"Unsupported image input: {type(image)!r}")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}")
    return np.clip(arr, 0.0, 255.0)


def preprocess(image: ImageInput) -> torch.Tensor:
    """Return model input tensor (1, 1, 224, 224) in xrv's [-1024, 1024] range."""
    arr = xrv.datasets.normalize(load_image(image), 255)[None, ...]  # (1, H, W)
    side = min(arr.shape[1:])
    arr = CenterSpatialCrop(roi_size=(side, side))(arr)
    arr = Resize(spatial_size=(INPUT_SIZE, INPUT_SIZE), mode="area")(arr)
    return torch.as_tensor(np.asarray(arr), dtype=torch.float32)[None].to(DEVICE)


def display_image(x: torch.Tensor) -> np.ndarray:
    """(1,1,H,W) model input -> (H,W,3) float RGB in [0,1] for overlays."""
    g = ((x[0, 0].detach().cpu().numpy() + 1024.0) / 2048.0).clip(0.0, 1.0)
    return np.repeat(g[..., None], 3, axis=-1).astype(np.float32)


# ---------------------------------------------------------------- inference
@torch.no_grad()
def predict_scores(image: ImageInput, model=None) -> dict[str, float]:
    """All non-empty pathology scores (sigmoid + xrv op_norm calibration, in [0,1])."""
    model = model or get_model()
    out = model(preprocess(image))[0].cpu().numpy()
    return {p: float(s) for p, s in zip(model.pathologies, out) if p}


def predict(image: ImageInput, k: int = 3, model=None) -> dict:
    scores = predict_scores(image, model)
    top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return {
        "model_version": MODEL_VERSION,
        "findings": [{"label": p, "score": s} for p, s in top],
    }


# ---------------------------------------------------------------- Grad-CAM
class _CamWrapper(nn.Module):
    """Returns logits. xrv's forward applies F.relu(inplace=True) to norm5 output,
    which corrupts hooked activations/gradients; use an explicit non-inplace ReLU
    module as the Grad-CAM target layer instead."""

    def __init__(self, model: xrv.models.DenseNet):
        super().__init__()
        self.features = model.features
        self.relu = nn.ReLU(inplace=False)
        self.classifier = model.classifier

    def forward(self, x):
        f = self.relu(self.features(x))
        return self.classifier(F.adaptive_avg_pool2d(f, (1, 1)).flatten(1))


def compute_cam(x: torch.Tensor, class_idx: int, model=None) -> np.ndarray:
    wrapper = _CamWrapper(model or get_model()).eval()
    with GradCAM(model=wrapper, target_layers=[wrapper.relu]) as cam:
        return cam(input_tensor=x, targets=[ClassifierOutputTarget(class_idx)])[0]


def gradcam_overlay(
    image: ImageInput,
    class_idx: int | None = None,
    out_path: str | Path | None = None,
    model=None,
) -> dict:
    """Grad-CAM for class_idx (default: top finding). Writes overlay PNG."""
    model = model or get_model()
    x = preprocess(image)
    if class_idx is None:
        with torch.no_grad():
            out = model(x)[0].cpu().numpy()
        valid = [i for i, p in enumerate(model.pathologies) if p]
        class_idx = max(valid, key=lambda i: out[i])
    cam = compute_cam(x, class_idx, model)
    overlay = show_cam_on_image(display_image(x), cam, use_rgb=True)
    if out_path is None:
        out_path = HEATMAP_DIR / f"gradcam_{model.pathologies[class_idx].replace(' ', '_')}.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(out_path)
    return {
        "cam": cam,
        "class_idx": class_idx,
        "label": model.pathologies[class_idx],
        "overlay_path": str(out_path),
        "model_version": MODEL_VERSION,
    }
