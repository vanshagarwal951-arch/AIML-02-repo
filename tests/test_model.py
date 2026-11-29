import numpy as np
import pytest

from service import model as M


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(300, 260)).astype(np.uint8)
    img[100:200, 80:180] = 200
    return img


def test_preprocess_shape(synthetic):
    x = M.preprocess(synthetic)
    assert tuple(x.shape) == (1, 1, 224, 224)
    assert float(x.min()) >= -1024.0 and float(x.max()) <= 1024.0


def test_predict(synthetic):
    out = M.predict(synthetic, k=3)
    assert isinstance(out["model_version"], str) and "densenet121-res224-all" in out["model_version"]
    assert len(out["findings"]) == 3
    for f in out["findings"]:
        assert f["label"]
        assert 0.0 <= f["score"] <= 1.0
    scores = [f["score"] for f in out["findings"]]
    assert scores == sorted(scores, reverse=True)


def test_gradcam(synthetic, tmp_path):
    p = tmp_path / "overlay.png"
    res = M.gradcam_overlay(synthetic, out_path=p)
    cam = res["cam"]
    assert cam.shape == (224, 224)
    assert np.isfinite(cam).all()
    assert p.exists() and p.stat().st_size > 0
    assert res["label"] in M.pathologies()
