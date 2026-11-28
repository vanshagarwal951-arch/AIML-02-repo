"""Fetch a small, public, de-identified NIH ChestX-ray14 sample with labels.

Outputs:
    data/raw/images/*.png
    data/raw/labels.csv   (columns from the NIH CSV, incl. "Image Index", "Finding Labels")

Sources:
    hf (default, no login): Hugging Face dataset repo "alkzar90/NIH-Chest-X-ray-dataset"
        (mirror of the NIH ChestX-ray14 release). Labels: data/Data_Entry_2017_v2020.csv.
        Images live in ~2 GB zip archives; only the zip central directory and the N selected
        PNGs are fetched via HTTP Range requests (the archive is never fully downloaded).
    kaggle: Kaggle dataset "nih-chest-xrays/sample". Needs `pip install kaggle` and
        KAGGLE_USERNAME/KAGGLE_KEY env vars (or ~/.kaggle/kaggle.json).
    local: an already-downloaded/extracted copy. Use --local-dir (searched recursively for PNGs)
        and --local-labels (sample_labels.csv or Data_Entry_2017*.csv).
"""
from __future__ import annotations

import argparse
import io
import random
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import requests

HF_BASE = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data"
HF_LABELS_URL = f"{HF_BASE}/Data_Entry_2017_v2020.csv"
HF_ZIP_URL = f"{HF_BASE}/images/images_001.zip"
TIMEOUT = 60

KAGGLE_DATASET = "nih-chest-xrays/sample"
KAGGLE_LABELS_FILE = "sample_labels.csv"
# Candidate in-dataset paths for images; the Kaggle archive nests "sample/" (exact depth unverified).
KAGGLE_IMAGE_DIRS = ("sample/images", "sample/sample/images", "images")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["hf", "kaggle", "local"], default="hf")
    p.add_argument("--n", type=int, default=100, help="number of images to fetch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--hf-zip-url", default=HF_ZIP_URL, help="[hf] image zip to sample from")
    p.add_argument("--local-dir", type=Path, help="[local] directory containing NIH PNGs")
    p.add_argument("--local-labels", type=Path, help="[local] NIH labels CSV")
    return p.parse_args()


def select_rows(labels: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    for col in ("Image Index", "Finding Labels"):
        if col not in labels.columns:
            sys.exit(f"labels CSV missing column: {col!r}")
    names = sorted(labels["Image Index"].unique())
    chosen = sorted(random.Random(seed).sample(names, min(n, len(names))))
    return labels[labels["Image Index"].isin(chosen)].sort_values("Image Index")


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP Range requests."""

    def __init__(self, url: str, session: requests.Session):
        self.session = session
        r = session.get(url, headers={"Range": "bytes=0-0"}, timeout=TIMEOUT, allow_redirects=True)
        m = re.match(r"bytes 0-0/(\d+)", r.headers.get("Content-Range", ""))
        if r.status_code != 206 or not m:
            raise RuntimeError(f"server does not support Range requests (HTTP {r.status_code})")
        self.url = r.url  # resolved CDN URL, reused to skip the redirect on every read
        self.size = int(m.group(1))
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=TIMEOUT)
        r.raise_for_status()
        data = r.content
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def fetch_hf(n: int, seed: int, img_dir: Path, zip_url: str) -> tuple[pd.DataFrame, int, int, int]:
    session = requests.Session()
    r = session.get(HF_LABELS_URL, timeout=TIMEOUT)
    r.raise_for_status()
    labels = pd.read_csv(io.BytesIO(r.content))

    remote = io.BufferedReader(HttpRangeFile(zip_url, session), buffer_size=1 << 20)
    downloaded = skipped = failed = 0
    with zipfile.ZipFile(remote) as zf:
        members = {Path(i.filename).name: i for i in zf.infolist() if i.filename.endswith(".png")}
        rows = select_rows(labels[labels["Image Index"].isin(members)], n, seed)
        for name in rows["Image Index"]:
            dest = img_dir / name
            if dest.exists():
                skipped += 1
                continue
            try:
                dest.write_bytes(zf.read(members[name]))
                downloaded += 1
            except Exception as e:
                print(f"failed {name}: {type(e).__name__}", file=sys.stderr)
                failed += 1
    return rows, downloaded, skipped, failed


def _unzip_if_needed(target: Path) -> None:
    """Kaggle may deliver a single file as <name>.zip; extract it in place."""
    zipped = target.with_name(target.name + ".zip")
    if not target.exists() and zipped.exists():
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(target.parent)
        zipped.unlink()


def fetch_kaggle(n: int, seed: int, img_dir: Path) -> tuple[pd.DataFrame, int, int, int]:
    try:
        # Importing kaggle authenticates immediately (env vars or ~/.kaggle/kaggle.json).
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as e:  # kaggle raises on import if credentials are missing
        sys.exit(f"Kaggle unavailable or not authenticated ({type(e).__name__}). "
                 "Install kaggle and set KAGGLE_USERNAME/KAGGLE_KEY, or use --source hf.")
    api = KaggleApi()
    api.authenticate()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        api.dataset_download_file(KAGGLE_DATASET, KAGGLE_LABELS_FILE, path=str(tmp_path), quiet=True)
        _unzip_if_needed(tmp_path / KAGGLE_LABELS_FILE)
        labels = pd.read_csv(tmp_path / KAGGLE_LABELS_FILE)

    rows = select_rows(labels, n, seed)
    downloaded = skipped = failed = 0
    for name in rows["Image Index"]:
        dest = img_dir / name
        if dest.exists():
            skipped += 1
            continue
        ok = False
        for d in KAGGLE_IMAGE_DIRS:
            try:
                api.dataset_download_file(KAGGLE_DATASET, f"{d}/{name}", path=str(img_dir), quiet=True)
            except Exception:
                continue
            _unzip_if_needed(dest)
            if dest.exists():
                ok = True
                break
        if ok:
            downloaded += 1
        else:
            failed += 1
    return rows, downloaded, skipped, failed


def fetch_local(n: int, seed: int, img_dir: Path, src_dir: Path | None, labels_csv: Path | None):
    if not src_dir or not labels_csv:
        sys.exit("--source local requires --local-dir and --local-labels")
    available = {p.name: p for p in src_dir.rglob("*.png")}
    labels = pd.read_csv(labels_csv)
    labels = labels[labels["Image Index"].isin(available)]
    rows = select_rows(labels, n, seed)
    copied = skipped = 0
    for name in rows["Image Index"]:
        dest = img_dir / name
        if dest.exists():
            skipped += 1
            continue
        shutil.copy2(available[name], dest)
        copied += 1
    return rows, copied, skipped, 0


def main() -> None:
    args = parse_args()
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "hf":
        rows, new, skipped, failed = fetch_hf(args.n, args.seed, img_dir, args.hf_zip_url)
    elif args.source == "kaggle":
        rows, new, skipped, failed = fetch_kaggle(args.n, args.seed, img_dir)
    else:
        rows, new, skipped, failed = fetch_local(args.n, args.seed, img_dir, args.local_dir, args.local_labels)

    present = rows[rows["Image Index"].map(lambda f: (img_dir / f).exists())]
    present.to_csv(args.out / "labels.csv", index=False)
    print(f"source={args.source} requested={args.n} new={new} skipped={skipped} "
          f"failed={failed} labels_rows={len(present)}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
