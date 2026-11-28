"""Convert NIH PNGs to synthetic, anonymized DICOM (8-bit MONOCHROME2, Secondary Capture).

The source filename (NIH "Image Index", not PHI) is stored in ImageComments so the
pipeline can link DICOM instances back to data/raw/labels.csv.
UIDs are derived deterministically from the filename so re-runs are reproducible.
Compatible with pydicom 2.4+ and 3.x.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, PYDICOM_IMPLEMENTATION_UID, generate_uid

SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"
SYNTHETIC_DATE = "20000101"
SYNTHETIC_TIME = "120000"
PYDICOM_MAJOR = int(pydicom.__version__.split(".")[0])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("data/raw/images"))
    p.add_argument("--output", type=Path, default=Path("data/dicom"))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_dataset(png: Path, idx: int) -> FileDataset:
    arr = np.asarray(Image.open(png).convert("L"), dtype=np.uint8)
    sop_uid = generate_uid(entropy_srcs=[png.name, "sop"])

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SECONDARY_CAPTURE
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(str(png.stem), {}, file_meta=meta, preamble=b"\0" * 128)
    if PYDICOM_MAJOR < 3:
        ds.is_little_endian = True
        ds.is_implicit_VR = False

    ds.SOPClassUID = SECONDARY_CAPTURE
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = generate_uid(entropy_srcs=[png.name, "study"])
    ds.SeriesInstanceUID = generate_uid(entropy_srcs=[png.name, "series"])

    ds.PatientName = f"ANON^{idx}"
    ds.PatientID = f"ANON{idx}"
    ds.PatientBirthDate = ""
    ds.PatientSex = ""
    ds.StudyID = str(idx)
    ds.AccessionNumber = ""
    ds.ReferringPhysicianName = ""
    ds.StudyDate = ds.SeriesDate = ds.ContentDate = SYNTHETIC_DATE
    ds.StudyTime = ds.SeriesTime = ds.ContentTime = SYNTHETIC_TIME
    ds.Modality = "OT"
    ds.ConversionType = "WSD"
    ds.StudyDescription = "CHEST"
    ds.BodyPartExamined = "CHEST"
    ds.SeriesNumber = 1
    ds.InstanceNumber = 1
    ds.ImageComments = png.name

    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = arr.shape
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()
    ds["PixelData"].VR = "OB"
    return ds


def save(ds: FileDataset, path: Path) -> None:
    if PYDICOM_MAJOR >= 3:
        ds.save_as(path, enforce_file_format=True)
    else:
        ds.save_as(str(path), write_like_original=False)


def main() -> None:
    args = parse_args()
    pngs = sorted(args.input.glob("*.png"))
    if not pngs:
        raise SystemExit(f"no PNGs found in {args.input}")
    chosen = sorted(random.Random(args.seed).sample(pngs, min(args.n, len(pngs))))
    args.output.mkdir(parents=True, exist_ok=True)

    written = skipped = 0
    for idx, png in enumerate(chosen, start=1):
        dest = args.output / f"{png.stem}.dcm"
        if dest.exists():
            skipped += 1
            continue
        save(build_dataset(png, idx), dest)
        written += 1
    print(f"pydicom={pydicom.__version__} selected={len(chosen)} written={written} skipped={skipped} out={args.output}")


if __name__ == "__main__":
    main()
