"""Upload data/dicom/*.dcm to Orthanc via REST POST /instances. Prints counts only.

Env: ORTHANC_URL (default http://localhost:8042), ORTHANC_USER, ORTHANC_PASSWORD
(read from .env if python-dotenv is installed).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "data" / "dicom"))
    args = ap.parse_args()

    url = os.environ.get("ORTHANC_URL", "http://localhost:8042").rstrip("/")
    user = os.environ.get("ORTHANC_USER", "")
    auth = (user, os.environ.get("ORTHANC_PASSWORD", "")) if user else None
    files = sorted(Path(args.dir).glob("*.dcm"))
    counts = {"Success": 0, "AlreadyStored": 0, "failed": 0}
    with requests.Session() as s:
        s.auth = auth
        for f in files:
            try:
                r = s.post(f"{url}/instances", data=f.read_bytes(),
                           headers={"Content-Type": "application/dicom"}, timeout=60)
                r.raise_for_status()
                status = r.json().get("Status", "Success")
                counts[status if status in counts else "Success"] += 1
            except (requests.RequestException, ValueError) as e:
                counts["failed"] += 1
                print(f"upload failed ({type(e).__name__})", file=sys.stderr)
    print(f"files={len(files)} uploaded={counts['Success']} already_stored={counts['AlreadyStored']} "
          f"failed={counts['failed']}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
