"""Download and verify the public IBM Telco Customer Churn dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_customer_churn.csv"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_dataset(force: bool = False) -> Path:
    """Download the dataset if missing (or when force=True) and return its path."""
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_PATH.exists() and not force:
        print(f"Dataset already exists at {RAW_DATA_PATH}")
        print(f"SHA-256: {sha256_file(RAW_DATA_PATH)}")
        return RAW_DATA_PATH

    print(f"Downloading dataset from {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, RAW_DATA_PATH)
    line_count = sum(1 for _ in RAW_DATA_PATH.open("r", encoding="utf-8"))
    print(f"Saved to {RAW_DATA_PATH} ({line_count - 1} data rows + 1 header)")
    print(f"SHA-256: {sha256_file(RAW_DATA_PATH)}")
    return RAW_DATA_PATH


if __name__ == "__main__":
    fetch_dataset()
