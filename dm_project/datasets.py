from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]

DATASETS_DIR = ROOT / "experiments" / "datasets"
OPENML_CACHE = Path(__file__).resolve().parent / "cache" / "openml"
SYNTHETIC_FILES = {
    "Synth_low": "low_data_100.npy",
    "Synth_high": "high_data_100.npy",
}
OPENML_IDS = {
    "Pendigits": 32,
    "HAR": 1478,
}


def load_dataset(name: str) -> Tuple[np.ndarray, np.ndarray]:
    if name in SYNTHETIC_FILES:
        data = np.load(DATASETS_DIR / SYNTHETIC_FILES[name])
        x, y = data[:, :-1], data[:, -1]
    elif name in OPENML_IDS:
        data = fetch_openml(
            data_id=OPENML_IDS[name],
            as_frame=False,
            data_home=OPENML_CACHE,
            parser="liac-arff",
        )
        x, y = data.data, data.target
    elif name == "TCGA":
        labels_path = DATASETS_DIR / "TCGA_PANCAN_HiSeq_labels.npy"
        archive_path = DATASETS_DIR / "TCGA_PANCAN_HiSeq_data.csv.zip"
        if not labels_path.is_file() or not archive_path.is_file():
            raise FileNotFoundError("TCGA data archive or labels file is missing")
        with zipfile.ZipFile(archive_path) as archive:
            entries = [
                entry for entry in archive.namelist()
                if entry.endswith("TCGA_PANCAN_HiSeq_data.csv")
            ]
            if len(entries) != 1:
                raise ValueError(f"Expected one TCGA CSV in archive; found {entries}")
            with archive.open(entries[0]) as csv_file:
                x = pd.read_csv(csv_file, header=None).to_numpy(dtype=np.float32)
        y = np.load(labels_path, allow_pickle=True)
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    x = np.asarray(x)
    y = np.asarray(y)
    x, y = _standardize_features(x, y)
    return x, y


def _standardize_features(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    keep = std != 0
    if not np.any(keep):
        raise ValueError("Dataset contains no non-constant features")
    x = (x[:, keep] - mean[keep]) / std[keep]
    if not np.all(np.isfinite(x)):
        raise ValueError("Standardized features contain non-finite values")
    return np.asarray(x, dtype=np.float32), np.asarray(y)
