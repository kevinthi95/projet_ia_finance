from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.io import arff

from src.config import HORIZONS, PROCESSED_DATA_DIR


def _decode_if_bytes(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def load_arff_file(path: Path, horizon: str) -> pd.DataFrame:
    """Load one ARFF file and return a clean pandas DataFrame."""
    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(_decode_if_bytes)

    df["class"] = pd.to_numeric(df["class"], errors="coerce").astype(int)
    df["horizon"] = horizon

    feature_cols = [col for col in df.columns if col.startswith("Attr")]
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    return df


def load_all_datasets() -> Dict[str, pd.DataFrame]:
    datasets = {}
    for horizon, path in HORIZONS.items():
        if not path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {path}")
        datasets[horizon] = load_arff_file(path, horizon)
    return datasets


def merge_datasets(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(datasets.values(), ignore_index=True)


def save_processed_dataset(df: pd.DataFrame) -> Path:
    output_path = PROCESSED_DATA_DIR / "bankruptcy_all.csv"
    df.to_csv(output_path, index=False)
    return output_path


def save_sample_companies(df: pd.DataFrame, n: int = 20) -> Path:
    feature_cols = [col for col in df.columns if col.startswith("Attr")]
    sample = df[feature_cols + ["class", "horizon"]].sample(
        n=min(n, len(df)), random_state=42
    )
    output_path = PROCESSED_DATA_DIR / "sample_companies.csv"
    sample.to_csv(output_path, index=False)
    return output_path
