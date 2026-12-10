"""Raw-data loading and training matrices shared by training, tuning and CV."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.feature_engineer import FeatureEngineer
from data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from evaluation import encode_target

CATEGORICAL: list[str] = ["Reporting_Airline", "Origin", "Dest"]
# Resolved from this file, so it works from the repo root, from tests and inside the Docker image.
DEFAULT_FEATURE_SET: Path = Path(__file__).resolve().parents[1] / "config" / "feature_set.json"


def load_raw(split: str, data_dir: Path, sample: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Raw flight records (the 8 API fields) and integer labels; features are built later by the engineer."""
    if sample is not None and sample < 0:
        raise ValueError(f"sample must be non-negative or None, got {sample}.")

    cols = [*FEATURE_COLUMNS, TARGET_COLUMN]
    pf = pq.ParquetFile(data_dir / f"{split}.parquet")
    total = pf.metadata.num_rows

    if sample and sample < total:
        keep = np.sort(np.random.default_rng(42).choice(total, size=sample, replace=False))
        max_idx = int(keep[-1])
        parts, offset = [], 0
        for i in range(pf.num_row_groups):
            if offset > max_idx:
                break
            n = pf.metadata.row_group(i).num_rows
            idx = keep[(keep >= offset) & (keep < offset + n)] - offset
            if len(idx):
                parts.append(pf.read_row_group(i, columns=cols).take(idx).to_pandas())
            offset += n
        frame = pd.concat(parts, ignore_index=True)
    else:
        frame = pf.read(columns=cols).to_pandas()

    return frame.loc[:, list(FEATURE_COLUMNS)], encode_target(frame[TARGET_COLUMN], split)


def fix_categories(X_train: pd.DataFrame, *others: pd.DataFrame) -> dict[str, list[str]]:
    """Categories come from X_train only; unseen values in ``others`` become NaN."""
    for col in CATEGORICAL:
        X_train[col] = X_train[col].astype("category")
        categories = X_train[col].cat.categories
        for X in others:
            X[col] = pd.Categorical(X[col], categories=categories)
    return {col: X_train[col].cat.categories.tolist() for col in CATEGORICAL}


@dataclass
class TrainingData:
    engineer: FeatureEngineer          # fitted on training rows only; goes inside the saved model
    categories: dict[str, list[str]]   # airline / airport levels of the training rows
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series


def prepare_training_data(
    data_dir: Path, sample: int | None = None, val_sample: int | None = None,
    feature_set: Path = DEFAULT_FEATURE_SET,
) -> TrainingData:
    """The single place where training features are built; everything learned comes from training rows."""
    raw_train, y_train = load_raw("train", data_dir, sample)
    raw_val, y_val = load_raw("validation", data_dir, val_sample)
    engineer = FeatureEngineer.from_config(feature_set)
    X_train = engineer.fit_features(raw_train)
    X_val = engineer.features(raw_val)
    categories = fix_categories(X_train, X_val)
    return TrainingData(engineer, categories, X_train, y_train, X_val, y_val)