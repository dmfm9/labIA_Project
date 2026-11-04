"""Synthetic prepared splits shared by the training tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.schema import TARGET_COLUMN


def synthetic_split(rows: int, start: str, seed: int) -> pd.DataFrame:
    """Flights whose delay class depends on departure hour, so the model has a signal to learn."""
    rng = np.random.default_rng(seed)
    hours = rng.integers(5, 23, rows)
    delay_class = np.where(hours >= 19, "severe_delay", np.where(hours >= 14, "moderate_delay", "on_time"))
    return pd.DataFrame({
        "FlightDate": (pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, 60, rows), unit="D")).strftime("%Y-%m-%d"),
        "Reporting_Airline": rng.choice(["AA", "DL", "UA"], rows),
        "Origin": rng.choice(["JFK", "ORD", "ATL"], rows),
        "Dest": rng.choice(["LAX", "SFO", "SEA"], rows),
        "CRSDepTime": (hours * 100).astype("int32"),
        "CRSArrTime": (((hours + 3) % 24) * 100).astype("int32"),
        "CRSElapsedTime": rng.uniform(60, 400, rows),
        "Distance": rng.uniform(200, 2500, rows),
        TARGET_COLUMN: delay_class,
    })


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    for split, rows, start, seed in (("train", 600, "2022-01-01", 0), ("validation", 150, "2023-07-01", 1),
                                     ("test", 150, "2023-10-01", 2)):
        synthetic_split(rows, start, seed).to_parquet(data_dir / f"{split}.parquet")
    return data_dir
