"""Shared pytest fixtures and synthetic dataset builders for offline unit/integration tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cv import CV_EXPERIMENT, cross_validate, load_frame  # noqa: F401
from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN


def synthetic_split(
    n: int,
    start: str,
    step_days: int = 1,
    seed: int = 42,
    airlines: tuple[str, ...] = ("AA", "DL", "UA", "WN"),
    airports: tuple[str, ...] = ("ATL", "ORD", "DFW", "DEN", "LAX", "JFK"),
) -> pd.DataFrame:
    """Build a synthetic flight DataFrame with deterministic class balance and valid schedules."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n, freq=f"{step_days}D")

    airline_arr = np.asarray(airlines)
    airport_arr = np.asarray(airports)
    origins = rng.choice(airport_arr, size=n)
    dests = rng.choice(airport_arr, size=n)
    if len(airport_arr) > 1:
        same = origins == dests
        dests[same] = np.where(origins[same] == airport_arr[0], airport_arr[1], airport_arr[0])

    dep_hours = rng.integers(6, 22, size=n)
    dep_mins = rng.choice([0, 15, 30, 45], size=n)
    crs_dep = dep_hours * 100 + dep_mins

    elapsed = rng.integers(60, 300, size=n).astype(float)
    arr_total = (dep_hours * 60 + dep_mins + elapsed.astype(int)) % 1440
    crs_arr = (arr_total // 60) * 100 + (arr_total % 60)

    df = pd.DataFrame({
        "FlightDate": dates.strftime("%Y-%m-%d"),
        "Reporting_Airline": rng.choice(airline_arr, size=n),
        "Origin": origins,
        "Dest": dests,
        "CRSDepTime": crs_dep.astype("int64"),
        "CRSArrTime": crs_arr.astype("int64"),
        "CRSElapsedTime": elapsed,
        "Distance": (elapsed * 7.5 + rng.normal(0, 20, size=n)).clip(50).astype(float),
        TARGET_COLUMN: np.resize(CLASS_NAMES, n),
    })
    return df[[*FEATURE_COLUMNS, TARGET_COLUMN]]


def _write_dataset(tmp_path: Path) -> Path:
    data_dir = tmp_path / "processed_v2"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 365 dias em 2022 -> garante cobertura completa de treino para os 3 folds da CV
    train = synthetic_split(365, "2022-01-01", step_days=1, seed=42)
    # 270 dias de Jan a Set 2023 -> cobre winter, spring e summer (90 dias cada)
    val = synthetic_split(270, "2023-01-01", step_days=1, seed=43)
    # 150 linhas em Out-Dez 2023 -> corresponde aos asserts == 150 nos testes de treino
    test = synthetic_split(150, "2023-10-01", step_days=1, seed=44)

    train.to_parquet(data_dir / "train.parquet", index=False)
    val.to_parquet(data_dir / "validation.parquet", index=False)
    test.to_parquet(data_dir / "test.parquet", index=False)
    return data_dir


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    return _write_dataset(tmp_path)


@pytest.fixture
def cv_dir(tmp_path: Path) -> Path:
    return _write_dataset(tmp_path)