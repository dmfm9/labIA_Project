"""Deterministic pre-departure features; use the same function at train and serve time."""

import numpy as np
import pandas as pd

from data.schema import prepare_inference_features


def build_features(instances: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Derive calendar and time features without fitting on validation/test data.

    Categorical encoding, imputation of optional features, and any learned route
    statistics belong inside a model pipeline fitted on training records only.
    """
    frame = prepare_inference_features(instances)
    result = frame[["Reporting_Airline", "Origin", "Dest", "CRSElapsedTime", "Distance"]].copy()
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
    result["month"] = dates.dt.month.astype("int32")
    result["day_of_week"] = dates.dt.dayofweek.astype("int32")  # Monday = 0
    for source, prefix in (("CRSDepTime", "departure"), ("CRSArrTime", "arrival")):
        minutes = ((frame[source] // 100) * 60 + frame[source] % 100) % 1440
        result[f"{prefix}_minutes"] = minutes.astype("int32")
        angle = 2 * np.pi * minutes / 1440
        result[f"{prefix}_sin"] = np.sin(angle)
        result[f"{prefix}_cos"] = np.cos(angle)
    return result
