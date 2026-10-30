"""Build the same pre-departure features for training and prediction."""

import numpy as np
import pandas as pd

from data.schema import prepare_inference_features


def build_features(instances: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Build calendar and time features from each flight's scheduled details.

    This function does not fit anything. Fit encoders, imputers and route
    statistics separately, using training records only.
    """
    frame = prepare_inference_features(instances)
    result = frame[["Reporting_Airline", "Origin", "Dest", "CRSElapsedTime", "Distance"]].copy()
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
    result["month"] = dates.dt.month.astype("int32")
    result["day_of_week"] = dates.dt.dayofweek.astype("int32")  # Monday = 0
    for source, prefix in (("CRSDepTime", "departure"), ("CRSArrTime", "arrival")):
        # BTS uses HHMM; 2400 and 0000 both mean midnight.
        minutes = ((frame[source] // 100) * 60 + frame[source] % 100) % 1440
        result[f"{prefix}_minutes"] = minutes.astype("int32")
        angle = 2 * np.pi * minutes / 1440
        result[f"{prefix}_sin"] = np.sin(angle)
        result[f"{prefix}_cos"] = np.cos(angle)
    return result
