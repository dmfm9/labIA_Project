"""Helpers for inspecting candidate duplicate flights without deleting records."""

import pandas as pd

FLIGHT_KEY_COLUMNS = (
    "FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline",
    "Origin", "Dest", "CRSDepTime",
)


def candidate_duplicate_flights(frame: pd.DataFrame) -> pd.DataFrame:
    """Return all records sharing a complete scheduled-flight key, in input order.

    Run on a complete period (for example one month), not isolated CSV chunks.
    A match is a review candidate, not proof that either record should be removed.
    Missing flight numbers cannot establish this identity and are not grouped.
    """
    missing = set(FLIGHT_KEY_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing flight identity columns: {', '.join(sorted(missing))}")
    complete = frame.loc[:, list(FLIGHT_KEY_COLUMNS)].notna().all(axis=1)
    eligible = frame.loc[complete]
    return eligible.loc[eligible.duplicated(subset=list(FLIGHT_KEY_COLUMNS), keep=False)].copy()
