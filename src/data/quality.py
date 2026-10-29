"""Find possible duplicate flights for review."""

import pandas as pd

FLIGHT_KEY_COLUMNS = (
    "FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline",
    "Origin", "Dest", "CRSDepTime",
)


def candidate_duplicate_flights(frame: pd.DataFrame) -> pd.DataFrame:
    """Return flights with the same complete flight key, in input order.

    Pass a full period, such as a month, so matches across CSV chunks are found.
    Skip records with missing key fields. Matches need review; this function
    does not delete them.
    """
    missing = set(FLIGHT_KEY_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing flight identity columns: {', '.join(sorted(missing))}")
    complete = frame.loc[:, list(FLIGHT_KEY_COLUMNS)].notna().all(axis=1)
    eligible = frame.loc[complete]
    return eligible.loc[
        eligible.duplicated(subset=list(FLIGHT_KEY_COLUMNS), keep=False)
    ].copy()
