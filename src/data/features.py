"""Build deterministic pre-departure features for training and prediction.

Everything in this module is stateless: a flight's features depend only on its own
scheduled details, never on other flights in the batch or fitted statistics.
"""

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
import pandas as pd
from dateutil.relativedelta import TH
from pandas.tseries.holiday import Holiday, USFederalHolidayCalendar
from pandas.tseries.offsets import DateOffset, Day

from data.schema import prepare_inference_features


# 1. Optional stateless feature blocks


HOLIDAY_CAP = 14  # beyond two weeks a holiday is "far"; keeps the feature bounded

BlockFn = Callable[[pd.DataFrame, pd.DataFrame], dict[str, np.ndarray]]


class TravelHolidayCalendar(USFederalHolidayCalendar):
    """US federal holidays (observed dates, rule-based for any year) plus Black Friday."""

    rules = USFederalHolidayCalendar.rules + [
        Holiday("Day after Thanksgiving", month=11, day=1, offset=[DateOffset(weekday=TH(4)), Day(1)]),
    ]


@lru_cache(maxsize=8)
def _holiday_days(first_year: int, last_year: int) -> np.ndarray:
    days = TravelHolidayCalendar().holidays(start=f"{first_year}-01-01", end=f"{last_year}-12-31")
    return days.to_numpy().astype("datetime64[D]")


def day_of_month_block(frame: pd.DataFrame, base: pd.DataFrame) -> dict[str, np.ndarray]:
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
    return {"day_of_month": dates.dt.day.to_numpy().astype("int8")}


def holidays_block(frame: pd.DataFrame, base: pd.DataFrame) -> dict[str, np.ndarray]:
    """Distance in days to the next / since the previous holiday (0 = holiday)."""
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
    years = dates.dt.year
    holidays = _holiday_days(int(years.min()) - 1, int(years.max()) + 1)
    unique, inverse = np.unique(dates.to_numpy().astype("datetime64[D]"), return_inverse=True)
    inverse = np.ravel(inverse)

    following = np.minimum(np.searchsorted(holidays, unique, side="left"), len(holidays) - 1)
    preceding = np.maximum(np.searchsorted(holidays, unique, side="right") - 1, 0)
    to_next = np.clip((holidays[following] - unique).astype(int), 0, HOLIDAY_CAP)
    since_prev = np.clip((unique - holidays[preceding]).astype(int), 0, HOLIDAY_CAP)
    return {
        "days_to_holiday": to_next.astype("int8")[inverse],
        "days_since_holiday": since_prev.astype("int8")[inverse],
    }


def calendar_block(frame: pd.DataFrame, base: pd.DataFrame) -> dict[str, np.ndarray]:
    """Combine day_of_month and holiday distances."""
    return {**day_of_month_block(frame, base), **holidays_block(frame, base)}


def geometry_block(frame: pd.DataFrame, base: pd.DataFrame) -> dict[str, np.ndarray]:
    """Time-zone shift and scheduled speed implied by schedule and distance."""
    raw = base["arrival_minutes"] - base["departure_minutes"] - base["CRSElapsedTime"]
    wrapped = (raw + 720) % 1440 - 720  # into [-720, 720)
    return {
        "tz_shift_hours": np.rint(wrapped / 60).to_numpy().astype("int8"),
        "scheduled_speed_mph": (base["Distance"] / (base["CRSElapsedTime"] / 60)).to_numpy().astype("float32"),
    }


BLOCKS: dict[str, BlockFn] = {
    "calendar": calendar_block,
    "day_of_month": day_of_month_block,
    "holidays": holidays_block,
    "geometry": geometry_block,
}

BLOCK_COLUMNS: dict[str, tuple[str, ...]] = {
    "calendar": ("day_of_month", "days_to_holiday", "days_since_holiday"),
    "day_of_month": ("day_of_month",),
    "holidays": ("days_to_holiday", "days_since_holiday"),
    "geometry": ("tz_shift_hours", "scheduled_speed_mph"),
}


def add_blocks(base: pd.DataFrame, frame: pd.DataFrame, blocks: Sequence[str]) -> pd.DataFrame:
    """Append the requested stateless blocks to the base features, in the order given."""
    names = list(dict.fromkeys(blocks))
    unknown = [name for name in names if name not in BLOCKS]
    if unknown:
        raise ValueError(f"Unknown feature blocks: {', '.join(unknown)}. Available: {', '.join(BLOCKS)}.")
    result = base.copy()
    for name in names:
        for column, values in BLOCKS[name](frame, base).items():
            result[column] = values
    return result



# 2. Main feature builder (base 13 features + optional blocks)


def build_features(instances: list[dict] | pd.DataFrame, blocks: Sequence[str] = ()) -> pd.DataFrame:
    """Build calendar, time, and optional stateless features from scheduled flight details.

    This function does not fit anything. Fit encoders and route statistics separately
    using training records only. `blocks` appends optional stateless feature blocks;
    the default keeps the original 13 columns.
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
    return add_blocks(result, frame, blocks)