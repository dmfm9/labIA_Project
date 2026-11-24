"""Tests for the optional stateless feature blocks."""

import pandas as pd
import pytest

from data.features import build_features, BLOCK_COLUMNS, HOLIDAY_CAP


def instance(**changes):
    record = {
        "FlightDate": "2025-08-15", "Reporting_Airline": "AA", "Origin": "JFK", "Dest": "LAX",
        "CRSDepTime": 900, "CRSArrTime": 1200, "CRSElapsedTime": 360, "Distance": 2475,
    }
    record.update(changes)
    return record


ALL_BLOCKS = ("calendar", "geometry")


def test_default_features_are_unchanged_and_blocks_only_append_columns():
    base = build_features([instance()])
    extended = build_features([instance()], ALL_BLOCKS)

    assert list(extended.columns[: len(base.columns)]) == list(base.columns)
    assert list(extended.columns[len(base.columns):]) == [c for b in ALL_BLOCKS for c in BLOCK_COLUMNS[b]]
    pd.testing.assert_frame_equal(extended[base.columns], base)


def test_unknown_block_is_rejected():
    with pytest.raises(ValueError, match="Unknown feature blocks"):
        build_features([instance()], ("nope",))


def test_timezone_shift_follows_the_schedule():
    east_to_west = instance()  # 09:00 -> 12:00 local with 360 min in the air: 3 zones back
    west_to_east = instance(Origin="LAX", Dest="JFK", CRSDepTime=900, CRSArrTime=1730, CRSElapsedTime=330)
    overnight_same_zone = instance(CRSDepTime=2300, CRSArrTime=100, CRSElapsedTime=120, Distance=600)

    features = build_features([east_to_west, west_to_east, overnight_same_zone], ("geometry",))

    assert features["tz_shift_hours"].tolist() == [-3, 3, 0]
    assert features.loc[2, "scheduled_speed_mph"] == pytest.approx(300.0)


@pytest.mark.parametrize("date, to_next, since_prev", [
    ("2025-11-27", 0, 0),                # Thanksgiving
    ("2025-11-28", 0, 0),                # day after Thanksgiving
    ("2025-11-26", 1, HOLIDAY_CAP),
    ("2025-12-25", 0, 0),
    ("2025-06-19", 0, 0),                # Juneteenth
    ("2025-08-15", HOLIDAY_CAP, HOLIDAY_CAP),
    ("2030-12-24", 1, HOLIDAY_CAP),      # future years work without data files
])
def test_holiday_distances(date, to_next, since_prev):
    features = build_features([instance(FlightDate=date)], ("calendar",))

    assert features.loc[0, "days_to_holiday"] == to_next
    assert features.loc[0, "days_since_holiday"] == since_prev
    assert features.loc[0, "day_of_month"] == int(date[-2:])


def test_features_do_not_depend_on_the_other_flights_in_the_batch():
    other = instance(FlightDate="2025-11-27", Origin="ORD", CRSDepTime=1800, CRSArrTime=1900, CRSElapsedTime=60)
    alone = build_features([instance()], ALL_BLOCKS)
    in_batch = build_features([other, instance()], ALL_BLOCKS)

    pd.testing.assert_series_equal(alone.iloc[0], in_batch.iloc[1], check_names=False)