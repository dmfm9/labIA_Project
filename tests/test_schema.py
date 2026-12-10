"""Contract tests for training/serving parity, aliases and invalid batches."""

import numpy as np
import pandas as pd
import pytest

from data.features import build_features
from data.quality import candidate_duplicate_flights
from data.schema import FEATURE_COLUMNS, InvalidInstances, normalize_columns, prepare_inference_features
from prepare_data import clean_chunk
from data.features import BLOCKS, build_features, build_features_from_validated


def instance(**changes):
    record = {
        "FlightDate": "2023-01-15", "Reporting_Airline": "AA", "Origin": "JFK", "Dest": "LAX",
        "CRSDepTime": 900, "CRSArrTime": 1200, "CRSElapsedTime": 360, "Distance": 2475,
    }
    record.update(changes)
    return record


def test_uppercase_payload_normalizes_to_the_training_contract():
    payload = [{
        "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "ZZ", "ORIGIN": "QQQ", "DEST": "LAX",
        "CRS_DEP_TIME": "0805", "CRS_ARR_TIME": 1200, "CRS_ELAPSED_TIME": 360, "DISTANCE": 2475,
    }]

    features = prepare_inference_features(payload)

    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert features.loc[0, "FlightDate"] == "2025-05-15"
    assert features.loc[0, "Reporting_Airline"] == "ZZ"
    assert features.loc[0, "CRSDepTime"] == 805


def test_mixed_names_coalesce_without_changing_record_order():
    first = instance(Origin="BOS")
    second = instance(Origin="SFO")
    second["FL_DATE"] = second.pop("FlightDate")
    result = prepare_inference_features([first, second])

    assert result["Origin"].tolist() == ["BOS", "SFO"]
    assert result["FlightDate"].tolist() == ["2023-01-15", "2023-01-15"]


def test_conflicting_aliases_are_rejected():
    with pytest.raises(InvalidInstances, match="Conflicting values"):
        prepare_inference_features([instance(FL_DATE="2023-02-15")])


def test_duplicate_headers_are_rejected():
    frame = pd.DataFrame([[1, 2]], columns=["Origin", "Origin"])
    with pytest.raises(ValueError, match="Duplicate input column"):
        normalize_columns(frame)


def test_invalid_batch_reports_positions_and_does_not_silently_drop_rows():
    batch = pd.DataFrame([instance(), instance(CRSDepTime=1260), instance(Distance=None)], index=[40, 20, 80])

    with pytest.raises(InvalidInstances) as raised:
        prepare_inference_features(batch)

    assert raised.value.errors == [
        {"index": 1, "fields": ["CRSDepTime"]}, {"index": 2, "fields": ["Distance"]},
    ]


@pytest.mark.parametrize("value", [[], None, "bad", [42], [{}]])
def test_malformed_or_empty_batches_have_meaningful_validation_errors(value):
    with pytest.raises(InvalidInstances):
        prepare_inference_features(value)


def test_missing_feature_in_one_instance_is_rejected_with_its_position():
    missing = instance()
    del missing["Distance"]

    with pytest.raises(InvalidInstances) as raised:
        prepare_inference_features([instance(), missing])

    assert raised.value.errors == [{"index": 1, "fields": ["Distance"]}]


def test_shared_inference_validation_accepts_future_dates():
    features = prepare_inference_features([instance(FlightDate="2027-01-15")])
    assert len(features) == 1


def test_bts_unique_carrier_suffix_is_a_valid_unseen_category():
    features = prepare_inference_features([instance(Reporting_Airline="PA(1)")])
    assert features["Reporting_Airline"].tolist() == ["PA(1)"]


def test_cleaning_future_labels_can_explicitly_disable_the_development_period():
    record = instance(FlightDate="2025-05-15", Cancelled=0, Diverted=0, ArrDelay=65)
    cleaned, _ = clean_chunk(pd.DataFrame([record]), data_start=None, data_end=None)
    assert cleaned["delay_class"].tolist() == ["severe_delay"]


def test_midnight_2400_maps_to_zero_minutes_and_matches_0000():
    features = build_features([instance(CRSDepTime=2400), instance(CRSDepTime=0)])

    assert features["departure_minutes"].tolist() == [0, 0]
    assert features["departure_sin"].tolist() == [0, 0]
    assert features["departure_cos"].tolist() == [1, 1]


def test_hhmm_features_use_minutes_and_calendar_values():
    features = build_features([instance(CRSDepTime=805, FlightDate="2023-01-16")])

    assert features.loc[0, "departure_minutes"] == 485
    assert features.loc[0, "month"] == 1
    assert features.loc[0, "day_of_week"] == 0
    assert np.isclose(features.loc[0, "departure_sin"], np.sin(2 * np.pi * 485 / 1440))


def test_training_and_serving_share_identical_deterministic_features():
    records = [instance(FlightDate="2023-01-16", CRSDepTime=2400), instance(Origin="SFO")]
    raw = pd.DataFrame([{**record, "Cancelled": 0, "Diverted": 0, "ArrDelay": 60} for record in records])
    cleaned, _ = clean_chunk(raw)

    pd.testing.assert_frame_equal(build_features(cleaned), build_features(records))
    assert "delay_class" not in build_features(cleaned)
    assert "record_id" not in build_features(cleaned)


def test_duplicate_review_uses_flight_identity_and_retains_all_matches():
    records = pd.DataFrame([
        instance(Flight_Number_Reporting_Airline=123, record_id="first"),
        instance(Flight_Number_Reporting_Airline=456, record_id="different flight"),
        instance(Flight_Number_Reporting_Airline=123, record_id="candidate"),
        instance(Flight_Number_Reporting_Airline=None, record_id="unknown one"),
        instance(Flight_Number_Reporting_Airline=None, record_id="unknown two"),
    ])

    candidates = candidate_duplicate_flights(records)

    assert candidates["record_id"].tolist() == ["first", "candidate"]
    assert len(records) == 5

def test_validated_path_matches_public_path():
    all_blocks = tuple(BLOCKS)
    records = [instance(), instance(Origin="QQQ", FlightDate="2025-11-27")]
    pd.testing.assert_frame_equal(
        build_features_from_validated(prepare_inference_features(records), all_blocks),
        build_features(records, all_blocks),
    )


def test_validated_path_never_validates_again(monkeypatch):
    frame = prepare_inference_features([instance()])
    monkeypatch.setattr(
        "data.features.prepare_inference_features",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("validou outra vez")),
    )
    build_features_from_validated(frame)
    
def test_lenient_accepts_null_elapsed_and_distance_but_strict_does_not():
    record = instance(CRSElapsedTime=None, Distance=None)
    features = prepare_inference_features([record], lenient=True)
    assert features[["CRSElapsedTime", "Distance"]].isna().all().all()
    with pytest.raises(InvalidInstances):
        prepare_inference_features([record])

@pytest.mark.parametrize("bad", ["abc", 0, -5])
def test_lenient_still_rejects_garbage_and_non_positive(bad):
    with pytest.raises(InvalidInstances):
        prepare_inference_features([instance(Distance=bad)], lenient=True)
