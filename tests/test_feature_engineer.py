"""Tests for the stateful feature engineering and the pinned production feature set."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


from data.feature_engineer import MIN_ROUTE_FLIGHTS, FeatureEngineer
from data.features import build_features, BLOCK_COLUMNS
from data.schema import prepare_inference_features

CONFIG = Path(__file__).resolve().parents[1] / "config" / "feature_set.json"


def flight(**changes):
    record = {
        "FlightDate": "2022-03-01", "Reporting_Airline": "AA", "Origin": "JFK", "Dest": "LAX",
        "CRSDepTime": 900, "CRSArrTime": 1200, "CRSElapsedTime": 360, "Distance": 2475,
    }
    record.update(changes)
    return record


def training_flights() -> pd.DataFrame:
    frequent = [flight() for _ in range(MIN_ROUTE_FLIGHTS + 2)]  # JFK>LAX, median 360
    mixed = [flight(Origin="ORD", Dest="ATL", CRSElapsedTime=100 + 10 * (i % 2), Distance=606)
             for i in range(MIN_ROUTE_FLIGHTS + 2)]              # ORD>ATL, median 105
    rare = [flight(Origin="BOS", Dest="SEA", CRSElapsedTime=390, Distance=2496) for _ in range(3)]
    return pd.DataFrame(frequent + mixed + rare)


@pytest.fixture
def engineer():
    engineer = FeatureEngineer(blocks=("calendar",), stateful=("route",))
    engineer.fit_features(training_flights())
    return engineer


def test_route_features_are_measured_against_the_training_median(engineer):
    validation = [
        flight(CRSElapsedTime=385),                                           # +25 min of padding
        flight(Origin="ORD", Dest="ATL", CRSElapsedTime=100, Distance=606),   # -5 min
    ]
    features = engineer.features(validation)

    assert features["route_elapsed_median"].tolist() == [360.0, 105.0]
    assert features["route_elapsed_diff"].tolist() == [25.0, -5.0]


def test_rare_and_unseen_routes_are_missing_not_errors(engineer):
    features = engineer.features([
        flight(Origin="BOS", Dest="SEA", CRSElapsedTime=390, Distance=2496),  # fewer than MIN_ROUTE_FLIGHTS
        flight(Origin="QQQ", Dest="XXX"),                                     # never seen in training
    ])

    assert features["route_elapsed_median"].isna().all()
    assert features["route_elapsed_diff"].isna().all()


def test_applying_the_engineer_never_changes_what_it_learned(engineer):
    before = engineer.fitted_["route"].median_.copy()

    engineer.features([flight(Origin="ORD", Dest="ATL", CRSElapsedTime=999, Distance=606)] * 50)

    pd.testing.assert_series_equal(engineer.fitted_["route"].median_, before)


def test_transform_before_fit_is_an_error():
    with pytest.raises(RuntimeError, match="fitted"):
        FeatureEngineer(stateful=("route",)).features([flight()])


def test_training_and_serving_paths_give_identical_features():
    raw = training_flights()
    engineer = FeatureEngineer(blocks=("calendar",), stateful=("route",))

    trained = engineer.fit_features(raw)
    served = engineer.features(raw)

    pd.testing.assert_frame_equal(trained, served)


def test_a_flights_features_do_not_depend_on_the_rest_of_the_batch(engineer):
    other = flight(FlightDate="2025-11-27", Origin="ORD", Dest="ATL", CRSElapsedTime=500, Distance=606)
    alone = engineer.features([flight(CRSElapsedTime=385)])
    in_batch = engineer.features([other, flight(CRSElapsedTime=385)])

    pd.testing.assert_series_equal(alone.iloc[0], in_batch.iloc[1], check_names=False)


def test_a_pickled_engineer_reproduces_the_same_features(engineer):
    """MLflow stores the engineer inside the pyfunc model by pickling it."""
    restored = pickle.loads(pickle.dumps(engineer))
    validation = [flight(CRSElapsedTime=385), flight(Origin="QQQ")]

    pd.testing.assert_frame_equal(restored.features(validation), engineer.features(validation))


def test_output_is_the_base_features_then_stateless_then_stateful_columns(engineer):
    base = build_features([flight()])
    features = engineer.features([flight()])

    expected = [*base.columns, *BLOCK_COLUMNS["calendar"], "route_elapsed_median", "route_elapsed_diff"]
    assert list(features.columns) == expected
    assert features["route_elapsed_median"].dtype == np.float32


def test_unknown_blocks_are_rejected_early():
    with pytest.raises(ValueError, match="Unknown stateless"):
        FeatureEngineer(blocks=("nope",))
    with pytest.raises(ValueError, match="Unknown stateful"):
        FeatureEngineer(stateful=("delay_rate",))


def test_the_production_feature_set_is_pinned_by_config():
    """Changing the features that reach production must be a deliberate edit of this test."""
    engineer = FeatureEngineer.from_config(CONFIG)

    assert engineer.blocks == ("calendar",)
    assert engineer.stateful == ("route",)
    assert FeatureEngineer(**{"blocks": engineer.blocks, "stateful": engineer.stateful}).to_config()["stateless_blocks"] == ["calendar"]


def test_config_missing_keys_is_rejected(tmp_path):
    path = tmp_path / "feature_set.json"
    path.write_text('{"name": "x"}')

    with pytest.raises(ValueError, match="missing"):
        FeatureEngineer.from_config(path)
        
def test_null_elapsed_and_distance_are_imputed_from_the_route(engineer):
    features = engineer.features([flight(CRSElapsedTime=None, Distance=None)])
    assert features.loc[0, "CRSElapsedTime"] == 360
    assert features.loc[0, "Distance"] == 2475
    assert np.isnan(features.loc[0, "route_elapsed_diff"])   

def test_unseen_route_falls_back_to_global_median(engineer):
    features = engineer.features([flight(Origin="QQQ", Dest="XXX", CRSElapsedTime=None, Distance=None)])
    assert features[["CRSElapsedTime", "Distance"]].notna().all().all()

def test_engineer_without_imputer_still_serves_complete_records(engineer):
    del engineer.imputer_                      
    assert len(engineer.features([flight()])) == 1

def test_engineer_validated_path_matches_public_path(engineer):
    raw = [flight(CRSElapsedTime=385), flight(CRSElapsedTime=None, Distance=None), flight(Origin="QQQ")]
    pd.testing.assert_frame_equal(
        engineer.features_from_validated(prepare_inference_features(raw, lenient=True)),
        engineer.features(raw),
    )