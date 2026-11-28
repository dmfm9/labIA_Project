"""Serving/training parity for the three model wrappers, and compatibility with older saved models."""

import lightgbm as lgb
import numpy as np
import pytest
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from conftest import synthetic_split
from data.features import build_features
from data.models import LightGBMDelayModel, RandomForestDelayModel, XGBDelayModel, to_codes
from data.schema import CLASS_NAMES, FEATURE_COLUMNS
from data.schema import prepare_inference_features
from utils import load_raw, prepare_training_data


@pytest.fixture
def prepared(processed_dir):
    return prepare_training_data(processed_dir, 0, 0)


def raw_validation(processed_dir):
    raw, _ = load_raw("validation", processed_dir)
    return raw


def build_lightgbm(prepared):
    model = lgb.LGBMClassifier(n_estimators=20, num_leaves=15, verbose=-1, random_state=0)
    model.fit(prepared.X_train, prepared.y_train)
    served = LightGBMDelayModel(model.booster_, prepared.categories, prepared.engineer)
    return served, model.predict_proba(prepared.X_val)


def build_xgboost(prepared):
    model = xgb.XGBClassifier(n_estimators=10, tree_method="hist", enable_categorical=True, random_state=0)
    model.fit(prepared.X_train, prepared.y_train)
    served = XGBDelayModel(model.get_booster(), prepared.categories, prepared.engineer)
    return served, model.predict_proba(prepared.X_val)


def build_random_forest(prepared):
    forest = RandomForestClassifier(n_estimators=10, min_samples_leaf=5, random_state=0)
    forest.fit(to_codes(prepared.X_train, prepared.categories), prepared.y_train)
    served = RandomForestDelayModel(forest, prepared.categories, prepared.engineer)
    return served, forest.predict_proba(to_codes(prepared.X_val, prepared.categories))


BUILDERS = [build_lightgbm, build_xgboost, build_random_forest]


@pytest.mark.parametrize("build", BUILDERS, ids=lambda f: f.__name__.removeprefix("build_"))
def test_serving_from_raw_records_matches_the_training_path(build, prepared, processed_dir):
    """The saved model, fed raw API fields, must give the probabilities seen during training."""
    served, expected = build(prepared)

    np.testing.assert_allclose(served.predict_proba(raw_validation(processed_dir)), expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("build", BUILDERS, ids=lambda f: f.__name__.removeprefix("build_"))
def test_unseen_airports_airlines_and_routes_still_get_a_class(build, prepared):
    served, _ = build(prepared)
    raw = synthetic_split(4, "2026-12-01", 3).loc[:, list(FEATURE_COLUMNS)]
    raw.loc[0, "Origin"] = "QQQ"
    raw.loc[1, "Reporting_Airline"] = "ZZ"
    raw.loc[2, ["Origin", "Dest"]] = ["QQQ", "XXX"]
    raw[["CRSDepTime", "CRSArrTime"]] = raw[["CRSDepTime", "CRSArrTime"]].astype("int64")

    predictions = served.predict(None, raw)

    assert len(predictions) == 4
    assert set(predictions) <= set(CLASS_NAMES)


def test_models_without_an_engineer_still_build_the_original_features(processed_dir):
    """Models logged before the FeatureEngineer existed have no engineer attribute."""
    legacy = LightGBMDelayModel.__new__(LightGBMDelayModel)
    legacy.categories = {}
    raw = raw_validation(processed_dir).head(5)

    assert list(legacy._features(raw).columns) == list(build_features(raw).columns)


def test_the_engineer_travels_inside_the_model(prepared):
    served, _ = build_lightgbm(prepared)

    assert served.engineer is prepared.engineer
    assert served.engineer.stateful == ("route",)
    assert "route_elapsed_diff" in served.engineer.features(synthetic_split(2, "2026-12-01", 3)).columns
    
@pytest.mark.parametrize("build", BUILDERS, ids=lambda f: f.__name__.removeprefix("build_"))
def test_prepared_entry_point_matches_public_predict(build, prepared, processed_dir):
    served, _ = build(prepared)
    raw = raw_validation(processed_dir)
    np.testing.assert_array_equal(
        served.predict_prepared(prepare_inference_features(raw, lenient=True)),
        served.predict(None, raw),
    )    