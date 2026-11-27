"""MLflow pyfunc wrappers: raw BTS records in, delay classes out.

Every model carries the FeatureEngineer that was fitted on its training rows, so the API builds
exactly the features the model was trained on (no separate feature code to keep in sync).
"""

import mlflow.pyfunc
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier

from data.feature_engineer import FeatureEngineer
from data.features import build_features, build_features_from_validated
from data.schema import CLASS_NAMES


def to_codes(X: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Scikit-learn forests need numbers: training categories become integer codes, unseen ones NaN."""
    X = X.copy()
    for col, cats in categories.items():
        codes = pd.Categorical(X[col], categories=cats).codes
        X[col] = np.where(codes < 0, np.nan, codes)
    return X


class DelayModel(mlflow.pyfunc.PythonModel):
    """Common behaviour; subclasses only say how to turn features into class probabilities."""

    def __init__(self, categories: dict[str, list[str]], engineer: FeatureEngineer):
        self.categories = categories  # learned from training records only
        self.engineer = engineer      # fitted on training records only

    def _features(self, model_input: list[dict] | pd.DataFrame) -> pd.DataFrame:
        engineer = getattr(self, "engineer", None)
        if engineer is None:
            return build_features(model_input)
        return engineer.features(model_input)

    def _with_categories(self, X: pd.DataFrame) -> pd.DataFrame:
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col], categories=cats)  # unseen codes become missing
        return X

    def _features_from_validated(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Builds features from an already validated DataFrame."""
        engineer = getattr(self, "engineer", None)
        if engineer is None:
            return build_features_from_validated(frame)
        return engineer.features_from_validated(frame)


    def _score(self, X: pd.DataFrame) -> np.ndarray:
        """Computes prediction probabilities."""
        raise NotImplementedError


    def predict_proba(self, model_input: list[dict] | pd.DataFrame) -> np.ndarray:
        """Validates input data and returns prediction probabilities."""
        return self._score(self._features(model_input))


    def predict_proba_prepared(self, prepared: pd.DataFrame) -> np.ndarray:
        """Returns prediction probabilities for already validated data."""
        return self._score(self._features_from_validated(prepared))


    def predict_prepared(self, prepared: pd.DataFrame) -> np.ndarray:
        """Returns predictions for already validated data."""
        return np.asarray(CLASS_NAMES)[self.predict_proba_prepared(prepared).argmax(axis=1)]


    def predict(self, context, model_input, params=None):
            """Returns predictions for the given input data."""
            return np.asarray(CLASS_NAMES)[self.predict_proba(model_input).argmax(axis=1)]
    
class LightGBMDelayModel(DelayModel):
    def __init__(self, booster: lgb.Booster, categories: dict[str, list[str]], engineer: FeatureEngineer):
        super().__init__(categories, engineer)
        self.booster = booster

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self._with_categories(X))


class XGBDelayModel(DelayModel):
    def __init__(self, booster: xgb.Booster, categories: dict[str, list[str]], engineer: FeatureEngineer):
        super().__init__(categories, engineer)
        self.booster = booster

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(self._with_categories(X), enable_categorical=True))


class RandomForestDelayModel(DelayModel):
    def __init__(self, forest: RandomForestClassifier, categories: dict[str, list[str]], engineer: FeatureEngineer):
        super().__init__(categories, engineer)
        self.forest = forest

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest.predict_proba(to_codes(X, self.categories))