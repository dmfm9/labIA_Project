import mlflow.pyfunc
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from data.features import build_features
from data.schema import CLASS_NAMES

class LightGBMDelayModel(mlflow.pyfunc.PythonModel):
    def __init__(self, booster: lgb.Booster, categories: dict[str, list[str]]):
        self.booster = booster
        self.categories = categories

    def predict_proba(self, model_input: pd.DataFrame) -> np.ndarray:
        X = build_features(model_input)
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col], categories=cats)
        return self.booster.predict(X)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return np.asarray(CLASS_NAMES)[self.predict_proba(model_input).argmax(axis=1)]
    
class RandomForestDelayModel(mlflow.pyfunc.PythonModel):
    """Raw BTS records in, delay classes out: the same feature code at train and serve time."""
    

    def __init__(self, forest: RandomForestClassifier, categories: dict[str, list[str]]):
        self.forest = forest
        self.categories = categories  # learned from training records only
        
    def to_codes(X: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
        """Scikit-learn forests need numbers: training categories become integer codes, unseen ones NaN."""
        X = X.copy()
        for col, cats in categories.items():
            codes = pd.Categorical(X[col], categories=cats).codes
            X[col] = np.where(codes < 0, np.nan, codes)
        return X
    

    def predict_proba(self, model_input: pd.DataFrame) -> np.ndarray:
        return self.forest.predict_proba(self.to_codes(build_features(model_input), self.categories))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return np.asarray(CLASS_NAMES)[self.predict_proba(model_input).argmax(axis=1)]  
    
    
class XGBDelayModel(mlflow.pyfunc.PythonModel):
    """Raw BTS records in, delay classes out: the same feature code at train and serve time."""

    def __init__(self, booster: xgb.Booster, categories: dict[str, list[str]]):
        self.booster = booster  # already cut at the best iteration
        self.categories = categories  # learned from training records only

    def predict_proba(self, model_input: pd.DataFrame) -> np.ndarray:
        X = build_features(model_input)
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col], categories=cats)  # unseen codes become missing
        return self.booster.predict(xgb.DMatrix(X, enable_categorical=True))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return np.asarray(CLASS_NAMES)[self.predict_proba(model_input).argmax(axis=1)]      
    