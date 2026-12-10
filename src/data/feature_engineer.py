"""Stateful feature engineering: statistics learned from training rows and reused unchanged when serving.

    engineer = FeatureEngineer.from_config("config/feature_set.json")
    X_train = engineer.fit_features(train_raw)   # learns from the training rows only
    X_val = engineer.features(val_raw)           # applies what was learned; never refits

The fitted engineer is plain Python/pandas state, so it is pickled inside the MLflow pyfunc model
and the API computes exactly the features the model was trained on. A flight's features depend
only on its own fields and on the training statistics, never on the other flights in the batch.
Nothing here uses the label, so no out-of-fold treatment is needed.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd


from data.features import build_features, BLOCKS, build_features_from_validated
import numpy as np
from data.schema import prepare_inference_features

IMPUTED_COLUMNS = ("CRSElapsedTime", "Distance")

MIN_ROUTE_FLIGHTS = 10  # a median of a handful of flights is noise, and would make the diff always ~0


def route_key(X: pd.DataFrame):
    return (X["Origin"].astype(str) + ">" + X["Dest"].astype(str)).to_numpy()


class RouteBlock:
    """Typical scheduled duration of each origin->destination route, and how far a flight is from it.

    A positive route_elapsed_diff means the airline scheduled more time than usual for the route
    (padding). Rare or unseen routes get NaN, which the models handle as missing.
    """

    columns = ("route_elapsed_median", "route_elapsed_diff")

    def __init__(self, min_flights: int = MIN_ROUTE_FLIGHTS):
        self.min_flights = min_flights
        self.median_: pd.Series | None = None

    def fit(self, X: pd.DataFrame) -> "RouteBlock":
        stats = X["CRSElapsedTime"].groupby(route_key(X)).agg(["median", "size"])
        self.median_ = stats.loc[stats["size"] >= self.min_flights, "median"].astype("float32")
        return self

    def transform(self, X: pd.DataFrame) -> dict:
        median = pd.Series(route_key(X)).map(self.median_).astype("float32").to_numpy()
        diff = X["CRSElapsedTime"].to_numpy().astype("float32") - median
        return {"route_elapsed_median": median, "route_elapsed_diff": diff}


STATEFUL_BLOCKS = {"route": RouteBlock}


class FeatureEngineer:
    def __init__(self, blocks: Sequence[str] = (), stateful: Sequence[str] = (), name: str = "custom"):
        self.name = name
        self.blocks = tuple(dict.fromkeys(blocks))      # stateless, see data.features
        self.stateful = tuple(dict.fromkeys(stateful))  # stateful, learned in fit
        for kind, requested, available in (("stateless", self.blocks, BLOCKS),
                                           ("stateful", self.stateful, STATEFUL_BLOCKS)):
            unknown = [block for block in requested if block not in available]
            if unknown:
                raise ValueError(f"Unknown {kind} blocks: {', '.join(unknown)}. Available: {', '.join(available)}.")
        self.fitted_ = {block: STATEFUL_BLOCKS[block]() for block in self.stateful}
        self.is_fitted_ = False
        self.imputer_ = None

    @classmethod
    def from_config(cls, path: str | Path) -> "FeatureEngineer":
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        missing = {"stateless_blocks", "stateful_blocks"} - config.keys()
        if missing:
            raise ValueError(f"Feature-set config is missing: {', '.join(sorted(missing))}.")
        return cls(config["stateless_blocks"], config["stateful_blocks"], config.get("name", "custom"))

    def to_config(self) -> dict:
        return {"name": self.name, "stateless_blocks": list(self.blocks), "stateful_blocks": list(self.stateful)}

    def fit(self, X: pd.DataFrame) -> "FeatureEngineer":
        """Learn from already-built stateless features and fit the missing value imputer."""
        for block in self.fitted_.values():
            block.fit(X)
        self.imputer_ = MissingValueImputer().fit(X)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.stateful and not self.is_fitted_:
            raise RuntimeError("FeatureEngineer must be fitted before transform.")
        result = X.copy()
        for block in self.fitted_.values():
            for column, values in block.transform(X).items():
                result[column] = values
        return result

    def features(self, raw: pd.DataFrame | list[dict]) -> pd.DataFrame:
        """Validates input data and delegates feature computation."""
        if getattr(self, "imputer_", None) is None:                 
            return self.transform(build_features(raw, self.blocks))
        return self.features_from_validated(prepare_inference_features(raw, lenient=True))
    
    def features_from_validated(self, frame):
        """Builds features from an already validated DataFrame."""
        imputer = getattr(self, "imputer_", None)
        missing = None
        if imputer is not None:
            frame, missing = imputer.transform(frame)
        X = self.transform(build_features_from_validated(frame, self.blocks))
        if missing is not None and missing["CRSElapsedTime"].any() and "route_elapsed_diff" in X:
            X.loc[missing["CRSElapsedTime"], "route_elapsed_diff"] = np.nan
        return X
    
    def fit_features(self, raw: pd.DataFrame | list[dict]) -> pd.DataFrame:
        """Fit on raw training records and return their features (the training path)."""
        X = build_features(raw, self.blocks)
        return self.fit(X).transform(X)
    
class MissingValueImputer:
    """CRSElapsedTime / Distance nulos: mediana da rota -> rota inversa -> mediana global.
    Tudo aprendido só com as linhas de treino."""

    def fit(self, X: pd.DataFrame) -> "MissingValueImputer":
        key = route_key(X)
        self.tables_ = {c: X[c].groupby(key).median() for c in IMPUTED_COLUMNS}
        self.global_ = {c: float(X[c].median()) for c in IMPUTED_COLUMNS}
        return self

    def transform(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        frame = frame.copy()
        origin = frame["Origin"].astype(str).to_numpy()
        dest = frame["Dest"].astype(str).to_numpy()
        direct, reverse = pd.Series(origin + ">" + dest), pd.Series(dest + ">" + origin)
        missing = {}
        for column in IMPUTED_COLUMNS:
            mask = frame[column].isna().to_numpy()
            missing[column] = mask
            if mask.any():
                fill = (direct.map(self.tables_[column])
                        .fillna(reverse.map(self.tables_[column]))
                        .fillna(self.global_[column]).to_numpy())
                frame.loc[mask, column] = fill[mask]
        return frame, missing