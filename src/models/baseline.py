"""
baseline.py — Linear Regression, Random Forest and XGBoost on the *last timestep* of each window.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.config import MODELS_DIR, RF_PARAMS, XGB_PARAMS

logger = logging.getLogger(__name__)

MODEL_FILES = {
    "Linear Regression": "linear_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.pkl",
}


def to_tabular(X: np.ndarray, mode: str = "last") -> np.ndarray:
    """3-D windows -> 2-D table for classic ML models.

    mode="last": X[:, -1, :]  (the engine's current state; the default for the baselines)
    mode="flat": (n, window*features) — keeps the whole history."""
    if X.ndim == 2:
        return X
    if mode == "last":
        return X[:, -1, :]
    if mode == "flat":
        return X.reshape(X.shape[0], -1)
    raise ValueError(f"unknown mode '{mode}'")


class BaselineModels:
    """Train, save, load and run the three non-deep-learning baselines."""

    def __init__(self, models_dir: Path = MODELS_DIR, feature_mode: str = "last"):
        self.models_dir = Path(models_dir)
        self.feature_mode = feature_mode
        self.models: Dict[str, object] = {}
        self.feature_names: Optional[List[str]] = None

    def _build(self) -> Dict[str, object]:
        return {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(**RF_PARAMS),
            "XGBoost": xgb.XGBRegressor(**XGB_PARAMS),
        }

    def fit_all(self, X_train: np.ndarray, y_train: np.ndarray,
                feature_names: Optional[List[str]] = None) -> "BaselineModels":
        """Fit every baseline and save each to `<models_dir>/<name>.pkl` via joblib."""
        X_flat = to_tabular(X_train, self.feature_mode)
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for name, model in self._build().items():
            logger.info("Training %s on %s ...", name, X_flat.shape)
            model.fit(X_flat, y_train)
            joblib.dump(model, self.models_dir / MODEL_FILES[name], compress=3)   # RF is ~100 MB uncompressed
            self.models[name] = model
        return self

    def predict(self, name: str, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.models[name].predict(to_tabular(X, self.feature_mode))).ravel()

    def predict_all(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        return {name: self.predict(name, X) for name in self.models}

    def load(self, name: str) -> object:
        path = self.models_dir / MODEL_FILES[name]
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run main.py first")
        self.models[name] = joblib.load(path)
        return self.models[name]

    def feature_importance(self, name: str = "XGBoost") -> Optional[Dict[str, float]]:
        """{feature: importance} for tree models, sorted high -> low."""
        model = self.models.get(name)
        if model is None or not hasattr(model, "feature_importances_"):
            return None
        names = self.feature_names or [f"f{i}" for i in range(len(model.feature_importances_))]
        return dict(sorted(zip(names, map(float, model.feature_importances_)), key=lambda kv: -kv[1]))
