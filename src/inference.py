"""
inference.py — shared helpers for loading the trained models and phrasing predictions.
Used by main.py (final summary) and predict.py (single-engine CLI).
"""
import json
import logging
from typing import Dict, Tuple

import joblib
import numpy as np

from src.config import MAX_RUL, MODELS_DIR, RUN_META_PATH

logger = logging.getLogger(__name__)

KERAS_FILES = {
    "LSTM": MODELS_DIR / "lstm.keras",
    "GRU": MODELS_DIR / "gru.keras",
    "Transformer": MODELS_DIR / "transformer.keras",
}
SKLEARN_FILES = {
    "Linear Regression": MODELS_DIR / "linear_regression.pkl",
    "Random Forest": MODELS_DIR / "random_forest.pkl",
    "XGBoost": MODELS_DIR / "xgboost.pkl",
}
ALL_MODELS = list(KERAS_FILES) + list(SKLEARN_FILES)


def save_run_meta(meta: Dict) -> None:
    RUN_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUN_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_run_meta() -> Dict:
    if not RUN_META_PATH.exists():
        raise FileNotFoundError(
            f"{RUN_META_PATH} not found — no trained models yet. Run `python main.py` first."
        )
    return json.loads(RUN_META_PATH.read_text(encoding="utf-8"))


def load_model(name: str) -> Tuple[str, object]:
    """Return (kind, model) where kind is 'keras' or 'sklearn'."""
    if name in KERAS_FILES:
        path = KERAS_FILES[name]
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `python main.py` first.")
        from src.models.dl_utils import load_keras_model
        return "keras", load_keras_model(path)
    if name in SKLEARN_FILES:
        path = SKLEARN_FILES[name]
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `python main.py` first.")
        return "sklearn", joblib.load(path)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(ALL_MODELS)}")


def predict_rul(kind: str, model: object, X: np.ndarray) -> np.ndarray:
    """Predict RUL for windows X (n, window, features); result is clipped to [0, MAX_RUL]."""
    if kind == "keras":
        pred = model.predict(X, verbose=0)
    else:
        pred = model.predict(X[:, -1, :])       # baselines use the latest cycle only
    return np.clip(np.asarray(pred, dtype=np.float64).ravel(), 0, MAX_RUL)


def format_message(engine_id: int, rul: float) -> str:
    """'Engine #24 has estimated 18 cycles remaining before maintenance.'"""
    cycles = int(round(float(rul)))
    if cycles >= MAX_RUL:
        return f"Engine #{engine_id} has estimated {MAX_RUL}+ cycles remaining before maintenance."
    unit = "cycle" if cycles == 1 else "cycles"
    return f"Engine #{engine_id} has estimated {cycles} {unit} remaining before maintenance."
