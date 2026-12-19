"""
anomaly_detector.py — unsupervised anomaly detection with an LSTM autoencoder.

The autoencoder only ever sees HEALTHY data (the first 40% of every engine's life). It
therefore learns to reconstruct normal sensor behaviour; as an engine degrades its windows
look less and less like anything seen in training and the reconstruction error climbs.
threshold = mean + 2 * std of the healthy training reconstruction errors.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from keras import Input, Model
from keras.layers import LSTM, Dense, RepeatVector, TimeDistributed
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

from src.config import (
    ANOMALY_CONSECUTIVE, ANOMALY_RUL_HORIZON, AE_BATCH_SIZE, AE_CALIB_FRACTION, AE_ENCODING_DIM,
    AE_EPOCHS, HEALTHY_FRACTION, MODELS_DIR, RANDOM_SEED, THRESHOLD_STD_MULT,
)
from src.evaluation.metrics import anomaly_confusion_matrix

logger = logging.getLogger(__name__)

MODEL_PATH = MODELS_DIR / "autoencoder.keras"
THRESHOLD_PATH = MODELS_DIR / "anomaly_threshold.json"


def build_autoencoder(window_size: int, n_features: int, encoding_dim: int = AE_ENCODING_DIM) -> Model:
    """
    Encoder: LSTM compresses the sequence
    Decoder: RepeatVector + LSTM reconstructs it
    Anomaly: high reconstruction error = abnormal sensor behavior
    """
    inputs = Input(shape=(window_size, n_features))

    # Encoder
    encoded = LSTM(64, return_sequences=False)(inputs)
    encoded = Dense(encoding_dim, activation="relu")(encoded)

    # Decoder
    decoded = RepeatVector(window_size)(encoded)
    decoded = LSTM(64, return_sequences=True)(decoded)
    decoded = TimeDistributed(Dense(n_features))(decoded)

    autoencoder = Model(inputs, decoded, name="lstm_autoencoder")
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder


def healthy_mask(meta: pd.DataFrame, fraction: float = HEALTHY_FRACTION) -> np.ndarray:
    """Windows that end within the first `fraction` of their engine's life."""
    return (meta["end_cycle"] <= fraction * meta["life"]).to_numpy()


def degraded_mask(meta: pd.DataFrame, horizon: int = ANOMALY_RUL_HORIZON) -> np.ndarray:
    """Ground truth 'anomalous': the window ends with <= `horizon` cycles left before failure."""
    return (meta["rul_true"] <= horizon).to_numpy()


def first_sustained(flags: np.ndarray, consecutive: int = ANOMALY_CONSECUTIVE) -> Optional[int]:
    """Index where `consecutive` flags in a row first complete (None if never)."""
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= consecutive:
            return i - consecutive + 1
    return None


def split_healthy_by_engine(meta: pd.DataFrame, healthy: np.ndarray,
                            calib_fraction: float = AE_CALIB_FRACTION, seed: int = RANDOM_SEED):
    """Split healthy windows into (autoencoder-fit mask, threshold-calibration mask) BY ENGINE."""
    engines = np.sort(meta["engine_id"].unique())
    rng = np.random.default_rng(seed)
    calib = rng.choice(engines, size=max(1, int(round(len(engines) * calib_fraction))), replace=False)
    is_calib = meta["engine_id"].isin(calib).to_numpy()
    return healthy & ~is_calib, healthy & is_calib


class AnomalyDetector:
    """LSTM-autoencoder anomaly detector with a mean + k*std reconstruction-error threshold."""

    def __init__(self, window_size: int, n_features: int, encoding_dim: int = AE_ENCODING_DIM,
                 std_mult: float = THRESHOLD_STD_MULT):
        self.window_size = window_size
        self.n_features = n_features
        self.std_mult = std_mult
        self.model = build_autoencoder(window_size, n_features, encoding_dim)
        self.threshold: Optional[float] = None
        self.threshold_source: str = "not fitted"
        self.threshold_train_fit: Optional[float] = None   # same rule on the windows the AE was fit on
        self.healthy_error_mean: Optional[float] = None
        self.healthy_error_std: Optional[float] = None

    # ------------------------------------------------------------------ #
    def fit(self, X_healthy: np.ndarray, epochs: int = AE_EPOCHS, batch_size: int = AE_BATCH_SIZE,
            model_path: Path = MODEL_PATH, X_calib: Optional[np.ndarray] = None) -> Dict[str, list]:
        """Train on healthy windows only (input == target), then calibrate the threshold.

        threshold = mean + std_mult * std of the healthy reconstruction error. The autoencoder
        reconstructs windows it was fit on better than unseen ones, so errors measured on the
        fit windows give an optimistic (too low) threshold and many false alarms on new engines.
        When `X_calib` (healthy windows of engines NOT used for fitting) is given the rule is
        applied to those; the fit-window threshold is kept in `threshold_train_fit` for reference."""
        logger.info("Training autoencoder on %d healthy windows (%d params)",
                    len(X_healthy), self.model.count_params())
        history = self.model.fit(
            X_healthy, X_healthy, epochs=epochs, batch_size=batch_size, validation_split=0.1,
            callbacks=[EarlyStopping(patience=6, restore_best_weights=True),
                       ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)],
            verbose=2,
        )
        fit_err = self.reconstruction_errors(X_healthy)
        self.threshold_train_fit = float(fit_err.mean() + self.std_mult * fit_err.std())
        if X_calib is not None and len(X_calib):
            errors, self.threshold_source = self.reconstruction_errors(X_calib), "held-out healthy engines"
        else:
            errors, self.threshold_source = fit_err, "training windows"
        self.healthy_error_mean = float(errors.mean())
        self.healthy_error_std = float(errors.std())
        self.threshold = self.healthy_error_mean + self.std_mult * self.healthy_error_std
        logger.info("Healthy reconstruction error (%s): mean=%.5f std=%.5f -> threshold=%.5f "
                    "(fit-window threshold would be %.5f)", self.threshold_source,
                    self.healthy_error_mean, self.healthy_error_std, self.threshold, self.threshold_train_fit)
        self.save(model_path)
        return history.history

    def reconstruction_errors(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Per-window MSE between input and reconstruction."""
        recon = self.model.predict(X, batch_size=batch_size, verbose=0)
        return np.mean((X - recon) ** 2, axis=(1, 2))

    def flag(self, errors: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("fit() (or load()) must be called before flagging anomalies")
        return errors > self.threshold

    # ------------------------------------------------------------------ #
    def evaluate(self, X: np.ndarray, meta: pd.DataFrame) -> Dict[str, object]:
        """Score held-out engines' windows and summarise how well degradation is detected.

        meta needs columns engine_id, end_cycle, life, rul_true (from create_sequences)."""
        errors = self.reconstruction_errors(X)
        flags = self.flag(errors)
        truth = degraded_mask(meta)
        cm = anomaly_confusion_matrix(truth, flags)

        df = meta.assign(error=errors, flag=flags).sort_values(["engine_id", "end_cycle"])
        lead_times, early_false_alarms, trend = [], 0, []
        for _, g in df.groupby("engine_id"):
            idx = first_sustained(g["flag"].to_numpy())
            if idx is not None:
                rul_at_alarm = float(g["rul_true"].iloc[idx])
                if rul_at_alarm <= ANOMALY_RUL_HORIZON * 3:
                    lead_times.append(rul_at_alarm)
                if g["end_cycle"].iloc[idx] <= HEALTHY_FRACTION * g["life"].iloc[idx]:
                    early_false_alarms += 1
            if len(g) > 2:
                rho = spearmanr(g["end_cycle"], g["error"]).statistic
                if np.isfinite(rho):
                    trend.append(rho)

        n_engines = df["engine_id"].nunique()
        healthy = healthy_mask(meta)
        return {
            "errors": errors, "flags": flags, "truth": truth, "meta": meta,
            "threshold": self.threshold, "confusion": cm,
            "threshold_source": self.threshold_source,
            "threshold_train_fit": self.threshold_train_fit,
            "false_alarm_rate_healthy": float(flags[healthy].mean()) if healthy.any() else float("nan"),
            "rul_horizon": ANOMALY_RUL_HORIZON,
            "n_engines": n_engines,
            "n_alarmed": len(lead_times),
            "median_lead_time": float(np.median(lead_times)) if lead_times else float("nan"),
            "early_false_alarm_engines": early_false_alarms,
            "mean_error_healthy": float(errors[healthy].mean()),
            "mean_error_degraded": float(errors[truth].mean()) if truth.any() else float("nan"),
            "error_trend_corr": float(np.mean(trend)) if trend else float("nan"),
            "healthy_error_mean": self.healthy_error_mean,
            "healthy_error_std": self.healthy_error_std,
        }

    # ------------------------------------------------------------------ #
    def save(self, model_path: Path = MODEL_PATH, threshold_path: Path = THRESHOLD_PATH) -> None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(model_path))
        with open(threshold_path, "w", encoding="utf-8") as fh:
            json.dump({"threshold": self.threshold, "mean": self.healthy_error_mean,
                       "std": self.healthy_error_std, "std_mult": self.std_mult,
                       "source": self.threshold_source,
                       "threshold_train_fit": self.threshold_train_fit}, fh, indent=2)

    @classmethod
    def load(cls, model_path: Path = MODEL_PATH, threshold_path: Path = THRESHOLD_PATH) -> "AnomalyDetector":
        from keras.models import load_model
        model = load_model(str(model_path))
        _, window_size, n_features = model.input_shape
        det = cls.__new__(cls)
        det.window_size, det.n_features, det.model = window_size, n_features, model
        with open(threshold_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        det.threshold, det.std_mult = meta["threshold"], meta["std_mult"]
        det.healthy_error_mean, det.healthy_error_std = meta["mean"], meta["std"]
        det.threshold_source = meta.get("source", "unknown")
        det.threshold_train_fit = meta.get("threshold_train_fit")
        return det
