"""
engineer.py — sliding-window feature construction and sensor correlation analysis.
"""
import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Sliding windows
# --------------------------------------------------------------------------- #
def n_windows(n_cycles: int, window_size: int, step_size: int = 1) -> int:
    """How many full windows fit in a series of `n_cycles` readings."""
    if n_cycles < window_size:
        return 0
    return (n_cycles - window_size) // step_size + 1


def make_windows(values: np.ndarray, window_size: int, step_size: int = 1) -> np.ndarray:
    """Cut one engine's (n_cycles, n_features) series into overlapping windows.

    Returns float32 array of shape (n_windows, window_size, n_features); window i
    covers cycles [i*step, i*step + window_size). Empty (0, w, f) if too short.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"values must be 2-D (cycles, features); got shape {values.shape}")
    if values.shape[0] < window_size:
        return np.empty((0, window_size, values.shape[1]), dtype=np.float32)
    view = sliding_window_view(values, window_size, axis=0)       # (n-w+1, F, w)
    return np.ascontiguousarray(view[::step_size].transpose(0, 2, 1))


def pad_to_window(values: np.ndarray, window_size: int) -> np.ndarray:
    """Left-pad a short series by repeating its first reading until it has `window_size` rows."""
    values = np.asarray(values, dtype=np.float32)
    missing = window_size - values.shape[0]
    if missing <= 0:
        return values
    return np.vstack([np.repeat(values[:1], missing, axis=0), values])


# --------------------------------------------------------------------------- #
# Correlation analysis
# --------------------------------------------------------------------------- #
def sensor_correlation(df: pd.DataFrame, sensor_cols: List[str], target: str = "RUL") -> pd.DataFrame:
    """Pearson correlation matrix over the sensors (+ the RUL target when present)."""
    cols = list(sensor_cols) + ([target] if target in df.columns else [])
    return df[cols].corr()


def rul_correlation(df: pd.DataFrame, sensor_cols: List[str], target: str = "RUL") -> pd.Series:
    """Correlation of every sensor with the RUL target, sorted by absolute strength."""
    if target not in df.columns:
        raise KeyError(f"'{target}' column missing — call compute_rul() first")
    corr = df[list(sensor_cols)].corrwith(df[target])
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def highly_correlated_pairs(corr: pd.DataFrame, threshold: float = 0.95) -> List[Tuple[str, str, float]]:
    """Sensor pairs whose |correlation| >= threshold (candidates for redundancy removal)."""
    cols = [c for c in corr.columns if c != "RUL"]
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(corr.loc[a, b]) >= threshold:
                pairs.append((a, b, float(corr.loc[a, b])))
    return sorted(pairs, key=lambda p: -abs(p[2]))


def sensor_trend_strength(df: pd.DataFrame, sensor_cols: List[str]) -> pd.Series:
    """Mean per-engine Spearman correlation between a sensor and the cycle counter.

    Close to +/-1 means the sensor drifts monotonically as the engine wears (good
    degradation indicator); close to 0 means it is mostly noise."""
    result = {}
    for col in sensor_cols:
        per_engine = df.groupby("engine_id").apply(
            lambda g: g[col].corr(g["cycle"], method="spearman"), include_groups=False
        )
        result[col] = per_engine.mean()
    return pd.Series(result).sort_values(key=np.abs, ascending=False)
