"""
metrics.py — RMSE, MAE, the NASA asymmetric score, model comparison, anomaly confusion matrix.
"""
import logging
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def nasa_score(y_true, y_pred) -> float:
    """
    Asymmetric scoring function from NASA PHM 2008 challenge.
    Penalizes LATE predictions (predicting more RUL than actual) MORE than early ones.
    d = predicted_RUL - true_RUL
    if d < 0 (early prediction): score = exp(-d/13) - 1
    if d >= 0 (late prediction): score = exp(d/10) - 1
    Final score = sum of all individual scores (lower is better)
    """
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    scores = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(scores))


def evaluate_all_models(model_predictions_dict: Dict[str, np.ndarray], y_true,
                        verbose: bool = True) -> pd.DataFrame:
    """
    Takes {model_name: y_pred} dict
    Returns DataFrame with RMSE, MAE, NASA Score for each model (sorted best RMSE first)
    Prints a formatted comparison table
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    rows = []
    for name, y_pred in model_predictions_dict.items():
        y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
        if y_pred.shape != y_true.shape:
            raise ValueError(f"{name}: predictions {y_pred.shape} do not match targets {y_true.shape}")
        rows.append({"Model": name, "RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred),
                     "NASA Score": nasa_score(y_true, y_pred)})
    df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

    if verbose:
        width = max(len(n) for n in df["Model"]) + 2
        line = "-" * (width + 44)
        print("\n" + "=" * (width + 44))
        print(f"{'MODEL COMPARISON (test set, lower is better)':^{width + 44}}")
        print("=" * (width + 44))
        print(f"{'Model':<{width}}{'RMSE':>12}{'MAE':>12}{'NASA Score':>16}")
        print(line)
        for i, r in df.iterrows():
            tag = "  <- best" if i == 0 else ""
            print(f"{r['Model']:<{width}}{r['RMSE']:>12.2f}{r['MAE']:>12.2f}{r['NASA Score']:>16.1f}{tag}")
        print(line)
    return df


def anomaly_confusion_matrix(y_true, y_pred) -> Dict[str, object]:
    """Confusion matrix + derived rates for the anomaly detector.

    y_true / y_pred are booleans (True = anomalous / degraded). Returns a dict with the
    2x2 `matrix` ([[TN, FP], [FN, TP]]) and tn, fp, fn, tp, precision, recall, f1,
    false_alarm_rate, accuracy."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "matrix": np.array([[tn, fp], [fn, tp]]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "accuracy": float((tp + tn) / len(y_true)) if len(y_true) else 0.0,
    }
