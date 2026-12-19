"""
predict.py — Single engine RUL prediction
Usage: python predict.py --engine_id 24 --subset FD001
Output: Engine #24 has estimated 18 cycles remaining before maintenance.

Steps: load the best saved model + the training-time scaler, take the engine's most recent
WINDOW_SIZE cycles from the test data, predict, print the maintenance message.
"""
import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np

from src.config import SCALER_PATH, URGENT_RUL, WARNING_RUL, WINDOW_SIZE
from src.data.downloader import ensure_dataset
from src.data.preprocessor import CMAPSSPreprocessor
from src.features.engineer import pad_to_window
from src.inference import ALL_MODELS, format_message, load_model, load_run_meta, predict_rul

logger = logging.getLogger("predict")


def anomaly_note(window: np.ndarray) -> str:
    """Is the engine's latest window flagged by the autoencoder? (best-effort, never fatal)"""
    try:
        from src.models.anomaly_detector import AnomalyDetector
        det = AnomalyDetector.load()
        err = float(det.reconstruction_errors(window[None])[0])
        verdict = "ANOMALOUS — sensor behaviour deviates from healthy" if err > det.threshold else "normal"
        return f"Anomaly check : {verdict} (reconstruction error {err:.5f} vs threshold {det.threshold:.5f})"
    except Exception as exc:                     # noqa: BLE001 - optional extra
        logger.debug("Anomaly check skipped: %s", exc)
        return ""


def run(engine_id: int, subset: str, model_name: str = None) -> int:
    meta = load_run_meta()
    if meta["subset"] != subset:
        print(f"ERROR: the saved models/scaler were trained on {meta['subset']}, not {subset}.\n"
              f"       Run `python main.py --subset {subset}` first (or pass --subset {meta['subset']}).",
              file=sys.stderr)
        return 1
    model_name = model_name or meta["best_model"]
    feature_cols = meta["feature_cols"]
    window = int(meta.get("window_size", WINDOW_SIZE))

    if not SCALER_PATH.exists():
        print(f"ERROR: scaler not found at {SCALER_PATH}. Run `python main.py` first.", file=sys.stderr)
        return 1
    scaler = joblib.load(SCALER_PATH)
    kind, model = load_model(model_name)

    data_dir = Path(meta["data_dir"])
    if not data_dir.exists():
        data_dir, _ = ensure_dataset(subset)
    pre = CMAPSSPreprocessor(data_dir)
    _, test, df_rul = pre.load_data(subset)

    valid_ids = sorted(test["engine_id"].unique())
    if engine_id not in valid_ids:
        print(f"ERROR: engine {engine_id} not found in the {subset} test set "
              f"(valid ids: {valid_ids[0]}–{valid_ids[-1]}).", file=sys.stderr)
        return 1

    g = test[test["engine_id"] == engine_id].sort_values("cycle")
    scaled = scaler.transform(g[feature_cols])                 # same scaler as training — no refit
    x = pad_to_window(scaled, window)[-window:].astype(np.float32)
    rul = float(predict_rul(kind, model, x[None])[0])

    print()
    print(format_message(engine_id, rul))
    print()
    print(f"  Model used    : {model_name}{' (best from last training run)' if model_name == meta['best_model'] else ''}")
    print(f"  Cycles seen   : {len(g)} (prediction uses the last {min(len(g), window)})")
    status = ("URGENT — schedule maintenance now" if rul <= URGENT_RUL
              else "WARNING — plan maintenance soon" if rul <= WARNING_RUL
              else "OK — no maintenance needed yet")
    print(f"  Status        : {status}")
    true_rul = float(df_rul.set_index("engine_id").loc[engine_id, "RUL"])
    print(f"  True RUL      : {true_rul:.0f} cycles (from RUL_{subset}.txt; error {rul - true_rul:+.1f})")
    note = anomaly_note(x)
    if note:
        print(f"  {note}")
    if meta.get("is_synthetic"):
        print("  NOTE          : models were trained on SYNTHETIC data (no real C-MAPSS files found).")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    parser = argparse.ArgumentParser(description="Predict remaining useful life for one engine.")
    parser.add_argument("--engine_id", type=int, required=True, help="engine number in the test set")
    parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--model", choices=ALL_MODELS, default=None,
                        help="model to use (default: the best one from the last training run)")
    args = parser.parse_args()
    try:
        sys.exit(run(args.engine_id, args.subset, args.model))
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
