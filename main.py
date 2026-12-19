"""
main.py — Full pipeline orchestrator
Run: python main.py --subset FD001

Options:
  --epochs N          cap training epochs (default: config.EPOCHS; early stopping still applies)
  --download          try to download the real dataset (Kaggle CLI / NASA repository)
  --force-synthetic   ignore real files in data/raw/ and use the synthetic generator

GPU note: TensorFlow auto-detects a GPU. Native Windows builds of TensorFlow >= 2.11 are
CPU-only; for GPU training on Windows use WSL2 or a Linux machine. The CPU is fast enough
for FD001 (a few minutes end to end).
"""
import argparse
import logging
import sys
import time
from typing import Dict

import numpy as np

from src.config import (
    AE_EPOCHS, COMPARISON_CSV, EPOCHS, HEALTHY_FRACTION, LOG_PATH, MAX_RUL, PLOTS_DIR, PROCESSED_DIR,
    RANDOM_SEED, REPORT_PATH, SCALER_PATH, STEP_SIZE, WINDOW_SIZE, ensure_dirs,
)
from src.data.downloader import ensure_dataset
from src.data.preprocessor import CMAPSSPreprocessor
from src.evaluation.metrics import evaluate_all_models
from src.features.engineer import highly_correlated_pairs, rul_correlation, sensor_correlation
from src.inference import KERAS_FILES, SKLEARN_FILES, format_message, save_run_meta
from src.models.anomaly_detector import AnomalyDetector, healthy_mask, split_healthy_by_engine
from src.models.baseline import BaselineModels
from src.models.dl_utils import set_seeds
from src.models.gru_model import train_gru
from src.models.lstm_model import train_lstm
from src.models.transformer_model import train_transformer
from src.visualization.plots import PlotData, generate_all_plots
from src.visualization.report import build_report

logger = logging.getLogger("pipeline")


def setup_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")],
        force=True,
    )
    for noisy in ("matplotlib", "PIL", "absl", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def step(n: int, total: int, title: str) -> float:
    print(f"\n[{n}/{total}] {title}")
    logger.info("--- step %d/%d: %s", n, total, title)
    return time.time()


def done(t0: float) -> None:
    logger.info("    done in %.1fs", time.time() - t0)


def main(subset: str = "FD001", epochs: int = EPOCHS, force_synthetic: bool = False,
         download: bool = False) -> None:
    setup_logging()
    ensure_dirs()
    set_seeds(RANDOM_SEED)
    import tensorflow as tf

    print("=" * 60)
    print("  PREDICTIVE MAINTENANCE — NASA C-MAPSS")
    print(f"  Subset: {subset}")
    print("=" * 60)
    gpus = tf.config.list_physical_devices("GPU")
    logger.info("TensorFlow %s | GPU devices: %s", tf.__version__, [g.name for g in gpus] or "none (training on CPU)")
    total_start = time.time()
    n_steps = 7

    # ------------------------------------------------------------------ #
    t0 = step(1, n_steps, "Loading and preprocessing data...")
    data_dir, is_synthetic = ensure_dataset(subset, force_synthetic=force_synthetic, try_download=download)
    pre = CMAPSSPreprocessor(data_dir)
    train_raw, test_raw, df_rul = pre.load_data(subset)
    train = pre.compute_rul(train_raw)                         # piecewise-linear RUL, capped at MAX_RUL
    train = pre.drop_constant_sensors(train, fit=True)
    test = pre.drop_constant_sensors(test_raw, fit=False)
    feature_cols = list(pre.feature_cols)

    # Hold out whole engines for validation BEFORE fitting the scaler, so the scaler (like the
    # models) sees training engines only.
    train_split, val_split = pre.split_by_engine(train)
    train_n, test_n = pre.normalize(train_split, test)         # scaler fit on train split only
    val_n = pre.transform(val_split)
    logger.info("Engines: %d train / %d validation / %d test",
                train_split.engine_id.nunique(), val_split.engine_id.nunique(), test.engine_id.nunique())

    corr = sensor_correlation(train, feature_cols)
    logger.info("Sensors most correlated with RUL: %s",
                ", ".join(f"{k} ({v:+.2f})" for k, v in rul_correlation(train, feature_cols).head(5).items()))
    redundant = highly_correlated_pairs(corr, 0.95)
    if redundant:
        logger.info("Highly redundant sensor pairs (|r| >= 0.95): %s",
                    ", ".join(f"{a}/{b}" for a, b, _ in redundant[:6]))
    done(t0)

    # ------------------------------------------------------------------ #
    t0 = step(2, n_steps, "Creating sliding window sequences...")
    X_tr, y_tr, meta_tr = pre.create_sequences(train_n, WINDOW_SIZE, STEP_SIZE, return_meta=True)
    X_val, y_val, meta_val = pre.create_sequences(val_n, WINDOW_SIZE, STEP_SIZE, return_meta=True)
    X_test, y_test = pre.prepare_test_sequences(test_n, df_rul, WINDOW_SIZE)
    np.savez_compressed(PROCESSED_DIR / f"{subset}_windows.npz", X_train=X_tr, y_train=y_tr,
                        X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test,
                        test_engine_ids=pre.test_engine_ids, feature_cols=np.array(feature_cols))
    logger.info("Saved windowed arrays to %s", PROCESSED_DIR / f"{subset}_windows.npz")
    done(t0)

    # ------------------------------------------------------------------ #
    t0 = step(3, n_steps, "Training baseline models...")
    baselines = BaselineModels().fit_all(X_tr, y_tr, feature_names=feature_cols)
    predictions: Dict[str, np.ndarray] = baselines.predict_all(X_test)
    done(t0)

    # ------------------------------------------------------------------ #
    histories: Dict[str, dict] = {}
    for name, trainer in (("LSTM", train_lstm), ("GRU", train_gru), ("Transformer", train_transformer)):
        t0 = step(4, n_steps, f"Training {name}...")
        set_seeds(RANDOM_SEED)                                 # same seed for every network
        model, history = trainer(X_tr, y_tr, X_val, y_val, epochs=epochs)
        histories[name] = history
        predictions[name] = model.predict(X_test, verbose=0).ravel()
        done(t0)

    # ------------------------------------------------------------------ #
    t0 = step(5, n_steps, "Evaluating all models...")
    predictions = {k: np.clip(v, 0, MAX_RUL) for k, v in predictions.items()}
    results = evaluate_all_models(predictions, y_test)
    best_model = str(results.iloc[0]["Model"])
    results.to_csv(COMPARISON_CSV, index=False)
    best_path = KERAS_FILES.get(best_model) or SKLEARN_FILES[best_model]
    save_run_meta({
        "subset": subset, "is_synthetic": is_synthetic, "data_dir": str(data_dir),
        "best_model": best_model, "best_model_file": best_path.name,
        "window_size": WINDOW_SIZE, "max_rul": MAX_RUL, "feature_cols": feature_cols,
        "scaler_file": SCALER_PATH.name,
    })
    logger.info("Best model: %s (RMSE %.2f) -> results saved to %s", best_model,
                results.iloc[0]["RMSE"], COMPARISON_CSV)
    done(t0)

    # ------------------------------------------------------------------ #
    t0 = step(6, n_steps, "Running anomaly detection...")
    healthy = healthy_mask(meta_tr, HEALTHY_FRACTION)
    fit_mask, calib_mask = split_healthy_by_engine(meta_tr, healthy)
    logger.info("Healthy windows (first %d%% of life): %d of %d -> %d to fit the autoencoder, %d from "
                "held-out engines to calibrate the threshold", int(HEALTHY_FRACTION * 100), healthy.sum(),
                len(healthy), fit_mask.sum(), calib_mask.sum())
    set_seeds(RANDOM_SEED)
    detector = AnomalyDetector(WINDOW_SIZE, len(feature_cols))
    detector.fit(X_tr[fit_mask], epochs=min(AE_EPOCHS, epochs), X_calib=X_tr[calib_mask])
    anomaly = detector.evaluate(X_val, meta_val)
    cm = anomaly["confusion"]
    logger.info("Anomaly detection on %d held-out engines: precision %.2f, recall %.2f, F1 %.2f, "
                "false-alarm rate %.1f%% (%.1f%% inside the healthy phase)", anomaly["n_engines"],
                cm["precision"], cm["recall"], cm["f1"], 100 * cm["false_alarm_rate"],
                100 * anomaly["false_alarm_rate_healthy"])
    logger.info("Median warning lead time: %.0f cycles | error healthy -> degraded: %.5f -> %.5f "
                "| mean error-vs-age Spearman rho: %.2f", anomaly["median_lead_time"],
                anomaly["mean_error_healthy"], anomaly["mean_error_degraded"], anomaly["error_trend_corr"])
    done(t0)

    # ------------------------------------------------------------------ #
    t0 = step(7, n_steps, "Generating plots and HTML report...")
    plot_data = PlotData(
        df_train=train, feature_cols=feature_cols, corr=corr, results=results, y_test=y_test,
        predictions=predictions, best_model=best_model, histories=histories, anomaly=anomaly,
        importance=baselines.feature_importance("XGBoost"), window_size=WINDOW_SIZE, step_size=STEP_SIZE,
        example_engine=int(train.engine_id.min()),
    )
    plot_paths = generate_all_plots(plot_data, PLOTS_DIR)
    dataset_info = {
        "Subset": subset,
        "Data source": "SYNTHETIC C-MAPSS-like data (fallback)" if is_synthetic else "NASA C-MAPSS (real)",
        "Training engines": f"{train.engine_id.nunique()} ({train_split.engine_id.nunique()} train + "
                            f"{val_split.engine_id.nunique()} validation)",
        "Test engines": test.engine_id.nunique(),
        "Training rows (cycles)": f"{len(train):,}",
        "Windows": f"{len(X_tr):,} train · {len(X_val):,} validation · {len(X_test)} test",
        "Sensors used": f"{len(feature_cols)}: " + ", ".join(c.replace("sensor_", "s") for c in feature_cols),
        "Window / stride": f"{WINDOW_SIZE} cycles / {STEP_SIZE}",
        "RUL cap (piecewise-linear)": MAX_RUL,
        "Random seed": RANDOM_SEED,
    }
    report = build_report(subset, is_synthetic, dataset_info, results, best_model, y_test, predictions,
                          anomaly, plot_paths, REPORT_PATH)
    done(t0)

    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(f"  Maintenance priorities ({best_model}, test engines with least life left)")
    print("=" * 60)
    best_pred = predictions[best_model]
    for idx in np.argsort(best_pred)[:5]:
        print("  " + format_message(int(pre.test_engine_ids[idx]), best_pred[idx]))

    print(f"\n✅ Pipeline complete in {(time.time() - total_start) / 60:.1f} min. See results/ directory.")
    print(f"   Report : {report}")
    print(f"   Plots  : {PLOTS_DIR}")
    print(f"   Predict: python predict.py --engine_id 1 --subset {subset}")
    if is_synthetic:
        print("   NOTE   : synthetic data was used (no real C-MAPSS files in data/raw/).")


if __name__ == "__main__":
    # Windows consoles default to a legacy code page that cannot print ✅ / —.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Predictive maintenance pipeline (NASA C-MAPSS)")
    parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="max training epochs per network")
    parser.add_argument("--download", action="store_true", help="try to download the real dataset")
    parser.add_argument("--force-synthetic", action="store_true", help="use synthetic data even if real files exist")
    args = parser.parse_args()
    main(args.subset, args.epochs, args.force_synthetic, args.download)
