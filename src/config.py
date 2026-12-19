"""
config.py — every tunable parameter and every filesystem path in one place.

All paths are `pathlib.Path` objects derived from this file's location, so the
project works from any working directory and on any OS.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # real C-MAPSS .txt files go here
SYNTHETIC_DIR = RAW_DIR / "synthetic"      # fallback generated data (never overwrites real files)
PROCESSED_DIR = DATA_DIR / "processed"     # normalized, windowed numpy arrays

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORT_PATH = RESULTS_DIR / "report.html"
COMPARISON_CSV = RESULTS_DIR / "model_comparison.csv"
LOG_PATH = RESULTS_DIR / "pipeline.log"

SCALER_PATH = MODELS_DIR / "scaler.pkl"
RUN_META_PATH = MODELS_DIR / "run_meta.json"   # which subset/model/features the last run produced

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

KAGGLE_DATASET = "behrad3d/nasa-cmaps"
KAGGLE_URL = "https://www.kaggle.com/datasets/behrad3d/nasa-cmaps"
# Official NASA PHM data-repository mirror (only used when --download is passed).
NASA_DOWNLOAD_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
DATASET_SUBSETS = ["FD001"]  # Can extend to FD001, FD002, FD003, FD004

COLUMN_NAMES = [
    "engine_id", "cycle",
    "op_setting_1", "op_setting_2", "op_setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21",
]
SENSOR_COLUMNS = [c for c in COLUMN_NAMES if c.startswith("sensor_")]

# Sensors to use (some sensors are constant and should be dropped)
# Sensors known to carry signal in FD001: 2,3,4,7,8,9,11,12,13,14,15,17,20,21
USEFUL_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]
# Near-constant in FD001 — always dropped.
NEAR_CONSTANT_SENSORS = [
    "sensor_1", "sensor_5", "sensor_6", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19",
]
CONSTANT_STD_THRESHOLD = 0.001   # sensors with std below this are dropped

# Size of each synthetic subset (mirrors the real C-MAPSS layout).
# n_conditions = number of distinct operating regimes.
SYNTHETIC_SPECS = {
    "FD001": {"n_train": 100, "n_test": 100, "n_conditions": 1},
    "FD002": {"n_train": 260, "n_test": 259, "n_conditions": 6},
    "FD003": {"n_train": 100, "n_test": 100, "n_conditions": 1},
    "FD004": {"n_train": 249, "n_test": 248, "n_conditions": 6},
}
SYNTHETIC_MIN_LIFE = 100
SYNTHETIC_MAX_LIFE = 350

# --------------------------------------------------------------------------- #
# Windowing / targets
# --------------------------------------------------------------------------- #
WINDOW_SIZE = 30              # Sliding window length (cycles)
STEP_SIZE = 1                 # Stride of sliding window
MAX_RUL = 125                 # Clip RUL at 125 (piecewise linear target)
VAL_FRACTION = 0.2            # Share of training *engines* held out for validation

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 0.001
LSTM_UNITS = [128, 64]        # Stack sizes
GRU_UNITS = [128, 64]
TRANSFORMER_HEADS = 4
TRANSFORMER_DIM = 64          # model width (d_model) the sensors are projected to
TRANSFORMER_BLOCKS = 2
DROPOUT_RATE = 0.2
# Keras' default Huber delta (1.0) is ~L1 on a 0-125 cycle scale: it fits the median, which drifts toward
# the capped plateau and made the GRU predict ~8 cycles too much life on average. delta=10 (quadratic for
# errors under 10 cycles, linear beyond) removed that bias and gave the lowest validation RMSE of
# {1, 10, 30} on the GRU (24.8 / 23.6 / 23.7); selected on validation data only, applied to all networks.
HUBER_DELTA = 10.0
RANDOM_SEED = 42

EARLY_STOP_PATIENCE = 10
LR_REDUCE_PATIENCE = 5
LR_REDUCE_FACTOR = 0.5

# --------------------------------------------------------------------------- #
# Baseline (non deep-learning) models
# --------------------------------------------------------------------------- #
RF_PARAMS = {"n_estimators": 200, "max_depth": 15, "random_state": RANDOM_SEED, "n_jobs": -1}
XGB_PARAMS = {
    "n_estimators": 500, "learning_rate": 0.05, "max_depth": 6,
    "subsample": 0.8, "colsample_bytree": 0.8, "random_state": RANDOM_SEED,
}

# --------------------------------------------------------------------------- #
# Anomaly detection (LSTM autoencoder)
# --------------------------------------------------------------------------- #
HEALTHY_FRACTION = 0.4        # first 40% of each engine's life is treated as healthy
THRESHOLD_STD_MULT = 2.0      # threshold = mean + 2 * std of healthy reconstruction error
AE_CALIB_FRACTION = 0.15      # share of training engines held back from AE fitting to calibrate the threshold
AE_ENCODING_DIM = 32
AE_EPOCHS = 30
AE_BATCH_SIZE = 256
ANOMALY_RUL_HORIZON = 50      # ground truth "degraded" = window ends with <= 50 cycles to failure
ANOMALY_CONSECUTIVE = 3       # alarm = this many consecutive flagged windows

# --------------------------------------------------------------------------- #
# Maintenance advice (predict.py)
# --------------------------------------------------------------------------- #
URGENT_RUL = 20               # <= this many cycles left: schedule maintenance now
WARNING_RUL = 50              # <= this many cycles left: plan maintenance soon

# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
PLOT_DPI = 150
PLOT_FIGSIZE = (12, 6)


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, PLOTS_DIR, NOTEBOOKS_DIR):
        d.mkdir(parents=True, exist_ok=True)
