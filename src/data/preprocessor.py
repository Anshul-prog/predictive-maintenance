"""
preprocessor.py — load, clean, normalize, label and window the C-MAPSS data.
"""
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

from src.config import (
    COLUMN_NAMES, CONSTANT_STD_THRESHOLD, MAX_RUL, NEAR_CONSTANT_SENSORS, RANDOM_SEED, RAW_DIR,
    SCALER_PATH, SENSOR_COLUMNS, STEP_SIZE, USEFUL_SENSORS, VAL_FRACTION, WINDOW_SIZE,
)
from src.features.engineer import make_windows, n_windows, pad_to_window

logger = logging.getLogger(__name__)


class CMAPSSPreprocessor:
    """Turns raw C-MAPSS text files into model-ready arrays.

    Typical use::

        pre = CMAPSSPreprocessor(data_dir)
        train, test, rul = pre.load_data("FD001")
        train = pre.compute_rul(train)
        train = pre.drop_constant_sensors(train, fit=True)
        test = pre.drop_constant_sensors(test, fit=False)
        train, test = pre.normalize(train, test)
        X, y = pre.create_sequences(train)
        X_test, y_test = pre.prepare_test_sequences(test, rul)
    """

    def __init__(self, data_dir: Union[str, Path] = RAW_DIR, window_size: int = WINDOW_SIZE,
                 step_size: int = STEP_SIZE, max_rul: int = MAX_RUL,
                 scaler_path: Path = SCALER_PATH):
        self.data_dir = Path(data_dir)
        self.window_size = window_size
        self.step_size = step_size
        self.max_rul = max_rul
        self.scaler_path = Path(scaler_path)

        self.feature_cols: Optional[List[str]] = None   # set by drop_constant_sensors(fit=True)
        self.scaler: Optional[MinMaxScaler] = None      # set by normalize()
        self.test_engine_ids: Optional[np.ndarray] = None  # row order of prepare_test_sequences()

    # ------------------------------------------------------------------ #
    # 4.1 Loading
    # ------------------------------------------------------------------ #
    def _locate(self, filename: str) -> Path:
        direct = self.data_dir / filename
        if direct.exists():
            return direct
        matches = sorted(self.data_dir.rglob(filename))
        if matches:
            return matches[0]
        raise FileNotFoundError(
            f"'{filename}' not found under {self.data_dir}. Download the C-MAPSS files from "
            "https://www.kaggle.com/datasets/behrad3d/nasa-cmaps into data/raw/, or let "
            "src.data.downloader.ensure_dataset() generate the synthetic fallback."
        )

    @staticmethod
    def _read_table(path: Path, names: List[str]) -> pd.DataFrame:
        try:
            # sep=r"\s+" also copes with the trailing space real C-MAPSS rows end with.
            df = pd.read_csv(path, sep=r"\s+", header=None, names=names, engine="python")
        except (pd.errors.ParserError, ValueError) as exc:
            raise ValueError(
                f"Could not parse {path.name} as {len(names)} space-separated columns: {exc}"
            ) from exc
        if df.isna().any().any():
            raise ValueError(f"{path.name} contains missing values — is it the right file?")
        return df

    def load_data(self, subset: str = "FD001") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load train / test / RUL tables for one subset (FD001..FD004)."""
        logger.info("Loading %s from %s", subset, self.data_dir)
        try:
            df_train = self._read_table(self._locate(f"train_{subset}.txt"), COLUMN_NAMES)
            df_test = self._read_table(self._locate(f"test_{subset}.txt"), COLUMN_NAMES)
            df_rul = self._read_table(self._locate(f"RUL_{subset}.txt"), ["RUL"])
        except (FileNotFoundError, ValueError) as exc:
            logger.error("Data loading failed: %s", exc)
            raise
        df_rul.insert(0, "engine_id", np.arange(1, len(df_rul) + 1))   # one row per test engine, in order

        if df_rul["engine_id"].max() != df_test["engine_id"].nunique():
            raise ValueError("RUL file length does not match the number of test engines")
        logger.info("  train: %d rows / %d engines | test: %d rows / %d engines",
                    len(df_train), df_train.engine_id.nunique(),
                    len(df_test), df_test.engine_id.nunique())
        return df_train, df_test, df_rul

    # ------------------------------------------------------------------ #
    # 4.2 RUL labels
    # ------------------------------------------------------------------ #
    def compute_rul(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """Add `life`, `RUL_raw` (max_cycle - cycle) and `RUL` (piecewise-linear, capped at MAX_RUL)."""
        df = df_train.copy()
        df["life"] = df.groupby("engine_id")["cycle"].transform("max")
        df["RUL_raw"] = df["life"] - df["cycle"]
        df["RUL"] = df["RUL_raw"].clip(upper=self.max_rul)
        return df

    # ------------------------------------------------------------------ #
    # 4.3 Sensor selection
    # ------------------------------------------------------------------ #
    def drop_constant_sensors(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Keep only informative sensors.

        fit=True  (training data): drop sensors with std < 0.001 plus the known near-constant
                  ones, keep config.USEFUL_SENSORS, and remember the surviving list.
        fit=False (test data): apply the list learned from training — never re-decided on test.
        """
        if fit:
            std = df[SENSOR_COLUMNS].std()
            constant = sorted(std[std < CONSTANT_STD_THRESHOLD].index, key=SENSOR_COLUMNS.index)
            dropped = sorted(set(constant) | set(NEAR_CONSTANT_SENSORS), key=SENSOR_COLUMNS.index)
            self.feature_cols = [s for s in USEFUL_SENSORS if s not in dropped]
            logger.info("Dropped constant sensors (std < %g): %s", CONSTANT_STD_THRESHOLD,
                        constant or "none")
            logger.info("Dropped known near-constant sensors: %s", NEAR_CONSTANT_SENSORS)
            logger.info("Keeping %d sensors: %s", len(self.feature_cols), self.feature_cols)
        elif self.feature_cols is None:
            raise RuntimeError("Call drop_constant_sensors(train_df, fit=True) first")

        keep_meta = [c for c in ("engine_id", "cycle", "life", "RUL_raw", "RUL") if c in df.columns]
        return df[keep_meta + self.feature_cols].copy()

    # ------------------------------------------------------------------ #
    # 4.4 Normalization
    # ------------------------------------------------------------------ #
    def normalize(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """MinMax-scale to [0, 1]. The scaler is fit on TRAIN only (no leakage) and saved."""
        if self.feature_cols is None:
            raise RuntimeError("Call drop_constant_sensors() before normalize()")
        scaler = MinMaxScaler()
        scaler.fit(df_train[self.feature_cols])          # train statistics only
        train_n, test_n = df_train.copy(), df_test.copy()
        train_n[self.feature_cols] = scaler.transform(df_train[self.feature_cols])
        test_n[self.feature_cols] = scaler.transform(df_test[self.feature_cols])

        self.scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, self.scaler_path)
        self.scaler = scaler
        logger.info("Scaler fit on training data only and saved to %s", self.scaler_path)
        return train_n, test_n

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale another table (e.g. held-out validation engines) with the already-fitted scaler."""
        if self.scaler is None:
            raise RuntimeError("Call normalize() (or load a scaler) before transform()")
        out = df.copy()
        out[self.feature_cols] = self.scaler.transform(df[self.feature_cols])
        return out

    # ------------------------------------------------------------------ #
    # 4.5 Training windows
    # ------------------------------------------------------------------ #
    def create_sequences(self, df: pd.DataFrame, window_size: Optional[int] = None,
                         step_size: Optional[int] = None, return_meta: bool = False):
        """Slide a window over every engine.

        Returns X (n_windows, window_size, n_features) float32 and y (n_windows,) — the
        (clipped) RUL at the last cycle of each window. With return_meta=True a third
        DataFrame (engine_id, end_cycle, life, rul_true) describes every window.

        Memory-friendly: the output arrays are pre-allocated and filled one engine at a
        time, so large subsets (FD002/FD004) never hold two copies of the windows.
        """
        w = window_size or self.window_size
        s = step_size or self.step_size
        if self.feature_cols is None:
            raise RuntimeError("Call drop_constant_sensors() before create_sequences()")
        if "RUL" not in df.columns:
            raise KeyError("'RUL' missing — call compute_rul() first")

        groups = {eid: g.sort_values("cycle") for eid, g in df.groupby("engine_id")}
        counts = {eid: n_windows(len(g), w, s) for eid, g in groups.items()}
        total = sum(counts.values())
        skipped = [eid for eid, c in counts.items() if c == 0]
        if skipped:
            logger.warning("%d engine(s) shorter than window_size=%d skipped: %s",
                           len(skipped), w, skipped[:10])

        X = np.empty((total, w, len(self.feature_cols)), dtype=np.float32)
        y = np.empty(total, dtype=np.float32)
        meta = {k: np.empty(total, dtype=np.int64) for k in ("engine_id", "end_cycle", "life")}
        rul_true = np.empty(total, dtype=np.float32)

        pos = 0
        for eid, g in tqdm(groups.items(), desc="Windowing engines", unit="engine", leave=False):
            c = counts[eid]
            if c == 0:
                continue
            windows = make_windows(g[self.feature_cols].to_numpy(), w, s)
            end_idx = np.arange(c) * s + (w - 1)                # index of each window's last row
            X[pos:pos + c] = windows
            y[pos:pos + c] = g["RUL"].to_numpy()[end_idx]
            meta["engine_id"][pos:pos + c] = eid
            meta["end_cycle"][pos:pos + c] = g["cycle"].to_numpy()[end_idx]
            meta["life"][pos:pos + c] = g["life"].to_numpy()[end_idx] if "life" in g else -1
            rul_true[pos:pos + c] = g["RUL_raw"].to_numpy()[end_idx] if "RUL_raw" in g else np.nan
            pos += c

        logger.info("Created %d windows of shape (%d, %d) from %d engines",
                    total, w, len(self.feature_cols), len(groups) - len(skipped))
        if return_meta:
            meta_df = pd.DataFrame(meta)
            meta_df["rul_true"] = rul_true
            return X, y, meta_df
        return X, y

    # ------------------------------------------------------------------ #
    # 4.6 Test windows
    # ------------------------------------------------------------------ #
    def prepare_test_sequences(self, df_test: pd.DataFrame, df_rul: pd.DataFrame,
                               window_size: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Last `window_size` cycles of each test engine -> (X_test, y_test).

        * Engines with fewer cycles than the window are left-padded by repeating their
          first reading (real FD001 has engines with as few as 31 cycles).
        * y_test is the true RUL from RUL_FDxxx.txt capped at MAX_RUL, i.e. evaluated on
          the same piecewise-linear target the models were trained on.
        * Row order is stored in `self.test_engine_ids`.
        """
        w = window_size or self.window_size
        if self.feature_cols is None:
            raise RuntimeError("Call drop_constant_sensors() before prepare_test_sequences()")
        true_rul = df_rul.set_index("engine_id")["RUL"]

        engine_ids, windows, targets = [], [], []
        for eid, g in tqdm(df_test.groupby("engine_id"), desc="Test windows", unit="engine", leave=False):
            values = g.sort_values("cycle")[self.feature_cols].to_numpy()
            windows.append(pad_to_window(values, w)[-w:])
            targets.append(min(float(true_rul.loc[eid]), self.max_rul))
            engine_ids.append(eid)

        self.test_engine_ids = np.asarray(engine_ids)
        X_test = np.stack(windows).astype(np.float32)
        y_test = np.asarray(targets, dtype=np.float32)
        logger.info("Test windows: %s | target RUL range %.0f–%.0f", X_test.shape,
                    y_test.min(), y_test.max())
        return X_test, y_test

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def split_by_engine(df: pd.DataFrame, val_fraction: float = VAL_FRACTION,
                        seed: int = RANDOM_SEED) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Hold out whole engines for validation.

        Splitting by window would leak: consecutive windows overlap in 29 of 30 cycles,
        so neighbours of a training window would sit in the validation set."""
        ids = np.sort(df["engine_id"].unique())
        rng = np.random.default_rng(seed)
        val_ids = rng.choice(ids, size=max(1, int(round(len(ids) * val_fraction))), replace=False)
        is_val = df["engine_id"].isin(val_ids)
        return df[~is_val].copy(), df[is_val].copy()
