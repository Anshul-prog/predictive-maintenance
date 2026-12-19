"""
downloader.py — locate (or create) the C-MAPSS files for a subset.

Resolution order for `ensure_dataset()`:
  1. Real files already in data/raw/ (also found inside sub-folders, e.g. a
     Kaggle zip extracted to data/raw/CMaps/).
  2. Optional auto-download (only when `try_download=True` / `--download`):
     Kaggle CLI if configured, otherwise the NASA PHM repository zip.
  3. Fallback: a synthetic C-MAPSS-like dataset written to data/raw/synthetic/
     in the exact same text format, so the whole pipeline always runs.
     Synthetic files never overwrite or mix with real ones.
"""
import logging
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import requests

from src.config import (
    KAGGLE_DATASET, KAGGLE_URL, NASA_DOWNLOAD_URL, RANDOM_SEED, RAW_DIR,
    SYNTHETIC_DIR, SYNTHETIC_MAX_LIFE, SYNTHETIC_MIN_LIFE, SYNTHETIC_SPECS,
)

logger = logging.getLogger(__name__)


def _file_names(subset: str) -> Tuple[str, str, str]:
    return f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt"


# --------------------------------------------------------------------------- #
# Locating files
# --------------------------------------------------------------------------- #
def find_dataset(subset: str, search_dir: Path = RAW_DIR) -> Optional[Path]:
    """Return the directory holding train/test/RUL files of `subset`, or None.

    Synthetic data lives in data/raw/synthetic and is excluded here so that
    "real data exists" never gets confused with generated data.
    """
    if not search_dir.exists():
        return None
    train_name, test_name, rul_name = _file_names(subset)
    for train_file in sorted(search_dir.rglob(train_name)):
        if SYNTHETIC_DIR in train_file.parents:
            continue
        folder = train_file.parent
        if (folder / test_name).exists() and (folder / rul_name).exists():
            return folder
    return None


def print_manual_instructions(subset: str) -> None:
    train_name, test_name, rul_name = _file_names(subset)
    logger.warning(
        "\n" + "-" * 70 +
        f"\nReal C-MAPSS files for {subset} were not found in:\n  {RAW_DIR}\n\n"
        "To use the real dataset:\n"
        f"  1. Open {KAGGLE_URL}\n"
        "  2. Download and unzip it\n"
        f"  3. Copy {train_name}, {test_name} and {rul_name}\n"
        f"     (all four subsets are fine) into: {RAW_DIR}\n"
        "  4. Re-run the pipeline.\n\n"
        "Alternatively run with --download to attempt an automatic download.\n"
        "Falling back to a SYNTHETIC C-MAPSS-like dataset so the pipeline can run.\n"
        + "-" * 70
    )


# --------------------------------------------------------------------------- #
# Optional real download
# --------------------------------------------------------------------------- #
def _extract_all(zip_path: Path, out_dir: Path, depth: int = 0) -> None:
    """Extract a zip and any zips nested inside it (NASA ships a zip-in-a-zip)."""
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            # Guard against path traversal ("zip slip").
            target = (out_dir / member).resolve()
            if out_dir.resolve() not in target.parents and target != out_dir.resolve():
                raise ValueError(f"Unsafe path in archive: {member}")
        zf.extractall(out_dir)
    if depth < 2:
        for nested in list(out_dir.rglob("*.zip")):
            if nested != zip_path:
                _extract_all(nested, nested.parent, depth + 1)


def download_real_dataset(dest: Path = RAW_DIR) -> bool:
    """Try Kaggle CLI, then the NASA repository. Returns True if C-MAPSS files appear."""
    dest.mkdir(parents=True, exist_ok=True)

    if shutil.which("kaggle"):
        logger.info("Trying Kaggle CLI download of %s ...", KAGGLE_DATASET)
        try:
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"],
                check=True, capture_output=True, text=True, timeout=600,
            )
            if any(dest.rglob("train_FD001.txt")):
                return True
        except (subprocess.SubprocessError, OSError) as exc:
            logger.warning("Kaggle CLI download failed: %s", exc)
    else:
        logger.info("Kaggle CLI not available (pip install kaggle + API token to enable it).")

    logger.info("Trying NASA PHM repository download ...")
    zip_path = dest / "cmapss_download.zip"
    try:
        with requests.get(NASA_DOWNLOAD_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(zip_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        _extract_all(zip_path, dest)
        return any(dest.rglob("train_FD001.txt"))
    except (requests.RequestException, zipfile.BadZipFile, ValueError, OSError) as exc:
        logger.warning("NASA download failed: %s", exc)
        return False
    finally:
        zip_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Synthetic generator
# --------------------------------------------------------------------------- #
# sensor index -> (healthy baseline, total drift over the engine's life, noise std).
# The signs/magnitudes mimic the real FD001 sensors: sensors 1,5,10,16,18,19 are
# constant, sensor 6 is near-constant, the remaining 14 drift as the engine wears.
_SENSOR_PROFILE = {
    1: (518.67, 0.0, 0.0),     2: (641.8, 2.6, 0.45),     3: (1589.5, 38.0, 5.5),
    4: (1405.0, 52.0, 8.0),    5: (14.62, 0.0, 0.0),      6: (21.60, 0.0, 0.0014),
    7: (554.4, -5.2, 0.85),    8: (2388.05, 0.55, 0.07),  9: (9050.0, 150.0, 22.0),
    10: (1.30, 0.0, 0.0),      11: (46.6, 1.9, 0.27),     12: (522.3, -2.8, 0.7),
    13: (2388.0, 0.55, 0.07),  14: (8130.0, 50.0, 19.0),  15: (8.40, 0.17, 0.037),
    16: (0.03, 0.0, 0.0),      17: (390.0, 7.0, 1.5),     18: (2388.0, 0.0, 0.0),
    19: (100.0, 0.0, 0.0),     20: (39.1, -0.65, 0.18),   21: (23.45, -0.38, 0.10),
}
# (op_setting_1, op_setting_2, op_setting_3) of the six regimes used by FD002/FD004.
_OP_CONDITIONS = np.array([
    [0.0, 0.0, 100.0], [10.0, 0.25, 100.0], [20.0, 0.70, 100.0],
    [25.0, 0.62, 60.0], [35.0, 0.84, 100.0], [42.0, 0.84, 100.0],
])


def _simulate_engine(
    rng: np.random.Generator,
    life: int,
    n_observed: int,
    base: np.ndarray,
    drift: np.ndarray,
    noise: np.ndarray,
    n_conditions: int,
    cond_effect: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one engine for `n_observed` (<= life) cycles.

    Returns (sensors[n,21], op_settings[n,3], cycles[n])."""
    cycles = np.arange(1, n_observed + 1)
    u = cycles / life                                    # life fraction in (0, 1]
    steepness = rng.uniform(2.5, 5.0)                    # engine-specific wear curve
    health_loss = (np.exp(steepness * u) - 1) / (np.exp(steepness) - 1)   # 0 -> 1, accelerating

    severity = rng.normal(1.0, 0.08, size=base.size)     # per-sensor sensitivity of this engine
    offset = rng.normal(0.0, 1.5, size=base.size) * noise  # initial manufacturing wear
    sensors = (
        base + offset
        + health_loss[:, None] * drift * severity
        + rng.normal(0.0, 1.0, size=(n_observed, base.size)) * noise
    )

    if n_conditions > 1:
        cond = rng.integers(0, n_conditions, size=n_observed)
        sensors = sensors + cond_effect[cond]
        op = _OP_CONDITIONS[cond] + rng.normal(0.0, [0.002, 0.0003, 0.0], size=(n_observed, 3))
    else:
        op = np.column_stack([
            rng.normal(0.0, 0.0022, n_observed),
            rng.normal(0.0, 0.0003, n_observed),
            np.full(n_observed, 100.0),
        ])
    return sensors, op, cycles


def _write_split(path: Path, blocks: list) -> None:
    """Write [(engine_id, cycles, op, sensors), ...] in the real space-separated C-MAPSS format."""
    rows = []
    for engine_id, cycles, op, sensors in blocks:
        ids = np.full(len(cycles), engine_id)
        rows.append(np.column_stack([ids, cycles, op, sensors]))
    data = np.vstack(rows)
    fmt = ["%d", "%d", "%.4f", "%.4f", "%.1f"] + ["%.4f"] * 21
    np.savetxt(path, data, fmt=fmt, delimiter=" ")


def generate_synthetic_dataset(subset: str = "FD001", out_dir: Path = SYNTHETIC_DIR,
                               seed: int = RANDOM_SEED) -> Path:
    """Write train_/test_/RUL_<subset>.txt with the same layout as the real data.

    * 21 sensors (14 informative + 7 constant/near-constant, as in FD001)
    * degrading signal: accelerating, engine-specific wear curve + noise
    * 100-350 cycles-to-failure per engine
    * test engines are truncated before failure; RUL_<subset>.txt holds the remainder
    """
    spec = SYNTHETIC_SPECS[subset]
    rng = np.random.default_rng(seed + sum(map(ord, subset)))   # distinct but reproducible per subset
    out_dir.mkdir(parents=True, exist_ok=True)

    base = np.array([_SENSOR_PROFILE[i][0] for i in range(1, 22)])
    drift = np.array([_SENSOR_PROFILE[i][1] for i in range(1, 22)])
    noise = np.array([_SENSOR_PROFILE[i][2] for i in range(1, 22)])
    # Operating regimes shift every sensor by a fixed regime-specific amount.
    cond_effect = rng.normal(0.0, 6.0, size=(max(spec["n_conditions"], 1), 21)) * noise

    def draw_life() -> int:
        return int(np.clip(rng.normal(210, 55), SYNTHETIC_MIN_LIFE, SYNTHETIC_MAX_LIFE))

    train_blocks = []
    for engine_id in range(1, spec["n_train"] + 1):
        life = draw_life()
        sensors, op, cycles = _simulate_engine(rng, life, life, base, drift, noise,
                                               spec["n_conditions"], cond_effect)
        train_blocks.append((engine_id, cycles, op, sensors))

    test_blocks, test_rul = [], []
    for engine_id in range(1, spec["n_test"] + 1):
        life = draw_life()
        cut = int(rng.integers(max(31, int(0.3 * life)), life - 3))   # cycles observed
        sensors, op, cycles = _simulate_engine(rng, life, cut, base, drift, noise,
                                               spec["n_conditions"], cond_effect)
        test_blocks.append((engine_id, cycles, op, sensors))
        test_rul.append(life - cut)

    train_name, test_name, rul_name = _file_names(subset)
    _write_split(out_dir / train_name, train_blocks)
    _write_split(out_dir / test_name, test_blocks)
    np.savetxt(out_dir / rul_name, np.array(test_rul), fmt="%d")
    logger.info("Generated synthetic %s in %s (%d train / %d test engines)",
                subset, out_dir, spec["n_train"], spec["n_test"])
    return out_dir


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def ensure_dataset(subset: str = "FD001", force_synthetic: bool = False,
                   try_download: bool = False) -> Tuple[Path, bool]:
    """Return (directory_with_files, is_synthetic) for `subset`."""
    train_name, test_name, rul_name = _file_names(subset)

    if not force_synthetic:
        folder = find_dataset(subset)
        if folder is None and try_download:
            if download_real_dataset():
                folder = find_dataset(subset)
        if folder is not None:
            logger.info("Using REAL C-MAPSS data for %s from %s", subset, folder)
            return folder, False
        print_manual_instructions(subset)

    synthetic_ready = all((SYNTHETIC_DIR / n).exists() for n in (train_name, test_name, rul_name))
    if not synthetic_ready:
        generate_synthetic_dataset(subset)
    else:
        logger.info("Reusing synthetic %s data in %s", subset, SYNTHETIC_DIR)
    return SYNTHETIC_DIR, True


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Locate or generate C-MAPSS data.")
    ap.add_argument("--subset", default="FD001", choices=list(SYNTHETIC_SPECS))
    ap.add_argument("--download", action="store_true", help="try Kaggle CLI / NASA repository")
    ap.add_argument("--force-synthetic", action="store_true")
    args = ap.parse_args()
    folder, synthetic = ensure_dataset(args.subset, args.force_synthetic, args.download)
    print(f"{args.subset}: {folder} ({'synthetic' if synthetic else 'real'})")
