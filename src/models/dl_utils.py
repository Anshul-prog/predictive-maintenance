"""
dl_utils.py — seeding, callbacks and a shared training loop for the Keras models.
(Shared by the LSTM, GRU, Transformer and autoencoder so each model file stays tiny.)
"""
import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # silence TF C++ chatter (e.g. harmless oneDNN notes)

import numpy as np
import tensorflow as tf
import keras
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.config import (
    BATCH_SIZE, EARLY_STOP_PATIENCE, EPOCHS, LR_REDUCE_FACTOR, LR_REDUCE_PATIENCE, MAX_RUL,
    RANDOM_SEED,
)

# TF's python logger repeats "retracing" / deprecation warnings that are irrelevant here.
tf.get_logger().setLevel("ERROR")

logger = logging.getLogger(__name__)


def to_cycles(name: str = "to_cycles") -> keras.layers.Layer:
    """Fixed output scaling (x MAX_RUL).

    RUL targets live on a 0..125 scale. With a plain linear head Adam (step ~ learning rate) needs
    thousands of updates just to reach that magnitude. Putting this fixed layer after the final
    Dense(1) lets the network work at O(1) scale while the saved model still predicts cycles."""
    return keras.layers.Rescaling(scale=float(MAX_RUL), name=name)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    """Seed python, numpy and TensorFlow/Keras for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def get_callbacks(model_path: Path, patience: int = EARLY_STOP_PATIENCE,
                  monitor: str = "val_loss") -> List[keras.callbacks.Callback]:
    """EarlyStopping + ReduceLROnPlateau + ModelCheckpoint (best model on disk)."""
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    return [
        EarlyStopping(monitor=monitor, patience=patience, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor=monitor, factor=LR_REDUCE_FACTOR, patience=LR_REDUCE_PATIENCE,
                          min_lr=1e-6, verbose=1),
        ModelCheckpoint(filepath=str(model_path), monitor=monitor, save_best_only=True, verbose=0),
    ]


def train_model(model: keras.Model, X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray, model_path: Path,
                epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
                name: str = "model") -> Dict[str, List[float]]:
    """Fit with callbacks; the best model by val_loss is saved to `model_path` (.keras).

    Returns the Keras history dict (loss, val_loss, mae, val_mae, lr)."""
    logger.info("Training %s: %d train / %d val windows, up to %d epochs, batch %d (%s params)",
                name, len(X_train), len(X_val), epochs, batch_size, f"{model.count_params():,}")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=get_callbacks(model_path),
        verbose=2,
        shuffle=True,
    )
    best = int(np.argmin(history.history["val_loss"]))
    logger.info("%s finished: %d epochs run, best epoch %d (val_loss=%.4f) -> %s",
                name, len(history.history["loss"]), best + 1,
                history.history["val_loss"][best], model_path)
    return history.history


def load_keras_model(path: Path) -> Optional[keras.Model]:
    """Load a saved .keras model (custom layers are registered when their module is imported)."""
    # Importing registers the custom positional-embedding layer used by the Transformer.
    from src.models import transformer_model  # noqa: F401
    return keras.models.load_model(str(path))
