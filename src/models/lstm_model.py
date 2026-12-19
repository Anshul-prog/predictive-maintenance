"""
lstm_model.py — stacked LSTM regressor with BatchNorm + dropout.
"""
from pathlib import Path
from typing import Sequence

import tensorflow as tf
from keras import Input
from keras.layers import LSTM, BatchNormalization, Dense, Dropout
from keras.losses import Huber
from keras.models import Sequential

from src.config import (
    BATCH_SIZE, DROPOUT_RATE, EPOCHS, HUBER_DELTA, LEARNING_RATE, LSTM_UNITS, MODELS_DIR,
)
from src.models.dl_utils import to_cycles, train_model

MODEL_PATH = MODELS_DIR / "lstm.keras"


def build_lstm(window_size: int, n_features: int, units: Sequence[int] = LSTM_UNITS,
               dropout: float = DROPOUT_RATE, learning_rate: float = LEARNING_RATE) -> Sequential:
    model = Sequential([
        Input(shape=(window_size, n_features)),
        LSTM(units[0], return_sequences=True),
        BatchNormalization(),
        Dropout(dropout),
        LSTM(units[1], return_sequences=False),
        BatchNormalization(),
        Dropout(dropout),
        Dense(32, activation="relu"),
        Dense(1, activation="linear"),          # RUL is continuous
        to_cycles(),                            # fixed x MAX_RUL so the output is in cycles
    ], name="lstm_rul")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=Huber(delta=HUBER_DELTA),          # robust to outliers vs MSE (see config.HUBER_DELTA)
        metrics=["mae"],
    )
    return model


def train_lstm(X_train, y_train, X_val, y_val, epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
               model_path: Path = MODEL_PATH):
    """Build + train; returns (model, history_dict). Best weights are saved to `model_path`."""
    model = build_lstm(X_train.shape[1], X_train.shape[2])
    history = train_model(model, X_train, y_train, X_val, y_val, model_path,
                          epochs=epochs, batch_size=batch_size, name="LSTM")
    return model, history
