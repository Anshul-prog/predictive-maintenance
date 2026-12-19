"""
transformer_model.py — Transformer *encoder* for multivariate time series (regression, no decoder).

Differences from a bare "attention over raw sensors" encoder, both needed for it to work:
  * the 14 sensors are first projected to a model width of TRANSFORMER_DIM (attention heads
    need a reasonably wide embedding; with 14 channels and 4 heads each head would see ~3 dims);
  * a learned positional embedding is added. Without it self-attention + average pooling is
    permutation-invariant, i.e. blind to the *order* of cycles — and RUL is all about the trend.
"""
from pathlib import Path

import keras
from keras import Input, Model
from keras.layers import (
    Dense, Dropout, GlobalAveragePooling1D, LayerNormalization, Layer, MultiHeadAttention,
)

from src.config import (
    BATCH_SIZE, DROPOUT_RATE, EPOCHS, HUBER_DELTA, LEARNING_RATE, MODELS_DIR, TRANSFORMER_BLOCKS,
    TRANSFORMER_DIM, TRANSFORMER_HEADS,
)
from src.models.dl_utils import to_cycles, train_model

MODEL_PATH = MODELS_DIR / "transformer.keras"


@keras.saving.register_keras_serializable(package="predictive_maintenance")
class PositionalEmbedding(Layer):
    """Adds a learned (seq_len, d_model) position table to the input."""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def build(self, input_shape):
        self.pos = self.add_weight(
            name="pos", shape=(self.seq_len, self.d_model), initializer="random_normal", trainable=True
        )

    def call(self, x):
        return x + self.pos

    def get_config(self):
        return {**super().get_config(), "seq_len": self.seq_len, "d_model": self.d_model}


def build_transformer(window_size: int, n_features: int, num_heads: int = TRANSFORMER_HEADS,
                      ff_dim: int = TRANSFORMER_DIM, num_transformer_blocks: int = TRANSFORMER_BLOCKS,
                      dropout: float = DROPOUT_RATE, learning_rate: float = LEARNING_RATE) -> Model:
    d_model = ff_dim
    inputs = Input(shape=(window_size, n_features))
    x = Dense(d_model)(inputs)                       # sensors -> model width
    x = PositionalEmbedding(window_size, d_model)(x)

    for _ in range(num_transformer_blocks):
        # Multi-head self-attention
        attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)(x, x)
        attn_output = Dropout(dropout)(attn_output)
        x = LayerNormalization(epsilon=1e-6)(x + attn_output)      # residual connection

        # Position-wise feed-forward network
        ff_output = Dense(ff_dim * 2, activation="relu")(x)
        ff_output = Dense(d_model)(ff_output)
        ff_output = Dropout(dropout)(ff_output)
        x = LayerNormalization(epsilon=1e-6)(x + ff_output)        # residual connection

    # Global pooling over the time dimension
    x = GlobalAveragePooling1D()(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(dropout)(x)
    outputs = to_cycles()(Dense(1, activation="linear")(x))     # fixed x MAX_RUL -> output in cycles

    model = Model(inputs=inputs, outputs=outputs, name="transformer_rul")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=keras.losses.Huber(delta=HUBER_DELTA), metrics=["mae"])
    return model


def train_transformer(X_train, y_train, X_val, y_val, epochs: int = EPOCHS,
                      batch_size: int = BATCH_SIZE, model_path: Path = MODEL_PATH):
    """Build + train; returns (model, history_dict). Best weights are saved to `model_path`."""
    model = build_transformer(X_train.shape[1], X_train.shape[2])
    history = train_model(model, X_train, y_train, X_val, y_val, model_path,
                          epochs=epochs, batch_size=batch_size, name="Transformer")
    return model, history
