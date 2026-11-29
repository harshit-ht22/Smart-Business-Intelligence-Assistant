"""Compact TensorFlow/Keras univariate LSTM model builders and persistence (Phase 10)."""

import os
from pathlib import Path
import random
import tempfile

# Suppress non-error C++ TensorFlow logs and prevent sandbox Matplotlib cache warnings.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache")
)

import keras
import numpy as np
import tensorflow as tf


def set_reproducible_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and TensorFlow random seeds for deterministic CPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_tensorflow_runtime_info() -> dict[str, object]:
    """Return installed TensorFlow/Keras versions and physical device list (CPU-only expected)."""
    devices = [f"{d.device_type}:{d.name}" for d in tf.config.list_physical_devices()]
    return {
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "physical_devices": devices,
    }


def build_lstm_model(
    lookback: int,
    units: int = 8,
    dropout_rate: float = 0.0,
    learning_rate: float = 0.001,
    loss: str = "mse",
    n_features: int = 1,
) -> keras.Model:
    """Build a compact univariate LSTM regressor suited for small monthly series.

    Architecture:
        Input(lookback, n_features) -> LSTM(units) -> [Dropout(dropout_rate)] -> Dense(1)
    """
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback <= 0:
        raise ValueError(f"lookback must be a positive integer, got {lookback!r}.")
    if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
        raise ValueError(f"units must be a positive integer, got {units!r}.")
    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {dropout_rate}.")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")

    layers: list[keras.layers.Layer] = [
        keras.Input(shape=(lookback, n_features), name="sales_history_window"),
        keras.layers.LSTM(units=units, name="lstm_layer"),
    ]
    if dropout_rate > 0.0:
        layers.append(keras.layers.Dropout(rate=dropout_rate, name="dropout_layer"))
    layers.append(keras.layers.Dense(units=1, name="sales_output"))

    model = keras.Sequential(layers, name="compact_sales_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["mae"],
    )
    return model


def count_trainable_parameters(model: keras.Model) -> int:
    """Return total trainable scalar weights of a compiled Keras model."""
    return int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))


def describe_lstm_architecture(model: keras.Model) -> list[dict[str, object]]:
    """Summarize each Keras layer name, class, output shape, and parameter count."""
    summary_rows: list[dict[str, object]] = []
    for layer in model.layers:
        raw_shape = getattr(layer, "output_shape", None)
        if raw_shape is None and hasattr(layer, "output"):
            raw_shape = tuple(layer.output.shape)
        summary_rows.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": list(raw_shape) if isinstance(raw_shape, tuple) else str(raw_shape),
                "param_count": int(layer.count_params()),
            }
        )
    return summary_rows


def save_lstm_model(model: keras.Model, model_path: Path) -> Path:
    """Persist a Keras LSTM model cleanly in native `.keras` format."""
    if model_path.suffix != ".keras":
        raise ValueError(f"LSTM model path must end with '.keras', got {model_path}.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    return model_path


def load_lstm_model(model_path: Path) -> keras.Model:
    """Load a trusted local `.keras` model safely or raise FileNotFoundError."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved LSTM model artifact not found: {model_path}")
    if model_path.suffix != ".keras":
        raise ValueError(f"Refusing to load non-native model format {model_path.suffix!r}.")
    return keras.models.load_model(model_path)
