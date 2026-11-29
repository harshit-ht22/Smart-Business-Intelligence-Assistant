"""Compact TensorFlow/Keras 1D-CNN Autoencoder builder and persistence (Phase 11)."""

import os
from pathlib import Path
import random
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache")
)

import keras
import numpy as np
import tensorflow as tf


def set_anomaly_seed(seed: int = 42) -> None:
    """Set deterministic Python, NumPy, and TensorFlow seeds."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_cnn_autoencoder(
    window_size: int = 14,
    filters_1: int = 8,
    filters_2: int = 4,
    kernel_size: int = 3,
    dropout_rate: float = 0.0,
    learning_rate: float = 0.001,
    loss: str = "mse",
    n_features: int = 1,
) -> keras.Model:
    """Build a compact 1D-CNN Autoencoder preserving exact `(window_size, n_features)` shape.

    Uses even `window_size` with `MaxPooling1D(2)` -> bottleneck `(window_size // 2, filters_2)`
    -> `UpSampling1D(2)` -> linear single-channel reconstruction output.
    """
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 4:
        raise ValueError(f"window_size must be an integer >= 4, got {window_size!r}.")
    if window_size % 2 != 0:
        raise ValueError(
            f"window_size={window_size} must be even so MaxPooling1D(2) and UpSampling1D(2) match cleanly."
        )
    if filters_1 <= 0 or filters_2 <= 0:
        raise ValueError("Conv1D filter counts must be positive.")
    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {dropout_rate}.")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")

    inputs = keras.Input(shape=(window_size, n_features), name="daily_window_input")
    x = keras.layers.Conv1D(
        filters=filters_1, kernel_size=kernel_size, activation="relu", padding="same", name="enc_conv1"
    )(inputs)
    x = keras.layers.MaxPooling1D(pool_size=2, padding="same", name="enc_pool")(x)
    encoded = keras.layers.Conv1D(
        filters=filters_2, kernel_size=kernel_size, activation="relu", padding="same", name="bottleneck_conv"
    )(x)
    if dropout_rate > 0.0:
        encoded = keras.layers.Dropout(rate=dropout_rate, name="bottleneck_dropout")(encoded)

    x = keras.layers.UpSampling1D(size=2, name="dec_upsample")(encoded)
    x = keras.layers.Conv1D(
        filters=filters_1, kernel_size=kernel_size, activation="relu", padding="same", name="dec_conv1"
    )(x)
    outputs = keras.layers.Conv1D(
        filters=n_features,
        kernel_size=kernel_size,
        activation="linear",
        padding="same",
        name="reconstruction_output",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="compact_1d_cnn_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["mae"],
    )
    return model


def count_cnn_parameters(model: keras.Model) -> int:
    """Return total trainable parameter count of the compiled autoencoder."""
    return int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))


def describe_cnn_architecture(model: keras.Model) -> list[dict[str, object]]:
    """Summarize layer names, types, output shapes, and parameter counts cleanly."""
    rows: list[dict[str, object]] = []
    for layer in model.layers:
        raw_shape = getattr(layer, "output_shape", None)
        if raw_shape is None and hasattr(layer, "output"):
            raw_shape = tuple(layer.output.shape)
        rows.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": list(raw_shape) if isinstance(raw_shape, tuple) else str(raw_shape),
                "param_count": int(layer.count_params()),
            }
        )
    return rows


def save_cnn_model(model: keras.Model, model_path: Path) -> Path:
    """Persist CNN autoencoder safely in native `.keras` format."""
    if model_path.suffix != ".keras":
        raise ValueError(f"CNN model path must end with '.keras', got {model_path}.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    return model_path


def load_cnn_model(model_path: Path) -> keras.Model:
    """Load a trusted local `.keras` CNN autoencoder or raise FileNotFoundError."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved CNN autoencoder artifact not found: {model_path}")
    if model_path.suffix != ".keras":
        raise ValueError(f"Refusing to load non-native model format {model_path.suffix!r}.")
    return keras.models.load_model(model_path)
