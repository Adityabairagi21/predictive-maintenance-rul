"""Model builders for the four regressors (two tree ensembles, two recurrent networks).

TensorFlow is imported lazily so that tree-only code paths (and tests) stay fast.
"""
from __future__ import annotations

import os
import random

import numpy as np

import config as C

# Neural targets are uncapped RUL in cycles divided by TARGET_SCALE. The Huber delta is set so that
# the loss switches from quadratic to linear at HUBER_DELTA_CYCLES of error in the original units.
TARGET_SCALE = 100.0
HUBER_DELTA_CYCLES = 10.0


def set_seeds(seed: int = C.SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()
    except ImportError:  # tree-only environment
        pass


def build_random_forest(seed: int = C.SEED, **params):
    from sklearn.ensemble import RandomForestRegressor
    defaults = dict(n_estimators=300, max_depth=None, min_samples_leaf=5, max_features=0.5, n_jobs=-1)
    defaults.update(params)
    return RandomForestRegressor(random_state=seed, **defaults)


def build_xgboost(seed: int = C.SEED, **params):
    from xgboost import XGBRegressor
    defaults = dict(n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=5, reg_lambda=1.0, objective="reg:squarederror", tree_method="hist",
                    n_jobs=-1, early_stopping_rounds=50, eval_metric="rmse")
    defaults.update(params)
    return XGBRegressor(random_state=seed, **defaults)


def _compile(model, learning_rate: float):
    import tensorflow as tf
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=tf.keras.losses.Huber(delta=HUBER_DELTA_CYCLES / TARGET_SCALE),
                  metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")])
    return model


def build_cnn_lstm(window_length: int, n_features: int, filters: int = 32, kernel_size: int = 3,
                   lstm_units: int = 64, dropout: float = 0.3, dense_units: int = 32,
                   learning_rate: float = 1e-3):
    """Conv1D -> LSTM -> Dropout -> Dense -> linear output."""
    import tensorflow as tf
    from tensorflow.keras import layers
    model = tf.keras.Sequential([
        layers.Input(shape=(window_length, n_features)),
        layers.Conv1D(filters, kernel_size, padding="causal", activation="relu", name="conv1d"),
        layers.LSTM(lstm_units, name="lstm"),
        layers.Dropout(dropout, name="dropout"),
        layers.Dense(dense_units, activation="relu", name="dense"),
        layers.Dense(1, activation="linear", name="rul_output"),
    ], name="cnn_lstm")
    return _compile(model, learning_rate)


def build_gru(window_length: int, n_features: int, gru_units: int = 64, dropout: float = 0.3,
              dense_units: int = 32, learning_rate: float = 1e-3):
    """GRU -> Dropout -> Dense -> linear output."""
    import tensorflow as tf
    from tensorflow.keras import layers
    model = tf.keras.Sequential([
        layers.Input(shape=(window_length, n_features)),
        layers.GRU(gru_units, name="gru"),
        layers.Dropout(dropout, name="dropout"),
        layers.Dense(dense_units, activation="relu", name="dense"),
        layers.Dense(1, activation="linear", name="rul_output"),
    ], name="gru")
    return _compile(model, learning_rate)


def train_neural(model, X_train, y_train, X_val, y_val, checkpoint_path, epochs: int = 100,
                 batch_size: int = 256, patience: int = 12, verbose: int = 0):
    """Fit with early stopping on validation loss and keep the best checkpoint on disk."""
    import tensorflow as tf
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(X_train, y_train / TARGET_SCALE, validation_data=(X_val, y_val / TARGET_SCALE),
                        epochs=epochs, batch_size=batch_size, shuffle=True, callbacks=callbacks, verbose=verbose)
    best = tf.keras.models.load_model(str(checkpoint_path))
    return best, history.history


def predict_neural(model, X, batch_size: int = 1024) -> np.ndarray:
    """Raw (unclipped) predictions in cycles."""
    return model.predict(X, batch_size=batch_size, verbose=0).reshape(-1) * TARGET_SCALE
