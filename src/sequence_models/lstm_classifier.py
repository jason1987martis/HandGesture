import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, Masking
from typing import Tuple


def build_lstm_classifier(
    timesteps: int,
    feature_dim: int,
    num_classes: int = 10,
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    LSTM(64, return_sequences=True) -> LSTM(128, return_sequences=True) -> LSTM(64)
    -> Dense(64) -> Dense(32) -> Dense(10 softmax)
    """
    model = Sequential(
        [
            Masking(mask_value=0.0, input_shape=(timesteps, feature_dim)),
            LSTM(64, return_sequences=True, activation="relu"),
            Dropout(dropout),
            LSTM(128, return_sequences=True, activation="relu"),
            Dropout(dropout),
            LSTM(64, activation="relu"),
            Dense(64, activation="relu"),
            Dropout(dropout),
            Dense(32, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_model(model: tf.keras.Model, path: str) -> None:
    model.save(path)


def load_model(path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(path)


def summary(model: tf.keras.Model) -> None:
    model.summary()
