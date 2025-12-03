import cv2
import numpy as np
import tensorflow as tf
from typing import Tuple


class InceptionV3Extractor:
    def __init__(self, input_shape: Tuple[int, int, int] = (299, 299, 3)):
        self.input_shape = input_shape
        self.model = tf.keras.applications.InceptionV3(
            weights="imagenet", include_top=False, pooling="avg", input_shape=input_shape
        )

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_shape[1], self.input_shape[0]))
        arr = tf.keras.applications.inception_v3.preprocess_input(resized.astype(np.float32))
        return np.expand_dims(arr, axis=0)

    def extract(self, image: np.ndarray) -> np.ndarray:
        arr = self._prepare(image)
        features = self.model(arr, training=False).numpy()
        return features.squeeze()
