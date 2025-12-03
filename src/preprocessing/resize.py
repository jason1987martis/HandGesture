import cv2
import numpy as np
from scipy.signal import wiener
from typing import Tuple


def resize_frame(frame: np.ndarray, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def apply_wiener_filter(frame: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Wiener filter per channel; output clipped to uint8.
    """
    if frame.ndim == 3:
        channels = [wiener(frame[..., c], kernel_size) for c in range(frame.shape[2])]
        filtered = np.stack(channels, axis=-1)
    else:
        filtered = wiener(frame, kernel_size)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def downsample_frame(frame: np.ndarray, factor: int = 2) -> np.ndarray:
    if factor <= 1:
        return frame
    h, w = frame.shape[:2]
    return cv2.resize(frame, (w // factor, h // factor), interpolation=cv2.INTER_AREA)


def preprocess_basic(
    frame: np.ndarray,
    size: Tuple[int, int] = (256, 256),
    wiener_size: int = 5,
    downsample_factor: int = 2,
) -> np.ndarray:
    """
    Resize -> Wiener filter -> downsample.
    """
    resized = resize_frame(frame, size)
    filtered = apply_wiener_filter(resized, wiener_size)
    return downsample_frame(filtered, downsample_factor)
