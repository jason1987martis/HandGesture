import cv2
import numpy as np
from typing import List


def overlay_skeleton(frame: np.ndarray, skeleton: np.ndarray) -> np.ndarray:
    """
    Overlay skeleton (single channel) in green over the original frame.
    """
    if frame.ndim == 2:
        frame_color = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        frame_color = frame.copy()
    skel_color = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
    skel_mask = skel_color > 0
    frame_color[skel_mask] = (0, 255, 0)
    return frame_color


def tile_images(images: List[np.ndarray], cols: int = 4, pad: int = 4) -> np.ndarray:
    """
    Tile images into a grid for quick visualization.
    """
    if not images:
        return np.array([])
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    grid = np.full((rows * h + pad * (rows - 1), cols * w + pad * (cols - 1), 3), 0, dtype=np.uint8)
    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols
        y = r * (h + pad)
        x = c * (w + pad)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        grid[y : y + h, x : x + w] = img
    return grid
