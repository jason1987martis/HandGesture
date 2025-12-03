import cv2
import numpy as np
from pathlib import Path
from typing import Iterable, Tuple

from src.preprocessing.resize import preprocess_basic
from src.preprocessing.skeletonization import skeletonize_image


def apply_cat(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Contour Accentuator Technique (CAT) exact implementation.
    Returns single-channel uint8 image.
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    blend = cv2.divide(gray, blur, scale=256.0)
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype="uint8")
    out = cv2.LUT(blend, table)
    return out


def process_folder(input_dir: str, output_dir: str, gamma: float = 1.0) -> None:
    """
    Batch-process all images in input_dir with CAT and save as processed_xxx.ext.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    images = sorted([p for p in input_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}])
    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        cat_img = apply_cat(img, gamma)
        out_name = output_path / f"processed_{idx:04d}{img_path.suffix}"
        cv2.imwrite(str(out_name), cat_img)


def preprocess_full_pipeline(
    frame: np.ndarray,
    size: Tuple[int, int] = (256, 256),
    wiener_size: int = 5,
    downsample_factor: int = 2,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Resize -> Wiener -> downsample -> CAT -> skeletonization.
    Returns single-channel skeleton image.
    """
    basic = preprocess_basic(frame, size=size, wiener_size=wiener_size, downsample_factor=downsample_factor)
    cat = apply_cat(basic, gamma=gamma)
    skeleton = skeletonize_image(cat)
    return skeleton


def preprocess_batch(
    frames: Iterable[np.ndarray],
    size: Tuple[int, int] = (256, 256),
    wiener_size: int = 5,
    downsample_factor: int = 2,
    gamma: float = 1.0,
) -> Iterable[np.ndarray]:
    for frame in frames:
        yield preprocess_full_pipeline(frame, size=size, wiener_size=wiener_size, downsample_factor=downsample_factor, gamma=gamma)
