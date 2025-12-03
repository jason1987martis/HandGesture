import cv2
import numpy as np


def skeletonize_image(image: np.ndarray) -> np.ndarray:
    """
    Morphological thinning skeletonization. Input can be grayscale or BGR.
    Returns single-channel uint8 skeleton.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = binary // 255
    skeleton = np.zeros(binary.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    while True:
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, element)
        temp = cv2.subtract(binary, opened)
        eroded = cv2.erode(binary, element)
        skeleton = cv2.bitwise_or(skeleton, temp)
        binary = eroded.copy()
        if cv2.countNonZero(binary) == 0:
            break

    skeleton = (skeleton * 255).astype(np.uint8) if skeleton.max() <= 1 else skeleton.astype(np.uint8)
    return skeleton


def skeletonize_batch(images):
    for img in images:
        yield skeletonize_image(img)
