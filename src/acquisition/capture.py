import cv2
import time
from pathlib import Path
from typing import Callable, List, Optional


def capture_frames(
    num_frames: int = 64,
    output_dir: str = "data/raw",
    prefix: str = "frame",
    camera_index: int = 0,
    delay: float = 0.05,
) -> List:
    """
    Capture a fixed number of frames from the webcam and persist them.
    Returns the list of captured frames (BGR).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    frames = []
    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        fname = Path(output_dir) / f"{prefix}_{i:04d}.png"
        cv2.imwrite(str(fname), frame)
        cv2.imshow("capture", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        time.sleep(delay)

    cap.release()
    cv2.destroyAllWindows()
    return frames


def stream_and_process(process_fn: Optional[Callable] = None, camera_index: int = 0) -> None:
    """
    Stream webcam frames and optionally apply a processing function before display.
    process_fn should accept and return a frame.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        display = process_fn(frame) if process_fn else frame
        cv2.imshow("stream", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def capture_sequence_to_mem(
    num_frames: int = 32, camera_index: int = 0, delay: float = 0.02
) -> List:
    """
    Capture frames into memory for downstream processing without saving to disk.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        cv2.imshow("preview", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        time.sleep(delay)

    cap.release()
    cv2.destroyAllWindows()
    return frames
