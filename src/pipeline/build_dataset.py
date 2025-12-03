import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.preprocessing.cat_preprocessor import preprocess_full_pipeline
from src.feature_extractors.vgg16_extractor import VGG16Extractor
from src.feature_extractors.resnet_extractor import ResNet18Extractor
from src.feature_extractors.densenet_extractor import DenseNet121Extractor
from src.feature_extractors.nasnet_extractor import NASNetLargeExtractor
from src.feature_extractors.mobilenet_extractor import MobileNetV1Extractor
from src.feature_extractors.inception_extractor import InceptionV3Extractor


EXTRACTOR_MAP = {
    "vgg16": VGG16Extractor,
    "resnet18": ResNet18Extractor,
    "densenet121": DenseNet121Extractor,
    "nasnetlarge": NASNetLargeExtractor,
    "mobilenetv1": MobileNetV1Extractor,
    "inceptionv3": InceptionV3Extractor,
}


def list_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}])


def build_sequences(
    features: List[np.ndarray], sequence_length: int, stride: int
) -> List[np.ndarray]:
    sequences = []
    for start in range(0, len(features) - sequence_length + 1, stride):
        seq = np.stack(features[start : start + sequence_length], axis=0)
        sequences.append(seq)
    return sequences


def create_extractor(name: str):
    key = name.lower()
    if key not in EXTRACTOR_MAP:
        raise ValueError(f"Unknown extractor {name}")
    return EXTRACTOR_MAP[key]()


def build_feature_dataset(
    input_root: str,
    output_npz: str,
    extractor_name: str = "vgg16",
    sequence_length: int = 16,
    stride: int = 2,
    gamma: float = 1.0,
    size: Tuple[int, int] = (256, 256),
    wiener_size: int = 5,
    downsample_factor: int = 2,
) -> Dict:
    """
    Build a dataset of feature sequences from folder structure input_root/class_name/*.png
    Saves compressed npz with arrays X (N, T, D) and y (N,) plus label_map.json alongside.
    """
    input_root = Path(input_root)
    extractor = create_extractor(extractor_name)
    label_dirs = sorted([d for d in input_root.iterdir() if d.is_dir()])
    label_map = {d.name: idx for idx, d in enumerate(label_dirs)}

    X, y = [], []
    for class_dir in label_dirs:
        imgs = list_images(class_dir)
        features: List[np.ndarray] = []
        for img_path in imgs:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            skeleton = preprocess_full_pipeline(
                frame, size=size, wiener_size=wiener_size, downsample_factor=downsample_factor, gamma=gamma
            )
            feat = extractor.extract(skeleton)
            features.append(feat.astype(np.float32))
        sequences = build_sequences(features, sequence_length, stride)
        X.extend(sequences)
        y.extend([label_map[class_dir.name]] * len(sequences))

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.int64)
    Path(output_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, X=X_arr, y=y_arr)
    with open(Path(output_npz).with_suffix(".labels.json"), "w", encoding="utf-8") as f:
        json.dump({v: k for k, v in label_map.items()}, f, indent=2)
    return {"X_shape": X_arr.shape, "y_shape": y_arr.shape, "label_map": label_map}
