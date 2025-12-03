import argparse
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.preprocessing.cat_preprocessor import preprocess_full_pipeline
from src.feature_extractors.vgg16_extractor import VGG16Extractor
from src.feature_extractors.resnet_extractor import ResNet18Extractor
from src.feature_extractors.densenet_extractor import DenseNet121Extractor
from src.feature_extractors.nasnet_extractor import NASNetLargeExtractor
from src.feature_extractors.mobilenet_extractor import MobileNetV1Extractor
from src.feature_extractors.inception_extractor import InceptionV3Extractor
from src.utils.visualizations import overlay_skeleton

EXTRACTORS = {
    "vgg16": VGG16Extractor,
    "resnet18": ResNet18Extractor,
    "densenet121": DenseNet121Extractor,
    "nasnetlarge": NASNetLargeExtractor,
    "mobilenetv1": MobileNetV1Extractor,
    "inceptionv3": InceptionV3Extractor,
}


def create_extractor(name: str):
    cls = EXTRACTORS.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown extractor {name}")
    return cls()


def main():
    parser = argparse.ArgumentParser(description="Hand gesture recognition inference pipeline.")
    parser.add_argument("--extractor", default="vgg16", choices=list(EXTRACTORS.keys()))
    parser.add_argument("--lstm_model", required=True, help="Path to trained LSTM model (h5).")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--sequence_length", type=int, default=16)
    parser.add_argument("--camera_index", type=int, default=0)
    parser.add_argument("--wiener_size", type=int, default=5)
    parser.add_argument("--downsample_factor", type=int, default=2)
    parser.add_argument("--resize", type=int, nargs=2, default=[256, 256], help="Width height for resize step.")
    args = parser.parse_args()

    extractor = create_extractor(args.extractor)
    lstm_model = tf.keras.models.load_model(args.lstm_model)
    buffer = deque(maxlen=args.sequence_length)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera_index}")

    label_map_path = Path(args.lstm_model).with_suffix(".labels.json")
    labels = None
    if label_map_path.exists():
        with open(label_map_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        skeleton = preprocess_full_pipeline(
            frame,
            size=(args.resize[0], args.resize[1]),
            wiener_size=args.wiener_size,
            downsample_factor=args.downsample_factor,
            gamma=args.gamma,
        )
        feature = extractor.extract(skeleton).astype(np.float32)
        buffer.append(feature)

        display = overlay_skeleton(frame, skeleton)
        if len(buffer) == args.sequence_length:
            seq = np.expand_dims(np.stack(buffer, axis=0), axis=0)
            preds = lstm_model(seq, training=False).numpy()[0]
            pred_idx = int(np.argmax(preds))
            prob = float(preds[pred_idx])
            if labels:
                # labels saved as str keys when json dumped
                label = labels.get(str(pred_idx), labels.get(pred_idx, str(pred_idx)))
            else:
                label = str(pred_idx)
            cv2.putText(
                display,
                f"{label}: {prob:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Gesture Recognition", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
