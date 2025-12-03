import argparse
import sys
from pathlib import Path
from typing import Tuple

import cv2
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.preprocessing.cat_preprocessor import preprocess_full_pipeline
from src.feature_extractors.vgg16_extractor import VGG16Extractor
from src.feature_extractors.densenet_extractor import DenseNet121Extractor
from src.feature_extractors.nasnet_extractor import NASNetLargeExtractor
from src.feature_extractors.mobilenet_extractor import MobileNetV1Extractor
from src.feature_extractors.inception_extractor import InceptionV3Extractor


EXTRACTOR_CLASSES = {
    "vgg16": VGG16Extractor,
    "densenet121": DenseNet121Extractor,
    "nasnetlarge": NASNetLargeExtractor,
    "mobilenetv1": MobileNetV1Extractor,
    "inceptionv3": InceptionV3Extractor,
}


def build_classifier(
    extractor_name: str, num_classes: int, input_shape: Tuple[int, int, int]
) -> tf.keras.Model:
    extractor_cls = EXTRACTOR_CLASSES.get(extractor_name.lower())
    if extractor_cls is None:
        raise ValueError(f"Unsupported extractor {extractor_name}")

    base = extractor_cls(input_shape=input_shape).model
    base.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = base(inputs, training=False)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_dataset(
    data_dir: str,
    target_size: Tuple[int, int],
    gamma: float,
    wiener_size: int,
    downsample_factor: int,
    batch_size: int = 8,
    shuffle: bool = True,
):
    image_size = (target_size[1], target_size[0])  # keras expects (height, width)
    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
    )

    def map_fn(images, labels):
        def process_single(img):
            return tf.numpy_function(
                lambda im: cv2.cvtColor(
                    preprocess_full_pipeline(
                        cv2.cvtColor(im.astype("uint8"), cv2.COLOR_RGB2BGR),
                        size=target_size,
                        wiener_size=wiener_size,
                        downsample_factor=downsample_factor,
                        gamma=gamma,
                    ),
                    cv2.COLOR_GRAY2BGR,
                ).astype("float32"),
                [img],
                Tout=tf.float32,
            )

        processed = tf.map_fn(process_single, images, fn_output_signature=tf.float32)
        return processed, labels

    return dataset.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description="Train classifier head on top of TL extractors.")
    parser.add_argument("--data_dir", required=True, help="Root folder with class subfolders.")
    parser.add_argument("--extractor", default="vgg16", choices=list(EXTRACTOR_CLASSES.keys()))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--wiener_size", type=int, default=5)
    parser.add_argument("--downsample_factor", type=int, default=2)
    parser.add_argument("--output", default="models/tl_classifier.h5")
    args = parser.parse_args()

    input_shapes = {
        "vgg16": (224, 224, 3),
        "densenet121": (224, 224, 3),
        "nasnetlarge": (331, 331, 3),
        "mobilenetv1": (224, 224, 3),
        "inceptionv3": (299, 299, 3),
    }
    input_shape = input_shapes[args.extractor]
    target_size = (input_shape[1], input_shape[0])  # width, height for OpenCV pipeline

    ds = build_dataset(
        args.data_dir,
        target_size=target_size,
        gamma=args.gamma,
        wiener_size=args.wiener_size,
        downsample_factor=args.downsample_factor,
        batch_size=args.batch_size,
    )
    class_names = ds.class_names if hasattr(ds, "class_names") else None
    if class_names is None:
        # fallback when class names not present (older tf versions)
        class_names = sorted([p.name for p in Path(args.data_dir).iterdir() if p.is_dir()])

    model = build_classifier(args.extractor, num_classes=len(class_names), input_shape=input_shape)
    model.fit(ds, epochs=args.epochs)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved classifier to {args.output}")


if __name__ == "__main__":
    main()
