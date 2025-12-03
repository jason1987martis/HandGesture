import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.sequence_models.lstm_classifier import build_lstm_classifier


def load_feature_data(npz_path: str):
    data = np.load(npz_path)
    X, y = data["X"], data["y"]
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Train LSTM sequence classifier on extracted features.")
    parser.add_argument("--data", required=True, help="Path to feature npz produced by build_dataset.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output", default="models/lstm_classifier.h5")
    args = parser.parse_args()

    X, y = load_feature_data(args.data)
    num_classes = int(np.max(y)) + 1
    timesteps, feature_dim = X.shape[1], X.shape[2]
    model = build_lstm_classifier(timesteps=timesteps, feature_dim=feature_dim, num_classes=num_classes)
    model.fit(X, y, epochs=args.epochs, batch_size=args.batch_size, validation_split=0.1, shuffle=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved LSTM model to {args.output}")


if __name__ == "__main__":
    main()
