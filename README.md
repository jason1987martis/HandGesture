# Gesture Recognition with CAT Preprocessing

This project implements a full hand-gesture-recognition pipeline built around CAT (Contour Accentuator Technique) preprocessing, skeletonization, transfer-learning feature extractors, and an LSTM sequence classifier.

## Dependencies
Python 3.9+ recommended.
```
pip install opencv-python numpy scipy tensorflow torch torchvision matplotlib
```


### 1) Capture raw data
```
python -m src.acquisition.capture --help
# or import capture_frames() in a notebook to collect frames per class.

or 

Use dataset images
```

### 2) Dataset

We use the CreativeSenz3D dataset for our usecase here. The dataset can be downloaded <a href="https://lttm.dei.unipd.it/downloads/gesture/senz3d/data/senz3d_dataset.zip">here</a>.

### 3) Build feature dataset
Organize data as `data/raw/<class_name>/*.png` (or jpg). Then:
```
python -m src.pipeline.build_dataset \
  --input_root data/raw \
  --output_npz data/features_vgg16.npz \
  --extractor vgg16 \
  --sequence_length 16 \
  --stride 2 \
  --gamma 1.0
```
Outputs `data/features_vgg16.npz` and `data/features_vgg16.labels.json`.

### 4) Train transfer-learning classifier head (optional)
Fine-tune a softmax head over the chosen extractor:
```
python train/train_feature_extractors.py \
  --data_dir data/raw \
  --extractor vgg16 \
  --epochs 5 \
  --gamma 1.0 \
  --output models/tl_classifier.h5
```

### 5) Train LSTM sequence model
```
python train/train_lstm.py \
  --data data/features_vgg16.npz \
  --epochs 10 \
  --batch_size 8 \
  --output models/lstm_classifier.h5
```
Keep the accompanying `*.labels.json` next to the LSTM model for readable labels.

### 6) Run inference
```
python main.py \
  --extractor vgg16 \
  --lstm_model models/lstm_classifier.h5 \
  --gamma 1.0 \
  --sequence_length 16 \
  --camera_index 0
```

## Notes
- Preprocessing chain: resize → Wiener filter → downsample → CAT → skeletonization.
- All feature extractors accept single-channel skeletons; they internally expand to 3 channels.
- Adjust `--gamma`, `--wiener_size`, and `--downsample_factor` if lighting varies.
- Ensure CUDA drivers are available if you want GPU acceleration for TensorFlow or PyTorch.
