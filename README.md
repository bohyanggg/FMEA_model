# Facial Micro Expression Analysis (FMEA) - Final Year Project

Facial expression recognition using a CNN trained on the FER2013 dataset, with utilities to save model and convert to Core ML model for iOS deployment.

## Repository contents

- `pretrained_model.py` - model definition and conversion script (builds model, loads weights, saves `.h5` and converts to CoreML).
- `facemodel.py` - alternate script for training/inference, but with optimised and self-trained model.
- `*.h5` - Keras model weight files (e.g. `facial_expression_model_weights.h5`, `best_model.h5`, `my_facial_model.h5`).
- `FacialExpressionModel.mlpackage/` - CoreML package for iOS deployment.
- `train/` and `test/` - folders containing training and test images organized by emotion label.

## Prerequisites

- FER2013 dataset
- macOS (required for Core ML conversion or to use the resulting `.mlpackage` on-device).
- pyenv (to download below python version)
- pyenv-virtualenv (installed using homebrew)
- Python 3.9.16

## Installation

Use a virtual environment.

```bash
pyenv install 3.9.16
pyenv local 3.9.16
pyenv virtualenv 3.9.16 fmea
pyenv activate fmea
pyenv local 3.9.16
pip install -r requirements.txt
```

If you prefer, install packages manually:

```bash
pip install tensorflow coremltools pandas numpy scikit-learn
```

See `requirements.txt` for a convenient list of packages.

## Quick start

1. Download FER2013 dataset from https://www.kaggle.com/datasets/msambare/fer2013:

Save the folders test and train into the root folder.

2. Run the script based on either the pretrained model or the selftrained model:

```bash
python pretrained_model.py
```

This script will:
- create/instantiate the model architecture defined in `create_model()`,
- load weights from `facial_expression_model_weights.h5`,
- save a Keras model file `facial_expression_model.h5`,
- convert the `.h5` to Core ML and save `FacialExpressionModel.mlpackage`.

Note: conversion may fail if `coremltools` and `tensorflow` versions are incompatible. If conversion fails, try installing different versions of `coremltools` compatible with your TensorFlow.

## Training (recommended workflow)

This repository includes the model architecture in `pretrained_model.py`. To train a model from your image folders:

1. Prepare data folders (`train/<label>`, `test/<label>`) with grayscale or color images.
2. Preprocess images to 48x48 grayscale and build NumPy arrays. Example preprocessing steps:

- Read each image, convert to grayscale (if colored), resize to 48x48, normalize pixel values to the [0,1] range, and reshape to (48,48,1).
- Build X as shape `(N, 48, 48, 1)` and y as one-hot labels with `tf.keras.utils.to_categorical`.

3. Compile and train:

- Instantiate the model: `model = create_model()`
- Compile with optimizer and loss: `model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])`
- Train: `model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=..., batch_size=...)`

4. Save the best weights during training using `ModelCheckpoint` (e.g. `facial_expression_model_weights.h5`).

A minimal example (outline only) — implement file I/O and batching as needed for large datasets:

- Load and preprocess images into `X_train, X_val, y_train, y_val`.
- Use data augmentation with `tf.keras.preprocessing.image.ImageDataGenerator` if desired.
- Monitor validation accuracy and save best weights.

## Inference

- Load weights into the same architecture: `model = create_model(); model.load_weights('facial_expression_model_weights.h5')`.
- Predict on preprocessed images (shape `(1,48,48,1)`) and decode the softmax probabilities to labels.

## Requirements

See `requirements.txt` for the main Python dependencies used in this project.

## Notes and troubleshooting

- Core ML conversion is sensitive to `tensorflow` and `coremltools` versions. If you encounter conversion errors, try a different `coremltools` release or convert from a SavedModel instead.

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.

## Data and attribution

This project uses the FER2013 dataset (commonly available via Kaggle). If you use or redistribute the FER2013 dataset, follow the dataset provider's terms and include proper attribution.

Source: "FER-2013: Facial Expression Recognition 2013" on Kaggle — https://www.kaggle.com/datasets/msambare/fer2013


