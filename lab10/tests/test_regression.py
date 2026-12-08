"""Regression test: accuracy on 1000 fixed Fashion-MNIST test images."""

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from lab10.preprocess import MEAN, STD

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "model.onnx"
TEST_DATA_PATH = BASE_DIR / "assets" / "test_1000.npz"

# Lab 8 ONNX model test accuracy is 0.9169; threshold = 0.9169 - 0.02 = 0.8969
LAB8_ACCURACY = 0.9169
ACCURACY_THRESHOLD = float(os.environ.get("LAB10_ACCURACY_THRESHOLD", LAB8_ACCURACY - 0.02))


def test_regression_accuracy_on_1000_images():
    data = np.load(TEST_DATA_PATH)
    images = data["images"].astype(np.float32) / 255.0  # (1000, 28, 28) in [0, 1]
    labels = data["labels"]

    # Standardize and reshape to (1000, 1, 28, 28)
    inputs = ((images - MEAN) / STD)[:, np.newaxis, :, :].astype(np.float32)

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    logits = session.run([output_name], {input_name: inputs})[0]
    preds = np.argmax(logits, axis=1)
    accuracy = float((preds == labels).mean())

    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Regression failed: accuracy {accuracy:.4f} < threshold {ACCURACY_THRESHOLD:.4f}"
    )
