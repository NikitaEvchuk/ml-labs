"""Simple input validation and preprocessing for 28x28 Fashion-MNIST images."""

import numpy as np

# Fashion-MNIST normalization constants from Lab 8
MEAN = 0.2860
STD = 0.3530
EXPECTED_SHAPE = (28, 28)


def preprocess_image(image) -> np.ndarray:
    """Validate a 28x28 grayscale image in [0.0, 1.0] and prepare it for ONNX."""
    if image is None:
        raise ValueError("Missing 'image' field.")

    # Convert nested list or array to float32
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Input 'image' must be a numeric 28x28 array.") from exc

    # Check exact 2D shape
    if arr.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected image shape {EXPECTED_SHAPE}, got {arr.shape}.")

    # Reject NaN or Inf values
    if not np.isfinite(arr).all():
        raise ValueError("Input image contains NaN or Inf values.")

    # Check normalized pixel range [0.0, 1.0]
    if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise ValueError(
            f"Pixel values must be in [0.0, 1.0], got range [{float(arr.min()):.3f}, {float(arr.max()):.3f}]."
        )

    # Standardize using training mean/std and add batch + channel dims (1, 1, 28, 28)
    standardized = (arr - MEAN) / STD
    return standardized.reshape(1, 1, 28, 28).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert raw model logits into probabilities that sum to 1."""
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)
