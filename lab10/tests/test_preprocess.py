"""Unit tests for input validation and preprocessing."""

import numpy as np
import pytest

from lab10.preprocess import MEAN, STD, preprocess_image, softmax


def test_preprocess_valid_image():
    # All-zero 28x28 image should map to (0 - MEAN) / STD
    img = np.zeros((28, 28), dtype=np.float32)
    out = preprocess_image(img)
    assert out.shape == (1, 1, 28, 28)
    assert out.dtype == np.float32
    expected = (0.0 - MEAN) / STD
    assert np.allclose(out, expected, atol=1e-5)


def test_preprocess_rejects_wrong_shape():
    with pytest.raises(ValueError, match="Expected image shape"):
        preprocess_image(np.zeros((28, 27)))


def test_preprocess_rejects_1d_input():
    with pytest.raises(ValueError, match="Expected image shape"):
        preprocess_image([0.5] * 784)


def test_preprocess_rejects_negative_values():
    img = np.zeros((28, 28), dtype=np.float32)
    img[0, 0] = -0.1
    with pytest.raises(ValueError, match="Pixel values must be in"):
        preprocess_image(img)


def test_preprocess_rejects_values_above_one():
    img = np.zeros((28, 28), dtype=np.float32)
    img[5, 5] = 1.5
    with pytest.raises(ValueError, match="Pixel values must be in"):
        preprocess_image(img)


def test_preprocess_rejects_nan():
    img = np.zeros((28, 28), dtype=np.float32)
    img[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        preprocess_image(img)


def test_softmax_sums_to_one():
    probs = softmax(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert (probs >= 0.0).all()
