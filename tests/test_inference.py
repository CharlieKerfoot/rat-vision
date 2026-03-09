"""Tests for inference pipeline (mocked ONNX session)."""

from unittest.mock import MagicMock, patch

import numpy as np

from rat_vision.inference import RatDetector


class MockSession:
    """Mock ONNX InferenceSession."""

    def __init__(self):
        input_mock = MagicMock()
        input_mock.name = "input"
        self._inputs = [input_mock]

    def get_inputs(self):
        return self._inputs

    def run(self, output_names, feed):
        # Return logits favoring class 1 (rat)
        batch_size = feed["input"].shape[0]
        return [np.array([[0.1, 2.5]] * batch_size, dtype=np.float32)]


@patch("rat_vision.inference.ort.InferenceSession", return_value=MockSession())
def test_preprocess_output_shape(mock_session):
    detector = RatDetector("dummy.onnx")
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = detector.preprocess(frame)
    assert result.shape == (1, 3, 224, 224)
    assert result.dtype == np.float32


@patch("rat_vision.inference.ort.InferenceSession", return_value=MockSession())
def test_predict_returns_class_and_confidence(mock_session):
    detector = RatDetector("dummy.onnx")
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    class_name, confidence = detector.predict(frame)
    assert class_name in ("rat", "no_rat")
    assert 0.0 <= confidence <= 1.0


@patch("rat_vision.inference.ort.InferenceSession", return_value=MockSession())
def test_predict_rat_detection(mock_session):
    """With mock logits [0.1, 2.5], should predict 'rat' with high confidence."""
    detector = RatDetector("dummy.onnx")
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    class_name, confidence = detector.predict(frame)
    assert class_name == "rat"
    assert confidence > 0.8


@patch("rat_vision.inference.ort.InferenceSession", return_value=MockSession())
def test_preprocess_normalization(mock_session):
    """Preprocessed values should be roughly normalized (not 0-255)."""
    detector = RatDetector("dummy.onnx")
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    result = detector.preprocess(frame)
    # After ImageNet normalization, values should be small
    assert np.abs(result).max() < 10.0
