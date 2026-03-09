"""Tests for dataset transforms."""

import torch
from PIL import Image

from rat_vision.dataset import get_train_transforms, get_val_transforms
from rat_vision.config import IMAGENET_MEAN, IMAGENET_STD


def _make_test_image(size=(300, 400)):
    """Create a synthetic RGB test image."""
    import numpy as np
    arr = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_train_transform_output_shape():
    transform = get_train_transforms(224)
    img = _make_test_image()
    tensor = transform(img)
    assert tensor.shape == (3, 224, 224)


def test_val_transform_output_shape():
    transform = get_val_transforms(224)
    img = _make_test_image()
    tensor = transform(img)
    assert tensor.shape == (3, 224, 224)


def test_transforms_produce_float():
    transform = get_val_transforms(224)
    img = _make_test_image()
    tensor = transform(img)
    assert tensor.dtype == torch.float32


def test_val_transform_deterministic():
    """Val transforms should be deterministic (no random augmentation)."""
    transform = get_val_transforms(224)
    img = _make_test_image((256, 256))
    t1 = transform(img)
    t2 = transform(img)
    assert torch.allclose(t1, t2)
