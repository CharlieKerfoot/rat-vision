"""Tests for model creation and backbone freeze/unfreeze."""

import torch

from rat_vision.model import create_model, freeze_backbone, unfreeze_backbone


def test_model_output_shape():
    model = create_model(num_classes=2, pretrained=False)
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    assert out.shape == (4, 2)


def test_model_single_input():
    model = create_model(num_classes=2, pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    assert out.shape == (1, 2)


def test_freeze_backbone():
    model = create_model(num_classes=2, pretrained=False)
    freeze_backbone(model)
    for param in model.features.parameters():
        assert not param.requires_grad
    # Classifier should still be trainable
    for param in model.classifier.parameters():
        assert param.requires_grad


def test_unfreeze_backbone():
    model = create_model(num_classes=2, pretrained=False)
    freeze_backbone(model)
    unfreeze_backbone(model)
    for param in model.features.parameters():
        assert param.requires_grad


def test_forward_pass_no_error():
    model = create_model(num_classes=2, pretrained=False)
    model.eval()
    with torch.no_grad():
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
    assert not torch.isnan(out).any()
