"""MobileNetV2 with custom classifier head for rat detection."""

import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def create_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Create MobileNetV2 with a custom classifier head."""
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(1280, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all backbone (features) parameters."""
    for param in model.features.parameters():
        param.requires_grad = False


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all backbone (features) parameters."""
    for param in model.features.parameters():
        param.requires_grad = True
