"""Configuration dataclasses for training and inference."""

from dataclasses import dataclass, field
from pathlib import Path

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_device() -> str:
    """Pick best available device: cuda > mps > cpu."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class TrainConfig:
    data_dir: Path = Path("data")
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-3
    freeze_backbone_epochs: int = 5
    device: str = "auto"
    output_dir: Path = Path("models")
    patience: int = 7

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)
        if self.device == "auto":
            self.device = resolve_device()


@dataclass
class InferenceConfig:
    model_path: Path = Path("models/rat_detector_int8.onnx")
    camera_id: int = 0
    confidence_threshold: float = 0.7
    display: bool = True
    save_detections: bool = False
    detections_dir: Path = Path("detections")
    notify_topic: str | None = None
    notify_cooldown: int = 60

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)
        self.detections_dir = Path(self.detections_dir)
