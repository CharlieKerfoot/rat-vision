"""Dataset loading and augmentation transforms."""

from pathlib import Path

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from .config import IMAGENET_MEAN, IMAGENET_STD


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def create_dataloaders(
    data_dir: Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Create train and val dataloaders from ImageFolder layout.

    Expects data_dir/{train,val}/{class_name}/ structure.
    Returns (train_loader, val_loader, class_names).
    """
    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"

    train_dataset = datasets.ImageFolder(train_dir, transform=get_train_transforms(image_size))
    val_dataset = datasets.ImageFolder(val_dir, transform=get_val_transforms(image_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    class_names = train_dataset.classes
    return train_loader, val_loader, class_names
