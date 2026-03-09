"""Training loop with two-phase freeze/unfreeze schedule."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .config import TrainConfig
from .dataset import create_dataloaders
from .model import create_model, freeze_backbone, unfreeze_backbone


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> tuple[float, float]:
    """Train for one epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    """Evaluate model. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Evaluating", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def train(config: TrainConfig) -> Path:
    """Full training run. Returns path to best model checkpoint."""
    print(f"Device: {config.device}")
    config.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, class_names = create_dataloaders(
        config.data_dir, config.image_size, config.batch_size
    )
    print(f"Classes: {class_names}")
    print(f"Train: {len(train_loader.dataset)} images, Val: {len(val_loader.dataset)} images")

    model = create_model(num_classes=len(class_names), pretrained=True)
    model = model.to(config.device)
    criterion = nn.CrossEntropyLoss()

    # Phase 1: frozen backbone
    freeze_backbone(model)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)

    best_acc = 0.0
    patience_counter = 0
    best_path = config.output_dir / "best_model.pt"

    for epoch in range(config.epochs):
        # Unfreeze backbone after initial phase
        if epoch == config.freeze_backbone_epochs:
            print(f"\n--- Unfreezing backbone at epoch {epoch} ---")
            unfreeze_backbone(model)
            optimizer = Adam([
                {"params": model.features.parameters(), "lr": config.lr * 0.1},
                {"params": model.classifier.parameters(), "lr": config.lr * 0.5},
            ])
            scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs - epoch)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, config.device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, config.device)
        scheduler.step()

        print(
            f"Epoch {epoch+1}/{config.epochs} — "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
            metadata = {
                "class_names": class_names,
                "image_size": config.image_size,
                "val_accuracy": best_acc,
                "epoch": epoch + 1,
            }
            (config.output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
            print(f"  ✓ Saved best model (val_acc={best_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"Early stopping after {config.patience} epochs without improvement")
                break

    print(f"\nBest validation accuracy: {best_acc:.4f}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train rat detection model")
    parser.add_argument("--data-dir", type=Path, default="data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default="models")
    args = parser.parse_args()

    config = TrainConfig(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        output_dir=args.output_dir,
    )
    train(config)


if __name__ == "__main__":
    main()
