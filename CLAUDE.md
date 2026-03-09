# Rat Vision

Rat detection system: MobileNetV2 binary classifier (rat / no_rat), trained with PyTorch, deployed on Raspberry Pi via ONNX Runtime.

## Commands
- Install (dev): `uv sync --extra train`
- Install (Pi): `uv sync --extra pi`
- Train: `uv run rat-train --data-dir data --epochs 30`
- Export: `uv run rat-export --checkpoint models/best_model.pt --output models/`
- Infer: `uv run rat-infer --model models/rat_detector_int8.onnx --camera 0`
- Test: `uv run --extra train pytest tests/`

## Structure
- `src/rat_vision/` — all source code
- `scripts/` — data download, training shell script, Pi deployment
- `tests/` — unit tests (model shapes, transforms, inference mock)

## Conventions
- Python 3.10+, type hints on public functions
- Dataclasses for config, argparse for CLI
- ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- Binary classification with 2-class softmax (not sigmoid)
