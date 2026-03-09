#!/usr/bin/env bash
set -euo pipefail

# Train the rat detection model
# Usage: ./scripts/train.sh [additional args...]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=== Rat Vision Training ==="
echo "Data directory: data/"
echo "Output directory: models/"

uv run --extra train python -m rat_vision.train \
    --data-dir data \
    --output-dir models \
    --epochs 30 \
    --batch-size 32 \
    "$@"

echo ""
echo "=== Training complete ==="
echo "Exporting to ONNX..."

uv run --extra train python -m rat_vision.export \
    --checkpoint models/best_model.pt \
    --output models \
    --validate

echo "=== Done! ==="
echo "Model files in models/"
ls -lh models/*.onnx 2>/dev/null || echo "No ONNX files found"
