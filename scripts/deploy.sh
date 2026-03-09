#!/usr/bin/env bash
set -euo pipefail

# Deploy rat-vision to a Raspberry Pi
# Run this script ON the Pi after copying the ONNX model to it.
# Usage: ./scripts/deploy.sh [model_path]

MODEL_PATH="${1:-models/rat_detector_int8.onnx}"

echo "=== Rat Vision Pi Deployment ==="

# Install system deps
echo "Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv libopencv-dev

# Install uv if not present
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# Install rat-vision with Pi extras
echo "Installing rat-vision..."
uv sync --extra pi

# Ensure model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    echo "Copy your ONNX model to the Pi first."
    exit 1
fi

# Install systemd service
echo "Installing systemd service..."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
sudo cp "$SCRIPT_DIR/rat-vision.service" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable rat-vision

echo ""
echo "=== Deployment complete ==="
echo "Start the service:  sudo systemctl start rat-vision"
echo "View logs:          journalctl -u rat-vision -f"
echo "Stop the service:   sudo systemctl stop rat-vision"
