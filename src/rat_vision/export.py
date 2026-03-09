"""Export PyTorch model to ONNX with optional INT8 quantization."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .model import create_model


def export_to_onnx(
    checkpoint_path: Path,
    output_path: Path,
    image_size: int = 224,
    num_classes: int = 2,
) -> Path:
    """Export a saved state_dict to ONNX format."""
    model = create_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy_input = torch.randn(1, 3, image_size, image_size)
    onnx_path = output_path / "rat_detector.onnx"

    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_path),
        opset_version=18,
        input_names=["input"],
        output_names=["output"],
    )
    print(f"Exported ONNX model: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
    return onnx_path


def quantize_int8(onnx_path: Path) -> Path:
    """Apply dynamic INT8 quantization to an ONNX model."""
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from onnxruntime.quantization.shape_inference import quant_pre_process

    # Pre-process with onnxruntime's shape inference (handles new exporter graphs)
    preprocessed_path = onnx_path.parent / "rat_detector_prep.onnx"
    quant_pre_process(str(onnx_path), str(preprocessed_path))

    quantized_path = onnx_path.parent / "rat_detector_int8.onnx"
    quantize_dynamic(
        str(preprocessed_path),
        str(quantized_path),
        weight_type=QuantType.QUInt8,
    )
    preprocessed_path.unlink()
    print(f"Quantized model: {quantized_path} ({quantized_path.stat().st_size / 1e6:.1f} MB)")
    return quantized_path


def validate_onnx(checkpoint_path: Path, onnx_path: Path, image_size: int = 224) -> None:
    """Compare PyTorch and ONNX outputs on the same random input."""
    model = create_model(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()

    test_input = torch.randn(1, 3, image_size, image_size)

    with torch.no_grad():
        pytorch_out = model(test_input).numpy()

    session = ort.InferenceSession(str(onnx_path))
    onnx_out = session.run(None, {"input": test_input.numpy()})[0]

    max_diff = np.max(np.abs(pytorch_out - onnx_out))
    print(f"Max output difference (PyTorch vs ONNX): {max_diff:.6f}")
    assert max_diff < 1e-4, f"Output difference too large: {max_diff}"
    print("Validation passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--output", type=Path, default=Path("models"), help="Output directory")
    parser.add_argument("--no-quantize", action="store_true", help="Skip INT8 quantization")
    parser.add_argument("--validate", action="store_true", help="Validate ONNX vs PyTorch output")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # Load metadata if available
    meta_path = args.checkpoint.parent / "model_metadata.json"
    image_size = 224
    num_classes = 2
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        image_size = meta.get("image_size", 224)
        num_classes = len(meta.get("class_names", ["no_rat", "rat"]))

    onnx_path = export_to_onnx(args.checkpoint, args.output, image_size, num_classes)

    if args.validate:
        validate_onnx(args.checkpoint, onnx_path, image_size)

    if not args.no_quantize:
        quantize_int8(onnx_path)


if __name__ == "__main__":
    main()
