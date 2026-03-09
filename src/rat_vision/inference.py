"""Real-time inference with OpenCV capture and ONNX Runtime."""

import argparse
import signal
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import IMAGENET_MEAN, IMAGENET_STD, InferenceConfig
from .notify import NotificationThrottler


CLASS_NAMES = ["no_rat", "rat"]


class RatDetector:
    """ONNX-based rat detector."""

    def __init__(self, model_path: Path, num_threads: int = 4) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(str(model_path), opts)
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """BGR frame → normalized CHW float32 tensor with batch dim."""
        img = cv2.resize(frame, (256, 256))
        # Center crop to 224x224
        h, w = img.shape[:2]
        top = (h - 224) // 2
        left = (w - 224) // 2
        img = img[top:top + 224, left:left + 224]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = (img - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
        img = np.transpose(img, (2, 0, 1))  # HWC → CHW
        return np.expand_dims(img, axis=0).astype(np.float32)

    def predict(self, frame: np.ndarray) -> tuple[str, float]:
        """Run inference on a BGR frame. Returns (class_name, confidence)."""
        input_tensor = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: input_tensor})[0][0]
        # Softmax
        exp = np.exp(outputs - np.max(outputs))
        probs = exp / exp.sum()
        class_idx = int(np.argmax(probs))
        return CLASS_NAMES[class_idx], float(probs[class_idx])


def run_camera_loop(config: InferenceConfig) -> None:
    """Main camera capture and detection loop."""
    detector = RatDetector(config.model_path)
    cap = cv2.VideoCapture(config.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print(f"Error: could not open camera {config.camera_id}")
        return

    throttler = None
    if config.notify_topic:
        throttler = NotificationThrottler(config.notify_cooldown)

    if config.save_detections:
        config.detections_dir.mkdir(parents=True, exist_ok=True)

    running = True

    def handle_signal(sig, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    print("Starting detection loop... Press 'q' to quit.")
    prev_time = time.time()

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        class_name, confidence = detector.predict(frame)
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        is_rat = class_name == "rat" and confidence >= config.confidence_threshold

        # Handle detection
        if is_rat:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if config.save_detections:
                save_path = config.detections_dir / f"rat_{timestamp}.jpg"
                cv2.imwrite(str(save_path), frame)
                print(f"Rat detected! Confidence: {confidence:.2f} — saved {save_path}")
            else:
                print(f"Rat detected! Confidence: {confidence:.2f}")

            if throttler and config.notify_topic:
                img_path = None
                if config.save_detections:
                    img_path = config.detections_dir / f"rat_{timestamp}.jpg"
                throttler.maybe_send(
                    config.notify_topic,
                    "Rat Detected!",
                    f"Confidence: {confidence:.2f}",
                    image_path=img_path,
                )

        # Display
        if config.display:
            color = (0, 0, 255) if is_rat else (0, 255, 0)
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), color, 3)
            label = f"{class_name}: {confidence:.2f} | FPS: {fps:.1f}"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("Rat Vision", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if config.display:
        cv2.destroyAllWindows()
    print("Detection loop stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rat detection inference")
    parser.add_argument("--model", type=Path, default="models/rat_detector_int8.onnx")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--save-detections", action="store_true")
    parser.add_argument("--notify-topic", type=str, default=None)
    parser.add_argument("--notify-cooldown", type=int, default=60)
    args = parser.parse_args()

    config = InferenceConfig(
        model_path=args.model,
        camera_id=args.camera,
        confidence_threshold=args.threshold,
        display=not args.no_display,
        save_detections=args.save_detections,
        notify_topic=args.notify_topic,
        notify_cooldown=args.notify_cooldown,
    )
    run_camera_loop(config)


if __name__ == "__main__":
    main()
