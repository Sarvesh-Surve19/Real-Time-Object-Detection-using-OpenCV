"""Real-time YOLOv8 object detection from a webcam using OpenCV.

Run with:
    python src/realtime_detector.py

Press ``q`` or Escape to close the live window.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 object detection on a live OpenCV camera feed."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Ultralytics model or local weights path (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum detection confidence from 0 to 1 (default: 0.5).",
    )
    parser.add_argument(
        "--width", type=int, default=640, help="Requested camera width (default: 640)."
    )
    parser.add_argument(
        "--height", type=int, default=480, help="Requested camera height (default: 480)."
    )
    parser.add_argument(
        "--save-video",
        type=Path,
        default=None,
        help="Optional path for saving the annotated video.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        raise SystemExit("--confidence must be between 0 and 1")

    model = YOLO(args.model)
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(
            f"Could not open camera {args.camera}. Check camera permissions or use --camera."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    writer = None
    previous_time = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera frame could not be read; stopping safely.")
                break

            results = model.predict(frame, conf=args.confidence, verbose=False)
            annotated = results[0].plot()

            now = time.perf_counter()
            elapsed = max(now - previous_time, 1e-9)
            previous_time = now
            fps = 1.0 / elapsed
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | conf >= {args.confidence:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if args.save_video and writer is None:
                args.save_video.parent.mkdir(parents=True, exist_ok=True)
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(args.save_video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    15.0,
                    (width, height),
                )
            if writer is not None:
                writer.write(annotated)

            cv2.imshow("Real-Time Object Detection", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
