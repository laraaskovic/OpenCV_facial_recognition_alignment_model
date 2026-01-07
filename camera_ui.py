import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from face_pipeline import FaceAligner, AlignmentFailure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple camera UI to capture photos and align faces."
    )
    parser.add_argument("--predictor-path", type=Path, required=True, help="Path to shape_predictor_68_face_landmarks.dat")
    parser.add_argument("--capture-dir", type=Path, default=Path("daily_photos"), help="Directory to save captured originals.")
    parser.add_argument("--aligned-dir", type=Path, default=Path("aligned_frames_live"), help="Directory to save aligned outputs.")
    parser.add_argument("--width", type=int, default=320, help="Aligned output width.")
    parser.add_argument("--height", type=int, default=320, help="Aligned output height.")
    parser.add_argument("--left-eye-x", type=float, default=0.35, help="Relative left-eye X (0-1).")
    parser.add_argument("--left-eye-y", type=float, default=0.35, help="Relative left-eye Y (0-1).")
    parser.add_argument("--upsample-times", type=int, default=1, help="Detector upsample steps.")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera index passed to OpenCV.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging verbosity.")
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s [%(levelname)s] %(message)s")


def draw_ui(frame: np.ndarray, message: str) -> np.ndarray:
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (350, 70), (0, 0, 0), thickness=-1)
    cv2.putText(overlay, "C: capture  Q: quit", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(overlay, message, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return overlay


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)

    aligner = FaceAligner(
        predictor_path=args.predictor_path,
        desired_left_eye=(args.left_eye_x, args.left_eye_y),
        desired_face_width=args.width,
        desired_face_height=args.height,
        upsample_times=args.upsample_times,
    )

    args.capture_dir.mkdir(parents=True, exist_ok=True)
    args.aligned_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        logging.error("Could not open camera index %d", args.camera_index)
        return 1

    message = "Ready"
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logging.warning("Camera frame not received")
                continue

            display = draw_ui(frame, message)
            cv2.imshow("Capture + Align", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                ts = int(time.time())
                raw_path = args.capture_dir / f"{ts}.jpg"
                cv2.imwrite(str(raw_path), frame)
                message = f"Saved {raw_path.name}"
                logging.info("Captured frame to %s", raw_path)

                try:
                    result = aligner.align(frame)
                    aligned_path = args.aligned_dir / f"{ts}_aligned.png"
                    cv2.imwrite(str(aligned_path), result.aligned)
                    message = f"Aligned -> {aligned_path.name}"
                    logging.info("Aligned frame to %s", aligned_path)
                except AlignmentFailure as exc:
                    message = f"Align failed: {exc}"
                    logging.warning("Alignment failed for capture %s: %s", raw_path, exc)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
