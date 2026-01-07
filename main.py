import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

from face_pipeline import (
    AlignmentFailure,
    FaceAligner,
    VideoAssembler,
    load_image_paths,
    read_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align faces in daily photos and generate a stable timelapse video."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing daily photos.")
    parser.add_argument(
        "--predictor-path",
        type=Path,
        required=True,
        help="Path to dlib's shape predictor weights (e.g., shape_predictor_68_face_landmarks.dat).",
    )
    parser.add_argument(
        "--aligned-dir",
        type=Path,
        default=Path("aligned_frames"),
        help="Directory to write aligned frames.",
    )
    parser.add_argument(
        "--video-output",
        type=Path,
        default=None,
        help="Output path for the generated timelapse video. Omit to skip video creation.",
    )
    parser.add_argument(
        "--sort-by",
        choices=["mtime", "name"],
        default="mtime",
        help="Ordering strategy for input images.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=24.0,
        help="Frames per second for the timelapse video.",
    )
    parser.add_argument(
        "--frames-per-image",
        type=int,
        default=1,
        help="Duplicate each aligned frame this many times in the video (use >1 to slow the slideshow).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=320,
        help="Aligned output width (also used for video unless overridden).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=320,
        help="Aligned output height (also used for video unless overridden).",
    )
    parser.add_argument(
        "--upsample-times",
        type=int,
        default=1,
        help="Number of image pyramid upsample steps for face detection.",
    )
    parser.add_argument(
        "--left-eye-x",
        type=float,
        default=0.35,
        help="Relative horizontal position of the left eye in the output frame (0-1).",
    )
    parser.add_argument(
        "--left-eye-y",
        type=float,
        default=0.35,
        help="Relative vertical position of the eyes in the output frame (0-1).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def align_images(args: argparse.Namespace) -> List[Path]:
    aligner = FaceAligner(
        predictor_path=args.predictor_path,
        desired_left_eye=(args.left_eye_x, args.left_eye_y),
        desired_face_width=args.width,
        desired_face_height=args.height,
        upsample_times=args.upsample_times,
    )

    image_paths = load_image_paths(args.input_dir, sort_by=args.sort_by)
    args.aligned_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.aligned_dir / "alignment_log.csv"

    aligned_paths: List[Path] = []
    with log_path.open("w", newline="") as log_file:
        fieldnames = [
            "source",
            "status",
            "score",
            "angle_deg",
            "scale",
            "message",
        ]
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        writer.writeheader()

        for idx, path in enumerate(image_paths):
            image = read_image(path)
            if image is None:
                writer.writerow(
                    {"source": str(path), "status": "failed", "score": "", "angle_deg": "", "scale": "", "message": "decode_failed"}
                )
                continue

            try:
                result = aligner.align(image)
            except AlignmentFailure as exc:
                logging.warning("Alignment failed for %s: %s", path, exc)
                writer.writerow(
                    {
                        "source": str(path),
                        "status": "failed",
                        "score": "",
                        "angle_deg": "",
                        "scale": "",
                        "message": str(exc),
                    }
                )
                continue

            output_path = args.aligned_dir / f"{idx:05d}_{path.stem}.png"
            cv2.imwrite(str(output_path), result.aligned)
            aligned_paths.append(output_path)

            writer.writerow(
                {
                    "source": str(path),
                    "status": "ok",
                    "score": f"{result.meta['score']:.4f}",
                    "angle_deg": f"{result.meta['angle_deg']:.2f}",
                    "scale": f"{result.meta['scale']:.4f}",
                    "message": "",
                }
            )

            if idx % 10 == 0:
                logging.info(
                    "Aligned %d / %d images; last output %s",
                    idx + 1,
                    len(image_paths),
                    output_path.name,
                )

    logging.info(
        "Alignment completed: %d succeeded, %d failed",
        len(aligned_paths),
        len(image_paths) - len(aligned_paths),
    )
    return aligned_paths


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    np.random.seed(0)

    aligned_paths = align_images(args)

    if aligned_paths and args.video_output:
        assembler = VideoAssembler(
            fps=args.fps,
            output_size=(args.width, args.height),
            frames_per_image=args.frames_per_image,
        )
        assembler.assemble(aligned_paths, args.video_output)
    else:
        logging.info("Skipping video generation (no aligned frames or no output specified).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
