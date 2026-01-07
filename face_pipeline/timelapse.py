import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2


def _fourcc_for_path(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix in {".mp4", ".m4v", ".mov"}:
        return cv2.VideoWriter_fourcc(*"mp4v")
    if suffix in {".avi"}:
        return cv2.VideoWriter_fourcc(*"XVID")
    # Default to a broadly supported codec.
    return cv2.VideoWriter_fourcc(*"mp4v")


class VideoAssembler:
    """
    Assemble aligned frames into a stable timelapse video.
    """

    def __init__(
        self,
        fps: float = 24.0,
        output_size: Optional[Tuple[int, int]] = None,
        frames_per_image: int = 1,
    ):
        self.fps = fps
        self.output_size = output_size
        self.frames_per_image = max(1, int(frames_per_image))

    def assemble(self, frames: Sequence[Path], output_path: Path) -> None:
        if not frames:
            raise ValueError("No frames provided for video assembly")

        first_frame = cv2.imread(str(frames[0]))
        if first_frame is None:
            raise ValueError(f"First frame could not be read: {frames[0]}")

        height, width = first_frame.shape[:2]
        if self.output_size:
            width, height = self.output_size

        fourcc = _fourcc_for_path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), fourcc, self.fps, (width, height))

        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {output_path}")

        try:
            for idx, frame_path in enumerate(frames):
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    logging.warning("Skipping unreadable frame: %s", frame_path)
                    continue

                if (frame.shape[1], frame.shape[0]) != (width, height):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

                for _ in range(self.frames_per_image):
                    writer.write(frame)

                if idx % 25 == 0:
                    logging.info("Wrote frame %d / %d", idx + 1, len(frames))
        finally:
            writer.release()
            logging.info("Video written to %s", output_path)
