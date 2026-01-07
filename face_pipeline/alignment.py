import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import dlib
import numpy as np


class AlignmentFailure(Exception):
    """Raised when an image cannot be aligned."""


LEFT_EYE_IDX = list(range(36, 42))
RIGHT_EYE_IDX = list(range(42, 48))


def _shape_to_np(shape: dlib.full_object_detection) -> np.ndarray:
    """Convert a dlib shape object to a (68, 2) numpy array."""
    coords = np.zeros((shape.num_parts, 2), dtype="float32")
    for i in range(shape.num_parts):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords


@dataclass
class AlignmentResult:
    aligned: np.ndarray
    meta: Dict[str, float]


class FaceAligner:
    """
    Align faces based on eye landmarks so that rotation, scale, and position are stable.
    """

    def __init__(
        self,
        predictor_path: Path,
        desired_left_eye: Tuple[float, float] = (0.35, 0.35),
        desired_face_width: int = 256,
        desired_face_height: Optional[int] = None,
        upsample_times: int = 1,
    ):
        if desired_face_height is None:
            desired_face_height = desired_face_width

        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(predictor_path))
        self.desired_left_eye = desired_left_eye
        self.desired_face_width = desired_face_width
        self.desired_face_height = desired_face_height
        self.upsample_times = upsample_times

        # Make OpenCV deterministic and single-threaded for reproducibility.
        try:
            cv2.setNumThreads(1)
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            logging.debug("OpenCV thread configuration skipped", exc_info=True)

    def align(self, image: np.ndarray) -> AlignmentResult:
        if image is None:
            raise AlignmentFailure("Image is empty or unreadable")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        detections, scores, _ = self.detector.run(gray, self.upsample_times, 0)
        if len(detections) == 0:
            raise AlignmentFailure("No faces detected")

        best_idx = int(np.argmax(scores))
        rect = detections[best_idx]
        best_score = scores[best_idx] if scores else 0.0

        shape = self.predictor(gray, rect)
        landmarks = _shape_to_np(shape)

        left_eye_center = landmarks[LEFT_EYE_IDX].mean(axis=0)
        right_eye_center = landmarks[RIGHT_EYE_IDX].mean(axis=0)

        dY = right_eye_center[1] - left_eye_center[1]
        dX = right_eye_center[0] - left_eye_center[0]
        angle = math.degrees(math.atan2(dY, dX))

        desired_right_eye_x = 1.0 - self.desired_left_eye[0]

        dist = math.hypot(dX, dY)
        desired_dist = (desired_right_eye_x - self.desired_left_eye[0]) * self.desired_face_width
        if dist == 0:
            raise AlignmentFailure("Eye distance is zero; landmarks invalid")
        scale = desired_dist / dist

        eyes_center = ((left_eye_center[0] + right_eye_center[0]) * 0.5,
                       (left_eye_center[1] + right_eye_center[1]) * 0.5)
        M = cv2.getRotationMatrix2D(eyes_center, angle, scale)

        tX = self.desired_face_width * 0.5
        tY = self.desired_face_height * self.desired_left_eye[1]
        M[0, 2] += (tX - eyes_center[0])
        M[1, 2] += (tY - eyes_center[1])

        aligned = cv2.warpAffine(
            image,
            M,
            (self.desired_face_width, self.desired_face_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        meta = {
            "score": float(best_score),
            "angle_deg": float(angle),
            "scale": float(scale),
            "face_left": float(rect.left()),
            "face_top": float(rect.top()),
            "face_right": float(rect.right()),
            "face_bottom": float(rect.bottom()),
        }
        return AlignmentResult(aligned=aligned, meta=meta)
