import logging
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_image_paths(input_dir: Path, sort_by: str = "mtime") -> List[Path]:
    """
    Return a chronologically ordered list of image paths.

    sort_by:
        - "mtime": sort by modified time
        - "name": sort lexicographically by filename
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    candidates: Iterable[Path] = (
        p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    sort_key = (lambda p: p.stat().st_mtime) if sort_by == "mtime" else (lambda p: p.name)
    ordered = sorted(candidates, key=sort_key)

    logging.info("Found %d valid images in %s", len(ordered), input_dir)
    return ordered


def read_image(path: Path):
    """
    Read an image from disk. Returns None when the file cannot be decoded.
    """
    try:
        image = cv2.imread(str(path))
        if image is None:
            logging.warning("OpenCV could not decode image: %s", path)
    except Exception:
        logging.exception("Error reading image %s", path)
        return None
    return image
