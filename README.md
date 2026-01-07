# Facial Alignment Timelapse

Python application that detects faces, aligns them to a stable canonical pose, and renders a smooth timelapse video from daily photos.

## Requirements
- Python 3.9+ recommended
- Packages: see `requirements.txt` (uses `dlib-bin`; numpy pinned <2 for compatibility)
- Dlib 68-point landmark weights: `shape_predictor_68_face_landmarks.dat`
  - Download from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 and decompress.

## Install
```bash
python -m venv .venv
.venv\Scripts\activate  # on PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Example Layout
```
project_root/
  daily_photos/
    2024-01-01.jpg
    2024-01-02.jpg
    ...
  shape_predictor_68_face_landmarks.dat
```

## Run
```bash
python main.py daily_photos --predictor-path shape_predictor_68_face_landmarks.dat --aligned-dir aligned_frames --video-output timelapse.mp4 --fps 24 --width 320 --height 320
```
Slideshow speed control:
- Use `--fps` to make the video shorter/faster overall.
- Use `--frames-per-image N` to hold each image for N frames (e.g., `--frames-per-image 5` keeps each photo ~0.2s at 24fps).

### Browser Slideshow (no video file)
Serve a quick web UI that cycles through aligned images:
```bash
python web_slideshow.py --aligned-dir aligned_frames_live --port 8000 --interval-ms 120
```
Then open `http://localhost:8000` to see a fast slideshow (Prev/Next/Play/Pause). Adjust speed with `--interval-ms`.

### Capture via Camera UI
Live capture + immediate alignment (press `C` to capture, `Q` to quit):
```bash
python camera_ui.py --predictor-path shape_predictor_68_face_landmarks.dat --capture-dir daily_photos --aligned-dir aligned_frames_live --width 320 --height 320
```

Key flags:
- `--sort-by mtime|name` controls ordering for reproducibility.
- `--left-eye-x` and `--left-eye-y` set target eye anchor position (0-1).
- `--upsample-times` raises detector resolution for small faces (costs time).
- Omit `--video-output` to skip timelapse creation.

Outputs:
- Aligned frames in `--aligned-dir` with deterministic names (`00000_<orig>.png`).
- `alignment_log.csv` summarizing scores, angles, and failures.
- Optional timelapse video (mp4/avi) assembled from aligned frames.

## Design Notes
- Deterministic: fixed seeds, single-threaded OpenCV, explicit alignment parameters.
- Alignment: uses dlib frontal detector + 68 landmarks, largest face selected by detector score.
- Pose normalization: eyes rotated to horizontal, scaled to fixed inter-ocular distance, translated to a canonical frame for temporal stability.
- Video stability: all frames resized to the same resolution before encoding.
