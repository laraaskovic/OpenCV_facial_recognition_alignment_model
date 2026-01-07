import argparse
import json
import logging
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

from face_pipeline.ingestion import SUPPORTED_EXTENSIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a quick web slideshow of aligned frames.")
    parser.add_argument(
        "--aligned-dir",
        type=Path,
        default=Path("aligned_frames_live"),
        help="Directory containing aligned images (use aligned_frames_live when using camera_ui).",
    )
    parser.add_argument("--port", type=int, default=8000, help="Port to serve the web UI.")
    parser.add_argument("--interval-ms", type=int, default=120, help="Milliseconds each image is shown.")
    parser.add_argument("--sort-by", choices=["name", "mtime"], default="name", help="Sorting for images in the slideshow.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging verbosity.")
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s [%(levelname)s] %(message)s")


def load_images(aligned_dir: Path, sort_by: str):
    if not aligned_dir.exists():
        raise FileNotFoundError(f"Aligned directory does not exist: {aligned_dir}")
    if not aligned_dir.is_dir():
        raise NotADirectoryError(f"Aligned path is not a directory: {aligned_dir}")

    images = [p for p in aligned_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    key = (lambda p: p.name) if sort_by == "name" else (lambda p: p.stat().st_mtime)
    images = sorted(images, key=key)
    if not images:
        raise ValueError(f"No images found in {aligned_dir} with extensions {SUPPORTED_EXTENSIONS}")
    return images


def build_html(interval_ms: int) -> str:
    # Simple JS-only UI; images are fetched from /images.json.
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Aligned Timelapse Slideshow</title>
  <style>
    body {{ margin: 0; background: #111; color: #eee; font-family: Arial, sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; height:100vh; }}
    #frame {{ max-width: 90vw; max-height: 80vh; object-fit: contain; box-shadow: 0 0 20px rgba(0,0,0,0.6); border: 2px solid #333; border-radius: 8px; background:#000; }}
    #meta {{ margin-top: 12px; font-size: 14px; }}
    button {{ margin: 0 4px; padding: 6px 10px; }}
  </style>
</head>
<body>
  <img id="frame" alt="slideshow frame" />
  <div id="meta">Loading...</div>
  <div style="margin-top:8px;">
    <button id="prev">Prev</button>
    <button id="play">Play</button>
    <button id="pause">Pause</button>
    <button id="next">Next</button>
  </div>
  <script>
    const intervalMs = {interval_ms};
    let images = [];
    let idx = 0;
    let timer = null;

    const imgEl = document.getElementById('frame');
    const metaEl = document.getElementById('meta');

    function show(i) {{
      if (!images.length) return;
      idx = (i + images.length) % images.length;
      imgEl.src = images[idx];
      metaEl.textContent = `Image ${{idx + 1}} / ${{images.length}}`;
    }}

    function play() {{
      if (timer) return;
      timer = setInterval(() => show(idx + 1), intervalMs);
    }}

    function pause() {{
      if (timer) {{
        clearInterval(timer);
        timer = null;
      }}
    }}

    document.getElementById('prev').onclick = () => {{ pause(); show(idx - 1); }};
    document.getElementById('next').onclick = () => {{ pause(); show(idx + 1); }};
    document.getElementById('play').onclick = () => {{ play(); }};
    document.getElementById('pause').onclick = () => {{ pause(); }};

    fetch('/images.json').then(r => r.json()).then(list => {{
      images = list;
      if (!images.length) {{
        metaEl.textContent = 'No images found';
        return;
      }}
      show(0);
      play();
    }}).catch(err => {{
      metaEl.textContent = 'Failed to load images: ' + err;
    }});
  </script>
</body>
</html>
"""


def make_handler(html: str, image_urls):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, directory=None, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/images.json":
                body = json.dumps(image_urls).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            return super().do_GET()

    return Handler


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)

    images = load_images(args.aligned_dir, args.sort_by)
    image_urls = ["/" + img.name for img in images]
    html = build_html(args.interval_ms)

    handler = make_handler(html, image_urls)
    server = HTTPServer(("0.0.0.0", args.port), lambda *a, **kw: handler(*a, directory=str(args.aligned_dir), **kw))

    logging.info("Serving slideshow on http://localhost:%d with %d images", args.port, len(images))
    logging.info("Change speed with --interval-ms (current %d ms per frame)", args.interval_ms)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Shutting down server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
