import argparse
import cgi
import json
import socket
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except Exception:
    tf = None


CLASSES = ["Indian Cobra", "Russell's Viper", "Indian Python", "Others"]
MODEL_DIR = Path("model")
MODEL_CANDIDATES = [MODEL_DIR / "snake_cnn.keras", MODEL_DIR / "snake_cnn_infer.keras", Path("best_snake_model.keras")]
METADATA_PATH = MODEL_DIR / "metadata.json"
MODEL = None
METADATA = {
    "classes": CLASSES,
    "image_size": 160,
    "unknown_threshold": 0.55,
    "preprocessing": "pixel_0_255",
}


def local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def resolve_model_path() -> Path | None:
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def load_metadata() -> dict:
    global METADATA
    if METADATA_PATH.exists():
        METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return METADATA


def load_classifier():
    global MODEL, METADATA
    load_metadata()
    if MODEL is None and tf is not None:
        model_path = resolve_model_path()
        if model_path is not None:
            MODEL = tf.keras.models.load_model(model_path)
            METADATA["model_path"] = str(model_path)
    return MODEL


def predict_image(file_item) -> dict:
    model = load_classifier()
    if model is None:
        raise RuntimeError("Trained model is not available. Run train_cnn.py first.")

    image_size = int(METADATA.get("image_size", 160))
    image = Image.open(file_item.file).convert("RGB").resize((image_size, image_size))
    batch = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
    raw_scores = model.predict(batch, verbose=0)[0].tolist()
    scores = [{"name": name, "score": float(raw_scores[index])} for index, name in enumerate(CLASSES)]
    scores.sort(key=lambda item: item["score"], reverse=True)
    return {"scores": scores, "metadata": METADATA}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/api/health":
            load_metadata()
            payload = {
                "ok": True,
                "model_loaded": MODEL is not None,
                "metadata": METADATA,
            }
            self._send_json(payload)
            return
        return super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_error(404)
            return

        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type"),
                },
            )
            if "image" not in form:
                self.send_error(400, "Missing image")
                return
            payload = predict_image(form["image"])
            self._send_json(payload, status=200)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Snake Lens on all devices.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address. Use 0.0.0.0 for phone/tablet access.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    lan = local_ip()
    print("Snake Lens is running.")
    print(f"  On this computer: http://127.0.0.1:{args.port}/")
    print(f"  On phone/tablet (same Wi-Fi): http://{lan}:{args.port}/")
    print("  Model loads on the first prediction request.")
    server.serve_forever()


if __name__ == "__main__":
    main()
