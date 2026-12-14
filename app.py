from __future__ import annotations

import base64
import io
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageDraw, UnidentifiedImageError
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "STDbest.pt"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

# Load the trained model once when the Flask process starts.
model = YOLO(str(MODEL_PATH))


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/analyze")
def analyze_photo():
    uploaded = request.files.get("photo")
    if uploaded is None or not uploaded.filename:
        return error_response("Please choose a photo to analyze.", 400)

    extension = Path(uploaded.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        return error_response("Please upload a JPG, PNG, or WebP image.", 400)

    image_bytes = uploaded.read()
    if not image_bytes:
        return error_response("The uploaded photo is empty.", 400)

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.format not in ALLOWED_IMAGE_FORMATS:
                return error_response("Please upload a JPG, PNG, or WebP image.", 400)
            source.verify()
        with Image.open(io.BytesIO(image_bytes)) as source:
            photo = source.convert("RGBA")
    except (UnidentifiedImageError, OSError, ValueError):
        return error_response("The selected file is not a readable image.", 400)

    try:
        result = model.predict(
            source=photo.convert("RGB"),
            imgsz=768,
            conf=0.25,
            max_det=300,
            verbose=False,
        )[0]
        classes = [int(value) for value in result.boxes.cls.tolist()]
        counts = Counter(classes)
        rendered = render_masks(photo, result, classes)
    except Exception:
        app.logger.exception("Photo analysis failed")
        return error_response("The photo could not be analyzed. Please try another image.", 500)

    output = io.BytesIO()
    rendered.save(output, format="PNG")
    encoded = base64.b64encode(output.getvalue()).decode("ascii")

    return jsonify(
        {
            "free": counts[0],
            "occupied": counts[1],
            "total": counts[0] + counts[1],
            "image": f"data:image/png;base64,{encoded}",
        }
    )


def render_masks(photo: Image.Image, result, classes: list[int]) -> Image.Image:
    overlay = Image.new("RGBA", photo.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    colors = {0: (31, 180, 90), 1: (220, 55, 55)}

    if result.masks is not None:
        for class_id, polygon in zip(classes, result.masks.xy):
            if class_id not in colors or len(polygon) < 3:
                continue
            color = colors[class_id]
            points = [tuple(map(float, point)) for point in polygon]
            draw.polygon(points, fill=(*color, 72), outline=(*color, 255), width=3)

    return Image.alpha_composite(photo, overlay).convert("RGB")


def error_response(message: str, status: int):
    return jsonify({"error": message}), status


@app.errorhandler(413)
def upload_too_large(_error):
    return error_response("The photo is too large. The maximum upload size is 20 MB.", 413)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
