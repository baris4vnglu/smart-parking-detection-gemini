from __future__ import annotations

import base64
import io
import os
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

from gemini_verifier import DEFAULT_MODEL, GeminiError, Spot, verify_with_gemini


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "STDbest.pt"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000  # about 8000 x 5000; larger photos use too much memory
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

# Load the trained model once when the Flask process starts.
model = YOLO(str(MODEL_PATH))

COLORS = {0: (31, 180, 90), 1: (220, 55, 55)}
GEMINI_FIXED_OUTLINE = (255, 196, 0)
GEMINI_ADDED_OUTLINE = (40, 120, 255)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/config")
def config():
    return jsonify(
        {
            "gemini_model": GEMINI_MODEL,
            "gemini_server_key": bool(os.environ.get("GEMINI_API_KEY")),
        }
    )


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
            if source.width * source.height > MAX_IMAGE_PIXELS:
                return error_response("The photo resolution is too high. Please use a smaller photo.", 400)
            source.verify()
        with Image.open(io.BytesIO(image_bytes)) as source:
            # Phone photos are often stored sideways with an EXIF rotation tag.
            photo = ImageOps.exif_transpose(source).convert("RGBA")
    except Image.DecompressionBombError:
        return error_response("The photo resolution is too high. Please use a smaller photo.", 400)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return error_response("The selected file is not a readable image.", 400)

    try:
        spots = detect_spots(photo)
    except Exception:
        app.logger.exception("Photo analysis failed")
        return error_response("The photo could not be analyzed. Please try another image.", 500)

    yolo_counts = count(spots)
    gemini = {"used": False, "model": GEMINI_MODEL}

    if request.form.get("use_gemini") == "1":
        api_key = (request.form.get("gemini_api_key") or "").strip() or os.environ.get("GEMINI_API_KEY", "")
        try:
            verified = verify_with_gemini(photo, spots, api_key, GEMINI_MODEL)
        except GeminiError as error:
            gemini["error"] = str(error)
        except Exception:
            app.logger.exception("Gemini verification failed")
            gemini["error"] = "Gemini verification failed. The YOLO result is shown."
        else:
            spots = verified.spots
            gemini.update(
                used=True,
                corrected=verified.corrected,
                added=verified.added,
                vehicles_seen=verified.vehicles_seen,
                empty_bays_seen=verified.empty_bays_seen,
            )

    final_counts = count(spots)
    rendered = render_spots(photo, spots)
    output = io.BytesIO()
    rendered.save(output, format="PNG")
    encoded = base64.b64encode(output.getvalue()).decode("ascii")

    return jsonify(
        {
            **final_counts,
            "yolo": yolo_counts,
            "gemini": gemini,
            "image": f"data:image/png;base64,{encoded}",
        }
    )


def detect_spots(photo: Image.Image) -> list[Spot]:
    result = model.predict(
        source=photo.convert("RGB"),
        imgsz=768,
        conf=0.25,
        max_det=300,
        verbose=False,
    )[0]
    if result.masks is None:
        return []

    spots = []
    classes = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    for class_id, conf, polygon in zip(classes, confidences, result.masks.xy):
        class_id = int(class_id)
        if class_id not in COLORS or len(polygon) < 3:
            continue
        points = [tuple(map(float, point)) for point in polygon]
        spots.append(Spot(class_id, points, float(conf)))
    return spots


def count(spots: list[Spot]) -> dict:
    counts = Counter(spot.cls for spot in spots)
    return {"free": counts[0], "occupied": counts[1], "total": counts[0] + counts[1]}


def render_spots(photo: Image.Image, spots: list[Spot]) -> Image.Image:
    overlay = Image.new("RGBA", photo.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for spot in spots:
        color = COLORS[spot.cls]
        outline = {
            "gemini_fixed": GEMINI_FIXED_OUTLINE,
            "gemini_added": GEMINI_ADDED_OUTLINE,
        }.get(spot.source, color)
        width = 3 if spot.source == "yolo" else 5
        draw.polygon(spot.polygon, fill=(*color, 72), outline=(*outline, 255), width=width)

    return Image.alpha_composite(photo, overlay).convert("RGB")


def error_response(message: str, status: int):
    return jsonify({"error": message}), status


@app.errorhandler(413)
def upload_too_large(_error):
    return error_response("The photo is too large. The maximum upload size is 20 MB.", 413)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
