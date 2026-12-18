"""Gemini verification step for the YOLO parking-space detector.

The YOLO model finds and classifies parking spaces first. Gemini then reviews
that result on the same photo and may:

- fix a wrong free/occupied label,
- drop a detection that is not a parking space,
- add parking spaces that YOLO missed.

Gemini never replaces the YOLO pass. If the Gemini request fails, the caller
keeps the YOLO result and shows the error.
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field

import requests
from PIL import Image, ImageDraw, ImageFont

DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
REQUEST_TIMEOUT_SECONDS = 90
MAX_SIDE_FOR_GEMINI = 1600

# YOLO detections at or above this confidence are not overridden by Gemini.
# Gemini still reviews the photo and can add missed spaces around them.
TRUST_YOLO_ABOVE = float(os.environ.get("GEMINI_TRUST_YOLO_ABOVE", "0.85"))

FREE, OCCUPIED = 0, 1
STATUS_TO_CLASS = {"free": FREE, "occupied": OCCUPIED}
CLASS_TO_STATUS = {FREE: "free", OCCUPIED: "occupied"}


class GeminiError(Exception):
    """A Gemini problem with a message that is safe to show to the user."""


@dataclass
class Spot:
    cls: int
    polygon: list[tuple[float, float]]
    conf: float
    source: str = "yolo"  # "yolo", "gemini_fixed" or "gemini_added"
    box: tuple[float, float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        self.box = (min(xs), min(ys), max(xs), max(ys))


@dataclass
class VerificationResult:
    spots: list[Spot]
    corrected: int = 0
    removed: int = 0
    added: int = 0
    ignored: int = 0


RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "corrections": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "status": {"type": "STRING", "enum": ["free", "occupied", "not_a_space"]},
                },
                "required": ["id", "status"],
            },
        },
        "missed": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    "status": {"type": "STRING", "enum": ["free", "occupied"]},
                },
                "required": ["box_2d", "status"],
            },
        },
    },
    "required": ["corrections", "missed"],
}

PROMPT = """You are checking the output of a parking-space detector.

Image 1 is the original parking-lot photo.
Image 2 is the same photo with the detector's result drawn on it. Every
detected parking space is outlined and labelled with its ID number:
green outline = detector says FREE, red outline = detector says OCCUPIED.

The detections are also listed below as
"id: status [ymin, xmin, ymax, xmax]" with coordinates normalized to 0-1000.

{detections}

Do two things:

1. "corrections": list ONLY the detections whose label is wrong. For each,
   give its id and the correct status:
   - "occupied": a vehicle is parked in the space,
   - "free": the space is visible and empty,
   - "not_a_space": it is not a parking space (driving lane, sidewalk, grass,
     building, or a duplicate of another detection).
   Leave out every detection that is already correct.

2. "missed": list parking spaces that are clearly visible in the photo but
   have NO outline. For each give "box_2d" as [ymin, xmin, ymax, xmax]
   normalized to 0-1000 on image 1, and its status ("free" or "occupied").
   Include parked vehicles in a parking area and empty bays that are clearly
   marked or clearly part of a parking row. Do NOT include vehicles driving on
   a road, and do not repeat spaces that already have an outline.

Be conservative: only report what you are confident about. Return JSON only.
"""


def verify_with_gemini(
    photo: Image.Image,
    spots: list[Spot],
    api_key: str,
    model: str | None = None,
) -> VerificationResult:
    """Send the photo and the YOLO spots to Gemini and merge its answer."""
    if not api_key:
        raise GeminiError("Enter a Gemini API key to use Gemini verification.")

    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    answer = call_gemini(build_request(photo, spots), api_key, model)
    return merge_answer(spots, answer, photo.size)


def build_request(photo: Image.Image, spots: list[Spot]) -> dict:
    original = photo.convert("RGB")
    annotated = annotate_for_gemini(original, spots)
    width, height = original.size

    lines = []
    for index, spot in enumerate(spots, start=1):
        x1, y1, x2, y2 = spot.box
        box = [
            round(y1 / height * 1000),
            round(x1 / width * 1000),
            round(y2 / height * 1000),
            round(x2 / width * 1000),
        ]
        lines.append(f"{index}: {CLASS_TO_STATUS.get(spot.cls, 'unknown')} {box}")
    detections = "\n".join(lines) if lines else "(the detector found nothing)"

    return {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "Image 1 (original photo):"},
                    image_part(original),
                    {"text": "Image 2 (detector result with ID numbers):"},
                    image_part(annotated),
                    {"text": PROMPT.format(detections=detections)},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }


def image_part(image: Image.Image) -> dict:
    image = image.copy()
    image.thumbnail((MAX_SIDE_FOR_GEMINI, MAX_SIDE_FOR_GEMINI))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return {
        "inline_data": {
            "mime_type": "image/jpeg",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    }


def annotate_for_gemini(photo: Image.Image, spots: list[Spot]) -> Image.Image:
    image = photo.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    colors = {FREE: (0, 200, 80), OCCUPIED: (230, 40, 40)}
    font_size = max(12, min(image.size) // 45)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow without scalable default font
        font = ImageFont.load_default()

    for index, spot in enumerate(spots, start=1):
        color = colors.get(spot.cls, (255, 255, 0))
        draw.polygon(spot.polygon, outline=color, width=2)
        x1, y1, x2, y2 = spot.box
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        draw.text(center, str(index), fill="white", font=font, anchor="mm",
                  stroke_width=2, stroke_fill="black")
    return image


def call_gemini(payload: dict, api_key: str, model: str) -> dict:
    url = API_URL.format(model=model)
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    response = None
    for _attempt in range(2):
        try:
            response = requests.post(url, headers=headers, json=payload,
                                     timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            raise GeminiError("Could not reach the Gemini API. Check the internet connection.") from error
        if response.status_code not in (429, 500, 503):
            break

    if response.status_code != 200:
        raise GeminiError(error_message(response))

    try:
        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts)
        answer = json.loads(text)
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise GeminiError("Gemini returned an answer that could not be read.") from error

    if not isinstance(answer, dict):
        raise GeminiError("Gemini returned an answer that could not be read.")
    return answer


def error_message(response: requests.Response) -> str:
    try:
        detail = response.json().get("error", {}).get("message", "")
    except ValueError:
        detail = ""
    status = response.status_code
    if status == 400 and "API key" in detail:
        return "The Gemini API key is not valid."
    if status in (401, 403):
        return "The Gemini API key was rejected or has no access to this model."
    if status == 404:
        return "The Gemini model was not found. Check the GEMINI_MODEL setting."
    if status == 429:
        return "The Gemini quota or rate limit was reached. Try again later."
    return f"Gemini request failed (HTTP {status})."


def merge_answer(spots: list[Spot], answer: dict, size: tuple[int, int]) -> VerificationResult:
    width, height = size
    merged = [Spot(s.cls, list(s.polygon), s.conf, s.source) for s in spots]
    removed_ids: set[int] = set()
    result = VerificationResult(spots=[])

    for item in answer.get("corrections") or []:
        try:
            spot_id = int(item["id"])
            status = str(item["status"])
        except (KeyError, TypeError, ValueError):
            result.ignored += 1
            continue
        if not 1 <= spot_id <= len(merged) or spot_id in removed_ids:
            result.ignored += 1
            continue
        spot = merged[spot_id - 1]
        if spot.conf >= TRUST_YOLO_ABOVE:
            result.ignored += 1
            continue
        if status == "not_a_space":
            removed_ids.add(spot_id)
            result.removed += 1
        elif status in STATUS_TO_CLASS and STATUS_TO_CLASS[status] != spot.cls:
            spot.cls = STATUS_TO_CLASS[status]
            spot.source = "gemini_fixed"
            result.corrected += 1
        else:
            result.ignored += 1

    kept = [spot for i, spot in enumerate(merged, start=1) if i not in removed_ids]

    for item in answer.get("missed") or []:
        box = parse_box(item, width, height)
        status = item.get("status") if isinstance(item, dict) else None
        if box is None or status not in STATUS_TO_CLASS:
            result.ignored += 1
            continue
        if any(overlaps(box, other.box) for other in kept):
            result.ignored += 1
            continue
        x1, y1, x2, y2 = box
        kept.append(Spot(STATUS_TO_CLASS[status], [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
                         conf=0.0, source="gemini_added"))
        result.added += 1

    result.spots = kept
    return result


def parse_box(item, width: int, height: int):
    try:
        ymin, xmin, ymax, xmax = (float(v) for v in item["box_2d"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000):
        return None
    # A single parking space never covers a quarter of the photo.
    if (ymax - ymin) * (xmax - xmin) > 250_000:
        return None
    return (xmin / 1000 * width, ymin / 1000 * height, xmax / 1000 * width, ymax / 1000 * height)


def overlaps(a, b) -> bool:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return False
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / min(area_a, area_b) > 0.4
