"""Gemini verification step for the YOLO parking-space detector.

The YOLO model finds and classifies parking spaces first. Gemini then looks
at the same photo on its own and marks, as boxes:

- every parked vehicle,
- every empty parking bay.

The code (not Gemini) merges the two results:

- A YOLO "free" space becomes "occupied" only if the centre of a vehicle
  Gemini found lies inside it.
- A YOLO "occupied" space becomes "free" only if Gemini found an empty bay
  there and no vehicle.
- Vehicles and empty bays that match no YOLO space are added.
- YOLO spaces with high confidence are never changed.

So a label only changes when Gemini points at something visible in the photo.
If the Gemini request fails, the caller keeps the YOLO result and shows the
error.
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field

import requests
from PIL import Image

DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
REQUEST_TIMEOUT_SECONDS = 120
MAX_SIDE_FOR_GEMINI = 1600

# YOLO detections at or above this confidence are not changed by Gemini.
TRUST_YOLO_ABOVE = float(os.environ.get("GEMINI_TRUST_YOLO_ABOVE", "0.85"))

# A Gemini box "belongs" to a YOLO space when this share of the smaller box
# overlaps the other.
MATCH_OVERLAP = 0.3
# A single vehicle or bay never covers more than this share of the photo.
MAX_BOX_SHARE = 0.25

FREE, OCCUPIED = 0, 1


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
    added: int = 0
    vehicles_seen: int = 0
    empty_bays_seen: int = 0


BOX_LIST = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {"box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
        "required": ["box_2d"],
    },
}

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"vehicles": BOX_LIST, "empty_bays": BOX_LIST},
    "required": ["vehicles", "empty_bays"],
}

PROMPT = """This is a photo of a parking lot.

Find, as bounding boxes:

1. "vehicles": EVERY parked vehicle (car, van, truck, motorcycle) in the
   photo, including small ones far away and ones partly hidden or cut off at
   the edge. Do not include vehicles that are clearly driving on a road or
   driving lane.

2. "empty_bays": every EMPTY parking bay: a marked parking space with no
   vehicle in it, or a clearly empty slot inside a row of parked vehicles.
   Do not include driving lanes, sidewalks, grass or other ground that is not
   a parking space.

Give each box as "box_2d": [ymin, xmin, ymax, xmax] normalized to 0-1000.
One box per vehicle or bay; do not merge neighbours into one box.
Return JSON only.
"""


def verify_with_gemini(
    photo: Image.Image,
    spots: list[Spot],
    api_key: str,
    model: str | None = None,
) -> VerificationResult:
    """Ask Gemini for vehicles and empty bays, then merge with the YOLO spots."""
    if not api_key:
        raise GeminiError("Enter a Gemini API key to use Gemini verification.")

    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    answer = call_gemini(build_request(photo), api_key, model)
    return merge_answer(spots, answer, photo.size)


def build_request(photo: Image.Image) -> dict:
    return {
        "contents": [{"role": "user", "parts": [image_part(photo), {"text": PROMPT}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }


def image_part(image: Image.Image) -> dict:
    image = image.convert("RGB")
    image.thumbnail((MAX_SIDE_FOR_GEMINI, MAX_SIDE_FOR_GEMINI))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return {
        "inline_data": {
            "mime_type": "image/jpeg",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    }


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
    vehicles = parse_boxes(answer.get("vehicles"), width, height)
    bays = parse_boxes(answer.get("empty_bays"), width, height)
    # An "empty" bay that a vehicle sits in is not empty.
    bays = [bay for bay in bays if not any(contains_center(bay, v) for v in vehicles)]

    merged = [Spot(s.cls, list(s.polygon), s.conf, s.source) for s in spots]
    result = VerificationResult(spots=merged, vehicles_seen=len(vehicles), empty_bays_seen=len(bays))

    for spot in merged:
        if spot.conf >= TRUST_YOLO_ABOVE:
            continue
        vehicle_center_inside = any(point_in_polygon(center(v), spot.polygon) for v in vehicles)
        if spot.cls == FREE and vehicle_center_inside:
            spot.cls, spot.source = OCCUPIED, "gemini_fixed"
            result.corrected += 1
            continue

        # Freeing a space needs stronger evidence: an empty bay there and no
        # vehicle touching it at all (perspective can shift a car's box).
        vehicle_nearby = vehicle_center_inside or any(overlap(v, spot.box) > 0.5 for v in vehicles)
        bay_inside = any(point_in_polygon(center(b), spot.polygon) for b in bays)
        if spot.cls == OCCUPIED and bay_inside and not vehicle_nearby:
            spot.cls, spot.source = FREE, "gemini_fixed"
            result.corrected += 1

    for cls, boxes in ((OCCUPIED, vehicles), (FREE, bays)):
        for box in boxes:
            if any(matches(box, spot) for spot in merged):
                continue
            x1, y1, x2, y2 = box
            merged.append(Spot(cls, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
                               conf=0.0, source="gemini_added"))
            result.added += 1

    return result


def parse_boxes(items, width: int, height: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    for item in items if isinstance(items, list) else []:
        try:
            ymin, xmin, ymax, xmax = (float(v) for v in item["box_2d"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000):
            continue
        if (ymax - ymin) * (xmax - xmin) > MAX_BOX_SHARE * 1_000_000:
            continue
        box = (xmin / 1000 * width, ymin / 1000 * height, xmax / 1000 * width, ymax / 1000 * height)
        # Gemini sometimes repeats a box; keep one.
        if any(overlap(box, other) > 0.7 for other in boxes):
            continue
        boxes.append(box)
    return boxes


def matches(box, spot: Spot) -> bool:
    return point_in_polygon(center(box), spot.polygon) or overlap(box, spot.box) > MATCH_OVERLAP


def center(box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def contains_center(outer, inner) -> bool:
    cx, cy = center(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def point_in_polygon(point, polygon) -> bool:
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def overlap(a, b) -> float:
    """Intersection area divided by the smaller box's area."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / min(area_a, area_b)
