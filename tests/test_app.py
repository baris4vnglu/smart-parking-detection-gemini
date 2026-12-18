import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as app_module  # noqa: E402
import gemini_verifier  # noqa: E402
from gemini_verifier import Spot, merge_answer  # noqa: E402

SAMPLE = ROOT / "outputs" / "test" / "test_example_pucpr.png"


@pytest.fixture(scope="module")
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


@pytest.fixture(scope="module")
def parking_jpeg():
    image = Image.open(SAMPLE).convert("RGB")
    crop = image.crop((16, 80, image.width - 12, image.height - 12))
    buffer = io.BytesIO()
    crop.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def post(client, data: bytes, name="lot.jpg", **form):
    form["photo"] = (io.BytesIO(data), name)
    return client.post("/api/analyze", data=form, content_type="multipart/form-data")


class FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        return self._body


def gemini_reply(answer: dict) -> FakeResponse:
    return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}}]})


def test_yolo_only(client, parking_jpeg):
    response = post(client, parking_jpeg)
    body = response.get_json()
    assert response.status_code == 200
    assert body["total"] > 150
    assert body["gemini"]["used"] is False
    assert body["yolo"] == {k: body[k] for k in ("free", "occupied", "total")}


def test_gemini_merges_answer(client, parking_jpeg, monkeypatch):
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, json))
        return gemini_reply({
            "vehicles": [
                {"box_2d": [0, 0, 40, 40]},      # empty top-left corner -> added as occupied
                {"box_2d": [0, 0, 900, 900]},    # far too large -> ignored
            ],
            "empty_bays": [{"box_2d": [0, 960, 40, 1000]}],  # empty top-right corner -> added as free
        })

    monkeypatch.setattr(gemini_verifier.requests, "post", fake_post)
    response = post(client, parking_jpeg, use_gemini="1", gemini_api_key="test-key-123")
    body = response.get_json()

    assert response.status_code == 200
    gemini = body["gemini"]
    assert gemini["used"] is True
    assert gemini["vehicles_seen"] == 1 and gemini["empty_bays_seen"] == 1
    assert gemini["added"] == 2
    assert body["occupied"] == body["yolo"]["occupied"] + 1
    assert body["free"] == body["yolo"]["free"] + 1

    url, headers, payload = calls[0]
    assert "gemini-3.5-flash-lite:generateContent" in url
    assert headers["x-goog-api-key"] == "test-key-123"
    parts = payload["contents"][0]["parts"]
    assert sum("inline_data" in p for p in parts) == 1
    assert "test-key-123" not in json.dumps(body)


def test_gemini_error_keeps_yolo_result(client, parking_jpeg, monkeypatch):
    monkeypatch.setattr(
        gemini_verifier.requests, "post",
        lambda *a, **k: FakeResponse(400, {"error": {"message": "API key not valid. Please pass a valid API key."}}),
    )
    body = post(client, parking_jpeg, use_gemini="1", gemini_api_key="bad").get_json()
    assert body["gemini"]["used"] is False
    assert body["gemini"]["error"] == "The Gemini API key is not valid."
    assert body["total"] == body["yolo"]["total"] > 0


def test_gemini_without_key(client, parking_jpeg, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    body = post(client, parking_jpeg, use_gemini="1").get_json()
    assert "API key" in body["gemini"]["error"]


def test_exif_rotated_phone_photo(client, parking_jpeg):
    upright = post(client, parking_jpeg).get_json()
    sideways = Image.open(io.BytesIO(parking_jpeg)).transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90° clockwise to display"
    buffer = io.BytesIO()
    sideways.save(buffer, format="JPEG", exif=exif.tobytes(), quality=92)
    rotated = post(client, buffer.getvalue()).get_json()
    assert abs(rotated["total"] - upright["total"]) <= 5


@pytest.mark.parametrize("size", [(9000, 5000), (15000, 13000)])
def test_huge_resolution_rejected(client, size):
    buffer = io.BytesIO()
    Image.MAX_IMAGE_PIXELS, saved = None, Image.MAX_IMAGE_PIXELS
    try:
        Image.new("L", size).save(buffer, format="PNG")
    finally:
        Image.MAX_IMAGE_PIXELS = saved
    response = post(client, buffer.getvalue(), name="big.png")
    assert response.status_code == 400
    assert "resolution" in response.get_json()["error"]


def square(x, y, s=10):
    return [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]


def box(x, y, s=10, size=1000):
    """A box_2d (0-1000) for a square at pixel (x, y) on a size x size photo."""
    k = 1000 / size
    return {"box_2d": [round(y * k), round(x * k), round((y + s) * k), round((x + s) * k)]}


def test_empty_bays_are_not_flipped_without_a_vehicle():
    # The case from the user's screenshot: YOLO correctly said "free" and
    # Gemini must not turn empty bays into "occupied" without seeing a car.
    spots = [Spot(0, square(100, 100), conf=0.5), Spot(0, square(200, 100), conf=0.5)]
    answer = {"vehicles": [box(400, 400)], "empty_bays": [box(100, 100), box(200, 100)]}
    result = merge_answer(spots, answer, (1000, 1000))
    assert [s.cls for s in result.spots[:2]] == [0, 0]
    assert result.corrected == 0
    assert result.added == 1  # the vehicle elsewhere


def test_merge_rules():
    spots = [
        Spot(0, square(0, 0), conf=0.95),     # trusted: never changed
        Spot(0, square(100, 0), conf=0.40),   # free, vehicle inside -> occupied
        Spot(1, square(200, 0), conf=0.40),   # occupied, empty bay, no vehicle -> free
        Spot(1, square(300, 0), conf=0.40),   # occupied, empty bay but vehicle overlaps -> stays
    ]
    answer = {
        "vehicles": [
            box(0, 0),          # inside trusted spot -> ignored
            box(101, 1, 8),     # inside spot 2
            box(302, 0, 20),    # big box: covers most of spot 4, centre outside it
            box(600, 600),      # matches nothing -> added
            box(601, 601),      # duplicate of the previous -> dropped
            {"box_2d": [10, 10]},                  # malformed
            {"box_2d": [700, 700, 600, 800]},      # invalid order
        ],
        "empty_bays": [
            box(200, 0),        # inside spot 3
            box(300, 0),        # inside spot 4
            box(800, 800),      # matches nothing -> added as free
            box(600, 600, 12),  # a vehicle sits in it -> not an empty bay
        ],
    }
    result = merge_answer(spots, answer, (1000, 1000))
    assert [s.cls for s in result.spots[:4]] == [0, 1, 0, 1]
    assert [s.source for s in result.spots[:4]] == ["yolo", "gemini_fixed", "gemini_fixed", "yolo"]
    assert result.corrected == 2
    added = result.spots[4:]
    assert [(s.cls, s.source) for s in added] == [(1, "gemini_added"), (0, "gemini_added")]
    assert result.vehicles_seen == 4 and result.empty_bays_seen == 3
    assert spots[1].cls == 0  # input list is not modified


def test_gemini_bad_shapes_are_ignored():
    result = merge_answer([], {"vehicles": "oops", "empty_bays": None}, (100, 100))
    assert result.spots == [] and result.added == 0
