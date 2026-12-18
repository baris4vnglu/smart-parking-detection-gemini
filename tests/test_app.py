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
            "corrections": [{"id": 1, "status": "free"}, {"id": 99999, "status": "free"}],
            "missed": [
                {"box_2d": [0, 0, 40, 40], "status": "occupied"},      # empty corner -> added
                {"box_2d": [0, 0, 900, 900], "status": "free"},        # far too large -> ignored
            ],
        })

    monkeypatch.setattr(gemini_verifier, "TRUST_YOLO_ABOVE", 1.01)
    monkeypatch.setattr(gemini_verifier.requests, "post", fake_post)
    response = post(client, parking_jpeg, use_gemini="1", gemini_api_key="test-key-123")
    body = response.get_json()

    assert response.status_code == 200
    assert body["gemini"]["used"] is True
    assert body["gemini"]["added"] == 1
    assert body["total"] == body["yolo"]["total"] + 1

    url, headers, payload = calls[0]
    assert "gemini-3.5-flash-lite:generateContent" in url
    assert headers["x-goog-api-key"] == "test-key-123"
    parts = payload["contents"][0]["parts"]
    assert sum("inline_data" in p for p in parts) == 2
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


def test_merge_rules():
    spots = [
        Spot(1, square(0, 0), conf=0.95),   # trusted: Gemini may not change it
        Spot(1, square(50, 0), conf=0.40),  # low confidence: may be fixed
        Spot(0, square(100, 0), conf=0.30), # may be removed
    ]
    answer = {
        "corrections": [
            {"id": 1, "status": "free"},
            {"id": 2, "status": "free"},
            {"id": 3, "status": "not_a_space"},
            {"id": "x", "status": "free"},
        ],
        "missed": [
            {"box_2d": [0, 0, 50, 50], "status": "free"},        # overlaps spot 1 -> ignored
            {"box_2d": [500, 500, 550, 550], "status": "occupied"},
            {"box_2d": [600, 600, 500, 700], "status": "free"},  # invalid box
            {"box_2d": [10, 10], "status": "free"},              # malformed
        ],
    }
    result = merge_answer(spots, answer, (200, 200))
    assert [s.cls for s in result.spots[:2]] == [1, 0]
    assert result.spots[1].source == "gemini_fixed"
    assert result.corrected == 1 and result.removed == 1 and result.added == 1
    assert result.spots[-1].source == "gemini_added"
    assert spots[1].cls == 1  # input list is not modified
