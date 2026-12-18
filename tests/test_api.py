"""API tests with the fake (mock) detector: structure, states, camera-health guard, bad input."""
import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

STATES = {"NORMAL", "CAUTION", "HALT"}


def jpg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def textured(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (512, 512, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def post(client, img, name="frame.jpg"):
    return client.post("/predict", files={"file": (name, jpg(img), "image/jpeg")})


def decode(b64):
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)


def test_health_reports_thresholds(client):
    h = client.get("/health").json()
    assert h["mock"] is True
    assert 0 < h["caution"] < h["halt"]


def test_dashboard_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Robot perception" in r.text


def test_predict_response_structure(client):
    r = post(client, textured())
    assert r.status_code == 200
    d = r.json()
    for key in ("score", "state", "final_state", "command", "thresholds", "heatmap_png",
                "crop_png", "quality", "latency_ms"):
        assert key in d
    assert d["state"] in STATES and d["final_state"] in STATES
    heat, crop = decode(d["heatmap_png"]), decode(d["crop_png"])
    assert heat.shape == (224, 224) and heat.dtype == np.uint8
    assert crop.shape == (224, 224, 3)


def test_state_follows_the_thresholds(client):
    d = post(client, textured()).json()
    t = d["thresholds"]
    expected = "HALT" if d["score"] >= t["halt"] else "CAUTION" if d["score"] >= t["caution"] else "NORMAL"
    assert d["state"] == expected


def test_degraded_camera_is_never_reported_as_normal(client):
    blocked = textured()
    blocked[60:460, 60:460] = 0  # most of the lens covered
    d = post(client, blocked).json()
    assert d["quality"]["camera_health"] == "suspect"
    assert d["final_state"] != "NORMAL"


def test_halt_is_never_downgraded_by_the_guard(client):
    d = post(client, textured(1)).json()
    if d["state"] == "HALT":
        assert d["final_state"] == "HALT"


def test_unreadable_file_gets_a_clear_400(client):
    r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_missing_file_is_rejected(client):
    assert client.post("/predict").status_code == 422


def test_oversized_upload_is_rejected(client):
    r = client.post("/predict", files={"file": ("big.jpg", b"0" * (16 * 1024 * 1024), "image/jpeg")})
    assert r.status_code == 413


def test_display_preserves_frame_edges_for_heatmap_alignment(client):
    # The detector sees the whole frame. A center crop would remove these borders.
    image = np.zeros((512, 512, 3), dtype=np.uint8)
    image[:] = (255, 0, 0)
    image[:24] = (0, 0, 255)
    image[-24:] = (0, 0, 255)
    image[:, :24] = (0, 0, 255)
    image[:, -24:] = (0, 0, 255)
    encoded = cv2.imencode(".png", image)[1].tobytes()
    response = client.post("/predict", files={"file": ("edges.png", encoded, "image/png")})
    assert response.status_code == 200
    displayed = decode(response.json()["crop_png"])
    np.testing.assert_array_equal(displayed[0, 112], [0, 0, 255])
    np.testing.assert_array_equal(displayed[112, 0], [0, 0, 255])
    np.testing.assert_array_equal(displayed[-1, 112], [0, 0, 255])
    np.testing.assert_array_equal(displayed[112, -1], [0, 0, 255])
    np.testing.assert_array_equal(displayed[112, 112], [255, 0, 0])


def test_model_profile_contract(client, tmp_path):
    import hashlib
    from app.main import validate_profile
    profile = client.get("/health").json()["profile"]
    assert profile["image_size"] == 256
    assert profile["checkpoint_verified"] is False  # mock is never a verified model
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"fixture")
    config = {"caution": 1, "halt": 2, "image_size": 512,
              "checkpoint_sha256": hashlib.sha256(b"fixture").hexdigest()}
    assert validate_profile(config, checkpoint) == 512
    checkpoint.write_bytes(b"different")
    with pytest.raises(ValueError, match="Checkpoint differs"):
        validate_profile(config, checkpoint)
    for overrides in ({"image_size": 224}, {"halt": float("nan")},
                      {"caution": 3}, {"halt": float("inf")}):
        with pytest.raises(ValueError):
            validate_profile({**config, **overrides})
