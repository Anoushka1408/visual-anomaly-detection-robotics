"""Clip decoding, isolated temporal decisions, and upload validation."""

from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
import app.main as api
import app.video as video


@pytest.fixture
def client():
    with TestClient(api.app) as client:
        yield client


@pytest.fixture
def sequence(monkeypatch):
    captures = []

    class Detector:
        name = "controlled"

        def run(self, image):
            return float(image[0, 0, 0]), np.zeros((224, 224), np.float32)

    monkeypatch.setattr(api, "detector", Detector())
    monkeypatch.setattr(api, "CONFIG", {**api.CONFIG, "caution": 50, "halt": 60})

    def configure(values, fps=10):
        class Capture:
            def __init__(self, path):
                self.path = Path(path)
                self.images = iter(values)
                self.released = False
                captures.append(self)

            def isOpened(self):
                return True

            def get(self, key):
                return fps if key == cv2.CAP_PROP_FPS else len(values)

            def read(self):
                value = next(self.images, None)
                return (
                    (False, None)
                    if value is None
                    else (True, np.full((32, 32, 3), value, np.uint8))
                )

            def release(self):
                self.released = True

        monkeypatch.setattr(video.cv2, "VideoCapture", Capture)

    configure.captures = captures
    return configure


def post(client, **options):
    return client.post(
        "/predict/clip",
        files={"file": ("clip.avi", b"video", "video/avi")},
        data={"frame_step": 1, **options},
    )


def test_persistence_and_cleanup(client, sequence):
    sequence([40, 70, 70, 40, 40])
    response = post(client, halt_frames=2, release_frames=2)
    assert response.status_code == 200
    data = response.json()
    assert [f["fsm_state"] for f in data["frames"]] == [
        "NORMAL",
        "CAUTION",
        "HALT",
        "HALT",
        "NORMAL",
    ]
    assert all(
        f["final_state"] != "NORMAL" for f in data["frames"]
    )  # dark camera guard
    assert data["frames"][2]["final_state"] == "HALT"
    assert data["frames"][2]["region"] is None  # empty anomaly map
    assert sequence.captures[0].released
    assert not sequence.captures[0].path.exists()


def test_smoothing_is_causal_and_resets(client, sequence):
    sequence([40, 70, 70])
    for _ in range(2):
        data = post(client, method="mean", window=3).json()
        assert [f["temporal_score"] for f in data["frames"]] == [40, 55, 60]
    sequence([70])
    for _ in range(2):
        assert post(client, halt_frames=2).json()["frames"][0]["fsm_state"] == "CAUTION"


def test_sampling_limit_and_timestamps(client, sequence):
    sequence([40] * 6)
    data = post(client, frame_step=2, max_frames=2).json()
    assert [f["source_frame_index"] for f in data["frames"]] == [0, 2]
    assert data["frames"][1]["timestamp_s"] == 0.2
    assert data["truncated"] and data["sampled_frames"] == 2
    sequence([40], fps=0)
    data = post(client).json()
    assert data["frames"][0]["timestamp_s"] is None
    assert not data["truncated"]


@pytest.mark.parametrize(
    "options",
    [
        {"method": "bad"},
        {"window": 0},
        {"alpha": 0},
        {"halt_frames": 0},
        {"frame_step": 0},
        {"max_frames": 121},
    ],
)
def test_invalid_settings(client, options):
    assert post(client, **options).status_code == 422


@pytest.mark.parametrize(
    "name, content, status",
    [
        ("clip.avi", b"", 400),
        ("clip.txt", b"video", 415),
        ("clip.mp4", b"invalid video", 400),
    ],
)
def test_invalid_upload(client, name, content, status):
    assert (
        client.post("/predict/clip", files={"file": (name, content)}).status_code
        == status
    )


def test_size_limit(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_CLIP_BYTES", 2)
    assert post(client).status_code == 413


def test_empty_decoding_releases_capture(client, sequence):
    sequence([])
    assert post(client).status_code == 400
    assert sequence.captures[0].released
    assert not sequence.captures[0].path.exists()


def test_real_video_decoder(client, tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    assert writer.isOpened()
    try:
        for value in [100, 110, 120, 130]:
            writer.write(np.full((64, 64, 3), value, np.uint8))
    finally:
        writer.release()
    response = client.post(
        "/predict/clip",
        files={"file": ("clip.avi", path.read_bytes())},
        data={"frame_step": 1, "method": "ema"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["sampled_frames"] == 4 and not data["truncated"]
    assert data["frames"][-1]["timestamp_s"] == 0.3
    assert all(f["heatmap_png"] and f["crop_png"] for f in data["frames"])


def test_static_assets_and_empty_image(client):
    for path in ["/static/app.js", "/static/styles.css"]:
        assert client.get(path).status_code == 200
    assert (
        client.post("/predict", files={"file": ("empty.jpg", b"")}).status_code == 400
    )
