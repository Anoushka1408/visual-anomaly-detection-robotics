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
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED
    )


def test_health_reports_thresholds(client):
    h = client.get("/health").json()
    assert h["mock"] is True
    assert 0 < h["caution"] < h["halt"]


def test_dashboard_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "<title>Visual Anomaly Detection for Robotic Perception</title>" in r.text


def test_predict_response_structure(client):
    r = post(client, textured())
    assert r.status_code == 200
    d = r.json()
    for key in (
        "score",
        "state",
        "final_state",
        "command",
        "thresholds",
        "heatmap_png",
        "crop_png",
        "quality",
        "latency_ms",
    ):
        assert key in d
    assert d["state"] in STATES and d["final_state"] in STATES
    heat, crop = decode(d["heatmap_png"]), decode(d["crop_png"])
    assert heat.shape == (224, 224) and heat.dtype == np.uint8
    assert crop.shape == (224, 224, 3)


def test_state_follows_the_thresholds(client):
    d = post(client, textured()).json()
    t = d["thresholds"]
    expected = (
        "HALT"
        if d["score"] >= t["halt"]
        else "CAUTION"
        if d["score"] >= t["caution"]
        else "NORMAL"
    )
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
    r = client.post(
        "/predict", files={"file": ("x.txt", b"not an image", "text/plain")}
    )
    assert r.status_code == 400


def test_missing_file_is_rejected(client):
    assert client.post("/predict").status_code == 422


def test_oversized_upload_is_rejected(client):
    r = client.post(
        "/predict", files={"file": ("big.jpg", b"0" * (16 * 1024 * 1024), "image/jpeg")}
    )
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
    response = client.post(
        "/predict", files={"file": ("edges.png", encoded, "image/png")}
    )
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
    assert profile["image_size"] == 512
    assert profile["checkpoint_verified"] is False  # mock is never a verified model
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"fixture")
    config = {
        "caution": 1,
        "halt": 2,
        "image_size": 512,
        "checkpoint_sha256": hashlib.sha256(b"fixture").hexdigest(),
    }
    assert validate_profile(config, checkpoint) == 512
    checkpoint.write_bytes(b"different")
    with pytest.raises(ValueError, match="Checkpoint differs"):
        validate_profile(config, checkpoint)
    for overrides in (
        {"image_size": 224},
        {"halt": float("nan")},
        {"caution": 3},
        {"halt": float("inf")},
    ):
        with pytest.raises(ValueError):
            validate_profile({**config, **overrides})


def test_quality_calibration_rejects_invalid_measurements():
    from app.quality import calibrate_quality

    values = [
        {"brightness": 100, "dark_fraction": 0},
        {"brightness": 120, "dark_fraction": 0.01},
    ]
    result = calibrate_quality(values)
    assert 100 < result["brightness_min"] < result["brightness_max"] < 120
    assert 0 < result["dark_fraction_max"] < 0.01
    for invalid in (
        [],
        [{"brightness": float("nan"), "dark_fraction": 0}] * 2,
        [{"brightness": 300, "dark_fraction": 0}] * 2,
    ):
        with pytest.raises(ValueError):
            calibrate_quality(invalid)


def test_live_profile_matches_saved_validation_evidence():
    import json, zipfile
    import pandas as pd
    from app.main import CONFIG
    from app.quality import calibrate_quality

    with zipfile.ZipFile("results/evidence.zip") as archive:
        profile = json.loads(archive.read("live_profile/config.json"))
        scores = pd.read_csv(archive.open("training_growth/2400/validation.csv"))
        normal = scores[(scores.split == "val") & (scores.label == 0)]
        quality = pd.read_csv(
            archive.open("live_profile/normal_validation_quality.csv")
        )
        assert len(normal) == len(quality) == 2040
        assert list(normal.sha256) == list(quality.sha256)
        assert profile == {k: v for k, v in CONFIG.items() if k != "live_models"}
        for key, quantile in (("caution", 0.9), ("halt", 0.95)):
            assert profile[key] == pytest.approx(normal.score.quantile(quantile))
        for key, value in calibrate_quality(quality.to_dict("records")).items():
            assert profile["quality"][key] == pytest.approx(value)
        policy = pd.read_csv(archive.open("live_profile/policy_test.csv"))
        assert len(policy) == 17971
        assert ((policy.state == "HALT") == (policy.final_state == "HALT")).all()


def test_live_catalog_keeps_dataset_thresholds_and_preprocessing(client):
    import io, json, zipfile
    import pandas as pd
    from app.main import CONFIG

    import hashlib
    from pathlib import Path

    entries = client.get("/models").json()["models"]
    assert len(entries) == 8
    with zipfile.ZipFile("results/evidence.zip") as z:
        for profile in CONFIG["live_models"]:
            for name, digest in profile.get("example_sha256", {}).items():
                assert (
                    hashlib.sha256(
                        (Path("app/static/images") / name).read_bytes()
                    ).hexdigest()
                    == digest
                )
            if profile["dataset"] == "industrial":
                category = profile["id"].removeprefix("mvtec_")
                source = f"mvtec_reference/{category}/"
                assert (
                    profile["checkpoint_sha256"]
                    == json.loads(z.read(source + "run.json"))["checkpoint_sha256"]
                )
                rows = pd.read_csv(io.BytesIO(z.read(source + "comparison.csv")))
                assert profile["threshold"] == rows.iloc[0].threshold
                assert profile["image_size"] == 256 and profile["crop_size"] == 224
            else:
                source = (
                    f"foundation_comparison/seed_{profile['id'][-1]}/"
                    if profile["kind"] == "dinov2"
                    else f"resolution_comparison/{profile['image_size']}/"
                )
                rows = pd.read_csv(io.BytesIO(z.read(source + "scores.csv")))
                val = rows[(rows.split == "val") & (rows.label == 0)]
                assert profile["threshold"] == pytest.approx(
                    np.percentile(val.score, 95)
                )
                fit = json.loads(z.read(source + "fit.json"))
                assert (
                    profile["checkpoint_sha256"]
                    == fit[
                        "memory_sha256"
                        if profile["kind"] == "dinov2"
                        else "checkpoint_sha256"
                    ]
                )


def test_selected_industrial_profile_is_isolated_and_not_a_robot_command(client):
    result = client.post(
        "/predict",
        data={"model_id": "mvtec_bottle"},
        files={"file": ("frame.jpg", jpg(textured()), "image/jpeg")},
    )
    assert result.status_code == 200
    data = result.json()
    assert data["dataset"] == "industrial"
    assert data["decision_label"] in {"NORMAL", "ANOMALY"}
    assert data["model_id"] == "mvtec_bottle"
    assert data["mock"] and not data["checkpoint_verified"]
    assert "Stop" not in data["command"]
    assert not data["quality"]["flags"]
    default = post(client, textured()).json()
    assert "decision_kind" not in default


def test_unknown_model_and_selected_model_clips_are_rejected(client):
    result = client.post(
        "/predict",
        data={"model_id": "../../model"},
        files={"file": ("frame.jpg", jpg(textured()), "image/jpeg")},
    )
    assert result.status_code == 422
    result = client.post(
        "/predict/clip",
        data={"model_id": "mvtec_bottle"},
        files={"file": ("clip.mp4", b"invalid", "video/mp4")},
    )
    assert result.status_code == 422


def test_catalog_missing_or_changed_weights_never_falls_back(tmp_path):
    from app.detectors import ModelCatalog

    profile = dict(
        id="test",
        ckpt="weights.ckpt",
        kind="patchcore",
        threshold=1,
        checkpoint_sha256="0" * 64,
    )
    catalog = ModelCatalog([profile], tmp_path)
    with pytest.raises(FileNotFoundError):
        catalog.get("test")
    (tmp_path / "weights.ckpt").write_bytes(b"not the calibrated weights")
    with pytest.raises(ValueError, match="differ"):
        catalog.get("test")
    assert catalog.active is None
