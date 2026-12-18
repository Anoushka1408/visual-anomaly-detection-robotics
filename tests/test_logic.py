"""Unit tests for camera-health metrics, Halt calibration and the robustness degradations."""

import cv2
import numpy as np

from app.quality import quality_flags, quality_metrics
from experiments.calibration_policy import pick_halt
from experiments.robustness import corrupt


def scene(seed=0):
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(
        rng.normal(size=(512, 512)).astype(np.float32), (0, 0), 1.5
    )
    img = np.clip(110 + 35 * noise / noise.std(), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_blur_ratio_is_higher_for_blurred_images():
    sharp = quality_metrics(scene())["blur_ratio"]
    blurred = quality_metrics(cv2.GaussianBlur(scene(), (0, 0), 6))["blur_ratio"]
    assert blurred > sharp


def test_brightness_and_dark_fraction_respond():
    img = scene()
    assert (
        quality_metrics((img * 0.5).astype(np.uint8))["brightness"]
        < quality_metrics(img)["brightness"]
    )
    covered = img.copy()
    covered[:, :256] = 0  # left half black
    assert 0.45 < quality_metrics(covered)["dark_fraction"] < 0.55


def test_flags_raised_for_each_problem():
    q = {
        "blur_ratio_max": 0.2,
        "brightness_min": 80,
        "brightness_max": 150,
        "dark_fraction_max": 0.05,
    }
    ok = {"sharpness": 300, "blur_ratio": 0.01, "brightness": 110, "dark_fraction": 0.0}
    assert quality_flags(ok, q) == []
    assert "blurred" in quality_flags({**ok, "blur_ratio": 0.5}, q)
    assert "too dark" in quality_flags({**ok, "brightness": 40}, q)
    assert "too bright" in quality_flags({**ok, "brightness": 200}, q)
    assert "blocked or dark region" in quality_flags({**ok, "dark_fraction": 0.3}, q)


def test_old_sharpness_config_still_works_and_missing_blur_key_disables_check():
    old = {
        "sharpness_min": 100,
        "brightness_min": 80,
        "brightness_max": 150,
        "dark_fraction_max": 0.05,
    }
    m = {"sharpness": 20, "blur_ratio": 0.9, "brightness": 110, "dark_fraction": 0.0}
    assert "blurred" in quality_flags(m, old)
    new_without_blur = {
        "brightness_min": 80,
        "brightness_max": 150,
        "dark_fraction_max": 0.05,
    }
    assert quality_flags(m, new_without_blur) == []


def test_halt_threshold_meets_the_precision_target():
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(40, 3, 1500), rng.normal(62, 6, 1500)]
    y = np.r_[np.zeros(1500, int), np.ones(1500, int)]
    theta1 = 48.0
    halt = pick_halt(s, y, theta1, min_precision=0.99)
    assert halt >= theta1
    flagged = s >= halt
    assert y[flagged].mean() >= 0.99


def test_halt_never_triggers_when_no_threshold_is_precise_enough():
    rng = np.random.default_rng(1)
    s = rng.normal(50, 5, 2000)
    y = rng.integers(0, 2, 2000)  # scores carry no information
    assert pick_halt(s, y, 45.0, min_precision=0.99) > s.max()


def test_degradations_do_what_they_say():
    img = np.full((512, 512, 3), 200, np.uint8)
    img[:, ::8] = 80  # vertical stripes: the blur is horizontal, so it can smooth these
    assert corrupt(img, "motion_25", 0).std() < img.std()
    assert abs(corrupt(img, "dark_0.5", 0).mean() - img.mean() * 0.5) < 2
    flat = np.full((512, 512, 3), 200, np.uint8)
    occluded = corrupt(flat, "occlusion_25", 7)
    black = (occluded[..., 0] == 0).mean()
    assert 0.24 < black < 0.26
    assert (
        corrupt(flat, "occlusion_25", 7) == occluded
    ).all()  # same seed, same square
