import numpy as np
import pandas as pd
import pytest
from experiments.robustness import (
    CONDITIONS,
    burst_mask,
    corrupt,
    replace_scores,
    window_seed,
)


def test_corruptions_preserve_inputs_and_are_deterministic():
    image = np.random.default_rng(1).integers(0, 256, (30, 90, 3), dtype=np.uint8)
    original = image.copy()
    for condition in CONDITIONS:
        result = corrupt(image, condition, 12)
        assert result.shape == image.shape and result.dtype == np.uint8
        np.testing.assert_array_equal(result, corrupt(image, condition, 12))
    np.testing.assert_array_equal(image, original)


def test_occlusion_area_on_rectangular_image():
    image = np.full((100, 400, 3), 100, np.uint8)
    result = corrupt(image, "occlusion_25", 3)
    assert (result[:, :, 0] == 0).mean() == 0.25


def test_burst_schedule_ignores_labels_and_order():
    man = pd.DataFrame(
        {"window": ["A"] * 30 + ["B"] * 30, "t": list(range(30)) * 2, "label": [0] * 60}
    )
    mask = burst_mask(man)
    assert mask.sum() == 12
    man.label = 1
    np.testing.assert_array_equal(mask, burst_mask(man))
    order = np.random.default_rng(2).permutation(len(man))
    np.testing.assert_array_equal(mask[order], burst_mask(man.iloc[order]))
    assert window_seed("A", 0) == window_seed("A", 0)


def test_only_scheduled_frames_change():
    clean = pd.DataFrame({"frame_id": [10, 11, 12], "score": [1.0, 2.0, 3.0]})
    result = replace_scores(clean, {10: 8.0, 12: 9.0}, np.array([True, False, True]))
    assert result.score.tolist() == [8, 2, 9]
    assert clean.score.tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="Missing"):
        replace_scores(clean, {10: 8.0}, np.array([True, True, False]))


def test_blur_and_brightness_effects():
    image = np.full((64, 64, 3), 100, np.uint8)
    image[:, ::2] = 200
    assert corrupt(image, "motion_9", 0).std() < image.std()
    assert corrupt(image, "gaussian_3", 0).std() < image.std()
    assert corrupt(image, "dark_0.5", 0).mean() == image.mean() / 2
