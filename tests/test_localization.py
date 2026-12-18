import numpy as np
import pytest
from experiments.metrics import localization_metrics


def test_perfect_and_reversed_maps():
    masks = np.zeros((2, 5, 5), np.uint8)
    masks[0, 1:3, 1:3] = 1
    masks[1, 2:4, 2:4] = 1
    perfect = localization_metrics(masks, masks)
    assert perfect["pixel_auroc"] == 1 and perfect["aupro"] == 1
    assert perfect["regions"] == 2
    wrong = localization_metrics(masks, 1 - masks)
    assert wrong["pixel_auroc"] == 0 and wrong["aupro"] == 0


def test_regions_have_equal_weight_regardless_of_area():
    masks = np.zeros((2, 5, 5), np.uint8)
    masks[0, 0, 0] = 1
    masks[1, 1:4, 1:4] = 1
    scores = np.zeros_like(masks, dtype=float)
    scores[0, 0, 0] = 2
    scores[masks == 0] = 1
    # One of two regions is fully retrieved before any false positives.
    assert localization_metrics(masks, scores)["aupro"] == pytest.approx(0.5)


def test_missing_anomaly_pixels_rejected():
    with pytest.raises(ValueError, match="both"):
        localization_metrics(np.zeros((1, 2, 2)), np.zeros((1, 2, 2)))


def test_mvtec_holdout_and_mask_alignment(tmp_path):
    from PIL import Image
    from experiments.run_mvtec import category_manifest, crop_mask

    directory = tmp_path / "bottle"
    for folder in ["train/good", "test/good", "test/crack", "ground_truth/crack"]:
        (directory / folder).mkdir(parents=True)
    image = Image.fromarray(np.full((32, 32, 3), 100, np.uint8))
    for i in range(10):
        image.save(directory / "train/good" / f"{i:03d}.png")
    image.save(directory / "test/good/000.png")
    image.save(directory / "test/crack/000.png")
    mask = np.zeros((32, 32), np.uint8)
    mask[12:20, 12:20] = 255
    mask_path = directory / "ground_truth/crack/000_mask.png"
    Image.fromarray(mask).save(mask_path)
    manifest = category_manifest(tmp_path, "bottle")
    assert manifest.groupby("split").size().to_dict() == {
        "test": 2,
        "train": 8,
        "val": 2,
    }
    assert set(manifest[manifest.split == "train"].path).isdisjoint(
        manifest[manifest.split == "val"].path
    )
    aligned = crop_mask(mask_path)
    assert aligned.shape == (224, 224) and set(np.unique(aligned)) == {0, 1}
    assert not crop_mask("").any()
