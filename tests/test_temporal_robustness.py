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


def test_normal_validation_profile_rejects_leakage_and_anomaly_labels():
    from experiments.run_robustness import normal_validation_profile

    manifest = pd.DataFrame(
        dict(frame_id=[1, 2, 3, 4], label=[0] * 4, sha256=["a", "b", "c", "d"])
    )
    scores = {1: 10, 2: 20, 3: 30, 4: 40}
    profile = normal_validation_profile(manifest, scores, {"training"})
    assert profile["caution"] == np.percentile(list(scores.values()), 90)
    assert profile["halt"] == np.percentile(list(scores.values()), 95)
    assert not profile["deployment_ready"]
    with pytest.raises(ValueError, match="overlaps"):
        normal_validation_profile(manifest, scores, {"c"})
    with pytest.raises(ValueError, match="normal"):
        normal_validation_profile(manifest.assign(label=[0, 0, 1, 0]), scores, set())
    with pytest.raises(ValueError, match="match"):
        normal_validation_profile(manifest, {1: 10}, set())


def test_final_robustness_uses_resolution_and_keeps_both_policies(
    tmp_path, monkeypatch
):
    import json, sys, types
    import experiments.run_robustness as runner
    from experiments.runtime import sha256

    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "images"
    destination.mkdir()
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"fixture")
    frame = pd.DataFrame(
        dict(
            window=["H00"] * 6,
            t=range(6),
            frame_id=np.arange(6) * 3,
            label=[0, 0, 0, 1, 1, 1],
            kind=["hazard"] * 6,
            onset_t=[3] * 6,
            env=["corridor"] * 6,
            expected_frames=[6] * 6,
        )
    )
    frame["path"] = [f"{i}.png" for i in frame.frame_id]
    for i, row in enumerate(frame.itertuples()):
        import cv2

        cv2.imwrite(
            str(destination / row.path), np.full((20, 20, 3), i + 100, np.uint8)
        )
    frame.to_csv(source / "manifest.csv", index=False)
    frame.assign(score=[40, 40, 40, 70, 70, 70]).to_csv(
        source / "scores.csv", index=False
    )
    (source / "run.json").write_text(
        json.dumps(
            dict(
                checkpoint_sha256=sha256(checkpoint),
                manifest_sha256=sha256(source / "manifest.csv"),
                image_size=512,
                step=3,
                caution=45,
                halt=50,
            )
        )
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                ckpt=str(checkpoint),
                checkpoint_sha256=sha256(checkpoint),
                image_size=512,
                caution=45,
                halt=50,
            )
        )
    )
    cal = pd.DataFrame(
        dict(
            frame_id=[100, 101, 102, 103],
            label=[0] * 4,
            path=[f"c{i}.png" for i in range(4)],
        )
    )
    for i, row in enumerate(cal.itertuples()):
        cv2.imwrite(str(destination / row.path), np.full((20, 20, 3), i + 20, np.uint8))
    cal["sha256"] = [sha256(destination / p) for p in cal.path]
    cal.to_csv(tmp_path / "cal.csv", index=False)
    pd.DataFrame({"sha256": ["unrelated-training"]}).to_csv(
        tmp_path / "train.csv", index=False
    )
    calls = []
    monkeypatch.setattr(runner, "PatchcorePredictor", lambda *a, **kw: calls.append(kw))

    def fake_score(manifest, dest, ckpt, cache, factory, version, chunk):
        factory()
        return {
            int(r.frame_id): float(
                (r.frame_id - 99) * 10
                if r.frame_id >= 100
                else 40
                if r.label == 0
                else 70
            )
            for r in manifest.itertuples()
        }

    monkeypatch.setattr(runner, "score_cached", fake_score)
    fixture_versions = {
        name: "test-fixture" for name in ("anomalib", "torch", "torchvision")
    }
    monkeypatch.setattr(runner, "version", fixture_versions.__getitem__)
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(set_num_threads=lambda n: None)
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_robustness",
            "--dest",
            str(destination),
            "--source",
            str(source),
            "--config",
            str(config),
            "--output",
            str(output),
            "--work-dir",
            str(tmp_path / "temporary"),
            "--calibration-manifest",
            str(tmp_path / "cal.csv"),
            "--training-manifest",
            str(tmp_path / "train.csv"),
            "--conditions",
            "motion_9",
        ],
    )
    runner.main()
    result = pd.read_csv(output / "comparison.csv")
    assert set(result.policy) == {"source_v1", "v3_normal_validation"}
    assert len(result) == 60
    assert all(c["image_size"] == 512 and not c["pre_trained"] for c in calls)
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "complete"
    identity = json.loads((output / "identity.json").read_text())
    assert json.loads(identity["model_version"])["versions"] == fixture_versions


def test_reviewed_device_parity_preserves_outlier_and_requires_opt_in():
    from experiments.run_robustness import compare_device_scores

    values = np.linspace(20, 80, 2700)
    labels = (np.arange(2700) % 3 == 0).astype(int)
    actual = values.copy()
    actual[2000] -= 0.076912
    args = (np.arange(2700), labels, values, actual, {"caution": 48.28, "halt": 49.95})
    strict = compare_device_scores(*args)
    assert not strict["passed"] and not strict["strict_passed"]
    reviewed = compare_device_scores(*args, allow_reviewed_drift=True)
    assert reviewed["passed"] and not reviewed["strict_passed"]
    assert reviewed["outliers"][0]["frame_id"] == 2000
    np.testing.assert_array_equal(actual, args[3])


@pytest.mark.parametrize("mode", ["decision", "large", "widespread", "ranking"])
def test_reviewed_device_parity_rejects_material_changes(mode):
    from experiments.run_robustness import compare_device_scores

    values = np.linspace(20, 80, 2700)
    labels = (np.arange(2700) % 3 == 0).astype(int)
    actual = values.copy()
    thresholds = {"caution": 48.28, "halt": 49.95}
    if mode == "decision":
        thresholds["halt"] = values[2000] - 0.01
        actual[2000] -= 0.076
    elif mode == "large":
        actual[2000] -= 0.3
    elif mode == "widespread":
        actual[1800:1810] -= 0.02
    else:
        values[:] = 50
        values[0] = 50.01
        actual = values.copy()
        actual[0] = 49.99
    assert not compare_device_scores(
        np.arange(2700), labels, values, actual, thresholds, True
    )["passed"]


def test_runner_update_allows_only_reviewed_code_change(tmp_path):
    import json
    from experiments.run_robustness import accept_runner_update

    path = tmp_path / "identity.json"
    manifest = tmp_path / "bundle_manifest.json"
    old = {"runner_sha256": "old", "checkpoint_sha256": "weights"}
    path.write_text(json.dumps(old))
    manifest.write_text(
        json.dumps({"files": {"experiments/run_robustness.py": {"sha256": "old"}}})
    )
    new = {**old, "runner_sha256": "new"}
    with pytest.raises(ValueError):
        accept_runner_update(path, new, False, manifest)
    with pytest.raises(ValueError):
        accept_runner_update(
            path, {**new, "checkpoint_sha256": "changed"}, True, manifest
        )
    accept_runner_update(path, new, True, manifest)
    assert json.loads((tmp_path / "initial_identity.json").read_text()) == old
