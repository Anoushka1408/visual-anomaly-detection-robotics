import pandas as pd
import pytest
from experiments.transfer import transfer_metrics


def test_threshold_uses_only_source_normal_validation():
    rows = [
        dict(scenario="Corridors", split="val", label=0, score=s)
        for s in [1.0, 2.0, 3.0]
    ]
    for scenario in ["Corridors", "Factory", "Tunnel"]:
        rows.extend(
            [
                dict(scenario=scenario, split="test", label=0, score=1.0),
                dict(scenario=scenario, split="test", label=1, score=5.0),
            ]
        )
    frame = pd.DataFrame(rows)
    result = transfer_metrics(frame)
    assert result.threshold.tolist() == pytest.approx([2.9] * 3)
    assert (result.auroc == 1).all() and (result.auroc_change_vs_corridors == 0).all()
    frame.loc[frame.scenario == "Factory", "score"] = 100.0
    changed = transfer_metrics(frame)
    assert changed.threshold.tolist() == pytest.approx([2.9] * 3)
    assert (
        changed.loc[changed.scenario == "Factory", "false_positive_rate"].iloc[0] == 1
    )


def test_target_calibration_rejected():
    with pytest.raises(ValueError, match="Corridors"):
        transfer_metrics(
            pd.DataFrame([dict(scenario="Factory", split="val", label=0, score=1.0)])
        )


def test_cosine_memory_is_scale_invariant_and_uses_nearest_normal():
    import numpy as np
    from experiments.transfer import cosine_scores

    memory = np.array([[1.0, 0.0], [0.0, 2.0]])
    query = np.array([[7.0, 0.0], [-1.0, 0.0]])
    np.testing.assert_allclose(cosine_scores(memory, query), [0.0, 1.0])
    with pytest.raises(ValueError, match="Invalid"):
        cosine_scores(memory, np.zeros((1, 2)))


@pytest.fixture
def full_scores():
    import numpy as np

    count = 2040 + 17971
    return pd.DataFrame(
        dict(
            scenario=["Corridors"] * count,
            split=["val"] * 2040 + ["test"] * 17971,
            source_frame_id=list(range(2040)) + list(range(17971)),
            label=[0] * 2040 + [i % 3 for i in range(17971)],
            score=np.arange(count, dtype=float) / count,
        )
    )


def test_full_comparison_pairs_ids_across_resolutions(full_scores):
    from experiments.transfer import compare_full_corridors

    pc = full_scores.assign(path="512.jpg", sha256="a")
    ae = full_scores.sample(frac=1, random_state=0).assign(path="64.jpg", sha256="b")
    result, classes = compare_full_corridors(pc, ae)
    assert len(result) == 2 and result.frames.tolist() == [17971, 17971]
    assert result.auroc.iloc[0] == result.auroc.iloc[1]
    assert set(classes.class_id) == {1, 2}
    changed = ae.copy()
    changed.loc[changed.split == "test", "score"] = 99
    altered, _ = compare_full_corridors(pc, changed)
    assert result.threshold.tolist() == altered.threshold.tolist()


@pytest.mark.parametrize("problem", ["missing", "duplicate", "label"])
def test_full_comparison_rejects_mismatched_frames(full_scores, problem):
    from experiments.transfer import compare_full_corridors

    changed = full_scores.copy()
    if problem == "missing":
        changed = changed.iloc[:-1]
    elif problem == "duplicate":
        changed.loc[changed.index[-1], "source_frame_id"] = 0
    else:
        changed.loc[changed.index[-1], "label"] = 8
    with pytest.raises(ValueError):
        compare_full_corridors(full_scores, changed)


def test_incomplete_autoencoder_export_is_rejected(tmp_path):
    import json
    import zipfile
    from experiments.transfer import load_full_autoencoder

    path = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("run.json", json.dumps({"status": "paused"}))
        z.writestr("protocol.json", "{}")
    with pytest.raises(ValueError, match="not completed"):
        load_full_autoencoder(path)


def test_full_error_audit_accounts_for_every_test_frame(full_scores):
    from experiments.transfer import full_error_audit

    confusion, errors, overlap, candidates = full_error_audit(
        full_scores, full_scores.sample(frac=1, random_state=4)
    )
    assert (
        confusion[
            ["true_negative", "false_positive", "false_negative", "true_positive"]
        ].sum(axis=1)
        == 17971
    ).all()
    assert overlap.frames.sum() == 17971
    assert (overlap.patchcore_flag == overlap.autoencoder_flag).all()
    for row in confusion.itertuples():
        rows = errors[errors.method == row.method]
        assert rows.loc[rows.class_id == 0, "errors"].sum() == row.false_positive
        assert rows.loc[rows.class_id != 0, "errors"].sum() == row.false_negative
    assert candidates.groupby("label").size().max() <= 10


def test_resolution_patch_sampling_is_local_deterministic_and_unique():
    torch = pytest.importorskip("torch")
    from experiments.run_resolution import patch_indices

    state = torch.get_rng_state().clone()
    first = patch_indices(1024, 256, 42)
    assert torch.equal(first, patch_indices(1024, 256, 42))
    assert len(first.unique()) == 256
    assert torch.equal(torch.get_rng_state(), state)
    assert not torch.equal(first, patch_indices(1024, 256, 43))
    with pytest.raises(ValueError):
        patch_indices(128, 256, 42)


def test_resolution_training_cannot_include_hazards(tmp_path):
    from experiments.run_resolution import check_manifest

    frame = pd.DataFrame(
        dict(
            frame_id=range(600),
            source_frame_id=range(600),
            scenario=["Corridors"] * 600,
            split=["train"] * 600,
            label=[0] * 599 + [1],
            path=["missing.jpg"] * 600,
            sha256=["x"] * 600,
        )
    )
    with pytest.raises(ValueError, match="600 normal"):
        check_manifest(frame, tmp_path, training=True)


@pytest.mark.parametrize("kwargs", [{"image_size": 64}, {"accelerator": "tpu"}])
def test_serving_benchmark_rejects_unsupported_configuration(kwargs):
    from app.detectors import PatchcoreDetector

    with pytest.raises(ValueError):
        PatchcoreDetector("unused.ckpt", "unused", **kwargs)


@pytest.mark.parametrize("status", ["paused", "running"])
def test_incomplete_resolution_export_rejected(tmp_path, status):
    import json
    import zipfile
    from experiments.transfer import load_resolution_comparison

    archive = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("resolution_comparison/run.json", json.dumps({"status": status}))
    with pytest.raises(ValueError, match="incomplete"):
        load_resolution_comparison(archive)


def test_resolution_changed_protocol_rejected(tmp_path):
    import json
    import zipfile
    from experiments.transfer import load_resolution_comparison

    archive = tmp_path / "modified.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(
            "resolution_comparison/run.json",
            json.dumps(
                {
                    "status": "resolution_comparison_complete",
                    "protocol_sha256": "0" * 64,
                }
            ),
        )
        z.writestr("resolution_comparison/protocol.json", "{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_resolution_comparison(archive)
