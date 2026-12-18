import pandas as pd
import pytest

from experiments.run_autoencoder import smoke_manifest, verified_source


def manifest():
    rows = []
    for split, label in [("train", 0), ("val", 0), ("test", 0), ("test", 1)]:
        for _ in range(3):
            rows.append(
                dict(frame_id=len(rows), scenario="Corridors", split=split, label=label)
            )
    rows.append(dict(frame_id=99, scenario="Factory", split="test", label=1))
    return pd.DataFrame(rows)


def test_smoke_selects_only_source_and_is_order_independent():
    frame = manifest()
    expected = smoke_manifest(frame, 2).reset_index(drop=True)
    actual = smoke_manifest(frame.sample(frac=1, random_state=4), 2).reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(actual, expected)
    assert len(actual) == 8 and set(actual.scenario) == {"Corridors"}
    assert set(actual[actual.split == "test"].label) == {0, 1}


def test_hazard_training_is_rejected():
    frame = manifest()
    frame.loc[0, "label"] = 1
    with pytest.raises(ValueError, match="Only normal"):
        smoke_manifest(frame, 2)


def test_incomplete_smoke_groups_are_rejected():
    with pytest.raises(ValueError, match="Insufficient"):
        smoke_manifest(manifest().query("label == 0"), 2)


def test_tampered_source_is_never_executed(tmp_path):
    path = tmp_path / "model.py"
    path.write_text("raise RuntimeError('should never execute')")
    with pytest.raises(ValueError, match="checksum"):
        verified_source(path, offline=True)


def test_offline_missing_source_does_not_download(tmp_path):
    with pytest.raises(ValueError, match="not cached"):
        verified_source(tmp_path / "missing.py", offline=True)


@pytest.fixture
def paired_scores():
    rows = []
    for i, (split, label, score) in enumerate(
        [("val", 0, 0.1), ("val", 0, 0.2), ("test", 0, 0.15), ("test", 1, 0.9)]
    ):
        rows.append(
            dict(
                frame_id=i,
                source_frame_id=i,
                scenario="Corridors",
                split=split,
                label=label,
                path=f"{split}/{i}.jpg",
                sha256=str(i) * 64,
                score=score,
            )
        )
    return pd.DataFrame(rows)


def test_comparison_matches_by_frame_identity_not_row_order(paired_scores):
    from experiments.run_autoencoder import compare_scores

    result = compare_scores(paired_scores.sample(frac=1, random_state=0), paired_scores)
    assert len(result) == 2 and set(result.auroc) == {1.0}
    assert result.threshold.iloc[0] == result.threshold.iloc[1]


@pytest.mark.parametrize(
    "column,value", [("sha256", "x" * 64), ("label", 0), ("split", "val")]
)
def test_comparison_rejects_mismatched_inputs(paired_scores, column, value):
    from experiments.run_autoencoder import compare_scores

    changed = paired_scores.copy()
    changed.loc[3, column] = value
    with pytest.raises(ValueError, match="differ"):
        compare_scores(changed, paired_scores)


def test_reference_manifest_hash_is_required(tmp_path):
    import json
    from zipfile import ZipFile
    from experiments.run_autoencoder import matched_reference

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("modified")
    archive = tmp_path / "evidence.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(
            "scenario_transfer/identity.json", json.dumps({"manifest_sha256": "wrong"})
        )
    with pytest.raises(ValueError, match="different manifest"):
        matched_reference(manifest, archive)


def test_full_budget_is_exact():
    from experiments.run_autoencoder import epoch_presentations

    counts = epoch_presentations(2000000, 25844)
    assert len(counts) == 78 and counts[-1] == 10012
    assert sum(counts) == 2000000
    with pytest.raises(ValueError):
        epoch_presentations(0, 2)


def test_s8_members_are_verified_before_use():
    import io
    import zipfile
    from experiments.scenario_data import s8_plan, unpack_member

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for split in ["train_set", "validation_set", "test_set"]:
            archive.writestr(
                f"Corridors v1.0/s8_frames/{split}/000000_64_64.jpg", b"image pixels"
            )
    raw = stream.getvalue()
    with zipfile.ZipFile(stream) as archive:
        infos = archive.infolist()
        plan = s8_plan(infos, pd.DataFrame({"frame_id": [0], "label": [1]}))
        assert set(plan.split) == {"train", "val", "test"}
        assert plan.loc[plan.split != "test", "label"].eq(0).all()
        assert unpack_member(raw, infos[0].header_offset, infos[0]) == b"image pixels"
        infos[0].CRC += 1
        with pytest.raises(ValueError, match="checksum"):
            unpack_member(raw, infos[0].header_offset, infos[0])


def test_byte_range_rejects_server_returning_full_archive(monkeypatch):
    import experiments.scenario_data as module

    class Response:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, *args):
            raise AssertionError("Must not download full archive")

    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="byte range"):
        module.fetch_range("https://example.test/?x=1", 0, 20)


def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import json
    import sys
    import experiments.run_autoencoder as module

    frame = manifest().query("scenario == 'Corridors'").copy()
    frame["path"] = frame.frame_id.astype(str) + ".jpg"
    dest = tmp_path / "data"
    dest.mkdir()
    frame.to_csv(dest / "manifest.csv", index=False)
    reference = tmp_path / "reference.zip"
    reference.write_bytes(b"test")
    monkeypatch.setattr(module, "validate_transfer_manifest", lambda *a: None)
    monkeypatch.setattr(module, "matched_reference", lambda *a: frame)
    monkeypatch.setattr(
        module, "compare_scores", lambda *a: pd.DataFrame({"checked": [True]})
    )
    monkeypatch.setattr(module, "verified_source", lambda *a: "fixture")
    monkeypatch.setattr(module, "load_model", lambda *a: torch.nn.Conv2d(3, 3, 1))
    monkeypatch.setattr(
        module,
        "image_tensor",
        lambda path: torch.ones(3, 4, 4) * (int(path.stem) + 1) / 10,
    )

    def run(output, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "runner",
                "--train",
                "--epochs",
                "3",
                "--batch",
                "2",
                "--dest",
                str(dest),
                "--reference",
                str(reference),
                "--output",
                str(output),
                *extra,
            ],
        )
        module.main()

    continuous, resumed = tmp_path / "continuous", tmp_path / "resumed"
    run(continuous)
    run(resumed, "--epochs-this-session", "1")
    assert json.loads((resumed / "run.json").read_text())["status"] == "paused"
    assert not (resumed / "scores.csv").exists()
    run(resumed, "--resume")
    pd.testing.assert_frame_equal(
        pd.read_csv(continuous / "history.csv"), pd.read_csv(resumed / "history.csv")
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(continuous / "scores.csv"), pd.read_csv(resumed / "scores.csv")
    )
    for key, value in torch.load(continuous / "best.pt", weights_only=True).items():
        assert torch.equal(
            value, torch.load(resumed / "best.pt", weights_only=True)[key]
        )
