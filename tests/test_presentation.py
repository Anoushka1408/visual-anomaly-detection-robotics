from experiments.presentation import explain


def response(raw, final, flags):
    return dict(
        score=44.812,
        state=raw,
        fsm_state=raw,
        final_state=final,
        thresholds=dict(caution=56.061, halt=60.552),
        quality=dict(flags=flags),
        reason="Camera image looks degraded" if flags else "",
    )


def test_quality_warning_is_not_described_as_anomaly_detection():
    text = explain(response("NORMAL", "CAUTION", ["too dark"]))
    assert "below Caution" in text
    assert "raised the final flag from NORMAL to CAUTION" in text
    assert "no temporal smoothing or persistence" in text


def test_clear_image_has_no_invented_quality_or_temporal_reason():
    text = explain(response("NORMAL", "NORMAL", []))
    assert "No camera-quality warning" in text
    assert "did not change the final flag" in text


def test_research_scenes_use_the_chart_checkpoint_and_threshold():
    import hashlib, io, json, zipfile
    from pathlib import Path
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    folder = root / "app/static/images"
    data = json.loads((folder.parent / "research_scenarios.json").read_text())
    with zipfile.ZipFile(root / "results/evidence.zip") as z:
        f = pd.read_csv(io.BytesIO(z.read("training_growth/2400/validation.csv")))
        f = pd.concat(
            [f, pd.read_csv(z.open("training_growth/2400/test.csv"))], ignore_index=True
        )
        fit = json.loads(z.read("training_growth/2400/fit.json"))
    assert data["checkpoint_sha256"] == fit["checkpoint_sha256"]
    assert data["threshold"] == float(
        np.percentile(f.loc[f.split == "val", "score"], 95)
    )
    assert len(data["cases"]) == 4
    assert any(c["outcome"] == "Missed labelled anomaly" for c in data["cases"])
    for c in data["cases"]:
        row = f[(f.split == "test") & (f.source_frame_id == c["source_frame_id"])].iloc[
            0
        ]
        assert (
            hashlib.sha256((folder / c["source_image"]).read_bytes()).hexdigest()
            == row.sha256
        )
        assert c["label"] == row.label
        np.testing.assert_allclose(c["score"], row.score, rtol=1e-4, atol=0.002)
        assert c["flag"] == ("ANOMALY" if c["score"] >= data["threshold"] else "NORMAL")


def test_demo_selection_uses_verified_test_images_and_matching_models():
    import hashlib
    import json
    import zipfile
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "app/static/demo_scenarios.json").read_text())
    config = json.loads((root / "app/config.json").read_text())
    profiles = {row["id"]: row for row in config["live_models"]}
    cases = data["cases"]
    assert len(cases) == 15
    assert len({row["sha256"] for row in cases}) == 15
    with zipfile.ZipFile(root / "results/evidence.zip") as archive:
        test = pd.read_csv(archive.open("training_growth/2400/test.csv"))
        training = pd.read_csv(
            archive.open("training_growth/training/training_expansion.csv")
        )
        training_hashes = set(training["sha256"])
        for row in cases:
            digest = hashlib.sha256(
                (root / "app/static/images" / row["file"]).read_bytes()
            ).hexdigest()
            assert digest == row["sha256"]
            assert row["split"] == "test"
            assert row["verified"]["model_id"] == row["model_id"]
            if row["group"] == "robot":
                assert digest not in training_hashes
                source = test[test.sha256 == digest].iloc[0]
                assert source.label == row["annotation"]
                assert abs(source.score - row["verified"]["score"]) < 0.002
                score = row["verified"]["score"]
                raw = (
                    "HALT"
                    if score >= config["halt"]
                    else "CAUTION"
                    if score >= config["caution"]
                    else "NORMAL"
                )
                assert row["verified"]["raw_state"] == raw
                assert all(
                    not model or profiles[model]["dataset"] == "robot"
                    for model in row["compatible_models"]
                )
            else:
                category = row["category"]
                source = pd.read_csv(
                    archive.open(f"mvtec_reference/{category}/manifest.csv")
                )
                matches = source[source.image_sha256 == digest]
                assert set(matches.split) == {"test"}
                assert row["compatible_models"] == [f"mvtec_{category}"]
                assert profiles[row["model_id"]]["dataset"] == "industrial"
    robot = [row for row in cases if row["group"] == "robot"]
    assert {row["verified"]["final_state"] for row in robot} == {
        "NORMAL",
        "CAUTION",
        "HALT",
    }
    assert sum(row["annotation"] == 7 for row in robot) == 2
    assert any(
        row["truth"] == "Hazard" and row["verified"]["raw_state"] == "NORMAL"
        for row in robot
    )
    assert any(
        row["truth"] == "Normal" and row["verified"]["raw_state"] == "HALT"
        for row in robot
    )


def test_presentation_replay_preserves_demo_predictions_and_provenance():
    import base64
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    replay = json.loads((root / "app/static/presentation_replay.json").read_text())
    cases = json.loads((root / "app/static/demo_scenarios.json").read_text())["cases"]
    config = json.loads((root / "app/config.json").read_text())
    models = {p["id"]: p for p in config["live_models"]}
    assert set(replay["frames"]) == {c["id"] for c in cases}
    for case in cases:
        frame = replay["frames"][case["id"]]
        result = frame["prediction"]
        profile = models.get(case["model_id"], config)
        assert frame["case"] == case
        assert frame["checkpoint_sha256"] == profile["checkpoint_sha256"]
        assert abs(result["score"] - case["verified"]["score"]) < 0.002
        assert result["state"] == case["verified"]["raw_state"]
        assert (result.get("decision_label") or result["final_state"]) == case["verified"]["final_state"]
        assert result["detector"] != "mock"
        for name in ("crop_png", "heatmap_png"):
            assert base64.b64decode(result[name]).startswith(b"\x89PNG\r\n\x1a\n")
    assert set(replay["comparisons"]) == {"robot-16899", "robot-310"}
    for key, frame in replay["comparisons"].items():
        assert frame["checkpoint_sha256"] == models["robot_pc_512_600"]["checkpoint_sha256"]
        result = frame["prediction"]
        assert result["score"] < result["thresholds"]["halt"]
        assert replay["frames"][key]["prediction"]["state"] == "HALT"


def test_gallery_variants_match_images_models_and_corridor_test_scores():
    import csv
    import hashlib
    import io
    import json
    from pathlib import Path
    from zipfile import ZipFile

    root = Path(__file__).resolve().parents[1]
    static = root / "app/static"
    config = json.loads((root / "app/config.json").read_bytes())
    profiles = {model["id"]: model for model in config["live_models"]}
    profiles[""] = config
    original = json.loads((static / "presentation_replay.json").read_bytes())["frames"]
    variants = json.loads((static / "scene_variants.json").read_bytes())
    assert original.keys().isdisjoint(variants)
    with ZipFile(root / "results/evidence.zip") as archive:
        scores = archive.read("training_growth/2400/test.csv").decode()
    test = {row["sha256"]: row for row in csv.DictReader(io.StringIO(scores))}
    for key, frame in variants.items():
        scene, prediction = frame["case"], frame["prediction"]
        assert key == scene["id"]
        image = (static / "images" / scene["file"]).read_bytes()
        assert hashlib.sha256(image).hexdigest() == scene["sha256"]
        assert frame["checkpoint_sha256"] == profiles[scene["model_id"]]["checkpoint_sha256"]
        assert prediction["detector"] != "mock"
        if scene["category"] == "Corridors" and scene["model_id"] == "":
            row = test[scene["sha256"]]
            assert (scene["truth"] == "Normal") == (row["label"] == "0")
            assert abs(prediction["score"] - float(row["score"])) < 0.002
