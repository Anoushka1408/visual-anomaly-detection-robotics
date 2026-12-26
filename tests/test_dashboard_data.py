import hashlib
import json
from pathlib import Path
from experiments.dashboard_data import build

ROOT = Path(__file__).resolve().parents[1]


def test_displayed_findings_match_preserved_evidence_and_include_losses():
    data = build(ROOT / "results/evidence.zip")

    # Pandas/NumPy versions may parse the final decimal bit differently.
    # Keep identities, strings and counts exact; allow only numerical roundoff.
    def compare(saved, rebuilt):
        if isinstance(saved, dict):
            assert saved.keys() == rebuilt.keys()
            for key in saved:
                compare(saved[key], rebuilt[key])
        elif isinstance(saved, list):
            assert len(saved) == len(rebuilt)
            for a, b in zip(saved, rebuilt):
                compare(a, b)
        elif isinstance(saved, float):
            import math

            assert math.isclose(saved, rebuilt, rel_tol=1e-12, abs_tol=1e-12)
        else:
            assert saved == rebuilt

    compare(json.loads((ROOT / "app/static/findings.json").read_text()), data)
    low, pc, dino, higher = data["models"]
    assert round((pc["recall"] - low["recall"]) * data["hazard_frames"]) == 730
    assert (
        round(
            (low["false_positive_rate"] - pc["false_positive_rate"])
            * data["normal_frames"]
        )
        == 182
    )
    assert dino["false_positive_rate"] > pc["false_positive_rate"]
    assert higher["recall"] < dino["recall"]
    water = next(c for c in data["classes"] if c["name"] == "Water")
    assert water["dino"] < water["patchcore"]
    assert "pending" in data["pending"]


def test_example_files_match_attributed_provenance():
    folder = ROOT / "app/static/images"
    record = json.loads((folder.parent / "research_scenarios.json").read_text())
    assert record["license"] == "CC BY 4.0"
    for row in record["cases"]:
        assert (
            hashlib.sha256((folder / row["source_image"]).read_bytes()).hexdigest()
            == row["image_sha256"]
        )


def test_binary_metrics_have_correct_confusion_denominators():
    from experiments.metrics import binary_metrics

    result = binary_metrics([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2], 0.5)
    assert [result[k] for k in ["tp", "fp", "fn", "tn"]] == [1, 1, 1, 1]
    for key in [
        "precision",
        "recall",
        "f1",
        "miss_rate",
        "specificity",
        "balanced_accuracy",
    ]:
        assert result[key] == 0.5
    none = binary_metrics([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2], 0.95)
    assert none["precision"] == 0 and none["recall"] == 0 and none["f1"] == 0
    assert none["tn"] == 2 and none["fn"] == 2


def test_sensitivity_candidate_retains_costs_and_ranking():
    data = build(ROOT / "results/evidence.zip")
    control, candidate = data["sensitivity"]
    assert candidate["tp"] - control["tp"] == 517
    assert candidate["fp"] - control["fp"] == 462
    assert candidate["f1"] > control["f1"]
    assert candidate["precision"] < control["precision"]
    assert candidate["auroc"] == control["auroc"]
    assert candidate["average_precision"] == control["average_precision"]


def test_industrial_review_reproduces_from_archived_validation_and_test_scores():
    import io, zipfile
    import numpy as np
    import pandas as pd
    from experiments.metrics import binary_metrics

    data = json.loads((ROOT / "app/static/mvtec_findings.json").read_text())
    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        original = json.loads(z.read("mvtec_policy_review/review.json"))
        assert {k: data[k] for k in original} == original
        val = pd.read_csv(
            io.BytesIO(z.read("mvtec_policy_review/validation_scores.csv"))
        )
        for row in data["categories"]:
            test = pd.read_csv(
                io.BytesIO(
                    z.read(f"mvtec_reference/{row['category']}/clean_scores.csv")
                )
            )
            v = val[val.category == row["category"]]
            threshold = float(np.percentile(v.score, int(row["policy"][1:])))
            assert np.isclose(threshold, row["threshold"], rtol=0, atol=1e-10)
            metrics = binary_metrics(test.label, test.score, threshold)
            for k, value in metrics.items():
                assert np.isclose(value, row[k], rtol=0, atol=1e-10)
            assert row["tp"] + row["fp"] + row["fn"] + row["tn"] == row["test_images"]
        carpet = [r for r in data["categories"] if r["category"] == "carpet"]
        assert carpet[1]["fp"] == carpet[0]["fp"] - 3
        assert carpet[1]["fn"] == carpet[0]["fn"] + 1
        cable = [r for r in data["categories"] if r["category"] == "cable"]
        assert cable[1]["f1"] < cable[0]["f1"]


def test_study_populations_and_temporal_totals_match_archived_rows():
    import io, zipfile
    import pandas as pd

    data = build(ROOT / "results/evidence.zip")
    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        transfer = pd.read_csv(io.BytesIO(z.read("scenario_comparison/comparison.csv")))
        assert data["transfer"] == transfer.to_dict("records")
        target = [r for r in data["transfer"] if r["scenario"] != "Corridors"]
        assert len(target) == 4 and all(r["false_positive_rate"] == 1 for r in target)
        folds = pd.read_csv(io.BytesIO(z.read("halt_f1_retrospective/comparison.csv")))
        for row in data["temporal"]:
            part = folds[folds.rule == row["rule"]]
            for k in ["tp", "fp", "fn", "tn", "false_halt_episodes"]:
                assert row[k] == int(part[k].sum())
            assert row["frames"] == 2700
            assert (
                abs(
                    row["halt_f1"]
                    - 2 * row["tp"] / (2 * row["tp"] + row["fp"] + row["fn"])
                )
                < 1e-10
            )
        assert len(data["delays"]) == 4
        assert {r["method"] for r in data["robustness"]} == {"raw", "mean"}
        assert len({r["condition"] for r in data["robustness"]}) == 9


def test_autoencoder_baseline_is_recomputed_not_a_published_number():
    import io, zipfile
    import pandas as pd
    import numpy as np
    from experiments.metrics import binary_metrics

    data = build(ROOT / "results/evidence.zip")
    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        frame = pd.read_csv(io.BytesIO(z.read("autoencoder_full_budget/scores.csv")))
    val = frame[frame.split == "val"]
    test = frame[frame.split == "test"]
    metrics = binary_metrics(
        (test.label != 0).astype(int), test.score, float(np.percentile(val.score, 95))
    )
    for key, value in metrics.items():
        assert np.isclose(value, data["autoencoder"][key], atol=1e-10)
    assert data["autoencoder"]["training_images"] == 25844
    assert "not fully reproduced" in data["autoencoder"]["scope"]


def test_training_growth_verified_metrics_and_nonhuman_subgroups():
    data = build(ROOT / "results/evidence.zip")["training_growth"]
    baseline, middle, expanded = data["models"]
    assert baseline["fn"] == 1845 and expanded["fn"] == 1191
    assert expanded["fp"] - baseline["fp"] == 187
    assert baseline["auroc"] < middle["auroc"] < expanded["auroc"]
    assert all(r["memory_bytes"] == 37748736 for r in data["models"])
    for group in data["paired"]:
        rows = [r for r in data["subsets"] if r["name"] == group["name"]]
        assert (
            group["recovered"] - group["newly_missed"] == rows[-1]["tp"] - rows[0]["tp"]
        )
    nonhuman = [
        r for r in data["subsets"] if r["name"] == "Human-labelled frames excluded"
    ]
    assert all(r["hazard_frames"] == 7184 for r in nonhuman)
    assert nonhuman[-1]["recall"] > nonhuman[0]["recall"]
    assert "recovered exactly" in data["checkpoint_status"]
    assert "used by the live demo" in data["checkpoint_status"]


def test_growth_scenarios_match_verified_source_images_and_keep_failures():
    data = build(ROOT / "results/evidence.zip")["training_growth"]
    assert len(data["examples"]) == 4
    for example in data["examples"]:
        raw = (ROOT / "app/static/images" / example["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == example["sha256"]
        for output in example["outputs"]:
            assert (output["flag"] == "Anomaly") == (
                output["score"] >= output["threshold"]
            )
    miss = data["examples"][2]
    assert miss["expected"] == "Hazard" and all(
        r["flag"] == "Normal"
        for r in miss["outputs"]
        if r["training_images"] in [600, 2400]
    )
    false_alarm = data["examples"][3]
    assert (
        false_alarm["expected"] == "Normal"
        and false_alarm["outputs"][-1]["flag"] == "Anomaly"
    )


def test_growth_review_rejects_modified_reported_metric():
    import io, zipfile
    import pandas as pd
    import pytest
    from experiments.dashboard_data import training_growth_review

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as archive:

        class ModifiedArchive:
            def read(self, name):
                raw = archive.read(name)
                if name == "training_growth/comparison.csv":
                    frame = pd.read_csv(io.BytesIO(raw))
                    frame.loc[0, "f1"] = 0.99
                    return frame.to_csv(index=False).encode()
                return raw

        with pytest.raises(AssertionError):
            training_growth_review(ModifiedArchive())


def test_appearance_controls_match_scores_and_have_same_budgets():
    data = build(ROOT / "results/evidence.zip")
    controls = data["appearance_controls"]["models"]
    assert len(controls) == 4
    assert {r["training_images"] for r in controls} == {600, 2400}
    for r in controls:
        assert sum(r[k] for k in ["tp", "fp", "tn", "fn"]) == 17971
    assert max(r["auroc"] for r in controls) < min(
        r["auroc"] for r in data["training_growth"]["models"]
    )


def test_nearest_normal_distance_uses_only_the_supplied_memory():
    import numpy as np
    import pytest
    from experiments.dashboard_data import nearest_normal_distance

    memory = np.array([[0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(
        nearest_normal_distance([[0, 0], [0.5, 0.5], [1, 1]], memory, batch=1),
        [0, 0.5, 0],
    )
    with pytest.raises(ValueError):
        nearest_normal_distance([[np.nan, 0]], memory)


def test_defect_bands_and_top_pixel_pooling():
    import numpy as np
    from experiments.run_mvtec import defect_size_band, pooled_map_scores

    assert [defect_size_band(v) for v in [0, 0.01, 0.05, 0.051]] == [
        "outside_crop",
        "up_to_1_percent",
        "1_to_5_percent",
        "over_5_percent",
    ]
    maps = np.arange(100, dtype=float).reshape(1, 10, 10)
    assert pooled_map_scores(maps).item() == 99
    assert pooled_map_scores(maps, 0.02).item() == 98.5


def test_industrial_size_counts_and_illustrations_are_traceable():
    import io, zipfile
    import pandas as pd
    from experiments.dashboard_data import build_industrial

    data = build_industrial(ROOT / "results/evidence.zip")
    assert data == json.loads((ROOT / "app/static/mvtec_findings.json").read_text())
    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        frame = pd.read_csv(io.BytesIO(z.read("mvtec_localization/per_image.csv")))
        for row in data["localization"]["size_groups"]:
            part = frame[
                (frame.category == row["category"])
                & (frame.area_band == row["area_band"])
            ]
            assert (
                len(part) == row["images"] and int(part.flag.sum()) == row["detected"]
            )
        for row in data["localization"]["illustrations"]["examples"]:
            assert (
                hashlib.sha256(
                    (ROOT / "app/static/images" / row["file"]).read_bytes()
                ).hexdigest()
                == row["asset_sha256"]
            )
            source = frame[frame.image_sha256 == row["image_sha256"]].iloc[0]
            assert (
                source.mask_sha256 == row["mask_sha256"]
                and source.crop_defect_fraction <= 0.01
            )
    for category in ["bottle", "cable", "carpet"]:
        rows = [r for r in data["pooling"]["comparison"] if r["category"] == category]
        if category == "cable":
            assert (
                rows[1]["tp"] - rows[0]["tp"] == 2
                and rows[1]["fp"] - rows[0]["fp"] == -1
            )
        if category == "bottle":
            assert rows[1]["fp"] - rows[0]["fp"] == 1


def test_roc_alarm_ceilings_handle_ties_and_perfect_ranking():
    import numpy as np
    import pytest
    from experiments.metrics import alarm_budget_metrics

    perfect = alarm_budget_metrics([0, 0, 1, 1], [0, 0.1, 0.9, 0.8])
    assert all(r["recall"] == 1 and r["fp"] == 0 for r in perfect["points"])
    assert perfect["standardized_partial_auroc05"] == 1
    tied = alarm_budget_metrics([0, 0, 1, 1], [1, 1, 1, 1])
    assert all(r["recall"] == 0 and r["fp"] == 0 for r in tied["points"])
    assert tied["standardized_partial_auroc05"] == 0.5
    with pytest.raises(ValueError):
        alarm_budget_metrics([0, 1], [0, np.nan])


def test_alarm_comparison_keeps_all_seeds_and_obeys_false_alarm_budget():
    data = build(ROOT / "results/evidence.zip")["alarm_budget"]
    assert len(data["models"]) == 12
    assert len([r for r in data["models"] if r["name"].startswith("DINOv2")]) == 3
    for model in data["models"]:
        assert len(model["points"]) == 3
        last = -1
        for point in model["points"]:
            assert point["actual_false_positive_rate"] <= point["false_alarm_ceiling"]
            assert point["fp"] <= int(
                point["false_alarm_ceiling"] * data["normal_frames"]
            )
            assert point["recall"] >= last
            last = point["recall"]
    assert (
        "test labels" in data["scope"] and "No threshold is deployed" in data["scope"]
    )


def test_paired_review_preserves_difficulty_counts_and_published_context():
    import io
    import zipfile
    import pandas as pd
    from experiments.dashboard_data import load_evaluation_review

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        review = load_evaluation_review(z)
        protocol = json.loads(z.read("evaluation_review/protocol.json"))
        metadata = pd.read_csv(
            io.BytesIO(z.read("evaluation_review/difficulty_metadata.csv"))
        )
        scores = pd.read_csv(io.BytesIO(z.read("training_growth/2400/test.csv")))
        validation = pd.read_csv(
            io.BytesIO(z.read("training_growth/2400/validation.csv"))
        )
        from experiments.metrics import normal_threshold

        threshold = normal_threshold(validation.score, 95)
        joined = scores.merge(
            metadata,
            left_on="source_frame_id",
            right_on="source_frame_id",
            validate="one_to_one",
            suffixes=("", "_original"),
        )
        assert (joined.label == joined.label_original).all()
        for row in review["difficulty"]:
            part = joined[(joined.label != 0) & (joined.difficulty == row["code"])]
            assert len(part) == row["frames"]
            assert int((part.score >= threshold).sum()) == row["candidate_detected"]
        assert (
            sum(r["frames"] - r["candidate_detected"] for r in review["difficulty"])
            == 1191
        )
        assert review["robot"]["published_s8_auroc"] == 0.74
        assert "not accuracy" in review["robot"]["metric"]
        assert [r["category"] for r in review["industrial"]["rows"]] == [
            "bottle",
            "cable",
            "carpet",
        ]
        assert protocol["block_sizes"] == [50, 150, 450]
        for group in review["intervals"]:
            assert group["valid_replicates"] == 2000
            assert {r["metric"] for r in group["rows"]} == {
                "auroc",
                "recall",
                "false_positive_rate",
                "f1",
            }
            assert all(r["lower"] <= r["upper"] for r in group["rows"])


def test_deployed_temporal_evidence_exposes_transfer_failure():
    import zipfile
    from experiments.dashboard_data import deployed_temporal_review

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        data = deployed_temporal_review(z)
    raw = next(r for r in data["rows"] if r["method"] == "raw")
    assert data["frames"] == 2700 and data["windows"] == 18
    assert raw["halt_tp"] == 600 and raw["halt_fp"] == 1281
    assert raw["halt_frame_false_positive_rate"] == 0.61
    assert data["premature_halt_onsets"] == 5
    assert len(data["rows"]) == 10


def test_final_evaluation_keeps_model_identity_and_policy_costs_visible():
    import zipfile
    from experiments.dashboard_data import final_evaluation_review

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        review = final_evaluation_review(z)
        config = json.loads((ROOT / "app/config.json").read_text())
    assert review["runtime"]["checkpoint_sha256"] == config["checkpoint_sha256"]
    assert review["runtime"]["samples"] == 30
    assert review["runtime"]["input_image_size"] == 512
    for row in review["localization"]:
        assert row["after"]["pixel_iou"] > row["before"]["pixel_iou"]
        assert (
            row["after"]["background_false_positive_rate"]
            < row["before"]["background_false_positive_rate"]
        )
        assert row["after"]["pixel_recall"] <= row["before"]["pixel_recall"]
    assert all(r["recall"] < 0.4 for r in review["policies"])
    assert "not an approved replacement" in review["calibration_scope"]


def test_final_evaluation_replays_decisions_not_just_receipt_hashes():
    import io
    import zipfile
    import pandas as pd
    import pytest
    from experiments.dashboard_data import final_evaluation_review

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as archive:
        name = "final_evaluation/halt_f1/predictions.csv"
        predictions = pd.read_csv(io.BytesIO(archive.read(name)))
        predictions.loc[0, "state"] = (
            "HALT" if predictions.loc[0, "state"] != "HALT" else "NORMAL"
        )
        altered = predictions.to_csv(index=False).encode()
        receipt = json.loads(archive.read("final_evaluation/receipt.json"))
        receipt["files"]["halt_f1/predictions.csv"] = hashlib.sha256(
            altered
        ).hexdigest()

        class ChangedArchive:
            def namelist(self):
                return archive.namelist()

            def read(self, path):
                if path == name:
                    return altered
                if path == "final_evaluation/receipt.json":
                    return json.dumps(receipt).encode()
                return archive.read(path)

        with pytest.raises(ValueError, match="policy replay"):
            final_evaluation_review(ChangedArchive())


def test_final_gpu_keeps_all_conditions_and_rejects_missed_hazards():
    import zipfile
    import pytest
    from experiments.dashboard_data import load_final_gpu

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        data = load_final_gpu(z)
        verified = json.loads(z.read("final_gpu/verification.json"))
        assert (
            hashlib.sha256(z.read("final_gpu/verifier_source.py")).hexdigest()
            == verified["verifier_sha256"]
        )
    assert (
        data["checkpoint_sha256"]
        == json.loads((ROOT / "app/config.json").read_text())["checkpoint_sha256"]
    )
    assert len(data["rows"]) == 340
    assert data["calibration_frames"] == 2801 and data["sequence_frames"] == 2700
    assert not verified["deployment_approved"]
    assert data["parity"]["passed"] and not data["parity"]["strict_passed"]
    assert data["parity"]["decision_changes"] == {"caution": 0, "halt": 0}
    for policy in ("source_v1", "v3_normal_validation"):
        rows = [r for r in data["rows"] if r["policy"] == policy]
        assert len(rows) == 170
        for condition, schedule in [("clean", "clean")] + [
            (c, s) for c in verified["conditions"] for s in ("persistent", "burst")
        ]:
            part = [
                r
                for r in rows
                if r["condition"] == condition and r["schedule"] == schedule
            ]
            assert len(part) == 10
            assert len({(r["method"], r["window"], r["alpha"]) for r in part}) == 10
            assert all(
                r["halt_tp"] + r["halt_fn"] == 600
                and r["halt_fp"] + r["halt_tn"] == 2100
                for r in part
            )
    clean = {r["policy"]: r for r in data["clean"]}
    source, candidate = clean["source_v1"], clean["v3_normal_validation"]
    assert [source[k] for k in ("halt_tp", "halt_fp", "halt_fn", "halt_tn")] == [
        600,
        1281,
        0,
        819,
    ]
    assert [candidate[k] for k in ("halt_tp", "halt_fp", "halt_fn", "halt_tn")] == [
        42,
        7,
        558,
        2093,
    ]
    assert candidate["halt_frame_recall"] == pytest.approx(0.07)
    assert candidate["halt_frame_false_positive_rate"] == pytest.approx(7 / 2100)
    assert candidate["halt_f1"] < source["halt_f1"]
    assert candidate["auroc"] == source["auroc"]


def test_final_gpu_loader_rejects_changed_scores():
    import zipfile
    import pytest
    from experiments.dashboard_data import load_final_gpu

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as archive:

        class ChangedArchive:
            def namelist(self):
                return archive.namelist()

            def read(self, name):
                raw = archive.read(name)
                return raw + b"\n" if name == "final_gpu/clean_scores.csv" else raw

        with pytest.raises(ValueError, match="Verified GPU evidence changed"):
            load_final_gpu(ChangedArchive())


def test_final_gpu_verifier_rejects_corrupt_export_before_metrics(tmp_path):
    import zipfile
    import pytest
    from experiments.dashboard_data import verify_final_gpu

    results = tmp_path / "results.zip"
    with zipfile.ZipFile(results, "w") as z:
        z.writestr(
            "export_receipt.json",
            json.dumps({"run.json": hashlib.sha256(b"original").hexdigest()}),
        )
        z.writestr("run.json", b"changed")
    with pytest.raises(ValueError, match="Changed export member: run.json"):
        verify_final_gpu(results, results, results, tmp_path / "verification.json")
    assert not (tmp_path / "verification.json").exists()


def test_all_growth_classes_cover_every_hazard_and_keep_regressions():
    import zipfile
    from experiments.dashboard_data import training_growth_review

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        data = training_growth_review(z)
    rows = data["per_class"]
    assert {r["class_id"] for r in rows} == set(range(1, 9))
    assert sum(r["hazard_frames"] for r in rows) == 8380
    assert sum(r["remaining_misses"] for r in rows) == 1191
    assert sum(r["candidate_detected"] - r["baseline_detected"] for r in rows) == 654
    assert sum(r["newly_missed"] for r in rows) == 10
    for r in rows:
        assert (
            r["candidate_detected"] - r["baseline_detected"]
            == r["recovered"] - r["newly_missed"]
        )


def test_spatial_focus_counts_keep_detection_separate_from_localisation():
    import zipfile
    from experiments.dashboard_data import load_focus_review

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        focus = load_focus_review(z)
    all_rows = {r["category"]: r for r in focus["groups"] if r["area_band"] == "all"}
    assert {k: r["peak_hits"] for k, r in all_rows.items()} == {
        "bottle": 61,
        "cable": 84,
        "carpet": 71,
    }
    small = {
        r["category"]: r for r in focus["groups"] if r["area_band"] == "up_to_1_percent"
    }
    assert small["carpet"]["detected"] == 33
    assert small["carpet"]["detected_and_located"] == 22
    assert small["cable"]["detected_and_located"] == 3
    for row in focus["groups"]:
        assert row["detected_and_located"] <= min(row["detected"], row["peak_hits"])
        assert row["peak_hits"] <= row["images"]


def test_confirmation_recomputes_all_stages_and_keeps_rejected_candidate():
    import zipfile
    from experiments.dashboard_data import load_confirmation

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        data = load_confirmation(z)
    assert data["status"] == "verified"
    assert data["seed_comparison"]["all_seeds_pass"]
    assert len(data["seed_rows"]) == 6
    assert len(data["per_class"]) == 48
    assert len(data["temporal_rows"]) == 30
    assert len(data["robustness_rows"]) == 340
    assert data["temporal"]["passed"]
    assert data["temporal"]["raw"]["false_halt_episodes"] == 17
    assert data["temporal"]["candidate"]["false_halt_episodes"] == 5
    assert not data["robustness"]["passed"]
    assert not data["deployment_approved"]


def test_confirmation_rejects_modified_archive_member():
    import io
    import zipfile
    import pytest
    from experiments.dashboard_data import load_confirmation

    buffer = io.BytesIO()
    with (
        zipfile.ZipFile(ROOT / "results/evidence.zip") as original,
        zipfile.ZipFile(buffer, "w") as changed,
    ):
        for name in original.namelist():
            if name.startswith("confirmation/"):
                raw = original.read(name)
                if name.endswith("review.json"):
                    raw += b" "
                changed.writestr(name, raw)
    buffer.seek(0)
    with (
        zipfile.ZipFile(buffer) as archive,
        pytest.raises(ValueError, match="evidence changed"),
    ):
        load_confirmation(archive)


def test_seed_gains_persist_under_common_false_alarm_ceiling():
    import zipfile
    from experiments.dashboard_data import load_confirmation

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        data = load_confirmation(z)
    assert len(data["alarm_budgets"]) == 6
    gains = []
    for seed in range(3):
        models = [r for r in data["alarm_budgets"] if r["seed"] == seed]
        points = [
            next(p for p in r["points"] if p["false_alarm_ceiling"] == 0.05)
            for r in models
        ]
        assert [r["training_images"] for r in models] == [600, 2400]
        assert points[1]["fp"] <= points[0]["fp"] <= 479
        gains.append(points[1]["tp"] - points[0]["tp"])
    assert gains == [394, 551, 387]
