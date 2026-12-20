"""Build the small dashboard findings asset from preserved, measured CSVs."""

import io
import argparse
import json
import numpy as np
from pathlib import Path
import zipfile
import pandas as pd
from experiments.runtime import sha256, write_json, write_csv
from experiments.metrics import binary_metrics, normal_threshold

ROOT = Path(__file__).resolve().parents[1]


def training_growth_review(z):
    import hashlib

    prefix = "training_growth/"

    def raw(name):
        return z.read(prefix + name)

    def frame(name):
        return pd.read_csv(io.BytesIO(raw(name)))

    run = json.loads(raw("run.json"))
    protocol = json.loads(raw("protocol.json"))
    policies = json.loads(raw("frozen_policies.json"))
    if run["status"] != "training_growth_complete":
        raise ValueError("Incomplete growth experiment")
    for name, key in [
        ("protocol.json", "protocol_sha256"),
        ("frozen_policies.json", "frozen_policies_sha256"),
    ]:
        if hashlib.sha256(raw(name)).hexdigest() != run[key]:
            raise ValueError("Growth receipt mismatch")
    for name, key in [
        ("training/training_expansion.csv", "training_sha256"),
        ("evaluation_manifest.csv", "evaluation_sha256"),
    ]:
        if hashlib.sha256(raw(name)).hexdigest() != protocol[key]:
            raise ValueError("Growth manifest mismatch")
    train, evaluation = (
        frame("training/training_expansion.csv"),
        frame("evaluation_manifest.csv"),
    )
    if (
        len(train) != 2400
        or train.sha256.nunique() != 2400
        or set(train.split) != {"train"}
        or (train.label != 0).any()
    ):
        raise ValueError("Invalid growth training set")
    if set(train.sha256) & set(evaluation.sha256):
        raise ValueError("Train/evaluation content overlap")
    identities = ["scenario", "split", "source_frame_id", "label", "sha256"]
    reference = pd.read_csv(io.BytesIO(z.read("resolution_comparison/512/scores.csv")))
    pd.testing.assert_frame_equal(
        evaluation[identities].reset_index(drop=True),
        reference[identities].reset_index(drop=True),
    )
    reported = frame("comparison.csv").set_index("training_images")
    groups = {
        "All hazard classes": None,
        "Human-labelled frames excluded": [1, 2, 3, 4, 5, 6, 8],
        "Water": [1],
        "Hanging cable": [5],
        "Screws": [8],
        "Human": [7],
    }
    rows, subsets, predictions, test_frames = [], [], {}, {}
    for budget in [600, 1200, 2400]:
        if int((train.minimum_budget <= budget).sum()) != budget:
            raise ValueError("Non-nested training budgets")
        val, test = frame(f"{budget}/validation.csv"), frame(f"{budget}/test.csv")
        for part, split in [(val, "val"), (test, "test")]:
            pd.testing.assert_frame_equal(
                part[identities].reset_index(drop=True),
                evaluation[evaluation.split == split][identities].reset_index(
                    drop=True
                ),
            )
        threshold = normal_threshold(val.score, 95)
        np.testing.assert_allclose(
            threshold, policies["thresholds"][str(budget)], rtol=0, atol=1e-8
        )
        fit = json.loads(raw(f"{budget}/fit.json"))
        if (
            fit["checkpoint_sha256"] != run["checkpoint_sha256"][str(budget)]
            or fit["checkpoint_sha256"] != policies["checkpoints"][str(budget)]
        ):
            raise ValueError("Checkpoint receipt mismatch")
        if fit["memory_vectors"] != 6144:
            raise ValueError("Memory budget changed")
        metrics = binary_metrics(test.label.ne(0).astype(int), test.score, threshold)
        for key, value in metrics.items():
            if key in reported.columns:
                np.testing.assert_allclose(
                    value, reported.loc[budget, key], rtol=0, atol=1e-9
                )
        rows.append(
            dict(
                training_images=budget,
                threshold=threshold,
                memory_bytes=fit["memory_bytes"],
                **metrics,
            )
        )
        predictions[budget] = test.score.to_numpy() >= threshold
        test_frames[budget] = test
        for name, labels in groups.items():
            selected = test if labels is None else test[test.label.isin([0] + labels)]
            subsets.append(
                dict(
                    name=name,
                    training_images=budget,
                    hazard_frames=int(selected.label.ne(0).sum()),
                    normal_frames=int(selected.label.eq(0).sum()),
                    **binary_metrics(
                        selected.label.ne(0).astype(int), selected.score, threshold
                    ),
                )
            )
    labels = test.label.to_numpy()
    paired = []
    for name, allowed in groups.items():
        mask = labels != 0 if allowed is None else np.isin(labels, allowed)
        paired.append(
            dict(
                name=name,
                recovered=int(np.sum(mask & ~predictions[600] & predictions[2400])),
                newly_missed=int(np.sum(mask & predictions[600] & ~predictions[2400])),
            )
        )
    examples = []
    conditions = [
        (
            "Screws: recovered detection",
            (labels == 8) & ~predictions[600] & predictions[2400],
        ),
        (
            "Water: recovered detection",
            (labels == 1) & ~predictions[600] & predictions[2400],
        ),
        (
            "Hanging cable: persistent miss",
            (labels == 5) & ~predictions[600] & ~predictions[2400],
        ),
        (
            "Normal scene: new false alarm",
            (labels == 0) & ~predictions[600] & predictions[2400],
        ),
    ]
    for title, mask in conditions:
        candidates = test.loc[mask].sort_values(["score", "source_frame_id"])
        if candidates.empty:
            continue
        # Fixed descriptive choice: middle-ranked score within the stated outcome group.
        selected = candidates.iloc[len(candidates) // 2]
        index = selected.name
        examples.append(
            dict(
                title=title,
                file=f"growth_test_{int(selected.source_frame_id):06d}.jpg",
                source_frame_id=int(selected.source_frame_id),
                member=selected.member,
                sha256=selected.sha256,
                expected="Normal" if selected.label == 0 else "Hazard",
                selection=f"Middle-ranked 2,400-image-model score among {len(candidates)} frames with this outcome; illustrative, not an independent sample.",
                outputs=[
                    dict(
                        training_images=b,
                        score=float(test_frames[b].loc[index, "score"]),
                        threshold=float(policies["thresholds"][str(b)]),
                        flag="Anomaly" if predictions[b][index] else "Normal",
                    )
                    for b in [600, 1200, 2400]
                ],
            )
        )
    recovered = "model_recovery/verification.json" in z.namelist()
    if recovered:
        receipt = json.loads(z.read("model_recovery/verification.json"))
        expected = json.loads(raw("2400/fit.json"))["checkpoint_sha256"]
        if (
            receipt["status"] != "exact_recovery_verified"
            or receipt["checkpoint_sha256"] != expected
            or receipt["max_score_difference"] != 0
            or receipt["changed_decisions"] != 0
        ):
            raise ValueError("Invalid checkpoint recovery receipt")
    return dict(
        models=rows,
        subsets=subsets,
        paired=paired,
        examples=examples,
        runtime=frame("runtime.csv").to_dict("records"),
        checkpoint_status="The 2,400-image checkpoint was recovered exactly and is used by the live demo. The 1,200-image checkpoint is not retained; its verified predictions remain available."
        if recovered
        else "Expanded checkpoint recovery pending.",
        scope="Retrospective single-seed study on previously examined frames. Subgroup analysis added after observing results; no threshold retuning. Human exclusion does not establish small-object performance. Robot area masks and independent recording validation are unavailable.",
    )


def appearance_review(z):
    import hashlib

    prefix = "appearance_controls/"
    run = json.loads(z.read(prefix + "run.json"))
    if run["status"] != "complete":
        raise ValueError("Appearance study incomplete")
    for name, key in [
        ("protocol.json", "protocol_sha256"),
        ("scores.csv", "scores_sha256"),
    ]:
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != run[key]:
            raise ValueError("Appearance receipt differs")
    scores = pd.read_csv(io.BytesIO(z.read(prefix + "scores.csv")))
    reported = pd.read_csv(io.BytesIO(z.read(prefix + "comparison.csv")))
    reference = pd.read_csv(
        io.BytesIO(z.read("training_growth/evaluation_manifest.csv"))
    )
    keys = ["scenario", "split", "source_frame_id", "label", "sha256"]
    rows = []
    for (name, budget), part in scores.groupby(
        ["method", "training_images"], sort=False
    ):
        pd.testing.assert_frame_equal(
            part[keys].reset_index(drop=True), reference[keys].reset_index(drop=True)
        )
        threshold = normal_threshold(part[part.split == "val"].score, 95)
        test = part[part.split == "test"]
        metrics = binary_metrics(test.label.ne(0).astype(int), test.score, threshold)
        old = reported[
            (reported.method == name) & (reported.training_images == budget)
        ].iloc[0]
        for k, v in metrics.items():
            if k in old:
                np.testing.assert_allclose(v, old[k], atol=1e-10, rtol=0)
        rows.append(
            dict(
                method=name, training_images=int(budget), threshold=threshold, **metrics
            )
        )
    if len(rows) != 4:
        raise ValueError("Missing appearance controls")
    return dict(
        models=rows,
        protocol=json.loads(z.read(prefix + "protocol.json")),
        conclusion="Learned PatchCore features outperform these two coarse appearance controls. This does not exclude every shortcut or establish causal localisation.",
    )


def build_industrial(archive):
    with zipfile.ZipFile(archive) as z:
        result = json.loads(z.read("mvtec_policy_review/review.json"))
        if "mvtec_localization/review.json" in z.namelist():
            result["localization"] = json.loads(
                z.read("mvtec_localization/review.json")
            )
            result["localization"]["illustrations"] = json.loads(
                z.read("mvtec_localization/examples.json")
            )
            for row in result["localization"]["categories"]:
                original = next(
                    r
                    for r in result["categories"]
                    if r["category"] == row["category"] and r["policy"] == "p95"
                )
                np.testing.assert_allclose(
                    row["pixel_auroc"], original["pixel_auroc"], atol=1e-10, rtol=0
                )
        if "mvtec_pooling/review.json" in z.namelist():
            result["pooling"] = json.loads(z.read("mvtec_pooling/review.json"))
            scores = pd.read_csv(io.BytesIO(z.read("mvtec_pooling/scores.csv")))
            for row in result["pooling"]["comparison"]:
                part = scores[scores.category == row["category"]]
                column = (
                    "original_score"
                    if row["method"] == "original"
                    else "candidate_score"
                )
                threshold = normal_threshold(part[part.split == "val"][column], 95)
                test = part[part.split == "test"]
                metrics = binary_metrics(test.label, test[column], threshold)
                np.testing.assert_allclose(
                    threshold, row["threshold"], atol=1e-8, rtol=0
                )
                for k, v in metrics.items():
                    if k in row:
                        np.testing.assert_allclose(v, row[k], atol=1e-10, rtol=0)
        final = final_evaluation_review(z)
        if final:
            result["localization_refinement"] = dict(
                rows=final["localization"], scope=final["localization_scope"]
            )
        review = load_evaluation_review(z)
        if review:
            result["published_reference"] = review["industrial"]
        return result


def alarm_budget_review(z):
    """Compare saved rankings at common test false-alarm ceilings; no policy tuning."""
    import hashlib
    from experiments.metrics import alarm_budget_metrics

    models = [
        ("Adapted autoencoder", 25844, "autoencoder_full_budget/scores.csv"),
        ("PatchCore 256px / 600", 600, "resolution_comparison/256/scores.csv"),
        ("PatchCore 512px / 600", 600, "training_growth/600/test.csv"),
        ("PatchCore 512px / 1,200", 1200, "training_growth/1200/test.csv"),
        ("PatchCore 512px / 2,400", 2400, "training_growth/2400/test.csv"),
    ]
    models += [
        (f"DINOv2 / seed {seed}", 600, f"foundation_comparison/seed_{seed}/scores.csv")
        for seed in range(3)
    ]
    reference = pd.read_csv(
        io.BytesIO(z.read("training_growth/evaluation_manifest.csv"))
    )
    keys = ["scenario", "split", "source_frame_id", "label"]
    reference = (
        reference[reference.split == "test"][keys]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    rows = []
    sources = {}
    for name, budget, path in models:
        raw = z.read(path)
        sources[path] = hashlib.sha256(raw).hexdigest()
        frame = pd.read_csv(io.BytesIO(raw))
        test = frame[frame.split == "test"].sort_values(keys).reset_index(drop=True)
        if test.duplicated(keys).any():
            raise ValueError("Duplicate test identities")
        pd.testing.assert_frame_equal(test[keys], reference)
        rows.append(
            dict(
                name=name,
                training_images=budget,
                **alarm_budget_metrics(test.label.ne(0).astype(int), test.score),
            )
        )
    path = "appearance_controls/scores.csv"
    raw = z.read(path)
    sources[path] = hashlib.sha256(raw).hexdigest()
    controls = pd.read_csv(io.BytesIO(raw))
    for (name, budget), frame in controls.groupby(["method", "training_images"]):
        test = frame[frame.split == "test"].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(test[keys], reference)
        title = "Raw RGB32" if name.startswith("raw") else "Colour histogram"
        rows.append(
            dict(
                name=f"{title} / {budget}",
                training_images=int(budget),
                **alarm_budget_metrics(test.label.ne(0).astype(int), test.score),
            )
        )
    return dict(
        models=rows,
        sources=sources,
        test_images=len(reference),
        normal_frames=int(reference.label.eq(0).sum()),
        hazard_frames=int(reference.label.ne(0).sum()),
        ceilings=[0.01, 0.05, 0.10],
        scope="Retrospective ROC analysis using test labels. Reports the best observed recall at or below each false-positive ceiling; ties are not split or interpolated. No threshold is deployed or selected for future inference. Previously examined, correlated frames; not independent confirmation.",
        partial_auc="Standardized partial AUROC through 5% FPR; 0.5 denotes chance ranking and 1.0 perfect ranking. Not accuracy or recall.",
    )


def build(archive):
    with zipfile.ZipFile(archive) as z:
        sources = [
            "resolution_comparison/comparison.csv",
            "foundation_review/statistics.csv",
            "foundation_review/class_comparison.csv",
            "public_calibration/comparison.csv",
        ]
        frames = {n: pd.read_csv(io.BytesIO(z.read(n))) for n in sources}
        resolution = frames[sources[0]]
        models = []
        fields = ["auroc", "accuracy", "recall", "false_positive_rate"]
        for size in [256, 512]:
            row = resolution[resolution.method == f"matched_patchcore_{size}px"].iloc[0]
            models.append(
                dict(
                    name=f"PatchCore {size}px",
                    policy="Normal validation 95th percentile",
                    seeds=1,
                    **{k: float(row[k]) for k in fields},
                )
            )
        stats = frames[sources[1]].set_index("metric")
        models.append(
            dict(
                name="DINOv2",
                policy="Normal validation 95th percentile",
                seeds=3,
                **{k: float(stats.loc[k, "mean"]) for k in fields},
                ranges={
                    k: [float(stats.loc[k, "min"]), float(stats.loc[k, "max"])]
                    for k in fields
                },
            )
        )
        cal = frames[sources[3]]
        dino = cal[(cal.model.str.startswith("dino")) & (cal.rule == "original_val99")]
        if len(dino) != 3:
            raise ValueError("Need every DINO seed")
        models.append(
            dict(
                name="DINOv2 (higher threshold)",
                policy="Normal validation 99th percentile",
                seeds=3,
                **{k: float(dino[k].mean()) for k in fields},
            )
        )
        labels = {
            1: "Water",
            2: "Class 2 (label naming unresolved)",
            3: "Class 3 (label naming unresolved)",
            4: "Defects",
            5: "Hanging cable",
            6: "Floor",
            7: "Human",
            8: "Screws",
        }
        classes = [
            dict(
                name=labels[int(r.class_id)],
                patchcore=float(r.patchcore512_recall),
                dino=float(r.recall_mean),
                dino_min=float(r.recall_min),
                dino_max=float(r.recall_max),
                patchcore_auroc=float(r.patchcore512_auroc),
                dino_auroc=float(r.auroc_vs_normal_mean),
            )
            for r in frames[sources[2]].itertuples()
        ]
        score_sources = [
            "resolution_comparison/256/scores.csv",
            "resolution_comparison/512/scores.csv",
        ] + [f"foundation_comparison/seed_{i}/scores.csv" for i in range(3)]
        scored = {name: pd.read_csv(io.BytesIO(z.read(name))) for name in score_sources}
        for index, model in enumerate(models):
            selected = (
                score_sources[index : index + 1] if index < 2 else score_sources[2:]
            )
            runs = []
            for name in selected:
                frame = scored[name]
                val = frame[frame.split == "val"]
                test = frame[frame.split == "test"]
                if len(val) != 2040 or len(test) != 17971 or (val.label != 0).any():
                    raise ValueError("Comparison population changed")
                threshold = normal_threshold(val.score, 99 if index == 3 else 95)
                runs.append(
                    dict(
                        threshold=threshold,
                        **binary_metrics(
                            (test.label != 0).astype(int), test.score, threshold
                        ),
                    )
                )
            for metric in fields:
                np.testing.assert_allclose(
                    model[metric], np.mean([r[metric] for r in runs]), atol=1e-10
                )
            model.update(
                {
                    k: float(np.mean([r[k] for r in runs]))
                    for k in [
                        "precision",
                        "f1",
                        "miss_rate",
                        "specificity",
                        "balanced_accuracy",
                        "average_precision",
                        "mcc",
                    ]
                }
            )
            model["runs"] = runs
        ae_source = "autoencoder_full_budget/scores.csv"
        ae = pd.read_csv(io.BytesIO(z.read(ae_source)))
        identity_keys = ["scenario", "split", "source_frame_id", "label"]
        pd.testing.assert_frame_equal(
            ae[identity_keys].sort_values(identity_keys).reset_index(drop=True),
            scored[score_sources[1]][identity_keys]
            .sort_values(identity_keys)
            .reset_index(drop=True),
        )
        ae_val = ae[ae.split == "val"]
        ae_test = ae[ae.split == "test"]
        ae_threshold = normal_threshold(ae_val.score, 95)
        baseline = dict(
            name="Adapted autoencoder",
            training_images=25844,
            image_size=64,
            scope="Author architecture; 2 million training presentations. Historical preprocessing/augmentation not fully reproduced. Different training budget, resolution and pretraining from memory models.",
            threshold=ae_threshold,
            **binary_metrics(
                (ae_test.label != 0).astype(int), ae_test.score, ae_threshold
            ),
        )
        sources.append(ae_source)
        sources.extend(score_sources)
        sensitivity = None
        if "patchcore_sensitivity/comparison.csv" in z.namelist():
            sensitivity = pd.read_csv(
                io.BytesIO(z.read("patchcore_sensitivity/comparison.csv"))
            ).to_dict("records")
            sources.extend(
                [
                    "patchcore_sensitivity/comparison.csv",
                    "patchcore_sensitivity/protocol.json",
                ]
            )
        study_sources = [
            "scenario_comparison/comparison.csv",
            "halt_f1_retrospective/pooled.csv",
            "halt_f1_retrospective/comparison.csv",
            "temporal_robustness/comparison.csv",
        ]
        studies = {n: pd.read_csv(io.BytesIO(z.read(n))) for n in study_sources}
        transfer = studies[study_sources[0]].to_dict("records")
        temporal = studies[study_sources[1]].to_dict("records")
        delays = studies[study_sources[2]][
            ["test_fold", "rule", "median_halt_delay"]
        ].to_dict("records")
        robust = studies[study_sources[3]]
        robustness = (
            robust[
                (robust.method == "raw")
                | ((robust.method == "mean") & (robust.window == 5))
            ]
            .replace({np.nan: None})
            .to_dict("records")
        )
        sources.extend(study_sources)
        v3 = (
            json.loads(z.read("consistent_release/verified_review.json"))
            if "consistent_release/verified_review.json" in z.namelist()
            else None
        )
        if v3:
            sources.append("consistent_release/verified_review.json")
        appearance = (
            appearance_review(z)
            if "appearance_controls/run.json" in z.namelist()
            else None
        )
        if appearance:
            sources.extend(
                n
                for n in z.namelist()
                if n.startswith("appearance_controls/")
                and n.endswith((".csv", ".json"))
            )
        growth = (
            training_growth_review(z)
            if "training_growth/run.json" in z.namelist()
            else None
        )
        if growth:
            sources.extend(
                n
                for n in z.namelist()
                if n.startswith("training_growth/") and n.endswith((".csv", ".json"))
            )
        alarm_budget = alarm_budget_review(z) if growth and appearance else None
        if alarm_budget:
            sources.extend(alarm_budget["sources"])
        import hashlib

        final_evaluation = final_evaluation_review(z)
        deployed_temporal = deployed_temporal_review(z)
        evaluation = load_evaluation_review(z)
        if evaluation:
            sources.extend(
                "evaluation_review/" + name
                for name in ("review.json", "protocol.json", "run.json")
            )
        source_hashes = {n: hashlib.sha256(z.read(n)).hexdigest() for n in sources}
    return dict(
        schema=1,
        final_evaluation=final_evaluation,
        deployed_temporal=deployed_temporal,
        evaluation_review=evaluation,
        alarm_budget=alarm_budget,
        appearance_controls=appearance,
        training_growth=growth,
        autoencoder=baseline,
        consistent_release=v3,
        test_frames=17971,
        normal_frames=9591,
        hazard_frames=8380,
        transfer=transfer,
        temporal=temporal,
        delays=delays,
        robustness=robustness,
        training_frames=600,
        validation_frames=2040,
        models=models,
        classes=classes,
        sensitivity=sensitivity,
        sources=source_hashes,
        archive_sha256=sha256(archive),
        scope="Original Corridors v1; retrospective evaluation on previously examined frames",
        pending="Expanded model recovered and integrated. Independent validation and final report pending."
        if growth
        else "Larger 600/1200/2400-image training study pending. Matched v3.1 evaluation is complete; its all-seeds primary criterion was not met."
        if v3
        else "Matched v3.1 GPU evaluation pending",
    )


def sensitivity_study(archive, output):
    from experiments.run_foundation import freeze
    import hashlib

    with zipfile.ZipFile(archive) as z:
        raw = z.read("resolution_comparison/512/scores.csv")
    protocol = dict(
        model="Frozen matched PatchCore512",
        source="resolution_comparison/512/scores.csv",
        source_sha256=hashlib.sha256(raw).hexdigest(),
        candidate="Fixed normal-validation p90",
        control="Existing normal-validation p95",
        target="Increase hazard recall; report precision, false alarms, F1 and all confusion counts without hiding costs",
        threshold_selection="Use only normal validation scores; no grid search or test-selected threshold",
        limitations="Retrospective exposed test set; no independence or universal improvement claim; no live deployment",
        code_sha256=sha256(Path(__file__)),
    )
    freeze(output / "protocol.json", protocol)
    frame = pd.read_csv(io.BytesIO(raw))
    val = frame[frame.split == "val"]
    test = frame[frame.split == "test"]
    if len(val) != 2040 or len(test) != 17971 or (val.label != 0).any():
        raise ValueError("Unexpected split")
    rows = []
    for q in [95, 90]:
        threshold = normal_threshold(val.score, q)
        rows.append(
            dict(
                policy=f"val{q}",
                threshold=threshold,
                **binary_metrics((test.label != 0).astype(int), test.score, threshold),
            )
        )
    write_csv(output / "comparison.csv", pd.DataFrame(rows))
    write_json(
        output / "run.json",
        dict(
            status="retrospective_complete",
            protocol_sha256=sha256(output / "protocol.json"),
            deployment_ready=False,
        ),
    )
    print(pd.DataFrame(rows).to_string(index=False))


def nearest_normal_distance(features, memory, batch=128):
    """Euclidean nearest-normal control; no learned features or test fitting."""
    from threadpoolctl import threadpool_limits

    x = np.asarray(features, dtype=np.float32)
    bank = np.asarray(memory, dtype=np.float32)
    if x.ndim != 2 or bank.ndim != 2 or x.shape[1] != bank.shape[1] or not len(bank):
        raise ValueError("Invalid feature matrices")
    if not np.isfinite(x).all() or not np.isfinite(bank).all():
        raise ValueError("Nonfinite features")
    scores = []
    bank_norm = (bank * bank).sum(axis=1)
    with threadpool_limits(limits=4):
        for start in range(0, len(x), batch):
            part = x[start : start + batch]
            distance = (
                (part * part).sum(axis=1)[:, None]
                + bank_norm[None, :]
                - 2 * (part @ bank.T)
            )
            scores.extend(
                np.sqrt(np.maximum(distance.min(axis=1), 0) / x.shape[1]).tolist()
            )
    return np.asarray(scores)


def appearance_controls(archive, dataset_zip, output):
    import hashlib
    import cv2
    from experiments.run_foundation import freeze

    output = Path(output)
    protocol = dict(
        methods=["raw_rgb32_nearest_normal", "rgb_hist16_nearest_normal"],
        budgets=[600, 2400],
        threshold="Normal validation p95, fixed before test scoring",
        image_features="RGB32 flattened / per-channel 16-bin square-root normalised histograms",
        purpose="Test whether learned features outperform simple coarse visual differences on matching identities",
        scope="Retrospective controls; not all classical methods, not a causal explanation, not independent validation",
        source_sha256=sha256(Path(__file__)),
    )
    with zipfile.ZipFile(archive) as evidence:
        raw_train = evidence.read("training_growth/training/training_expansion.csv")
        raw_eval = evidence.read("training_growth/evaluation_manifest.csv")
        protocol.update(
            training_sha256=hashlib.sha256(raw_train).hexdigest(),
            evaluation_sha256=hashlib.sha256(raw_eval).hexdigest(),
        )
        train = pd.read_csv(io.BytesIO(raw_train))
        evaluation = pd.read_csv(io.BytesIO(raw_eval))
    if set(train.sha256) & set(evaluation.sha256):
        raise ValueError("Training/evaluation overlap")
    freeze(output / "protocol.json", protocol)
    features = {method: [] for method in protocol["methods"]}
    population = pd.concat([train, evaluation], ignore_index=True)
    with zipfile.ZipFile(dataset_zip) as images:
        for i, row in enumerate(population.itertuples(), 1):
            raw = images.read(row.member)
            if hashlib.sha256(raw).hexdigest() != row.sha256:
                raise ValueError("Source image checksum differs")
            rgb = cv2.cvtColor(
                cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            features[protocol["methods"][0]].append(
                cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA)
                .reshape(-1)
                .astype(np.float32)
                / 255
            )
            hist = np.concatenate(
                [
                    cv2.calcHist([rgb], [channel], None, [16], [0, 256]).reshape(-1)
                    for channel in range(3)
                ]
            )
            features[protocol["methods"][1]].append(
                np.sqrt(hist / (rgb.shape[0] * rgb.shape[1]))
            )
            if i % 2000 == 0:
                print(f"Verified appearance features {i}/{len(population)}", flush=True)
    features = {
        name: np.asarray(values, dtype=np.float32) for name, values in features.items()
    }
    val_mask = evaluation.split.eq("val").to_numpy()
    test_mask = evaluation.split.eq("test").to_numpy()
    if val_mask.sum() != 2040 or test_mask.sum() != 17971:
        raise ValueError("Unexpected split counts")
    all_scores = []
    summaries = []
    groups = []
    for name in protocol["methods"]:
        for budget in protocol["budgets"]:
            bank = features[name][: len(train)][
                train.minimum_budget.to_numpy() <= budget
            ]
            values = features[name][len(train) :]
            val_scores = nearest_normal_distance(values[val_mask], bank)
            threshold = normal_threshold(val_scores, 95)
            # Persist the validation-only threshold before test scoring.
            freeze(
                output / f"{name}_{budget}_policy.json",
                dict(threshold=threshold, training_images=budget),
            )
            test_scores = nearest_normal_distance(values[test_mask], bank)
            scores = np.empty(len(evaluation))
            scores[val_mask] = val_scores
            scores[test_mask] = test_scores
            record = evaluation.assign(
                method=name, training_images=budget, score=scores
            )
            all_scores.append(record)
            test = record[record.split == "test"]
            summaries.append(
                dict(
                    method=name,
                    training_images=budget,
                    threshold=threshold,
                    **binary_metrics(
                        test.label.ne(0).astype(int), test.score, threshold
                    ),
                )
            )
            for label, selected in [("nonhuman", test[test.label != 7])] + [
                (str(k), test[test.label.isin([0, k])]) for k in [1, 5, 7, 8]
            ]:
                groups.append(
                    dict(
                        method=name,
                        training_images=budget,
                        group=label,
                        **binary_metrics(
                            selected.label.ne(0).astype(int), selected.score, threshold
                        ),
                    )
                )
            print(name, budget, "complete", flush=True)
    write_csv(output / "scores.csv", pd.concat(all_scores, ignore_index=True))
    write_csv(output / "comparison.csv", pd.DataFrame(summaries))
    write_csv(output / "groups.csv", pd.DataFrame(groups))
    write_json(
        output / "run.json",
        dict(
            status="complete",
            protocol_sha256=sha256(output / "protocol.json"),
            scores_sha256=sha256(output / "scores.csv"),
        ),
    )
    print(
        pd.DataFrame(summaries)[
            ["method", "training_images", "auroc", "recall", "false_positive_rate"]
        ].to_string(index=False),
        flush=True,
    )


def evaluation_review(archive, dataset_zip, output, paper_dir):
    import hashlib
    from experiments.metrics import paired_block_intervals
    from experiments.run_foundation import freeze

    output = Path(output)
    with zipfile.ZipFile(archive) as z:
        names = [
            f"training_growth/{budget}/{split}.csv"
            for budget in [600, 2400]
            for split in ["validation", "test"]
        ]
        names += ["autoencoder_full_budget/scores.csv"]
        names += [
            f"mvtec_reference/{category}/clean_scores.csv"
            for category in ["bottle", "cable", "carpet"]
        ]
        raw = {name: z.read(name) for name in names}
        with zipfile.ZipFile(dataset_zip) as data:
            labels_raw = data.read("Corridors v1.0/frames_labels.csv")
        protocol = dict(
            seed=20261219,
            replicates=2000,
            block_sizes=[50, 150, 450],
            confidence=0.95,
            thresholds="Unchanged model-specific normal-validation p95",
            pairing="Identical released test frame IDs; same block weights for both models",
            scope="Retrospective dependence sensitivity, not independent-recording or training-seed confidence",
            inputs={
                name: hashlib.sha256(value).hexdigest() for name, value in raw.items()
            },
            difficulty_sha256=hashlib.sha256(labels_raw).hexdigest(),
            source_sha256=sha256(Path(__file__)),
            metrics_source_sha256=sha256(ROOT / "experiments/metrics.py"),
            papers={
                name: sha256(Path(paper_dir) / name)
                for name in ["robot_baseline.pdf", "patchcore_supplement.pdf"]
            },
        )
        freeze(output / "protocol.json", protocol)
        tables = {
            budget: pd.read_csv(io.BytesIO(raw[f"training_growth/{budget}/test.csv"]))
            .sort_values("source_frame_id")
            .reset_index(drop=True)
            for budget in [600, 2400]
        }
        validations = {
            budget: pd.read_csv(
                io.BytesIO(raw[f"training_growth/{budget}/validation.csv"])
            )
            for budget in [600, 2400]
        }
        keys = ["scenario", "split", "source_frame_id", "label", "sha256"]
        pd.testing.assert_frame_equal(tables[600][keys], tables[2400][keys])
        if len(tables[600]) != 17971:
            raise ValueError("Unexpected robot test population")
        thresholds = {
            budget: normal_threshold(frame.score, 95)
            for budget, frame in validations.items()
        }
        if any(
            len(frame) != 2040 or (frame.label != 0).any()
            for frame in validations.values()
        ):
            raise ValueError("Unexpected validation population")
        y = tables[600].label.ne(0).astype(int).to_numpy()
        intervals = []
        for size in protocol["block_sizes"]:
            intervals.append(
                paired_block_intervals(
                    tables[600].source_frame_id,
                    y,
                    tables[600].score,
                    tables[2400].score,
                    [thresholds[600], thresholds[2400]],
                    block_size=size,
                    replicates=protocol["replicates"],
                    seed=protocol["seed"],
                )
            )
            print("Paired resampling complete:", size, "frames per block", flush=True)
        metadata = pd.read_csv(io.BytesIO(labels_raw)).rename(
            columns={"frame_id": "source_frame_id"}
        )
        pd.testing.assert_frame_equal(
            metadata[["source_frame_id", "label"]]
            .sort_values("source_frame_id")
            .reset_index(drop=True),
            tables[600][["source_frame_id", "label"]],
        )
        metadata = metadata.sort_values("source_frame_id").reset_index(drop=True)
        before = tables[600].score.to_numpy() >= thresholds[600]
        after = tables[2400].score.to_numpy() >= thresholds[2400]
        difficulty = []
        for code in sorted(metadata.loc[metadata.label != 0, "difficulty"].unique()):
            selected = (metadata.label.to_numpy() != 0) & (
                metadata.difficulty.to_numpy() == code
            )
            difficulty.append(
                dict(
                    code=int(code),
                    frames=int(selected.sum()),
                    baseline_detected=int((selected & before).sum()),
                    candidate_detected=int((selected & after).sum()),
                    baseline_recall=float(before[selected].mean()),
                    candidate_recall=float(after[selected].mean()),
                    recovered=int((selected & ~before & after).sum()),
                    newly_missed=int((selected & before & ~after).sum()),
                )
            )
        ae = pd.read_csv(io.BytesIO(raw["autoencoder_full_budget/scores.csv"]))
        ae_test = (
            ae[ae.split == "test"].sort_values("source_frame_id").reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            ae_test[["source_frame_id", "label"]],
            tables[600][["source_frame_id", "label"]],
        )
        ae_metrics = binary_metrics(
            y, ae_test.score, normal_threshold(ae.loc[ae.split == "val", "score"], 95)
        )
        candidate = binary_metrics(y, tables[2400].score, thresholds[2400])
        industrial = []
        for category, published in [
            ("bottle", 1.0),
            ("cable", 0.993),
            ("carpet", 0.980),
        ]:
            frame = pd.read_csv(
                io.BytesIO(raw[f"mvtec_reference/{category}/clean_scores.csv"])
            )
            clean = frame[frame.split == "test"]
            # Score files store binary labels for the category-specific task.
            from sklearn.metrics import roc_auc_score

            ours = float(roc_auc_score(clean.label, clean.score))
            industrial.append(
                dict(
                    category=category,
                    published_auroc=published,
                    our_auroc=ours,
                    difference=ours - published,
                )
            )
        review = dict(
            robot=dict(
                published_s8_auroc=0.74,
                adapted_ae_auroc=ae_metrics["auroc"],
                deployed_auroc=candidate["auroc"],
                difference_from_published=candidate["auroc"] - 0.74,
                metric="Image-level AUROC, not accuracy",
                source="https://arxiv.org/pdf/2110.14706",
                table="Table 1, Corridors all, S8; v2 (2022)",
                comparability="Same released Corridors test population; different model, preprocessing, training budget and pretraining. Published scores rounded to two decimals. Cross-paper context, not exact reproduction or a paired significance test.",
            ),
            industrial=dict(
                rows=industrial,
                source="https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf",
                table="Table S1, PatchCore-1%",
                comparability="Category-level context only. Our fit holds out normal training images for calibration and uses anomalib; not the paper implementation or full 15-category benchmark.",
            ),
            intervals=intervals,
            difficulty=difficulty,
            difficulty_note="Original annotation codes, not inferred object sizes. No easy/hard interpretation is assumed without an authoritative code definition.",
            checkpoint_sha256=json.loads(z.read("training_growth/2400/fit.json"))[
                "checkpoint_sha256"
            ],
        )
    write_json(output / "review.json", review)
    write_csv(output / "difficulty.csv", pd.DataFrame(difficulty))
    write_csv(output / "difficulty_metadata.csv", metadata)
    write_csv(
        output / "paired_intervals.csv",
        pd.DataFrame(
            [
                dict(block_size=r["block_size"], **row)
                for r in intervals
                for row in r["rows"]
            ]
        ),
    )
    write_json(
        output / "run.json",
        dict(
            status="complete",
            review_sha256=sha256(output / "review.json"),
            protocol_sha256=sha256(output / "protocol.json"),
        ),
    )
    print(json.dumps(review, indent=2))


def final_evaluation_review(z):
    import hashlib

    prefix = "final_evaluation/"
    if prefix + "receipt.json" not in z.namelist():
        return None
    receipt = json.loads(z.read(prefix + "receipt.json"))
    for name, expected in receipt["files"].items():
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != expected:
            raise ValueError("Final evaluation evidence changed")
    runtime = json.loads(z.read(prefix + "runtime/summary.json"))
    reference = json.loads(z.read("deployed_temporal/run.json"))
    if runtime["checkpoint_sha256"] != reference["checkpoint_sha256"]:
        raise ValueError("Runtime benchmark uses a different model")
    timing_manifest = z.read(prefix + "runtime_manifest.csv")
    if hashlib.sha256(timing_manifest).hexdigest() != runtime["manifest_sha256"]:
        raise ValueError("Runtime input manifest changed")
    timings = pd.read_csv(io.BytesIO(z.read(prefix + "runtime/timings.csv")))
    selected = pd.read_csv(io.BytesIO(timing_manifest))
    if (
        len(timings) != runtime["samples"]
        or timings.frame_id.tolist() != selected.frame_id.tolist()
    ):
        raise ValueError("Runtime sample identities differ")
    for key, values in runtime["timings"].items():
        actual = dict(
            mean=timings[key].mean(),
            p50=timings[key].quantile(0.5),
            p95=timings[key].quantile(0.95),
            max=timings[key].max(),
        )
        for metric, value in actual.items():
            np.testing.assert_allclose(value, values[metric], atol=1e-8, rtol=1e-10)
    before = json.loads(z.read("mvtec_localization/review.json"))
    after = json.loads(z.read(prefix + "localization/review.json"))
    if before["cache_hashes"] != after["cache_hashes"]:
        raise ValueError("Localisation policies use different score maps")
    localization = []
    for row in after["categories"]:
        old = next(r for r in before["categories"] if r["category"] == row["category"])
        localization.append(dict(category=row["category"], before=old, after=row))
    predictions = pd.read_csv(io.BytesIO(z.read(prefix + "halt_f1/predictions.csv")))
    folds = json.loads(z.read(prefix + "halt_f1/calibration.json"))
    for fold in folds:
        if set(fold["calibration_windows"]) & set(fold["evaluation_windows"]):
            raise ValueError("Calibration/evaluation windows overlap")
    from app.decisions import StreamFSM

    source = pd.read_csv(io.BytesIO(z.read("deployed_temporal/scores.csv")))
    protocol = json.loads(z.read(prefix + "halt_f1/protocol.json"))
    if (
        hashlib.sha256(z.read("deployed_temporal/scores.csv")).hexdigest()
        != protocol["scores_sha256"]
    ):
        raise ValueError("Cross-fit source differs from final-model scores")
    if set(predictions.rule) != {"calibrated_threshold", "calibrated_fsm"}:
        raise ValueError("Incomplete calibrated policy comparison")
    if {r["test_fold"] for r in folds} != {0, 1} or len(folds) != 2:
        raise ValueError("Incomplete calibration folds")
    for fold in folds:
        for rule, parameters in [
            ("calibrated_threshold", (1, 1, 1)),
            (
                "calibrated_fsm",
                tuple(
                    fold[k] for k in ("caution_frames", "halt_frames", "release_frames")
                ),
            ),
        ]:
            part = predictions[
                (predictions.rule == rule)
                & (predictions.test_fold == fold["test_fold"])
            ]
            if set(part.window) != set(fold["evaluation_windows"]):
                raise ValueError("Predictions do not match held-out windows")
            for name in fold["evaluation_windows"]:
                observed = part[part.window == name].sort_values("t")
                expected = source[source.window == name].sort_values("t")
                keys = ["window", "t", "frame_id", "label", "score"]
                pd.testing.assert_frame_equal(
                    observed[keys].reset_index(drop=True),
                    expected[keys].reset_index(drop=True),
                    check_dtype=False,
                    atol=1e-10,
                    rtol=0,
                )
                states = StreamFSM(fold["caution"], fold["halt"], *parameters).run(
                    expected.score
                )
                if observed.state.tolist() != states:
                    raise ValueError("Saved decisions differ from frozen policy replay")
    policies = []
    for rule, frame in predictions.groupby("rule"):
        if len(frame) != 2700 or frame.frame_id.duplicated().any():
            raise ValueError("Invalid cross-fit prediction membership")
        y = frame.label.ne(0)
        positive = frame.state.eq("HALT")
        tp, fp, fn, tn = [
            int(a.sum())
            for a in (positive & y, positive & ~y, ~positive & y, ~positive & ~y)
        ]
        policies.append(
            dict(
                rule=rule,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
                recall=tp / (tp + fn),
                false_positive_rate=fp / (fp + tn),
                f1=2 * tp / (2 * tp + fp + fn),
            )
        )
    return dict(
        runtime=runtime,
        localization=localization,
        policies=policies,
        calibration_scope="Final-model retrospective window cross-fit. Normal-validation constraint reduces false alarms but loses hazards; not an approved replacement policy or independent validation.",
        localization_scope="Fixed normal-validation pixel p99.9 versus p99.5 on identical maps; image-level scores and decisions are unchanged. Report precision and recall together.",
        gpu_status="GPU evaluation awaits verification: a CPU/GPU clean-score discrepancy is under investigation. Completed calibration and clean scores are retained; robustness results are not yet accepted.",
    )


def deployed_temporal_review(z):
    import hashlib
    from experiments.temporal import evaluate
    from app.decisions import StreamFSM

    prefix = "deployed_temporal/"
    if prefix + "verification.json" not in z.namelist():
        return None
    receipt = json.loads(z.read(prefix + "verification.json"))
    if receipt["status"] != "complete":
        raise ValueError("Incomplete deployed temporal evaluation")
    for name, expected in receipt["files"].items():
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != expected:
            raise ValueError("Temporal evidence changed")
    run = json.loads(z.read(prefix + "run.json"))
    config = json.loads(z.read(prefix + "config.json"))
    for name, key in [
        ("protocol.json", "protocol_sha256"),
        ("manifest.csv", "manifest_sha256"),
        ("config.json", "config_sha256"),
    ]:
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != run[key]:
            raise ValueError("Temporal provenance mismatch")
    if run["checkpoint_sha256"] != config["checkpoint_sha256"]:
        raise ValueError("Temporal checkpoint mismatch")
    frame = pd.read_csv(io.BytesIO(z.read(prefix + "scores.csv")))
    saved = pd.read_csv(io.BytesIO(z.read(prefix + "comparison.csv")))
    rebuilt = evaluate(frame, run["caution"], run["halt"], run["step"])
    pd.testing.assert_frame_equal(
        saved, rebuilt, check_dtype=False, atol=1e-10, rtol=1e-10
    )
    premature = 0
    for _, window in frame.groupby("window"):
        window = window.sort_values("t")
        onset = int(window.onset_t.iloc[0])
        states = StreamFSM(run["caution"], run["halt"]).run(window.score)
        premature += int(onset > 0 and states[onset - 1] == "HALT")
    return dict(
        rows=saved.to_dict("records"),
        frames=len(frame),
        windows=int(frame.window.nunique()),
        premature_halt_onsets=premature,
        checkpoint_sha256=run["checkpoint_sha256"],
        scope=run["scope"],
        delay_unit=run["delay_unit"],
        interpretation="The deployed v1 threshold does not transfer reliably to these v3.1 windows. Five of six hazard onsets already have HALT active before the hazard, so 6/6 event coverage is not six timely new detections. Smoothing reduces alarm transitions but leaves sustained false stops. No threshold or smoother is selected from these results.",
    )


def load_evaluation_review(z):
    import hashlib

    prefix = "evaluation_review/"
    if prefix + "review.json" not in z.namelist():
        return None
    run = json.loads(z.read(prefix + "run.json"))
    if run["status"] != "complete":
        raise ValueError("Incomplete evaluation review")
    for name, key in [
        ("review.json", "review_sha256"),
        ("protocol.json", "protocol_sha256"),
    ]:
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != run[key]:
            raise ValueError("Evaluation receipt mismatch")
    protocol = json.loads(z.read(prefix + "protocol.json"))
    for name, key in [
        ("source.py", "source_sha256"),
        ("metrics_source.py", "metrics_source_sha256"),
    ]:
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != protocol[key]:
            raise ValueError("Evaluation source snapshot changed")
    for name, expected in protocol["inputs"].items():
        if hashlib.sha256(z.read(name)).hexdigest() != expected:
            raise ValueError("Evaluation input changed")
    return json.loads(z.read(prefix + "review.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-output", type=Path)
    parser.add_argument("--evaluation-output", type=Path)
    parser.add_argument("--paper-dir", type=Path)
    parser.add_argument("--appearance-output", type=Path)
    parser.add_argument("--dataset-zip", type=Path)
    args = parser.parse_args()
    if args.evaluation_output:
        if not args.dataset_zip or not args.paper_dir:
            parser.error("--evaluation-output requires --dataset-zip and --paper-dir")
        evaluation_review(
            ROOT / "results/evidence.zip",
            args.dataset_zip,
            args.evaluation_output,
            args.paper_dir,
        )
    elif args.appearance_output:
        if not args.dataset_zip:
            parser.error("--dataset-zip is required")
        appearance_controls(
            ROOT / "results/evidence.zip", args.dataset_zip, args.appearance_output
        )
    elif args.sensitivity_output:
        sensitivity_study(ROOT / "results/evidence.zip", args.sensitivity_output)
    else:
        write_json(
            ROOT / "app/static/findings.json", build(ROOT / "results/evidence.zip")
        )
        write_json(
            ROOT / "app/static/mvtec_findings.json",
            build_industrial(ROOT / "results/evidence.zip"),
        )


if __name__ == "__main__":
    main()
