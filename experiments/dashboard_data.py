"""Build the small dashboard findings asset from preserved, measured CSVs."""

import io
from functools import lru_cache
import argparse
import json
import numpy as np
from pathlib import Path
import zipfile
import pandas as pd
from experiments.runtime import sha256, write_json, write_csv
from experiments.metrics import binary_metrics, normal_threshold

ROOT = Path(__file__).resolve().parents[1]
ROBOT_LABELS = {
    1: "Water",
    2: "Class 2 (label naming unresolved)",
    3: "Class 3 (label naming unresolved)",
    4: "Defects",
    5: "Hanging cable",
    6: "Floor",
    7: "Human",
    8: "Screws",
}


def import_confirmation(returned, bundle, archive):
    """Verify the complete export before preserving a compact, reproducible reference."""
    import hashlib
    from experiments.run_confirmation import review_export

    review = review_export(returned, bundle)
    reference = io.BytesIO()
    with (
        zipfile.ZipFile(bundle) as original,
        zipfile.ZipFile(reference, "w", compression=zipfile.ZIP_DEFLATED) as compact,
    ):
        for name in original.namelist():
            if name in {"bundle_manifest.json", "planned_protocol.json"} or (
                name.endswith(".csv") and ("/" not in name or name.startswith("seed0/"))
            ):
                compact.writestr(name, original.read(name))
    members = {
        "returned.zip": Path(returned).read_bytes(),
        "input_reference.zip": reference.getvalue(),
        "review.json": json.dumps(review, indent=2, allow_nan=False).encode(),
        "verifier_source.py": Path(__file__)
        .with_name("run_confirmation.py")
        .read_bytes(),
    }
    receipt = {name: hashlib.sha256(raw).hexdigest() for name, raw in members.items()}
    members["receipt.json"] = json.dumps(receipt, indent=2).encode()
    temporary = archive.with_suffix(".tmp")
    with zipfile.ZipFile(archive) as old:
        if any(n.startswith("confirmation/") for n in old.namelist()):
            raise ValueError("Confirmation evidence already exists; refuse replacement")
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as out:
            for item in old.infolist():
                out.writestr(item, old.read(item.filename))
            for name, raw in members.items():
                out.writestr("confirmation/" + name, raw)
    with zipfile.ZipFile(temporary) as check:
        if check.testzip() is not None:
            raise ValueError("Evidence archive failed CRC verification")
        load_confirmation(check)
    temporary.replace(archive)


@lru_cache(maxsize=1)
def verified_confirmation(returned, reference, saved_review):
    """Recompute metrics from scores; cache only identical input bytes within a process."""
    import tempfile
    from experiments.run_confirmation import review_export, json_safe

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "returned.zip").write_bytes(returned)
        (root / "reference.zip").write_bytes(reference)
        actual = review_export(root / "returned.zip", root / "reference.zip")
    expected = json.loads(saved_review)
    # The compact reference contains original metadata and seed-0 scores, not images.
    # Its file hash differs from the issued full bundle, whose hash remains in review.
    actual["bundle_sha256"] = expected["bundle_sha256"]

    def compare(a, b):
        if isinstance(b, dict):
            if a.keys() != b.keys():
                raise ValueError("Confirmation review keys differ")
            for key in b:
                compare(a[key], b[key])
        elif isinstance(b, list):
            if len(a) != len(b):
                raise ValueError("Confirmation review length differs")
            for x, y in zip(a, b):
                compare(x, y)
        elif isinstance(b, float):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
        elif a != b:
            raise ValueError("Confirmation review differs from recomputed results")

    compare(actual, expected)
    with zipfile.ZipFile(io.BytesIO(returned)) as z:
        temporal = []
        for model in ("source600", "matched", "augmented"):
            frame = pd.read_csv(io.BytesIO(z.read(f"run/{model}/temporal.csv")))
            temporal.extend(frame.assign(model=model).to_dict("records"))
        robust = pd.read_csv(io.BytesIO(z.read("run/robustness/comparison.csv")))
        from experiments.metrics import alarm_budget_metrics

        alarm_budgets = []
        for seed in range(3):
            for count in (600, 2400):
                frame = pd.read_csv(
                    io.BytesIO(z.read(f"run/seeds/{seed}_{count}/test.csv"))
                )
                alarm_budgets.append(
                    dict(
                        seed=seed,
                        training_images=count,
                        **alarm_budget_metrics(
                            frame.label.ne(0).astype(int), frame.score
                        ),
                    )
                )
    return json_safe(
        dict(
            **expected,
            temporal_rows=temporal,
            robustness_rows=robust.to_dict("records"),
            alarm_budgets=alarm_budgets,
        )
    )


def load_confirmation(z):
    import hashlib

    prefix = "confirmation/"
    if prefix + "receipt.json" not in z.namelist():
        return None
    receipt = json.loads(z.read(prefix + "receipt.json"))
    required = {
        "returned.zip",
        "input_reference.zip",
        "review.json",
        "verifier_source.py",
    }
    if set(receipt) != required:
        raise ValueError("Incomplete confirmation receipt")
    raw = {name: z.read(prefix + name) for name in required}
    for name in required:
        if hashlib.sha256(raw[name]).hexdigest() != receipt[name]:
            raise ValueError("Confirmation evidence changed")
    return verified_confirmation(
        raw["returned.zip"], raw["input_reference.zip"], raw["review.json"]
    )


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
    per_class = []
    for label in sorted(set(labels) - {0}):
        mask = labels == label
        count = int(mask.sum())
        baseline_tp = int(np.sum(mask & predictions[600]))
        candidate_tp = int(np.sum(mask & predictions[2400]))
        per_class.append(
            dict(
                class_id=int(label),
                name=ROBOT_LABELS[int(label)],
                hazard_frames=count,
                baseline_detected=baseline_tp,
                candidate_detected=candidate_tp,
                baseline_recall=baseline_tp / count,
                candidate_recall=candidate_tp / count,
                recovered=int(np.sum(mask & ~predictions[600] & predictions[2400])),
                newly_missed=int(np.sum(mask & predictions[600] & ~predictions[2400])),
                remaining_misses=count - candidate_tp,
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
        per_class=per_class,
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
            if "localization_focus/review.json" in z.namelist():
                result["localization"]["focus"] = load_focus_review(z)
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


def load_focus_review(z):
    import hashlib
    from experiments.run_mvtec import focus_summary

    prefix = "localization_focus/"
    receipt = json.loads(z.read(prefix + "receipt.json"))
    for name, digest in receipt.items():
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != digest:
            raise ValueError("Spatial-focus receipt changed")
    report = json.loads(z.read(prefix + "review.json"))
    if report["protocol"]["code_sha256"] != receipt["source.py"]:
        raise ValueError("Spatial-focus source identity differs")
    for name, digest in report["sources"].items():
        if hashlib.sha256(z.read(name)).hexdigest() != digest:
            raise ValueError("Spatial-focus input changed")
    original = pd.read_csv(io.BytesIO(z.read("mvtec_localization/per_image.csv")))
    rows = pd.read_csv(io.BytesIO(z.read(prefix + "per_image.csv")))
    keys = [
        "category",
        "image_sha256",
        "mask_sha256",
        "label",
        "flag",
        "crop_defect_fraction",
        "area_band",
    ]
    pd.testing.assert_frame_equal(rows[keys], original[keys], check_dtype=False)
    if (
        not rows.peak_hit.isin([0, 1]).all()
        or not rows.peak_x.between(0, 223).all()
        or not rows.peak_y.between(0, 223).all()
        or not rows.peak_ties.ge(1).all()
    ):
        raise ValueError("Invalid spatial-focus measurements")
    np.testing.assert_allclose(
        rows.uniform_point_reference, rows.crop_defect_fraction, atol=1e-12, rtol=0
    )
    actual = pd.DataFrame(focus_summary(rows))
    expected = pd.DataFrame(report["groups"])
    pd.testing.assert_frame_equal(
        actual, expected, check_dtype=False, atol=1e-12, rtol=0
    )
    return dict(groups=report["groups"], protocol=report["protocol"])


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
        labels = ROBOT_LABELS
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

        confirmation = load_confirmation(z)
        if confirmation:
            sources.append("confirmation/receipt.json")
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
        confirmation=confirmation,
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


def verify_final_gpu(results_zip, input_bundle, evidence, output):
    import hashlib
    from experiments.run_robustness import (
        compare_device_scores,
        normal_validation_profile,
    )
    from experiments.robustness import CONDITIONS, burst_mask, replace_scores
    from experiments.temporal import evaluate

    def digest(raw):
        return hashlib.sha256(raw).hexdigest()

    def match(actual, expected):
        if isinstance(expected, dict):
            if set(actual) != set(expected):
                raise ValueError("Verification keys differ")
            for key in expected:
                match(actual[key], expected[key])
        elif isinstance(expected, list):
            if len(actual) != len(expected):
                raise ValueError("Verification lengths differ")
            for a, b in zip(actual, expected):
                match(a, b)
        elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)
        elif actual != expected:
            raise ValueError("Verification value differs")

    with (
        zipfile.ZipFile(results_zip) as z,
        zipfile.ZipFile(input_bundle) as inputs,
        zipfile.ZipFile(evidence) as previous,
    ):
        names = z.namelist()
        receipt = json.loads(z.read("export_receipt.json"))
        if (
            len(names) != len(set(names))
            or set(names) != set(receipt) | {"export_receipt.json"}
            or z.testzip() is not None
        ):
            raise ValueError("Incomplete or duplicate result members")
        for name, expected in receipt.items():
            if digest(z.read(name)) != expected:
                raise ValueError(f"Changed export member: {name}")
        bundled = json.loads(inputs.read("bundle_manifest.json"))
        pinned = json.loads(previous.read("final_evaluation/bundle_receipt.json"))
        if (
            sha256(input_bundle) != pinned["sha256"]
            or z.read("input_bundle_sha256.txt").decode().strip() != pinned["sha256"]
        ):
            raise ValueError("Input bundle differs from the prepared experiment")
        match(json.loads(z.read("bundle_manifest.json")), bundled)
        amended_hash = sha256(ROOT / "experiments/run_robustness.py")
        for name, identity in bundled["files"].items():
            if name.startswith(("experiments/", "app/")):
                raw = z.read("code/" + name)
                expected = (
                    amended_hash
                    if name == "experiments/run_robustness.py"
                    else identity["sha256"]
                )
                if digest(raw) != expected:
                    raise ValueError(f"Unreviewed source change: {name}")
            elif name in (
                "config.json",
                "calibration_manifest.csv",
                "training_manifest.csv",
            ) or name.startswith("source/"):
                if z.read(name) != inputs.read(name):
                    raise ValueError(f"Frozen input changed: {name}")
        run = json.loads(z.read("run.json"))
        identity = json.loads(z.read("identity.json"))
        if (
            run["status"] != "complete"
            or run["conditions"] != list(CONDITIONS)
            or identity["smoke"]
        ):
            raise ValueError("Full robustness study is incomplete")
        if (
            digest(z.read("identity.json")) != run["identity_sha256"]
            or identity["runner_sha256"] != amended_hash
        ):
            raise ValueError("Runner provenance mismatch")
        for name, key in [
            ("config.json", "config_sha256"),
            ("calibration_manifest.csv", "calibration_manifest_sha256"),
            ("training_manifest.csv", "training_manifest_sha256"),
            ("source/manifest.csv", "manifest_sha256"),
        ]:
            if digest(z.read(name)) != identity[key]:
                raise ValueError("Input identity mismatch")
        config = json.loads(z.read("config.json"))
        if (
            identity["checkpoint_sha256"] != bundled["checkpoint_sha256"]
            or config["checkpoint_sha256"] != bundled["checkpoint_sha256"]
            or identity["image_size"] != 512
        ):
            raise ValueError("Wrong checkpoint or image resolution")
        initial = json.loads(z.read("initial_identity.json"))
        update = json.loads(z.read("compatibility_update.json"))
        if (
            initial["runner_sha256"]
            != bundled["files"]["experiments/run_robustness.py"]["sha256"]
            or update["current_runner_sha256"] != amended_hash
            or update["previous_runner_sha256"] != initial["runner_sha256"]
        ):
            raise ValueError("Unverified compatibility amendment")
        match(
            {k: v for k, v in initial.items() if k != "runner_sha256"},
            {k: v for k, v in identity.items() if k != "runner_sha256"},
        )

        def table(name):
            return pd.read_csv(io.BytesIO(z.read(name)))

        manifest = table("source/manifest.csv")
        calibration = table("calibration_manifest.csv")
        training = table("training_manifest.csv")
        if (
            len(manifest) != 2700
            or manifest.window.nunique() != 18
            or len(calibration) != 2801
        ):
            raise ValueError("Unexpected evaluation population")
        expected_images = {
            str(r.frame_id): bundled["files"]["data/" + r.path]["sha256"]
            for r in manifest.itertuples()
        }
        match(identity["source_images"], expected_images)

        def cache_scores(name, images):
            cache = json.loads(z.read(name))
            match(
                cache["identity"],
                dict(
                    schema=1,
                    checkpoint_sha256=bundled["checkpoint_sha256"],
                    model_version=identity["model_version"],
                    images=images,
                ),
            )
            scores = {int(k): float(v) for k, v in cache["scores"].items()}
            if (
                set(scores) != {int(k) for k in images}
                or not np.isfinite(list(scores.values())).all()
            ):
                raise ValueError("Incomplete/nonfinite score cache")
            return scores

        clean_scores = cache_scores("clean_cache.json", expected_images)
        clean = manifest.assign(score=manifest.frame_id.map(clean_scores))
        pd.testing.assert_frame_equal(
            table("clean_scores.csv"), clean, check_dtype=False, atol=1e-9, rtol=0
        )
        cal_images = {str(r.frame_id): r.sha256 for r in calibration.itertuples()}
        cal_scores = cache_scores("calibration_cache.json", cal_images)
        pd.testing.assert_frame_equal(
            table("calibration_scores.csv"),
            calibration.assign(score=calibration.frame_id.map(cal_scores)),
            check_dtype=False,
            atol=1e-9,
            rtol=0,
        )
        profile = normal_validation_profile(
            calibration,
            cal_scores,
            set(training.sha256) | set(expected_images.values()),
        )
        profile.update(checkpoint_sha256=bundled["checkpoint_sha256"], image_size=512)
        match(json.loads(z.read("adapted_profile.json")), profile)
        reference = table("source/scores.csv").set_index("frame_id")
        parity = compare_device_scores(
            clean.frame_id,
            clean.label,
            clean.frame_id.map(reference.score),
            clean.score,
            {k: config[k] for k in ("caution", "halt")},
            True,
        )
        match(json.loads(z.read("parity.json")), parity)
        if not parity["passed"]:
            raise ValueError("Reviewed numerical compatibility failed")
        policies = {"source_v1": config, "v3_normal_validation": profile}
        rebuilt = []
        for policy, thresholds in policies.items():
            rebuilt.append(
                evaluate(
                    clean, thresholds["caution"], thresholds["halt"], run["step"]
                ).assign(
                    policy=policy,
                    condition="clean",
                    schedule="clean",
                    corrupted_frames=0,
                )
            )
        for condition in CONDITIONS:
            cache = json.loads(z.read(condition + "_cache.json"))
            scores = cache_scores(
                condition + "_cache.json", cache["identity"]["images"]
            )
            if set(scores) != set(clean_scores):
                raise ValueError("Corruption population differs")
            for schedule, mask in [
                ("persistent", np.ones(len(clean), bool)),
                (
                    "burst",
                    burst_mask(
                        clean,
                        identity["period"],
                        identity["burst_length"],
                        identity["seed"],
                    ),
                ),
            ]:
                altered = replace_scores(clean, scores, mask).assign(corrupted=mask)
                pd.testing.assert_frame_equal(
                    table(f"{condition}_{schedule}_scores.csv"),
                    altered,
                    check_dtype=False,
                    atol=1e-9,
                    rtol=0,
                )
                for policy, thresholds in policies.items():
                    rebuilt.append(
                        evaluate(
                            altered,
                            thresholds["caution"],
                            thresholds["halt"],
                            run["step"],
                        ).assign(
                            policy=policy,
                            condition=condition,
                            schedule=schedule,
                            corrupted_frames=int(mask.sum()),
                        )
                    )
        rebuilt = pd.concat(rebuilt, ignore_index=True)
        pd.testing.assert_frame_equal(
            table("comparison.csv"), rebuilt, check_dtype=False, atol=1e-9, rtol=1e-10
        )
        if len(rebuilt) != 340:
            raise ValueError("Missing policy/condition/smoother combinations")
        report = dict(
            status="verified",
            returned_zip_sha256=sha256(results_zip),
            input_bundle_sha256=pinned["sha256"],
            checkpoint_sha256=bundled["checkpoint_sha256"],
            rows_recomputed=len(rebuilt),
            conditions=list(CONDITIONS),
            calibration_frames=len(calibration),
            sequence_frames=len(clean),
            windows=18,
            parity=parity,
            profile=profile,
            deployment_approved=False,
            conclusion="Normal-only recalibration sharply reduces false stops but misses most hazards. Candidate rejected for deployment; the original-v1 live profile remains unchanged.",
            clean=rebuilt[
                (rebuilt.condition == "clean") & (rebuilt.method == "raw")
            ].to_dict("records"),
            sources=receipt,
            verifier_sha256=sha256(Path(__file__)),
        )
        write_json(output, report)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ("sources", "parity", "profile")
                },
                indent=2,
            )
        )
    return report


def load_final_gpu(z):
    import hashlib

    prefix = "final_gpu/"
    if prefix + "verification.json" not in z.namelist():
        return None
    receipt = json.loads(z.read(prefix + "receipt.json"))
    for name, key in [
        ("verification.json", "verification_sha256"),
        ("verifier_source.py", "verifier_sha256"),
    ]:
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != receipt[key]:
            raise ValueError("GPU verification receipt changed")
    verified = json.loads(z.read(prefix + "verification.json"))
    if (
        verified["status"] != "verified"
        or verified["rows_recomputed"] != 340
        or verified["deployment_approved"]
    ):
        raise ValueError("Unexpected GPU verification/deployment status")
    for name, expected in verified["sources"].items():
        if hashlib.sha256(z.read(prefix + name)).hexdigest() != expected:
            raise ValueError("Verified GPU evidence changed")
    table = pd.read_csv(io.BytesIO(z.read(prefix + "comparison.csv")))
    rows = table.astype(object).where(pd.notna(table), None).to_dict("records")
    return dict(
        rows=rows,
        clean=verified["clean"],
        parity=verified["parity"],
        calibration_frames=verified["calibration_frames"],
        sequence_frames=verified["sequence_frames"],
        conclusion=verified["conclusion"],
        checkpoint_sha256=verified["checkpoint_sha256"],
        status="verified; candidate rejected",
    )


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
        gpu=load_final_gpu(z),
        gpu_status="Full final-model GPU evaluation verified. Recalibration candidate rejected because hazard recall falls to 7%."
        if "final_gpu/verification.json" in z.namelist()
        else "Final-model GPU evaluation awaits verified results.",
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
    parser.add_argument("--import-confirmation", type=Path)
    parser.add_argument("--verify-final-results", type=Path)
    parser.add_argument("--input-bundle", type=Path)
    parser.add_argument("--verification-output", type=Path)
    parser.add_argument("--sensitivity-output", type=Path)
    parser.add_argument("--evaluation-output", type=Path)
    parser.add_argument("--paper-dir", type=Path)
    parser.add_argument("--appearance-output", type=Path)
    parser.add_argument("--dataset-zip", type=Path)
    args = parser.parse_args()
    if args.import_confirmation:
        if not args.input_bundle:
            parser.error("--input-bundle is required")
        import_confirmation(
            args.import_confirmation, args.input_bundle, ROOT / "results/evidence.zip"
        )
    elif args.verify_final_results:
        if not args.input_bundle or not args.verification_output:
            parser.error(
                "Verification requires --input-bundle and --verification-output"
            )
        verify_final_gpu(
            args.verify_final_results,
            args.input_bundle,
            ROOT / "results/evidence.zip",
            args.verification_output,
        )
    elif args.evaluation_output:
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
