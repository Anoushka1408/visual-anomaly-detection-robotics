"""Frozen seed confirmation, matched-release temporal study and one robustness candidate."""

import argparse
import gc
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pandas as pd

from experiments.metrics import binary_metrics, normal_threshold, simulate
from experiments.robustness import (
    CONDITIONS,
    burst_mask,
    corrupt,
    replace_scores,
    window_seed,
)
from experiments.run_foundation import freeze
from experiments.run_resolution import build_memory
from experiments.runtime import (
    PatchcorePredictor,
    score_cached,
    sha256,
    write_csv,
    write_json,
)
from experiments.sequences import validate_sequences
from experiments.temporal import evaluate

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
BUDGETS = (600, 2400)


def protocol():
    return dict(
        schema=1,
        image_size=512,
        memory_vectors=6144,
        candidates_per_source=256,
        seeds=list(SEEDS),
        training_budgets=list(BUDGETS),
        randomness="Coreset projection/selection seeds only; training membership and patch candidates stay fixed. Seed 0 is the archived run, with its original environment retained.",
        calibration="Each model uses clean normal validation p90/p95; no test-selected thresholds.",
        seed_primary="All three paired seeds: higher AUROC and recall at p95, with FPR increase no greater than 3 percentage points.",
        temporal_primary="Matched-v3 median5 vs raw: fewer false HALT episodes; recall loss <=2 percentage points; no onset-coverage loss; median delay increase <=3 sampled frames.",
        augmentation=["original", "brightness_0.8", "brightness_1.2", "gaussian_0.7"],
        augmentation_candidates="64 candidates per view, four views per normal source image; same 153600-candidate pool and 6144-vector bank as the 600-image control.",
        robustness_primary="Mean raw AUROC gain >=0.01 over six persistent blur/brightness conditions; mean HALT FPR no worse, mean HALT recall loss <=0.02. Clean AUROC loss <=0.01, recall loss <=0.02, FPR increase <=0.01. Occlusion is reported separately with original labels.",
        sequence_scope="Existing v3.1 ordered, fixed-stride windows; official labels/environments checked. Recording IDs unavailable, so no independent-recording or proven continuous-video claim.",
        scope="Post-result exploratory confirmation on previously exposed test sets. Settings frozen before these new runs; all seeds and conditions retained. No automatic deployment.",
    )


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def checked_frames(frame, root):
    required = {"frame_id", "label", "path", "sha256"}
    if (
        not required.issubset(frame)
        or frame[list(required)].isna().any().any()
        or frame.frame_id.duplicated().any()
    ):
        raise ValueError("Missing or duplicate frame identity")
    root = Path(root).resolve()
    for row in frame.itertuples():
        path = (root / row.path).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or sha256(path) != row.sha256
        ):
            raise ValueError(f"Missing or changed input: {row.path}")
    return frame


def check_splits(train, validation, test):
    if train.empty or validation.empty or test.empty:
        raise ValueError("Empty study split")
    if (train.label != 0).any() or (validation.label != 0).any():
        raise ValueError("Training and calibration must be normal only")
    for a, b in ((train, validation), (train, test), (validation, test)):
        if (
            a.sha256.duplicated().any()
            or b.sha256.duplicated().any()
            or set(a.sha256) & set(b.sha256)
        ):
            raise ValueError("Duplicate content or overlapping study splits")


def seed_summary(rows):
    frame = pd.DataFrame(rows)
    if frame.duplicated(["seed", "training_images"]).any():
        raise ValueError("Duplicate seed/budget result")
    if set(map(tuple, frame[["seed", "training_images"]].to_numpy())) != {
        (s, n) for s in SEEDS for n in BUDGETS
    }:
        raise ValueError("Incomplete seed comparison")
    paired = []
    for seed in SEEDS:
        a = frame[(frame.seed == seed) & (frame.training_images == 600)].iloc[0]
        b = frame[(frame.seed == seed) & (frame.training_images == 2400)].iloc[0]
        delta = {
            k: float(b[k] - a[k])
            for k in ("auroc", "recall", "false_positive_rate", "f1")
        }
        paired.append(
            dict(
                seed=seed,
                **delta,
                passed=delta["auroc"] > 0
                and delta["recall"] > 0
                and delta["false_positive_rate"] <= 0.03,
            )
        )
    return dict(
        all_seeds_pass=all(r["passed"] for r in paired),
        paired=paired,
        variation=[
            dict(
                training_images=n,
                metric=k,
                mean=float(g[k].mean()),
                minimum=float(g[k].min()),
                maximum=float(g[k].max()),
            )
            for n, g in frame.groupby("training_images")
            for k in ("auroc", "recall", "false_positive_rate", "f1")
        ],
        limitation="Three coreset seeds do not estimate training-subset uncertainty; no confidence interval is inferred from three runs.",
    )


def temporal_summary(rows):
    raw = rows[rows.method == "raw"].iloc[0]
    candidate = rows[(rows.method == "median") & (rows.window == 5)].iloc[0]
    passed = (
        candidate.false_halt_episodes < raw.false_halt_episodes
        and candidate.halt_frame_recall >= raw.halt_frame_recall - 0.02
        and candidate.halt_detect >= raw.halt_detect
        and np.isfinite(candidate.median_halt_delay)
        and np.isfinite(raw.median_halt_delay)
        and candidate.median_halt_delay <= raw.median_halt_delay + 3
    )
    return dict(
        primary="median5",
        passed=bool(passed),
        raw=raw.to_dict(),
        candidate=candidate.to_dict(),
    )


def robustness_summary(rows):
    raw = rows[rows.method == "raw"]
    clean = raw[(raw.condition == "clean") & (raw.schedule == "clean")].set_index(
        "model"
    )
    conditions = [c for c in CONDITIONS if not c.startswith("occlusion")]
    primary = raw[(raw.schedule == "persistent") & raw.condition.isin(conditions)]
    if (
        len(primary) != 12
        or len(clean) != 2
        or primary.duplicated(["model", "condition"]).any()
    ):
        raise ValueError("Incomplete paired robustness conditions")
    if set(primary.model) != {"matched", "augmented"} or set(clean.index) != {
        "matched",
        "augmented",
    }:
        raise ValueError("Wrong robustness controls")
    delta = {}
    for metric in ("auroc", "halt_frame_recall", "halt_frame_false_positive_rate"):
        means = primary.groupby("model")[metric].mean()
        delta[metric] = float(means["augmented"] - means["matched"])
    a, b = clean.loc["matched"], clean.loc["augmented"]
    clean_delta = {k: float(b[k] - a[k]) for k in delta}
    passed = (
        delta["auroc"] >= 0.01
        and delta["halt_frame_recall"] >= -0.02
        and delta["halt_frame_false_positive_rate"] <= 0
        and clean_delta["auroc"] >= -0.01
        and clean_delta["halt_frame_recall"] >= -0.02
        and clean_delta["halt_frame_false_positive_rate"] <= 0.01
    )
    return dict(
        passed=bool(passed),
        mean_persistent_delta=delta,
        clean_delta=clean_delta,
        conditions=conditions,
        occlusion_note="Not augmented as normal; original hazard masks/labels may be hidden. All occlusion outcomes are reported, outside the primary acceptance rule.",
    )


def augmented_training(train, root, work):
    rows = []
    for row in train.itertuples():
        image = cv2.imread(str(root / row.path))
        if image is None:
            raise ValueError("Unreadable training image")
        views = [
            image,
            np.clip(image.astype(np.float32) * 0.8, 0, 255).astype(np.uint8),
            np.clip(image.astype(np.float32) * 1.2, 0, 255).astype(np.uint8),
            cv2.GaussianBlur(image, (0, 0), 0.7),
        ]
        for view, pixels in enumerate(views):
            target = work / "augmented" / f"{row.source_frame_id:06d}_{view}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), pixels):
                raise OSError("Could not save augmented image")
            rows.append(
                dict(
                    frame_id=len(rows),
                    source_frame_id=int(row.source_frame_id) * 4 + view,
                    label=0,
                    source_sha256=row.sha256,
                    view=view,
                    path=str(target.relative_to(work)),
                    sha256=sha256(target),
                )
            )
    return pd.DataFrame(rows)


def score(frame, root, checkpoint, folder, name, identity):
    values = score_cached(
        frame,
        root,
        checkpoint,
        folder / (name + "_cache.json"),
        lambda: PatchcorePredictor(
            checkpoint,
            folder / "_work",
            4,
            0,
            accelerator="gpu",
            pre_trained=False,
            image_size=512,
        ),
        identity,
        64,
    )
    result = frame.assign(score=frame.frame_id.map(values))
    write_csv(folder / (name + ".csv"), result)
    gc.collect()
    return result


def run_seeds(bundle, output, work, identity):
    train = checked_frames(pd.read_csv(bundle / "v1_train.csv"), bundle)
    evaluation = checked_frames(pd.read_csv(bundle / "v1_eval.csv"), bundle)
    val, test = (
        evaluation[evaluation.split == "val"],
        evaluation[evaluation.split == "test"],
    )
    check_splits(train, val, test)
    if len(train) != 2400 or len(val) != 2040 or len(test) != 17971:
        raise ValueError("Wrong frozen v1 population")
    rows, classes = [], []
    for seed in SEEDS:
        for count in BUDGETS:
            subset = train[train.minimum_budget <= count].sort_values("source_frame_id")
            if len(subset) != count:
                raise ValueError("Wrong nested training budget")
            folder = output / "seeds" / f"{seed}_{count}"
            if seed == 0:
                validation = pd.read_csv(bundle / f"seed0/{count}/validation.csv")
                scored = pd.read_csv(bundle / f"seed0/{count}/test.csv")
                for expected, actual in ((val, validation), (test, scored)):
                    keys = ["frame_id", "sha256", "label"]
                    pd.testing.assert_frame_equal(
                        expected[keys].sort_values("frame_id").reset_index(drop=True),
                        actual[keys].sort_values("frame_id").reset_index(drop=True),
                    )
                write_csv(folder / "validation.csv", validation)
                write_csv(folder / "test.csv", scored)
            else:
                checkpoint = build_memory(
                    bundle / "baseline.ckpt",
                    subset,
                    bundle,
                    folder,
                    512,
                    6144,
                    "cuda",
                    4,
                    seed=seed,
                    feature_cache=work / f"features_v1_{count}",
                )
                validation = score(
                    val, bundle, checkpoint, folder, "validation", identity
                )
                thresholds = {
                    "caution": normal_threshold(validation.score, 90),
                    "halt": normal_threshold(validation.score, 95),
                }
                freeze(
                    folder / "policy.json",
                    dict(**thresholds, checkpoint_sha256=sha256(checkpoint)),
                )
                scored = score(test, bundle, checkpoint, folder, "test", identity)
            halt = normal_threshold(validation.score, 95)
            rows.append(
                dict(
                    seed=seed,
                    training_images=count,
                    threshold=halt,
                    **binary_metrics(
                        scored.label.ne(0).astype(int), scored.score, halt
                    ),
                )
            )
            for label in sorted(scored.label.unique()):
                if label == 0:
                    continue
                part = scored[(scored.label == 0) | (scored.label == label)]
                classes.append(
                    dict(
                        seed=seed,
                        training_images=count,
                        label=int(label),
                        **binary_metrics(
                            part.label.ne(0).astype(int), part.score, halt
                        ),
                    )
                )
            write_csv(output / "seeds/comparison.csv", pd.DataFrame(rows))
            write_csv(output / "seeds/per_class.csv", pd.DataFrame(classes))
            print(f"Completed seed {seed}, training {count}", flush=True)
    write_json(output / "seeds/summary.json", json_safe(seed_summary(rows)))


def matched_model(bundle, output, work, identity, augment=False):
    train = checked_frames(pd.read_csv(bundle / "v3_train.csv"), bundle)
    val = checked_frames(pd.read_csv(bundle / "v3_val.csv"), bundle)
    sequence = checked_frames(pd.read_csv(bundle / "v3_sequences.csv"), bundle)
    check_splits(train, val, sequence)
    validate_sequences(sequence, 3)
    if (len(train), len(val), len(sequence)) != (600, 2801, 2700):
        raise ValueError("Wrong frozen v3 population")
    name = "augmented" if augment else "matched"
    folder = output / name
    fit_train = augmented_training(train, bundle, work) if augment else train
    if augment:
        write_csv(folder / "augmented_manifest.csv", fit_train)
    checkpoint = build_memory(
        bundle / "baseline.ckpt",
        fit_train,
        work if augment else bundle,
        folder,
        512,
        6144,
        "cuda",
        4,
        seed=0,
        feature_cache=work / ("features_" + name),
        candidates=64 if augment else 256,
    )
    validation = score(val, bundle, checkpoint, folder, "validation", identity)
    policy = dict(
        caution=normal_threshold(validation.score, 90),
        halt=normal_threshold(validation.score, 95),
        checkpoint_sha256=sha256(checkpoint),
    )
    freeze(folder / "policy.json", policy)
    clean = score(sequence, bundle, checkpoint, folder, "clean", identity)
    table = evaluate(clean, policy["caution"], policy["halt"], 3)
    write_csv(folder / "temporal.csv", table)
    write_json(folder / "temporal_summary.json", json_safe(temporal_summary(table)))
    windows = [w.sort_values("t") for _, w in clean.groupby("window")]
    write_json(
        folder / "fixed_fsm.json",
        json_safe(
            dict(
                settings=dict(caution_frames=2, halt_frames=3, release_frames=3),
                metrics=simulate(windows, policy["caution"], policy["halt"], 2, 3, 3),
                scope="Fixed persistence control, not test-selected or F1-optimised",
            )
        ),
    )
    return checkpoint, policy, clean


def run_matched(bundle, output, work, identity):
    matched_model(bundle, output, work, identity)
    # Same 600-image source model, calibrated on the same target-normal images.
    val = pd.read_csv(bundle / "v3_val.csv")
    sequence = pd.read_csv(bundle / "v3_sequences.csv")
    folder = output / "source600"
    validation = score(
        val, bundle, bundle / "baseline.ckpt", folder, "validation", identity
    )
    policy = dict(
        caution=normal_threshold(validation.score, 90),
        halt=normal_threshold(validation.score, 95),
    )
    freeze(
        folder / "policy.json",
        dict(**policy, checkpoint_sha256=sha256(bundle / "baseline.ckpt")),
    )
    clean = score(sequence, bundle, bundle / "baseline.ckpt", folder, "clean", identity)
    write_csv(
        folder / "temporal.csv", evaluate(clean, policy["caution"], policy["halt"], 3)
    )


def run_robustness(bundle, output, work, identity):
    rows = []
    for name in ("matched", "augmented"):
        checkpoint, policy, clean = matched_model(
            bundle, output, work, identity, name == "augmented"
        )
        rows.append(
            evaluate(clean, policy["caution"], policy["halt"], 3).assign(
                model=name, condition="clean", schedule="clean"
            )
        )
        for condition in CONDITIONS:
            corruption_receipt = work / "corruptions" / (condition + ".json")
            corruption_hashes = (
                json.loads(corruption_receipt.read_text())
                if corruption_receipt.exists()
                else {}
            )
            altered = clean.drop(columns="score").copy()
            paths = []
            for row in clean.itertuples():
                target = work / "corruptions" / condition / f"{row.frame_id:06d}.png"
                if not target.exists() or str(row.frame_id) not in corruption_hashes:
                    pixels = cv2.imread(str(bundle / row.path))
                    pixels = corrupt(pixels, condition, window_seed(row.window, 0))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(target), pixels):
                        raise OSError("Cannot save corruption")
                    corruption_hashes[str(row.frame_id)] = sha256(target)
                elif sha256(target) != corruption_hashes[str(row.frame_id)]:
                    raise ValueError("Cached corruption changed")
                paths.append(str(target.relative_to(work)))
            write_json(corruption_receipt, corruption_hashes)
            altered["path"] = paths
            altered["sha256"] = [corruption_hashes[str(i)] for i in altered.frame_id]
            degraded = score(
                altered, work, checkpoint, output / name, condition, identity
            )
            values = degraded.set_index("frame_id").score.to_dict()
            for schedule, mask in (
                ("persistent", np.ones(len(clean), bool)),
                ("burst", burst_mask(clean, 15, 3, 0)),
            ):
                joined = replace_scores(clean, values, mask)
                rows.append(
                    evaluate(joined, policy["caution"], policy["halt"], 3).assign(
                        model=name, condition=condition, schedule=schedule
                    )
                )
            write_csv(
                output / "robustness/comparison.csv", pd.concat(rows, ignore_index=True)
            )
            print(f"Completed {name}: {condition}", flush=True)
    table = pd.concat(rows, ignore_index=True)
    write_json(output / "robustness/summary.json", json_safe(robustness_summary(table)))


def export(output, bundle):
    destination = output / "confirmation_results.zip"
    temporary = destination.with_suffix(".tmp")
    receipt = {}
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for root, prefix in (
            (output, "run/"),
            (bundle / "experiments", "code/experiments/"),
            (bundle / "app", "code/app/"),
        ):
            for path in sorted(root.rglob("*")):
                if (
                    not path.is_file()
                    or path.suffix not in (".json", ".csv", ".py")
                    or any(
                        v in path.relative_to(root).parts
                        for v in ("_work", "__pycache__")
                    )
                ):
                    continue
                name = prefix + path.relative_to(root).as_posix()
                z.write(path, name)
                receipt[name] = sha256(path)
        for path in sorted(bundle.glob("*.csv")):
            name = "inputs/" + path.name
            z.write(path, name)
            receipt[name] = sha256(path)
        z.writestr("export_receipt.json", json.dumps(receipt, indent=2))
    temporary.replace(destination)
    print(
        f"Results backed up: {destination}. Checkpoints remain in Drive run folders.",
        flush=True,
    )


def run(bundle, output, work, stage):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU unavailable; setup/export can run on CPU, model stages need a GPU"
        )
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    receipt = json.loads((bundle / "bundle_manifest.json").read_text())
    for name, expected in receipt.items():
        if name.startswith(("experiments/", "app/")) or name.endswith(
            (".csv", ".ckpt")
        ):
            if sha256(bundle / name) != expected:
                raise ValueError(f"Bundle input changed: {name}")
    frozen = dict(
        **protocol(),
        inputs={k: v for k, v in receipt.items() if not k.endswith((".jpg", ".png"))},
        versions={n: version(n) for n in ("torch", "torchvision", "anomalib", "numpy")},
        opencv=cv2.__version__,
        device="cuda",
        batch=4,
    )
    freeze(output / "protocol.json", frozen)
    freeze(work / "identity.json", frozen)
    identity = sha256(output / "protocol.json")
    for current in ["seeds", "matched", "robustness"] if stage == "all" else [stage]:
        previous = {"matched": "seeds", "robustness": "matched"}.get(current)
        if previous and not (output / (previous + "_complete.json")).exists():
            raise ValueError(f"Finish {previous} before {current}")
        write_json(
            output / "run.json",
            dict(status="running", stage=current, protocol_sha256=identity),
        )
        {"seeds": run_seeds, "matched": run_matched, "robustness": run_robustness}[
            current
        ](bundle, output, work, identity)
        write_json(
            output / (current + "_complete.json"),
            dict(status="complete", protocol_sha256=identity),
        )
        write_json(
            output / "run.json",
            dict(
                status="stage_complete",
                stage=current,
                protocol_sha256=identity,
                all_stages_complete=all(
                    (output / (s + "_complete.json")).exists()
                    for s in ("seeds", "matched", "robustness")
                ),
            ),
        )
        export(output, bundle)


def review_export(returned, bundle):
    with zipfile.ZipFile(returned) as z, zipfile.ZipFile(bundle) as inputs:
        names = z.namelist()
        receipt = json.loads(z.read("export_receipt.json"))
        if len(names) != len(set(names)) or set(names) != set(receipt) | {
            "export_receipt.json"
        }:
            raise ValueError("Incomplete or duplicate export")
        for name, digest in receipt.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f"Changed export member: {name}")
        original = json.loads(inputs.read("bundle_manifest.json"))
        for name, digest in original.items():
            if name.startswith(("experiments/", "app/")):
                if hashlib.sha256(z.read("code/" + name)).hexdigest() != digest:
                    raise ValueError("Returned code differs from issued bundle")
            elif name.endswith(".csv") and "/" not in name:
                if z.read("inputs/" + name) != inputs.read(name):
                    raise ValueError("Input membership changed")
        frozen = json.loads(z.read("run/protocol.json"))
        planned = json.loads(inputs.read("planned_protocol.json"))
        if any(frozen[k] != v for k, v in planned.items()):
            raise ValueError("Planned settings changed")
        identity = hashlib.sha256(z.read("run/protocol.json")).hexdigest()
        for stage in ("seeds", "matched", "robustness"):
            info = json.loads(z.read("run/" + stage + "_complete.json"))
            if info != {"status": "complete", "protocol_sha256": identity}:
                raise ValueError("Incomplete experiment stage")

        def frame(name):
            return pd.read_csv(io.BytesIO(z.read(name)))

        def equal(actual, expected):
            if isinstance(expected, dict):
                if set(actual) != set(expected):
                    raise ValueError("Summary keys differ")
                for k in expected:
                    equal(actual[k], expected[k])
            elif isinstance(expected, list):
                if len(actual) != len(expected):
                    raise ValueError("Summary length differs")
                for a, b in zip(actual, expected):
                    equal(a, b)
            elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10)
            elif actual != expected:
                raise ValueError("Summary value differs")

        def scored(folder, name, expected, checkpoint):
            result = frame(f"run/{folder}/{name}.csv")
            pd.testing.assert_frame_equal(
                result.drop(columns="score"), expected, check_dtype=False
            )
            if not np.isfinite(result.score).all():
                raise ValueError("Nonfinite scores")
            cache = json.loads(z.read(f"run/{folder}/{name}_cache.json"))
            cache_id = cache["identity"]
            if (
                cache_id["checkpoint_sha256"] != checkpoint
                or cache_id["model_version"] != identity
                or cache_id["images"]
                != {str(r.frame_id): r.sha256 for r in expected.itertuples()}
            ):
                raise ValueError("Score identity differs")
            if set(cache["scores"]) != set(cache_id["images"]):
                raise ValueError("Incomplete cached scores")
            np.testing.assert_allclose(
                result.score,
                result.frame_id.astype(str).map(cache["scores"]),
                atol=1e-9,
                rtol=1e-10,
            )
            # JSON retains the scored floats exactly; CSV parsing can split tied ranks.
            result["score"] = result.frame_id.astype(str).map(cache["scores"])
            return result

        v1 = frame("inputs/v1_eval.csv")
        seed_rows = []
        class_rows = []
        for seed in SEEDS:
            for count in BUDGETS:
                folder = f"seeds/{seed}_{count}"
                if seed == 0:
                    validation = frame(f"run/{folder}/validation.csv")
                    test = frame(f"run/{folder}/test.csv")
                    for name, actual in (("validation", validation), ("test", test)):
                        reference = pd.read_csv(
                            io.BytesIO(inputs.read(f"seed0/{count}/{name}.csv"))
                        )
                        pd.testing.assert_frame_equal(
                            actual, reference, check_dtype=False
                        )
                else:
                    fit = json.loads(z.read(f"run/{folder}/fit.json"))
                    if (
                        fit["seed"] != seed
                        or fit["training_images"] != count
                        or fit["memory_vectors"] != 6144
                    ):
                        raise ValueError("Fit budget/seed changed")
                    checkpoint = fit["checkpoint_sha256"]
                    validation = scored(
                        folder,
                        "validation",
                        v1[v1.split == "val"].reset_index(drop=True),
                        checkpoint,
                    )
                    test = scored(
                        folder,
                        "test",
                        v1[v1.split == "test"].reset_index(drop=True),
                        checkpoint,
                    )
                    policy = json.loads(z.read(f"run/{folder}/policy.json"))
                    equal(
                        policy,
                        dict(
                            caution=normal_threshold(validation.score, 90),
                            halt=normal_threshold(validation.score, 95),
                            checkpoint_sha256=checkpoint,
                        ),
                    )
                halt = normal_threshold(validation.score, 95)
                seed_rows.append(
                    dict(
                        seed=seed,
                        training_images=count,
                        threshold=halt,
                        **binary_metrics(
                            test.label.ne(0).astype(int), test.score, halt
                        ),
                    )
                )
                for label in sorted(test.label.unique()):
                    if label == 0:
                        continue
                    part = test[(test.label == 0) | (test.label == label)]
                    class_rows.append(
                        dict(
                            seed=seed,
                            training_images=count,
                            label=int(label),
                            **binary_metrics(
                                part.label.ne(0).astype(int), part.score, halt
                            ),
                        )
                    )
        pd.testing.assert_frame_equal(
            frame("run/seeds/comparison.csv"),
            pd.DataFrame(seed_rows),
            check_dtype=False,
            atol=1e-9,
            rtol=1e-10,
        )
        pd.testing.assert_frame_equal(
            frame("run/seeds/per_class.csv"),
            pd.DataFrame(class_rows),
            check_dtype=False,
            atol=1e-9,
            rtol=1e-10,
        )
        equal(
            json.loads(z.read("run/seeds/summary.json")),
            json_safe(seed_summary(seed_rows)),
        )
        sequence = frame("inputs/v3_sequences.csv")
        validation_manifest = frame("inputs/v3_val.csv")
        check_splits(frame("inputs/v3_train.csv"), validation_manifest, sequence)
        check_splits(
            frame("inputs/v1_train.csv"), v1[v1.split == "val"], v1[v1.split == "test"]
        )
        robust = []
        for name in ("source600", "matched", "augmented"):
            checkpoint = (
                original["baseline.ckpt"]
                if name == "source600"
                else json.loads(z.read(f"run/{name}/fit.json"))["checkpoint_sha256"]
            )
            validation = scored(name, "validation", validation_manifest, checkpoint)
            clean = scored(name, "clean", sequence, checkpoint)
            policy = dict(
                caution=normal_threshold(validation.score, 90),
                halt=normal_threshold(validation.score, 95),
                checkpoint_sha256=checkpoint,
            )
            equal(json.loads(z.read(f"run/{name}/policy.json")), policy)
            temporal = evaluate(clean, policy["caution"], policy["halt"], 3)
            pd.testing.assert_frame_equal(
                frame(f"run/{name}/temporal.csv"),
                temporal,
                check_dtype=False,
                atol=1e-9,
                rtol=1e-10,
            )
            if name == "source600":
                continue
            equal(
                json.loads(z.read(f"run/{name}/temporal_summary.json")),
                json_safe(temporal_summary(temporal)),
            )
            windows = [w.sort_values("t") for _, w in clean.groupby("window")]
            equal(
                json.loads(z.read(f"run/{name}/fixed_fsm.json"))["metrics"],
                json_safe(
                    simulate(windows, policy["caution"], policy["halt"], 2, 3, 3)
                ),
            )
            robust.append(
                temporal.assign(model=name, condition="clean", schedule="clean")
            )
            for condition in CONDITIONS:
                cached = frame(f"run/{name}/{condition}.csv")
                metadata = cached.drop(columns="score")
                pd.testing.assert_frame_equal(
                    metadata.drop(columns=["path", "sha256"]),
                    sequence.drop(columns=["path", "sha256"]),
                    check_dtype=False,
                )
                degraded = (
                    scored(name, condition, metadata, checkpoint)
                    .set_index("frame_id")
                    .score.to_dict()
                )
                for schedule, mask in (
                    ("persistent", np.ones(len(clean), bool)),
                    ("burst", burst_mask(clean, 15, 3, 0)),
                ):
                    changed = replace_scores(clean, degraded, mask)
                    robust.append(
                        evaluate(changed, policy["caution"], policy["halt"], 3).assign(
                            model=name, condition=condition, schedule=schedule
                        )
                    )
        robust = pd.concat(robust, ignore_index=True)
        pd.testing.assert_frame_equal(
            frame("run/robustness/comparison.csv"),
            robust,
            check_dtype=False,
            atol=1e-9,
            rtol=1e-10,
        )
        equal(
            json.loads(z.read("run/robustness/summary.json")),
            json_safe(robustness_summary(robust)),
        )
        return json_safe(
            dict(
                status="verified",
                seed_comparison=seed_summary(seed_rows),
                robustness=robustness_summary(robust),
                temporal=json.loads(z.read("run/matched/temporal_summary.json")),
                seed_rows=seed_rows,
                per_class=class_rows,
                robustness_rows_recomputed=len(robust),
                returned_sha256=sha256(returned),
                bundle_sha256=sha256(bundle),
                deployment_approved=False,
            )
        )


def make_bundle(destination, downloads):
    if destination.exists():
        raise ValueError("Refuse to replace an issued bundle")
    checkpoint = ROOT / "results/_work/resolution_checkpoints/512/model.ckpt"
    temporary = destination.with_suffix(".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    members = {}
    with (
        zipfile.ZipFile(ROOT / "results/evidence.zip") as evidence,
        zipfile.ZipFile(downloads / "colab_training_growth_data.zip") as growth,
        zipfile.ZipFile(downloads / "colab_final_evaluation.zip") as final,
        zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as out,
    ):

        def add(raw, name, expected=None):
            digest = hashlib.sha256(raw).hexdigest()
            if expected is not None and digest != expected:
                raise ValueError(f"Changed bundled image: {name}")
            if name in members:
                raise ValueError("Duplicate bundle member")
            out.writestr(name, raw)
            members[name] = digest

        def table(frame, name):
            add(frame.to_csv(index=False).encode(), name)

        for folder in ("experiments", "app"):
            for path in sorted((ROOT / folder).glob("*.py")):
                add(path.read_bytes(), folder + "/" + path.name)
        fit = json.loads(evidence.read("resolution_comparison/512/fit.json"))
        add(checkpoint.read_bytes(), "baseline.ckpt", fit["checkpoint_sha256"])
        train = pd.read_csv(
            io.BytesIO(growth.read("project/training/training_expansion.csv"))
        )
        evaluation = pd.read_csv(io.BytesIO(growth.read("evaluation/manifest.csv")))
        original_protocol = json.loads(evidence.read("training_growth/protocol.json"))
        for frame, archive_name, hash_key in (
            (train, "project/training/training_expansion.csv", "training_sha256"),
            (evaluation, "evaluation/manifest.csv", "evaluation_sha256"),
        ):
            if (
                hashlib.sha256(growth.read(archive_name)).hexdigest()
                != original_protocol[hash_key]
            ):
                raise ValueError("Frozen v1 membership changed")
        for frame, source, prefix in (
            (train, "project/training/", "v1/train/"),
            (evaluation, "evaluation/", "v1/eval/"),
        ):
            paths = []
            for i, row in enumerate(frame.itertuples(), 1):
                name = prefix + row.path
                add(growth.read(source + row.path), name, row.sha256)
                paths.append(name)
                if i % 1000 == 0:
                    print(f"Bundled {prefix}: {i}/{len(frame)}", flush=True)
            frame["path"] = paths
        table(train, "v1_train.csv")
        table(evaluation, "v1_eval.csv")
        for count in BUDGETS:
            for name in ("validation.csv", "test.csv", "fit.json"):
                add(
                    evidence.read(f"training_growth/{count}/{name}"),
                    f"seed0/{count}/{name}",
                )
        add(evidence.read("training_growth/protocol.json"), "seed0/protocol.json")
        v3 = pd.read_csv(io.BytesIO(evidence.read("consistent_release/manifest.csv")))
        training = v3[v3.split == "train"].copy()
        for row in training.itertuples():
            name = f"v3/train/{row.source_frame_id:06d}.jpg"
            raw = (
                Path("C:/hazards_raw_subset/train") / f"{row.source_frame_id:06d}.jpg"
            ).read_bytes()
            add(raw, name, row.sha256)
        training["path"] = [f"v3/train/{i:06d}.jpg" for i in training.source_frame_id]
        table(training, "v3_train.csv")
        manifest = json.loads(final.read("bundle_manifest.json"))
        available = {
            v["sha256"]: k
            for k, v in manifest["files"].items()
            if k.startswith("data/val/")
        }
        validation = v3[v3.split == "val"].copy()
        paths = []
        for row in validation.itertuples():
            name = f"v3/val/{row.source_frame_id:06d}.jpg"
            add(final.read(available[row.sha256]), name, row.sha256)
            paths.append(name)
        validation["path"] = paths
        table(validation, "v3_val.csv")
        sequence = pd.read_csv(io.BytesIO(final.read("source/manifest.csv")))
        paths = []
        hashes = []
        for row in sequence.itertuples():
            source = "data/" + row.path
            name = "v3/" + row.path
            expected = manifest["files"][source]["sha256"]
            add(final.read(source), name, expected)
            paths.append(name)
            hashes.append(expected)
        sequence["path"] = paths
        sequence["sha256"] = hashes
        table(sequence, "v3_sequences.csv")
        validate_sequences(sequence, 3)
        check_splits(training, validation, sequence)
        check_splits(
            train,
            evaluation[evaluation.split == "val"],
            evaluation[evaluation.split == "test"],
        )
        meta = ROOT / "results/_work/consistent_release_bundle/metadata"
        metadata_hashes = json.loads(
            evidence.read("consistent_release/data_protocol.json")
        )["inputs"]
        for name in (
            "test_frames_labels.csv",
            "test_set_frames_envs.csv",
            "envs_mapping.txt",
        ):
            if sha256(meta / name) != metadata_hashes[name]:
                raise ValueError("Official metadata changed")
        labels = pd.read_csv(meta / "test_frames_labels.csv").set_index("frame_id")
        env = pd.read_csv(meta / "test_set_frames_envs.csv").set_index("frame_id")
        names = {
            v: k for k, v in json.loads((meta / "envs_mapping.txt").read_text()).items()
        }
        if (
            sequence.frame_id.map(labels.label).ne(sequence.label).any()
            or sequence.frame_id.map(env.env).map(names).ne(sequence.env).any()
        ):
            raise ValueError(
                "Sequence metadata differs from official labels/environments"
            )
        for name in (
            "test_frames_labels.csv",
            "test_set_frames_envs.csv",
            "envs_mapping.txt",
        ):
            add((meta / name).read_bytes(), "metadata/" + name)
        audit = dict(
            v1_training=len(train),
            v1_validation=int(evaluation.split.eq("val").sum()),
            v1_test=int(evaluation.split.eq("test").sum()),
            v3_training=len(training),
            v3_validation=len(validation),
            v3_sequence=len(sequence),
            exact_content_overlap=0,
            sequence_scope=protocol()["sequence_scope"],
            seed0_protocol_sha256=members["seed0/protocol.json"],
        )
        add(json.dumps(audit, indent=2).encode(), "input_audit.json")
        add(json.dumps(protocol(), indent=2).encode(), "planned_protocol.json")
        out.writestr("bundle_manifest.json", json.dumps(members, indent=2))
    temporary.replace(destination)
    receipt = dict(
        path=str(destination),
        bytes=destination.stat().st_size,
        sha256=sha256(destination),
        files=len(members),
        audit=audit,
    )
    write_json(ROOT / "results/_work/confirmation/bundle_receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--make-bundle", type=Path)
    p.add_argument("--review-export", type=Path)
    p.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    p.add_argument("--output", type=Path)
    p.add_argument("--work", type=Path, default=Path("/content/confirmation_work"))
    p.add_argument(
        "--stage",
        choices=["all", "seeds", "matched", "robustness", "export"],
        default="all",
    )
    a = p.parse_args()
    if a.make_bundle:
        make_bundle(a.make_bundle, a.downloads)
        return
    if a.bundle is None or a.output is None:
        p.error("--bundle and --output are required")
    if a.review_export:
        write_json(a.output / "review.json", review_export(a.review_export, a.bundle))
    elif a.stage == "export":
        export(a.output, a.bundle)
    else:
        run(a.bundle, a.output, a.work, a.stage)


if __name__ == "__main__":
    main()
