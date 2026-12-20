"""Paired raw/temporal robustness on complete saved sequences, with resumable scoring."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.runtime import sha256, write_csv, write_json
from experiments.runtime import PatchcorePredictor
from experiments.robustness import (
    CONDITIONS,
    burst_mask,
    corrupt,
    replace_scores,
    window_seed,
)
from experiments.runtime import score_cached
from experiments.sequences import validate_sequences
from experiments.temporal import evaluate

ROOT = Path(__file__).resolve().parents[1]


def validate_calibration_manifest(manifest, excluded_hashes):
    if manifest.empty or not {"frame_id", "label", "sha256"}.issubset(manifest):
        raise ValueError("Need a declared normal-validation manifest")
    if (
        manifest.frame_id.duplicated().any()
        or manifest.sha256.duplicated().any()
        or not manifest.label.eq(0).all()
    ):
        raise ValueError("Calibration requires distinct normal frames only")
    if set(manifest.sha256) & set(excluded_hashes):
        raise ValueError("Calibration overlaps training or evaluation content")


def normal_validation_profile(manifest, scores, excluded_hashes):
    validate_calibration_manifest(manifest, excluded_hashes)
    if set(scores) != set(manifest.frame_id):
        raise ValueError("Calibration scores do not match declared frames")
    values = np.asarray([scores[int(i)] for i in manifest.frame_id], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite calibration scores")
    caution, halt = np.percentile(values, [90, 95])
    if halt <= caution:
        raise ValueError("Calibration scores do not support distinct thresholds")
    return dict(
        caution=float(caution),
        halt=float(halt),
        frames=len(values),
        policy="v3_normal_validation",
        objective="Fixed normal-validation p90/p95; no anomaly-label tuning",
        deployment_ready=False,
        scope="Target-release calibration study; not untouched-recording validation",
    )


def compare_device_scores(
    frame_ids, labels, expected, actual, thresholds, allow_reviewed_drift=False
):
    from sklearn.metrics import average_precision_score, roc_auc_score

    ids, labels = np.asarray(frame_ids), np.asarray(labels)
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if (
        ids.ndim != 1
        or not len(ids)
        or any(v.shape != ids.shape for v in (labels, expected, actual))
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Invalid parity population")
    if (
        not np.isfinite(expected).all()
        or not np.isfinite(actual).all()
        or not np.isfinite(list(thresholds.values())).all()
    ):
        raise ValueError("Nonfinite parity scores or thresholds")
    difference = np.abs(actual - expected)
    relative = difference / np.maximum(np.abs(expected), 1.0)
    changed = {
        name: int(((expected >= threshold) != (actual >= threshold)).sum())
        for name, threshold in thresholds.items()
    }
    ranking = {}
    y = labels != 0
    if len(np.unique(y)) == 2:
        for name, function in [
            ("auroc", roc_auc_score),
            ("average_precision", average_precision_score),
        ]:
            before, after = float(function(y, expected)), float(function(y, actual))
            ranking[name] = dict(
                reference=before, current=after, difference=after - before
            )
    strict = bool(difference.max() <= 0.001)
    limits = dict(
        absolute=0.1,
        relative=0.002,
        fraction_above_strict=0.001,
        ranking_difference=0.0001,
    )
    compatible = bool(
        len(ids) >= 1000
        and difference.max() <= limits["absolute"]
        and relative.max() <= limits["relative"]
        and np.mean(difference > 0.001) <= limits["fraction_above_strict"]
        and len(ranking) == 2
        and all(
            abs(v["difference"]) <= limits["ranking_difference"]
            for v in ranking.values()
        )
        and not any(changed.values())
    )
    passed = bool(
        not any(changed.values()) and (strict or (allow_reviewed_drift and compatible))
    )
    outliers = [
        dict(
            frame_id=int(ids[i]),
            reference=float(expected[i]),
            current=float(actual[i]),
            absolute_difference=float(difference[i]),
        )
        for i in np.flatnonzero(difference > 0.001)
    ]
    return dict(
        passed=passed,
        strict_passed=strict,
        tolerance=0.001,
        max_abs_difference=float(difference.max()),
        mean_abs_difference=float(difference.mean()),
        max_relative_difference=float(relative.max()),
        decision_changes=changed,
        ranking=ranking,
        outliers=outliers,
        reviewed_compatibility=compatible,
        reviewed_drift_enabled=allow_reviewed_drift,
        limits=limits,
        review_note="Compatibility limits introduced after diagnosing one CPU/GPU outlier. Strict failure remains recorded. Scores are retained without replacement; this is numerical compatibility, not identical predictions or independent scientific validation.",
    )


def accept_runner_update(path, identity, allowed, bundle_manifest):
    if not path.exists():
        return
    previous = json.loads(path.read_text())
    if previous == identity:
        return
    unchanged = {k: v for k, v in previous.items() if k != "runner_sha256"} == {
        k: v for k, v in identity.items() if k != "runner_sha256"
    }
    original_hash = (
        json.loads(bundle_manifest.read_text())["files"][
            "experiments/run_robustness.py"
        ]["sha256"]
        if allowed and bundle_manifest.exists()
        else None
    )
    if not allowed or not unchanged or previous.get("runner_sha256") != original_hash:
        raise ValueError(
            "Robustness inputs/settings changed; choose a new output directory"
        )
    original = path.with_name("initial_identity.json")
    if original.exists() and json.loads(original.read_text()) != previous:
        raise ValueError("Earlier runner update differs")
    write_json(original, previous)
    write_json(
        path.with_name("compatibility_update.json"),
        dict(
            previous_runner_sha256=previous["runner_sha256"],
            current_runner_sha256=identity["runner_sha256"],
            reason="Reviewed CPU/GPU numerical compatibility gate; model, images, cached scores and calibration policy unchanged",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "results/_work/temporal")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/_work/temporal_robustness"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "app/config.json")
    parser.add_argument(
        "--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS)
    )
    parser.add_argument(
        "--allow-reviewed-device-drift",
        action="store_true",
        help="Opt in to the documented post-diagnostic CPU/GPU compatibility limits; preserve the strict parity result",
    )
    parser.add_argument("--calibration-manifest", type=Path)
    parser.add_argument("--training-manifest", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--period", type=int, default=15)
    parser.add_argument("--burst-length", type=int, default=3)
    parser.add_argument(
        "--smoke", action="store_true", help="12 images only; no scientific metrics"
    )
    args = parser.parse_args()
    if args.batch < 1 or args.chunk_size < 1 or not 0 < args.burst_length < args.period:
        parser.error("Invalid batch/chunk size or burst schedule")
    if args.threads < 1 or (args.calibration_manifest and not args.training_manifest):
        parser.error(
            "Calibration requires training membership; threads must be positive"
        )
    cfg = json.loads(args.config.read_text())
    image_size = cfg.get("image_size", 256)
    if image_size not in (256, 512):
        parser.error("Unsupported model resolution")
    checkpoint = Path(cfg["ckpt"])
    source_run = json.loads((args.source / "run.json").read_text())
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != source_run["checkpoint_sha256"] or checkpoint_hash != cfg.get(
        "checkpoint_sha256", checkpoint_hash
    ):
        raise ValueError("Checkpoint differs from the clean experiment")
    if any(cfg[key] != source_run[key] for key in ("caution", "halt")):
        raise ValueError("Source thresholds differ from the frozen clean experiment")
    manifest = pd.read_csv(args.source / "manifest.csv")
    if sha256(args.source / "manifest.csv") != source_run["manifest_sha256"]:
        raise ValueError("Clean manifest has changed")
    if image_size != source_run.get("image_size", 256):
        raise ValueError("Resolution differs from the clean experiment")
    step = source_run["step"]
    validate_sequences(manifest, step)
    # Separate smoke output cannot overwrite complete experimental results.
    output = args.output / "smoke" if args.smoke else args.output
    if args.smoke:
        manifest = manifest.iloc[:: max(1, len(manifest) // 12)].head(12).copy()
    output.mkdir(parents=True, exist_ok=True)
    work = args.work_dir or output / "_work"
    model_version = json.dumps(
        dict(
            image_size=image_size,
            versions={n: version(n) for n in ("anomalib", "torch", "torchvision")},
        ),
        sort_keys=True,
    )
    import torch

    torch.set_num_threads(args.threads)
    predictor = None

    def factory():
        nonlocal predictor
        if predictor is None:
            predictor = PatchcorePredictor(
                checkpoint,
                work / "model",
                args.batch,
                0,
                accelerator=args.device,
                pre_trained=False,
                image_size=image_size,
            )
        return predictor

    start = time.perf_counter()
    source_hashes = {
        str(r.frame_id): sha256(args.dest / r.path) for r in manifest.itertuples()
    }
    calibration = (
        pd.read_csv(args.calibration_manifest) if args.calibration_manifest else None
    )
    if calibration is not None:
        for row in calibration.itertuples():
            if sha256(args.dest / row.path) != row.sha256:
                raise ValueError("Calibration image differs from frozen manifest")
        excluded = set(source_hashes.values()) | set(
            pd.read_csv(args.training_manifest).sha256
        )
        validate_calibration_manifest(calibration, excluded)
    identity = {
        "checkpoint_sha256": checkpoint_hash,
        "model_version": model_version,
        "source_images": source_hashes,
        "manifest_sha256": sha256(args.source / "manifest.csv"),
        "config_sha256": sha256(args.config),
        "seed": args.seed,
        "implementation_sha256": sha256(Path(__file__).with_name("robustness.py")),
        "runner_sha256": sha256(Path(__file__)),
        "period": args.period,
        "burst_length": args.burst_length,
        "smoke": args.smoke,
        "image_size": image_size,
        "conditions": args.conditions,
        "calibration_manifest_sha256": sha256(args.calibration_manifest)
        if args.calibration_manifest
        else None,
        "training_manifest_sha256": sha256(args.training_manifest)
        if args.training_manifest
        else None,
    }
    provenance_path = output / "identity.json"
    accept_runner_update(
        provenance_path,
        identity,
        args.allow_reviewed_device_drift,
        ROOT / "bundle_manifest.json",
    )
    write_json(provenance_path, identity)
    write_json(
        output / "run.json",
        {
            "status": "running",
            "conditions": args.conditions,
            "smoke": args.smoke,
            "identity_sha256": sha256(provenance_path),
        },
    )
    policies = {"source_v1": cfg}
    if calibration is not None:
        print(f"Scoring {len(calibration)} frozen normal validation images", flush=True)
        calibration_scores = score_cached(
            calibration,
            args.dest,
            checkpoint,
            output / "calibration_cache.json",
            factory,
            model_version,
            args.chunk_size,
        )
        profile = normal_validation_profile(calibration, calibration_scores, excluded)
        profile.update(checkpoint_sha256=checkpoint_hash, image_size=image_size)
        write_json(output / "adapted_profile.json", profile)
        write_csv(
            output / "calibration_scores.csv",
            calibration.assign(score=calibration.frame_id.map(calibration_scores)),
        )
        policies["v3_normal_validation"] = profile
    clean_scores = score_cached(
        manifest,
        args.dest,
        checkpoint,
        output / "clean_cache.json",
        factory,
        model_version,
        args.chunk_size,
    )
    clean = manifest.copy()
    clean["score"] = clean.frame_id.map(clean_scores)
    reference = pd.read_csv(args.source / "scores.csv").set_index("frame_id")
    expected = clean.frame_id.map(reference.score).to_numpy()
    if not np.isfinite(expected).all():
        raise ValueError("Missing clean reference scores")
    parity = compare_device_scores(
        clean.frame_id,
        clean.label,
        expected,
        clean.score,
        {k: cfg[k] for k in ("caution", "halt")},
        args.allow_reviewed_device_drift,
    )
    parity_path = output / "parity.json"
    original_parity = output / "initial_parity.json"
    if parity_path.exists() and not original_parity.exists():
        write_json(original_parity, json.loads(parity_path.read_text()))
    write_json(parity_path, parity)
    print(
        f"Clean parity: max difference {parity['max_abs_difference']:.6f}; changed decisions {parity['decision_changes']}; strict pass {parity['strict_passed']}; accepted {parity['passed']}",
        flush=True,
    )
    if not parity["passed"]:
        raise ValueError(
            "Clean-score consistency check failed. Inspect parity.json; scores and caches are retained."
        )
    write_csv(output / "clean_scores.csv", clean)
    tables = []
    if not args.smoke:
        for policy, profile in policies.items():
            tables.append(
                evaluate(clean, profile["caution"], profile["halt"], step).assign(
                    policy=policy,
                    condition="clean",
                    schedule="clean",
                    corrupted_frames=0,
                )
            )
        write_csv(output / "comparison.csv", pd.concat(tables, ignore_index=True))
    for condition in args.conditions:
        print(f"Preparing {condition}: {len(manifest)} frames", flush=True)
        altered = manifest.copy()
        paths = []
        for row in manifest.itertuples():
            path = work / "images" / condition / f"{row.frame_id:06d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image = cv2.imread(str(args.dest / row.path))
            degraded = corrupt(image, condition, window_seed(row.window, args.seed))
            # Lossless encoding avoids introducing JPEG as a second corruption.
            if not cv2.imwrite(str(path), degraded):
                raise OSError(f"Cannot write {path}")
            paths.append(str(path.resolve()))
        altered["path"] = paths
        scores = score_cached(
            altered,
            args.dest,
            checkpoint,
            output / f"{condition}_cache.json",
            factory,
            model_version,
            args.chunk_size,
        )
        # Only delete the exact generated paths inside this experiment workspace.
        generated_root = (work / "images").resolve()
        for generated in paths:
            target = Path(generated).resolve()
            if not target.is_relative_to(generated_root):
                raise ValueError("Generated path escaped experiment workspace")
            target.unlink()
        if args.smoke:
            print(f"Smoke {condition}: {len(scores)} finite model scores", flush=True)
            continue
        masks = {
            "persistent": np.ones(len(clean), dtype=bool),
            "burst": burst_mask(clean, args.period, args.burst_length, args.seed),
        }
        for schedule, mask in masks.items():
            scored = replace_scores(clean, scores, mask)
            scored["corrupted"] = mask
            validate_sequences(scored, step, require_scores=True)
            write_csv(output / f"{condition}_{schedule}_scores.csv", scored)
            for policy, profile in policies.items():
                table = evaluate(scored, profile["caution"], profile["halt"], step)
                tables.append(
                    table.assign(
                        policy=policy,
                        condition=condition,
                        schedule=schedule,
                        corrupted_frames=int(mask.sum()),
                    )
                )
        write_csv(output / "comparison.csv", pd.concat(tables, ignore_index=True))
        print(f"Completed {condition}", flush=True)
    if not args.smoke:
        write_json(
            output / "run.json",
            {
                "status": "complete",
                "identity_sha256": sha256(provenance_path),
                "conditions": args.conditions,
                "frames_per_condition": len(clean),
                "windows": int(clean.window.nunique()),
                "step": step,
                "elapsed_seconds_this_invocation": time.perf_counter() - start,
                "scope": "Paired corruption study of a frozen model. Source and target-normal-validation policies are reported separately; no test-label threshold tuning.",
                "image_size": image_size,
                "policies": list(policies),
                "occlusion": "Fixed location within each window; burst toggles visibility.",
                "timing": "Sampled frames, not seconds. Model runtime is not a latency benchmark.",
                "camera_health_guard": "Excluded: detector-score and per-frame-threshold decisions only.",
                "aggregation": "Raw plus all nine predefined causal mean/median/EMA variants; reset at window boundaries.",
            },
        )
    else:
        write_json(
            output / "run.json",
            {
                "status": "smoke_complete",
                "conditions": args.conditions,
                "frames": len(manifest),
                "identity_sha256": sha256(provenance_path),
            },
        )
    print(f"Finished; results at {output}", flush=True)


if __name__ == "__main__":
    main()
