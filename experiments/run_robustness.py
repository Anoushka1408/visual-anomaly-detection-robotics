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
    cfg = json.loads(args.config.read_text())
    checkpoint = Path(cfg["ckpt"])
    source_run = json.loads((args.source / "run.json").read_text())
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != source_run["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the clean experiment")
    manifest = pd.read_csv(args.source / "manifest.csv")
    if sha256(args.source / "manifest.csv") != source_run["manifest_sha256"]:
        raise ValueError("Clean manifest has changed")
    step = source_run["step"]
    validate_sequences(manifest, step)
    # Separate smoke output cannot overwrite complete experimental results.
    output = args.output / "smoke" if args.smoke else args.output
    if args.smoke:
        manifest = manifest.iloc[:: max(1, len(manifest) // 12)].head(12).copy()
    output.mkdir(parents=True, exist_ok=True)
    model_version = version("anomalib")
    predictor = None

    def factory():
        nonlocal predictor
        if predictor is None:
            predictor = PatchcorePredictor(
                checkpoint, output / "_work/model", args.batch, 0
            )
        return predictor

    start = time.perf_counter()
    # Validate the full content-addressed clean cache before reusing any baseline scores.
    clean_cache = (
        output / "clean_cache.json"
        if args.smoke
        else args.source / "sequence_cache.json"
    )
    clean_scores = score_cached(
        manifest,
        args.dest,
        checkpoint,
        clean_cache,
        factory,
        model_version,
        args.chunk_size,
    )
    clean = manifest.copy()
    clean["score"] = clean.frame_id.map(clean_scores)
    source_hashes = {
        str(r.frame_id): sha256(args.dest / r.path) for r in manifest.itertuples()
    }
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
    }
    provenance_path = output / "identity.json"
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != identity:
        raise ValueError(
            "Robustness inputs/settings changed; choose a new output directory"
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
    tables = []
    if not args.smoke:
        baseline = evaluate(clean, cfg["caution"], cfg["halt"], step)
        tables.append(
            baseline.assign(condition="clean", schedule="clean", corrupted_frames=0)
        )
    for condition in args.conditions:
        print(f"Preparing {condition}: {len(manifest)} frames", flush=True)
        altered = manifest.copy()
        paths = []
        for row in manifest.itertuples():
            path = output / "_work/images" / condition / f"{row.frame_id:06d}.png"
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
        generated_root = (output / "_work/images").resolve()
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
            table = evaluate(scored, cfg["caution"], cfg["halt"], step)
            tables.append(
                table.assign(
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
                "scope": "Exploratory paired corruption study; test-informed fixed thresholds; no policy selection.",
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
