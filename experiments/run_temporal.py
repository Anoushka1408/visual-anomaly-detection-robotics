"""Prepare, score and evaluate PatchCore sequences with resumable artifacts."""

import argparse
import json
import math
import shutil
import time
from importlib.metadata import version
from pathlib import Path

from experiments.runtime import sha256, write_csv, write_json
from experiments.downloads import TEST_URL, fetch_from_zip
from experiments.runtime import PatchcorePredictor
from experiments.sequences import plan_sequences
from experiments.runtime import score_cached
from experiments.sequences import validate_sequences
from experiments.temporal import evaluate
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument(
        "--meta-dir",
        type=Path,
        default=ROOT / "data/robot/corridors_v3/metadata/metadata",
    )
    ap.add_argument("--output", type=Path, default=ROOT / "results/_work/temporal")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument(
        "--manifest", type=Path, help="Use an existing frozen sequence selection"
    )
    ap.add_argument("--training-manifest", type=Path)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--config", type=Path, default=ROOT / "app/config.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument(
        "--fps",
        type=float,
        help="Verified original recording FPS; default reports frames only",
    )
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.batch < 1 or a.workers < 0 or a.chunk_size < 1:
        ap.error("batch/chunk-size must be positive; workers must be nonnegative")
    if a.fps is not None and (not math.isfinite(a.fps) or a.fps <= 0):
        ap.error("fps must be finite and positive")
    cfg = json.loads(a.config.read_text())
    ckpt = a.ckpt or Path(cfg["ckpt"])
    image_size = cfg.get("image_size", 256)
    if image_size not in (256, 512) or a.threads < 1:
        ap.error("Unsupported model resolution or invalid thread count")
    man = (
        pd.read_csv(a.manifest)
        if a.manifest
        else plan_sequences(a.meta_dir, step=a.step, seed=a.seed)
    )
    validate_sequences(man, a.step)
    if a.smoke:
        man = man.iloc[:: max(1, len(man) // 12)].head(12)
    available, missing = {}, []
    for row in man.itertuples():
        candidates = [a.dest / row.path, a.dest / "test" / f"{row.frame_id:06d}.jpg"]
        found = next((p for p in candidates if p.is_file() and p.stat().st_size), None)
        if found:
            available[row.frame_id] = found
        else:
            missing.append(row.frame_id)
    print(
        f"Plan: {man.window.nunique()} non-overlapping windows, {len(man)} frames; "
        f"{len(available)} available, {len(missing)} missing",
        flush=True,
    )
    if a.plan_only:
        return
    if a.local_only and missing:
        raise SystemExit(
            f"Need {len(missing)} images. Run without --local-only to download them."
        )
    a.output.mkdir(parents=True, exist_ok=True)
    (a.dest / "seq").mkdir(parents=True, exist_ok=True)
    for fid, source in available.items():
        target = a.dest / "seq" / f"{fid:06d}.jpg"
        if source != target:
            shutil.copyfile(source, target)
    if missing:
        downloaded = fetch_from_zip(TEST_URL, missing, a.dest / "seq", "sequence")
        if len(downloaded) != len(missing):
            raise SystemExit(
                "Download incomplete. Rerun to resume; no manifest was replaced."
            )
    write_csv(a.output / ("smoke_manifest.csv" if a.smoke else "manifest.csv"), man)
    if a.prepare_only:
        return
    if not ckpt.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt}")
    if cfg.get("checkpoint_sha256") and sha256(ckpt) != cfg["checkpoint_sha256"]:
        ap.error("Checkpoint does not match the calibrated profile")
    if a.training_manifest:
        training = pd.read_csv(a.training_manifest)
        content_hashes = {sha256(a.dest / path) for path in man.path}
        if content_hashes & set(training.sha256):
            raise ValueError("Sequence images overlap training content")
    protocol = dict(
        checkpoint_sha256=sha256(ckpt),
        config_sha256=sha256(a.config),
        image_size=image_size,
        manifest_sha256=sha256(
            a.output / ("smoke_manifest.csv" if a.smoke else "manifest.csv")
        ),
        source_dataset="Hazards&Robots Corridors v3.1 sequence windows",
        scope="Retrospective fixed-policy stress test; v1-trained profiles are evaluated across releases, not as same-release validation",
        training_manifest_sha256=sha256(a.training_manifest)
        if a.training_manifest
        else None,
        thresholds_changed_for_this_evaluation=False,
        scoring_versions={
            name: version(name) for name in ("anomalib", "torch", "torchvision")
        },
        camera_quality_guard=False,
    )
    protocol_path = a.output / ("smoke_protocol.json" if a.smoke else "protocol.json")
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Evaluation protocol changed; use a fresh output directory")
    write_json(protocol_path, protocol)
    import torch

    torch.set_num_threads(a.threads)
    selected = man
    tag = "smoke" if a.smoke else "sequence"
    cache_path = a.output / f"{tag}_cache.json"
    cached_before = (
        len(json.loads(cache_path.read_text())["scores"]) if cache_path.exists() else 0
    )
    start = time.perf_counter()
    scores = score_cached(
        selected,
        a.dest,
        ckpt,
        cache_path,
        lambda: PatchcorePredictor(
            ckpt,
            a.output / "_work",
            a.batch,
            a.workers,
            pre_trained=False,
            image_size=image_size,
        ),
        model_version=sha256(protocol_path),
        chunk_size=a.chunk_size,
    )
    if a.smoke:
        print(
            f"Smoke passed: {len(scores)} real model scores in {time.perf_counter() - start:.1f}s"
        )
        return
    man["score"] = man.frame_id.map(scores)
    validate_sequences(man, a.step, require_scores=True)
    result = evaluate(man, cfg["caution"], cfg["halt"], a.step, a.fps)
    write_csv(a.output / "scores.csv", man)
    write_csv(a.output / "comparison.csv", result)
    write_json(
        a.output / "run.json",
        {
            "checkpoint_sha256": sha256(ckpt),
            "config_sha256": sha256(a.config),
            "manifest_sha256": sha256(a.output / "manifest.csv"),
            "seed": a.seed,
            "step": a.step,
            "source_fps": a.fps,
            "windows": man.window.nunique(),
            "frames": len(man),
            "caution": cfg["caution"],
            "halt": cfg["halt"],
            "elapsed_seconds_this_invocation": time.perf_counter() - start,
            "cached_frames_reused": cached_before,
            "frames_scored_this_invocation": len(scores) - cached_before,
            "versions": {
                name: version(name)
                for name in ("anomalib", "torch", "torchvision", "numpy", "pandas")
            },
            "scope": protocol["scope"],
            "image_size": image_size,
            "protocol_sha256": sha256(protocol_path),
            "threshold_source": cfg.get(
                "note", "Supplied profile; inspect its calibration provenance"
            ),
            "delay_unit": "sampled frames",
            "missed_events": "excluded from median delay; included in detection rate",
        },
    )
    print(result.round(4).to_string(index=False))
    print(f"Saved comparison and provenance to {a.output}")


if __name__ == "__main__":
    main()
