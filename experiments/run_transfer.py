"""Corridors-only PatchCore memory evaluated on original-release target scenarios."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from experiments.runtime import sha256, write_csv, write_json
from experiments.runtime import PatchcorePredictor, make_loader
from experiments.runtime import score_cached
from experiments.transfer import transfer_metrics, validate_transfer_manifest


def full_corridors(args):
    import zipfile
    import numpy as np
    from experiments.transfer import load_full_autoencoder, compare_full_corridors

    ae, ae_protocol = load_full_autoencoder(args.ae_results)
    with zipfile.ZipFile(args.reference) as archive:
        previous = json.loads(archive.read("scenario_transfer/run.json"))
        previous_identity = json.loads(archive.read("scenario_transfer/identity.json"))
    if sha256(args.checkpoint) != previous["checkpoint_sha256"]:
        raise ValueError("Use the verified original Corridors PatchCore checkpoint")
    if version("anomalib") != previous_identity["anomalib"]:
        raise ValueError("Use the checkpoint's original anomalib version")
    manifest = pd.read_csv(args.dest / "manifest.csv")
    # Compare identities before any costly inference; resolution/hash differences are intentional.
    compare_full_corridors(manifest.assign(score=np.zeros(len(manifest))), ae)
    if manifest.frame_id.duplicated().any():
        raise ValueError("Duplicate cache frame IDs")
    for row in manifest.itertuples():
        image = (args.dest / row.path).resolve()
        if (
            not image.is_relative_to(args.dest.resolve())
            or not image.is_file()
            or sha256(image) != row.sha256
        ):
            raise ValueError(f"Unverified evaluation image: {row.path}")
        import cv2

        pixels = cv2.imread(str(image))
        if pixels is None or pixels.shape != (512, 512, 3):
            raise ValueError(f"Expected original 512px image: {row.path}")
    identity = dict(
        manifest_sha256=sha256(args.dest / "manifest.csv"),
        checkpoint_sha256=sha256(args.checkpoint),
        ae_results_sha256=sha256(args.ae_results),
        reference_sha256=sha256(args.reference),
        anomalib=version("anomalib"),
        torch=version("torch"),
        accelerator=args.accelerator,
        batch=args.batch,
        code={
            name: sha256(Path(__file__).with_name(name))
            for name in ["run_transfer.py", "transfer.py", "runtime.py", "runtime.py"]
        },
    )
    identity_path = args.output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError(
            "Full evaluation inputs changed; choose a new output directory"
        )
    write_json(identity_path, identity)
    write_json(
        args.output / "protocol.json",
        dict(
            scope="Same full Corridors validation/test frame identities; different training conditions",
            patchcore_training_frames=600,
            autoencoder_training_frames=ae_protocol["training_frames"],
            patchcore="Existing pretrained wide_resnet50_2 PatchCore memory, coreset ratio 0.01; no refitting",
            resolution="PatchCore original S1 512px through checkpoint preprocessing; autoencoder original S8 64px",
            threshold="Separate 95th-percentile normal-validation thresholds, using all 2040 validation frames; no test tuning",
            limitations=[
                "Training membership and pretraining differ",
                "AE historical augmentation/normalization unresolved",
                "Recording independence unverified; single run, no significance claim",
            ],
        ),
    )
    write_json(args.output / "run.json", dict(status="running"))
    values = score_cached(
        manifest,
        args.dest,
        args.checkpoint,
        args.output / "scores_cache.json",
        lambda: PatchcorePredictor(
            args.checkpoint,
            args.output / "_work",
            args.batch,
            0,
            accelerator=args.accelerator,
            pre_trained=False,
        ),
        version("anomalib"),
        128,
    )
    scored = manifest.assign(score=manifest.frame_id.map(values))
    metrics, per_class = compare_full_corridors(scored, ae)
    write_csv(args.output / "scores.csv", scored)
    write_csv(args.output / "comparison.csv", metrics)
    write_csv(args.output / "per_class.csv", per_class)
    write_json(
        args.output / "run.json",
        dict(
            status="full_corridors_complete",
            identity_sha256=sha256(identity_path),
            scores_sha256=sha256(args.output / "scores.csv"),
            checkpoint_sha256=sha256(args.checkpoint),
            test_frames=17971,
            warning="Full-test system comparison, not an isolated architecture or matched-training experiment",
        ),
    )
    print(metrics.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/robot/original_512"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/_work/scenario_transfer")
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--coreset", type=float, default=0.01)
    parser.add_argument("--full-corridors", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ae-results", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results/evidence.zip"))
    parser.add_argument("--accelerator", choices=["auto", "cpu", "gpu"], default="auto")
    args = parser.parse_args()
    if args.batch < 1 or not 0 < args.coreset <= 1:
        parser.error("Invalid batch or coreset ratio")
    if args.full_corridors:
        if args.checkpoint is None or args.ae_results is None:
            parser.error("Full comparison requires --checkpoint and --ae-results")
        full_corridors(args)
        return
    manifest = pd.read_csv(args.dest / "manifest.csv")
    validate_transfer_manifest(manifest, args.dest)
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {
        "manifest_sha256": sha256(args.dest / "manifest.csv"),
        "seed": 0,
        "coreset": args.coreset,
        "anomalib": version("anomalib"),
        "torch": version("torch"),
        "implementation_sha256": sha256(Path(__file__)),
        "transfer_logic_sha256": sha256(Path(__file__).with_name("transfer.py")),
    }
    identity_path = args.output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError(
            "Transfer experiment inputs changed; choose a new output directory"
        )
    write_json(identity_path, identity)
    write_json(
        args.output / "run.json", {"status": "running", "method": "patchcore_wrn50"}
    )
    checkpoint = args.output / "_work/model.ckpt"
    if not checkpoint.exists():
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
        from lightning.pytorch import seed_everything

        seed_everything(0, workers=True)
        model = Patchcore(
            coreset_sampling_ratio=args.coreset,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )
        engine = Engine(
            default_root_dir=str(args.output / "_work"),
            logger=False,
            enable_progress_bar=False,
        )
        files = [args.dest / p for p in manifest[manifest.split == "train"].path]
        engine.fit(model=model, train_dataloaders=make_loader(files, args.batch, 0))
        engine.trainer.save_checkpoint(str(checkpoint))
        del engine, model
    selected = manifest[manifest.split != "train"].copy()
    scores = score_cached(
        selected,
        args.dest,
        checkpoint,
        args.output / "scores_cache.json",
        lambda: PatchcorePredictor(
            checkpoint, args.output / "_work/inference", args.batch, 0
        ),
        version("anomalib"),
        128,
    )
    selected["score"] = selected.frame_id.map(scores)
    write_csv(args.output / "scores.csv", selected)
    result = transfer_metrics(selected)
    write_csv(args.output / "comparison.csv", result)
    write_json(
        args.output / "run.json",
        {
            "status": "complete",
            "method": "patchcore_wrn50",
            "checkpoint_sha256": sha256(checkpoint),
            "identity_sha256": sha256(identity_path),
            "scope": "Original-release sampled cross-scenario transfer; not a full published-baseline reproduction.",
            "threshold": "95th percentile of normal Corridors validation scores; unchanged in target scenarios.",
            "independence": "Recording identity not verified. Target labels are used for reporting, not tuning.",
        },
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
