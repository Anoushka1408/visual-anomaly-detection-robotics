"""Run the pinned author S8 autoencoder on a matched subset or full Corridors budget."""

import argparse
import ast
import hashlib
import json
import time
import zipfile
import io
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pandas as pd

from experiments.runtime import sha256, write_csv, write_json
from experiments.transfer import validate_transfer_manifest

REVISION = "0c4814f86d155c75d1699d4f903ec3951dc1f6db"
MODEL_SHA256 = "01c7076abb99d232b8f9fc6d05c8262de90e63cf3fe529af867fa5de065ff0d8"
MODEL_URL = (
    f"https://raw.githubusercontent.com/idsia-robotics/hazard-detection/{REVISION}/"
    "code/OLD_CODE/model/autoencoder.py"
)


def verified_source(path, offline=False):
    """Fetch once, then reject any source that differs from the reviewed revision."""
    path = Path(path)
    if path.exists():
        data = path.read_bytes()
    else:
        if offline:
            raise ValueError("Author model is not cached; run once without --offline")
        with urlopen(MODEL_URL, timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Author model checksum mismatch; refusing execution")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data.decode("utf-8")


def load_model(source):
    # Only remove the unused torchinfo import and executable demonstration block.
    # Every architecture definition remains the exact reviewed author code.
    tree = ast.parse(source)
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == "torchinfo")
        and not isinstance(node, ast.If)
    ]
    namespace = {"__name__": "published_autoencoder"}
    exec(compile(tree, MODEL_URL, "exec"), namespace)
    return namespace["AE"](
        [3, 128, 256, 512, 1024], image_shape=(64, 64), bottleneck_size=16
    )


def smoke_manifest(manifest, count=8):
    """Fixed source-only smoke membership; test labels never select training data."""
    if count < 2:
        raise ValueError("Need at least two examples per smoke group")
    source = manifest[manifest.scenario == "Corridors"]
    groups = [source[source.split == "train"], source[source.split == "val"]]
    test = source[source.split == "test"]
    groups += [test[test.label == 0], test[test.label != 0]]
    if any(len(group) < count for group in groups):
        raise ValueError(
            "Insufficient Corridors train/val/normal-test/hazard-test images"
        )
    if any((group.label != 0).any() for group in groups[:2]):
        raise ValueError("Only normal source images may train/calibrate")
    return pd.concat(
        [group.sort_values("frame_id").head(count) for group in groups]
    ).copy()


def image_tensor(path):
    import torch

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    # Subset uses area reduction; archived S8 inputs already have the target size.
    image = cv2.resize(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32),
        (64, 64),
        interpolation=cv2.INTER_AREA,
    )
    tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).float()
    # Available author's Latest helper: per-image, per-channel sample std (ddof=1).
    flat = tensor.reshape(3, -1)
    return (tensor - flat.mean(1)[:, None, None]) / (flat.std(1)[:, None, None] + 1e-7)


def matched_reference(manifest, archive):
    """Require the published project reference to use exactly the same input manifest."""
    with zipfile.ZipFile(archive) as z:
        identity = json.loads(z.read("scenario_transfer/identity.json"))
        expected = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
        if identity["manifest_sha256"] != expected:
            raise ValueError("PatchCore reference uses a different manifest")
        reference = pd.read_csv(io.BytesIO(z.read("scenario_transfer/scores.csv")))
    return reference[reference.scenario == "Corridors"].copy()


def compare_scores(scored, reference):
    from experiments.transfer import transfer_metrics

    keys = [
        "frame_id",
        "scenario",
        "split",
        "source_frame_id",
        "label",
        "path",
        "sha256",
    ]
    left = scored.sort_values("frame_id").reset_index(drop=True)
    right = reference.sort_values("frame_id").reset_index(drop=True)
    if left.frame_id.duplicated().any() or right.frame_id.duplicated().any():
        raise ValueError("Duplicate comparison frame")
    if not left[keys].equals(right[keys]):
        raise ValueError("Comparison frame identities, splits, labels or hashes differ")
    return pd.concat(
        [
            transfer_metrics(left).assign(method="author_AE_S8_adapted_subset"),
            transfer_metrics(right).assign(method="patchcore_wrn50_subset"),
        ],
        ignore_index=True,
    )


def epoch_presentations(total, frames):
    if total < 1 or frames < 1:
        raise ValueError("Training budget and frame count must be positive")
    return [min(frames, total - start) for start in range(0, total, frames)]


def validate_s8(manifest, dest):
    from experiments.scenario_data import S8_COUNTS

    required = {
        "frame_id",
        "scenario",
        "split",
        "source_frame_id",
        "label",
        "path",
        "sha256",
    }
    if not required.issubset(manifest) or manifest[list(required)].isna().any().any():
        raise ValueError("Missing S8 manifest fields")
    if manifest.groupby("split").size().to_dict() != S8_COUNTS or set(
        manifest.scenario
    ) != {"Corridors"}:
        raise ValueError("Full budget requires the full original Corridors splits")
    if (
        manifest.frame_id.duplicated().any()
        or manifest.duplicated(["split", "source_frame_id"]).any()
    ):
        raise ValueError("Duplicate S8 identity")
    if (manifest.loc[manifest.split != "test", "label"] != 0).any():
        raise ValueError("Training and validation must be normal")
    if set((manifest.loc[manifest.split == "test", "label"] != 0).astype(int)) != {
        0,
        1,
    }:
        raise ValueError("Test requires both classes")
    for row in manifest.itertuples():
        path = (dest / row.path).resolve()
        if (
            not path.is_relative_to(dest.resolve())
            or not path.is_file()
            or sha256(path) != row.sha256
        ):
            raise ValueError(f"Unverified S8 image: {row.path}")
        image = cv2.imread(str(path))
        if image is None or image.shape != (64, 64, 3):
            raise ValueError(f"Expected original 64x64 RGB image: {row.path}")
    return int((manifest.groupby("sha256").split.nunique() > 1).sum())


def atomic_checkpoint(state, path):
    import torch

    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/robot/original_512"))
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument(
        "--train",
        action="store_true",
        help="Adapted matched subset, NOT paper reproduction",
    )
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument(
        "--full-budget",
        action="store_true",
        help="Full S8 data, exactly two million presentations",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--epochs-this-session",
        type=int,
        help="Pause after this many epochs; do not score test data",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--source-cache",
        type=Path,
        default=Path("results/_work/author_source_review/author_autoencoder.py"),
    )
    parser.add_argument("--reference", type=Path, default=Path("results/evidence.zip"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    if args.epochs_this_session is not None and args.epochs_this_session < 1:
        parser.error("epochs-this-session must be positive")
    if not args.resume and any(
        (args.output / name).exists()
        for name in ["protocol.json", "run.json", "smoke.json"]
    ):
        parser.error("Output already used; choose a fresh --output")
    manifest = pd.read_csv(args.dest / "manifest.csv")
    overlap = validate_s8(manifest, args.dest) if args.full_budget else 0
    if not args.full_budget:
        validate_transfer_manifest(manifest, args.dest)
    selected = (
        smoke_manifest(manifest)
        if args.smoke
        else manifest[manifest.scenario == "Corridors"].copy()
    )
    reference = (
        None
        if args.full_budget
        else matched_reference(args.dest / "manifest.csv", args.reference)
    )
    train = selected[selected.split == "train"]
    val = selected[selected.split == "val"]
    test = selected[selected.split == "test"]
    epochs = 1 if args.smoke else args.epochs
    batch_size = 2 if args.smoke else args.batch
    protocol = {
        "scope": "Adapter smoke"
        if args.smoke
        else "Adapted matched Corridors subset; not paper reproduction",
        "author_revision": REVISION,
        "author_model_sha256": MODEL_SHA256,
        "runner_sha256": sha256(Path(__file__)),
        "manifest_sha256": sha256(args.dest / "manifest.csv"),
        "reference_archive_sha256": None
        if args.full_budget
        else sha256(args.reference),
        "bottleneck": 16,
        "widths": [3, 128, 256, 512, 1024],
        "seed": 0,
        "epochs": epochs,
        "batch": batch_size,
        "training_frames": len(train),
        "validation_frames": len(val),
        "test_frames": len(test),
        "training_presentations": epochs * len(train),
        "paper_training_presentations": 2000000,
        "training_loss": "MSE",
        "anomaly_score": "MAE",
        "optimizer": "Adam lr=0.001; clip norm 10; ReduceLROnPlateau factor=0.1 patience=8",
        "selection": "lowest normal-validation MSE; no test scoring before training finishes",
        "threshold": "95th percentile of normal-validation anomaly scores for both methods",
        "preprocessing": "RGB float local-area average 512->64; per-image/channel mean and sample std + 1e-7",
        "adaptations": [
            "600-image source training subset rather than full published training set",
            "Limited training presentations, not the paper's two million",
            "Derived from s1 JPEGs, not independently verified archived s8 pixels",
            "Normalization ddof=1 follows available Latest helper; historical helper absent",
            "No augmentation/noise; enabled in released runner but unspecified in paper",
            "Best normal-validation checkpoint; not claimed identical to published selection",
            "PatchCore uses pretrained features and different resolution; not an isolated architecture test",
        ],
        "independence": "Existing exposed sample; recording-level independence unverified",
    }
    if args.full_budget:
        protocol.update(
            scope="Full Corridors S8 budget attempt; not verified paper reproduction",
            reference_archive_sha256=None,
            epochs=78,
            training_presentations=2000000,
            preprocessing="Original archived S8 JPEG RGB; per-channel sample std + 1e-7",
            selection="final checkpoint after exactly two million presentations",
            cross_split_duplicate_hashes=overlap,
            adaptations=[
                "Historical normalization helper unavailable; use sample std",
                "No augmentation/noise; historical configuration unresolved",
                "Original recording-level independence unverified",
                "No equally full-data PatchCore comparison yet",
            ],
        )
    protocol["device"] = args.device
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if not args.resume or json.loads(protocol_path.read_text()) != protocol:
            parser.error(
                "Resume protocol differs: retain original code, data and settings"
            )
    else:
        write_json(protocol_path, protocol)
    write_csv(args.output / "manifest.csv", selected)
    if args.plan_only:
        print(json.dumps(protocol, indent=2))
        return
    source = verified_source(args.source_cache, args.offline)
    import torch

    torch.manual_seed(0)
    torch.set_num_threads(4)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable: select a Colab GPU runtime before training")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = load_model(source).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.1, patience=8
    )
    print(
        "Preparing normal training/validation tensors; test images remain unscored.",
        flush=True,
    )
    xtrain = torch.stack([image_tensor(args.dest / p) for p in train.path])
    xval = torch.stack([image_tensor(args.dest / p) for p in val.path])
    budget = epoch_presentations(protocol["training_presentations"], len(train))
    best = float("inf")
    history = []
    checkpoint = args.output / "best.pt"
    resume_path = args.output / "resume.pt"
    start_epoch, best_epoch = 0, 0
    best_state = None
    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location=args.device, weights_only=True)
        if state["protocol_sha256"] != sha256(protocol_path):
            raise ValueError("Checkpoint protocol mismatch")
        if state["torch_version"] != str(torch.__version__):
            raise ValueError("Resume requires the same PyTorch version")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"].cpu())
        if args.device == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        best_state = state["best_state"]
        start_epoch = len(history)
    write_csv(args.output / "history.csv", pd.DataFrame(history))
    started = time.perf_counter()
    write_json(
        args.output / "run.json",
        {"status": "running", "protocol_sha256": sha256(args.output / "protocol.json")},
    )
    for epoch in range(start_epoch, len(budget)):
        model.train()
        count = budget[epoch]
        order = torch.randperm(len(train))[:count]
        total = 0.0
        for begin in range(0, count, batch_size):
            batch = xtrain[order[begin : begin + batch_size]].to(args.device)
            optimizer.zero_grad()
            prediction = model(batch)
            if prediction.shape != batch.shape:
                raise ValueError("Reconstruction shape mismatch")
            loss = torch.nn.functional.mse_loss(prediction, batch)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10, error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        model.eval()
        with torch.inference_mode():
            validation = sum(
                float(torch.nn.functional.mse_loss(model(b), b)) * len(b)
                for b in (part.to(args.device) for part in xval.split(batch_size))
            ) / len(xval)
        if not np.isfinite(validation):
            raise ValueError("Nonfinite validation loss")
        if validation < best:
            best = validation
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_epoch = epoch + 1
        history.append(
            dict(
                epoch=epoch + 1,
                train_mse=total / count,
                presentations=sum(budget[: epoch + 1]),
                val_mse=validation,
                learning_rate=optimizer.param_groups[0]["lr"],
            )
        )
        scheduler.step(validation)
        atomic_checkpoint(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all()
                if args.device == "cuda"
                else [],
                history=history,
                best=best,
                best_epoch=best_epoch,
                best_state=best_state,
                torch_version=str(torch.__version__),
                protocol_sha256=sha256(protocol_path),
            ),
            resume_path,
        )
        write_csv(args.output / "history.csv", pd.DataFrame(history))
        print(
            f"Epoch {epoch + 1}/{len(budget)}: train MSE={total / count:.6f}, val MSE={validation:.6f}",
            flush=True,
        )
        if (
            args.epochs_this_session
            and epoch + 1 - start_epoch >= args.epochs_this_session
            and epoch + 1 < len(budget)
        ):
            write_json(
                args.output / "run.json",
                dict(
                    status="paused",
                    completed_epochs=epoch + 1,
                    training_presentations=sum(budget[: epoch + 1]),
                    protocol_sha256=sha256(protocol_path),
                ),
            )
            print("Paused at a saved epoch boundary; rerun with --resume.", flush=True)
            return
    if not args.full_budget:
        model.load_state_dict(best_state)
    checkpoint = args.output / ("final.pt" if args.full_budget else "best.pt")
    atomic_checkpoint(model.state_dict(), checkpoint)
    model.eval()
    scored = selected[selected.split != "train"].copy()
    scores = []
    with torch.inference_mode():
        paths = list(scored.path)
        for begin in range(0, len(paths), batch_size):
            batch = torch.stack(
                [image_tensor(args.dest / p) for p in paths[begin : begin + batch_size]]
            ).to(args.device)
            scores.extend((model(batch) - batch).abs().flatten(1).mean(1).tolist())
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite inference scores")
    scored["score"] = scores
    write_csv(args.output / "scores.csv", scored)
    if args.full_budget:
        from experiments.transfer import transfer_metrics

        write_csv(args.output / "metrics.csv", transfer_metrics(scored))
    elif not args.smoke:
        comparison = compare_scores(scored, reference)
        write_csv(args.output / "comparison.csv", comparison)
        print(comparison.to_string(index=False), flush=True)
    write_json(
        args.output / "run.json",
        {
            "status": "full_budget_complete"
            if args.full_budget
            else ("smoke_complete" if args.smoke else "adapted_subset_complete"),
            "training_presentations": sum(budget),
            "paper_reproduction": False,
            "scientific_evaluation": not args.smoke,
            "protocol_sha256": sha256(args.output / "protocol.json"),
            "checkpoint_sha256": sha256(checkpoint),
            "scores_sha256": sha256(args.output / "scores.csv"),
            "best_epoch": best_epoch,
            "best_validation_mse": best,
            "torch": torch.__version__,
            "elapsed_seconds_this_session": time.perf_counter() - started,
            "device": args.device,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "warning": "Protocol differences remain; do not claim verified reproduction or superiority over the published result.",
        },
    )
    print("Finished; scope and adaptations recorded in protocol.json.", flush=True)


if __name__ == "__main__":
    main()
