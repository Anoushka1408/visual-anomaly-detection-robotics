"""Public Hazards&Robots calibration; frozen models and original test identities."""

import argparse
import gc
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.runtime import sha256, write_csv, write_json
from experiments.calibration_policy import fit_halt_f1
from experiments.run_foundation import freeze

URL = "https://zenodo.org/records/7859211/files/training_mixed_set.zip?download=1"
CLASSES = {0: "normal", 5: "defects", 7: "floor", 8: "human", 17: "screws", 18: "water"}


def plan(metadata, excluded):
    labels = pd.read_csv(metadata / "training_mixed_frames_labels.csv")
    envs = pd.read_csv(metadata / "training_mixed_set_frames_envs.csv")
    if labels.frame_id.duplicated().any() or envs.frame_id.duplicated().any():
        raise ValueError("Duplicate metadata identity")
    frame = labels.merge(envs, on="frame_id", how="outer", validate="one_to_one")
    if frame.isna().any().any():
        raise ValueError("Metadata identities differ")
    frame = frame[~frame.frame_id.isin(excluded)]
    selected = []
    for label in CLASSES:
        group = frame[frame.label == label].sort_values("frame_id")
        count = 200 if label == 0 else 40
        if len(group) < count:
            raise ValueError(f"Too few eligible frames for {CLASSES[label]}")
        indices = np.linspace(0, len(group) - 1, count).round().astype(int)
        selected.append(group.iloc[indices])
    result = pd.concat(selected).sort_values("frame_id").reset_index(drop=True)
    result["class_name"] = result.label.map(CLASSES)
    result["path"] = result.frame_id.map(lambda x: f"images/{x:06d}.jpg")
    return result


def known_hashes(archive):
    hashes = set()
    for name in archive.namelist():
        if name.endswith(".csv") and not name.startswith("archive/"):
            frame = pd.read_csv(io.BytesIO(archive.read(name)))
            for key in ["sha256", "image_sha256"]:
                if key in frame:
                    hashes.update(frame[key].dropna().astype(str))
    return hashes


def prepare(bundle, output):
    import cv2
    from remotezip import RemoteZip, RemoteFetcher

    # Cache-busting ranges avoid proxy caches replaying another byte range.
    class Fetcher(RemoteFetcher):
        def prepare_request(self, data_range=None):
            kwargs = super().prepare_request(data_range)
            if data_range:
                kwargs["params"] = {"requested_range": str(data_range)}
            return kwargs

    metadata = bundle / "metadata"
    mapping = json.loads((metadata / "labels_mapping.txt").read_text())
    if any(mapping.get(name) != label for label, name in CLASSES.items()):
        raise ValueError(
            "Public label mapping differs from the frozen class definition"
        )
    reference = bundle / "evidence.zip"
    with zipfile.ZipFile(reference) as archive:
        overlaps = pd.read_csv(
            io.BytesIO(archive.read("false_alarm_study/mixed_embedding_overlap.csv"))
        )
        prior = known_hashes(archive)
    selected = plan(metadata, set(overlaps.mixed_frame_id))
    protocol = {
        "source": URL,
        "classes": {str(k): v for k, v in CLASSES.items()},
        "requested_frames": 400,
        "sampling": "Evenly spaced frame IDs within each class after known embedding-match exclusions",
        "normal_frames": 200,
        "frames_per_hazard": 40,
        "minimum_after_hash_exclusion": "100 normal and 20 of each hazard; otherwise abort",
        "model_fit": "Frozen original 600-normal-image PatchCore512 and all three DINOv2 seeds; no retraining",
        "calibration": "Caution=normal calibration 95th percentile; Halt=max calibration binary F1 above Caution",
        "evaluation": "Unchanged full original Corridors test scores, 17971 frames; no setting search",
        "comparison": "Original val95, DINO val99 control, public-calibration HALT-F1",
        "independent_validation": False,
        "limitations": [
            "Original test is already exposed",
            "No verified cross-version recording identities",
            "Exact hash screening cannot exclude transformed/near-duplicate images",
            "Calibration class balance is artificial, not deployment prevalence",
            "No temporal onset or FSM claims from these unordered calibration images",
        ],
        "inputs": {p.name: sha256(p) for p in metadata.iterdir() if p.is_file()},
        "reference_sha256": sha256(reference),
        "implementation_sha256": sha256(Path(__file__)),
    }
    freeze(output / "data_protocol.json", protocol)
    write_csv(output / "requested.csv", selected)
    (output / "images").mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL, fetcher=Fetcher, timeout=90) as archive:
        from experiments.downloads import member_map

        members = member_map(archive)
        if not set(selected.frame_id).issubset(members):
            raise ValueError("Requested image IDs missing from public archive")
        for index, row in enumerate(selected.itertuples(), 1):
            target = output / row.path
            info = archive.getinfo(members[row.frame_id])
            import zlib

            raw = target.read_bytes() if target.exists() else b""
            if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
                raw = archive.read(info.filename)  # ZipFile verifies member CRC.
                temporary = target.with_suffix(".tmp")
                temporary.write_bytes(raw)
                temporary.replace(target)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (512, 512, 3):
                raise ValueError("Unexpected calibration image")
            if index % 20 == 0:
                print(f"Verified public calibration images {index}/400", flush=True)
    selected["sha256"] = [sha256(output / p) for p in selected.path]
    excluded = selected[
        selected.sha256.isin(prior) | selected.sha256.duplicated(keep=False)
    ]
    selected = selected.drop(index=excluded.index)
    write_csv(output / "excluded_images.csv", excluded)
    counts = selected.groupby("label").size().to_dict()
    if any(counts.get(label, 0) < (100 if label == 0 else 20) for label in CLASSES):
        raise ValueError(
            "Insufficient distinct data after exclusions; no model evaluation allowed"
        )
    write_csv(output / "manifest.csv", selected)
    print(
        f"Eligible calibration images: {len(selected)}; known image-hash exclusions: {len(excluded)}",
        flush=True,
    )


def evaluate(calibration, reference, include_val99=False):
    """Thresholds fit only calibration; original test labels only compute metrics."""
    normal = calibration.loc[calibration.label == 0, "score"].to_numpy()
    fitted = fit_halt_f1(
        calibration.score,
        (calibration.label != 0).astype(int),
        float(np.percentile(normal, 95)),
    )
    test = reference[reference.split == "test"]
    if len(test) != 17971 or set(test.scenario) != {"Corridors"}:
        raise ValueError("Need unchanged full original Corridors test")
    val = reference[reference.split == "val"]
    if len(val) != 2040 or (val.label != 0).any():
        raise ValueError("Need original normal validation scores")
    rules = {
        "original_val95": float(np.percentile(val.score, 95)),
        "public_halt_f1": fitted["halt"],
    }
    if include_val99:
        rules["original_val99"] = float(np.percentile(val.score, 99))
    y = test.label.to_numpy() != 0
    rows = []
    for rule, threshold in rules.items():
        flags = test.score.to_numpy() >= threshold
        tp, fp = int((flags & y).sum()), int((flags & ~y).sum())
        fn, tn = int((~flags & y).sum()), int((~flags & ~y).sum())
        rows.append(
            dict(
                rule=rule,
                threshold=threshold,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
                f1=2 * tp / (2 * tp + fp + fn),
                recall=tp / (tp + fn),
                false_positive_rate=fp / (fp + tn),
                accuracy=(tp + tn) / len(test),
                auroc=float(roc_auc_score(y, test.score)),
            )
        )
    return fitted, rows


def parity_check(predictor, files, expected):
    actual = np.asarray(predictor(files), dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Invalid reference predictions")
    if not np.allclose(actual, expected, rtol=1e-4, atol=0.002):
        raise ValueError(
            "Frozen-model predictions differ from the original measured pipeline"
        )
    return actual.tolist()


def run(bundle, output, device):
    import torch
    from importlib.metadata import version
    from huggingface_hub import hf_hub_download
    from experiments.run_foundation import Extractor, patch_scores, REPO, REVISION
    from experiments.runtime import PatchcorePredictor
    from experiments.runtime import score_cached

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select a GPU runtime, or explicitly use --device cpu")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest = pd.read_csv(output / "manifest.csv")
    if (
        manifest.empty
        or manifest.frame_id.duplicated().any()
        or manifest.sha256.duplicated().any()
    ):
        raise ValueError("Invalid calibration manifest")
    for row in manifest.itertuples():
        path = (output / row.path).resolve()
        if not path.is_relative_to(output.resolve()) or sha256(path) != row.sha256:
            raise ValueError("Calibration image changed")
    with zipfile.ZipFile(bundle / "evidence.zip") as archive:
        refs = {
            "patchcore512": pd.read_csv(
                io.BytesIO(archive.read("resolution_comparison/512/scores.csv"))
            )
        }
        expected = {
            "patchcore512": json.loads(
                archive.read("resolution_comparison/512/fit.json")
            )["checkpoint_sha256"]
        }
        for seed in range(3):
            key = f"dino_seed_{seed}"
            refs[key] = pd.read_csv(
                io.BytesIO(
                    archive.read(f"foundation_comparison/seed_{seed}/scores.csv")
                )
            )
            expected[key] = json.loads(
                archive.read(f"foundation_comparison/seed_{seed}/run.json")
            )["memory_sha256"]
    checkpoints = {
        key: bundle / "models" / (key + (".ckpt" if key == "patchcore512" else ".pt"))
        for key in refs
    }
    for key, path in checkpoints.items():
        if sha256(path) != expected[key]:
            raise ValueError(f"Checkpoint differs from the measured reference: {key}")
    protocol = {
        "data_protocol_sha256": sha256(output / "data_protocol.json"),
        "manifest_sha256": sha256(output / "manifest.csv"),
        "model_hashes": expected,
        "device": device,
        "versions": {
            name: version(name)
            for name in ["torch", "torchvision", "timm", "anomalib", "numpy", "Pillow"]
        },
        "code": {
            name: sha256(Path(__file__).with_name(name))
            for name in [
                "run_public_calibration.py",
                "run_foundation.py",
                "runtime.py",
                "runtime.py",
                "calibration_policy.py",
            ]
        },
        "independent_validation": False,
        "deployment_ready": False,
    }
    freeze(output / "run_protocol.json", protocol)
    comparison, fits, class_rows = [], {}, []
    parity = pd.read_csv(bundle / "parity.csv")
    model = None
    extractor = None
    for key in refs:
        path = checkpoints[key]
        cache = output / "_work" / f"{key}.json"
        if key == "patchcore512":

            def factory():
                nonlocal model
                model = PatchcorePredictor(
                    path,
                    output / "_work/pc",
                    batch=4,
                    accelerator="gpu" if device == "cuda" else "cpu",
                    pre_trained=False,
                    image_size=512,
                )
                return model
        else:

            def factory():
                nonlocal extractor
                if extractor is None:
                    weights = Path(
                        hf_hub_download(REPO, "model.safetensors", revision=REVISION)
                    )
                    if (
                        sha256(weights)
                        != "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
                    ):
                        raise ValueError("Foundation weights differ")
                    extractor = Extractor(weights, device)
                memory = torch.load(path, map_location=device, weights_only=True)

                def predict(files):
                    values = []
                    for start in range(0, len(files), 4):
                        with torch.inference_mode():
                            score, _ = patch_scores(
                                extractor(files[start : start + 4]), memory
                            )
                        values.extend(score.cpu().tolist())
                    return values

                return predict

        def checked_factory():
            predictor = factory()
            check = parity[parity.model == key]
            if len(check) != 3:
                raise ValueError("Need three original normal-validation parity images")
            files = [bundle / p for p in check.path]
            if any(
                sha256(p) != expected_hash
                for p, expected_hash in zip(files, check.sha256)
            ):
                raise ValueError("Parity image changed")
            actual = parity_check(predictor, files, check.score)
            write_json(
                output / f"{key}_parity.json",
                {
                    "expected": check.score.tolist(),
                    "actual": actual,
                    "status": "passed",
                },
            )
            return predictor

        values = score_cached(
            manifest,
            output,
            path,
            cache,
            checked_factory,
            sha256(output / "run_protocol.json"),
            32,
        )
        scored = manifest.assign(score=manifest.frame_id.map(values))
        write_csv(output / f"{key}_calibration.csv", scored)
        fitted, rows = evaluate(scored, refs[key], include_val99=key.startswith("dino"))
        test = refs[key][refs[key].split == "test"]
        for result in rows:
            for label in sorted(test.label.unique()):
                if label == 0:
                    continue
                group = test[(test.label == 0) | (test.label == label)]
                y = group.label.to_numpy() != 0
                flags = group.score.to_numpy() >= result["threshold"]
                class_rows.append(
                    dict(
                        model=key,
                        rule=result["rule"],
                        label_id=int(label),
                        threshold=result["threshold"],
                        recall=float(flags[y].mean()),
                        false_positive_rate=float(flags[~y].mean()),
                        auroc=float(roc_auc_score(y, group.score)),
                    )
                )
        write_csv(output / "per_class.csv", pd.DataFrame(class_rows))
        fits[key] = fitted
        comparison.extend(dict(model=key, **row) for row in rows)
        write_json(output / "fitted_policies.json", fits)
        write_csv(output / "comparison.csv", pd.DataFrame(comparison))
        model = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    write_json(
        output / "run.json",
        {
            "status": "public_calibration_complete",
            "protocol_sha256": sha256(output / "run_protocol.json"),
            "independent_validation": False,
            "deployment_ready": False,
        },
    )
    print(pd.DataFrame(comparison).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    prepare(args.bundle, args.output)
    if not args.prepare_only:
        run(args.bundle, args.output, args.device)


if __name__ == "__main__":
    main()
