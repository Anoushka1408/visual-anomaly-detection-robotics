"""MVTec reference: clean-normal calibration, detection and crop-localization metrics."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

from experiments.runtime import sha256, write_csv, write_json
from experiments.runtime import make_loader
from experiments.metrics import localization_metrics
from experiments.robustness import CONDITIONS, corrupt, window_seed


def category_manifest(root, category):
    directory = root / category
    normal = sorted((directory / "train/good").glob("*.png"))
    if len(normal) < 10:
        raise ValueError(f"{category}: insufficient local normal training images")
    rows = []
    for i, path in enumerate(normal):
        rows.append(
            dict(
                split="val" if i % 5 == 0 else "train",
                path=str(path.resolve()),
                label=0,
                mask="",
                image_sha256=sha256(path),
                mask_sha256="",
            )
        )
    for path in sorted((directory / "test").glob("*/*.png")):
        label = int(path.parent.name != "good")
        mask = directory / "ground_truth" / path.parent.name / (path.stem + "_mask.png")
        if label and not mask.is_file():
            raise ValueError(f"Missing mask: {mask}")
        rows.append(
            dict(
                split="test",
                path=str(path.resolve()),
                label=label,
                mask=str(mask.resolve()) if label else "",
                image_sha256=sha256(path),
                mask_sha256=sha256(mask) if label else "",
            )
        )
    frame = pd.DataFrame(rows)
    if set(frame[frame.split == "test"].label) != {0, 1}:
        raise ValueError(f"{category}: need normal and anomalous test images")
    return frame


def crop_mask(path):
    if not path:
        return np.zeros((224, 224), np.uint8)
    with Image.open(path) as image:
        return (
            np.asarray(
                image.convert("L")
                .resize((256, 256), Image.Resampling.NEAREST)
                .crop((16, 16, 240, 240))
            )
            > 0
        ).astype(np.uint8)


def review(archive, output, cache_root):
    """Audit the fixed p95/p99 policies; never choose thresholds using test labels."""
    import io
    import zipfile
    from experiments.metrics import binary_metrics

    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "policies": [95, 99],
        "selection": "Fixed p99 candidate for every category; thresholds use normal validation only",
        "scope": "Retrospective three-category study; no new model or independent confirmation",
        "archive_sha256": sha256(archive),
        "source_sha256": sha256(Path(__file__)),
    }
    target = output / "protocol.json"
    if target.exists() and json.loads(target.read_text()) != protocol:
        raise ValueError("Use a fresh review output")
    write_json(target, protocol)  # Freeze candidate before inspecting test outcomes.
    rows = []
    defects = []
    conditions = []
    sources = {}
    validation = []
    with zipfile.ZipFile(archive) as z:

        def read(name):
            import hashlib

            raw = z.read(name)
            sources[name] = hashlib.sha256(raw).hexdigest()
            return raw

        for category in ["bottle", "cable", "carpet"]:
            prefix = f"mvtec_reference/{category}/"
            manifest = pd.read_csv(io.BytesIO(read(prefix + "manifest.csv"))).fillna("")
            run = json.loads(read(prefix + "run.json"))
            scores = pd.read_csv(io.BytesIO(read(prefix + "clean_scores.csv")))
            comparison = pd.read_csv(io.BytesIO(read(prefix + "comparison.csv")))
            clean = comparison[comparison.condition == "clean"].iloc[0]
            local = cache_root / category
            if sha256(local / "_work/model.ckpt") != run["checkpoint_sha256"]:
                raise ValueError("Checkpoint differs from archived run")
            import hashlib

            raw_identity = read(prefix + "identity.json")
            if hashlib.sha256(raw_identity).hexdigest() != run["identity_sha256"]:
                raise ValueError("Identity differs from archived run")
            identity = json.loads(raw_identity)
            pd.testing.assert_frame_equal(
                pd.DataFrame(identity["inputs"]).fillna("").reset_index(drop=True),
                manifest,
                check_dtype=False,
            )
            val = manifest[manifest.split == "val"].reset_index(drop=True)
            arrays = []
            cache_sources = {}
            cache = (
                local / "_work/predictions" / run["checkpoint_sha256"] / "validation"
            )
            for start in range(0, len(val), 32):
                file = cache / f"{start:06d}.npz"
                cache_sources[file.name] = sha256(file)
                with np.load(file, allow_pickle=False) as stored:
                    arrays.extend(stored["scores"].tolist())
            values = np.asarray(arrays)
            if len(values) != len(val) or not np.isfinite(values).all():
                raise ValueError("Invalid validation cache")
            if not np.isclose(
                np.percentile(values, 95), clean.threshold, rtol=0, atol=1e-6
            ):
                raise ValueError("Archived p95 does not reproduce")
            test = manifest[manifest.split == "test"].reset_index(drop=True)
            if list(test.image_sha256) != list(scores.image_sha256) or list(
                test.label
            ) != list(scores.label):
                raise ValueError("Test identities differ")
            validation.extend(
                dict(category=category, image_sha256=r.image_sha256, score=float(v))
                for r, v in zip(val.itertuples(), values)
            )
            for percentile in protocol["policies"]:
                threshold = float(np.percentile(values, percentile))
                m = binary_metrics(scores.label, scores.score, threshold)
                rows.append(
                    dict(
                        category=category,
                        policy=f"p{percentile}",
                        threshold=threshold,
                        train_images=int((manifest.split == "train").sum()),
                        validation_images=len(val),
                        test_images=len(test),
                        pixel_auroc=float(clean.pixel_auroc),
                        aupro=float(clean.aupro),
                        **m,
                    )
                )
                if percentile == 95:
                    for key, archived in [
                        ("auroc", "image_auroc"),
                        ("recall", "recall"),
                        ("false_positive_rate", "false_positive_rate"),
                    ]:
                        if not np.isclose(m[key], clean[archived], atol=1e-10):
                            raise ValueError("Metrics do not reproduce")
                frame = scores.copy()
                frame["defect"] = (
                    frame.path.str.replace("\\", "/", regex=False)
                    .str.split("/")
                    .str[-2]
                )
                for name, group in frame.groupby("defect"):
                    defects.append(
                        dict(
                            category=category,
                            policy=f"p{percentile}",
                            defect=name,
                            images=len(group),
                            flagged=int((group.score >= threshold).sum()),
                            flag_rate=float((group.score >= threshold).mean()),
                        )
                    )
            for r in comparison.itertuples():
                conditions.append(
                    dict(
                        category=category,
                        condition=r.condition,
                        auroc=float(r.image_auroc),
                        recall=float(r.recall),
                        false_positive_rate=float(r.false_positive_rate),
                        aupro=float(r.aupro),
                    )
                )
            sources[prefix + "validation_cache"] = cache_sources
    result = dict(
        protocol=protocol,
        categories=rows,
        defects=defects,
        conditions=conditions,
        sources=sources,
        limitations="Category-specific models; three of 15 categories; 256 resize / 224 center crop. Pixel AUROC and AUPRO are archived crop metrics, not newly computed. AUPRO integrates to FPR 0.30. No pooled raw-score AUROC. Corruption labels retain the original mask, including under occlusion.",
    )
    write_csv(output / "validation_scores.csv", pd.DataFrame(validation))
    write_json(output / "review.json", result)
    write_csv(output / "comparison.csv", pd.DataFrame(rows))
    return result


def defect_size_band(fraction):
    if fraction <= 0:
        return "outside_crop"
    if fraction <= 0.01:
        return "up_to_1_percent"
    if fraction <= 0.05:
        return "1_to_5_percent"
    return "over_5_percent"


def localization_review(archive, output, cache_root, root, pixel_percentile=99.5):
    """Measure size and mask quality using preserved maps; no model refitting."""
    import io, zipfile
    from sklearn.metrics import average_precision_score
    from experiments.run_foundation import freeze

    output = Path(output)
    protocol = dict(
        categories=["bottle", "cable", "carpet"],
        area_bands=[0.01, 0.05],
        pixel_percentile=pixel_percentile,
        pixel_threshold="Pooled normal validation pixels only",
        image_policy="Archived normal validation p95",
        region_metric="AUPRO integrated to background FPR 0.05",
        preprocessing="Existing resize256/center crop224",
        source_sha256=sha256(Path(__file__)),
        scope="Post-hoc descriptive analysis of existing held-out scores; no threshold optimisation on test masks; no full benchmark claim",
    )
    freeze(output / "protocol.json", protocol)
    all_rows = []
    summaries = []
    groups = []
    cache_hashes = {}
    with zipfile.ZipFile(archive) as z:
        for category in protocol["categories"]:
            prefix = f"mvtec_reference/{category}/"
            manifest = pd.read_csv(io.BytesIO(z.read(prefix + "manifest.csv"))).fillna(
                ""
            )
            test = manifest[manifest.split == "test"].reset_index(drop=True)
            run = json.loads(z.read(prefix + "run.json"))
            cache = (
                cache_root / category / "_work/predictions" / run["checkpoint_sha256"]
            )
            if (
                sha256(cache_root / category / "_work/model.ckpt")
                != run["checkpoint_sha256"]
            ):
                raise ValueError("Model identity differs")

            def load(tag, count):
                values = []
                maps = []
                for start in range(0, count, 32):
                    path = cache / tag / f"{start:06d}.npz"
                    cache_hashes[f"{category}/{tag}/{path.name}"] = sha256(path)
                    with np.load(path, allow_pickle=False) as data:
                        values.extend(data["scores"])
                        maps.extend(data["maps"])
                values = np.asarray(values)
                maps = np.asarray(maps)
                if (
                    len(values) != count
                    or maps.shape != (count, 224, 224)
                    or not np.isfinite(maps).all()
                ):
                    raise ValueError("Cache shape/values differ")
                return values, maps

            val_scores, val_maps = load(
                "validation", int((manifest.split == "val").sum())
            )
            pixel_threshold = float(np.percentile(val_maps, pixel_percentile))
            image_threshold = float(np.percentile(val_scores, 95))
            freeze(
                output / f"{category}_policy.json",
                dict(pixel_threshold=pixel_threshold, image_threshold=image_threshold),
            )
            scores, maps = load("clean", len(test))
            saved = pd.read_csv(io.BytesIO(z.read(prefix + "clean_scores.csv")))
            if list(saved.image_sha256) != list(test.image_sha256):
                raise ValueError("Prediction identities differ")
            np.testing.assert_allclose(scores, saved.score, rtol=0, atol=1e-8)
            masks = []
            full_areas = []

            def relocate(old):
                parts = [v for v in str(old).replace("\\", "/").split("/") if v]
                index = parts.index(category)
                path = root.joinpath(*parts[index:]).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError("Unsafe dataset path")
                return path

            for row in test.itertuples():
                image = relocate(row.path)
                if sha256(image) != row.image_sha256:
                    raise ValueError("MVTec image changed")
                if row.mask:
                    mask_path = relocate(row.mask)
                    if sha256(mask_path) != row.mask_sha256:
                        raise ValueError("MVTec annotation changed")
                    original = np.asarray(Image.open(mask_path).convert("L")) > 0
                    masks.append(crop_mask(mask_path))
                    full_areas.append(float(original.mean()))
                else:
                    masks.append(np.zeros((224, 224), np.uint8))
                    full_areas.append(0.0)
            masks = np.asarray(masks)
            positive = masks.astype(bool)
            pred = maps >= pixel_threshold
            pixel_tp = int((pred & positive).sum())
            pixel_fp = int((pred & ~positive).sum())
            pixel_fn = int((~pred & positive).sum())
            metrics = localization_metrics(masks, maps, fpr_limit=0.05)
            ap = float(average_precision_score(masks.reshape(-1), maps.reshape(-1)))
            summaries.append(
                dict(
                    category=category,
                    pixel_average_precision=ap,
                    pixel_auroc=metrics["pixel_auroc"],
                    aupro05=metrics["aupro"],
                    pixel_threshold=pixel_threshold,
                    image_threshold=image_threshold,
                    pixel_precision=pixel_tp / max(pixel_tp + pixel_fp, 1),
                    pixel_recall=pixel_tp / max(pixel_tp + pixel_fn, 1),
                    pixel_iou=pixel_tp / max(pixel_tp + pixel_fp + pixel_fn, 1),
                    background_false_positive_rate=pixel_fp / int((~positive).sum()),
                    cropped_out_defects=int(
                        sum(
                            row.label != 0 and not mask.any()
                            for row, mask in zip(test.itertuples(), masks)
                        )
                    ),
                )
            )
            for i, row in enumerate(test.itertuples()):
                mask = positive[i]
                flag = bool(scores[i] >= image_threshold)
                fraction = float(mask.mean())
                all_rows.append(
                    dict(
                        category=category,
                        image_sha256=row.image_sha256,
                        mask_sha256=row.mask_sha256,
                        path=row.path,
                        label=int(row.label),
                        score=float(scores[i]),
                        threshold=image_threshold,
                        flag=int(flag),
                        full_defect_fraction=full_areas[i],
                        crop_defect_fraction=fraction,
                        area_band=defect_size_band(fraction) if row.label else "normal",
                        region_pixel_recall=float(pred[i][mask].mean())
                        if mask.any()
                        else None,
                    )
                )
            rows = pd.DataFrame([r for r in all_rows if r["category"] == category])
            for band in [
                "outside_crop",
                "up_to_1_percent",
                "1_to_5_percent",
                "over_5_percent",
            ]:
                part = rows[rows.area_band == band]
                groups.append(
                    dict(
                        category=category,
                        area_band=band,
                        images=len(part),
                        detected=int(part.flag.sum()),
                        missed=int((1 - part.flag).sum()),
                        recall=float(part.flag.mean()) if len(part) else None,
                        mean_defect_pixel_recall=float(part.region_pixel_recall.mean())
                        if len(part) and part.region_pixel_recall.notna().any()
                        else None,
                    )
                )
            print(category, "localisation and size review complete", flush=True)
    write_csv(output / "per_image.csv", pd.DataFrame(all_rows))
    write_csv(output / "size_groups.csv", pd.DataFrame(groups))
    write_json(
        output / "review.json",
        dict(
            protocol=protocol,
            categories=summaries,
            size_groups=groups,
            cache_hashes=cache_hashes,
            limitations="Fixed pretrained PatchCore; three categories. Defect areas and pixel metrics refer to evaluated 224px crops. Size groups are descriptive and may have few samples. Normal-validation pixel percentile is fixed before scoring test masks; not test-optimised. No robot localisation claim.",
        ),
    )
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


def peak_locations(maps, masks):
    maps, masks = np.asarray(maps), np.asarray(masks)
    if (
        maps.ndim != 3
        or maps.shape != masks.shape
        or not maps.size
        or not np.isfinite(maps).all()
    ):
        raise ValueError("Need matching finite N x H x W maps and masks")
    if not np.isin(masks, [0, 1]).all():
        raise ValueError("Masks must be binary")
    flat = maps.reshape(len(maps), -1)
    locations = flat.argmax(
        axis=1
    )  # First row-major maximum; ties are not selected using masks.
    positive = masks.reshape(len(masks), -1).astype(bool)
    return pd.DataFrame(
        dict(
            peak_y=locations // maps.shape[2],
            peak_x=locations % maps.shape[2],
            peak_hit=positive[np.arange(len(maps)), locations].astype(int),
            peak_ties=(flat == flat.max(axis=1)[:, None]).sum(axis=1),
            uniform_point_reference=positive.mean(axis=1),
        )
    )


def focus_summary(rows):
    groups = []
    for category, frame in rows.groupby("category", sort=True):
        hazards = frame[frame.label != 0]
        for band in [
            "all",
            "up_to_1_percent",
            "1_to_5_percent",
            "over_5_percent",
            "outside_crop",
        ]:
            part = hazards if band == "all" else hazards[hazards.area_band == band]
            count = len(part)
            groups.append(
                dict(
                    category=category,
                    area_band=band,
                    images=count,
                    detected=int(part.flag.sum()),
                    peak_hits=int(part.peak_hit.sum()),
                    detected_and_located=int(
                        (part.flag.astype(bool) & part.peak_hit.astype(bool)).sum()
                    ),
                    peak_hit_rate=float(part.peak_hit.mean()) if count else None,
                    joint_rate=float(
                        (part.flag.astype(bool) & part.peak_hit.astype(bool)).mean()
                    )
                    if count
                    else None,
                    uniform_point_reference=float(part.uniform_point_reference.mean())
                    if count
                    else None,
                    tied_peak_images=int((part.peak_ties > 1).sum()),
                )
            )
    return groups


def focus_review(archive, output, cache_root, root):
    import hashlib
    import io
    import zipfile
    from experiments.run_foundation import freeze

    protocol = dict(
        rule="First row-major maximum of the archived anomaly map lies inside the annotated crop mask",
        image_policy="Existing normal-validation p95; unchanged scores and flags",
        chance_reference="Mean annotated defect area: expected hit rate for one uniformly random location per crop, not a trained baseline",
        scope="Retrospective MVTec bottle/cable/carpet analysis. 224px evaluated crops; no robot localisation or segmentation-quality claim.",
        code_sha256=sha256(Path(__file__)),
    )
    freeze(output / "protocol.json", protocol)
    all_rows = []
    sources = {}
    cache_hashes = {}
    with zipfile.ZipFile(archive) as z:

        def read(name):
            raw = z.read(name)
            sources[name] = hashlib.sha256(raw).hexdigest()
            return raw

        original = json.loads(read("mvtec_localization/review.json"))
        measured = pd.read_csv(
            io.BytesIO(read("mvtec_localization/per_image.csv"))
        ).fillna("")
        for category in ("bottle", "cable", "carpet"):
            prefix = f"mvtec_reference/{category}/"
            manifest = pd.read_csv(io.BytesIO(read(prefix + "manifest.csv"))).fillna("")
            test = manifest[manifest.split == "test"].reset_index(drop=True)
            run = json.loads(read(prefix + "run.json"))
            reference = pd.read_csv(io.BytesIO(read(prefix + "clean_scores.csv")))
            rows = measured[measured.category == category].reset_index(drop=True)
            if list(rows.image_sha256) != list(test.image_sha256) or list(
                reference.image_sha256
            ) != list(test.image_sha256):
                raise ValueError("Localisation population differs")
            maps = []
            scores = []
            for start in range(0, len(test), 32):
                name = f"{start:06d}.npz"
                path = (
                    cache_root
                    / category
                    / "_work/predictions"
                    / run["checkpoint_sha256"]
                    / "clean"
                    / name
                )
                key = f"{category}/clean/{name}"
                actual = sha256(path)
                if actual != original["cache_hashes"][key]:
                    raise ValueError("Archived localisation map changed")
                cache_hashes[key] = actual
                with np.load(path, allow_pickle=False) as data:
                    maps.extend(data["maps"])
                    scores.extend(data["scores"])
            np.testing.assert_allclose(scores, reference.score, atol=1e-8, rtol=0)
            np.testing.assert_allclose(scores, rows.score, atol=1e-8, rtol=0)
            if not np.array_equal(
                rows.flag.to_numpy(), np.asarray(scores) >= rows.threshold.to_numpy()
            ):
                raise ValueError("Image decisions differ")
            masks = []
            for row in test.itertuples():
                if not row.mask:
                    masks.append(np.zeros((224, 224), np.uint8))
                    continue
                parts = Path(str(row.mask).replace("\\", "/")).parts
                position = parts.index(category)
                path = root.joinpath(*parts[position:]).resolve()
                if (
                    not path.is_relative_to(root.resolve())
                    or sha256(path) != row.mask_sha256
                ):
                    raise ValueError("Annotation identity differs")
                masks.append(crop_mask(path))
            focus = peak_locations(np.asarray(maps), np.asarray(masks))
            np.testing.assert_allclose(
                focus.uniform_point_reference,
                rows.crop_defect_fraction,
                atol=1e-12,
                rtol=0,
            )
            rows = pd.concat([rows, focus], axis=1)
            all_rows.append(rows)
            print(category, "spatial focus checked", flush=True)
    frame = pd.concat(all_rows, ignore_index=True)
    write_csv(output / "per_image.csv", frame)
    write_json(
        output / "review.json",
        dict(
            protocol=protocol,
            groups=focus_summary(frame),
            sources=sources,
            cache_hashes=cache_hashes,
        ),
    )
    (output / "source.py").write_bytes(Path(__file__).read_bytes())
    write_json(
        output / "receipt.json",
        {
            name: sha256(output / name)
            for name in ("protocol.json", "per_image.csv", "review.json", "source.py")
        },
    )
    print(pd.DataFrame(focus_summary(frame)).to_string(index=False), flush=True)


def pooled_map_scores(maps, fraction=0.01):
    maps = np.asarray(maps)
    if maps.ndim != 3 or not 0 < fraction <= 1 or not np.isfinite(maps).all():
        raise ValueError("Invalid anomaly maps")
    flat = maps.reshape(len(maps), -1)
    count = max(1, int(np.ceil(flat.shape[1] * fraction)))
    return np.partition(flat, flat.shape[1] - count, axis=1)[:, -count:].mean(axis=1)


def pooling_review(archive, output, cache_root):
    """One fixed top-1%-map aggregation candidate, normal-validation calibration."""
    import io, zipfile
    from experiments.run_foundation import freeze
    from experiments.metrics import binary_metrics, normal_threshold

    output = Path(output)
    protocol = dict(
        candidate="Mean of highest 1% anomaly-map pixels",
        fraction=0.01,
        percentile=95,
        selection="Single exploratory candidate proposed after the localisation audit; no search over fractions or test thresholds",
        purpose="Test whether averaging the strongest map responses reduces isolated peak sensitivity",
        scope="Retrospective three-category ablation, no retraining and no independent confirmation",
        source_sha256=sha256(Path(__file__)),
    )
    freeze(output / "protocol.json", protocol)
    rows = []
    saved = []
    with zipfile.ZipFile(archive) as z:
        for category in ["bottle", "cable", "carpet"]:
            prefix = f"mvtec_reference/{category}/"
            run = json.loads(z.read(prefix + "run.json"))
            manifest = pd.read_csv(io.BytesIO(z.read(prefix + "manifest.csv"))).fillna(
                ""
            )
            cache = (
                cache_root / category / "_work/predictions" / run["checkpoint_sha256"]
            )
            splits = {}
            for tag, split in [("validation", "val"), ("clean", "test")]:
                part = manifest[manifest.split == split].reset_index(drop=True)
                original = []
                candidate = []
                for start in range(0, len(part), 32):
                    with np.load(
                        cache / tag / f"{start:06d}.npz", allow_pickle=False
                    ) as data:
                        original.extend(data["scores"])
                        candidate.extend(pooled_map_scores(data["maps"]))
                if len(original) != len(part):
                    raise ValueError("Cache shape differs")
                splits[split] = (part, np.asarray(original), np.asarray(candidate))
            val, vbase, vcandidate = splits["val"]
            test, base, candidate = splits["test"]
            expected = pd.read_csv(io.BytesIO(z.read(prefix + "clean_scores.csv")))
            if list(test.image_sha256) != list(expected.image_sha256):
                raise ValueError("Test identities differ")
            np.testing.assert_allclose(base, expected.score, rtol=0, atol=1e-8)
            policies = {
                "original": normal_threshold(vbase, 95),
                "top1percent": normal_threshold(vcandidate, 95),
            }
            freeze(output / f"{category}_policy.json", policies)
            for name, values in [("original", base), ("top1percent", candidate)]:
                rows.append(
                    dict(
                        category=category,
                        method=name,
                        threshold=policies[name],
                        **binary_metrics(test.label, values, policies[name]),
                    )
                )
            for split, (part, base, candidate) in splits.items():
                saved.append(
                    part[["split", "image_sha256", "label"]].assign(
                        category=category,
                        original_score=base.astype(np.float64),
                        candidate_score=candidate.astype(np.float64),
                    )
                )
            print(category, "pooling candidate complete", flush=True)
    write_csv(output / "scores.csv", pd.concat(saved, ignore_index=True))
    write_csv(output / "comparison.csv", pd.DataFrame(rows))
    write_json(
        output / "review.json", dict(protocol=protocol, comparison=rows, deployed=False)
    )
    print(
        pd.DataFrame(rows)[
            ["category", "method", "auroc", "recall", "false_positive_rate", "f1"]
        ].to_string(index=False),
        flush=True,
    )


def localization_examples(archive, output, cache_root, root, assets):
    import io, zipfile
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    assets = Path(assets)
    assets.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(output / "per_image.csv")
    review = json.loads((output / "review.json").read_text())
    examples = []
    cases = [("bottle", 1), ("cable", 0), ("carpet", 1), ("carpet", 0)]
    with zipfile.ZipFile(archive) as z:
        for category, flag in cases:
            candidates = rows[
                (rows.category == category)
                & (rows.area_band == "up_to_1_percent")
                & (rows.flag == flag)
            ].sort_values(["crop_defect_fraction", "image_sha256"])
            if candidates.empty:
                continue
            row = candidates.iloc[len(candidates) // 2]
            parts = [v for v in row.path.replace("\\", "/").split("/") if v]
            i = parts.index(category)
            path = root.joinpath(*parts[i:])
            if sha256(path) != row.image_sha256:
                raise ValueError("Example image differs")
            prefix = f"mvtec_reference/{category}/"
            manifest = pd.read_csv(io.BytesIO(z.read(prefix + "manifest.csv"))).fillna(
                ""
            )
            test = manifest[manifest.split == "test"].reset_index(drop=True)
            index = test.index[test.image_sha256 == row.image_sha256].item()
            mask_parts = [
                v for v in test.loc[index, "mask"].replace("\\", "/").split("/") if v
            ]
            mask_path = root.joinpath(*mask_parts[mask_parts.index(category) :])
            if sha256(mask_path) != row.mask_sha256:
                raise ValueError("Example mask differs")
            mask = crop_mask(mask_path)
            run = json.loads(z.read(prefix + "run.json"))
            with np.load(
                cache_root
                / category
                / "_work/predictions"
                / run["checkpoint_sha256"]
                / "clean"
                / f"{index // 32 * 32:06d}.npz",
                allow_pickle=False,
            ) as data:
                amap = data["maps"][index % 32]
            image = np.asarray(
                Image.open(path)
                .convert("RGB")
                .resize((256, 256), Image.Resampling.BILINEAR)
                .crop((16, 16, 240, 240))
            )
            threshold = next(
                v["pixel_threshold"]
                for v in review["categories"]
                if v["category"] == category
            )
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
            axes[0].imshow(image)
            axes[0].set_title("Evaluated crop")
            outlined = image.copy()
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(outlined, contours, -1, (0, 255, 0), 1)
            axes[1].imshow(outlined)
            axes[1].set_title("Annotated defect boundary")
            heat = axes[2].imshow(amap, cmap="inferno", vmin=0, vmax=2 * threshold)
            axes[2].set_title("Predicted anomaly map")
            fig.colorbar(
                heat,
                ax=axes[2],
                fraction=0.046,
                pad=0.04,
                label="Anomaly score (not probability)",
            )
            for ax in axes:
                ax.axis("off")
            fig.suptitle(
                f"{category}: {'detected' if flag else 'missed'} | defect {100 * row.crop_defect_fraction:.2f}% of crop"
            )
            fig.text(
                0.5,
                0.015,
                "MVTec AD | CC BY-NC-SA 4.0 | fixed colour scale within category",
                ha="center",
                fontsize=8,
            )
            fig.tight_layout(rect=(0, 0.06, 1, 0.92))
            file = f"mvtec_{category}_{'detected' if flag else 'missed'}_small.png"
            fig.savefig(assets / file, dpi=130)
            plt.close(fig)
            examples.append(
                dict(
                    category=category,
                    file=file,
                    image_sha256=row.image_sha256,
                    mask_sha256=row.mask_sha256,
                    asset_sha256=sha256(assets / file),
                    flag="Anomaly" if flag else "Normal",
                    expected="Defect",
                    score=float(row.score),
                    threshold=float(row.threshold),
                    area_fraction=float(row.crop_defect_fraction),
                    selection=f"Median defect area among {len(candidates)} {category} images with <=1% crop area and this detection outcome; illustrative selection.",
                    colour_scale=[0, 2 * threshold],
                )
            )
    write_json(
        output / "examples.json",
        dict(
            examples=examples,
            source="https://www.mvtec.com/research-teaching/datasets/mvtec-ad",
            license="CC BY-NC-SA 4.0",
            source_sha256=sha256(Path(__file__)),
        ),
    )
    (output / "examples_source.py").write_bytes(Path(__file__).read_bytes())
    print("Rendered", len(examples), "annotated examples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/industrial/mvtec"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/_work/mvtec_reference")
    )
    parser.add_argument(
        "--categories", nargs="+", default=["bottle", "cable", "carpet"]
    )
    parser.add_argument("--conditions", nargs="*", choices=list(CONDITIONS), default=[])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Small pipeline check; no scientific comparison saved",
    )
    parser.add_argument("--coreset", type=float, default=0.01)
    parser.add_argument(
        "--review",
        action="store_true",
        help="Review saved models and fixed validation policies without training",
    )
    parser.add_argument("--archive", type=Path, default=Path("results/evidence.zip"))
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("results/_work/previous/mvtec_reference"),
    )
    parser.add_argument("--localization-review", action="store_true")
    parser.add_argument("--focus-review", action="store_true")
    parser.add_argument(
        "--pixel-percentile", type=float, choices=[99.5, 99.9], default=99.5
    )
    parser.add_argument("--pooling-review", action="store_true")
    parser.add_argument("--localization-examples", action="store_true")
    parser.add_argument("--assets", type=Path, default=Path("app/static/images"))
    args = parser.parse_args()
    if args.focus_review:
        focus_review(args.archive, args.output, args.cache_root, args.root)
        return
    if args.localization_examples:
        localization_examples(
            args.archive, args.output, args.cache_root, args.root, args.assets
        )
        return
    if args.pooling_review:
        pooling_review(args.archive, args.output, args.cache_root)
        return
    if args.localization_review:
        localization_review(
            args.archive, args.output, args.cache_root, args.root, args.pixel_percentile
        )
        return
    if args.review:
        review(args.archive, args.output, args.cache_root)
        return
    if args.batch < 1 or not 0 < args.coreset <= 1:
        parser.error("Invalid batch or coreset ratio")
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from lightning.pytorch import seed_everything

    for category in args.categories:
        if Path(category).name != category or category in {".", ".."}:
            raise ValueError("Invalid category name")
        output = (
            args.output / "smoke" / category if args.smoke else args.output / category
        )
        output.mkdir(parents=True, exist_ok=True)
        manifest = category_manifest(args.root, category)
        if args.smoke:
            manifest = (
                manifest.groupby(["split", "label"], sort=False)
                .head(8)
                .reset_index(drop=True)
            )
        identity = {
            "smoke": args.smoke,
            "inputs": manifest.to_dict("records"),
            "seed": 0,
            "coreset": args.coreset,
            "anomalib": version("anomalib"),
            "torch": version("torch"),
            "implementation_sha256": sha256(Path(__file__)),
            "corruptions_sha256": sha256(Path(__file__).with_name("robustness.py")),
            "localization_sha256": sha256(Path(__file__).with_name("metrics.py")),
            "preprocessing": "resize 256 square, center crop 224, ImageNet normalization",
        }
        identity_path = output / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("MVTec inputs changed; choose a new output directory")
        write_json(identity_path, identity)
        write_csv(output / "manifest.csv", manifest)
        write_json(
            output / "run.json",
            {"status": "running", "conditions": ["clean", *args.conditions]},
        )
        seed_everything(0, workers=True)
        model = Patchcore(
            coreset_sampling_ratio=args.coreset,
            post_processor=False,
            evaluator=False,
            visualizer=False,
            pre_processor=Patchcore.configure_pre_processor(
                image_size=(256, 256), center_crop_size=(224, 224)
            ),
        )
        engine = Engine(
            default_root_dir=str(output / "_work"),
            logger=False,
            enable_progress_bar=False,
        )
        checkpoint = output / "_work/model.ckpt"
        first = checkpoint.is_file()
        if not first:
            train_files = [Path(p) for p in manifest[manifest.split == "train"].path]
            engine.fit(
                model=model, train_dataloaders=make_loader(train_files, args.batch, 0)
            )
            engine.trainer.save_checkpoint(str(checkpoint))
        checkpoint_hash = sha256(checkpoint)

        def predict(files, tag):
            nonlocal first
            all_scores, all_maps = [], []
            cache_dir = output / "_work/predictions" / checkpoint_hash / tag
            cache_dir.mkdir(parents=True, exist_ok=True)
            for start in range(0, len(files), 32):
                batch_files = files[start : start + 32]
                cache = cache_dir / f"{start:06d}.npz"
                if cache.exists():
                    with np.load(cache, allow_pickle=False) as data:
                        scores, maps = data["scores"], data["maps"]
                else:
                    predictions = engine.predict(
                        model=model,
                        dataloaders=make_loader(batch_files, args.batch, 0),
                        ckpt_path=str(checkpoint) if first else None,
                    )
                    first = False
                    by_path = {}
                    for batch in predictions:
                        for path, score, amap in zip(
                            batch.image_path,
                            batch.pred_score.reshape(-1),
                            batch.anomaly_map,
                        ):
                            by_path[str(Path(path).resolve())] = (
                                float(score),
                                amap.detach().cpu().numpy().squeeze(),
                            )
                    scores = np.array(
                        [by_path[str(p.resolve())][0] for p in batch_files]
                    )
                    maps = np.stack([by_path[str(p.resolve())][1] for p in batch_files])
                    temporary = cache.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, scores=scores, maps=maps)
                    temporary.replace(cache)
                if len(scores) != len(batch_files) or maps.shape != (
                    len(batch_files),
                    224,
                    224,
                ):
                    raise ValueError("Prediction cache shape mismatch")
                if not np.isfinite(scores).all() or not np.isfinite(maps).all():
                    raise ValueError("Nonfinite predictions")
                all_scores.extend(scores)
                all_maps.extend(maps)
            return np.asarray(all_scores), np.asarray(all_maps)

        val_files = [Path(p) for p in manifest[manifest.split == "val"].path]
        val_scores, _ = predict(val_files, "validation")
        threshold = float(np.percentile(val_scores, 95))
        test = manifest[manifest.split == "test"].reset_index(drop=True)
        masks = np.stack([crop_mask(path) for path in test["mask"]])
        y = test.label.to_numpy()
        results = []
        for condition in ["clean", *args.conditions]:
            print(f"MVTec {category}: {condition}", flush=True)
            files = [Path(p) for p in test.path]
            generated = []
            if condition != "clean":
                for i, path in enumerate(files):
                    target = output / "_work/images" / f"{i:06d}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(
                        str(target),
                        corrupt(
                            cv2.imread(str(path)), condition, window_seed(str(i), 0)
                        ),
                    ):
                        raise OSError(f"Cannot write {target}")
                    generated.append(target)
                files = generated
            scores, maps = predict(files, condition)
            for path in generated:
                if not path.resolve().is_relative_to(
                    (output / "_work/images").resolve()
                ):
                    raise ValueError("Generated path escaped workspace")
                path.unlink()
            predictions = scores >= threshold
            results.append(
                {
                    "category": category,
                    "condition": condition,
                    "threshold": threshold,
                    "test_images": len(test),
                    "image_auroc": float(roc_auc_score(y, scores)),
                    "accuracy": float(accuracy_score(y, predictions)),
                    "recall": float(recall_score(y, predictions)),
                    "false_positive_rate": float(predictions[y == 0].mean()),
                    **localization_metrics(masks, maps),
                }
            )
            write_csv(output / f"{condition}_scores.csv", test.assign(score=scores))
            if not args.smoke:
                write_csv(output / "comparison.csv", pd.DataFrame(results))
        write_json(
            output / "run.json",
            {
                "status": "smoke_complete" if args.smoke else "complete",
                "checkpoint_sha256": checkpoint_hash,
                "identity_sha256": sha256(identity_path),
                "conditions": ["clean", *args.conditions],
                "training_images": int((manifest.split == "train").sum()),
                "calibration_images": len(val_files),
                "scope": "Category reference; cropped pixel metrics, no native-resolution or full-benchmark claim.",
                "temporal": "Not applied: MVTec still images do not form a genuine video stream.",
            },
        )


if __name__ == "__main__":
    main()
