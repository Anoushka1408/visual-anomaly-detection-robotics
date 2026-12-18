"""Shared transfer validation and scoring, independent of model runners."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

from experiments.runtime import sha256


def validate_transfer_manifest(manifest, dest):
    required = {
        "frame_id",
        "scenario",
        "split",
        "source_frame_id",
        "label",
        "path",
        "sha256",
    }
    if (
        not required.issubset(manifest)
        or manifest.empty
        or manifest[list(required)].isna().any().any()
    ):
        raise ValueError("Missing transfer manifest data")
    if (
        manifest.frame_id.duplicated().any()
        or manifest.duplicated(["scenario", "split", "source_frame_id"]).any()
    ):
        raise ValueError("Duplicate transfer identity")
    if set(manifest.split) != {"train", "val", "test"}:
        raise ValueError("Require train, val and test splits")
    source = manifest[manifest.split != "test"]
    if set(source.scenario) != {"Corridors"} or (source.label != 0).any():
        raise ValueError("Only normal Corridors images may fit memory or thresholds")
    if set(manifest[manifest.split == "test"].scenario) != {
        "Corridors",
        "Factory",
        "Tunnel",
    }:
        raise ValueError("Need all three original scenarios")
    for _, rows in manifest[manifest.split == "test"].groupby("scenario"):
        if set((rows.label != 0).astype(int)) != {0, 1}:
            raise ValueError("Each target needs normal and anomalous frames")
    if (manifest.groupby("sha256").split.nunique() > 1).any():
        raise ValueError("Identical image content spans experimental splits")
    for row in manifest.itertuples():
        path = (dest / row.path).resolve()
        if (
            not path.is_relative_to(dest.resolve())
            or not path.is_file()
            or sha256(path) != row.sha256
        ):
            raise ValueError(f"Unverified or out-of-root image: {row.path}")


def transfer_metrics(manifest):
    val = manifest[manifest.split == "val"]
    if val.empty or (val.label != 0).any() or set(val.scenario) != {"Corridors"}:
        raise ValueError("Threshold requires normal Corridors validation data")
    if not np.isfinite(manifest.score).all():
        raise ValueError("Nonfinite transfer scores")
    threshold = float(np.percentile(val.score, 95))
    rows = []
    for scenario, group in manifest[manifest.split == "test"].groupby("scenario"):
        y = (group.label != 0).to_numpy()
        flags = group.score.to_numpy() >= threshold
        rows.append(
            dict(
                scenario=scenario,
                threshold=threshold,
                frames=len(group),
                auroc=float(roc_auc_score(y, group.score)),
                accuracy=float(accuracy_score(y, flags)),
                recall=float(recall_score(y, flags)),
                false_positive_rate=float(flags[~y].mean()),
            )
        )
    result = pd.DataFrame(rows)
    baseline = float(result.loc[result.scenario == "Corridors", "auroc"].iloc[0])
    result["auroc_change_vs_corridors"] = result.auroc - baseline
    return result


def cosine_scores(memory, features):
    memory, features = np.asarray(memory), np.asarray(features)
    if (
        memory.ndim != 2
        or features.ndim != 2
        or memory.shape[1] != features.shape[1]
        or not len(memory)
    ):
        raise ValueError("Need compatible nonempty feature memory")
    for values in (memory, features):
        if not np.isfinite(values).all() or (np.linalg.norm(values, axis=1) == 0).any():
            raise ValueError("Invalid embedding vectors")
    memory = memory / np.linalg.norm(memory, axis=1, keepdims=True)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)
    return np.maximum(0, 1 - (features @ memory.T).max(axis=1))


def load_full_autoencoder(archive):
    """Verify exported identities, training budget and metrics without executing bundled code."""
    import hashlib
    import io
    import json
    import zipfile
    import pandas as pd

    with zipfile.ZipFile(archive) as bundle:
        if len(bundle.namelist()) != len(set(bundle.namelist())):
            raise ValueError("Duplicate archive members")
        run = json.loads(bundle.read("run.json"))
        protocol = json.loads(bundle.read("protocol.json"))
        if (
            run.get("status") != "full_budget_complete"
            or run.get("training_presentations") != 2000000
        ):
            raise ValueError("Autoencoder full budget has not completed")
        for name, expected in [
            ("protocol.json", run["protocol_sha256"]),
            ("scores.csv", run["scores_sha256"]),
            ("manifest.csv", protocol["manifest_sha256"]),
        ]:
            if hashlib.sha256(bundle.read(name)).hexdigest() != expected:
                raise ValueError(f"Autoencoder checksum mismatch: {name}")
        with zipfile.ZipFile(io.BytesIO(bundle.read("colab_code.zip"))) as code:
            if (
                hashlib.sha256(code.read("experiments/run_autoencoder.py")).hexdigest()
                != protocol["runner_sha256"]
            ):
                raise ValueError("Autoencoder runner checksum mismatch")
        manifest = pd.read_csv(io.BytesIO(bundle.read("manifest.csv")))
        scores = pd.read_csv(io.BytesIO(bundle.read("scores.csv")))
        history = pd.read_csv(io.BytesIO(bundle.read("history.csv")))
        metrics = pd.read_csv(io.BytesIO(bundle.read("metrics.csv")))
    if manifest.groupby("split").size().to_dict() != {
        "train": 25844,
        "val": 2040,
        "test": 17971,
    }:
        raise ValueError("Autoencoder split counts differ")
    if (
        manifest.frame_id.duplicated().any()
        or manifest.duplicated(["scenario", "split", "source_frame_id"]).any()
    ):
        raise ValueError("Duplicate autoencoder identities")
    if (
        set(manifest.scenario) != {"Corridors"}
        or (manifest.loc[manifest.split != "test", "label"] != 0).any()
    ):
        raise ValueError(
            "Autoencoder source training/validation must be normal Corridors"
        )
    if history.epoch.tolist() != list(
        range(1, 79)
    ) or history.presentations.tolist() != [
        min(i * 25844, 2000000) for i in range(1, 79)
    ]:
        raise ValueError("Autoencoder training history budget differs")
    expected = manifest[manifest.split != "train"].reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            expected, scores[manifest.columns].reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            transfer_metrics(scores), metrics, check_exact=False, rtol=1e-10, atol=1e-12
        )
    except AssertionError as error:
        raise ValueError("Autoencoder score membership or metrics differ") from error
    return scores, protocol


def compare_full_corridors(patchcore, autoencoder):
    import pandas as pd

    keys = ["scenario", "split", "source_frame_id", "label"]
    for frame in (patchcore, autoencoder):
        if frame.groupby("split").size().to_dict() != {"val": 2040, "test": 17971}:
            raise ValueError("Full comparison requires all validation/test images")
        if frame.duplicated(["scenario", "split", "source_frame_id"]).any():
            raise ValueError("Duplicate comparison identity")
    left = patchcore.sort_values(keys).reset_index(drop=True)
    right = autoencoder.sort_values(keys).reset_index(drop=True)
    if not left[keys].equals(right[keys]):
        raise ValueError("Full comparison frame identities or labels differ")
    metrics = pd.concat(
        [
            transfer_metrics(left).assign(method="patchcore_existing_600_train"),
            transfer_metrics(right).assign(method="autoencoder_full_budget"),
        ],
        ignore_index=True,
    )
    per_class = []
    for method, frame in [
        ("patchcore_existing_600_train", left),
        ("autoencoder_full_budget", right),
    ]:
        threshold = float(np.percentile(frame.loc[frame.split == "val", "score"], 95))
        test = frame[frame.split == "test"]
        for label in sorted(set(test.label) - {0}):
            subset = test[test.label.isin([0, label])]
            hazard = subset[subset.label == label]
            per_class.append(
                dict(
                    method=method,
                    class_id=int(label),
                    hazard_frames=len(hazard),
                    auroc_vs_normal=float(
                        roc_auc_score(subset.label != 0, subset.score)
                    ),
                    recall=float((hazard.score >= threshold).mean()),
                )
            )
    return metrics, pd.DataFrame(per_class)


def full_error_audit(patchcore, autoencoder):
    """Descriptive error audit at frozen validation thresholds; never tune on test labels."""
    import pandas as pd

    compare_full_corridors(patchcore, autoencoder)
    keys = ["scenario", "split", "source_frame_id", "label"]
    pc = patchcore.sort_values(keys).reset_index(drop=True)
    ae = autoencoder.sort_values(keys).reset_index(drop=True)
    paired = pc[pc.split == "test"][keys].copy()
    confusions, errors = [], []
    for name, frame in [("patchcore", pc), ("autoencoder", ae)]:
        threshold = float(np.percentile(frame.loc[frame.split == "val", "score"], 95))
        test = frame[frame.split == "test"].copy()
        flags = test.score >= threshold
        hazard = test.label != 0
        paired[name + "_flag"] = flags.to_numpy()
        confusions.append(
            dict(
                method=name,
                threshold=threshold,
                true_negative=int((~hazard & ~flags).sum()),
                false_positive=int((~hazard & flags).sum()),
                false_negative=int((hazard & ~flags).sum()),
                true_positive=int((hazard & flags).sum()),
            )
        )
        for label, group in test.groupby("label"):
            wrong = (
                group[group.score >= threshold]
                if label == 0
                else group[group.score < threshold]
            )
            errors.append(
                dict(
                    method=name,
                    class_id=int(label),
                    frames=len(group),
                    errors=len(wrong),
                    error_type="false_positive" if label == 0 else "false_negative",
                    error_rate=len(wrong) / len(group),
                )
            )
    overlap = (
        paired.groupby(["label", "patchcore_flag", "autoencoder_flag"])
        .size()
        .rename("frames")
        .reset_index()
    )
    # IDs for visual inspection only; prioritization uses already exposed test outcomes.
    test = pc[pc.split == "test"].copy()
    threshold = confusions[0]["threshold"]
    candidates = []
    for label, group in test.groupby("label"):
        wrong = (
            group[group.score >= threshold]
            if label == 0
            else group[group.score < threshold]
        )
        selected = (
            wrong.sort_values(
                ["score", "source_frame_id"], ascending=[label != 0, True]
            )
            .head(10)
            .copy()
        )
        selected["error_type"] = "false_positive" if label == 0 else "false_negative"
        candidates.append(selected)
    return (
        pd.DataFrame(confusions),
        pd.DataFrame(errors),
        overlap,
        pd.concat(candidates, ignore_index=True),
    )


def load_resolution_comparison(archive):
    """Recompute the fixed 256/512 study from verified saved scores, without ML weights."""
    import hashlib
    import io
    import json
    import zipfile

    prefix = "resolution_comparison/"
    with zipfile.ZipFile(archive) as bundle:
        if len(bundle.namelist()) != len(set(bundle.namelist())):
            raise ValueError("Duplicate archive members")
        run = json.loads(bundle.read(prefix + "run.json"))
        if run.get("status") != "resolution_comparison_complete":
            raise ValueError("Resolution experiment is incomplete")

        def verified(name, digest):
            data = bundle.read(prefix + name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Resolution checksum mismatch: {name}")
            return data

        protocol = json.loads(verified("protocol.json", run["protocol_sha256"]))
        for key, expected in {
            "resolutions": [256, 512],
            "training_images": 600,
            "candidate_pool": 153600,
            "memory_vectors": 6144,
            "memory_width": 1536,
            "seed": 0,
        }.items():
            if protocol.get(key) != expected:
                raise ValueError(f"Resolution protocol differs: {key}")
        for name, digest in protocol["code"].items():
            verified("code/" + name, digest)
        scored = []
        for size in (256, 512):
            scored.append(
                pd.read_csv(
                    io.BytesIO(
                        verified(f"{size}/scores.csv", run["scores_sha256"][str(size)])
                    )
                )
            )
            fit = json.loads(bundle.read(prefix + f"{size}/fit.json"))
            for key, expected in {
                "image_size": size,
                "training_images": 600,
                "candidate_vectors": 153600,
                "memory_vectors": 6144,
                "checkpoint_sha256": run["checkpoint_sha256"][str(size)],
            }.items():
                if fit.get(key) != expected:
                    raise ValueError(f"Resolution fit differs: {size}/{key}")
        expected = pd.read_csv(io.BytesIO(bundle.read(prefix + "comparison.csv")))
        expected_classes = pd.read_csv(
            io.BytesIO(bundle.read(prefix + "per_class.csv"))
        )
    _, classes = compare_full_corridors(*scored)
    classes["method"] = classes.method.map(
        {
            "patchcore_existing_600_train": "matched_patchcore_256px",
            "autoencoder_full_budget": "matched_patchcore_512px",
        }
    )
    metrics = pd.concat(
        [
            transfer_metrics(frame).assign(method=f"matched_patchcore_{size}px")
            for size, frame in zip((256, 512), scored)
        ],
        ignore_index=True,
    )
    expected = expected[expected.method.isin(metrics.method)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        metrics, expected, check_exact=False, rtol=1e-10, atol=1e-12
    )
    pd.testing.assert_frame_equal(
        classes, expected_classes, check_exact=False, rtol=1e-10, atol=1e-12
    )
    return metrics, classes
