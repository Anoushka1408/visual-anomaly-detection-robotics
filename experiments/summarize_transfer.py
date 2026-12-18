"""Combine completed transfer runs only when both used the identical manifest."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.runtime import sha256, write_csv, write_json


def summarize_full(archive, output):
    import io
    import hashlib
    import zipfile
    from experiments.transfer import (
        load_full_autoencoder,
        compare_full_corridors,
        full_error_audit,
    )

    with zipfile.ZipFile(archive) as z:
        ae_export = io.BytesIO()
        prefix = "autoencoder_full_budget/"
        with zipfile.ZipFile(ae_export, "w") as export:
            for name in z.namelist():
                if name.startswith(prefix):
                    export.writestr(name[len(prefix) :], z.read(name))
        ae_export.seek(0)
        ae, _ = load_full_autoencoder(ae_export)
        prefix = "patchcore_full_corridors/"
        status = json.loads(z.read(prefix + "run.json"))
        identity = json.loads(z.read(prefix + "identity.json"))
        if status["status"] != "full_corridors_complete":
            raise ValueError("PatchCore evaluation is incomplete")
        for name, digest in [
            ("scores.csv", status["scores_sha256"]),
            ("identity.json", status["identity_sha256"]),
            ("manifest.csv", identity["manifest_sha256"]),
        ]:
            if hashlib.sha256(z.read(prefix + name)).hexdigest() != digest:
                raise ValueError(f"PatchCore checksum mismatch: {name}")
        pc = pd.read_csv(io.BytesIO(z.read(prefix + "scores.csv")))
        manifest = pd.read_csv(io.BytesIO(z.read(prefix + "manifest.csv")))
        pd.testing.assert_frame_equal(manifest, pc[manifest.columns])
        expected = pd.read_csv(io.BytesIO(z.read(prefix + "comparison.csv")))
    metrics, classes = compare_full_corridors(pc, ae)
    pd.testing.assert_frame_equal(
        metrics, expected, check_exact=False, rtol=1e-10, atol=1e-12
    )
    confusion, errors, overlap, candidates = full_error_audit(pc, ae)
    for name, frame in [
        ("comparison", metrics),
        ("per_class", classes),
        ("confusion", confusion),
        ("errors_by_class", errors),
        ("error_overlap", overlap),
        ("review_frames", candidates),
    ]:
        write_csv(output / (name + ".csv"), frame)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for axis, metric, title in zip(
        axes,
        ["auroc", "recall", "false_positive_rate"],
        [
            "Anomaly ranking (AUROC)",
            "Hazard recall",
            "False-positive rate (lower is better)",
        ],
    ):
        bars = axis.bar(
            ["PatchCore", "Autoencoder"], metrics[metric], color=["#2274a5", "#e69f00"]
        )
        axis.bar_label(bars, fmt="%.3f")
        axis.set(ylim=(0, 1.05), title=title)
    fig.suptitle("17,971 shared Corridors test frames; training and resolutions differ")
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)
    write_json(
        output / "audit.json",
        dict(
            status="complete",
            source_archive_sha256=sha256(archive),
            threshold_policy="Unchanged 95th percentile of each model's normal-validation scores",
            scope="Descriptive post-evaluation error audit; no threshold/model tuning or independent significance claim",
            review_frames="Up to 10 extreme PatchCore errors per class; biased diagnostic examples, not representative sampling",
        ),
    )
    print(confusion.to_string(index=False))
    print(errors.to_string(index=False))
    print(overlap.to_string(index=False))


def visual_review(archive, output):
    """Download a small, hash-verified diagnostic sample; no fitting or threshold changes."""
    import io
    import zipfile
    import hashlib
    from experiments.downloads import open_zip
    from experiments.scenario_data import S8_URL

    names = {
        0: "normal",
        1: "water",
        2: "class 2 (name disputed)",
        3: "class 3 (name disputed)",
        4: "defects",
        5: "hanging cable",
        6: "floor",
        7: "human",
        8: "screws",
    }
    source = "https://raw.githubusercontent.com/idsia-robotics/hazard-detection/0c4814f86d155c75d1699d4f903ec3951dc1f6db/code/OLD_CODE/paper_utils/variables_util.py"
    with zipfile.ZipFile(archive) as z:
        frame = pd.read_csv(io.BytesIO(z.read("patchcore_full_corridors/scores.csv")))
    threshold = float(np.percentile(frame.loc[frame.split == "val", "score"], 95))
    test = frame[frame.split == "test"].copy()
    selected = []
    for label, group in test.groupby("label"):
        wrong = (
            group[group.score >= threshold]
            if label == 0
            else group[group.score < threshold]
        )
        kept = []
        for row in wrong.sort_values(
            ["score", "source_frame_id"], ascending=[label != 0, True]
        ).itertuples():
            if all(abs(row.source_frame_id - fid) >= 250 for fid in kept):
                selected.append(
                    dict(row._asdict(), outcome="false alarm" if label == 0 else "miss")
                )
                kept.append(row.source_frame_id)
            if len(kept) == 3:
                break
        correct = (
            group[group.score < threshold]
            if label == 0
            else group[group.score >= threshold]
        )
        if not correct.empty:
            row = correct.sort_values("score", ascending=label == 0).iloc[0].to_dict()
            selected.append(
                dict(row, outcome="correct normal" if label == 0 else "detected")
            )
    sample = pd.DataFrame(selected).drop(columns=["Index"], errors="ignore")
    sample["class_name"] = sample.label.map(names)
    write_csv(output / "visual_sample.csv", sample)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    with open_zip(S8_URL) as remote:
        for number, row in enumerate(sample.itertuples(), 1):
            path = image_dir / f"{row.source_frame_id:06d}.jpg"
            raw = path.read_bytes() if path.exists() else b""
            if hashlib.sha256(raw).hexdigest() != row.sha256:
                raw = remote.read(row.member)
                if hashlib.sha256(raw).hexdigest() != row.sha256:
                    raise ValueError("Visual-review image differs from scored image")
                path.write_bytes(raw)
            print(f"Review images verified: {number}/{len(sample)}", flush=True)
    for page, start in enumerate(range(0, len(sample), 8), 1):
        fig, axes = plt.subplots(2, 4, figsize=(14, 8), layout="constrained")
        for axis in axes.flat:
            axis.axis("off")
        for axis, row in zip(axes.flat, sample.iloc[start : start + 8].itertuples()):
            axis.imshow(plt.imread(image_dir / f"{row.source_frame_id:06d}.jpg"))
            axis.set_title(
                f"{row.source_frame_id}: {row.class_name} | {row.outcome}\nscore {row.score:.2f}; threshold {threshold:.2f}",
                fontsize=10,
            )
        fig.suptitle(
            "Diagnostic examples: extreme scores, spaced source IDs; not independent events"
        )
        fig.savefig(output / f"visual_review_{page}.png", dpi=130)
        plt.close(fig)
    write_json(
        output / "visual_review.json",
        dict(
            class_names=names,
            class_name_source=source,
            label_discrepancy="Author code maps 2=cellophane, 3=cable; inspected frames 2954 and 6380 visibly suggest the reverse. Numeric labels unchanged.",
            selected_frames=len(sample),
            threshold=threshold,
            selection="Up to 3 extreme errors per class separated by >=250 source IDs; one strongest correct example per class",
            limitation="Biased diagnostic sample; source-ID spacing does not establish recording independence; no model or threshold changes",
        ),
    )


def summarize_resolution(archive, output):
    from experiments.transfer import load_resolution_comparison

    metrics, classes = load_resolution_comparison(archive)
    write_csv(output / "comparison.csv", metrics)
    write_csv(output / "per_class.csv", classes)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), layout="constrained")
    for axis, metric, title in zip(
        axes,
        ["auroc", "accuracy", "recall", "false_positive_rate"],
        ["AUROC", "Accuracy", "Hazard recall", "False-positive rate"],
    ):
        bars = axis.bar(
            ["256px", "512px"], metrics[metric], color=["#2274a5", "#e69f00"]
        )
        axis.bar_label(bars, fmt="%.3f")
        axis.set(ylim=(0, 1.05), title=title)
    fig.suptitle(
        "17,971 shared test frames; fixed training/memory budgets; exploratory, one seed"
    )
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)
    write_json(
        output / "audit.json",
        {
            "status": "verified",
            "archive_sha256": sha256(archive),
            "threshold": "Frozen rule: each model's 95th percentile normal-validation score",
            "scope": "Recomputed from archived scores; no training, downloads or threshold tuning",
        },
    )
    print(metrics.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/_work/restored"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/_work/scenario_comparison")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-corridors", action="store_true")
    mode.add_argument(
        "--resolution",
        action="store_true",
        help="Verify and plot the completed 256/512 comparison",
    )
    parser.add_argument(
        "--visual-review",
        action="store_true",
        help="Fetch a small original-resolution error sample",
    )
    parser.add_argument("--archive", type=Path, default=Path("results/evidence.zip"))
    args = parser.parse_args()
    if args.visual_review and not args.full_corridors:
        parser.error("--visual-review requires --full-corridors")
    if args.resolution:
        if args.output == Path("results/_work/scenario_comparison"):
            args.output = Path("results/_work/resolution_review")
        summarize_resolution(args.archive, args.output)
        return
    if args.full_corridors:
        if args.output == Path("results/_work/scenario_comparison"):
            args.output = Path("results/_work/full_corridors_review")
        summarize_full(args.archive, args.output)
        if args.visual_review:
            visual_review(args.archive, args.output)
        return
    tables, hashes, inputs = [], [], {}
    for folder, method in [
        ("scenario_transfer", "PatchCore WRN50"),
        ("scenario_transfer_clip", "CLIP global 1-NN"),
    ]:
        directory = args.root / folder
        status = json.loads((directory / "run.json").read_text())
        identity = json.loads((directory / "identity.json").read_text())
        if status["status"] != "complete":
            raise ValueError(f"Transfer run is incomplete: {folder}")
        hashes.append(identity["manifest_sha256"])
        scores = pd.read_csv(directory / "scores.csv")
        inputs[method] = (
            scores[["frame_id", "scenario", "split", "label", "sha256"]]
            .sort_values("frame_id")
            .reset_index(drop=True)
        )
        tables.append(pd.read_csv(directory / "comparison.csv").assign(method=method))
    if len(set(hashes)) != 1:
        raise ValueError("Transfer methods used different sample manifests")
    pd.testing.assert_frame_equal(*inputs.values())
    combined = pd.concat(tables, ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "comparison.csv", combined)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    scenarios = ["Corridors", "Factory", "Tunnel"]
    for index, (method, rows) in enumerate(combined.groupby("method", sort=False)):
        selected = rows.set_index("scenario").loc[scenarios]
        for axis, metric, label in zip(
            axes,
            ["auroc", "false_positive_rate"],
            ["Image AUROC", "Normal-frame false-positive rate"],
        ):
            axis.bar(
                np.arange(3) + (index - 0.5) * 0.36,
                selected[metric],
                0.36,
                label=method,
            )
            axis.set(
                xticks=np.arange(3), xticklabels=scenarios, ylabel=label, ylim=(0, 1.05)
            )
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Original scenarios: source-only memory and threshold; sampled test frames"
    )
    fig.savefig(args.output / "comparison.png", dpi=180)
    plt.close(fig)
    write_json(
        args.output / "run.json",
        {
            "status": "complete",
            "manifest_sha256": hashes[0],
            "comparison_sha256": sha256(args.output / "comparison.csv"),
            "scope": "Matched sampled frames; methods differ in feature granularity and memory construction. No recording-level independence claim.",
        },
    )
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()
