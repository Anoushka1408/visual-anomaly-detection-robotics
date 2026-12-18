"""Prepare verified scenario evidence, figures."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pandas as pd
from experiments.runtime import sha256, write_csv, write_json
from experiments.dashboard_data import build

ROOT = Path(__file__).resolve().parents[1]


def explain(result):
    score = result["score"]
    caution = result["thresholds"]["caution"]
    halt = result["thresholds"]["halt"]
    state = result["state"]
    if min(abs(score - caution), abs(score - halt)) < 0.001:
        raw = "Score is at a rounding boundary; use the returned unrounded-rule state."
    elif state == "HALT":
        raw = f"Anomaly score {score:.3f} is at or above Halt {halt:.3f}."
    elif state == "CAUTION":
        raw = f"Anomaly score {score:.3f} is between Caution {caution:.3f} and Halt {halt:.3f}."
    else:
        raw = f"Anomaly score {score:.3f} is below Caution {caution:.3f}."
    flags = result["quality"]["flags"]
    quality = (
        ("Camera-quality flags: " + ", ".join(flags) + ". " + result["reason"])
        if flags
        else "No camera-quality warning was triggered."
    )
    effect = (
        " Quality checks raised the final flag from "
        + result["fsm_state"]
        + " to "
        + result["final_state"]
        + "."
        if result["final_state"] != result["fsm_state"]
        else " Quality checks did not change the final flag."
    )
    return (
        raw
        + " "
        + quality
        + effect
        + " Single-image inference: no temporal smoothing or persistence changed this decision."
    )


def scientific_figures(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = build(ROOT / "results/evidence.zip")
    models = pd.DataFrame(
        [{k: v for k, v in m.items() if k != "ranges"} for m in data["models"]]
    )
    models["test_frames"] = data["test_frames"]
    models["dataset"] = "Original Corridors v1"
    write_csv(output / "model_comparison.csv", models)
    write_csv(output / "class_comparison.csv", pd.DataFrame(data["classes"]))
    names = [
        "PatchCore 256px / p95",
        "PatchCore 512px / p95",
        "DINOv2 mean / p95",
        "DINOv2 mean / p99",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, key, title in zip(
        axes,
        ["recall", "false_positive_rate"],
        [
            "Hazard recall (higher is better)",
            "Normal false-positive rate (lower is better)",
        ],
    ):
        values = models[key].to_numpy() * 100
        bars = ax.barh(
            names, values, color=["#96a9b5", "#176c69", "#6468bd", "#b97b36"]
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.set_xlim(0, 110)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Percent of the relevant test class")
    fig.suptitle(
        "Same 17,971 original Corridors frames; validation-defined policies\nDINOv2: 3-seed mean. Retrospective; different model architectures and scores.",
        fontsize=11,
    )
    fig.savefig(output / "model_tradeoffs.png", dpi=170)
    plt.close(fig)
    selected = [
        next(c for c in data["classes"] if c["name"] == n)
        for n in ["Human", "Hanging cable", "Water", "Screws"]
    ]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    x = np.arange(len(selected))
    a = ax.bar(
        x - 0.18,
        [c["patchcore"] * 100 for c in selected],
        0.36,
        label="PatchCore 512px",
        color="#176c69",
    )
    b = ax.bar(
        x + 0.18,
        [c["dino"] * 100 for c in selected],
        0.36,
        label="DINOv2 mean (3 seeds)",
        color="#6468bd",
    )
    ax.bar_label(a, fmt="%.1f", padding=3)
    ax.bar_label(b, fmt="%.1f", padding=3)
    ax.set_xticks(x, [c["name"] for c in selected])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Hazard recall (%)")
    ax.legend(loc="lower right")
    ax.set_title(
        "Selected class gains and losses at each model's validation p95\nNormal FPR differs: PatchCore 4.51%; DINOv2 mean 13.66%",
        fontsize=11,
    )
    fig.savefig(output / "class_tradeoffs.png", dpi=170)
    plt.close(fig)
    with zipfile.ZipFile(ROOT / "results/evidence.zip") as z:
        raw = z.read("halt_f1_retrospective/comparison.csv")
        f = pd.read_csv(io.BytesIO(raw))
    totals = f.groupby("rule")[
        ["tp", "fp", "fn", "tn", "false_halt_episodes", "frames"]
    ].sum()
    totals["recall"] = totals.tp / (totals.tp + totals.fn)
    totals["f1"] = 2 * totals.tp / (2 * totals.tp + totals.fp + totals.fn)
    write_csv(output / "temporal_comparison.csv", totals.reset_index())
    write_csv(output / "temporal_fold_details.csv", f)
    data["sources"]["halt_f1_retrospective/comparison.csv"] = hashlib.sha256(
        raw
    ).hexdigest()
    write_json(output / "research_provenance.json", data)
    return data


def research_scenarios(checkpoint, output):
    from app.detectors import PatchcoreDetector
    from app.rendering import render_frame, anomalous_region

    with zipfile.ZipFile(ROOT / "results/evidence.zip") as archive:
        scores = pd.read_csv(archive.open("training_growth/2400/test.csv"))
        validation = pd.read_csv(archive.open("training_growth/2400/validation.csv"))
        fit = json.loads(archive.read("training_growth/2400/fit.json"))
    if sha256(checkpoint) != fit["checkpoint_sha256"]:
        raise ValueError("Use the verified 2,400-image checkpoint")
    examples = build(ROOT / "results/evidence.zip")["training_growth"]["examples"]
    threshold = float(validation.score.quantile(0.95))
    detector = PatchcoreDetector(
        checkpoint,
        output / "_work",
        image_size=512,
        accelerator="cpu",
        pre_trained=False,
    )
    cases = []
    for example in examples:
        fid = example["source_frame_id"]
        row = scores.loc[scores.source_frame_id == fid].iloc[0]
        path = ROOT / "app/static/images" / example["file"]
        if sha256(path) != row.sha256:
            raise ValueError("Scenario image checksum differs")
        score, amap = detector.run(cv2.imread(str(path)))
        np.testing.assert_allclose(score, row.score, rtol=1e-4, atol=0.002)
        crop, heat, aligned = render_frame(
            cv2.imread(str(path)), amap, threshold * 1.25
        )
        flagged, truth = score >= threshold, row.label != 0
        outcome = (
            "Correct detection"
            if flagged and truth
            else "Correct normal decision"
            if not flagged and not truth
            else "Missed labelled anomaly"
            if truth
            else "False alarm"
        )
        cases.append(
            dict(
                title=example["title"],
                source_frame_id=int(fid),
                label=int(row.label),
                source_image=example["file"],
                image_sha256=row.sha256,
                selection=example["selection"],
                score=float(score),
                reference_score=float(row.score),
                threshold=threshold,
                flag="ANOMALY" if flagged else "NORMAL",
                expected="ANOMALY" if truth else "NORMAL",
                outcome=outcome,
                crop_png=crop,
                heatmap_png=heat,
                region=anomalous_region(aligned) if flagged else None,
            )
        )
        print(example["title"], round(score, 3), outcome, flush=True)
    write_json(
        output / "scenarios.json",
        dict(
            model="PatchCore 512px / 2,400 normal training images",
            dataset="Original Corridors v1",
            threshold=threshold,
            policy="95th percentile of 2,040 normal validation scores",
            semantics="Binary anomaly decisions; no camera-quality override or temporal persistence.",
            scope="Four selected illustrations, including a miss and false alarm; not an accuracy estimate",
            source="https://zenodo.org/records/7035788",
            license="CC BY 4.0",
            attribution="Hazards&Robots, Mantegazza et al., IDSIA and collaborators",
            checkpoint_sha256=sha256(checkpoint),
            generator_sha256=sha256(Path(__file__)),
            cases=cases,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/_work/presentation"
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a fresh output directory to preserve previous evidence")
    args.output.mkdir(parents=True, exist_ok=True)
    research_scenarios(args.checkpoint, args.output)
    scientific_figures(args.output)


if __name__ == "__main__":
    main()
