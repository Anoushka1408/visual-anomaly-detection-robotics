"""Combine completed transfer runs only when both used the identical manifest."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.artifacts import sha256, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/scenario_comparison"))
    args = parser.parse_args()
    tables, hashes, inputs = [], [], {}
    for folder, method in [("scenario_transfer", "PatchCore WRN50"),
                           ("scenario_transfer_clip", "CLIP global 1-NN")]:
        directory = args.root / folder
        status = json.loads((directory / "run.json").read_text())
        identity = json.loads((directory / "identity.json").read_text())
        if status["status"] != "complete":
            raise ValueError(f"Transfer run is incomplete: {folder}")
        hashes.append(identity["manifest_sha256"])
        scores = pd.read_csv(directory / "scores.csv")
        inputs[method] = scores[["frame_id", "scenario", "split", "label", "sha256"]].sort_values("frame_id").reset_index(drop=True)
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
        for axis, metric, label in zip(axes, ["auroc", "false_positive_rate"],
                                       ["Image AUROC", "Normal-frame false-positive rate"]):
            axis.bar(np.arange(3) + (index - .5) * .36, selected[metric], .36, label=method)
            axis.set(xticks=np.arange(3), xticklabels=scenarios, ylabel=label, ylim=(0, 1.05))
    axes[0].legend(fontsize=8)
    fig.suptitle("Original scenarios: source-only memory and threshold; sampled test frames")
    fig.savefig(args.output / "comparison.png", dpi=180)
    plt.close(fig)
    write_json(args.output / "run.json", {
        "status": "complete", "manifest_sha256": hashes[0],
        "comparison_sha256": sha256(args.output / "comparison.csv"),
        "scope": "Matched sampled frames; methods differ in feature granularity and memory construction. No recording-level independence claim."})
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()
