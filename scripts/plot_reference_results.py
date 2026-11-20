"""Plot the completed MVTec reference's detection and localization robustness."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot_robustness_results import FAMILIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/mvtec_reference"))
    parser.add_argument("--categories", nargs="+", default=["bottle", "cable", "carpet"])
    args = parser.parse_args()
    for category in args.categories:
        directory = args.root / category
        status = json.loads((directory / "run.json").read_text())
        if status["status"] != "complete":
            raise ValueError(f"Incomplete reference: {category}")
        table = pd.read_csv(directory / "comparison.csv").set_index("condition")
        metrics = [("image_auroc", "Image AUROC"), ("accuracy", "Accuracy"),
                   ("pixel_auroc", "Pixel AUROC"), ("aupro", "AUPRO (FPR <= 0.3)")]
        fig, axes = plt.subplots(4, 4, figsize=(15, 11), layout="constrained")
        for col, (family, levels) in enumerate(FAMILIES.items()):
            for row, (metric, label) in enumerate(metrics):
                axes[row, col].plot([level for level, _ in levels],
                                    [table.loc[condition, metric] for _, condition in levels], "o-")
                axes[row, col].set(xlabel=family, ylabel=label, ylim=(0, 1.02))
                axes[row, col].grid(alpha=.25)
        fig.suptitle(f"MVTec {category}: fixed normal-validation threshold; 224-pixel crop localization")
        fig.savefig(directory / "robustness_curves.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
