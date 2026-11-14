"""Plot the saved temporal comparison without rerunning model inference."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("results/temporal/comparison.csv"))
    ap.add_argument("--output", type=Path, default=Path("results/temporal/comparison.png"))
    a = ap.parse_args()
    table = pd.read_csv(a.input)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    colors = {"raw": "#222222", "mean": "#0072B2", "median": "#CC79A7", "ema": "#D55E00"}
    markers = {"raw": "*", "mean": "o", "median": "s", "ema": "^"}
    for method, group in table.groupby("method", sort=False):
        for ax, x, y in (
            (axes[0], group.false_positive_rate * 100, group.recall * 100),
            (axes[1], group.false_halt_per_1000, group.median_halt_delay),
        ):
            ax.scatter(x, y, label=method.upper(), edgecolors=colors[method],
                       facecolors="none" if method == "mean" else colors[method],
                       marker=markers[method], s=100 if method in ("raw", "mean") else 55)
        for row in group.itertuples():
            label = "raw" if method == "raw" else (f"a={row.alpha:g}" if method == "ema" else f"w={row.window}")
            axes[0].annotate(label, (row.false_positive_rate * 100, row.recall * 100),
                             xytext=(5, -12) if method == "ema" else (5, 5),
                             textcoords="offset points", fontsize=8)
            axes[1].annotate(label, (row.false_halt_per_1000, row.median_halt_delay),
                             xytext=(-38, 5) if method == "mean" else (5, 5),
                             textcoords="offset points", fontsize=8)
    axes[0].set(xlabel="Normal-frame false positives (%)", ylabel="Hazard-frame recall (%)",
                title="Caution threshold: frame detection")
    axes[1].set(xlabel="False Halt episodes / 1,000 normal frames",
                ylabel="Median Halt delay (sampled frames)",
                title="Halt threshold: false stops and delay")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.margins(0.20)
        ax.legend(loc="best", fontsize=8)
    events = int(table.onsets.iloc[0])
    fig.suptitle(f"PatchCore temporal comparison: {events} hazard onsets\n"
                 "Exploratory fixed thresholds; delay excludes missed events", fontsize=12)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=180)
    plt.close(fig)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
