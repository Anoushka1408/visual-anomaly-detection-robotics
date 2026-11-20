"""Plot paired clean/corrupted AUROC and accuracy by degradation severity."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FAMILIES = {
    "Motion blur (kernel px)": [(0,"clean"),(9,"motion_9"),(25,"motion_25")],
    "Gaussian blur (sigma px)": [(0,"clean"),(1,"gaussian_1"),(3,"gaussian_3")],
    "Brightness multiplier": [(.5,"dark_0.5"),(1,"clean"),(1.6,"bright_1.6")],
    "Occluded image area (%)": [(0,"clean"),(10,"occlusion_10"),(25,"occlusion_25")],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/temporal_robustness/comparison.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/temporal_robustness"))
    args = parser.parse_args()
    table = pd.read_csv(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    # Fixed descriptive representatives; full CSV contains all ten settings.
    for schedule in ("persistent", "burst"):
        subset = table[table.schedule.isin(["clean", schedule])]
        fig, axes = plt.subplots(2, 4, figsize=(15,7), layout="constrained")
        for column, (family, levels) in enumerate(FAMILIES.items()):
            for method, window, alpha, label in [("raw",1,1,"Raw"),("mean",5,1,"Mean 5"),
                ("median",5,1,"Median 5"),("ema",1,.2,"EMA 0.2")]:
                selected = subset[(subset.method==method)&(subset.window==window)&(subset.alpha==alpha)].set_index("condition")
                for row, metric in enumerate(("auroc","accuracy")):
                    x, y = [], []
                    for level, condition in levels:
                        if condition in selected.index:
                            x.append(level); y.append(selected.loc[condition, metric])
                    axes[row,column].plot(x,y,"o-",label=label)
                    axes[row,column].set(xlabel=family,ylabel=metric.upper(),ylim=(0,1.02))
                    axes[row,column].grid(alpha=.25)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f"{schedule.capitalize()} corruption: fixed thresholds, exploratory sequence sample")
        fig.savefig(args.output/f"{schedule}_curves.png",dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
