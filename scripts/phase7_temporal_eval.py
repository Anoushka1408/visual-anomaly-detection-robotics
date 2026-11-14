"""Descriptive PatchCore temporal comparison on complete scored sequence windows.

Uses fixed existing thresholds to isolate aggregation effects. These results are
exploratory, not independent final test estimates: thresholds used test labels.
No best setting is selected or deployed. Delay is in sampled frames; seconds are
only emitted when the caller explicitly supplies the source recording FPS.
"""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.temporal import evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, default=ROOT / "results/temporal/scores.csv")
    ap.add_argument("--output", type=Path, default=ROOT / "results/temporal/comparison.csv")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--fps", type=float, help="Verified source FPS; omitted means report frames only")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "app/config.json").read_text())
    result = evaluate(pd.read_csv(args.scores), cfg["caution"], cfg["halt"], args.step, args.fps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.round(4).to_string(index=False))
    print("Exploratory fixed-threshold comparison; windows are non-overlapping. Delays exclude missed events.")


if __name__ == "__main__":
    main()
