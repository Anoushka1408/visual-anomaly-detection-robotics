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

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.temporal import TemporalScorer
from phase7_stream_fsm import simulate
from sequence_validation import validate_sequences


def evaluate(man, caution, halt, step=3, fps=None):
    validate_sequences(man, step, require_scores=True)
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be finite and positive")
    settings = [("raw", 1, 1.0)]
    settings += [(method, window, 1.0) for method in ("mean", "median") for window in (3, 5, 10)]
    settings += [("ema", 1, alpha) for alpha in (0.2, 0.5, 0.8)]
    rows = []
    for method, window, alpha in settings:
        windows = []
        for _, w in man.groupby("window", sort=True):
            w = w.sort_values("t").copy()
            w["score"] = TemporalScorer(method, window, alpha).run(w.score)
            windows.append(w)
        joined = pd.concat(windows)
        y = (joined.label.to_numpy() != 0).astype(int)
        scores = joined.score.to_numpy()
        flags = scores >= caution
        metrics = simulate(windows, caution, halt, 1, 1, 1)
        row = dict(method=method, window=window, alpha=alpha,
                   auroc=roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan,
                   accuracy=accuracy_score(y, flags), recall=recall_score(y, flags, zero_division=0),
                   false_positive_rate=float(flags[y == 0].mean()) if (y == 0).any() else np.nan,
                   **metrics)
        if fps is not None:
            for state in ("caution", "halt"):
                row[f"median_{state}_delay_s"] = metrics[f"median_{state}_delay"] * step / fps
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, default=ROOT / "results/phase7_seq_scores.csv")
    ap.add_argument("--output", type=Path, default=ROOT / "results/phase7_temporal.csv")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--fps", type=float, help="Verified source FPS; omitted means report frames only")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "app/config.json").read_text())
    result = evaluate(pd.read_csv(args.scores), cfg["caution"], cfg["halt"], args.step, args.fps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.round(4).to_string(index=False))
    print("Exploratory fixed-threshold comparison; windows may share frames. Delays exclude missed events.")


if __name__ == "__main__":
    main()
