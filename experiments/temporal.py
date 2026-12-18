"""Fixed-threshold temporal comparison; no parameter selection on evaluation data."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from app.decisions import TemporalScorer
from experiments.metrics import simulate
from experiments.sequences import validate_sequences


def evaluate(man, caution, halt, step=3, fps=None):
    validate_sequences(man, step, require_scores=True)
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be finite and positive")
    settings = [("raw", 1, 1.0)]
    settings += [
        (method, window, 1.0) for method in ("mean", "median") for window in (3, 5, 10)
    ]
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
        row = dict(
            method=method,
            window=window,
            alpha=alpha,
            auroc=roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan,
            accuracy=accuracy_score(y, flags),
            recall=recall_score(y, flags, zero_division=0),
            false_positive_rate=float(flags[y == 0].mean())
            if (y == 0).any()
            else np.nan,
            **metrics,
        )
        if fps is not None:
            for state in ("caution", "halt"):
                row[f"median_{state}_delay_s"] = (
                    metrics[f"median_{state}_delay"] * step / fps
                )
        rows.append(row)
    return pd.DataFrame(rows)
