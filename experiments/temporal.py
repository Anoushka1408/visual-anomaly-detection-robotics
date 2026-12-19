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
        predicted = scores >= halt
        hazard = y.astype(bool)
        tp, fp, fn, tn = [
            int(a.sum())
            for a in (
                predicted & hazard,
                predicted & ~hazard,
                ~predicted & hazard,
                ~predicted & ~hazard,
            )
        ]
        halt_metrics = dict(
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            f1=2 * tp / max(2 * tp + fp + fn, 1),
            precision=tp / max(tp + fp, 1),
            recall=tp / (tp + fn) if tp + fn else np.nan,
            false_positive_rate=fp / (fp + tn) if fp + tn else np.nan,
        )

        row = dict(
            halt_f1=halt_metrics["f1"],
            halt_frame_recall=halt_metrics["recall"],
            halt_frame_false_positive_rate=halt_metrics["false_positive_rate"],
            halt_precision=halt_metrics["precision"],
            halt_tp=halt_metrics["tp"],
            halt_fp=halt_metrics["fp"],
            halt_fn=halt_metrics["fn"],
            halt_tn=halt_metrics["tn"],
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
