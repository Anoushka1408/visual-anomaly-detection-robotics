"""
Phase 3, step 3 (Contribution A): temporal smoothing of anomaly scores.
Causal (trailing) mean/median over the previous w frames, restarted when the
environment changes. Threshold recalibrated on validation for every setting.
Saves results/phase3_temporal_smoothing.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors

EMB_DIR = Path("./data/hazards_robots/embeddings/embeddings")
META_DIR = Path("./data/hazards_robots/metadata/metadata")
RESULTS_DIR = Path("./results")

WINDOWS = [1, 5, 15, 30, 60]
METHODS = ["mean", "median"]


def segment_ids(envs):
    return np.cumsum(np.r_[False, envs[1:] != envs[:-1]])


def segment_bounds(seg):
    starts = np.r_[0, np.flatnonzero(seg[1:] != seg[:-1]) + 1]
    ends = np.r_[starts[1:], len(seg)]
    return starts, ends


def smooth(scores, seg, window, method):
    if window == 1:
        return scores.copy()
    out = np.empty(len(scores), dtype=float)
    for a, b in zip(*segment_bounds(seg)):
        roll = pd.Series(scores[a:b]).rolling(window, min_periods=1)
        out[a:b] = (roll.mean() if method == "mean" else roll.median()).to_numpy()
    return out


def detection_delays(flags, is_anom, seg):
    prev_anom = np.r_[False, is_anom[:-1]]
    seg_start = np.r_[True, seg[1:] != seg[:-1]]
    starts = np.flatnonzero(is_anom & (~prev_anom | seg_start))
    next_anom = np.r_[is_anom[1:], False]
    seg_end = np.r_[seg[1:] != seg[:-1], True]
    ends = np.flatnonzero(is_anom & (~next_anom | seg_end))
    delays = []
    for s, e in zip(starts, ends):
        hits = np.flatnonzero(flags[s:e + 1])
        delays.append(int(hits[0]) if len(hits) else None)
    return delays


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    train = np.load(EMB_DIR / "training_embs.npy")
    val = np.load(EMB_DIR / "validation_embs.npy")
    test = np.load(EMB_DIR / "test_embs.npy")
    labels = pd.read_csv(META_DIR / "test_frames_labels.csv")["label"].to_numpy()
    te_env = pd.read_csv(META_DIR / "test_set_frames_envs.csv")["env"].to_numpy()
    va_env = pd.read_csv(META_DIR / "validation_set_frames_envs.csv")["env"].to_numpy()

    if not (len(test) == len(labels) == len(te_env) and len(val) == len(va_env)):
        print("Row counts do not match between embeddings and CSVs. Stopping.")
        return

    print("Scoring every frame against the normal training frames (a minute or two)...")
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(train)
    s_val = nn.kneighbors(val)[0][:, 0].astype(float)
    s_test = nn.kneighbors(test)[0][:, 0].astype(float)

    seg_te, seg_va = segment_ids(te_env), segment_ids(va_env)
    y = (labels != 0).astype(int)
    is_anom = labels != 0
    is_normal = ~is_anom

    rows = []
    for method in METHODS:
        for w in WINDOWS:
            if w == 1 and method != METHODS[0]:
                continue
            st = smooth(s_test, seg_te, w, method)
            sv = smooth(s_val, seg_va, w, method)
            thr = float(np.percentile(sv, 95))
            flags = st > thr
            delays = detection_delays(flags, is_anom, seg_te)
            detected = [d for d in delays if d is not None]
            rows.append({
                "smoothing": "none" if w == 1 else method,
                "window": w,
                "auroc": round(roc_auc_score(y, st), 4),
                "avg_precision": round(average_precision_score(y, st), 4),
                "accuracy": round(accuracy_score(y, flags), 4),
                "precision": round(precision_score(y, flags), 4),
                "recall": round(recall_score(y, flags), 4),
                "f1": round(f1_score(y, flags), 4),
                "false_alarm_rate": round(float(flags[is_normal].mean()), 4),
                "anomaly_runs": len(delays),
                "runs_detected_pct": round(100 * len(detected) / max(len(delays), 1), 1),
                "median_delay_frames": float(np.median(detected)) if detected else None,
            })

    out = pd.DataFrame(rows)
    print("\n=== Temporal smoothing results (causal, threshold recalibrated per row) ===")
    print(out.to_string(index=False))
    out.to_csv(RESULTS_DIR / "phase3_temporal_smoothing.csv", index=False)

    print("\nSanity check: the 'none' row should match Phase 2 "
          "(AUROC 0.9247, accuracy 0.8216).")
    print("How to read this: look for a window where AUROC / recall / accuracy go up "
          "while median_delay_frames stays small.")
    print(f"\nSaved: {RESULTS_DIR / 'phase3_temporal_smoothing.csv'}")


if __name__ == "__main__":
    main()