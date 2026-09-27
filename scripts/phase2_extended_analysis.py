"""
Phase 2, extended analysis: builds on phase2_clip_knn_baseline.py's overall
AUROC result with:
  1. Per-anomaly-class AUROC (how well does the detector catch "box" frames
     specifically vs "human" frames vs "water" frames, etc.) -- useful because
     an overall AUROC of 0.92 could be hiding very different performance on
     different hazard types, which matters for the eventual FSM/robot-behaviour
     decision (a missed "human" detection is worse than a missed "tape" one).
  2. A calibrated detection threshold, using the *validation* set (which is
     all normal frames, exactly what it's meant for) rather than picking an
     arbitrary cutoff -- this is the same idea as the FSM threshold
     calibration in the project proposal, just the first, simplest version.
  3. Saves everything to results/phase2_results.json and
     results/phase2_per_class_auroc.csv so these numbers are reproducible and
     ready to drop straight into your report later.

Usage:
    python scripts/phase2_extended_analysis.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

EMB_DIR = Path("./data/hazards_robots/embeddings/embeddings")
META_DIR = Path("./data/hazards_robots/metadata/metadata")
RESULTS_DIR = Path("./results")


def load_embeddings(name: str) -> np.ndarray:
    arr = np.load(EMB_DIR / f"{name}.npy")
    print(f"  Loaded {name}.npy: shape {arr.shape}, dtype {arr.dtype}")
    return arr


def load_label_mapping() -> dict:
    with open(META_DIR / "labels_mapping.txt") as f:
        # inverted: id -> name, since that's what we'll look up by
        raw = json.loads(f.read())
        return {v: k for k, v in raw.items()}


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading embeddings...")
    train_embs = load_embeddings("training_embs")     # normal-only
    val_embs = load_embeddings("validation_embs")      # normal-only
    test_embs = load_embeddings("test_embs")            # mixed

    print("\nLoading labels and label-name mapping...")
    labels_df = pd.read_csv(META_DIR / "test_frames_labels.csv")
    id_to_name = load_label_mapping()
    print(f"  {len(id_to_name)} label classes: {id_to_name}")

    y_true_all = (labels_df["label"].to_numpy() != 0).astype(int)

    print("\nBuilding nearest-neighbour index on normal (training) embeddings...")
    nn = NearestNeighbors(n_neighbors=1, metric="cosine")
    nn.fit(train_embs)

    # --- Overall scores on the full test set ---
    print("Scoring full test set...")
    test_distances, _ = nn.kneighbors(test_embs)
    test_scores = test_distances[:, 0]

    overall_auroc = roc_auc_score(y_true_all, test_scores)
    overall_ap = average_precision_score(y_true_all, test_scores)
    print(f"  Overall AUROC: {overall_auroc:.4f}")
    print(f"  Overall Average Precision: {overall_ap:.4f}")

    # --- Calibrate a detection threshold using the VALIDATION set (normal-only) ---
    # Idea: the threshold is set so that only a small, chosen fraction of
    # genuinely normal frames would be (wrongly) flagged -- e.g. the 95th
    # percentile of normal-frame distances. This mirrors how the FSM's
    # Caution/Halt thresholds would later be calibrated on validation data,
    # not on the test set (calibrating on test data would leak information
    # and make the reported numbers optimistic).
    print("\nCalibrating threshold on validation set (normal-only)...")
    val_distances, _ = nn.kneighbors(val_embs)
    val_scores = val_distances[:, 0]
    threshold = float(np.percentile(val_scores, 95))
    print(f"  Threshold (95th percentile of validation normal scores): {threshold:.4f}")

    y_pred_all = (test_scores > threshold).astype(int)
    thresholded_metrics = {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true_all, y_pred_all)),
        "precision": float(precision_score(y_true_all, y_pred_all)),
        "recall": float(recall_score(y_true_all, y_pred_all)),
        "f1": float(f1_score(y_true_all, y_pred_all)),
    }
    print(f"  At this threshold -- accuracy: {thresholded_metrics['accuracy']:.4f}, "
          f"precision: {thresholded_metrics['precision']:.4f}, "
          f"recall: {thresholded_metrics['recall']:.4f}, "
          f"F1: {thresholded_metrics['f1']:.4f}")
    print("  (accuracy here is now directly comparable to the published "
          "~0.80-0.84 baseline, unlike the raw AUROC)")

    # --- Per-class AUROC: normal vs each anomaly class in isolation ---
    print("\nComputing per-anomaly-class AUROC (each class vs normal only)...")
    per_class_rows = []
    labels_arr = labels_df["label"].to_numpy()
    normal_mask = labels_arr == 0

    for class_id, class_name in sorted(id_to_name.items()):
        if class_id == 0:
            continue  # skip "normal" itself
        class_mask = labels_arr == class_id
        n_class = class_mask.sum()
        if n_class < 2:
            print(f"  Skipping '{class_name}' (only {n_class} frames, too few for AUROC)")
            continue

        subset_mask = normal_mask | class_mask
        y_subset = (labels_arr[subset_mask] == class_id).astype(int)
        scores_subset = test_scores[subset_mask]

        auroc = roc_auc_score(y_subset, scores_subset)
        per_class_rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "n_frames": int(n_class),
            "auroc_vs_normal": round(float(auroc), 4),
        })

    per_class_df = pd.DataFrame(per_class_rows).sort_values("auroc_vs_normal")
    print("\nPer-class AUROC (lowest = hardest to detect, sorted ascending):")
    print(per_class_df.to_string(index=False))

    # --- Save everything ---
    results = {
        "method": "CLIP embedding, 1-nearest-neighbour (cosine distance) to normal training embeddings",
        "n_train": int(len(train_embs)),
        "n_val": int(len(val_embs)),
        "n_test": int(len(test_embs)),
        "overall_auroc": round(float(overall_auroc), 4),
        "overall_average_precision": round(float(overall_ap), 4),
        "thresholded_metrics": thresholded_metrics,
        "published_baseline_note": "Dataset's own autoencoder baseline: ~0.80-0.84 accuracy (Mantegazza et al.)",
    }
    with open(RESULTS_DIR / "phase2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    per_class_df.to_csv(RESULTS_DIR / "phase2_per_class_auroc.csv", index=False)

    print(f"\nSaved: {RESULTS_DIR / 'phase2_results.json'}")
    print(f"Saved: {RESULTS_DIR / 'phase2_per_class_auroc.csv'}")


if __name__ == "__main__":
    main()