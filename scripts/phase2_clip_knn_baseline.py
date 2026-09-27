"""
Phase 2, first real result: a nearest-neighbour anomaly detector (the same
core idea as PatchCore -- "how far is this from anything I've seen before
that's normal?") using the Hazards&Robots dataset's own pre-computed CLIP
embeddings, which you already have downloaded in embeddings.zip. No raw
image download needed for this first pass.

What this does:
  1. Loads training_embs.npy (embeddings of training-set frames -- normal only)
  2. Loads test_embs.npy (embeddings of test-set frames -- mixed normal/anomaly)
     and test_frames_labels.csv (the ground-truth label per test frame)
  3. For each test embedding, finds its nearest-neighbour distance to the
     training (normal) embeddings -- larger distance = more anomalous
  4. Computes image-level AUROC against the ground-truth labels, so you can
     directly compare against the dataset's published autoencoder baseline
     (~80-84% accuracy)

Usage:
    python scripts/phase2_clip_knn_baseline.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

EMB_DIR = Path("./data/hazards_robots/embeddings/embeddings")
META_DIR = Path("./data/hazards_robots/metadata/metadata")


def load_embeddings(name: str) -> np.ndarray:
    path = EMB_DIR / f"{name}.npy"
    arr = np.load(path)
    print(f"  Loaded {path.name}: shape {arr.shape}, dtype {arr.dtype}")
    return arr


def main():
    print("Loading embeddings...")
    train_embs = load_embeddings("training_embs")   # normal-only
    test_embs = load_embeddings("test_embs")          # mixed normal/anomaly

    print("\nLoading test labels...")
    labels_df = pd.read_csv(META_DIR / "test_frames_labels.csv")
    print(f"  Loaded {len(labels_df)} labelled rows")
    print(f"  Label distribution:\n{labels_df['label'].value_counts().sort_index()}")

    if len(labels_df) != len(test_embs):
        print(f"\n  WARNING: {len(labels_df)} label rows vs {len(test_embs)} test "
              f"embeddings -- these should match. Stopping so we can check why "
              f"rather than silently computing a wrong result.")
        return

    # Ground truth: 0 = normal, anything else = anomalous (per labels_mapping.txt)
    y_true = (labels_df["label"].to_numpy() != 0).astype(int)
    print(f"\n  {y_true.sum()} anomalous frames, {(y_true == 0).sum()} normal frames in test set")

    print("\nBuilding nearest-neighbour index on normal (training) embeddings...")
    # cosine distance tends to work better than Euclidean for CLIP embeddings,
    # since CLIP embeddings are typically compared by direction, not magnitude
    nn = NearestNeighbors(n_neighbors=1, metric="cosine")
    nn.fit(train_embs)

    print("Scoring test embeddings by distance to nearest normal neighbour...")
    distances, _ = nn.kneighbors(test_embs)
    anomaly_scores = distances[:, 0]   # bigger distance = more anomalous

    auroc = roc_auc_score(y_true, anomaly_scores)

    print("\n=== Phase 2 first result ===")
    print(f"Image-level AUROC (CLIP-embedding 1-NN): {auroc:.4f}")
    print(f"Published Hazards&Robots autoencoder baseline: ~0.80-0.84 (accuracy, not AUROC -- "
          f"not a perfectly apples-to-apples number, but a useful first sanity comparison)")
    print("\nThis is a first, simple baseline -- not the full PatchCore-on-WideResNet-50 "
          "pipeline from the proposal yet. Next step once this works: try k>1 neighbours, "
          "then move to the full anomalib Folder datamodule once you've downloaded the raw "
          "test_set images.")


if __name__ == "__main__":
    main()