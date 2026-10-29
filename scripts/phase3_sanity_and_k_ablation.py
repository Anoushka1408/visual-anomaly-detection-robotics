"""
Phase 3, step 1: two checks on the Phase 2 result.

A) Environment-confound check.
   The per-class AUROC for 'water' and 'door' came out BELOW 0.5. Before
   treating that as a real finding, test whether it is an artefact: if the
   normal test frames and the water/door frames come from different
   environments (underground / 1long / 1short), the detector may simply be
   reacting to the environment, not the hazard. So we recompute each class's
   AUROC *within each environment separately* (normal vs class, same env only).

B) k-neighbours ablation.
   Phase 2 used the single nearest neighbour (k=1). Try k = 1, 3, 5, 10
   (score = mean cosine distance to the k nearest normal training frames) and
   report overall AUROC and thresholded accuracy for each.

Saves results/phase3_env_check.csv and results/phase3_k_ablation.csv

Usage:
    python scripts/phase3_sanity_and_k_ablation.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

EMB_DIR = Path("./data/hazards_robots/embeddings/embeddings")
META_DIR = Path("./data/hazards_robots/metadata/metadata")
RESULTS_DIR = Path("./results")

KS = [1, 3, 5, 10]
FOCUS_CLASSES = ["water", "door", "misc", "sawdust", "shard", "debris"]


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    train = np.load(EMB_DIR / "training_embs.npy")
    val = np.load(EMB_DIR / "validation_embs.npy")
    test = np.load(EMB_DIR / "test_embs.npy")

    labels = pd.read_csv(META_DIR / "test_frames_labels.csv")["label"].to_numpy()
    envs_df = pd.read_csv(META_DIR / "test_set_frames_envs.csv")
    with open(META_DIR / "labels_mapping.txt") as f:
        name_to_id = json.load(f)
    with open(META_DIR / "envs_mapping.txt") as f:
        env_name_to_id = json.load(f)
    env_id_to_name = {v: k for k, v in env_name_to_id.items()}

    if not (len(labels) == len(test) == len(envs_df)):
        print(f"Length mismatch: labels={len(labels)}, embeddings={len(test)}, "
              f"envs={len(envs_df)}. Stopping rather than guess.")
        return
    envs = envs_df["env"].to_numpy()

    # ---- one neighbour search, reused for everything below ----
    kmax = max(KS)
    print(f"\nSearching {kmax} nearest normal neighbours for every test frame "
          f"(takes a minute or two)...")
    nn = NearestNeighbors(n_neighbors=kmax, metric="cosine")
    nn.fit(train)
    test_dist, _ = nn.kneighbors(test)
    val_dist, _ = nn.kneighbors(val)

    # ---- A) environment-confound check (uses k=1 scores, as in Phase 2) ----
    scores_k1 = test_dist[:, 0]

    print("\n=== A) How are normal and hazard frames spread across environments? ===")
    comp = pd.crosstab(
        pd.Series(np.where(labels == 0, "normal", "anomaly"), name="frame type"),
        pd.Series([env_id_to_name[e] for e in envs], name="env"),
    )
    print(comp.to_string())

    print("\n=== A) Per-class AUROC, overall vs. WITHIN each environment ===")
    rows = []
    for cname in FOCUS_CLASSES:
        cid = name_to_id[cname]
        overall_mask = (labels == 0) | (labels == cid)
        if (labels == cid).sum() < 2:
            continue
        row = {"class": cname, "n_frames": int((labels == cid).sum()),
               "auroc_overall": round(roc_auc_score(
                   (labels[overall_mask] == cid).astype(int),
                   scores_k1[overall_mask]), 4)}
        for eid, ename in sorted(env_id_to_name.items()):
            m = ((labels == 0) | (labels == cid)) & (envs == eid)
            n_c = int(((labels == cid) & (envs == eid)).sum())
            n_n = int(((labels == 0) & (envs == eid)).sum())
            if n_c >= 20 and n_n >= 20:
                row[f"auroc_{ename}"] = round(roc_auc_score(
                    (labels[m] == cid).astype(int), scores_k1[m]), 4)
                row[f"n_{ename}"] = n_c
            else:
                row[f"auroc_{ename}"] = None  # too few frames to trust
                row[f"n_{ename}"] = n_c
        rows.append(row)
    env_df = pd.DataFrame(rows)
    print(env_df.to_string(index=False))
    env_df.to_csv(RESULTS_DIR / "phase3_env_check.csv", index=False)
    print("\nHow to read this: if a class is below 0.5 overall but clearly above "
          "0.5 inside each environment, the Phase 2 number was an environment "
          "artefact. If it stays low inside environments too, it is a genuine "
          "weakness of the detector.")

    # ---- B) k ablation ----
    print("\n=== B) k-neighbours ablation ===")
    y = (labels != 0).astype(int)
    ab_rows = []
    for k in KS:
        s_test = test_dist[:, :k].mean(axis=1)
        s_val = val_dist[:, :k].mean(axis=1)
        thr = float(np.percentile(s_val, 95))
        acc = accuracy_score(y, (s_test > thr).astype(int))
        ab_rows.append({"k": k,
                        "auroc": round(roc_auc_score(y, s_test), 4),
                        "accuracy_at_val95_threshold": round(acc, 4)})
    ab_df = pd.DataFrame(ab_rows)
    print(ab_df.to_string(index=False))
    ab_df.to_csv(RESULTS_DIR / "phase3_k_ablation.csv", index=False)

    print(f"\nSaved: {RESULTS_DIR / 'phase3_env_check.csv'}")
    print(f"Saved: {RESULTS_DIR / 'phase3_k_ablation.csv'}")


if __name__ == "__main__":
    main()