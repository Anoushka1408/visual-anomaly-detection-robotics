"""
Phase 3, step 2: do "normal" frames look different in training vs test?
Also checks whether test frames are stored in time order.
Saves results/phase3_drift_check.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

EMB_DIR = Path("./data/hazards_robots/embeddings/embeddings")
META_DIR = Path("./data/hazards_robots/metadata/metadata")
RESULTS_DIR = Path("./results")

HAZARDS_TO_SHOW = ["sawdust", "shard", "water", "door"]
MIN_FRAMES = 20
MIN_TRAIN_FOR_OWN_BANK = 500


def load_envs(split):
    return pd.read_csv(META_DIR / f"{split}_set_frames_envs.csv")["env"].to_numpy()


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    train = np.load(EMB_DIR / "training_embs.npy")
    val = np.load(EMB_DIR / "validation_embs.npy")
    test = np.load(EMB_DIR / "test_embs.npy")
    labels = pd.read_csv(META_DIR / "test_frames_labels.csv")["label"].to_numpy()
    tr_env, va_env, te_env = load_envs("training"), load_envs("validation"), load_envs("test")

    for name, a, b in [("training", train, tr_env), ("validation", val, va_env),
                       ("test", test, te_env)]:
        if len(a) != len(b):
            print(f"Length mismatch in {name}: {len(a)} embeddings vs {len(b)} env rows. Stopping.")
            return
    if len(labels) != len(test):
        print("Label count does not match test embeddings. Stopping.")
        return

    with open(META_DIR / "labels_mapping.txt") as f:
        name_to_id = json.load(f)
    with open(META_DIR / "envs_mapping.txt") as f:
        env_name_to_id = json.load(f)
    env_names = {v: k for k, v in env_name_to_id.items()}

    print("\n=== Frames per environment in each split ===")
    counts = pd.DataFrame({
        "training": pd.Series(tr_env).value_counts(),
        "validation": pd.Series(va_env).value_counts(),
        "test (normal only)": pd.Series(te_env[labels == 0]).value_counts(),
    }).fillna(0).astype(int)
    counts.index = [env_names[i] for i in counts.index]
    print(counts.to_string())

    print("\nScoring against ALL training frames (this takes a minute)...")
    nn_all = NearestNeighbors(n_neighbors=1, metric="cosine").fit(train)
    s_val = nn_all.kneighbors(val)[0][:, 0]
    s_test = nn_all.kneighbors(test)[0][:, 0]

    rows = []

    def add(env, group, bank, s):
        if len(s) == 0:
            return
        rows.append({"env": env_names[env], "group": group, "memory_bank": bank,
                     "n": len(s), "mean": s.mean(), "median": np.median(s),
                     "p95": np.percentile(s, 95)})

    for e in sorted(env_names):
        add(e, "validation (normal)", "all training", s_val[va_env == e])
        add(e, "test normal", "all training", s_test[(labels == 0) & (te_env == e)])
        add(e, "test anomalies (all)", "all training", s_test[(labels != 0) & (te_env == e)])
        for h in HAZARDS_TO_SHOW:
            m = (labels == name_to_id[h]) & (te_env == e)
            if m.sum() >= MIN_FRAMES:
                add(e, f"test hazard: {h}", "all training", s_test[m])

    print("Scoring against each environment's own training frames...")
    for e in sorted(env_names):
        bank = train[tr_env == e]
        if len(bank) < MIN_TRAIN_FOR_OWN_BANK:
            print(f"  {env_names[e]}: only {len(bank)} training frames, skipping own-bank check")
            continue
        nn_e = NearestNeighbors(n_neighbors=1, metric="cosine").fit(bank)
        add(e, "validation (normal)", "same-env training",
            nn_e.kneighbors(val[va_env == e])[0][:, 0] if (va_env == e).any() else np.array([]))
        m_norm = (labels == 0) & (te_env == e)
        add(e, "test normal", "same-env training", nn_e.kneighbors(test[m_norm])[0][:, 0])
        for h in HAZARDS_TO_SHOW:
            m = (labels == name_to_id[h]) & (te_env == e)
            if m.sum() >= MIN_FRAMES:
                add(e, f"test hazard: {h}", "same-env training", nn_e.kneighbors(test[m])[0][:, 0])

    out = pd.DataFrame(rows)
    for c in ["mean", "median", "p95"]:
        out[c] = out[c].round(4)
    print("\n=== Distance to nearest normal training frame (bigger = looks more unusual) ===")
    print(out.to_string(index=False))
    out.to_csv(RESULTS_DIR / "phase3_drift_check.csv", index=False)

    print("\nHow to read this: within one environment, compare 'validation (normal)' "
          "and 'test normal'. If test normal is clearly higher, normal frames drift "
          "between training and test. If 'test normal' is also higher than a hazard "
          "like sawdust, that explains the very low AUROC.")

    print("\n=== Are test frames stored in sequence? ===")
    n = len(labels)
    changes = int((labels[1:] != labels[:-1]).sum())
    env_changes = int((te_env[1:] != te_env[:-1]).sum())
    print(f"  {n} frames, label changes {changes} times "
          f"(average run of {n / (changes + 1):.0f} frames with the same label)")
    print(f"  environment changes {env_changes} times")
    print("  Long runs mean the frames are ordered in time, so smoothing scores "
          "over neighbouring frames makes sense. Runs of 1-2 frames would mean shuffled.")

    print(f"\nSaved: {RESULTS_DIR / 'phase3_drift_check.csv'}")


if __name__ == "__main__":
    main()