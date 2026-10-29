"""
Phase 3, step 4 (Contribution B): does a detector built in one environment
work in another? Memory from one environment's training frames only, tested
on every environment. Threshold from the validation frames of the memory's
own environment. Reference memories use all environments (full, and sampled
down to 15,000 frames to match the single-environment memory size).
Saves results/phase3_cross_environment.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

EMB_DIR = Path("./data/hazards_robots/embeddings/embeddings")
META_DIR = Path("./data/hazards_robots/metadata/metadata")
RESULTS_DIR = Path("./results")

SUBSAMPLE = 15000
MIN_VAL = 20


def load_envs(split):
    return pd.read_csv(META_DIR / f"{split}_set_frames_envs.csv")["env"].to_numpy()


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    print("Loading data...")
    train = np.load(EMB_DIR / "training_embs.npy")
    val = np.load(EMB_DIR / "validation_embs.npy")
    test = np.load(EMB_DIR / "test_embs.npy")
    labels = pd.read_csv(META_DIR / "test_frames_labels.csv")["label"].to_numpy()
    tr_env, va_env, te_env = load_envs("training"), load_envs("validation"), load_envs("test")

    if not (len(train) == len(tr_env) and len(val) == len(va_env)
            and len(test) == len(te_env) == len(labels)):
        print("Row counts do not match between embeddings and CSVs. Stopping.")
        return

    with open(META_DIR / "envs_mapping.txt") as f:
        env_names = {v: k for k, v in json.load(f).items()}
    y = (labels != 0).astype(int)

    banks = {}
    for e in sorted(env_names):
        banks[f"{env_names[e]} only"] = (train[tr_env == e], val[va_env == e], env_names[e])
    pick = rng.choice(len(train), size=min(SUBSAMPLE, len(train)), replace=False)
    banks[f"all envs ({len(pick)} sampled)"] = (train[pick], val, "all")
    banks["all envs (full)"] = (train, val, "all")

    rows = []
    for bname, (bank, bval, kind) in banks.items():
        if len(bank) == 0 or len(bval) < MIN_VAL:
            print(f"Skipping '{bname}': memory has {len(bank)} frames, "
                  f"validation has {len(bval)}.")
            continue
        print(f"Scoring test frames against memory '{bname}' ({len(bank)} frames)...")
        nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(bank)
        s_test = nn.kneighbors(test)[0][:, 0].astype(float)
        thr = float(np.percentile(nn.kneighbors(bval)[0][:, 0], 95))

        for e in sorted(env_names):
            m = te_env == e
            if y[m].sum() == 0 or (1 - y[m]).sum() == 0:
                continue
            flags = s_test[m] > thr
            if kind == "all":
                relation = "all envs"
            else:
                relation = "same env" if kind == env_names[e] else "other env"
            rows.append({
                "memory": bname,
                "test_env": env_names[e],
                "relation": relation,
                "memory_size": len(bank),
                "auroc": round(roc_auc_score(y[m], s_test[m]), 4),
                "accuracy": round(float((flags == y[m]).mean()), 4),
                "false_alarm_rate": round(float(flags[y[m] == 0].mean()), 4),
                "recall": round(float(flags[y[m] == 1].mean()), 4),
            })

    out = pd.DataFrame(rows)
    print("\n=== Full table ===")
    print(out.to_string(index=False))

    print("\n=== AUROC: rows = memory built from, columns = tested on ===")
    print(out.pivot(index="memory", columns="test_env", values="auroc").to_string())
    print("\n=== False alarm rate on NORMAL frames (same layout) ===")
    print(out.pivot(index="memory", columns="test_env", values="false_alarm_rate").to_string())

    out.to_csv(RESULTS_DIR / "phase3_cross_environment.csv", index=False)
    print("\nHow to read this: compare 'same env' to 'other env' rows. A big AUROC drop "
          "means the memory does not transfer. A jump in false_alarm_rate means the "
          "threshold does not transfer even when AUROC holds up. The 'sampled' all-envs "
          "row is the fair size-matched comparison.")
    print(f"\nSaved: {RESULTS_DIR / 'phase3_cross_environment.csv'}")


if __name__ == "__main__":
    main()