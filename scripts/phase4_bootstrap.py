"""
Phase 4b: how much can we trust the PatchCore vs CLIP comparison?
Resamples whole recording STRETCHES (cluster bootstrap) instead of single frames.
Reads  results/phase4_scores.csv (no re-run of PatchCore needed)
Writes results/phase4_bootstrap_overall.csv, _diff.csv, _per_class.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

META_DIR = Path("./data/hazards_robots/metadata/metadata")
RESULTS_DIR = Path("./results")
METHODS = {"patchcore": "PatchCore", "clip_600": "CLIP (same 600 frames)",
           "clip_full": "CLIP (all frames)"}
COLS = list(METHODS)
MIN_STRETCHES = 3


def stretch_series():
    lab = pd.read_csv(META_DIR / "test_frames_labels.csv").sort_values("frame_id")
    env = pd.read_csv(META_DIR / "test_set_frames_envs.csv").sort_values("frame_id")
    L, E = lab.label.values, env.env.values
    change = np.r_[False, (L[1:] != L[:-1]) | (E[1:] != E[:-1])]
    return pd.Series(np.cumsum(change), index=lab.frame_id.values)


def members(stretch):
    out = {}
    for pos, s in enumerate(stretch):
        out.setdefault(s, []).append(pos)
    return [np.array(v) for v in out.values()]


def draw(groups, rng):
    parts = []
    for g in groups:
        pick = rng.integers(0, len(g), len(g))
        parts.append(np.concatenate([g[i] for i in pick]))
    return np.concatenate(parts)


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    df = pd.read_csv(RESULTS_DIR / "phase4_scores.csv")
    val, test = df[df.split == "val"], df[df.split == "test"].copy()
    thr = {c: float(np.percentile(val[c], 95)) for c in COLS}
    test["stretch"] = test.frame_id.map(stretch_series())
    base = test[test.frame_id % a.stride == 0].reset_index(drop=True)
    print(f"{len(base)} evenly spaced test frames from {base.stretch.nunique()} stretches "
          f"({(base.label != 0).sum()} hazard frames, "
          f"{base[base.label != 0].stretch.nunique()} hazard stretches)")

    y = (base.label.values != 0).astype(int)
    S = base[COLS].values
    mem_all = members(base.stretch.values)

    point = {}
    for j, c in enumerate(COLS):
        flags = S[:, j] > thr[c]
        point[c] = {"auroc": roc_auc_score(y, S[:, j]), "accuracy": (flags == y).mean(),
                    "recall": flags[y == 1].mean()}
    boots = {c: {"auroc": [], "accuracy": [], "recall": []} for c in COLS}
    for _ in range(a.boot):
        idx = draw([mem_all], rng)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for j, c in enumerate(COLS):
            s = S[idx, j]
            flags = s > thr[c]
            boots[c]["auroc"].append(roc_auc_score(yy, s))
            boots[c]["accuracy"].append((flags == yy).mean())
            boots[c]["recall"].append(flags[yy == 1].mean())

    rows = []
    for c in COLS:
        for m in ("auroc", "accuracy", "recall"):
            lo, hi = ci(boots[c][m])
            rows.append({"method": METHODS[c], "metric": m, "value": round(point[c][m], 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    overall = pd.DataFrame(rows)

    diffs = []
    for other in ("clip_600", "clip_full"):
        for m in ("auroc", "accuracy", "recall"):
            d = np.array(boots["patchcore"][m]) - np.array(boots[other][m])
            lo, hi = ci(d)
            diffs.append({"comparison": f"PatchCore minus {METHODS[other]}", "metric": m,
                          "difference": round(point["patchcore"][m] - point[other][m], 4),
                          "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                          "share_of_resamples_patchcore_better": round(float((d > 0).mean()), 3)})
    diff = pd.DataFrame(diffs)

    normals_all = base[base.label == 0]
    rows = []
    label_names = dict(zip(test.label, test.class_name))
    for cid in sorted(c for c in test.label.unique() if c != 0):
        cls = test[test.label == cid].reset_index(drop=True)
        env_c = cls.env.mode().iloc[0]
        norm = normals_all[normals_all.env == env_c].reset_index(drop=True)
        n_str = cls.stretch.nunique()
        sub = pd.concat([norm, cls], ignore_index=True)
        ys = np.r_[np.zeros(len(norm), int), np.ones(len(cls), int)]
        Ss = sub[COLS].values
        row = {"class": label_names[cid], "env": env_c, "n_frames": len(cls),
               "n_stretches": n_str}
        for j, c in enumerate(COLS):
            row[c] = round(roc_auc_score(ys, Ss[:, j]), 4)
        if n_str >= MIN_STRETCHES and norm.stretch.nunique() >= MIN_STRETCHES:
            g_norm = [np.array(g) for g in members(norm.stretch.values)]
            g_cls = [np.array(g) + len(norm) for g in members(cls.stretch.values)]
            auc = {c: [] for c in COLS}
            for _ in range(a.boot):
                idx = np.concatenate([draw([g_norm], rng), draw([g_cls], rng)])
                yy = ys[idx]
                if yy.min() == yy.max():
                    continue
                for j, c in enumerate(COLS):
                    auc[c].append(roc_auc_score(yy, Ss[idx, j]))
            for c in ("patchcore", "clip_600"):
                lo, hi = ci(auc[c])
                row[f"{c}_ci"] = f"{lo:.2f}-{hi:.2f}"
            d = np.array(auc["patchcore"]) - np.array(auc["clip_600"])
            lo, hi = ci(d)
            row["pc_minus_clip600_ci"] = f"{lo:+.2f} to {hi:+.2f}"
        else:
            for k in ("patchcore_ci", "clip_600_ci", "pc_minus_clip600_ci"):
                row[k] = f"n/a (<{MIN_STRETCHES} stretches)"
        rows.append(row)
    per_class = pd.DataFrame(rows)

    overall.to_csv(RESULTS_DIR / "phase4_bootstrap_overall.csv", index=False)
    diff.to_csv(RESULTS_DIR / "phase4_bootstrap_diff.csv", index=False)
    per_class.to_csv(RESULTS_DIR / "phase4_bootstrap_per_class.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== Overall, 95% intervals from resampling whole stretches ===")
    print(overall.to_string(index=False))
    print("\n=== PatchCore minus CLIP: is the gap real? "
          "(interval excluding 0 = gap holds up) ===")
    print(diff.to_string(index=False))
    print("\n=== Per hazard class (AUROC vs normals of the same environment) ===")
    print("n_stretches = independent recording stretches behind that class")
    print(per_class[["class", "env", "n_frames", "n_stretches", "patchcore", "patchcore_ci",
                     "clip_600", "clip_600_ci", "pc_minus_clip600_ci"]].to_string(index=False))
    print("\nSaved: results/phase4_bootstrap_overall.csv, _diff.csv, _per_class.csv")


if __name__ == "__main__":
    main()