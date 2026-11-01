"""
Phase 4: PatchCore (anomalib, WideResNet-50) on the raw-image subset, compared with
the CLIP nearest-neighbour method on the SAME frames.
Saves results/phase4_scores.csv, phase4_summary.csv, phase4_per_class.csv, phase4_per_env.csv
"""
import argparse
import json
import time
from importlib.metadata import version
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
METHODS = {"patchcore": "PatchCore WRN50 (anomalib)",
           "clip_600": "CLIP 1-NN, same training frames",
           "clip_full": "CLIP 1-NN, all 47157 training frames"}


def evenly_spaced(ids, k):
    ids = np.asarray(sorted(ids))
    if len(ids) <= k:
        return ids
    return ids[np.unique(np.linspace(0, len(ids) - 1, k).round().astype(int))]


def make_loader(files, batch_size, workers):
    from anomalib.data import PredictDataset
    from torch.utils.data import DataLoader

    ds = PredictDataset(path=files[0])  # builds a file list; we replace it with ours
    ds.image_filenames = list(files)
    return DataLoader(ds, batch_size=batch_size, num_workers=workers,
                      collate_fn=ds.collate_fn)


def run_patchcore(dest, train_rows, score_rows, args):
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    model = Patchcore(
        coreset_sampling_ratio=args.coreset,
        pre_trained=not args.no_pretrained,
        post_processor=False,  # keep raw scores; we calibrate our own threshold
        evaluator=False,
        visualizer=False,      # no image files written
    )
    engine = Engine(default_root_dir=str(dest / "patchcore_run"))

    train_files = [dest / p for p in train_rows.path]
    print(f"\nBuilding PatchCore memory from {len(train_files)} training images "
          f"(coreset ratio {args.coreset})...")
    t0 = time.time()
    engine.fit(model=model, train_dataloaders=make_loader(train_files, args.batch, args.workers))
    print(f"  memory built in {time.time() - t0:.0f}s")

    scores = {}
    for split in ("val", "test"):
        rows = score_rows[score_rows.split == split]
        files = [dest / p for p in rows.path]
        print(f"\nScoring {len(files)} {split} images...")
        t0 = time.time()
        preds = engine.predict(model=model, dataloaders=make_loader(files, args.batch, args.workers))
        for batch in preds:
            for path, s in zip(batch.image_path, batch.pred_score.reshape(-1).tolist()):
                scores[(split, int(Path(path).stem))] = float(s)
        print(f"  done in {time.time() - t0:.0f}s")
    return scores


def clip_scores(score_rows, memory_ids):
    train = np.load(EMB_DIR / "training_embs.npy")
    emb = {"val": np.load(EMB_DIR / "validation_embs.npy"),
           "test": np.load(EMB_DIR / "test_embs.npy")}
    out = {}
    for name, bank in (("clip_600", train[memory_ids]), ("clip_full", train)):
        nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(bank)
        for split in ("val", "test"):
            rows = score_rows[score_rows.split == split]
            d = nn.kneighbors(emb[split][rows.frame_id.values])[0][:, 0]
            for fid, s in zip(rows.frame_id.values, d):
                out[(name, split, int(fid))] = float(s)
    return out


def summarise(df, label_names, stride):
    cols = list(METHODS)
    val, test = df[df.split == "val"], df[df.split == "test"]
    base = test[test.frame_id % stride == 0]
    y = (base.label.values != 0).astype(int)
    thr = {c: float(np.percentile(val[c], 95)) for c in cols}

    rows = []
    for c in cols:
        s, flags = base[c].values, base[c].values > thr[c]
        rows.append({"method": METHODS[c], "auroc": round(roc_auc_score(y, s), 4),
                     "avg_precision": round(average_precision_score(y, s), 4),
                     "accuracy": round(accuracy_score(y, flags), 4),
                     "precision": round(precision_score(y, flags, zero_division=0), 4),
                     "recall": round(recall_score(y, flags), 4),
                     "f1": round(f1_score(y, flags, zero_division=0), 4),
                     "false_alarm_rate": round(float(flags[y == 0].mean()), 4)})
    summary = pd.DataFrame(rows)

    normals = base[base.label == 0]
    pc_rows = []
    for cid, cname in sorted(label_names.items()):
        if cid == 0:
            continue
        cls = test[test.label == cid]
        if len(cls) < 5:
            continue
        env_c = cls.env.mode().iloc[0]
        row = {"class": cname, "n_frames": len(cls), "env": env_c}
        for tag, norm in (("", normals), ("_sameenv", normals[normals.env == env_c])):
            sub = pd.concat([norm, cls])
            yy = (sub.label.values == cid).astype(int)
            for c in cols:
                row[c + tag] = round(roc_auc_score(yy, sub[c].values), 4)
        pc_rows.append(row)
    per_class = pd.DataFrame(pc_rows)

    pe_rows = []
    for env, g in base.groupby("env"):
        yy = (g.label.values != 0).astype(int)
        if yy.min() == yy.max():
            continue
        pe_rows.append({"env": env, "n": len(g),
                        **{c: round(roc_auc_score(yy, g[c].values), 4) for c in cols}})
    return summary, per_class, pd.DataFrame(pe_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--max-train", type=int, default=600)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stride", type=int, default=25, help="same value used in fetch_raw_subset")
    ap.add_argument("--smoke", action="store_true", help="tiny quick run to test the pipeline")
    ap.add_argument("--reuse", action="store_true", help="reuse PatchCore scores from results/phase4_scores.csv")
    ap.add_argument("--no-pretrained", action="store_true", help="offline testing only")
    args = ap.parse_args()

    dest = Path(args.dest)
    RESULTS_DIR.mkdir(exist_ok=True)
    man = pd.read_csv(dest / "manifest.csv")
    with open(META_DIR / "labels_mapping.txt") as f:
        label_names = {v: k for k, v in json.load(f).items()}

    n_train = 24 if args.smoke else args.max_train
    per_env = max(1, n_train // man[man.split == "train"].env.nunique())
    train_ids = sorted(int(i) for _, g in man[man.split == "train"].groupby("env")
                       for i in evenly_spaced(g.frame_id.values, per_env))
    train_rows = man[(man.split == "train") & man.frame_id.isin(train_ids)]

    score_rows = man[man.split.isin(["val", "test"])].copy()
    if args.smoke:
        keep = []
        for split, k in (("val", 16), ("test", 40)):
            g = score_rows[score_rows.split == split]
            keep.append(g.iloc[::max(1, len(g) // k)].head(k))
        score_rows = pd.concat(keep)
    score_rows = score_rows.reset_index(drop=True)
    print(f"anomalib {version('anomalib')}: {len(train_rows)} train, "
          f"{(score_rows.split == 'val').sum()} val, {(score_rows.split == 'test').sum()} test images")

    scores_path = RESULTS_DIR / "phase4_scores.csv"
    if args.reuse and scores_path.exists() and not args.smoke:
        old = pd.read_csv(scores_path)
        pc = {(r.split, int(r.frame_id)): r.patchcore for r in old.itertuples()}
        print("Reusing saved PatchCore scores.")
    else:
        pc = run_patchcore(dest, train_rows, score_rows, args)

    clip = clip_scores(score_rows, train_rows.frame_id.values)
    df = score_rows.copy()
    df["class_name"] = df.label.map(lambda c: label_names[int(c)])
    df["patchcore"] = [pc.get((r.split, int(r.frame_id)), np.nan) for r in df.itertuples()]
    for name in ("clip_600", "clip_full"):
        df[name] = [clip[(name, r.split, int(r.frame_id))] for r in df.itertuples()]
    missing = int(df.patchcore.isna().sum())
    if missing:
        print(f"WARNING: {missing} images got no PatchCore score and are dropped.")
        df = df.dropna(subset=["patchcore"])

    if args.smoke:
        t = df[df.split == "test"]
        print("\n=== SMOKE TEST: pipeline ran end to end ===")
        print(t.groupby(t.label != 0)[list(METHODS)].mean().rename(index={False: "normal", True: "hazard"}).round(4).to_string())
        print("\nNothing was saved. If you see numbers above, run again without --smoke.")
        return

    df.to_csv(scores_path, index=False)
    summary, per_class, per_env = summarise(df, label_names, args.stride)
    summary.to_csv(RESULTS_DIR / "phase4_summary.csv", index=False)
    per_class.to_csv(RESULTS_DIR / "phase4_per_class.csv", index=False)
    per_env.to_csv(RESULTS_DIR / "phase4_per_env.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== Overall (evenly spaced test frames, threshold = 95th pct of validation) ===")
    print(summary.to_string(index=False))
    print("\n=== Per hazard class: AUROC vs normal frames. '_sameenv' = normals from that "
          "class's own environment only ===")
    print(per_class.to_string(index=False))
    print("\n=== Per environment AUROC ===")
    print(per_env.to_string(index=False))
    print("\nSaved to results/: phase4_scores.csv, phase4_summary.csv, "
          "phase4_per_class.csv, phase4_per_env.csv")


if __name__ == "__main__":
    main()