"""
Phase 5: how much does PatchCore degrade when the camera image gets worse?
Degradations: blur_9, blur_25 (horizontal motion blur), dark_0.5, bright_1.6
(illumination), occlusion_10%, occlusion_25% (black square at a random place).
Threshold stays the one calibrated on CLEAN validation images.
Reloads the saved checkpoint, verifies it reproduces the saved clean scores first.
Saves results/phase5_robustness.csv
"""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.phase4_bootstrap import ci, draw, members, stretch_series
from experiments.inference import make_loader

RESULTS_DIR = Path("./results")
CONDITIONS = {
    "blur_9": ("blur", 9),
    "blur_25": ("blur", 25),
    "dark_0.5": ("brightness", 0.5),
    "bright_1.6": ("brightness", 1.6),
    "occlusion_10%": ("occlusion", 0.10),
    "occlusion_25%": ("occlusion", 0.25),
}


def degrade(img, kind, level, seed):
    if kind == "blur":
        k = int(level)
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        return cv2.filter2D(img, -1, ker)
    if kind == "brightness":
        return np.clip(img.astype(np.float32) * level, 0, 255).astype(np.uint8)
    if kind == "occlusion":
        h, w = img.shape[:2]
        side = int(round((level * h * w) ** 0.5))
        rng = np.random.default_rng(seed)
        y0, x0 = rng.integers(0, h - side + 1), rng.integers(0, w - side + 1)
        out = img.copy()
        out[y0:y0 + side, x0:x0 + side] = 0
        return out
    raise ValueError(kind)


def write_degraded(rows, dest, cond):
    kind, level = CONDITIONS[cond]
    out_dir = dest / "degraded" / cond
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for r in rows.itertuples():
        target = out_dir / f"{int(r.frame_id):06d}.jpg"
        if not (target.exists() and target.stat().st_size > 0):
            img = cv2.imread(str(dest / r.path))
            cv2.imwrite(str(target), degrade(img, kind, level, int(r.frame_id)),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        files.append(target)
    return files


def score_files(engine, model, files, args, ckpt=None):
    preds = engine.predict(model=model, dataloaders=make_loader(files, args.batch, args.workers),
                           ckpt_path=ckpt)
    out = {}
    for b in preds:
        for path, s in zip(b.image_path, b.pred_score.reshape(-1).tolist()):
            out[int(Path(path).stem)] = float(s)
    return out


def metrics(y, s, thr):
    flags = s > thr
    return {"auroc": roc_auc_score(y, s), "recall": flags[y == 1].mean(),
            "false_alarm": flags[y == 0].mean(), "accuracy": (flags == y).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    dest = Path(args.dest)
    RESULTS_DIR.mkdir(exist_ok=True)
    man = pd.read_csv(dest / "manifest.csv")
    saved = pd.read_csv(RESULTS_DIR / "phase4_scores.csv")
    thr = float(np.percentile(saved[saved.split == "val"].patchcore, 95))

    test = man[man.split == "test"].merge(
        saved[saved.split == "test"][["frame_id", "patchcore"]], on="frame_id")
    sub = test[test.frame_id % args.stride == 0].reset_index(drop=True)
    conds = list(CONDITIONS)
    if args.smoke:
        sub = sub.iloc[::max(1, len(sub) // 16)].head(16).reset_index(drop=True)
        conds = ["blur_9"]
    sub["stretch"] = sub.frame_id.map(stretch_series())
    y = (sub.label.values != 0).astype(int)
    print(f"{len(sub)} test frames ({y.sum()} hazard) from {sub.stretch.nunique()} stretches; "
          f"clean threshold = {thr:.4f}")

    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    model = Patchcore(pre_trained=True, post_processor=False, evaluator=False, visualizer=False)
    engine = Engine(default_root_dir=str(dest / "patchcore_run_robust"))

    clean_files = [dest / p for p in sub.path]
    t0 = time.time()
    re = score_files(engine, model, clean_files, args, ckpt=args.ckpt)
    rescored = np.array([re[int(f)] for f in sub.frame_id])
    old = sub.patchcore.values
    max_diff = float(np.abs(rescored - old).max())
    corr = float(np.corrcoef(rescored, old)[0, 1])
    print(f"\nCheckpoint check ({time.time() - t0:.0f}s): max |new - saved| = {max_diff:.5f}, "
          f"correlation = {corr:.5f}")
    if corr < 0.99:
        print("The reloaded model does NOT reproduce the saved scores. Stopping, "
              "because every number below would be meaningless. Send me this output.")
        return
    print("Checkpoint reproduces the saved clean scores. Proceeding.")

    scores = {"clean": old}
    for cond in conds:
        t0 = time.time()
        files = write_degraded(sub, dest, cond)
        sc = score_files(engine, model, files, args)
        scores[cond] = np.array([sc[int(f)] for f in sub.frame_id])
        print(f"  {cond}: scored {len(files)} images in {time.time() - t0:.0f}s")

    if args.smoke:
        print("\n=== SMOKE TEST: pipeline ran end to end ===")
        for k, v in scores.items():
            print(f"  mean score {k:>10}: {v.mean():.4f}")
        print("Nothing saved. Run again without --smoke for the real result.")
        return

    rng = np.random.default_rng(0)
    mem = members(sub.stretch.values)
    point = {c: metrics(y, s, thr) for c, s in scores.items()}
    boot = {c: {m: [] for m in point["clean"]} for c in scores}
    for _ in range(args.boot):
        idx = draw([mem], rng)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for c, s in scores.items():
            for m, v in metrics(yy, s[idx], thr).items():
                boot[c][m].append(v)

    rows = []
    for c in scores:
        row = {"condition": c}
        for m in ("auroc", "recall", "false_alarm", "accuracy"):
            row[m] = round(point[c][m], 4)
        if c != "clean":
            for m in ("auroc", "recall", "false_alarm"):
                d = np.array(boot[c][m]) - np.array(boot["clean"][m])
                lo, hi = ci(d)
                row[f"{m}_change"] = round(point[c][m] - point["clean"][m], 4)
                row[f"{m}_change_ci"] = f"{lo:+.3f} to {hi:+.3f}"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "phase5_robustness.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== PatchCore under degraded camera conditions "
          "(threshold fixed from CLEAN validation images) ===")
    print(out[["condition", "auroc", "recall", "false_alarm", "accuracy"]].to_string(index=False))
    print("\n=== Change vs clean, 95% intervals from resampling stretches "
          "(interval excluding 0 = a real change) ===")
    print(out[out.condition != "clean"][["condition", "auroc_change", "auroc_change_ci",
          "recall_change", "recall_change_ci", "false_alarm_change",
          "false_alarm_change_ci"]].to_string(index=False))
    print("\nSaved: results/phase5_robustness.csv")


if __name__ == "__main__":
    main()