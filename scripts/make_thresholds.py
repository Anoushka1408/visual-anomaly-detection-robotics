"""
Calibrate the Normal / Caution / Halt thresholds and the camera-health gate, and
write app/config.json for the API.

CAUTION threshold  = 95th percentile of PatchCore scores on clean VALIDATION frames
                     (no hazard labels needed).
HALT threshold     = lowest score at which at least 99% of flagged frames are real
                     hazards, tuned on half of the recording stretches and checked on
                     the other half (both directions). Maximising F1 is not used: it
                     would put the Halt threshold at or below the Caution one.
CAMERA-HEALTH GATE = thresholds from clean validation images (sharpness, brightness,
                     dark-area share). Checked on the clean test subset and on the
                     degraded images from phase5_robustness.py, if they exist.

Usage:
    python scripts/make_thresholds.py --dest C:\\hazards_raw_subset --ckpt C:\\hazards_raw_subset\\patchcore_run\\Patchcore\\v1\\weights\\lightning\\model.ckpt
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.quality import quality_flags, quality_metrics  # noqa: E402
from phase4_bootstrap import stretch_series  # noqa: E402

RESULTS_DIR = Path("./results")
CONFIG_PATH = ROOT / "app" / "config.json"


def pick_halt(s, y, theta1, min_precision, min_frames=20):
    order = np.argsort(-s)
    ss, yy = s[order], y[order]
    k = np.arange(1, len(s) + 1)
    prec = np.cumsum(yy) / k
    ok = (prec >= min_precision) & (k >= min_frames) & (ss >= theta1)
    if not ok.any():
        return float(ss[0]) + 1e-6  # nothing reaches the target: never halt
    return float(max(ss[np.flatnonzero(ok)[-1]], theta1))


def state_table(s, y, t1, t2):
    st = np.where(s >= t2, "HALT", np.where(s >= t1, "CAUTION", "NORMAL"))
    rows = []
    for name, mask in (("normal frames", y == 0), ("hazard frames", y == 1)):
        rows.append({"group": name, "n": int(mask.sum()),
                     **{k: round(float((st[mask] == k).mean()), 3)
                        for k in ("NORMAL", "CAUTION", "HALT")}})
    halted = st == "HALT"
    prec = float(y[halted].mean()) if halted.any() else float("nan")
    return pd.DataFrame(rows), prec


def measure(paths):
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            rows.append(quality_metrics(img))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--min-precision", type=float, default=0.99)
    ap.add_argument("--stride", type=int, default=25)
    a = ap.parse_args()
    dest = Path(a.dest)

    df = pd.read_csv(RESULTS_DIR / "phase4_scores.csv")
    val, test = df[df.split == "val"], df[df.split == "test"].copy()
    t1 = float(np.percentile(val.patchcore, 95))
    test["stretch"] = test.frame_id.map(stretch_series())
    base = test[test.frame_id % a.stride == 0].reset_index(drop=True)
    s, y = base.patchcore.values, (base.label.values != 0).astype(int)
    fold = (base.stretch.values % 2).astype(int)

    print(f"CAUTION threshold (95th pct of clean validation scores): {t1:.3f}")
    t2_all = pick_halt(s, y, t1, a.min_precision)
    t2_fold = {f: pick_halt(s[fold == f], y[fold == f], t1, a.min_precision) for f in (0, 1)}
    print(f"HALT threshold, precision >= {a.min_precision:.0%}: all stretches {t2_all:.3f}; "
          f"tuned on half A {t2_fold[0]:.3f}, half B {t2_fold[1]:.3f}")
    for f_cal, f_test in ((0, 1), (1, 0)):
        tab, prec = state_table(s[fold == f_test], y[fold == f_test], t1, t2_fold[f_cal])
        print(f"\nHeld-out check: tuned on half {'AB'[f_cal]}, shown for half {'AB'[f_test]} "
              f"(HALT precision {prec:.3f})")
        print(tab.to_string(index=False))
    tab, prec = state_table(s, y, t1, t2_all)
    print(f"\nDeployed thresholds on all evenly spaced test frames "
          f"(optimistic, tuned on this data; HALT precision {prec:.3f})")
    print(tab.to_string(index=False))

    # ---- camera-health gate ----
    man = pd.read_csv(dest / "manifest.csv")
    vm = measure([dest / p for p in man[man.split == "val"].path])
    q = {"sharpness_min": float(np.percentile(vm.sharpness, 1)),
         "brightness_min": float(np.percentile(vm.brightness, 1)),
         "brightness_max": float(np.percentile(vm.brightness, 99)),
         "dark_fraction_max": float(max(np.percentile(vm.dark_fraction, 99), 0.02))}
    print(f"\nCamera-health thresholds from {len(vm)} clean validation images: "
          + ", ".join(f"{k}={v:.3f}" for k, v in q.items()))

    sets = {"clean test subset": [dest / p for p in man[(man.split == "test") &
            (man.frame_id % 100 == 0)].path]}
    deg_root = dest / "degraded"
    if deg_root.exists():
        for d in sorted(deg_root.iterdir()):
            if d.is_dir():
                sets[d.name] = sorted(d.glob("*.jpg"))
    rows = []
    for name, paths in sets.items():
        m = measure(paths)
        flags = [quality_flags(r, q) for r in m.to_dict("records")]
        common = Counter(f for fl in flags for f in fl).most_common(2)
        rows.append({"images": name, "n": len(m),
                     "flagged_%": round(100 * np.mean([bool(f) for f in flags]), 1),
                     "main_flags": ", ".join(f"{k} ({v})" for k, v in common)})
    gate = pd.DataFrame(rows)
    print("\n=== Does the camera-health gate catch the degradations? ===")
    print(gate.to_string(index=False))
    gate.to_csv(RESULTS_DIR / "phase6_quality_gate.csv", index=False)

    # ---- example frames for the dashboard ----
    print("\n=== Frames to try in the dashboard ===")
    path_of = man[man.split == "test"].set_index("frame_id").path
    for cname in ("normal", "human", "box", "tape", "debris", "door", "water"):
        g = base[base.class_name == cname].head(2)
        for r in g.itertuples():
            state = "HALT" if r.patchcore >= t2_all else "CAUTION" if r.patchcore >= t1 else "NORMAL"
            print(f"  {cname:>7}  score {r.patchcore:7.2f}  {state:7}  {dest / path_of[r.frame_id]}")

    CONFIG_PATH.parent.mkdir(exist_ok=True)
    cfg = {"caution": t1, "halt": t2_all, "quality": q, "ckpt": a.ckpt,
           "min_halt_precision": a.min_precision,
           "note": "Caution = 95th pct of clean validation scores. Halt = lowest score with "
                   ">= min_halt_precision of flagged frames being real hazards."}
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    print(f"\nWrote {CONFIG_PATH}")


if __name__ == "__main__":
    main()
