"""
Patch installer for the camera-health gate fix. Run from the project root:
    python setup_gate.py
Replaces app/quality.py, adds scripts/phase6_gate_eval.py, and adds a "Blur ratio"
row to the dashboard's camera-health card. It does not touch app/config.json.
"""
from pathlib import Path

QUALITY = r'''"""
Model-free camera-health check for the robot perception API.

PatchCore's anomaly score cannot tell a degraded camera from a real hazard (both
push the score up), so we check the image itself. Four measurements:
  blur_ratio     how much fine detail is lost when the image is blurred a little MORE.
                 A sharp image loses a lot (ratio near 0); an already-blurred one
                 barely changes (ratio near 1). Unlike raw sharpness it does not
                 depend on how textured the scene is.
  brightness     mean grey level
  dark_fraction  share of almost-black pixels (a blocked lens)
  sharpness      variance of the Laplacian (kept for display / older configs)
Thresholds are calibrated on CLEAN images by scripts/phase6_gate_eval.py and stored in
app/config.json.
"""
import cv2
import numpy as np


def quality_metrics(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    lap = float(cv2.Laplacian(small, cv2.CV_64F).var())
    lap_reblurred = float(cv2.Laplacian(cv2.GaussianBlur(small, (0, 0), 2.0), cv2.CV_64F).var())
    return {
        "sharpness": lap,
        "blur_ratio": lap_reblurred / (lap + 1e-3),
        "brightness": float(small.mean()),
        "dark_fraction": float((small < 10).mean()),
    }


def quality_flags(m, q):
    flags = []
    blurred = False
    if "blur_ratio_max" in q:
        blurred = m["blur_ratio"] > q["blur_ratio_max"]
    elif "sharpness_min" in q:  # older config
        blurred = m["sharpness"] < q["sharpness_min"]
    if blurred:
        flags.append("blurred")
    if m["brightness"] < q["brightness_min"]:
        flags.append("too dark")
    if m["brightness"] > q["brightness_max"]:
        flags.append("too bright")
    if m["dark_fraction"] > q["dark_fraction_max"]:
        flags.append("blocked or dark region")
    return flags
'''

GATE_EVAL = r'''"""
Phase 6b: calibrate and VALIDATE the camera-health gate.

Calibration images : training + validation frames (clean, all environments).
Held-out check     : clean TEST frames (never used to set thresholds) and the six
                     degraded versions made by phase5_robustness.py.
Limits are the 0.5th / 99.5th percentile of the clean calibration images, widened by
--margin of the clean range on each side.

The gate is HARMLESS if it falsely flags <= 5% of held-out clean frames. Only a harmless
gate is written to app/config.json, and only with --write. Coverage (which degradations it
catches, >= 80% of frames) is reported and stored in the config note. If the blur check
catches < 50% of blur_25 it is switched off, because it would then add false flags for
little benefit.

Usage:
    python scripts/phase6_gate_eval.py --dest C:\\hazards_raw_subset
    python scripts/phase6_gate_eval.py --dest C:\\hazards_raw_subset --write
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.quality import quality_metrics  # noqa: E402

CONFIG_PATH = ROOT / "app" / "config.json"
MAX_FALSE = 5.0
MIN_CATCH = 80.0


def measure(paths):
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            rows.append(quality_metrics(img))
    return pd.DataFrame(rows)


def make_bounds(calib, margin):
    def widen(col):
        lo, hi = np.percentile(calib[col], 0.5), np.percentile(calib[col], 99.5)
        span = hi - lo
        return lo - margin * span, hi + margin * span
    return {"blur_ratio_max": widen("blur_ratio")[1],
            "brightness_min": widen("brightness")[0],
            "brightness_max": widen("brightness")[1],
            "dark_fraction_max": max(widen("dark_fraction")[1], 0.02)}


def rule_flags(m, b):
    return pd.DataFrame({
        "blurred": m.blur_ratio > b["blur_ratio_max"],
        "too dark": m.brightness < b["brightness_min"],
        "too bright": m.brightness > b["brightness_max"],
        "dark region": m.dark_fraction > b["dark_fraction_max"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    (ROOT / "results").mkdir(exist_ok=True)
    man = pd.read_csv(dest / "manifest.csv")

    calib_paths = [dest / p for p in man[man.split.isin(["train", "val"])].path]
    calib = measure(calib_paths)
    b = make_bounds(calib, a.margin)
    print(f"Calibration: {len(calib)} clean train+val images, margin {a.margin:.0%}")
    print("Limits:", ", ".join(f"{k}={v:.3f}" for k, v in b.items()))
    print("Clean calibration range (min / median / max): " + "; ".join(
        f"{c} {calib[c].min():.2f} / {calib[c].median():.2f} / {calib[c].max():.2f}"
        for c in ("blur_ratio", "brightness", "dark_fraction")))

    clean_rows = man[(man.split == "test") & (man.frame_id % 100 == 0)]
    sets = {"clean test (held out)": [dest / p for p in clean_rows.path]}
    deg = dest / "degraded"
    if deg.exists():
        for d in sorted(deg.iterdir()):
            if d.is_dir():
                sets[d.name] = sorted(d.glob("*.jpg"))

    measured = {name: measure(paths) for name, paths in sets.items()}
    flags = {name: rule_flags(m, b) for name, m in measured.items()}

    blur_on = True
    if "blur_25" in flags and 100 * flags["blur_25"]["blurred"].mean() < 50:
        blur_on = False
        print("\nBlur check catches < 50% of blur_25: switching it OFF for this gate.")
    active = [c for c in ("blurred", "too dark", "too bright", "dark region")
              if c != "blurred" or blur_on]

    rows, any_pct, per_env = [], {}, None
    for name, f in flags.items():
        anyf = f[active].any(axis=1)
        any_pct[name] = 100 * anyf.mean()
        rows.append({"images": name, "n": len(f), "ANY flag %": round(any_pct[name], 1),
                     **{f"{c} %": round(100 * f[c].mean(), 1) for c in f.columns}})
        if name.startswith("clean") and len(f) == len(clean_rows):
            per_env = pd.DataFrame({"env": clean_rows.env.values, "flagged": anyf.values}) \
                .groupby("env").flagged.agg(["mean", "size"])
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n=== Flag rates (% of images flagged; ANY flag uses only the active checks: "
          + ", ".join(active) + ") ===")
    print(table.to_string(index=False))
    if per_env is not None:
        print("\nFalse flags on held-out clean frames, by environment:")
        print((per_env["mean"] * 100).round(1).rename("flagged %").to_frame()
              .join(per_env["size"].rename("n")).to_string())

    false_rate = any_pct["clean test (held out)"]
    harmless = false_rate <= MAX_FALSE
    caught = [k for k in any_pct if k != "clean test (held out)" and any_pct[k] >= MIN_CATCH]
    missed = [k for k in any_pct if k != "clean test (held out)" and any_pct[k] < MIN_CATCH]
    print(f"\nFalse flags on clean held-out frames: {false_rate:.1f}% (limit {MAX_FALSE:.0f}%)")
    print("Reliably caught (>= 80%): " + (", ".join(caught) or "none"))
    print("NOT reliably caught:      " + (", ".join(missed) or "none"))
    print("VERDICT: " + ("HARMLESS, usable with the coverage above" if harmless
                         else "TOO MANY FALSE FLAGS (do not rely on the gate)"))
    table.to_csv(ROOT / "results" / "phase6_gate_eval.csv", index=False)

    if a.write:
        if not harmless:
            print("Not writing config: too many false flags on clean frames.")
            return
        q = {k: float(v) for k, v in b.items()}
        if not blur_on:
            q.pop("blur_ratio_max")
        cfg = json.loads(CONFIG_PATH.read_text())
        cfg["quality"] = q
        cfg["quality_note"] = (f"Calibrated on {len(calib)} clean train+val images, margin {a.margin:.0%}. "
                               f"Held-out clean false flags {false_rate:.1f}%. "
                               f"Reliably caught: {', '.join(caught) or 'none'}. "
                               f"Not reliably caught: {', '.join(missed) or 'none'}.")
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
        print(f"Wrote new camera-health limits to {CONFIG_PATH}")


if __name__ == "__main__":
    main()
'''

Path("app/quality.py").write_text(QUALITY, encoding="utf-8")
print("wrote app/quality.py")
Path("scripts/phase6_gate_eval.py").write_text(GATE_EVAL, encoding="utf-8")
print("wrote scripts/phase6_gate_eval.py")

html_path = Path("app/static/index.html")
html = html_path.read_text(encoding="utf-8")
OLD = 'h("span", null, "Brightness"), h("span", null, q.brightness.toFixed(1)),'
NEW = ('h("span", null, "Blur ratio"), h("span", null, q.blur_ratio !== undefined ? q.blur_ratio.toFixed(2) : "n/a"),\n'
       '              ' + OLD)
if "Blur ratio" in html:
    print("dashboard already patched")
elif OLD in html:
    html_path.write_text(html.replace(OLD, NEW), encoding="utf-8")
    print("patched app/static/index.html")
else:
    print("WARNING: could not find the line to patch in app/static/index.html (dashboard unchanged)")
print("Done. Next: python scripts/phase6_gate_eval.py --dest <raw folder>")