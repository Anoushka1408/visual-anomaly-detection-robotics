"""
Patch installer #2. Run from the project root:   python setup_gate2.py
Replaces scripts/phase6_gate_eval.py with the cross-fitted version and fixes the
overlapping caution/halt labels on the dashboard gauge. Does not touch app/config.json.
"""
from pathlib import Path

GATE_EVAL = r'''"""
Phase 6b: calibrate and VALIDATE the camera-health gate, with cross-fitting.

Problem found earlier: limits set on train+val frames falsely flagged ~16% of clean TEST
frames, because test recordings differ from the calibration recordings.
Fix: clean images for calibration = train + val + HALF of the clean test recordings
(split by recording stretch); the other half is held out; then the halves swap. Every
frame is therefore judged by limits that never saw its own recording, and the pooled
flag rates are honest. (Camera health does not depend on whether a hazard is in view, so
all test frames count as clean camera images here.)

Limits = 0.5th / 99.5th percentile of the clean calibration images, widened by a margin
(fraction of the clean range) on each side. By default the margin is picked from
{0, 0.1, 0.25, 0.5, 1.0}: the smallest one whose pooled held-out false-flag rate is <= 5%.
That choice uses the held-out results (one parameter, five values), which is a small
optimism worth mentioning in the report.

The gate is HARMLESS if the pooled held-out false-flag rate is <= 5%. Only a harmless
gate is written to app/config.json, and only with --write. The blur check is switched
off if it catches < 50% of blur_25. Coverage (>= 80% of frames flagged) is reported.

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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.quality import quality_metrics  # noqa: E402
from phase4_bootstrap import stretch_series  # noqa: E402

CONFIG_PATH = ROOT / "app" / "config.json"
MAX_FALSE = 5.0
MIN_CATCH = 80.0
GRID = [0.0, 0.1, 0.25, 0.5, 1.0]
RULES = ["blurred", "too dark", "too bright", "dark region"]


def measure(paths):
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise SystemExit(f"Could not read image: {p}")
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
        "dark region": m.dark_fraction > b["dark_fraction_max"]}).reset_index(drop=True)


def crossfit(sets, calib_base, clean, fold, margin):
    """Pooled held-out rule flags for every image set."""
    out = {name: pd.DataFrame(False, index=range(len(m)), columns=RULES) for name, m in sets.items()}
    for f in (0, 1):
        b = make_bounds(pd.concat([calib_base, clean[fold != f]]), margin)
        idx = np.flatnonzero(fold == f)
        for name, m in sets.items():
            out[name].iloc[idx] = rule_flags(m.iloc[idx], b).values
    return out


def summarise(flags):
    blur_on = True
    if "blur_25" in flags and 100 * flags["blur_25"]["blurred"].mean() < 50:
        blur_on = False
    active = [r for r in RULES if r != "blurred" or blur_on]
    pct = {name: 100 * f[active].any(axis=1).mean() for name, f in flags.items()}
    return blur_on, active, pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--margin", type=float, default=None, help="force a margin instead of auto-picking")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    (ROOT / "results").mkdir(exist_ok=True)
    man = pd.read_csv(dest / "manifest.csv")

    print("Measuring clean calibration images (train + val)...")
    calib_base = measure([dest / p for p in man[man.split.isin(["train", "val"])].path])
    clean_rows = man[(man.split == "test") & (man.frame_id % 100 == 0)].reset_index(drop=True)
    print(f"Measuring {len(clean_rows)} clean test frames and their degraded versions...")
    clean = measure([dest / p for p in clean_rows.path])
    fold = (clean_rows.frame_id.map(stretch_series()).values % 2).astype(int)
    sets = {"clean test (held out)": clean}
    deg = dest / "degraded"
    if deg.exists():
        for d in sorted(deg.iterdir()):
            if d.is_dir():
                sets[d.name] = measure([d / f"{int(fid):06d}.jpg" for fid in clean_rows.frame_id])

    # reference: what happened before (calibrated on train+val only)
    ref_b = make_bounds(calib_base, 0.10)
    ref = 100 * rule_flags(clean, ref_b).any(axis=1).mean()
    print(f"\nReference: limits from train+val only (margin 10%) falsely flag {ref:.1f}% of clean test frames.")

    print("\n=== Margin sweep (pooled held-out results; each frame judged by limits that never saw its recording) ===")
    sweep, results = [], {}
    for mg in GRID:
        fl = crossfit(sets, calib_base, clean, fold, mg)
        blur_on, active, pct = summarise(fl)
        results[mg] = (fl, blur_on, active, pct)
        sweep.append({"margin": mg, "blur check": "on" if blur_on else "off",
                      "false flags %": round(pct["clean test (held out)"], 1),
                      **{k: round(v) for k, v in pct.items() if k != "clean test (held out)"}})
    print(pd.DataFrame(sweep).to_string(index=False))

    if a.margin is not None:
        chosen = a.margin if a.margin in results else None
        if chosen is None:
            fl = crossfit(sets, calib_base, clean, fold, a.margin)
            results[a.margin] = (fl, *summarise(fl))
            chosen = a.margin
    else:
        ok = [mg for mg in GRID if results[mg][3]["clean test (held out)"] <= MAX_FALSE]
        chosen = ok[0] if ok else min(GRID, key=lambda mg: results[mg][3]["clean test (held out)"])
    flags, blur_on, active, any_pct = results[chosen]
    print(f"\nChosen margin: {chosen}  (active checks: {', '.join(active)})")

    rows = []
    for name, f in flags.items():
        rows.append({"images": name, "n": len(f), "ANY flag %": round(any_pct[name], 1),
                     **{f"{c} %": round(100 * f[c].mean(), 1) for c in RULES}})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n=== Pooled held-out flag rates (ANY uses only the active checks) ===")
    print(table.to_string(index=False))
    env_flag = pd.DataFrame({"env": clean_rows.env.values,
                             "flagged": flags["clean test (held out)"][active].any(axis=1).values})
    print("\nFalse flags on clean test frames, by environment:")
    print((env_flag.groupby("env").flagged.mean() * 100).round(1).rename("flagged %").to_frame()
          .join(env_flag.groupby("env").size().rename("n")).to_string())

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
        final = make_bounds(pd.concat([calib_base, clean]), chosen)
        q = {k: float(v) for k, v in final.items()}
        if not blur_on:
            q.pop("blur_ratio_max")
        cfg = json.loads(CONFIG_PATH.read_text())
        cfg["quality"] = q
        cfg["quality_note"] = (f"Cross-fitted calibration on train+val+test recordings, margin {chosen}. "
                               f"Pooled held-out clean false flags {false_rate:.1f}%. "
                               f"Reliably caught: {', '.join(caught) or 'none'}. "
                               f"Not reliably caught: {', '.join(missed) or 'none'}.")
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
        print(f"Wrote new camera-health limits to {CONFIG_PATH}")


if __name__ == "__main__":
    main()
'''

Path("scripts/phase6_gate_eval.py").write_text(GATE_EVAL, encoding="utf-8")
print("wrote scripts/phase6_gate_eval.py")

html_path = Path("app/static/index.html")
html = html_path.read_text(encoding="utf-8")
changed = False
OLD1 = 'h("span", { className: "lab" }, "halt " + r.thresholds.halt.toFixed(1))'
NEW1 = 'h("span", { className: "lab", style: { top: "auto", bottom: "-22px" } }, "halt " + r.thresholds.halt.toFixed(1))'
OLD2 = "margin:26px 0 8px;"
NEW2 = "margin:26px 0 30px;"
if OLD1 in html:
    html = html.replace(OLD1, NEW1); changed = True
if OLD2 in html:
    html = html.replace(OLD2, NEW2); changed = True
if changed:
    html_path.write_text(html, encoding="utf-8")
    print("patched gauge labels in app/static/index.html")
elif NEW1 in html:
    print("gauge labels already patched")
else:
    print("WARNING: could not find the gauge code to patch (dashboard unchanged)")
print("Done. Next: python scripts/phase6_gate_eval.py --dest <raw folder> --write")