"""Evaluate FSM persistence from saved scores; never rescore images or deploy settings.

First run python -m experiments.run_temporal --dest <raw-data>.
The window-level cross-fit is exploratory: existing thresholds used test labels.
"""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.artifacts import sha256, write_csv, write_json
from experiments.fsm import evaluate_fsm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, default=ROOT / "results/temporal/scores.csv")
    ap.add_argument("--output", type=Path, default=ROOT / "results/temporal")
    ap.add_argument("--config", type=Path, default=ROOT / "app/config.json")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--delay-cap-frames", type=float, default=20)
    ap.add_argument("--max-detect-loss", type=float, default=0.10)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    grid, crossfit = evaluate_fsm(pd.read_csv(a.scores), cfg["caution"], cfg["halt"],
        a.step, a.delay_cap_frames, a.max_detect_loss)
    write_csv(a.output / "fsm_grid.csv", grid)
    write_csv(a.output / "fsm_crossfit.csv", crossfit)
    write_json(a.output / "fsm_run.json", {
        "scores_sha256": sha256(a.scores), "config_sha256": sha256(a.config),
        "step": a.step, "delay_cap_frames": a.delay_cap_frames,
        "max_detect_loss": a.max_detect_loss, "delay_unit": "sampled frames",
        "scope": "Exploratory window cross-fit; thresholds are not independently calibrated.",
    })
    print(crossfit.round(4).to_string(index=False))
    print("Saved exploratory FSM comparison; deployment configuration unchanged.")


if __name__ == "__main__":
    main()
