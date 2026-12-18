"""FSM grid and window cross-fit; no deployment decisions are made here."""

import argparse
import json
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from experiments.runtime import sha256, write_csv, write_json
from experiments.metrics import simulate
from experiments.sequences import validate_sequences

KC, KH, MM = [1, 2, 3, 5], [1, 2, 3, 5, 8], [1, 3, 5, 10]


def run_grid(windows, t1, t2):
    rows = []
    for kc, kh, m in itertools.product(KC, KH, MM):
        rows.append(
            {
                "caution_frames": kc,
                "halt_frames": kh,
                "release_frames": m,
                **simulate(windows, t1, t2, kc, kh, m),
            }
        )
    return pd.DataFrame(rows)


def ranked(df):
    """Priority order: no false stops, no stop/go flicker, few needless slow-downs
    (differences under 1 percentage point count as ties), then fast reaction."""
    return (
        df.assign(_slow=df["normal_in_caution_%"].round(0))
        .sort_values(
            [
                "false_halt_per_1000",
                "halt_dropouts_per_onset",
                "_slow",
                "median_halt_delay",
                "halt_detect",
            ],
            ascending=[True, True, True, True, False],
        )
        .drop(columns="_slow")
    )


def choose(grid, delay_cap, max_loss):
    base = grid[
        (grid.caution_frames == 1)
        & (grid.halt_frames == 1)
        & (grid.release_frames == 1)
    ].iloc[0]
    ok = grid[
        (grid.halt_detect >= base.halt_detect - max_loss)
        & (grid.median_halt_delay <= delay_cap)
    ]
    chosen = (base if ok.empty else ranked(ok).iloc[0]).astype(object).copy()
    chosen["selection_feasible"] = not ok.empty
    return chosen


def evaluate_fsm(man, caution, halt, step=3, delay_cap=20, max_loss=0.10):
    validate_sequences(man, step, require_scores=True)
    if not np.isfinite(delay_cap) or delay_cap < 0 or not 0 <= max_loss <= 1:
        raise ValueError("Invalid delay cap or detection-loss tolerance")
    windows, folds = [], []
    seen = {"hazard": 0, "normal": 0}
    for _, w in man.groupby("window", sort=True):
        kind = w.kind.iloc[0]
        folds.append(seen[kind] % 2)
        seen[kind] += 1
        windows.append(w.sort_values("t").reset_index(drop=True))
    if min(seen.values()) < 2:
        raise ValueError(
            "Cross-fitting requires at least two hazard and two normal windows"
        )
    grid = run_grid(windows, caution, halt)
    held = []
    for test_fold in (0, 1):
        cal = [w for w, f in zip(windows, folds) if f != test_fold]
        test = [w for w, f in zip(windows, folds) if f == test_fold]
        chosen = choose(run_grid(cal, caution, halt), delay_cap, max_loss)
        params = tuple(
            int(chosen[c]) for c in ("caution_frames", "halt_frames", "release_frames")
        )
        for name, settings in (("per-frame", (1, 1, 1)), ("cross-fitted", params)):
            held.append(
                dict(
                    test_fold=test_fold,
                    rule=name,
                    selection_feasible=bool(chosen.selection_feasible)
                    if name == "cross-fitted"
                    else None,
                    caution_frames=settings[0],
                    halt_frames=settings[1],
                    release_frames=settings[2],
                    **simulate(test, caution, halt, *settings),
                )
            )
    return grid, pd.DataFrame(held)


def halt_f1_crossfit(man, step=3, delay_cap=20, max_loss=0.10):
    """Retrospective window cross-fit; never claim untouched recording validation."""
    from app.decisions import StreamFSM
    from experiments.calibration_policy import fit_halt_f1

    validate_sequences(man, step, require_scores=True)
    if not np.isfinite(delay_cap) or delay_cap < 0 or not 0 <= max_loss <= 1:
        raise ValueError("Invalid delay cap or detection-loss tolerance")
    windows, assignment = [], []
    seen = {"hazard": 0, "normal": 0}
    for name, window in man.groupby("window", sort=True):
        kind = window.kind.iloc[0]
        fold = seen[kind] % 2
        seen[kind] += 1
        windows.append(window.sort_values("t").reset_index(drop=True))
        assignment.append(dict(window=name, kind=kind, test_fold=fold))
    if min(seen.values()) < 2:
        raise ValueError("Need at least two hazard and two normal windows")
    results, predictions, calibration = [], [], []
    for fold in (0, 1):
        cal = [w for w, a in zip(windows, assignment) if a["test_fold"] != fold]
        test = [w for w, a in zip(windows, assignment) if a["test_fold"] == fold]
        joined = pd.concat(cal)
        caution = float(np.percentile(joined.loc[joined.label == 0, "score"], 95))
        fitted = fit_halt_f1(joined.score, (joined.label != 0).astype(int), caution)
        halt = fitted["halt"]
        selected = choose(run_grid(cal, caution, halt), delay_cap, max_loss)
        settings = tuple(
            int(selected[c])
            for c in ("caution_frames", "halt_frames", "release_frames")
        )
        calibration.append(
            dict(
                test_fold=fold,
                **fitted,
                calibration_windows=[str(w.window.iloc[0]) for w in cal],
                evaluation_windows=[str(w.window.iloc[0]) for w in test],
                caution_frames=settings[0],
                halt_frames=settings[1],
                release_frames=settings[2],
                selection_feasible=bool(selected.selection_feasible),
            )
        )
        for rule, params in [
            ("calibrated_threshold", (1, 1, 1)),
            ("calibrated_fsm", settings),
        ]:
            parts = []
            for w in test:
                states = StreamFSM(caution, halt, *params).run(w.score)
                part = w[["window", "t", "frame_id", "label", "score"]].copy()
                part["state"] = states
                part["test_fold"], part["rule"] = fold, rule
                parts.append(part)
            predicted = pd.concat(parts)
            y = predicted.label.to_numpy() != 0
            flags = predicted.state.to_numpy() == "HALT"
            tp, fp = int((flags & y).sum()), int((flags & ~y).sum())
            fn, tn = int((~flags & y).sum()), int((~flags & ~y).sum())
            results.append(
                dict(
                    test_fold=fold,
                    rule=rule,
                    caution=caution,
                    halt=halt,
                    caution_frames=params[0],
                    halt_frames=params[1],
                    release_frames=params[2],
                    halt_f1=2 * tp / (2 * tp + fp + fn),
                    halt_precision=tp / (tp + fp) if tp + fp else 0.0,
                    halt_recall=tp / (tp + fn),
                    frame_false_positive_rate=fp / (fp + tn),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=tn,
                    frames=len(predicted),
                    **simulate(test, caution, halt, *params),
                )
            )
            predictions.extend(parts)
    return (
        pd.DataFrame(results),
        pd.concat(predictions, ignore_index=True),
        calibration,
        pd.DataFrame(assignment),
    )


ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--scores",
        type=Path,
        default=ROOT / "results/_work/restored/temporal/scores.csv",
    )
    ap.add_argument("--output", type=Path, default=ROOT / "results/_work/fsm")
    ap.add_argument("--config", type=Path, default=ROOT / "app/config.json")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--delay-cap-frames", type=float, default=20)
    ap.add_argument("--max-detect-loss", type=float, default=0.10)
    ap.add_argument(
        "--halt-f1",
        action="store_true",
        help="Retrospective two-fold HALT-F1 calibration; no deployment or independent-validation claim",
    )
    a = ap.parse_args()
    if a.halt_f1:
        if a.output.exists():
            ap.error("HALT-F1 study requires a fresh output directory")
        protocol = {
            "scores_sha256": sha256(a.scores),
            "implementation_sha256": sha256(Path(__file__)),
            "step": a.step,
            "delay_cap_frames": a.delay_cap_frames,
            "max_detect_loss": a.max_detect_loss,
            "assignment": "Sort window names; alternate fold within normal/hazard kind",
            "caution": "95th percentile of calibration-group normal frame scores",
            "halt": "Maximise frame-level HALT F1 on calibration group, strictly above Caution; highest threshold breaks ties",
            "persistence": "Existing 80-setting grid, selected on calibration group only",
            "scope": "Retrospective cross-fit of previously exposed disjoint windows; original recording boundaries unverified",
            "independent_validation": False,
            "deployment_ready": False,
        }
        write_json(a.output / "protocol.json", protocol)
        results, predictions, calibration, assignment = halt_f1_crossfit(
            pd.read_csv(a.scores), a.step, a.delay_cap_frames, a.max_detect_loss
        )
        write_csv(a.output / "comparison.csv", results)
        write_csv(a.output / "predictions.csv", predictions)
        write_csv(a.output / "folds.csv", assignment)
        write_json(a.output / "calibration.json", calibration)
        write_json(
            a.output / "run.json",
            {
                "status": "retrospective_complete",
                "protocol_sha256": sha256(a.output / "protocol.json"),
                "independent_validation": False,
                "deployment_ready": False,
            },
        )
        print(results.round(4).to_string(index=False))
        return
    cfg = json.loads(a.config.read_text())
    grid, crossfit = evaluate_fsm(
        pd.read_csv(a.scores),
        cfg["caution"],
        cfg["halt"],
        a.step,
        a.delay_cap_frames,
        a.max_detect_loss,
    )
    write_csv(a.output / "fsm_grid.csv", grid)
    write_csv(a.output / "fsm_crossfit.csv", crossfit)
    write_json(
        a.output / "fsm_run.json",
        {
            "scores_sha256": sha256(a.scores),
            "config_sha256": sha256(a.config),
            "step": a.step,
            "delay_cap_frames": a.delay_cap_frames,
            "max_detect_loss": a.max_detect_loss,
            "delay_unit": "sampled frames",
            "scope": "Exploratory window cross-fit; thresholds are not independently calibrated.",
        },
    )
    print(crossfit.round(4).to_string(index=False))
    print("Saved exploratory FSM comparison; deployment configuration unchanged.")


if __name__ == "__main__":
    main()
