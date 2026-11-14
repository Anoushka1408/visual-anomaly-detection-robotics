"""FSM grid and window cross-fit; no deployment decisions are made here."""
import itertools
import numpy as np
import pandas as pd
from experiments.metrics import simulate
from experiments.sequences import validate_sequences

KC, KH, MM = [1, 2, 3, 5], [1, 2, 3, 5, 8], [1, 3, 5, 10]

def run_grid(windows, t1, t2):
    rows = []
    for kc, kh, m in itertools.product(KC, KH, MM):
        rows.append({"caution_frames": kc, "halt_frames": kh, "release_frames": m,
                     **simulate(windows, t1, t2, kc, kh, m)})
    return pd.DataFrame(rows)


def ranked(df):
    """Priority order: no false stops, no stop/go flicker, few needless slow-downs
    (differences under 1 percentage point count as ties), then fast reaction."""
    return df.assign(_slow=df["normal_in_caution_%"].round(0)).sort_values(
        ["false_halt_per_1000", "halt_dropouts_per_onset", "_slow", "median_halt_delay", "halt_detect"],
        ascending=[True, True, True, True, False]).drop(columns="_slow")


def choose(grid, delay_cap, max_loss):
    base = grid[(grid.caution_frames == 1) & (grid.halt_frames == 1) & (grid.release_frames == 1)].iloc[0]
    ok = grid[(grid.halt_detect >= base.halt_detect - max_loss) & (grid.median_halt_delay <= delay_cap)]
    chosen = (base if ok.empty else ranked(ok).iloc[0]).copy()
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
        raise ValueError("Cross-fitting requires at least two hazard and two normal windows")
    grid = run_grid(windows, caution, halt)
    held = []
    for test_fold in (0, 1):
        cal = [w for w, f in zip(windows, folds) if f != test_fold]
        test = [w for w, f in zip(windows, folds) if f == test_fold]
        chosen = choose(run_grid(cal, caution, halt), delay_cap, max_loss)
        params = tuple(int(chosen[c]) for c in ("caution_frames", "halt_frames", "release_frames"))
        for name, settings in (("per-frame", (1, 1, 1)), ("cross-fitted", params)):
            held.append(dict(test_fold=test_fold, rule=name,
                selection_feasible=bool(chosen.selection_feasible) if name == "cross-fitted" else None,
                caution_frames=settings[0], halt_frames=settings[1], release_frames=settings[2],
                **simulate(test, caution, halt, *settings)))
    return grid, pd.DataFrame(held)
