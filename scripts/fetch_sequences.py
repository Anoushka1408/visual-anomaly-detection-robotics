"""
Download windows of CONSECUTIVE test frames (every --step-th frame) for the streaming
state machine experiment:
  hazard windows : --pre frames of normal driving, then the hazard onset, then --post frames
                   (the preceding normal stretch must be in the same environment)
  normal windows : normal driving only, used to count false Halts
Frames are read straight from the test zip on Zenodo (resumable, like fetch_raw_subset.py).

Usage:
    python scripts/fetch_sequences.py --dest C:\\hazards_raw_subset --plan-only
    python scripts/fetch_sequences.py --dest C:\\hazards_raw_subset
Writes <dest>/seq/*.jpg and <dest>/seq_manifest.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_raw_subset import TEST_URL, fetch_from_zip  # noqa: E402


def run_bounds(L, E):
    change = np.r_[True, (L[1:] != L[:-1]) | (E[1:] != E[:-1])]
    starts = np.flatnonzero(change)
    return starts, np.r_[starts[1:], len(L)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--meta-dir", default="./data/hazards_robots/metadata/metadata")
    ap.add_argument("--source", default=TEST_URL)
    ap.add_argument("--windows", type=int, default=10, help="hazard-onset windows")
    ap.add_argument("--normal-windows", type=int, default=12)
    ap.add_argument("--pre", type=int, default=150, help="frames before the onset")
    ap.add_argument("--post", type=int, default=300, help="frames from the onset onwards")
    ap.add_argument("--min-hazard", type=int, default=100)
    ap.add_argument("--step", type=int, default=3, help="keep every step-th frame")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    if a.pre % a.step:
        sys.exit("--pre must be a multiple of --step")
    meta, dest = Path(a.meta_dir), Path(a.dest)

    lab = pd.read_csv(meta / "test_frames_labels.csv").sort_values("frame_id")
    env = pd.read_csv(meta / "test_set_frames_envs.csv").sort_values("frame_id")
    L, E = lab.label.values, env.env.values
    if len(L) != len(E):
        sys.exit("label and environment files differ in length")
    with open(meta / "envs_mapping.txt") as f:
        env_names = {v: k for k, v in json.load(f).items()}
    with open(meta / "labels_mapping.txt") as f:
        label_names = {v: k for k, v in json.load(f).items()}
    starts, ends = run_bounds(L, E)
    rng = np.random.default_rng(a.seed)

    onsets = []
    for i in range(1, len(starts)):
        s, e, ps, pe = starts[i], ends[i], starts[i - 1], ends[i - 1]
        if (L[s] != 0 and L[ps] == 0 and E[ps] == E[s] and (pe - ps) >= a.pre
                and (e - s) >= a.min_hazard and s + a.post <= len(L)
                and np.all(E[s - a.pre:s + a.post] == E[s])):
            onsets.append((int(s), int(L[s])))
    by_class = {}
    for o in onsets:
        by_class.setdefault(o[1], []).append(o)
    for v in by_class.values():
        rng.shuffle(v)
    order = list(by_class)
    rng.shuffle(order)
    chosen = []
    while len(chosen) < a.windows and any(by_class.values()):
        for c in order:
            if by_class[c] and len(chosen) < a.windows:
                chosen.append(by_class[c].pop())

    normal_runs = [(int(s), int(e)) for s, e, l in zip(starts, ends, L[starts])
                   if l == 0 and (e - s) >= a.pre + a.post]
    rng.shuffle(normal_runs)
    normal_pick = []
    for s, e in normal_runs[:a.normal_windows]:
        normal_pick.append(int(rng.integers(s, e - (a.pre + a.post) + 1)))

    windows = []
    for k, (onset, c) in enumerate(chosen):
        windows.append({"window": f"H{k:02d}", "kind": "hazard", "onset_t": a.pre // a.step,
                        "ids": onset + np.arange(-a.pre, a.post, a.step)})
    for k, s0 in enumerate(normal_pick):
        windows.append({"window": f"N{k:02d}", "kind": "normal", "onset_t": -1,
                        "ids": s0 + np.arange(0, a.pre + a.post, a.step)})
    all_ids = sorted({int(i) for w in windows for i in w["ids"]})

    print("=== Plan ===")
    print(f"{len(onsets)} usable hazard onsets in the test sequence "
          f"({len(by_class)} classes); {len(normal_runs)} long normal runs")
    for (onset, c) in chosen:
        print(f"  hazard window: {label_names[c]:>14} onset at frame {onset} ({env_names[int(E[onset])]})")
    print(f"  {len(normal_pick)} normal windows")
    print(f"{len(all_ids)} frames to fetch, roughly {len(all_ids) * 0.75 / 60:.0f} minutes at the speed seen earlier")
    if a.plan_only:
        return

    got = fetch_from_zip(a.source, all_ids, dest / "seq", "sequence")
    rows = []
    for w in windows:
        for t, fid in enumerate(w["ids"]):
            fid = int(fid)
            if fid in got:
                rows.append({"window": w["window"], "kind": w["kind"], "t": t, "frame_id": fid,
                             "label": int(L[fid]), "env": env_names[int(E[fid])],
                             "onset_t": w["onset_t"], "expected_frames": len(w["ids"]), "path": str(got[fid].relative_to(dest))})
    man = pd.DataFrame(rows)
    man.to_csv(dest / "seq_manifest.csv", index=False)
    print(f"\nWrote {dest / 'seq_manifest.csv'}: {len(man)} frames in {man.window.nunique()} windows")
    short = man.groupby("window").size()
    if (short < short.max()).any():
        print("Some windows are missing frames; re-run the same command to resume.")


if __name__ == "__main__":
    main()
