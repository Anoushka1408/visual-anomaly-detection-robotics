"""Sequence planning and integrity checks."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


# Planning


def plan_sequences(
    meta_dir,
    windows=10,
    normal_windows=12,
    pre=150,
    post=300,
    min_hazard=100,
    step=3,
    seed=0,
):
    if any(
        isinstance(v, bool) or not isinstance(v, int) or v <= 0
        for v in (windows, normal_windows, pre, post, min_hazard, step)
    ):
        raise ValueError("Window counts, lengths and step must be positive integers")
    if pre % step or post % step:
        raise ValueError("pre and post must be multiples of step")
    meta = Path(meta_dir)
    labels = pd.read_csv(meta / "test_frames_labels.csv").sort_values("frame_id")
    envs = pd.read_csv(meta / "test_set_frames_envs.csv").sort_values("frame_id")
    ids = labels.frame_id.to_numpy()
    if (
        labels.frame_id.duplicated().any()
        or envs.frame_id.duplicated().any()
        or not np.array_equal(ids, envs.frame_id.to_numpy())
        or not np.array_equal(ids, np.arange(len(ids)))
    ):
        raise ValueError(
            "Metadata must have matching, unique consecutive frame IDs starting at zero"
        )
    if labels.label.isna().any() or envs.env.isna().any():
        raise ValueError("Metadata contains missing labels or environments")
    label, env = labels.label.to_numpy(), envs.env.to_numpy()
    env_names = {
        v: k for k, v in json.loads((meta / "envs_mapping.txt").read_text()).items()
    }
    starts = np.flatnonzero(
        np.r_[True, (label[1:] != label[:-1]) | (env[1:] != env[:-1])]
    )
    ends = np.r_[starts[1:], len(ids)]
    rng = np.random.default_rng(seed)
    candidates = {}
    for i in range(1, len(starts)):
        s, e, ps = starts[i], ends[i], starts[i - 1]
        if (
            label[s] != 0
            and label[ps] == 0
            and s - ps >= pre
            and e - s >= min_hazard
            and s + post <= len(ids)
            and np.all(env[s - pre : s + post] == env[s])
        ):
            candidates.setdefault(int(label[s]), []).append(int(s))
    for values in candidates.values():
        rng.shuffle(values)
    classes = list(candidates)
    rng.shuffle(classes)
    selected, occupied = [], []

    def add(start, kind, onset):
        end = start + pre + post
        if any(start < b and a < end for a, b in occupied):
            return False
        occupied.append((start, end))
        selected.append((start, kind, onset))
        return True

    count = 0
    while count < windows and any(candidates.values()):
        for cls in classes:
            if candidates[cls] and count < windows:
                onset = candidates[cls].pop()
                count += add(onset - pre, "hazard", pre // step)
    normals = [
        (int(s), int(e))
        for s, e in zip(starts, ends)
        if label[s] == 0 and e - s >= pre + post
    ]
    rng.shuffle(normals)
    count = 0
    for s, e in normals:
        if count >= normal_windows:
            break
        # Sample from valid starts, without overlapping any selected window.
        possible = np.arange(s, e - pre - post + 1)
        for a, b in occupied:
            possible = possible[(possible + pre + post <= a) | (possible >= b)]
        if len(possible):
            count += add(int(rng.choice(possible)), "normal", -1)
    rows, counts = [], {"hazard": 0, "normal": 0}
    for start, kind, onset in selected:
        name = ("H" if kind == "hazard" else "N") + f"{counts[kind]:02d}"
        counts[kind] += 1
        frame_ids = np.arange(start, start + pre + post, step)
        for t, fid in enumerate(frame_ids):
            rows.append(
                dict(
                    window=name,
                    kind=kind,
                    t=t,
                    frame_id=int(fid),
                    label=int(label[fid]),
                    env=env_names[int(env[fid])],
                    onset_t=onset,
                    expected_frames=len(frame_ids),
                    path=f"seq/{fid:06d}.jpg",
                )
            )
    if not rows or not counts["hazard"] or not counts["normal"]:
        raise ValueError("No usable mix of hazard and normal windows; adjust lengths")
    return pd.DataFrame(rows)


# Sequences


def validate_sequences(man, step, require_scores=False):
    required = {"window", "t", "frame_id", "label", "kind", "onset_t", "env"}
    if require_scores:
        required.add("score")
    if not required.issubset(man.columns):
        raise ValueError(
            f"Missing sequence columns: {sorted(required - set(man.columns))}"
        )
    if step < 1 or man.empty:
        raise ValueError("Need a positive frame step and nonempty sequences")
    if man[list(required)].isna().any().any():
        raise ValueError("Missing sequence metadata or scores")
    intervals = man.groupby("window").frame_id.agg(["min", "max"]).sort_values("min")
    if any(
        a >= b for a, b in zip(intervals["max"].iloc[:-1], intervals["min"].iloc[1:])
    ):
        raise ValueError(
            "Sequence windows overlap; independent evaluation requires disjoint windows"
        )
    for name, w in man.groupby("window"):
        w = w.sort_values("t")
        if not np.array_equal(w.t.to_numpy(), np.arange(len(w))):
            raise ValueError(f"{name}: missing or duplicate time positions")
        if not np.all(np.diff(w.frame_id.to_numpy()) == step):
            raise ValueError(f"{name}: frame spacing differs from step={step}")
        if "expected_frames" in w and (
            w.expected_frames.nunique() != 1 or len(w) != w.expected_frames.iloc[0]
        ):
            raise ValueError(f"{name}: truncated window")
        if w.env.nunique() != 1:
            raise ValueError(f"{name}: window crosses an environment boundary")
        if w.kind.nunique() != 1 or w.onset_t.nunique() != 1:
            raise ValueError(f"{name}: inconsistent window metadata")
        onset = w.onset_t.iloc[0]
        if w.kind.iloc[0] == "normal":
            if onset != -1 or (w.label != 0).any():
                raise ValueError(f"{name}: invalid normal window")
        elif w.kind.iloc[0] == "hazard":
            if onset != int(onset) or not 0 <= onset < len(w):
                raise ValueError(f"{name}: invalid onset position")
            j = int(onset)
            if (w.label.iloc[:j] != 0).any() or w.label.iloc[j] == 0:
                raise ValueError(f"{name}: labels disagree with onset")
        else:
            raise ValueError(f"{name}: unknown window kind")
        if require_scores and not np.isfinite(w.score.to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: nonfinite scores")
