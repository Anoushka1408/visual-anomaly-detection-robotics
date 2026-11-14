"""Validate sequence integrity before computing persistence or onset delays."""
import numpy as np


def validate_sequences(man, step, require_scores=False):
    required = {"window", "t", "frame_id", "label", "kind", "onset_t", "env"}
    if require_scores:
        required.add("score")
    if not required.issubset(man.columns):
        raise ValueError(f"Missing sequence columns: {sorted(required - set(man.columns))}")
    if step < 1 or man.empty:
        raise ValueError("Need a positive frame step and nonempty sequences")
    if man[list(required)].isna().any().any():
        raise ValueError("Missing sequence metadata or scores")
    intervals = man.groupby("window").frame_id.agg(["min", "max"]).sort_values("min")
    if any(a >= b for a, b in zip(intervals["max"].iloc[:-1], intervals["min"].iloc[1:])):
        raise ValueError("Sequence windows overlap; independent evaluation requires disjoint windows")
    for name, w in man.groupby("window"):
        w = w.sort_values("t")
        if not np.array_equal(w.t.to_numpy(), np.arange(len(w))):
            raise ValueError(f"{name}: missing or duplicate time positions")
        if not np.all(np.diff(w.frame_id.to_numpy()) == step):
            raise ValueError(f"{name}: frame spacing differs from step={step}")
        if "expected_frames" in w and (w.expected_frames.nunique() != 1 or len(w) != w.expected_frames.iloc[0]):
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
