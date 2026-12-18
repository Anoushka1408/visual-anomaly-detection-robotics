"""Streaming state machine: persistence, hysteresis, and the simulation used to choose settings."""

import numpy as np
import pandas as pd
import pytest

from app.decisions import CAUTION, HALT, NORMAL, StreamFSM
from experiments.metrics import simulate

T1, T2 = 56.0, 60.0


def instant(s):
    return HALT if s >= T2 else CAUTION if s >= T1 else NORMAL


def test_default_settings_equal_the_per_frame_rule():
    s = np.random.default_rng(0).uniform(30, 80, 500)
    assert StreamFSM(T1, T2).run(s) == [instant(x) for x in s]


def test_single_frame_spike_is_ignored_with_persistence():
    fsm = StreamFSM(T1, T2, caution_frames=2, halt_frames=3, release_frames=3)
    assert set(fsm.run([45] * 5 + [70] + [45] * 5)) == {NORMAL}


def test_halt_needs_consecutive_frames():
    states = StreamFSM(T1, T2, 1, 3, 1).run([70, 70, 45, 70, 70, 70])
    assert states == [CAUTION, CAUTION, NORMAL, CAUTION, CAUTION, HALT]


def test_release_needs_consecutive_clean_frames():
    states = StreamFSM(T1, T2, 1, 1, release_frames=3).run([70, 45, 45, 45, 45])
    assert states == [HALT, HALT, HALT, NORMAL, NORMAL]


def test_halt_falls_back_to_caution_when_score_stays_between_thresholds():
    states = StreamFSM(T1, T2, 1, 1, release_frames=2).run([70, 58, 58])
    assert states == [HALT, HALT, CAUTION]


def test_reset_returns_to_normal():
    fsm = StreamFSM(T1, T2)
    fsm.run([70])
    fsm.reset()
    assert fsm.state == NORMAL and fsm.frames == 0


def windows(seed=0):
    rng = np.random.default_rng(seed)
    out = []

    def base():
        return np.where(
            rng.random(150) < 0.03, rng.uniform(62, 72, 150), rng.normal(46, 3, 150)
        )

    for _ in range(6):
        out.append(pd.DataFrame({"score": base(), "label": 0, "onset_t": -1}))
    for _ in range(4):
        s = base()
        s[54:] = rng.normal(68, 4, 96)
        label = np.r_[np.zeros(50, int), np.ones(100, int)]
        out.append(pd.DataFrame({"score": s, "label": label, "onset_t": 50}))
    return out


def test_persistence_removes_false_halts_without_losing_detections():
    w = windows()
    plain = simulate(w, T1, T2, 1, 1, 1)
    persistent = simulate(w, T1, T2, 2, 3, 3)
    assert plain["false_halt_episodes"] > 0
    assert persistent["false_halt_per_1000"] < plain["false_halt_per_1000"]
    assert persistent["halt_detect"] == 1.0
    assert persistent["median_halt_delay"] >= plain["median_halt_delay"]


def test_release_hysteresis_reduces_stop_go_flicker():
    w = windows()
    assert (
        simulate(w, T1, T2, 1, 3, 5)["halt_dropouts_per_onset"]
        <= simulate(w, T1, T2, 1, 3, 1)["halt_dropouts_per_onset"]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"caution": 60, "halt": 56},
        {"caution": np.nan, "halt": 60},
        {"caution": 56, "halt": 60, "halt_frames": 0},
        {"caution": 56, "halt": 60, "release_frames": 1.5},
    ],
)
def test_invalid_fsm_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        StreamFSM(**kwargs)


def test_invalid_score_preserves_fsm_state():
    fsm = StreamFSM(T1, T2)
    fsm.update(70)
    with pytest.raises(ValueError):
        fsm.update(np.nan)
    assert fsm.state == HALT and fsm.frames == 1
