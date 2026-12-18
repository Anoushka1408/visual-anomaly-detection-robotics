import numpy as np
import pandas as pd
import pytest

from app.decisions import TemporalScorer
from experiments.sequences import validate_sequences
from experiments.temporal import evaluate


def manifest():
    return pd.DataFrame(
        dict(
            window=["H00"] * 6,
            t=range(6),
            frame_id=np.arange(6) * 3,
            label=[0, 0, 0, 1, 1, 1],
            kind=["hazard"] * 6,
            onset_t=[3] * 6,
            env=["corridor"] * 6,
            expected_frames=[6] * 6,
            score=[40, 40, 40, 70, 70, 70],
        )
    )


@pytest.mark.parametrize("method", ["raw", "mean", "median", "ema"])
def test_causal_prefix_and_reset(method):
    prefix = [40, 45, 65, 50]
    f = TemporalScorer(method, 3, 0.5)
    assert f.run(prefix + [999])[:4] == TemporalScorer(method, 3, 0.5).run(prefix)
    f.reset()
    assert f.update(10) == 10


def test_known_aggregation_values():
    assert TemporalScorer("mean", 3).run([0, 0, 9, 0]) == [0, 0, 3, 3]
    assert TemporalScorer("median", 3).run([0, 0, 9, 0]) == [0, 0, 0, 0]
    assert TemporalScorer("ema", alpha=0.5).run([0, 8, 8]) == [0, 4, 6]


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_invalid_score_does_not_poison_state(score):
    f = TemporalScorer("ema")
    f.update(10)
    with pytest.raises(ValueError):
        f.update(score)
    assert f.update(10) == 10


@pytest.mark.parametrize(
    "mode", ["gap", "tail", "score", "onset", "spacing", "environment"]
)
def test_invalid_sequences_rejected(mode):
    m = manifest()
    if mode == "gap":
        m = m.drop(index=1)
    elif mode == "tail":
        m = m.iloc[:-1]
    elif mode == "score":
        m.loc[1, "score"] = np.nan
    elif mode == "onset":
        m["onset_t"] = 2
    elif mode == "spacing":
        m.loc[2, "frame_id"] = 7
    else:
        m.loc[5, "env"] = "factory"
    with pytest.raises(ValueError):
        validate_sequences(m, 3, True)


def test_temporal_step_delays_and_optional_seconds():
    m = manifest()
    result = evaluate(m, 56, 60)
    raw = result[result.method == "raw"].iloc[0]
    mean = result[(result.method == "mean") & (result.window == 3)].iloc[0]
    assert raw.median_halt_delay == 0
    assert mean.median_halt_delay == 1
    assert raw.halt_detect == mean.halt_detect == 1
    assert "median_halt_delay_s" not in result
    timed = evaluate(m, 56, 60, fps=30)
    assert (
        timed.loc[
            (timed.method == "mean") & (timed.window == 3), "median_halt_delay_s"
        ].iloc[0]
        == 0.1
    )


def test_missing_window_id_cannot_silently_drop_rows():
    m = manifest()
    m.loc[1, "window"] = None
    with pytest.raises(ValueError, match="Missing"):
        validate_sequences(m, 3, True)


def test_overlapping_windows_are_rejected():
    m = manifest()
    other = m.assign(window="H01", frame_id=m.frame_id + 6)
    with pytest.raises(ValueError, match="overlap"):
        validate_sequences(pd.concat([m, other]), 3, True)
