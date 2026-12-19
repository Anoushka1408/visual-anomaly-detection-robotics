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


def test_paired_block_intervals_match_weighted_auc_and_preserve_ties():
    from experiments.metrics import paired_block_intervals
    from sklearn.metrics import roc_auc_score
    import numpy as np

    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    before = np.array([0.1, 0.2, 0.2, 0.2, 0.4, 0.5, 0.5, 0.9])
    after = np.array([0.1, 0.6, 0.2, 0.6, 0.3, 0.7, 0.4, 0.9])
    result = paired_block_intervals(
        np.arange(8),
        labels,
        before,
        after,
        [0.3, 0.5],
        block_size=2,
        replicates=100,
        seed=7,
    )
    draws = np.random.default_rng(7).multinomial(4, np.full(4, 0.25), size=100)
    deltas = [
        roc_auc_score(labels, after, sample_weight=d[np.arange(8) // 2])
        - roc_auc_score(labels, before, sample_weight=d[np.arange(8) // 2])
        for d in draws
    ]
    row = next(r for r in result["rows"] if r["metric"] == "auroc")
    np.testing.assert_allclose(
        [row["lower"], row["upper"]], np.quantile(deltas, [0.025, 0.975])
    )
    identical = paired_block_intervals(
        np.arange(8),
        labels,
        before,
        before,
        [0.3, 0.3],
        block_size=2,
        replicates=100,
        seed=7,
    )
    assert all(
        r["difference"] == r["lower"] == r["upper"] == 0 for r in identical["rows"]
    )


def test_paired_block_intervals_reject_duplicate_ids_and_invalid_blocks():
    from experiments.metrics import paired_block_intervals
    import pytest

    with pytest.raises(ValueError, match="consecutive"):
        paired_block_intervals(
            [0, 0, 2, 3],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3],
            block_size=2,
        )
    with pytest.raises(ValueError, match="at least two"):
        paired_block_intervals(
            [0, 1, 2, 3],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3],
            block_size=4,
        )


def test_temporal_normal_only_windows_keep_false_alarm_metrics():
    m = manifest()
    m["label"] = 0
    m["kind"] = "normal"
    m["onset_t"] = -1
    result = evaluate(m, 50, 60)
    raw = result[result.method == "raw"].iloc[0]
    assert raw.halt_fp == 3 and raw.halt_tn == 3
    assert raw.halt_f1 == 0 and raw.halt_frame_false_positive_rate == 0.5
    assert np.isnan(raw.auroc) and np.isnan(raw.halt_frame_recall)


def test_temporal_planning_does_not_require_checkpoint(tmp_path, monkeypatch):
    import json
    import sys
    from experiments.run_temporal import main

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "ckpt": str(tmp_path / "missing.ckpt"),
                "checkpoint_sha256": "unavailable",
                "image_size": 512,
            }
        )
    )
    path = tmp_path / "manifest.csv"
    m = manifest().drop(columns="score")
    m["path"] = [f"seq/{i:06d}.jpg" for i in m.frame_id]
    m.to_csv(path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_temporal",
            "--dest",
            str(tmp_path),
            "--manifest",
            str(path),
            "--config",
            str(config),
            "--plan-only",
        ],
    )
    main()
