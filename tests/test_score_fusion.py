import numpy as np
import pandas as pd
import pytest

from experiments.score_fusion import align, thresholds, rules, metrics


def inputs():
    return pd.DataFrame(
        dict(
            scenario=["Corridors"] * 4,
            split=["val", "val", "test", "test"],
            source_frame_id=[0, 1, 0, 1],
            sha256=["a" * 64, "b" * 64, "c" * 64, "d" * 64],
            score=[1.0, 2.0, 3.0, 4.0],
            label=[0, 0, 0, 1],
        )
    )


def test_alignment_is_identity_based():
    frame = inputs()
    joined = align(frame, frame.iloc[::-1])
    assert joined.score_pc.equals(joined.score_dino)


@pytest.mark.parametrize("change", ["hash", "label", "missing", "duplicate"])
def test_mismatched_scores_rejected(change):
    left, right = inputs(), inputs()
    if change == "hash":
        right.loc[0, "sha256"] = "e" * 64
    elif change == "label":
        right.loc[3, "label"] = 2
    elif change == "missing":
        right = right.iloc[:-1]
    else:
        right = pd.concat([right, right.iloc[:1]])
    with pytest.raises(ValueError):
        align(left, right)


def test_test_labels_cannot_change_calibration():
    left, right = inputs(), inputs()
    joined = align(left, right)
    original = thresholds(joined[joined.split == "val"])
    left.loc[3, "label"] = right.loc[3, "label"] = 99
    changed = align(left, right)
    assert thresholds(changed[changed.split == "val"]) == original
    with pytest.raises(ValueError, match="validation only"):
        thresholds(joined)


def test_gate_and_confusion_counts():
    rows = pd.DataFrame(
        dict(score_pc=[1.0, 4.0, 4.0, 2.0], score_dino=[4.0, 4.0, 1.0, 4.0])
    )
    score = rules(rows, dict(pc95=1.0, pc99=2.0, dino95=2.0, dino99=3.0))[
        "DINO95_AND_PatchCore99"
    ]
    np.testing.assert_array_equal(score >= 1, [False, True, False, True])
    result = metrics([0, 1, 1, 0], score)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 1, 1)
