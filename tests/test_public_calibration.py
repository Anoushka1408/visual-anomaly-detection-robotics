import numpy as np
import pandas as pd
import pytest

from experiments.run_public_calibration import CLASSES, plan, evaluate


def test_plan_has_fixed_counts_and_excludes_overlap(tmp_path):
    labels = [label for label in CLASSES for _ in range(250)]
    frame = pd.DataFrame(dict(frame_id=range(len(labels)), label=labels))
    frame.to_csv(tmp_path / "training_mixed_frames_labels.csv", index=False)
    frame[["frame_id"]].assign(env=0).to_csv(
        tmp_path / "training_mixed_set_frames_envs.csv", index=False
    )
    selected = plan(tmp_path, {0, 250, 500})
    assert len(selected) == 400
    assert selected.groupby("label").size().to_dict() == {
        label: 200 if label == 0 else 40 for label in CLASSES
    }
    assert not set(selected.frame_id) & {0, 250, 500}
    pd.testing.assert_frame_equal(selected, plan(tmp_path, {0, 250, 500}))


def reference():
    return pd.DataFrame(
        dict(
            scenario=["Corridors"] * 20011,
            split=["val"] * 2040 + ["test"] * 17971,
            label=[0] * 2040 + [0] * 9591 + [1] * 8380,
            score=np.r_[np.linspace(1, 2, 2040), np.linspace(1, 4, 17971)],
        )
    )


def test_test_values_do_not_select_calibration_threshold():
    cal = pd.DataFrame(dict(label=[0, 0, 1, 1], score=[1.0, 2.0, 3.0, 4.0]))
    original = reference()
    fitted, rows = evaluate(cal, original, include_val99=True)
    changed = original.copy()
    changed.loc[changed.split == "test", "score"] *= 100
    again, _ = evaluate(cal, changed, include_val99=True)
    assert fitted == again
    assert fitted["halt"] == 3.0
    assert {r["rule"] for r in rows} == {
        "original_val95",
        "original_val99",
        "public_halt_f1",
    }


def test_wrong_reference_size_rejected():
    cal = pd.DataFrame(dict(label=[0, 0, 1, 1], score=[1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match="unchanged full"):
        evaluate(cal, reference().iloc[:-1])


def test_parity_rejects_changed_preprocessing_or_model_scores():
    from experiments.run_public_calibration import parity_check

    assert parity_check(lambda paths: [2.0, 3.0], ["a", "b"], [2.0, 3.0]) == [2.0, 3.0]
    with pytest.raises(ValueError, match="differ"):
        parity_check(lambda paths: [2.1, 3.0], ["a", "b"], [2.0, 3.0])
