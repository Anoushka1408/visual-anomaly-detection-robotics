import numpy as np
import pytest
from sklearn.metrics import f1_score
from experiments.calibration_policy import fit_halt_f1


def test_f1_matches_exhaustive_thresholds_with_tied_scores():
    scores=np.array([10.,10.,9.,8.,7.,5.])
    labels=np.array([1,0,1,0,1,0])
    result=fit_halt_f1(scores,labels,6.)
    candidates=[s for s in np.unique(scores) if s>6]
    best=max(f1_score(labels,scores>=s) for s in candidates)
    assert result["calibration_f1"]==pytest.approx(best)
    assert result["calibration_f1"]==pytest.approx(f1_score(labels,scores>=result["halt"]))
    assert result["halt"]>result["caution"] and not result["deployment_ready"]


def test_tied_scores_are_never_partially_selected():
    result=fit_halt_f1([10,10,10,1],[1,0,0,0],5)
    assert result["calibration_precision"]==pytest.approx(1/3)
    assert result["fp"]==2


def test_no_feasible_halt_is_an_explicit_failure():
    with pytest.raises(ValueError,match="No useful"):
        fit_halt_f1([2,3],[0,1],4)
    with pytest.raises(ValueError,match="both"):
        fit_halt_f1([2,3],[0,0],1)


def test_precision_policy_includes_all_scores_tied_at_threshold():
    from experiments.calibration_policy import pick_halt
    scores = np.array([10., 10., 10., 1.])
    labels = np.array([1, 0, 0, 0])
    # Selecting the first positive in the tie would falsely claim 100% precision.
    assert pick_halt(scores, labels, 5., .99, min_frames=1) > scores.max()
    assert pick_halt(scores, labels, 5., .3, min_frames=1) == 10.


def test_precision_policy_is_strictly_above_caution():
    from experiments.calibration_policy import pick_halt
    assert pick_halt([5., 5.], [1, 1], 5., .99, min_frames=1) > 5.


@pytest.mark.parametrize("scores,labels", [([], []), ([1., np.nan], [0, 1]), ([1.], [2])])
def test_precision_policy_rejects_invalid_input(scores, labels):
    from experiments.calibration_policy import pick_halt
    with pytest.raises(ValueError):
        pick_halt(scores, labels, 0., .99)
