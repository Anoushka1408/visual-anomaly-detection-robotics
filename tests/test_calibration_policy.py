import numpy as np
import pytest
from sklearn.metrics import f1_score
from experiments.calibration_policy import fit_halt_f1


def test_f1_matches_exhaustive_thresholds_with_tied_scores():
    scores = np.array([10.0, 10.0, 9.0, 8.0, 7.0, 5.0])
    labels = np.array([1, 0, 1, 0, 1, 0])
    result = fit_halt_f1(scores, labels, 6.0)
    candidates = [s for s in np.unique(scores) if s > 6]
    best = max(f1_score(labels, scores >= s) for s in candidates)
    assert result["calibration_f1"] == pytest.approx(best)
    assert result["calibration_f1"] == pytest.approx(
        f1_score(labels, scores >= result["halt"])
    )
    assert result["halt"] > result["caution"] and not result["deployment_ready"]


def test_tied_scores_are_never_partially_selected():
    result = fit_halt_f1([10, 10, 10, 1], [1, 0, 0, 0], 5)
    assert result["calibration_precision"] == pytest.approx(1 / 3)
    assert result["fp"] == 2


def test_no_feasible_halt_is_an_explicit_failure():
    with pytest.raises(ValueError, match="No useful"):
        fit_halt_f1([2, 3], [0, 1], 4)
    with pytest.raises(ValueError, match="both"):
        fit_halt_f1([2, 3], [0, 0], 1)


def test_precision_policy_includes_all_scores_tied_at_threshold():
    from experiments.calibration_policy import pick_halt

    scores = np.array([10.0, 10.0, 10.0, 1.0])
    labels = np.array([1, 0, 0, 0])
    # Selecting the first positive in the tie would falsely claim 100% precision.
    assert pick_halt(scores, labels, 5.0, 0.99, min_frames=1) > scores.max()
    assert pick_halt(scores, labels, 5.0, 0.3, min_frames=1) == 10.0


def test_precision_policy_is_strictly_above_caution():
    from experiments.calibration_policy import pick_halt

    assert pick_halt([5.0, 5.0], [1, 1], 5.0, 0.99, min_frames=1) > 5.0


@pytest.mark.parametrize(
    "scores,labels", [([], []), ([1.0, np.nan], [0, 1]), ([1.0], [2])]
)
def test_precision_policy_rejects_invalid_input(scores, labels):
    from experiments.calibration_policy import pick_halt

    with pytest.raises(ValueError):
        pick_halt(scores, labels, 0.0, 0.99)


def candidate_inputs():
    import pandas as pd

    provenance = pd.DataFrame(
        [
            dict(
                source="training",
                frame_id=0,
                recording_id="r0",
                split="train",
                sha256="a" * 64,
                prior_use=1,
            ),
            dict(
                source="new",
                frame_id=1,
                recording_id="r1",
                split="calibration",
                sha256="b" * 64,
                prior_use=0,
            ),
            dict(
                source="new",
                frame_id=2,
                recording_id="r1",
                split="calibration",
                sha256="c" * 64,
                prior_use=0,
            ),
            dict(
                source="heldout",
                frame_id=3,
                recording_id="r2",
                split="test",
                sha256="d" * 64,
                prior_use=0,
            ),
        ]
    )
    scores = pd.DataFrame(
        [
            dict(source="new", frame_id=2, sha256="c" * 64, score=10.0, label=1),
            dict(source="new", frame_id=1, sha256="b" * 64, score=2.0, label=0),
        ]
    )
    return provenance, scores


def test_candidate_aligns_by_identity_and_leaves_test_sealed():
    from experiments.calibration_policy import calibrate_candidate

    provenance, scores = candidate_inputs()
    result = calibrate_candidate(provenance, scores, 5.0)
    assert result["halt"] == 10.0
    assert result["calibration_f1"] == 1.0
    assert not result["test_evaluated"] and not result["deployment_ready"]
    assert not result["independent_validation"]


@pytest.mark.parametrize(
    "change", ["test_score", "missing", "hash", "duplicate", "reused", "overlap"]
)
def test_candidate_rejects_leakage_and_misaligned_inputs(change):
    import pandas as pd
    from experiments.calibration_policy import calibrate_candidate

    provenance, scores = candidate_inputs()
    if change == "test_score":
        scores = pd.concat(
            [
                scores,
                pd.DataFrame(
                    [
                        dict(
                            source="heldout",
                            frame_id=3,
                            sha256="d" * 64,
                            score=99.0,
                            label=1,
                        )
                    ]
                ),
            ]
        )
    elif change == "missing":
        scores = scores.iloc[:1]
    elif change == "hash":
        scores.loc[0, "sha256"] = "e" * 64
    elif change == "duplicate":
        scores = pd.concat([scores, scores.iloc[:1]])
    elif change == "reused":
        provenance.loc[1, "prior_use"] = 1
    else:
        provenance.loc[3, "recording_id"] = "r1"
    with pytest.raises(ValueError):
        calibrate_candidate(provenance, scores, 5.0)


def test_calibration_cli_records_inputs_and_preserves_candidate(tmp_path, monkeypatch):
    import hashlib
    import json
    from experiments.calibration_policy import main

    provenance, scores = candidate_inputs()
    provenance.to_csv(tmp_path / "provenance.csv", index=False)
    scores.to_csv(tmp_path / "scores.csv", index=False)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"synthetic test checkpoint")
    output = tmp_path / "candidate.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "calibration_policy",
            "--provenance",
            str(tmp_path / "provenance.csv"),
            "--scores",
            str(tmp_path / "scores.csv"),
            "--checkpoint",
            str(checkpoint),
            "--caution",
            "5",
            "--output",
            str(output),
        ],
    )
    main()
    original = output.read_bytes()
    report = json.loads(original)
    assert (
        report["inputs"]["checkpoint"]["sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    assert report["halt"] == 10.0
    with pytest.raises(SystemExit):
        main()
    assert output.read_bytes() == original


def evaluation_inputs():
    import pandas as pd

    provenance, calibration = candidate_inputs()
    extra = dict(
        source="heldout",
        frame_id=4,
        recording_id="r2",
        split="test",
        sha256="e" * 64,
        prior_use=0,
    )
    provenance = pd.concat([provenance, pd.DataFrame([extra])], ignore_index=True)
    test = pd.DataFrame(
        [
            dict(source="heldout", frame_id=3, sha256="d" * 64, score=9.0, label=1),
            dict(source="heldout", frame_id=4, sha256="e" * 64, score=11.0, label=0),
        ]
    )
    return provenance, calibration, test


def test_frozen_evaluation_does_not_optimize_on_test():
    from experiments.calibration_policy import calibrate_candidate, evaluate_candidate

    provenance, calibration, test = evaluation_inputs()
    candidate = calibrate_candidate(provenance, calibration, 5.0)
    result = evaluate_candidate(provenance, test, candidate)
    assert result["halt"] == candidate["halt"] == 10.0
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (0, 1, 1, 0)
    assert result["halt_f1"] == 0.0
    assert not result["threshold_optimized_on_test"]
    assert not result["independent_validation"]


def test_frozen_evaluation_rejects_calibration_scores():
    from experiments.calibration_policy import calibrate_candidate, evaluate_candidate

    provenance, calibration, test = evaluation_inputs()
    candidate = calibrate_candidate(provenance, calibration, 5.0)
    with pytest.raises(ValueError, match="test identities"):
        evaluate_candidate(provenance, calibration, candidate)


@pytest.mark.parametrize("changed", ["checkpoint", "provenance"])
def test_evaluation_cli_rejects_changed_frozen_inputs(tmp_path, monkeypatch, changed):
    import json
    from experiments.runtime import sha256
    from experiments.calibration_policy import calibrate_candidate, main

    provenance, calibration, test = evaluation_inputs()
    provenance.to_csv(tmp_path / "provenance.csv", index=False)
    test.to_csv(tmp_path / "scores.csv", index=False)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"synthetic checkpoint")
    candidate = calibrate_candidate(provenance, calibration, 5.0)
    candidate["inputs"] = {
        "provenance": {"sha256": sha256(tmp_path / "provenance.csv")},
        "checkpoint": {"sha256": sha256(checkpoint)},
    }
    (tmp_path / "candidate.json").write_text(json.dumps(candidate))
    path = checkpoint if changed == "checkpoint" else tmp_path / "provenance.csv"
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(
        "sys.argv",
        [
            "calibration_policy",
            "--evaluate",
            str(tmp_path / "candidate.json"),
            "--provenance",
            str(tmp_path / "provenance.csv"),
            "--scores",
            str(tmp_path / "scores.csv"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(tmp_path / "evaluation.json"),
        ],
    )
    with pytest.raises(SystemExit):
        main()
    assert not (tmp_path / "evaluation.json").exists()


def test_evaluation_cli_keeps_candidate_unchanged(tmp_path, monkeypatch):
    import json
    from experiments.runtime import sha256
    from experiments.calibration_policy import calibrate_candidate, main

    provenance, calibration, test = evaluation_inputs()
    provenance.to_csv(tmp_path / "provenance.csv", index=False)
    test.to_csv(tmp_path / "scores.csv", index=False)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"synthetic checkpoint")
    candidate = calibrate_candidate(provenance, calibration, 5.0)
    candidate["inputs"] = {
        "provenance": {"sha256": sha256(tmp_path / "provenance.csv")},
        "checkpoint": {"sha256": sha256(checkpoint)},
    }
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(candidate))
    original = candidate_path.read_bytes()
    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "calibration_policy",
            "--evaluate",
            str(candidate_path),
            "--provenance",
            str(tmp_path / "provenance.csv"),
            "--scores",
            str(tmp_path / "scores.csv"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["candidate_sha256"] == sha256(candidate_path)
    assert report["halt_f1"] == 0.0
    assert candidate_path.read_bytes() == original
