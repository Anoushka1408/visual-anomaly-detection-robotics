"""Calibration-only HALT-F1 objective from expose section 7.7."""

import numpy as np


def fit_halt_f1(calibration_scores, calibration_labels, caution):
    scores = np.asarray(calibration_scores, dtype=float)
    labels = np.asarray(calibration_labels)
    if scores.ndim != 1 or scores.shape != labels.shape or not len(scores):
        raise ValueError("Need aligned nonempty calibration scores and labels")
    if not np.isfinite(scores).all() or not np.isfinite(caution):
        raise ValueError("Scores and caution threshold must be finite")
    if not np.isin(labels, [0, 1]).all() or len(np.unique(labels)) != 2:
        raise ValueError("HALT-F1 calibration requires both normal and hazard labels")
    order = np.argsort(-scores, kind="stable")
    values = scores[order]
    positives = labels[order].astype(int)
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values) - 1]
    # A >= threshold rule selects all tied scores, never a partial tie group.
    true_positive = np.cumsum(positives)[ends]
    predicted = ends + 1
    actual = int(positives.sum())
    f1 = 2 * true_positive / (predicted + actual)
    valid = (values[ends] > caution) & (true_positive > 0)
    if not valid.any():
        raise ValueError(
            "No useful Halt threshold strictly above Caution on calibration data"
        )
    candidates = np.flatnonzero(valid)
    index = int(candidates[np.argmax(f1[candidates])])
    tp = int(true_positive[index])
    fp = int(predicted[index] - tp)
    fn = actual - tp
    return {
        "halt": float(values[ends[index]]),
        "caution": float(caution),
        "calibration_f1": float(f1[index]),
        "calibration_precision": tp / (tp + fp),
        "calibration_recall": tp / actual,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "calibration_frames": len(scores),
        "tie_break": "highest threshold among equal F1 values",
        "deployment_ready": False,
    }


def pick_halt(s, y, theta1, min_precision, min_frames=20):
    """Precision-target comparison policy; evaluate complete tied-score groups."""
    scores = np.asarray(s, dtype=float)
    labels = np.asarray(y)
    if scores.ndim != 1 or scores.shape != labels.shape or not len(scores):
        raise ValueError("Need aligned nonempty scores and labels")
    if not np.isfinite(scores).all() or not np.isfinite(theta1):
        raise ValueError("Scores and Caution must be finite")
    if not np.isin(labels, [0, 1]).all() or not 0 < min_precision <= 1:
        raise ValueError("Need binary labels and precision in (0, 1]")
    if (
        isinstance(min_frames, bool)
        or not isinstance(min_frames, int)
        or min_frames < 1
    ):
        raise ValueError("min_frames must be a positive integer")
    order = np.argsort(-scores, kind="stable")
    values = scores[order]
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values) - 1]
    precision = np.cumsum(labels[order])[ends] / (ends + 1)
    valid = (
        (precision >= min_precision)
        & (ends + 1 >= min_frames)
        & (values[ends] > theta1)
    )
    if not valid.any():
        return float(np.nextafter(max(scores.max(), theta1), np.inf))
    return float(values[ends[np.flatnonzero(valid)[-1]]])


def calibrate_candidate(provenance, scored, caution):
    """Fit only declared calibration frames; never consume test scores or labels.

    Provenance declarations still require external verification. This produces
    a candidate, not deployment approval or an independent validation result.
    """
    from experiments.split_audit import validate_provenance

    audit = validate_provenance(provenance)
    if provenance.loc[provenance.split == "calibration", "prior_use"].any():
        raise ValueError(
            "Calibration frames were already used; supply fresh calibration data"
        )
    joined = aligned_scores(provenance, scored, "calibration")
    result = fit_halt_f1(joined.score, joined.label, caution)
    return {
        **result,
        "status": "calibration_candidate",
        "provenance": audit,
        "independent_validation": False,
        "test_evaluated": False,
        "limitation": "Declared provenance is structurally checked only. Verify image hashes, recording boundaries, complete checkpoint training membership and score generation externally. Freeze this candidate before untouched test evaluation.",
    }


def aligned_scores(provenance, scored, split):
    """Require every declared frame exactly once, with matching content identity."""
    import pandas as pd

    required = {"source", "frame_id", "sha256", "score", "label"}
    if not required.issubset(scored):
        raise ValueError(f"Missing score columns: {sorted(required - set(scored))}")
    if scored.empty or scored[list(required)].isna().any().any():
        raise ValueError("Scores must be nonempty and complete")
    scored = scored[list(required)].copy()
    scored["frame_id"] = pd.to_numeric(scored.frame_id, errors="raise")
    if scored.duplicated(["source", "frame_id"]).any():
        raise ValueError("Duplicate score identity")
    selected = provenance.loc[
        provenance.split == split, ["source", "frame_id", "sha256"]
    ].copy()
    selected["frame_id"] = pd.to_numeric(selected.frame_id, errors="raise")
    joined = selected.merge(
        scored,
        on=["source", "frame_id", "sha256"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError(
            f"Scores must match exactly the {split} identities and image hashes"
        )
    if (
        not np.isfinite(joined.score.to_numpy(dtype=float)).all()
        or not joined.label.isin([0, 1]).all()
    ):
        raise ValueError("Need finite scores and binary labels")
    return joined


def evaluate_candidate(provenance, scored, candidate):
    """Apply a frozen candidate to declared test scores without threshold search."""
    from experiments.split_audit import validate_provenance

    audit = validate_provenance(provenance)
    if candidate.get("status") != "calibration_candidate":
        raise ValueError("Need a frozen calibration candidate")
    halt, caution = candidate["halt"], candidate["caution"]
    if not np.isfinite([halt, caution]).all() or halt <= caution:
        raise ValueError("Invalid frozen thresholds")
    joined = aligned_scores(provenance, scored, "test")
    labels = joined.label.to_numpy(dtype=int)
    if set(labels) != {0, 1}:
        raise ValueError("Test evaluation requires both normal and hazard labels")
    predicted = joined.score.to_numpy(dtype=float) >= halt
    tp = int(((labels == 1) & predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    tn = int(((labels == 0) & ~predicted).sum())
    return {
        "status": "frozen_policy_evaluated",
        "halt": halt,
        "caution": caution,
        "test_frames": len(labels),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "halt_f1": 2 * tp / (2 * tp + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "accuracy": (tp + tn) / len(labels),
        "provenance": audit,
        "threshold_optimized_on_test": False,
        "deployment_ready": False,
        "independent_validation": False,
        "limitation": "Frame-level frozen-threshold evaluation, not temporal FSM validation. Independence still requires external verification of provenance, score generation and checkpoint training membership.",
    }


def main():
    import argparse
    import json
    from pathlib import Path
    import pandas as pd
    from experiments.runtime import sha256, write_json

    parser = argparse.ArgumentParser(
        description="Fit HALT-F1 on calibration scores, or evaluate a frozen candidate on separate test scores; never deploy it."
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        required=True,
        help="CSV: source,frame_id,recording_id,split,sha256,prior_use",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="CSV: source,frame_id,sha256,score,label (binary); calibration-only for fitting, test-only with --evaluate",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Model used to generate scores; its content hash is recorded",
    )
    parser.add_argument(
        "--caution", type=float, help="Previously fixed Caution threshold"
    )
    parser.add_argument(
        "--evaluate",
        type=Path,
        help="Frozen candidate JSON; evaluate test-only scores without refitting",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = args.output or Path(
        "results/_work/calibration/"
        + ("evaluation.json" if args.evaluate else "candidate.json")
    )
    if args.output.exists():
        parser.error(
            "Output already exists; choose a new path to preserve the frozen candidate"
        )
    if args.evaluate:
        if args.caution is not None:
            parser.error("Evaluation uses frozen thresholds; do not supply --caution")
        candidate = json.loads(args.evaluate.read_text())
        for name, path in [
            ("provenance", args.provenance),
            ("checkpoint", args.checkpoint),
        ]:
            if candidate.get("inputs", {}).get(name, {}).get("sha256") != sha256(path):
                parser.error(f"{name} differs from the frozen calibration candidate")
        result = evaluate_candidate(
            pd.read_csv(args.provenance), pd.read_csv(args.scores), candidate
        )
        result["candidate_sha256"] = sha256(args.evaluate)
    else:
        if args.caution is None:
            parser.error("Calibration requires --caution")
        result = calibrate_candidate(
            pd.read_csv(args.provenance), pd.read_csv(args.scores), args.caution
        )
    result["inputs"] = {
        name: {"sha256": sha256(path)}
        for name, path in [
            ("provenance", args.provenance),
            ("scores", args.scores),
            ("checkpoint", args.checkpoint),
        ]
    }
    result["implementation_sha256"] = sha256(Path(__file__))
    write_json(args.output, result)
    print(f"Saved {result['status']} to {args.output}; app policy unchanged.")


if __name__ == "__main__":
    main()
