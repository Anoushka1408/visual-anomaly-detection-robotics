"""Fixed normal-validation calibration study; exploratory, never changes the app."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.runtime import sha256, write_csv, write_json

KEYS = ["scenario", "split", "source_frame_id", "sha256"]
PROTOCOL = {
    "primary": "DINO95 AND PatchCore99; >= thresholds",
    "control": "DINO99",
    "calibration": "numpy percentile, linear interpolation, normal validation only",
    "seeds": [0, 1, 2],
    "success": "Primary mean FPR <= PatchCore95 FPR, mean recall > PatchCore95 recall, and mean recall >= 95% of DINO95 mean recall",
    "independent_validation": False,
    "scope": "Post-result exploratory study on an already exposed test set; no deployment claim",
    "selection": "One primary rule and one control, fixed before this run; report all seeds and both candidates",
}


def align(left, right):
    for frame in (left, right):
        required = set(KEYS + ["score", "label"])
        if not required.issubset(frame) or frame[list(required)].isna().any().any():
            raise ValueError("Missing or incomplete scored identities")
        if frame.duplicated(["scenario", "split", "source_frame_id"]).any():
            raise ValueError("Duplicate scored identity")
        if not np.isfinite(frame.score).all():
            raise ValueError("Nonfinite score")
        if set(frame.split) != {"val", "test"} or set(frame.scenario) != {"Corridors"}:
            raise ValueError("Need Corridors validation and test only")
        if (frame.loc[frame.split == "val", "label"] != 0).any():
            raise ValueError("Calibration must contain only normal validation frames")
    merged = left[KEYS + ["score", "label"]].merge(
        right[KEYS + ["score", "label"]],
        on=KEYS,
        how="outer",
        suffixes=("_pc", "_dino"),
        indicator=True,
        validate="one_to_one",
    )
    if (
        not merged["_merge"].eq("both").all()
        or not merged.label_pc.eq(merged.label_dino).all()
    ):
        raise ValueError("Mismatched identities, hashes or labels")
    return merged.sort_values(KEYS).reset_index(drop=True)


def thresholds(validation):
    if (
        validation.empty
        or set(validation.split) != {"val"}
        or (validation.label_pc != 0).any()
    ):
        raise ValueError("Threshold fitting accepts normal validation only")
    values = {}
    for model in ["pc", "dino"]:
        for percentile in [95, 99]:
            value = float(np.percentile(validation["score_" + model], percentile))
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Need positive finite calibration thresholds")
            values[f"{model}{percentile}"] = value
    return values


def rules(rows, fitted):
    pc = rows.score_pc.to_numpy()
    dino = rows.score_dino.to_numpy()
    return {
        "PatchCore95": pc / fitted["pc95"],
        "DINO95": dino / fitted["dino95"],
        "DINO99": dino / fitted["dino99"],
        "DINO95_AND_PatchCore99": np.minimum(
            dino / fitted["dino95"], pc / fitted["pc99"]
        ),
    }


def metrics(labels, score):
    normal = np.asarray(labels) == 0
    predicted = np.asarray(score) >= 1
    if not normal.any() or normal.all():
        raise ValueError("Need both normal and hazard test frames")
    tp = int((predicted & ~normal).sum())
    fp = int((predicted & normal).sum())
    fn = int((~predicted & ~normal).sum())
    tn = int((~predicted & normal).sum())
    return dict(
        auroc=float(roc_auc_score(~normal, score)),
        recall=tp / (tp + fn),
        false_positive_rate=fp / (fp + tn),
        accuracy=(tp + tn) / len(normal),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/_work/restored"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/_work/false_alarm_study")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            "Use a fresh output directory; previous protocols and results are preserved"
        )
    paths = {
        "pc": args.results / "resolution_comparison/512/scores.csv",
        **{
            f"seed_{seed}": args.results
            / f"foundation_comparison/seed_{seed}/scores.csv"
            for seed in PROTOCOL["seeds"]
        },
    }
    protocol = {
        **PROTOCOL,
        "inputs": {name: sha256(path) for name, path in paths.items()},
        "implementation_sha256": sha256(Path(__file__)),
    }
    # Persist the protocol before loading labels or computing candidate results.
    write_json(args.output / "protocol.json", protocol)
    pc = pd.read_csv(paths["pc"])
    overall, classes, fitted_all = [], [], {}
    for seed in PROTOCOL["seeds"]:
        joined = align(pc, pd.read_csv(paths[f"seed_{seed}"]))
        if joined.groupby("split").size().to_dict() != {"test": 17971, "val": 2040}:
            raise ValueError("Unexpected full Corridors evaluation size")
        fitted = thresholds(joined[joined.split == "val"])
        fitted_all[str(seed)] = fitted
        write_json(args.output / "thresholds.json", fitted_all)
        test = joined[joined.split == "test"]
        for method, score in rules(test, fitted).items():
            overall.append(
                dict(seed=seed, method=method, **metrics(test.label_pc, score))
            )
            for label in sorted(test.label_pc.unique()):
                if label == 0:
                    continue
                selected = (test.label_pc == 0) | (test.label_pc == label)
                classes.append(
                    dict(
                        seed=seed,
                        method=method,
                        label=int(label),
                        **metrics(test.loc[selected, "label_pc"], score[selected]),
                    )
                )
    comparison = pd.DataFrame(overall)
    means = comparison.groupby("method")[
        ["auroc", "recall", "false_positive_rate", "accuracy"]
    ].mean()
    primary, baseline, dino = (
        means.loc[name] for name in ["DINO95_AND_PatchCore99", "PatchCore95", "DINO95"]
    )
    criteria = dict(
        false_alarms_no_worse=bool(
            primary.false_positive_rate <= baseline.false_positive_rate
        ),
        recall_beats_patchcore=bool(primary.recall > baseline.recall),
        retains_95_percent_dino_recall=bool(primary.recall >= 0.95 * dino.recall),
    )
    write_csv(args.output / "comparison.csv", comparison)
    write_csv(args.output / "means.csv", means.reset_index())
    write_csv(args.output / "per_class.csv", pd.DataFrame(classes))
    write_json(
        args.output / "run.json",
        {
            "status": "complete",
            "criteria": criteria,
            "success": all(criteria.values()),
            "independent_validation": False,
            "deployment_ready": False,
            "protocol_sha256": sha256(args.output / "protocol.json"),
            "runtime": "Scores reused; combined-model inference latency and memory not measured",
        },
    )
    print(means.to_string())
    print(json.dumps(criteria))


if __name__ == "__main__":
    main()
