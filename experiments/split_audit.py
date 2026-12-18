"""Audit existing experiment exposure without inventing recording boundaries."""

import argparse
import hashlib
import io
import zipfile
import json
from pathlib import Path

import pandas as pd

from experiments.runtime import sha256, write_csv, write_json


def validate_provenance(rows):
    """Structural checks, not proof that user-supplied provenance is truthful.

    source namespaces frame IDs; recording_id is globally unique, including
    recordings shared by multiple source archives. prior_use means any prior
    training, tuning, inspection or evaluation in this project.
    """
    required = {"source", "frame_id", "recording_id", "split", "sha256", "prior_use"}
    if not required.issubset(rows):
        raise ValueError(f"Missing provenance columns: {sorted(required - set(rows))}")
    if rows.empty or rows[list(required)].isna().any().any():
        raise ValueError("Provenance must be nonempty and complete")
    for key in ("source", "recording_id", "split", "sha256"):
        if rows[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Blank {key}")
        if not rows[key].astype(str).eq(rows[key].astype(str).str.strip()).all():
            raise ValueError(f"Whitespace in {key}")
    if set(rows.split) != {"train", "calibration", "test"}:
        raise ValueError("Require exactly train, calibration and test assignments")
    ids = pd.to_numeric(rows.frame_id, errors="coerce")
    if ids.isna().any() or (ids < 0).any() or (ids % 1 != 0).any():
        raise ValueError("frame_id must be a nonnegative integer")
    normalized = rows.assign(frame_id=ids)
    if normalized.duplicated(["source", "frame_id"]).any():
        raise ValueError("Duplicate source/frame identity")
    if not rows.sha256.astype(str).str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError("sha256 must contain lowercase SHA-256 digests")
    if not rows.prior_use.isin([0, 1]).all():
        raise ValueError("prior_use must be 0 or 1")
    if rows.loc[rows.split == "test", "prior_use"].any():
        raise ValueError("Test data was already used; it is not untouched")
    for key in ("recording_id", "sha256"):
        if (rows.groupby(key).split.nunique() > 1).any():
            raise ValueError(f"Cross-split overlap in {key}")
    return {
        "status": "structurally_valid",
        "frames": {str(k): int(v) for k, v in rows.groupby("split").size().items()},
        "recordings": {
            str(k): int(v)
            for k, v in rows.groupby("split").recording_id.nunique().items()
        },
        "limitation": "Requires external verification of recording IDs, prior-use declarations, image hashes and complete checkpoint training membership.",
    }


def read_audit_input(path, archive, member):
    """Read current local evidence or its preserved archive copy; never execute it."""
    if path.is_file():
        return path.read_bytes()
    with zipfile.ZipFile(archive) as bundle:
        return bundle.read(member)


def audit(root, dest):
    root, dest = Path(root), Path(dest)
    paths = {
        "subset_manifest": dest / "manifest.csv",
        "phase4_scores": root / "results/phase4_scores.csv",
        "temporal_scores": root / "results/_work/temporal/scores.csv",
        "threshold_script": root / "scripts/make_thresholds.py",
        "stretch_script": root / "scripts/phase4_bootstrap.py",
        "clip_script": root / "scripts/phase2_clip_knn_baseline.py",
        "clip_results": root / "results/phase2_results.json",
    }
    archived = {
        "phase4_scores": "phase4_scores.csv",
        "temporal_scores": "temporal/scores.csv",
        "clip_results": "phase2_results.json",
        **{
            name: "archive/2026-12-06/source/" + path.relative_to(root).as_posix()
            for name, path in paths.items()
            if name.endswith("_script")
        },
    }
    data = {
        name: (
            read_audit_input(path, root / "results/evidence.zip", archived[name])
            if name in archived
            else path.read_bytes()
        )
        for name, path in paths.items()
    }
    manifest = pd.read_csv(io.BytesIO(data["subset_manifest"]))
    scores = pd.read_csv(io.BytesIO(data["phase4_scores"]))
    temporal = pd.read_csv(io.BytesIO(data["temporal_scores"]))
    test = scores[scores.split == "test"]
    selected = test[test.frame_id % 25 == 0]  # historical default, not new calibration
    exposed = set(test.frame_id)
    windows = temporal.groupby("window").agg(
        kind=("kind", "first"),
        env=("env", "first"),
        first_frame=("frame_id", "min"),
        last_frame=("frame_id", "max"),
        frames=("frame_id", "size"),
    )
    windows["phase4_exact_frame_overlap"] = (
        temporal.assign(exposed=temporal.frame_id.isin(exposed))
        .groupby("window")
        .exposed.sum()
    )
    metadata = root / "data/robot/corridors_v3/metadata/metadata"
    inventory = {
        p.name: list(pd.read_csv(p, nrows=0).columns)
        for p in sorted(metadata.glob("*.csv"))
    }
    inputs = {
        name: {
            "path": str(path),
            "sha256": hashlib.sha256(data[name]).hexdigest(),
            "archive_member": archived.get(name) if not path.is_file() else None,
        }
        for name, path in paths.items()
    }
    report = {
        "status": "blocked_for_independent_calibration",
        "inputs": inputs,
        "subset_frames": {
            str(k): int(v) for k, v in manifest.groupby("split").size().items()
        },
        "scored_frames": {
            str(k): int(v) for k, v in scores.groupby("split").size().items()
        },
        "historical_default_halt_calibration": {
            "source": "phase4 test scores",
            "stride": 25,
            "frames": len(selected),
            "hazard_frames": int((selected.label != 0).sum()),
            "note": "Reconstructed from script defaults, not a persisted invocation log.",
        },
        "temporal": {
            "frames": len(temporal),
            "windows": len(windows),
            "exact_phase4_test_overlap": int(temporal.frame_id.isin(exposed).sum()),
            "previously_evaluated_frames": len(temporal),
        },
        "metadata_columns": inventory,
        "metadata_sha256": {p.name: sha256(p) for p in sorted(metadata.glob("*.csv"))},
        "previous_clip_test_frames": json.loads(data["clip_results"])["n_test"],
        "blockers": [
            "Existing Halt threshold uses phase4 test labels; those labels cannot form a fresh final test.",
            "Existing temporal windows have already been evaluated and compared across settings.",
            "Metadata has no verified original recording identity; label/environment stretches are not recording IDs.",
            "Phase2 CLIP baseline evaluates the full published test set; unscored PatchCore frames are not automatically untouched project-level test data.",
            "No complete checkpoint-bound training provenance with recording IDs and content hashes is available.",
        ],
        "next_required": [
            "Obtain verified recording boundaries and complete checkpoint training membership.",
            "Supply new untouched labelled test recordings, or explicitly label reuse as retrospective validation.",
            "Freeze recording assignments and candidate settings before calibration; freeze the selected policy before test evaluation.",
        ],
        "identity_note": "Frame IDs are local to train/val/test archives. Equal numbers across archives do not establish overlap. No content-disjointness claim is made by this audit.",
    }
    return report, windows.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/_work/calibration_audit")
    )
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    report, windows = audit(args.root, args.dest)
    if args.provenance:
        report["proposed_split"] = validate_provenance(pd.read_csv(args.provenance))
        report["proposed_split"]["manifest_sha256"] = sha256(args.provenance)
    write_json(args.output / "audit.json", report)
    write_csv(args.output / "window_exposure.csv", windows)
    print(report["status"])
    print("Subset frames:", report["subset_frames"])
    print("Temporal exposure:", report["temporal"])
    for blocker in report["blockers"]:
        print("-", blocker)


if __name__ == "__main__":
    main()
