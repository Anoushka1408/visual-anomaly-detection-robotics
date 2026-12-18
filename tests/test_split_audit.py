import pandas as pd
import pytest
from experiments.split_audit import validate_provenance


def manifest():
    return pd.DataFrame(
        [
            dict(
                source="train",
                frame_id=0,
                recording_id="r1",
                split="train",
                sha256="a" * 64,
                prior_use=1,
            ),
            dict(
                source="cal",
                frame_id=0,
                recording_id="r2",
                split="calibration",
                sha256="b" * 64,
                prior_use=0,
            ),
            dict(
                source="test",
                frame_id=0,
                recording_id="r3",
                split="test",
                sha256="c" * 64,
                prior_use=0,
            ),
        ]
    )


def test_namespaced_ids_are_not_false_overlap():
    assert validate_provenance(manifest())["status"] == "structurally_valid"


@pytest.mark.parametrize(
    "column,value,match",
    [
        ("recording_id", "r1", "recording_id"),
        ("sha256", "a" * 64, "sha256"),
        ("prior_use", 1, "already used"),
        ("prior_use", "false", "0 or 1"),
        ("recording_id", "", "Blank"),
        ("recording_id", "r1 ", "Whitespace"),
        ("frame_id", -1, "nonnegative"),
        ("sha256", "fake", "digests"),
    ],
)
def test_rejects_invalid_or_leaking_test(column, value, match):
    rows = manifest().astype({column: object})
    rows.loc[2, column] = value
    with pytest.raises(ValueError, match=match):
        validate_provenance(rows)


def test_missing_training_membership_rejected():
    with pytest.raises(ValueError, match="exactly"):
        validate_provenance(manifest().iloc[1:])


def test_duplicate_identity_rejected():
    rows = manifest()
    rows.loc[2, "source"] = "train"
    with pytest.raises(ValueError, match="Duplicate"):
        validate_provenance(rows)


def test_missing_provenance_rejected():
    with pytest.raises(ValueError, match="Missing"):
        validate_provenance(manifest().drop(columns="recording_id"))


def test_audit_can_read_retired_source_from_archive(tmp_path):
    from zipfile import ZipFile
    from experiments.split_audit import read_audit_input

    archive = tmp_path / "evidence.zip"
    member = "archive/2026-12-06/source/scripts/make_thresholds.py"
    with ZipFile(archive, "w") as z:
        z.writestr(member, b"historical source, not executed")
    path = tmp_path / "removed.py"
    assert read_audit_input(path, archive, member) == b"historical source, not executed"
    path.write_bytes(b"local override")
    assert read_audit_input(path, archive, member) == b"local override"
