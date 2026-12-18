"""Prevent target leakage and unverified inputs in cross-scenario experiments."""

import pandas as pd
import pytest

from experiments.runtime import sha256
from experiments.transfer import validate_transfer_manifest


@pytest.fixture
def sample(tmp_path):
    rows = []
    for scenario, split, label in [
        ("Corridors", "train", 0),
        ("Corridors", "val", 0),
        ("Corridors", "test", 0),
        ("Corridors", "test", 1),
        ("Factory", "test", 0),
        ("Factory", "test", 1),
        ("Tunnel", "test", 0),
        ("Tunnel", "test", 1),
    ]:
        index = len(rows)
        path = tmp_path / f"{index}.jpg"
        path.write_bytes(f"unique fixture content {index}".encode())
        rows.append(
            dict(
                frame_id=index,
                scenario=scenario,
                split=split,
                label=label,
                source_frame_id=index,
                path=path.name,
                sha256=sha256(path),
            )
        )
    return pd.DataFrame(rows), tmp_path


def test_verified_inputs_then_tampering(sample):
    manifest, root = sample
    validate_transfer_manifest(manifest, root)
    (root / manifest.iloc[3].path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unverified"):
        validate_transfer_manifest(manifest, root)


def test_identical_content_cannot_cross_splits(sample):
    manifest, root = sample
    manifest.loc[2, ["path", "sha256"]] = manifest.loc[0, ["path", "sha256"]].to_numpy()
    with pytest.raises(ValueError, match="Identical image content"):
        validate_transfer_manifest(manifest, root)


def test_target_memory_is_rejected(sample):
    manifest, root = sample
    manifest.loc[0, "scenario"] = "Factory"
    with pytest.raises(ValueError, match="Only normal Corridors"):
        validate_transfer_manifest(manifest, root)


def test_paths_cannot_escape_dataset_root(sample):
    manifest, root = sample
    outside = root.parent / (root.name + "-outside.jpg")
    outside.write_bytes(b"outside")
    manifest.loc[0, "path"] = str(outside)
    manifest.loc[0, "sha256"] = sha256(outside)
    with pytest.raises(ValueError, match="out-of-root"):
        validate_transfer_manifest(manifest, root)
