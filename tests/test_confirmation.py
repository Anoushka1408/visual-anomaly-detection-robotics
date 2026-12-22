import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.run_confirmation import (
    augmented_training,
    check_splits,
    checked_frames,
    json_safe,
    protocol,
    robustness_summary,
    seed_summary,
    temporal_summary,
)
from experiments.runtime import sha256


def test_confirmation_protocol_keeps_budget_and_rejects_occlusion_training():
    p = protocol()
    assert p["memory_vectors"] == 6144
    assert p["candidates_per_source"] == 256
    assert len(p["augmentation"]) == 4
    assert not any("occlusion" in a for a in p["augmentation"])
    assert "previously exposed" in p["scope"]
    assert json_safe({"x": np.nan, "y": np.bool_(True)}) == {"x": None, "y": True}


def test_splits_reject_calibration_contamination_and_duplicates():
    def frame(hashes, labels):
        return pd.DataFrame(dict(sha256=hashes, label=labels))

    train, val, test = frame(["a"], [0]), frame(["b"], [0]), frame(["c", "d"], [0, 1])
    check_splits(train, val, test)
    with pytest.raises(ValueError, match="overlapping"):
        check_splits(train, val, frame(["b", "d"], [0, 1]))
    with pytest.raises(ValueError, match="normal only"):
        check_splits(train, frame(["b"], [1]), test)
    with pytest.raises(ValueError, match="Duplicate"):
        check_splits(frame(["a", "a"], [0, 0]), val, test)


def test_input_verification_rejects_escape_and_changed_content(tmp_path):
    path = tmp_path / "input.jpg"
    path.write_bytes(b"valid")
    rows = pd.DataFrame(
        [dict(frame_id=0, label=0, path="input.jpg", sha256=sha256(path))]
    )
    checked_frames(rows, tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        checked_frames(rows, tmp_path)
    rows["path"] = "../input.jpg"
    with pytest.raises(ValueError, match="changed input"):
        checked_frames(rows, tmp_path)


def test_seed_acceptance_requires_every_pair_and_exposes_one_failure():
    rows = [
        dict(
            seed=s,
            training_images=n,
            auroc=0.9 + (n == 2400) * 0.02,
            recall=0.8 + (n == 2400) * 0.03,
            false_positive_rate=0.05 + (n == 2400) * 0.01,
            f1=0.85,
        )
        for s in (0, 1, 2)
        for n in (600, 2400)
    ]
    assert seed_summary(rows)["all_seeds_pass"]
    rows[-1]["recall"] = 0.79
    assert not seed_summary(rows)["all_seeds_pass"]
    with pytest.raises(ValueError, match="Incomplete"):
        seed_summary(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        seed_summary(rows + [rows[0]])


def test_temporal_acceptance_does_not_reward_missed_hazards():
    raw = dict(
        method="raw",
        window=1,
        false_halt_episodes=10,
        halt_frame_recall=0.9,
        halt_detect=1.0,
        median_halt_delay=0.0,
    )
    candidate = dict(
        raw,
        method="median",
        window=5,
        false_halt_episodes=3,
        halt_frame_recall=0.89,
        median_halt_delay=2.0,
    )
    assert temporal_summary(pd.DataFrame([raw, candidate]))["passed"]
    candidate["halt_frame_recall"] = 0.5
    assert not temporal_summary(pd.DataFrame([raw, candidate]))["passed"]
    candidate["halt_frame_recall"] = 0.89
    candidate["median_halt_delay"] = np.nan
    assert not temporal_summary(pd.DataFrame([raw, candidate]))["passed"]


def test_robustness_acceptance_needs_clean_guardrails_and_every_condition():
    from experiments.robustness import CONDITIONS

    rows = []
    for model in ("matched", "augmented"):
        for condition in ["clean"] + [
            c for c in CONDITIONS if not c.startswith("occlusion")
        ]:
            rows.append(
                dict(
                    model=model,
                    method="raw",
                    condition=condition,
                    schedule="clean" if condition == "clean" else "persistent",
                    auroc=0.9
                    + (0.02 if model == "augmented" and condition != "clean" else 0),
                    halt_frame_recall=0.8,
                    halt_frame_false_positive_rate=0.05,
                )
            )
    assert robustness_summary(pd.DataFrame(rows))["passed"]
    rows[7]["halt_frame_recall"] = 0.7
    assert not robustness_summary(pd.DataFrame(rows))["passed"]
    with pytest.raises(ValueError, match="Incomplete"):
        robustness_summary(pd.DataFrame(rows[:-1]))


def test_augmentation_is_normal_only_equal_candidate_budget(tmp_path):
    import cv2

    root = tmp_path / "inputs"
    root.mkdir()
    image = np.full((16, 16, 3), 100, np.uint8)
    assert cv2.imwrite(str(root / "a.png"), image)
    train = pd.DataFrame(
        [
            dict(
                frame_id=0,
                source_frame_id=15,
                label=0,
                path="a.png",
                sha256=sha256(root / "a.png"),
            )
        ]
    )
    out = augmented_training(train, root, tmp_path / "work")
    assert len(out) == 4 and len(out) * 64 == len(train) * 256
    assert out.source_frame_id.is_unique
    assert set(out.source_sha256) == set(train.sha256)
    levels = [cv2.imread(str(tmp_path / "work" / p))[0, 0, 0] for p in out.path]
    assert levels == [100, 80, 120, 100]


def test_notebook_has_no_outputs_and_compiles():
    notebook = json.loads(
        (Path(__file__).resolve().parents[1] / "scripts/colab.ipynb").read_text()
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            compile("".join(cell["source"]), "colab-cell", "exec")


def test_export_excludes_weights_and_preserves_receipts(tmp_path):
    import hashlib
    import zipfile
    from experiments.run_confirmation import export

    run = tmp_path / "_work" / "run"
    run.mkdir(parents=True)
    bundle = tmp_path / "bundle"
    (bundle / "experiments").mkdir(parents=True)
    (bundle / "app").mkdir()
    (bundle / "experiments/a.py").write_text("pass")
    (bundle / "v1_train.csv").write_text("frame_id,label\n0,0\n")
    (run / "model.ckpt").write_bytes(b"not for result export")
    (run / "summary.json").write_text('{"complete": true}')
    export(run, bundle)
    with zipfile.ZipFile(run / "confirmation_results.zip") as z:
        assert not any(n.endswith(".ckpt") for n in z.namelist())
        receipt = json.loads(z.read("export_receipt.json"))
        assert set(z.namelist()) == set(receipt) | {"export_receipt.json"}
        assert all(
            hashlib.sha256(z.read(n)).hexdigest() == v for n, v in receipt.items()
        )
        assert "inputs/v1_train.csv" in receipt


def test_confirmation_review_stops_on_tampered_results(tmp_path):
    import hashlib
    import zipfile
    from experiments.run_confirmation import review_export

    path = tmp_path / "returned.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "export_receipt.json",
            json.dumps({"run/run.json": hashlib.sha256(b"original").hexdigest()}),
        )
        z.writestr("run/run.json", b"changed")
    with pytest.raises(ValueError, match="Changed export member"):
        review_export(path, path)


def test_colab_setup_allows_cpu_and_finds_saved_bundle(tmp_path, monkeypatch):
    import sys
    import types
    import subprocess

    notebook = json.loads(
        (Path(__file__).resolve().parents[1] / "scripts/colab.ipynb").read_text()
    )
    cells = [
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    ]
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda path: None)
    colab.files = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        version=types.SimpleNamespace(cuda=None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    work = tmp_path / "work"
    work.mkdir()
    (work / "colab_confirmation.zip").write_bytes(b"saved input")
    setup = cells[0].replace(
        "/content/drive/MyDrive/robot_anomaly_confirmation", work.as_posix()
    )
    namespace = {}
    exec(compile(setup, "setup-cell", "exec"), namespace)
    assert namespace["saved_bundle"].read_bytes() == b"saved input"
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    exec(compile(cells[1], "dependencies-cell", "exec"), namespace)
    assert len(calls) == 2
    assert "assert torch.cuda.is_available" not in calls[1][-1]
    assert callable(namespace["run_stage"])
